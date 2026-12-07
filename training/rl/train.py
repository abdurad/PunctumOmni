import argparse
import datetime
import json
import logging
import os
from pathlib import Path


logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='GRPO training for Punctum2.5-Omni.')
    parser.add_argument('--config', default='training/rl/configs/qwen25_omni.yaml')
    parser.add_argument('--model', required=True, help='Local checkpoint, Hugging Face model ID, or Punctum2.5-Omni-SFT.')
    parser.add_argument('--data', required=True, help='Training annotation JSON or JSONL.')
    parser.add_argument('--video-dir', required=True)
    parser.add_argument('--audio-dir', help='Directory containing WAV tracks; defaults to --video-dir.')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--run-name', default='Punctum2.5-Omni-RL')
    parser.add_argument('--report-to', choices=['none', 'wandb'], default=None)
    parser.add_argument('--resume-from-checkpoint')
    return parser.parse_args()


def resolve_checkpoint(model):
    from huggingface_hub import snapshot_download

    local = Path(model).expanduser()
    if local.is_dir():
        return local.resolve()
    if model in ('Punctum2.5-Omni-SFT', 'abdurad/PunctumOmni/Punctum2.5-Omni-SFT'):
        name = 'Punctum2.5-Omni-SFT'
        root = snapshot_download('abdurad/PunctumOmni', allow_patterns=[name + '/**'])
        return Path(root) / name
    return Path(snapshot_download(model, allow_patterns=[
        '*.json', '*.safetensors', '*.jinja', 'merges.txt', 'vocab.txt', '*.model',
    ]))


def register_thinker():
    from transformers import AutoConfig
    from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniThinkerConfig
    from vllm.model_executor.models.qwen2_5_omni_thinker import Qwen2_5OmniThinkerForConditionalGeneration
    from vllm.model_executor.models.utils import WeightsMapper

    AutoConfig.register('qwen2_5_omni_thinker', Qwen2_5OmniThinkerConfig, exist_ok=True)
    mapper = Qwen2_5OmniThinkerForConditionalGeneration.hf_to_vllm_mapper
    Qwen2_5OmniThinkerForConditionalGeneration.hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr=dict(mapper.orig_to_new_substr),
        orig_to_new_prefix={
            **mapper.orig_to_new_prefix,
            'lm_head.': 'language_model.lm_head.',
            'model.': 'language_model.model.',
        },
        orig_to_new_suffix=dict(mapper.orig_to_new_suffix),
    )


def prepare_vllm_checkpoint(checkpoint, output_dir):
    import torch.distributed as dist
    from transformers import Qwen2_5OmniConfig, Qwen2_5OmniThinkerConfig

    view = Path(output_dir).resolve() / 'vllm_model'
    if dist.get_rank() == 0:
        view.mkdir(parents=True, exist_ok=True)
        thinker_config = Qwen2_5OmniThinkerConfig.from_pretrained(checkpoint)
        config = Qwen2_5OmniConfig(thinker_config=thinker_config.to_dict(), enable_audio_output=False)
        config.architectures = ['Qwen2_5OmniForConditionalGeneration']
        config.save_pretrained(view)
        for path in checkpoint.iterdir():
            if path.name == 'config.json' or path.suffix not in ('.json', '.safetensors', '.jinja', '.txt', '.model'):
                continue
            if path.name in ('trainer_state.json', 'global_step_offset.json'):
                continue
            target = view / path.name
            if not target.exists():
                target.symlink_to(path.resolve())
    dist.barrier()
    return view


def load_thinker(checkpoint, attention, bf16):
    import torch
    from transformers import AutoConfig, Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniThinkerForConditionalGeneration

    config = AutoConfig.from_pretrained(checkpoint)
    kwargs = {'dtype': torch.bfloat16 if bf16 else None, 'attn_implementation': attention}
    if config.model_type == 'qwen2_5_omni_thinker':
        return Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(checkpoint, **kwargs)
    config.enable_audio_output = False
    composite = Qwen2_5OmniForConditionalGeneration.from_pretrained(checkpoint, config=config, **kwargs)
    return composite.thinker


def freeze_encoders(model):
    # The vision merger and audio projection remain frozen with their towers.
    model.requires_grad_(False)
    model.model.requires_grad_(True)
    model.lm_head.requires_grad_(True)


def main():
    args = parse_args()
    import torch
    import torch.distributed as dist
    import yaml
    from transformers import AutoProcessor

    from ._trainer.config import GRPOConfig
    from ._trainer.omni import OmniGRPOTrainer, _MemoryCleanupCallback
    from .dataset import PunctumOmniDataset
    from .rewards import reward_funcs_registry

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()) and not args.resume_from_checkpoint:
        raise ValueError('Choose an empty output directory or provide --resume-from-checkpoint.')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group(backend='nccl', timeout=datetime.timedelta(hours=8))
    try:
        settings = yaml.safe_load(Path(args.config).read_text())
        training = settings['training'].copy()
        training['deepspeed'] = str((Path(args.config).resolve().parent / training['deepspeed']).resolve())
        training['output_dir'] = str(output)
        training['run_name'] = args.run_name
        if args.report_to is not None:
            training['report_to'] = args.report_to
        training_args = GRPOConfig(**training)
        register_thinker()
        checkpoint = resolve_checkpoint(args.model)
        thinker_only = json.loads((checkpoint / 'config.json').read_text())['model_type'] == 'qwen2_5_omni_thinker'
        vllm_checkpoint = prepare_vllm_checkpoint(checkpoint, output) if thinker_only else checkpoint
        processor = AutoProcessor.from_pretrained(checkpoint, padding_side='left', trust_remote_code=True)
        attention = settings['model']['attention_implementation']
        model = load_thinker(checkpoint, attention, training_args.bf16)
        model.name_or_path = str(vllm_checkpoint)
        model.config.text_config.use_cache = not training_args.gradient_checkpointing
        reference = load_thinker(checkpoint, attention, training_args.bf16)
        reference.name_or_path = str(checkpoint)
        reference.config.text_config.use_cache = not training_args.gradient_checkpointing
        reference.requires_grad_(False)
        freeze_encoders(model)
        dataset = PunctumOmniDataset(args.data, args.video_dir, args.audio_dir, **settings['media'])
        trainer = OmniGRPOTrainer(
            model=model,
            ref_model=reference,
            processing_class=processor,
            args=training_args,
            reward_funcs=[reward_funcs_registry[name] for name in training_args.reward_funcs],
            train_dataset=dataset,
        )
        trainer.add_callback(_MemoryCleanupCallback())
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        trainer.save_model(str(output))
        if trainer.accelerator.is_main_process:
            processor.save_pretrained(output)
            trainer.model.config.text_config.use_cache = True
            trainer.model.config.save_pretrained(output)
        dist.barrier()
        logger.info('Training complete: %s', output)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
