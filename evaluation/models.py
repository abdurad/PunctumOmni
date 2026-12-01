import gc
import os
from pathlib import Path


HF_REPOSITORY = 'abdurad/PunctumOmni'
MODEL_NAMES = (
    'Punctum2.5-Omni-SFT',
    'Punctum2.5-Omni-RL',
    'Punctum2.5-Omni-SFT-RL',
    'Punctum3-Omni-SFT',
    'Punctum-MiniCPM-SFT',
)
CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / 'checkpoints'


def resolve_model(model):
    path = Path(model).expanduser()
    if path.is_dir():
        return str(path.resolve())

    name = model[len(HF_REPOSITORY) + 1:] if model.startswith(HF_REPOSITORY + '/') else model
    if name in MODEL_NAMES:
        local = CHECKPOINT_DIR / name
        if model == name and (local / 'config.json').is_file():
            return str(local.resolve())
        from huggingface_hub import snapshot_download

        root = snapshot_download(repo_id=HF_REPOSITORY, allow_patterns=[name + '/**'])
        return str(Path(root) / name)
    if model == HF_REPOSITORY:
        raise ValueError('Choose a model name, for example --model Punctum2.5-Omni-SFT')
    return model


class QwenModel:
    def __init__(self, model_path, family, max_frames=64, max_new_tokens=None):
        import torch
        import transformers
        from qwen_omni_utils import process_mm_info

        self.torch = torch
        self.family = family
        self.max_frames = max_frames
        self.max_new_tokens = max_new_tokens
        from .media import install_video_reader

        install_video_reader()
        self.process_mm_info = process_mm_info
        prefix = 'Qwen2_5Omni' if family == 'qwen25' else 'Qwen3OmniMoe'
        processor_class = getattr(transformers, prefix + 'Processor')
        self.processor = processor_class.from_pretrained(model_path)

        # Qwen3 SFT exports may contain a text-only chat template.
        if family == 'qwen3':
            processor = processor_class.from_pretrained('Qwen/Qwen3-Omni-30B-A3B-Instruct')
            self.processor.chat_template = processor.chat_template

        model_class = getattr(transformers, prefix + 'ForConditionalGeneration')
        self.model = model_class.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map='auto',
            attn_implementation='sdpa',
        )
        self.model.disable_talker()
        self.model.eval()

        if family == 'qwen3':
            self.model.thinker.audio_tower.conv_chunksize = 64
            self.model.thinker.lm_head.register_forward_pre_hook(
                lambda module, args: (args[0][:, -1:, :].contiguous(),) + args[1:]
            )

    def prepare_inputs(self, sample, video):
        messages = [{
            'role': 'user',
            'content': [video, {'type': 'text', 'text': sample['prompt']}],
        }]
        if self.family == 'qwen25':
            messages.insert(0, {
                'role': 'system',
                'content': [{
                    'type': 'text',
                    'text': (
                        'You are Qwen, a virtual human developed by the Qwen Team, '
                        'Alibaba Group, capable of perceiving auditory and visual '
                        'inputs, as well as generating text and speech.'
                    ),
                }],
            })
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        audios, images, videos, video_kwargs = self.process_mm_info(
            messages, use_audio_in_video=True, return_video_kwargs=True,
        )
        fps = video_kwargs.get('fps')
        if isinstance(fps, list):
            if len(fps) != 1:
                raise ValueError('Expected one video per question')
            fps = fps[0]
        inputs = self.processor(
            text=text, audio=audios, images=images, videos=videos,
            return_tensors='pt', padding=True, use_audio_in_video=True, fps=fps,
        )
        return inputs.to(self.model.device).to(self.model.dtype)

    def predict(self, sample):
        video = {
            'type': 'video', 'video': sample['video_path'],
            'max_frames': self.max_frames,
        }
        limit = 32768 if self.family == 'qwen25' else 65536
        inputs = self.prepare_inputs(sample, video)

        # Match the resolution retries used in the benchmark evaluations.
        if inputs['input_ids'].shape[1] >= limit:
            resolutions = (262144, 131072) if self.family == 'qwen25' else (32768, 16384)
            for resolution in resolutions:
                del inputs
                gc.collect()
                self.torch.cuda.empty_cache()
                video['max_pixels'] = resolution
                if self.family == 'qwen3':
                    video.update(fps=1, min_frames=16, max_frames=16, min_pixels=16384)
                inputs = self.prepare_inputs(sample, video)
                if inputs['input_ids'].shape[1] < limit:
                    break
            else:
                raise ValueError('Video exceeds the model context length')

        generation = {
            'use_audio_in_video': True, 'return_audio': False,
            'do_sample': False, 'num_beams': 1,
        }
        if self.family == 'qwen3':
            generation['thinker_return_dict_in_generate'] = True
        if self.max_new_tokens is not None:
            generation['thinker_max_new_tokens'] = self.max_new_tokens
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **generation)
        sequences = output.sequences if self.family == 'qwen3' else output
        return self.processor.batch_decode(
            sequences[:, inputs['input_ids'].shape[1]:],
            skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0]


class MiniCPMModel:
    def __init__(self, model_path, max_frames=64, max_new_tokens=None):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.max_new_tokens = max_new_tokens or 512
        self.max_frames = max_frames
        os.environ['MAX_NUM_FRAMES'] = str(max_frames)
        self.model = AutoModel.from_pretrained(
            model_path, trust_remote_code=True, torch_dtype=torch.bfloat16,
            attn_implementation='sdpa', init_vision=True, init_audio=True,
            init_tts=False,
        ).to('cuda').eval()
        self.model.prepare_processor()
        processor = self.model.processor
        original_convert = processor._convert

        # Reject oversized inputs rather than silently truncating the question.
        def convert(text, max_inp_length=None):
            listen = processor.tokenizer.convert_tokens_to_ids('<|listen|>')
            tokens = sum(token != listen for token in processor.tokenizer.encode(text))
            if tokens + self.max_new_tokens > 40960:
                raise ValueError('Video exceeds the model context length')
            return original_convert(text, max_inp_length)

        processor._convert = convert

    def chat(self, messages):
        with self.torch.inference_mode():
            return self.model.chat(
                msgs=messages, do_sample=False, num_beams=3, repetition_penalty=1.2,
                use_tts_template=True, enable_thinking=False, omni_mode=True,
                generate_audio=False, max_slice_nums=1, max_inp_length=40960,
                max_new_tokens=self.max_new_tokens,
            )

    def predict(self, sample):
        messages = [{
            'role': 'user',
            'content': [
                {'type': 'video_url', 'video_url': {
                    'url': sample['video_path'], 'use_audio': True,
                }},
                {'type': 'text', 'text': sample['prompt']},
            ],
        }]
        try:
            return self.chat(messages)
        except Exception as error:
            description = (type(error).__name__ + ' ' + str(error)).lower()
            recoverable = (
                'outofmemory', 'out of memory', 'decord', 'ffmpeg',
                'resource temporarily unavailable', 'failed to open', 'error reading',
                'no audio', 'audio track', 'cannot open video', 'exceeds the model context',
            )
            if not any(text in description for text in recoverable):
                raise
            memory_error = 'outofmemory' in description or 'out of memory' in description

        # Retry execution failures only; never retry a wrong or malformed answer.
        from .media import resized_minicpm_content

        llm = self.model.llm
        original_generate = llm.generate
        original_prepare = llm.prepare_inputs_for_generation

        def generate(*args, **kwargs):
            kwargs.update(output_hidden_states=False, logits_to_keep=1)
            return original_generate(*args, **kwargs)

        def prepare(*args, **kwargs):
            inputs = original_prepare(*args, **kwargs)
            inputs['logits_to_keep'] = 1
            return inputs

        llm.generate = generate
        llm.prepare_inputs_for_generation = prepare
        hook = llm.lm_head.register_forward_pre_hook(
            lambda module, args: (args[0].contiguous(),) + args[1:]
        )
        try:
            gc.collect()
            self.torch.cuda.empty_cache()
            if memory_error:
                try:
                    return self.chat(messages)
                except Exception:
                    gc.collect()
                    self.torch.cuda.empty_cache()
            content = resized_minicpm_content(sample['video_path'], self.max_frames)
            content.append(sample['prompt'])
            return self.chat([{'role': 'user', 'content': content}])
        finally:
            hook.remove()
            llm.generate = original_generate
            llm.prepare_inputs_for_generation = original_prepare


def load_model(model, family, max_frames=64, max_new_tokens=None):
    if family == 'minicpm':
        return MiniCPMModel(model, max_frames, max_new_tokens)
    return QwenModel(model, family, max_frames, max_new_tokens)
