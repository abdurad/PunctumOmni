import math
from pathlib import Path
import subprocess
import sys

from .unimoe_media import probe_video, selected_frames

SOURCE_DIRECTORY = Path(__file__).resolve().parents[2] / 'external' / 'Uni-MoE' / 'Uni-MoE-2'


class UniMoEModel:
    def __init__(self, model_path, max_frames=64, max_new_tokens=None):
        if not (SOURCE_DIRECTORY / 'uni_moe').is_dir():
            raise FileNotFoundError('Set up external/Uni-MoE/Uni-MoE-2 following docs/models/unimoe.md first')
        sys.path.insert(0, str(SOURCE_DIRECTORY))
        import torch
        from uni_moe.model import processing_qwen2_vl, deepspeed_moe_inference_utils
        from uni_moe.model.processing_qwen2_vl import Qwen2VLProcessor
        from uni_moe.model.modeling_out import GrinQwen2VLOutConfig, GrinQwen2VLOutForConditionalGeneration

        self.torch = torch
        self.max_frames = max_frames
        self.max_new_tokens = max_new_tokens or 512
        self.config = GrinQwen2VLOutConfig.from_pretrained(model_path)
        self.config.frames_upbound = max_frames
        self.processor = Qwen2VLProcessor.from_pretrained(model_path)
        self.processor.data_args = self.config
        # The upstream audiovisual processor otherwise limits video input to 32 frames.
        processing_qwen2_vl.process_video_with_decord = self.decode_video
        devices = torch.cuda.device_count()
        # Reserve memory for audiovisual activations, as in the two/four-GPU runs.
        cap = (24 if devices >= 4 else 40) * 1024 ** 3 if devices > 1 else float('inf')
        memory = {i: min(int(torch.cuda.get_device_properties(i).total_memory * 0.8), cap)
                  for i in range(devices)}
        self.model, loading = GrinQwen2VLOutForConditionalGeneration.from_pretrained(
            model_path, config=self.config, torch_dtype=torch.bfloat16,
            attn_implementation='sdpa', device_map='auto', max_memory=memory,
            low_cpu_mem_usage=True, output_loading_info=True,
        )
        if loading.get('missing_keys') or loading.get('mismatched_keys'):
            raise RuntimeError('Uni-MoE checkpoint has missing or mismatched weights: ' + str(loading))
        self.model.eval()

    def decode_video(self, video_file, data_args, default_cap):
        torch = self.torch
        for count_frames in (False, True):
            count, fps, width, height, constant_fps = probe_video(video_file, count_frames)
            nframes = int(min(max(count / fps * 2, 4), self.max_frames, count) // 2 * 2)
            if nframes < 2:
                raise ValueError('Uni-MoE requires at least two sampled video frames')
            indices = torch.linspace(0, count - 1, nframes).round().long().tolist()
            try:
                video, _ = selected_frames(str(video_file), indices, width, height, fps, constant_fps)
                self.frame_count = nframes
                return video.permute(0, 2, 3, 1).numpy(), nframes / count * fps
            except ValueError:
                if count_frames:
                    raise

    def prepare_inputs(self, sample):
        import numpy as np

        raw = subprocess.run([
            'ffmpeg', '-v', 'error', '-threads', '1', '-i', sample['video_path'],
            '-vn', '-map', '0:a:0', '-ac', '1', '-ar', '16000', '-f', 'f32le', 'pipe:1',
        ], capture_output=True, check=True, timeout=900).stdout
        audio = np.frombuffer(raw, dtype='<f4').copy()
        if not len(audio):
            raise ValueError('No decoded audio')
        chunks = math.ceil(len(audio) / 480000)
        # Preserve every 30-second audio chunk, including inputs longer than ten minutes.
        self.config.whisper_audio_time = max(20, chunks)
        messages = [{'role': 'user', 'content': [
            {'type': 'audio', 'audio': sample['video_path']},
            {'type': 'video', 'video': sample['video_path']},
            {'type': 'text', 'text': '<video>\n<audio>\n' + sample['prompt']},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        text = text.replace('<video>', '<|vision_start|><|video_pad|><|vision_end|>')
        text = text.replace('<audio>', '<|audio_start|><|audio_pad|><|audio_end|>')
        inputs = self.processor(text=text, images=None, videos=[sample['video_path']],
                                audios=[audio], padding=True, return_tensors='pt')
        inputs['second_per_grid_ts'] = inputs.pop('second_grid_ts')
        inputs['input_ids'] = inputs['input_ids'].unsqueeze(0)
        inputs.pop('labels', None)
        if int(inputs['video_grid_thw'][:, 0].sum()) != self.frame_count:
            raise ValueError('Processor changed the sampled video frame count')
        if int(inputs['audio_grid_thw'].sum()) != chunks:
            raise ValueError('Processor truncated the input audio')
        if inputs['input_ids'].shape[-1] + self.max_new_tokens > self.config.max_position_embeddings:
            raise ValueError('Full audiovisual input exceeds the model context length')
        return inputs

    def predict(self, sample):
        torch = self.torch
        inputs = self.prepare_inputs(sample).to(self.model.device)
        for key in ('pixel_values', 'pixel_values_videos', 'audio_features'):
            if key in inputs:
                inputs[key] = inputs[key].to(dtype=torch.bfloat16)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, use_cache=True, pad_token_id=self.processor.tokenizer.eos_token_id,
                do_sample=False, num_beams=1, max_new_tokens=self.max_new_tokens,
            )
        return self.processor.batch_decode(output[:, inputs['input_ids'].shape[-1]:], skip_special_tokens=True)[0]


def load_unimoe(model, family, max_frames, max_new_tokens):
    return UniMoEModel(model, max_frames, max_new_tokens)


def main():
    from ..run import arguments, evaluate

    args = arguments(family='unimoe', default_model='checkpoints/Uni-MoE-2.0-Omni',
                     gpus=2, gpus_per_model=2, max_new_tokens=512)
    if not (SOURCE_DIRECTORY / 'uni_moe').is_dir():
        raise FileNotFoundError('Set up external/Uni-MoE/Uni-MoE-2 following docs/models/unimoe.md first')
    if not (Path(args.model).expanduser() / 'config.json').is_file():
        raise FileNotFoundError('Set --model to a downloaded Uni-MoE checkpoint directory; see docs/models/unimoe.md')
    evaluate(args, model_loader=load_unimoe, entrypoint='evaluation.models.unimoe')


if __name__ == '__main__':
    main()
