import gc


class QwenModel:
    def __init__(self, model_path, family, max_frames=64, max_new_tokens=None):
        import torch
        import transformers
        from qwen_omni_utils import process_mm_info

        self.torch = torch
        self.family = family
        self.max_frames = max_frames
        self.max_new_tokens = max_new_tokens
        from ..media import install_video_reader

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
