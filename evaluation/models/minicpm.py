import gc
import os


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
        from ..media import resized_minicpm_content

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
