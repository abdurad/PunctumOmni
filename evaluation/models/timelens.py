class Adapter:
    def __init__(self, path):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from qwen_vl_utils import process_vision_info

        self.torch = torch
        self.process = process_vision_info
        self.processor = AutoProcessor.from_pretrained(
            str(path), padding_side='left', do_resize=False, trust_remote_code=True,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            str(path), dtype=torch.bfloat16, attn_implementation='sdpa', device_map='auto',
        ).eval()

    def inference(self, row):
        messages = [{'role': 'user', 'content': [
            {'type': 'video', 'video': row['video_path'],
             'min_pixels': 64*28*28, 'total_pixels': 14336*28*28, 'fps': 2},
            {'type': 'text', 'text': row['prompt']},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = self.process(messages, return_video_metadata=True)
        inputs = self.processor(
            text=[text], images=images, videos=videos, padding=True, return_tensors='pt',
        ).to(self.model.device)
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=512)
        return self.processor.batch_decode(
            ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]


def main():
    from .baseline import main as evaluate
    evaluate('timelens')


if __name__ == '__main__':
    main()
