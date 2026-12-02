import sys
from types import SimpleNamespace
from .native import EXTERNAL, source_module


class Predictor:
    def __init__(self, path, rows, task):
        from transformers import AutoProcessor

        source = EXTERNAL / 'Time-R1'
        sys.path.insert(0, str(source))
        self.native = source_module(source / 'demo.py', 'timer1_native_demo')
        config = SimpleNamespace(model_base=str(path), pipeline_parallel_size=1,
                                 total_pixels=3584*28*28, max_new_tokens=128,
                                 max_model_len=16384 if task == 'mcq' else 32768,
                                 max_num_batched_tokens=16384 if task == 'mcq' else 32768)
        self.processor = AutoProcessor.from_pretrained(str(path), use_fast=True)
        self.processor.tokenizer.padding_side = 'left'
        self.model = self.native.vllmWrapper(config)
        self.task = task
        if task == 'mcq':
            from src.vllm_inference.data import vllmMultipleChoiceQADataset, vllmMultiModalDataCollator
            data = [dict(video=r['video_path'], question=r['Question'], options=r['options'],
                         answer=ord(r['Answer'])-65, qid=r['question_id'], duration=r['duration']) for r in rows]
            class Benchmark(vllmMultipleChoiceQADataset):
                def _load_data(self, *args, **kwargs):
                    return data
            self.dataset = Benchmark(self.processor, dataset_names=[], split='test',
                                     use_r1_thinking_prompt=True, prompt_type='r1',
                                     min_pixels=16*28*28, total_pixels=3584*28*28,
                                     sys_prompt='You are a helpful assistant.')
            self.collator = vllmMultiModalDataCollator()
            self.indices = {row['question_id']: index for index, row in enumerate(rows)}

    def inference(self, row):
        if self.task == 'mcq':
            batch = self.collator([self.dataset[self.indices[row['question_id']]]])
            return self.model.generate(batch['inputs'], max_new_tokens=2048,
                                       answer_prompt=self.dataset.answer_prompt)[0]
        batch = self.native.build_dataset(dict(video=row['video_path'], sentence=row['Question'],
                                               duration=row['duration'], timestamp=None),
                                         self.processor, total_pixels=3584*28*28)
        return self.model.generate(batch['inputs'], max_new_tokens=128)[0]


def main():
    from .baseline import main as evaluate
    evaluate('timer1')


if __name__ == '__main__':
    main()
