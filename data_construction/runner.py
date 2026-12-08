import argparse
import copy
import json
import re
from pathlib import Path

from data_construction.prompts import generation, refinement, screening


STAGES = {
    'generate': (generation.generate, 'Qwen/Qwen3-235B-A22B-Instruct-2507', 32768),
    'screen': (screening.screen, 'deepseek-ai/DeepSeek-V3', 4096),
    'assess_quality': (refinement.assess_quality, 'deepseek-ai/DeepSeek-R1', 24000),
    'repair_annotations': (refinement.repair_annotations, 'deepseek-ai/DeepSeek-R1', 24000),
    'audit_timestamps': (refinement.audit_timestamps, 'deepseek-ai/DeepSeek-R1', 24000),
    'improve_distractors': (refinement.improve_distractors, 'deepseek-ai/DeepSeek-R1', 24000),
}


def read_records(path):
    text = Path(path).read_text(encoding='utf-8')
    return json.loads(text) if text.lstrip().startswith('[') else [
        json.loads(line) for line in text.splitlines() if line.strip()
    ]


def parse_response(text):
    # Reasoning models may emit a thinking block before the JSON response.
    text = text.rsplit('</think>', 1)[-1].strip()
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text).strip()
    return json.loads(text)


def update_question(stage, qa, text):
    if stage == 'screen':
        match = re.search(r'\b[A-D]\b', text.strip().upper())
        answer = match.group(0) if match else None
        qa['screening'] = {
            'answer': answer,
            'is_leaky': answer == qa['Answer'].upper() if answer else None,
        }
        return
    result = parse_response(text)
    if stage == 'improve_distractors' and isinstance(result, list):
        if len(result) != 1:
            raise ValueError('Expected one revised QA object')
        result = result[0]
    if stage == 'assess_quality':
        qa['quality'] = {'score': result['R1_score'], 'explanation': result['R1_explanation']}
    elif stage == 'repair_annotations':
        qa['repair'] = {'score': result['score'], 'reasoning': result['reasoning']}
        if result['score'] == 1:
            mapping = {'Modality': 'repaired_modality', 'Type': 'repaired_type',
                       'Question': 'repaired_question', 'Choice': 'repaired_choice',
                       'Answer': 'repaired_answer'}
            updates = {key: result[value] for key, value in mapping.items()}
            if any(value is None for value in updates.values()):
                raise ValueError('Incomplete repaired annotation')
            qa.update(updates)
    elif stage == 'audit_timestamps':
        if not result['revised_timestamp']:
            raise ValueError('Missing revised timestamp')
        qa['timestamp_audit'] = {'previous': qa['Timestamp'], 'reasoning': result['reasoning']}
        qa['Timestamp'] = result['revised_timestamp']
    elif stage == 'improve_distractors':
        updates = {key: result[key] for key in ['Question', 'Choice', 'Answer']}
        if any(value is None for value in updates.values()):
            raise ValueError('Incomplete revised QA')
        qa.update(updates)
        qa['distractor_reasoning'] = result.get('Logic', '')


def question_content(qa):
    # Keep processing reports out of the next model's target annotation.
    return {key: qa[key] for key in ['Type', 'Modality', 'Question', 'Choice',
                                    'Answer', 'Timestamp', 'Explanation'] if key in qa}


def main(stage):
    build_prompt, default_model, default_length = STAGES[stage]
    parser = argparse.ArgumentParser(description=stage.replace('_', ' '))
    parser.add_argument('--model', default=default_model)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--tensor-parallel', type=int, default=8)
    parser.add_argument('--pipeline-parallel', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-model-len', type=int, default=default_length)
    parser.add_argument('--max-tokens', type=int, default=4096)
    parser.add_argument('--temperature', type=float, default=0.6)
    parser.add_argument('--top-p', type=float, default=0.9)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--executor', choices=['ray', 'mp'], default='ray')
    parser.add_argument('--drop-flagged', action='store_true',
                        help='Remove text-answerable questions, quality scores below 3, or rejected repairs.')
    args = parser.parse_args()
    if args.drop_flagged and stage not in ['screen', 'assess_quality', 'repair_annotations']:
        parser.error('--drop-flagged applies to screening, quality assessment, or repair')
    records = read_records(args.input)
    if args.limit is not None:
        records = records[:args.limit]
    output = Path(args.output)
    if output.exists():
        raise FileExistsError('Choose a new output file: ' + str(output))
    output.parent.mkdir(parents=True, exist_ok=True)

    from vllm import LLM, SamplingParams
    from tqdm import tqdm

    llm = LLM(model=args.model, tensor_parallel_size=args.tensor_parallel,
              pipeline_parallel_size=args.pipeline_parallel,
              distributed_executor_backend=args.executor, trust_remote_code=True,
              max_model_len=args.max_model_len, gpu_memory_utilization=0.90,
              dtype='bfloat16', enable_expert_parallel=True, enforce_eager=True,
              enable_chunked_prefill=False)
    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(temperature=args.temperature, top_p=args.top_p,
                              max_tokens=args.max_tokens)
    with output.open('x', encoding='utf-8') as stream:
        for start in tqdm(range(0, len(records), args.batch_size), desc=stage):
            batch = copy.deepcopy(records[start:start + args.batch_size])
            prompts, targets = [], []
            for record in batch:
                if stage == 'generate':
                    prompts.append(build_prompt(record, tokenizer))
                    targets.append(record)
                else:
                    for qa in record['generated_qa']:
                        target = question_content(qa)
                        prompt = build_prompt(target, tokenizer) if stage == 'screen' else build_prompt(record, target, tokenizer)
                        prompts.append(prompt)
                        targets.append(qa)
            responses = llm.generate(prompts, sampling) if prompts else []
            if len(responses) != len(targets):
                raise RuntimeError('Model response count does not match input count')
            for target, response in zip(targets, responses):
                text = response.outputs[0].text
                try:
                    if stage == 'generate':
                        questions = parse_response(text)
                        if not isinstance(questions, list):
                            raise ValueError('Expected a JSON array of questions')
                        target['generated_qa'] = questions
                    else:
                        update_question(stage, target, text)
                except (ValueError, KeyError, TypeError, AttributeError) as error:
                    target.setdefault('processing_errors', {})[stage] = {'error': str(error), 'response': text}
            for record in batch:
                if args.drop_flagged:
                    def keep(qa):
                        if stage in qa.get('processing_errors', {}):
                            return False
                        if stage == 'screen':
                            return qa['screening']['is_leaky'] is False
                        if stage == 'assess_quality':
                            return qa['quality']['score'] == 3
                        return qa['repair']['score'] == 1
                    record['generated_qa'] = [qa for qa in record['generated_qa'] if keep(qa)]
                    if not record['generated_qa']:
                        continue
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()


if __name__ == '__main__':
    raise SystemExit('Run a stage module; see data_construction/README.md.')
