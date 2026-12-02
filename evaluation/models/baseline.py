import argparse
import ast
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

from ..dataset import load_annotations
from ..metrics import temporal_iou
from ..parsing import parse_prediction, time_to_seconds
from .native import EXTERNAL, source_constant, source_functions

ROOT = Path(__file__).resolve().parents[2]
TASKS = {'chronus': ('grounding', 'mcq'), 'timer1': ('grounding', 'mcq'),
         'timelens': ('grounding',), 'videochatr1': ('gqa',),
         'omnivideo': ('mcq',), 'omniagent': ('MCQ', 'TR')}
CHECKPOINTS = {'chronus': 'ChronusOmni', 'timer1': 'Time-R1-7B', 'timelens': 'TimeLens-7B',
               'videochatr1': 'VideoChat-R1_7B', 'omnivideo': 'OmniVideo-7B_Qwen2.5-Omni',
               'omniagent': 'OmniAgent-RL-7B'}


def arguments(name):
    parser = argparse.ArgumentParser(description='Evaluate {} on PunctumOmni-Bench'.format(name))
    parser.add_argument('--model', default='checkpoints/' + CHECKPOINTS[name])
    parser.add_argument('--annotations', default=str(ROOT / 'data/PunctumOmni-Bench/test.json'))
    parser.add_argument('--video-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--task', choices=TASKS[name], default=TASKS[name][0])
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--score-only', action='store_true')
    parser.add_argument('--worker', type=int, help=argparse.SUPPRESS)
    return parser.parse_args()


def samples(args):
    rows = load_annotations(args.annotations, args.video_dir)
    if args.limit is not None:
        rows = rows[:args.limit]
    for row in rows:
        row['options'] = [re.sub(r'^\s*[A-D][.)：:]\s*', '', choice) for choice in row['Choice']]
    return rows


def prompt(name, task, row):
    question = row['Question']
    if name == 'chronus':
        if task == 'grounding':
            return 'At which time interval can we find "' + question + '" taking place in the video? Give the timestamps in the fromat: From second{} to second{}.'
        return question + '\n' + '\n'.join(chr(65+i)+'. '+v for i, v in enumerate(row['options'])) + '\nAnswer with the option letter only.'
    if name == 'timelens':
        return "You are given a video with multiple frames. The numbers before each video frame indicate its sampling timestamp (in seconds). Please find the visual event described by the sentence '{}', determining its starting and ending times. The format should be: 'The event happens in <start time> - <end time> seconds'.".format(question)
    if name == 'videochatr1':
        template = source_constant(EXTERNAL / 'VideoChat-R1/Videochat-R1/src_eval/eval_prompts.py', 'GQA_THINK_ANSWER_GLUE')
        return template.replace('[QUESTION]', question).replace('[OPTION]', str(row['options']))
    return row['prompt']


def saved_predictions(output):
    saved = {}
    for path in sorted((output / 'predictions').glob('worker_*/predictions.jsonl')):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if saved.get(row['question_id'], {}).get('status') != 'success':
                saved[row['question_id']] = row
    return saved


def parse(name, task, text):
    if name == 'chronus':
        if task == 'mcq':
            return text.strip()[:1].upper(), []
        values = re.findall(r'(\d+\.?\d*)', text)
        return '', [[float(values[0]), float(values[-1])]] if len(values) >= 2 else []
    if name == 'timelens':
        functions = source_functions(EXTERNAL / 'TimeLens/timelens/utils.py', {'extract_time'})
        return '', functions['extract_time'](text)[:1]
    if name == 'timer1':
        if task == 'mcq':
            matches = re.findall(r'\(([A-Z])\)', text)
            return matches[-1] if matches else text[:1], []
        functions = source_functions(EXTERNAL / 'Time-R1/demo.py', {'extract_answer'})
        a, b = functions['extract_answer'](text)
        return '', [[a, b]] if a is not None and b is not None else []
    if name == 'videochatr1':
        functions = source_functions(EXTERNAL / 'VideoChat-R1/Videochat-R1/src_eval/evaluate_gqa.py',
                                     {'merge_intervals', 'compute_iou', 'extract_characters_regex', 'is_valid_two_d_list_format'})
        answer = re.search(r'<answer>(.*?)</answer>', text, re.S)
        answer = functions['extract_characters_regex'](answer.group(1)) if answer else ''
        evidence = re.search(r'<glue>(.*?)</glue>', text, re.S)
        spans = ast.literal_eval(evidence.group(1)) if evidence and functions['is_valid_two_d_list_format'](evidence.group(1)) else []
        return answer, spans
    if name == 'omniagent':
        if task == 'MCQ':
            return text.strip().upper(), []
        spans = json.loads(text)
        if len(spans) == 2 and all(isinstance(v, (int, float)) for v in spans):
            spans = [spans]
        return '', spans
    answer, a, b = parse_prediction(text)
    return answer, [[a, b]] if a is not None and b is not None else []


def interval_set_iou(spans, reference):
    merged = []
    try:
        ordered = sorted((float(a), float(b)) for a, b in spans)
    except (ValueError, TypeError):
        return 0.0
    for a, b in ordered:
        if not math.isfinite(a) or not math.isfinite(b) or b <= a:
            return 0.0
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    a, b = reference
    intersection = sum(max(0, min(e, b)-max(s, a)) for s, e in merged)
    union = sum(e-s for s, e in merged) + b-a-intersection
    return intersection / union if union > 0 else 0.0


def score(name, args, rows):
    output = Path(args.output_dir)
    saved = saved_predictions(output)
    details = []
    for row in rows:
        record = saved.get(row['question_id'], {})
        answer, spans = '', []
        if record.get('status') == 'success':
            try:
                answer, spans = parse(name, args.task, record['model_answer'])
            except (ValueError, TypeError, SyntaxError, IndexError):
                pass
        reference = [time_to_seconds(row['start_time']), time_to_seconds(row['end_time'])]
        if name == 'videochatr1':
            native = source_functions(EXTERNAL / 'VideoChat-R1/Videochat-R1/src_eval/evaluate_gqa.py',
                                      {'merge_intervals', 'compute_iou'})
            iou = native['compute_iou'](spans, [reference]) if spans else 0.0
        elif name == 'omniagent':
            iou = interval_set_iou(spans, reference)
        else:
            iou = temporal_iou(*spans[0], *reference) if spans else 0.0
        if not math.isfinite(iou) or not 0 <= iou <= 1:
            iou = 0.0
        details.append(dict(question_id=row['question_id'], answer=answer, evidence=spans,
                            correct=answer == row['Answer'], iou=iou))
    n = len(rows)
    metrics = {}
    if args.task in ('mcq', 'MCQ', 'gqa'):
        metrics['accuracy'] = sum(r['correct'] for r in details)/n
    if args.task in ('grounding', 'TR', 'gqa'):
        metrics['mIoU'] = sum(r['iou'] for r in details)/n
    if args.task == 'gqa':
        metrics['joint@0.5'] = sum(r['correct'] and r['iou'] >= .5 for r in details)/n
    coverage = dict(expected=n, successful=sum(saved.get(r['question_id'], {}).get('status') == 'success' for r in rows),
                    failed=sum(saved.get(r['question_id'], {}).get('status') == 'failed' for r in rows),
                    missing=sum(r['question_id'] not in saved for r in rows))
    result = dict(coverage=coverage, metrics=metrics, percentages={k:100*v for k,v in metrics.items()})
    (output / 'metrics.json').write_text(json.dumps(result, indent=2)+'\n')
    (output / 'parsed_predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in details))
    print(json.dumps(result, indent=2))
    return result


def worker(name, args, rows):
    output = Path(args.output_dir)
    assigned = [row for i, row in enumerate(rows) if i % args.gpus == args.worker]
    done = set(json.loads((output / 'completed.json').read_text()))
    assigned = [row for row in assigned if row['question_id'] not in done]
    if not assigned:
        return
    folder = output / 'predictions' / ('worker_' + str(args.worker))
    folder.mkdir(parents=True, exist_ok=True)
    if name == 'omniagent':
        from .omniagent import evaluate_native
        return evaluate_native(args, rows, assigned, folder)
    module = importlib.import_module('evaluation.models.' + name)
    if name == 'timer1':
        backend = module.Predictor(args.model, rows, args.task)
    else:
        backend = getattr(module, 'Predictor', getattr(module, 'Adapter', None))(args.model)
    with (folder / 'predictions.jsonl').open('a') as stream:
        for row in assigned:
            start = time.monotonic()
            record = dict(question_id=row['question_id'], status='success')
            try:
                row = dict(row, prompt=prompt(name, args.task, row))
                record['model_answer'] = backend.inference(row)
            except Exception as error:
                record.update(status='failed', model_answer='', error=str(error))
                traceback.print_exc()
            record['seconds'] = round(time.monotonic()-start, 3)
            stream.write(json.dumps(record)+'\n'); stream.flush()
            print(record['question_id'], record['status'], flush=True)
            import torch
            torch.cuda.empty_cache()


def main(name):
    args = arguments(name)
    if args.gpus < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError('GPU count and limit must be positive')
    rows = samples(args)
    if args.worker is not None:
        return worker(name, args, rows)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if args.score_only:
        return score(name, args, rows)
    settings = dict(model=str(Path(args.model).resolve()), task=args.task, baseline=name,
                    video_dir=str(Path(args.video_dir).resolve()), limit=args.limit,
                    annotations_sha256=hashlib.sha256(Path(args.annotations).read_bytes()).hexdigest())
    config = output / 'settings.json'
    if config.exists():
        if not args.resume or json.loads(config.read_text()) != settings:
            raise ValueError('Use a new output directory, or --resume with matching settings')
    else:
        if list(output.rglob('predictions.jsonl')):
            raise ValueError('Output already contains predictions; use a new directory')
        config.write_text(json.dumps(settings, indent=2)+'\n')
    args.model = settings['model']
    if not (Path(args.model) / 'config.json').is_file():
        raise FileNotFoundError('Download the checkpoint following docs/models/' + name + '.md')
    for row in rows:
        if not Path(row['video_path']).is_file():
            raise FileNotFoundError(row['video_path'])
    saved = saved_predictions(output) if args.resume else {}
    (output / 'completed.json').write_text(json.dumps([k for k,v in saved.items() if v['status']=='success']))
    import torch
    if torch.cuda.device_count() < args.gpus:
        raise ValueError('Requested more GPUs than are visible')
    key = 'ROCR_VISIBLE_DEVICES' if torch.version.hip else 'CUDA_VISIBLE_DEVICES'
    visible = os.environ.get(key, ','.join(str(i) for i in range(torch.cuda.device_count()))).split(',')
    processes, logs = [], []
    try:
        for rank in range(args.gpus):
            env = dict(os.environ)
            for variable in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'):
                env.pop(variable, None)
            env[key] = visible[rank]
            log = (output / ('worker_' + str(rank) + '.log')).open('a'); logs.append(log)
            command = [sys.executable, '-m', 'evaluation.models.' + name,
                       '--model', args.model, '--annotations', args.annotations,
                       '--video-dir', args.video_dir, '--output-dir', args.output_dir,
                       '--task', args.task, '--gpus', str(args.gpus), '--worker', str(rank)]
            if args.limit is not None:
                command += ['--limit', str(args.limit)]
            processes.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
        codes = [p.wait() for p in processes]
        result = score(name, args, rows)
        if any(codes) or result['coverage']['failed'] or result['coverage']['missing']:
            raise RuntimeError('Incomplete evaluation; inspect worker logs and continue with --resume')
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for log in logs:
            log.close()
