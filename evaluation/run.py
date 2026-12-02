import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from .benchmarks import NAMES, get_benchmark
from .models import FAMILIES
from .score import DEFAULT_ANNOTATIONS, load_predictions, score_predictions


def arguments(family=None, default_model=None, **defaults):
    parser = argparse.ArgumentParser(description='Evaluate models on PunctumOmni-Bench or external benchmarks.')
    parser.add_argument('--model', required=default_model is None, default=default_model,
                        help='Model name, Hugging Face model ID, or local checkpoint path')
    if family is None:
        parser.add_argument('--family', choices=FAMILIES, required=True)
    else:
        parser.add_argument('--family', choices=(family,), default=family, help=argparse.SUPPRESS)
    parser.add_argument('--benchmark', choices=NAMES, default='punctumomni')
    parser.add_argument('--annotations', help='Override the bundled benchmark annotations')
    parser.add_argument('--video-dir', required=True, help='Benchmark video directory')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--prompt-style', choices=('detailed', 'simple'), default='detailed',
                        help='Simple is available only for PunctumOmni-Bench')
    parser.add_argument('--gpus', type=int, default=1, help='Total number of GPUs to use')
    parser.add_argument('--gpus-per-model', type=int, default=1, help='GPUs for each model copy')
    parser.add_argument('--max-frames', type=int, default=64)
    parser.add_argument('--max-new-tokens', type=int, help='Override the model generation length')
    parser.add_argument('--limit', type=int, help='Evaluate only the first N questions for a quick check')
    parser.add_argument('--resume', action='store_true', help='Continue an interrupted run')
    parser.add_argument('--worker', type=int, help=argparse.SUPPRESS)
    parser.set_defaults(**defaults)
    return parser.parse_args()


def prepare_samples(args):
    benchmark = get_benchmark(args.benchmark)
    args.annotations = args.annotations or str(benchmark.DEFAULT_ANNOTATIONS)
    samples = benchmark.load_annotations(args.annotations, args.video_dir)
    if args.limit is not None:
        samples = samples[:args.limit]
    for sample in samples:
        if not Path(sample['video_path']).is_file():
            raise FileNotFoundError(sample['video_path'])
        sample['prompt'] = benchmark.build_prompt(sample['Question'], sample['Choice'], args.prompt_style)
    return samples


def run_worker(args, samples, model_loader=None):
    import torch
    from .models import load_model

    workers = args.gpus // args.gpus_per_model
    output = Path(args.output_dir)
    worker_dir = output / 'predictions' / 'worker_{}'.format(args.worker)
    worker_dir.mkdir(parents=True, exist_ok=True)
    completed = set(json.loads((output / 'completed.json').read_text()))
    assigned = [s for index, s in enumerate(samples)
                if index % workers == args.worker and s['question_id'] not in completed]
    if not assigned:
        return
    loader = model_loader or load_model
    predictor = loader(args.model, args.family, args.max_frames, args.max_new_tokens)

    # Flush each response so an interrupted run can continue without repeating it.
    with (worker_dir / 'predictions.jsonl').open('a', encoding='utf-8') as stream:
        for sample in assigned:
            start = time.monotonic()
            row = {'question_id': sample['question_id'], 'status': 'success'}
            try:
                row['model_answer'] = predictor.predict(sample)
                if not isinstance(row['model_answer'], str):
                    raise TypeError('Expected a text response')
            except Exception as error:
                row.update(status='failed', model_answer='', error=str(error))
                traceback.print_exc()
            row['seconds'] = round(time.monotonic() - start, 3)
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
            print('{}: {}'.format(sample['question_id'], row['status']), flush=True)
            gc.collect()
            torch.cuda.empty_cache()


def launch_workers(args, model_path, entrypoint='evaluation.run'):
    import torch

    available = torch.cuda.device_count()
    if available < args.gpus:
        raise ValueError('Requested {} GPUs, but {} are visible'.format(args.gpus, available))
    if args.family == 'minicpm' and args.gpus_per_model != 1:
        raise ValueError('MiniCPM uses one GPU per model copy')
    amd = torch.version.hip is not None
    visibility = ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES') if amd else ('CUDA_VISIBLE_DEVICES',)
    visible = next((os.environ[key].split(',') for key in visibility if os.environ.get(key)),
                   [str(index) for index in range(available)])
    output = Path(args.output_dir)
    children, logs = [], []
    try:
        for rank in range(args.gpus // args.gpus_per_model):
            devices = visible[rank * args.gpus_per_model:(rank + 1) * args.gpus_per_model]
            env = dict(os.environ)
            if amd:
                env['ROCR_VISIBLE_DEVICES'] = ','.join(devices)
                env.pop('HIP_VISIBLE_DEVICES', None)
                env.pop('CUDA_VISIBLE_DEVICES', None)
            else:
                env['CUDA_VISIBLE_DEVICES'] = ','.join(devices)
            for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'):
                env.pop(key, None)
            log = (output / 'worker_{}.log'.format(rank)).open('a')
            logs.append(log)
            command = [sys.executable, '-m', entrypoint, '--model', model_path]
            for key in ('family', 'benchmark', 'annotations', 'video_dir', 'output_dir', 'prompt_style',
                        'gpus', 'gpus_per_model', 'max_frames', 'max_new_tokens', 'limit'):
                value = getattr(args, key)
                if value is not None:
                    command.extend(['--' + key.replace('_', '-'), str(value)])
            command.extend(['--worker', str(rank)])
            if args.resume:
                command.append('--resume')
            children.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
            print('Worker {}: GPUs {} (log: {})'.format(rank, ','.join(devices), log.name), flush=True)
        codes = [child.wait() for child in children]
        if any(codes):
            raise RuntimeError('A worker stopped. Check worker logs in ' + str(output))
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for log in logs:
            log.close()


def evaluate(args, model_loader=None, entrypoint='evaluation.run'):
    if args.gpus < 1 or args.gpus_per_model < 1 or args.gpus % args.gpus_per_model:
        raise ValueError('--gpus must be a positive multiple of --gpus-per-model')
    if args.max_frames < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError('--max-frames and --limit must be positive')
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        raise ValueError('--max-new-tokens must be positive')
    samples = prepare_samples(args)
    if args.worker is not None:
        return run_worker(args, samples, model_loader=model_loader)

    from .models import resolve_model

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    settings = {key: getattr(args, key) for key in (
        'model', 'family', 'benchmark', 'prompt_style', 'max_frames', 'max_new_tokens', 'limit',
    )}
    settings['annotations_sha256'] = hashlib.sha256(Path(args.annotations).read_bytes()).hexdigest()
    settings['video_dir'] = str(Path(args.video_dir).resolve())
    config = output / 'settings.json'
    if config.exists():
        if not args.resume:
            raise ValueError('Output directory already contains a run. Use --resume or a new directory.')
        if json.loads(config.read_text()) != settings:
            raise ValueError('Resume settings differ from the saved run. Use a new output directory.')
    else:
        if list(output.rglob('predictions.jsonl')):
            raise ValueError('Output directory already contains predictions. Use a new directory.')
        config.write_text(json.dumps(settings, indent=2) + '\n')
    completed = []
    if args.resume and list((output / 'predictions').rglob('predictions.jsonl')):
        saved = load_predictions([output / 'predictions'], {s['question_id'] for s in samples})
        completed = [qid for qid, row in saved.items() if row['success']]
    (output / 'completed.json').write_text(json.dumps(completed) + '\n')
    resolved = resolve_model(args.model)
    print('Evaluating {} questions on {} with the {} prompt.'.format(len(samples), args.benchmark, args.prompt_style), flush=True)
    if entrypoint == 'evaluation.run':
        launch_workers(args, resolved)
    else:
        launch_workers(args, resolved, entrypoint=entrypoint)
    predictions = load_predictions([output / 'predictions'], {s['question_id'] for s in samples})
    result, scored = score_predictions(samples, predictions, args.benchmark)
    (output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    with (output / 'parsed_predictions.jsonl').open('w') as stream:
        for sample in scored:
            stream.write(json.dumps(sample, ensure_ascii=False) + '\n')
    print(json.dumps({'coverage': result['coverage'], 'percentages': result['percentages']}, indent=2))
    if result['coverage']['failed']:
        raise RuntimeError('Some questions failed. Check worker logs, then rerun with --resume.')


def main():
    evaluate(arguments())


if __name__ == '__main__':
    main()
