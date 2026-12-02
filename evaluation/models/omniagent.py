import json
import os
from pathlib import Path
import subprocess
import sys

from .native import EXTERNAL


def evaluate_native(args, rows, assigned, folder):
    source = EXTERNAL / 'OmniAgent'
    entry = source / 'demo/omniagent_eval.py'
    if not entry.is_file():
        raise FileNotFoundError('Follow docs/models/omniagent.md to prepare the official evaluator')
    inputs = []
    for row in rows:
        question = row['Question']
        if args.task == 'TR':
            question = 'What are all the time ranges corresponding to the text query: "' + question + '"?'
        from ..parsing import time_to_seconds
        reference = [[time_to_seconds(row['start_time']), time_to_seconds(row['end_time'])]]
        inputs.append(dict(video=str(Path(row['video_path']).resolve()), question_type=args.task,
                           question=question, options=row['Choice'] if args.task == 'MCQ' else [],
                           answer=row['Answer'] if args.task == 'MCQ' else json.dumps(reference),
                           data_source='PunctumOmni-Bench', extra_info={'question_id': row['question_id']}))
    dataset = folder / 'inputs.jsonl'
    dataset.write_text(''.join(json.dumps(r)+'\n' for r in inputs))
    selected = {r['question_id'] for r in assigned}
    indices = [str(i) for i,r in enumerate(rows) if r['question_id'] in selected]
    native_output = (folder / 'native').resolve()
    env = dict(os.environ)
    for key, directory in (('VIDEO_ENV_TMP_DIR', native_output/'media_tmp'), ('TMPDIR', native_output/'tmp')):
        directory.mkdir(parents=True, exist_ok=True)
        env[key] = str(directory)
    env['PYTHONPATH'] = os.pathsep.join(str(p) for p in
        (source, source/'qwen-omni-utils/src', source/'qwen-vl-utils/src')) + os.pathsep + env.get('PYTHONPATH', '')
    env.setdefault('FORCE_QWENVL_VIDEO_READER', 'torchvision')
    command = [sys.executable, str(entry.resolve()), '--model_path', args.model,
               '--dataset_jsonl', str(dataset.resolve()), '--output_dir', str(native_output),
               '--gpu_ids', '0', '--sample_indices', ','.join(indices),
               '--max_steps', '32', '--max_frames_len', '60', '--max_audio_len', '300',
               '--max_clip_len', '60', '--temperature', '1.0', '--top_p', '0.95', '--top_k', '20',
               '--dynamic_step', '--gpu_memory_utilization', '0.85',
               '--trace_export_dir', str(native_output/'traces')]
    result = subprocess.run(command, env=env, cwd=str(source))
    path = native_output / 'results.jsonl'
    saved = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line); index = int(r['sample_index'])
            if saved.get(index, {}).get('status') != 'ok':
                saved[index] = r
    with (folder/'predictions.jsonl').open('a') as stream:
        for index, record in saved.items():
            if rows[index]['question_id'] not in selected:
                continue
            stream.write(json.dumps(dict(question_id=rows[index]['question_id'],
                status='success' if record.get('status') == 'ok' else 'failed',
                model_answer=record.get('final_answer', '') if isinstance(record.get('final_answer', ''), str) else json.dumps(record['final_answer']),
                error=record.get('error', '')))+'\n')
    if result.returncode:
        raise RuntimeError('Native OmniAgent evaluator failed; inspect worker log')


def main():
    from .baseline import main as evaluate
    evaluate('omniagent')


if __name__ == '__main__':
    main()
