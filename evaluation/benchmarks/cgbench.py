import json
from pathlib import Path
import re

from .common import build_av_prompt, interval_set_iou
from ..parsing import time_to_seconds

DEFAULT_ANNOTATIONS = Path(__file__).resolve().parents[2] / 'data' / 'cgbench' / 'cgbench_mini.json'
METRIC_NAMES = ('accuracy', 'mIoU')
build_prompt = build_av_prompt


def load_annotations(path, video_dir=None):
    with Path(path).open(encoding='utf-8') as stream:
        records = json.load(stream)
    samples = []
    for row in records:
        sample = dict(row)
        sample.update(question_id=str(row['qid']), Question=row['question'],
                      Choice=['{}. {}'.format(chr(65 + i), option)
                              for i, option in enumerate(row['choices'])],
                      Answer=row['right_answer'])
        sample['prompt'] = build_prompt(sample['Question'], sample['Choice'])
        if video_dir is not None:
            sample['video_path'] = str(Path(video_dir) / (row['video_uid'] + '.mp4'))
        samples.append(sample)
    return samples


def parse_prediction(response):
    text = str(response or '').strip()
    match = re.search(r'Answer:\s*([A-J])', text, re.I)
    if match is None:
        match = re.fullmatch(r'\s*([A-J])\s*', text, re.I)
    answer = match.group(1).upper() if match else None
    stamp = r'(\d{1,2}(?::\d{1,2}){1,2}(?:\.\d+)?)'
    match = re.search(r'\[\s*' + stamp + r'\s*(?:-|to|,)\s*' + stamp + r'\s*\]', text)
    if match:
        return answer, time_to_seconds(match.group(1)), time_to_seconds(match.group(2))
    return answer, None, None


def evaluate(records):
    scored = []
    for sample in records:
        sample = dict(sample)
        answer, start, end = parse_prediction(sample['model_answer'])
        predicted = [[start, end]] if start is not None and end >= start else []
        sample.update(pred_answer=answer, pred_start=start, pred_end=end,
                      is_correct=answer == sample['Answer'],
                      iou=interval_set_iou(predicted, sample['clue_intervals']))
        scored.append(sample)
    # The reported CG mIoU was averaged over successful inference outputs.
    evaluated = [sample for sample in scored if sample.get('inference_success', True)]
    metrics = {
        'total': len(scored), 'correct': sum(s['is_correct'] for s in scored),
        'accuracy': sum(s['is_correct'] for s in scored) / len(scored),
        'mIoU': sum(s['iou'] for s in evaluated) / len(evaluated) if evaluated else 0.0,
        'grounding_evaluated': len(evaluated),
        'grounding_excluded_inference_failures': len(scored) - len(evaluated),
    }
    return metrics, scored
