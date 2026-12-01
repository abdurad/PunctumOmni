from collections import defaultdict
import json
import math
from pathlib import Path
import re

from .common import build_av_prompt, evidence_coverage, interval_set_iou, reference_interval

DEFAULT_ANNOTATIONS = Path(__file__).resolve().parents[2] / 'data' / 'evaomni' / 'test_file.json'
METRIC_NAMES = ('accuracy', 'C.G.', 'B.G.', 'Mean', 'Thr@0.3', 'Thr@0.5', 'Thr@0.7')
build_prompt = build_av_prompt


def load_annotations(path, video_dir=None):
    with Path(path).open(encoding='utf-8') as stream:
        records = json.load(stream)
    samples = []
    for row in records:
        sample = dict(row)
        sample.update(question_id=str(row['qa_id']), Question=row['question'],
                      Choice=row['options'].split('\n'), Answer=row['answer'])
        sample['prompt'] = build_prompt(sample['Question'], sample['Choice'])
        if video_dir is not None:
            sample['video_path'] = str(Path(video_dir) / ('{:03d}.mp4'.format(int(row['video_id']))))
        samples.append(sample)
    return samples


def parse_prediction(response):
    answers = set(re.findall(r'(?im)^\s*Answer\s*:\s*([A-H])\b', response))
    matches = re.findall(r'(\d+):([0-5]\d)\s*[-–—,]\s*(\d+):([0-5]\d)', response)
    pairs = {tuple(map(int, match)) for match in matches}
    if len(answers) != 1 or len(pairs) != 1:
        return None, None, None
    a, b, c, d = next(iter(pairs))
    start, end = a * 60 + b, c * 60 + d
    if start >= end:
        return None, None, None
    return next(iter(answers)), start, end


def aggregate(samples):
    return {'total': len(samples), **{
        key: math.fsum(sample['scores'][key] for sample in samples) / len(samples)
        for key in METRIC_NAMES
    }}


def evaluate(records):
    scored = []
    for sample in records:
        sample = dict(sample)
        answer, start, end = parse_prediction(sample['model_answer'])
        allowed = re.findall(r'^\s*([A-Z])\.\s+', sample['options'], re.M)
        valid = answer in allowed and start is not None
        predicted = [[start, end]] if valid else []
        correct = valid and answer == sample['Answer']
        ious, coverage = {}, {}
        # Apply the single predicted interval to both evidence modalities.
        for modality in ('audio', 'visual'):
            reference = [reference_interval(item['time']) for item in sample['evidence'][modality]]
            ious[modality] = interval_set_iou(predicted, reference)
            coverage[modality] = evidence_coverage(predicted, reference)
        mean_iou = (ious['audio'] + ious['visual']) / 2
        scores = {
            'accuracy': float(correct),
            'C.G.': correct * (coverage['audio'] + coverage['visual']) / 2,
            'B.G.': correct * min(ious.values()),
            'Mean': correct * mean_iou,
        }
        scores.update({'Thr@{}'.format(t): float(correct and mean_iou >= t) for t in (0.3, 0.5, 0.7)})
        sample.update(pred_answer=answer, pred_start=start, pred_end=end,
                      valid_prediction=valid, is_correct=correct,
                      audio_iou=ious['audio'], visual_iou=ious['visual'], scores=scores)
        scored.append(sample)
    metrics = aggregate(scored)
    metrics['valid_predictions'] = sum(s['valid_prediction'] for s in scored)
    metrics['invalid_predictions'] = len(scored) - metrics['valid_predictions']
    metrics['breakdowns'] = {}
    for field in ('level', 'capability'):
        groups = defaultdict(list)
        for sample in scored:
            groups[str(sample[field])].append(sample)
        metrics['breakdowns'][field] = {key: aggregate(rows) for key, rows in groups.items()}
    return metrics, scored
