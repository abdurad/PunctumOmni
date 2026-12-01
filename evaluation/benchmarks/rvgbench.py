from collections import defaultdict
import json
import math
from pathlib import Path
import re

from ..metrics import temporal_iou

DEFAULT_ANNOTATIONS = Path(__file__).resolve().parents[2] / 'data' / 'rvgbench' / 'annotations.jsonl'
METRIC_NAMES = ('mIoU', 'IoU@0.3', 'IoU@0.5', 'IoU@0.7')

DETAILED_PROMPT = """You must identify the temporal evidence that answers the question using the video and audio.

QUESTION:
{question}

STRICT OUTPUT RULES:
- Your response MUST contain exactly 1 line.
- Use exactly this format:
Evidence: [MM:SS - MM:SS]
- Use square brackets around the timestamps.
- Use the exact separator " - ".
- Do NOT provide explanations.
- Do NOT provide multiple evidence timestamps.
- Do NOT add markdown or any other text.

Now identify the evidence for the question.
"""


def build_prompt(question, choices=None, prompt_style='detailed'):
    if prompt_style != 'detailed':
        raise ValueError('RVG-Bench supports only the detailed evidence-only prompt')
    return DETAILED_PROMPT.replace('{question}', question)


def load_annotations(path, video_dir=None):
    with Path(path).open(encoding='utf-8') as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    samples = []
    for row in records:
        sample = dict(row)
        sample.update(question_id=row['sample_id'], Question=row['question'], Choice=[])
        sample['prompt'] = build_prompt(sample['Question'])
        if video_dir is not None:
            sample['video_path'] = str(Path(video_dir) / row['video'])
        samples.append(sample)
    return samples


def parse_prediction(response):
    stamp = r'\d+:[0-5]\d(?:\.\d+)?'
    matches = re.findall(r'(?<![\d:])(' + stamp + r')\s*(?:[-–—,]|to)\s*(' + stamp + r')(?![\d:])', response, re.I)
    def seconds(value):
        minutes, seconds = value.split(':')
        return 60 * int(minutes) + float(seconds)
    intervals = {(seconds(start), seconds(end)) for start, end in matches}
    if len(intervals) != 1:
        return None, None
    start, end = next(iter(intervals))
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        return None, None
    return start, end


def aggregate(samples):
    count = len(samples)
    metrics = {'total': count, 'mIoU': math.fsum(s['iou'] for s in samples) / count}
    metrics.update({'IoU@{}'.format(t): sum(s['iou'] >= t for s in samples) / count for t in (0.3, 0.5, 0.7)})
    return metrics


def evaluate(records):
    scored = []
    for sample in records:
        sample = dict(sample)
        start, end = parse_prediction(sample['model_answer'])
        sample.update(pred_start=start, pred_end=end,
                      iou=temporal_iou(start, end, sample['start_sec'], sample['end_sec']))
        scored.append(sample)
    metrics = aggregate(scored)
    metrics['valid_predictions'] = sum(s['pred_start'] is not None for s in scored)
    metrics['breakdowns'] = {}
    for field in ('category', 'required_modality', 'source'):
        groups = defaultdict(list)
        for sample in scored:
            groups[sample[field]].append(sample)
        metrics['breakdowns'][field] = {key: aggregate(rows) for key, rows in groups.items()}
    return metrics, scored
