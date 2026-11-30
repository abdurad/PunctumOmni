from collections import defaultdict

from .parsing import parse_prediction, time_to_seconds


def temporal_iou(pred_start, pred_end, gt_start, gt_end):
    if any(value is None for value in (pred_start, pred_end, gt_start, gt_end)):
        return 0.0
    if pred_end <= pred_start or gt_end <= gt_start:
        return 0.0

    intersection = max(0.0, min(pred_end, gt_end) - max(pred_start, gt_start))
    union = (pred_end - pred_start) + (gt_end - gt_start) - intersection
    return intersection / union


def score_samples(records):
    scored = []

    for sample in records:
        sample = dict(sample)
        pred_answer, pred_start, pred_end = parse_prediction(sample['model_answer'])
        gt_start = time_to_seconds(sample['start_time'])
        gt_end = time_to_seconds(sample['end_time'])

        iou = temporal_iou(pred_start, pred_end, gt_start, gt_end)
        correct = pred_answer == sample['Answer']

        sample.update({
            'pred_answer': pred_answer,
            'pred_start': pred_start,
            'pred_end': pred_end,
            'iou': iou,
            'is_correct': correct,
        })
        for threshold in (0.3, 0.5, 0.7):
            sample['joint@{}'.format(threshold)] = correct and iou >= threshold

        scored.append(sample)

    return scored


def overall_metrics(samples):
    total = len(samples)
    correct = sum(sample['is_correct'] for sample in samples)

    metrics = {
        'total': total,
        'correct': correct,
        'accuracy': correct / total,
        'mIoU': sum(sample['iou'] for sample in samples) / total,
    }
    for threshold in (0.3, 0.5, 0.7):
        key = 'joint@{}'.format(threshold)
        metrics[key] = sum(sample[key] for sample in samples) / total

    return metrics


def evaluate(records):
    samples = score_samples(records)
    metrics = overall_metrics(samples)
    metrics['breakdowns'] = {}

    for field in ('question_type', 'modality', 'category'):
        groups = defaultdict(list)
        for sample in samples:
            groups[sample[field]].append(sample)
        metrics['breakdowns'][field] = {
            name: overall_metrics(group)
            for name, group in sorted(groups.items())
        }

    return metrics, samples
