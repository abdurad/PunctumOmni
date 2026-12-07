import math
import re


_FULL_FORMAT = re.compile(
    r"\AEvidence:\s*\[(?P<start>\d{1,2}:\d{2}(?::\d{2})?)\s-\s"
    r"(?P<end>\d{1,2}:\d{2}(?::\d{2})?)\]\s*\n"
    r"Answer:\s*(?P<answer>[A-D])\s*\Z",
    re.IGNORECASE,
)
_LOOSE_INTERVAL = re.compile(
    r"\[\s*(\d{1,2}:\d{2}(?::\d{2})?)\s*-\s*"
    r"(\d{1,2}:\d{2}(?::\d{2})?)\s*\]"
)
_LOOSE_ANSWER = re.compile(r"Answer\s*[:：]?\s*([A-D])\b", re.IGNORECASE)


def _seconds(value):
    parts = [float(part) for part in value.split(':')]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    raise ValueError(f'Unsupported timestamp: {value}')


def parse_evidence_first(completion):
    # Answer and evidence rewards also recognize near-format responses.
    text = (completion or '').strip()
    exact = _FULL_FORMAT.fullmatch(text)
    if exact:
        return exact.group('answer').upper(), [
            _seconds(exact.group('start')), _seconds(exact.group('end')),
        ]
    interval = _LOOSE_INTERVAL.search(text)
    answer = _LOOSE_ANSWER.search(text)
    parsed_interval = None
    if interval:
        parsed_interval = [_seconds(interval.group(1)), _seconds(interval.group(2))]
    return answer.group(1).upper() if answer else None, parsed_interval


def _interval_iou(reference, prediction, eps=1e-9):
    start, end = map(float, prediction)
    ref_start, ref_end = sorted(map(float, reference))
    pred_length = max(0.0, end - start)
    if pred_length <= eps:
        return 0.0
    ref_length = max(0.0, ref_end - ref_start)
    overlap = max(0.0, min(ref_end, end) - max(ref_start, start))
    union = ref_length + pred_length - overlap
    return 0.0 if union <= eps else overlap / union


def _timestamp_aware_iou(target, interval):
    if interval is None:
        return 0.0
    try:
        start, end = map(float, interval)
        ref_start, ref_end = map(float, target['segment'])
        duration = float(target['duration'])
    except (KeyError, TypeError, ValueError, IndexError):
        return 0.0
    if not all(math.isfinite(v) for v in (start, end, ref_start, ref_end, duration)):
        return 0.0
    if duration <= 0.0 or end <= start:
        return 0.0
    iou = _interval_iou([ref_start, ref_end], [start, end])
    start_precision = max(0.0, 1.0 - abs(start - ref_start) / duration)
    end_precision = max(0.0, 1.0 - abs(end - ref_end) / duration)
    return max(0.0, min(1.0, iou * start_precision * end_precision))


# R_an: answer correctness.
def evidence_answer_reward(completions, solutions, problem_types, **kwargs):
    rewards = []
    for completion, target, task in zip(completions, solutions, problem_types):
        answer, _ = parse_evidence_first(completion)
        rewards.append(1.0 if task == 'evidence_gqa' and answer == target['answer'].upper() else 0.0)
    return rewards


# R_ev: temporal IoU with duration-normalized boundary penalties.
def evidence_tiou_reward(completions, solutions, problem_types, **kwargs):
    rewards = []
    for completion, target, task in zip(completions, solutions, problem_types):
        _, interval = parse_evidence_first(completion)
        rewards.append(_timestamp_aware_iou(target, interval) if task == 'evidence_gqa' else 0.0)
    return rewards


# R_jo: answer correctness multiplied by evidence quality.
def evidence_joint_tiou_reward(completions, solutions, problem_types, **kwargs):
    answers = evidence_answer_reward(completions, solutions, problem_types)
    evidence = evidence_tiou_reward(completions, solutions, problem_types)
    return [answer * value for answer, value in zip(answers, evidence)]


# R_fo: compliance with the evidence-first two-line structure.
def evidence_format_reward(completions, problem_types, **kwargs):
    return [
        1.0 if task == 'evidence_gqa' and _FULL_FORMAT.fullmatch((completion or '').strip()) else 0.0
        for completion, task in zip(completions, problem_types)
    ]


reward_funcs_registry = {
    'evidence_answer': evidence_answer_reward,
    'evidence_tiou': evidence_tiou_reward,
    'evidence_joint_tiou': evidence_joint_tiou_reward,
    'evidence_format': evidence_format_reward,
}
