import re
from pathlib import Path

from ..metrics import temporal_iou

DEFAULT_ANNOTATIONS = Path(__file__).resolve().parents[2] / 'data' / 'nextgqa' / 'test.parquet'
METRIC_NAMES = ('accuracy', 'mIoU', 'R@0.3', 'R@0.5', 'R@0.7')

DETAILED_PROMPT = """
            You must answer the multiple-choice question using the video.

            QUESTION:
            {question}

            OPTIONS:
            {choices}

            STRICT OUTPUT RULES:
            - Your response MUST contain exactly 2 lines.
            - Line 1 MUST be exactly in this format:
            Evidence: [MM:SS - MM:SS]
            - Line 2 MUST be exactly in this format:
            Answer: X
            - X MUST be exactly one uppercase letter: A, B, C, D, or E.
            - Use square brackets [ ] around the timestamps.
            - Use the exact separator " - " between the timestamps.
            - Do NOT use parentheses ( ).
            - Do NOT use quotation marks.
            - Do NOT write anything before "Evidence:".
            - Do NOT write anything after the answer letter.
            - Do NOT provide explanations.
            - Do NOT provide multiple evidence timestamps.
            - Do NOT provide multiple answers.
            - Do NOT add markdown, bullets, or extra whitespace.

            Your entire response MUST match this exact pattern:

            Evidence: [MM:SS - MM:SS]
            Answer: X

            For example, if the evidence is from 00:00 to 01:49 and the correct answer is A, your response MUST be:

            Evidence: [00:00 - 01:49]
            Answer: A

            Now answer the question.
            """

def build_prompt(question, choices, prompt_style='detailed'):
    if prompt_style != 'detailed':
        raise ValueError('NExT-GQA supports only the detailed prompt')
    return DETAILED_PROMPT.format(question=question, choices='\n'.join(choices))


def load_annotations(path, video_dir=None):
    import pyarrow.parquet as parquet

    samples = []
    for index, row in enumerate(parquet.read_table(path).to_pylist()):
        candidates = [str(option) for option in row['candidates']]
        answer_text = str(row['answer']).strip()
        answer = next((chr(65 + i) for i, option in enumerate(candidates)
                       if option.strip() == answer_text), None)
        choices = ['{}. {}'.format(chr(65 + i), option) for i, option in enumerate(candidates)]
        sample = dict(row)
        sample.update(
            question_id='nextgqa_{}'.format(index),
            Question=str(row['question']), Choice=choices, Answer=answer,
            answer=answer, answer_text=answer_text,
            solution=[[str(value) for value in interval] for interval in row['solution']],
        )
        sample['prompt'] = build_prompt(sample['Question'], choices)
        if video_dir is not None:
            sample['video_path'] = str(Path(video_dir) / row['video'])
        samples.append(sample)
    return samples


def parse_prediction(response):
    text = '' if response is None else str(response).strip()
    patterns = [
        r"\bcorrect\s+choice\s+is\s*[:\-]?\s*([A-E])\b",
        r"\bcorrect\s+choice\s*[:：]\s*([A-E])\b",
        r"\bcorrect\s+answer\s+is\s*[:\-]?\s*([A-E])\b",
        r"\bcorrect\s+answer\s*[:：]\s*([A-E])\b",
        r"\banswer\s+is\s*[:\-]?\s*([A-E])\b",
        r"\banswer\s*[:：]\s*([A-E])\b",
        r"\bchoice\s*[:：]\s*([A-E])\b",
        r"\bchoice\s+([A-E])\b",
    ]
    answer = None
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            answer = match.group(1).upper()
            break
    if answer is None:
        letters = list(re.finditer(r'\b([A-E])\b', text[-300:], re.IGNORECASE))
        if letters:
            answer = letters[-1].group(1).upper()

    # NExT-GQA accepts decimal seconds and rejects reversed intervals.
    pattern = (r'\[?\s*(\d{1,3}):(\d{2}(?:\.\d+)?)\s*[-–—]\s*'
               r'(\d{1,3}):(\d{2}(?:\.\d+)?)\s*\]?')
    for match in re.finditer(pattern, text, re.IGNORECASE):
        start = int(match.group(1)) * 60.0 + float(match.group(2))
        end = int(match.group(3)) * 60.0 + float(match.group(4))
        if end >= start:
            return answer, start, end
    return answer, None, None


def evaluate(records):
    scored = []
    for sample in records:
        sample = dict(sample)
        answer, start, end = parse_prediction(sample['model_answer'])
        intervals = [[float(start), float(end)] for start, end in sample['solution']]
        intervals = [interval for interval in intervals if interval[1] >= interval[0]]
        iou = None
        if start is not None and intervals:
            iou = max(temporal_iou(start, end, *interval) for interval in intervals)
        sample.update(
            pred_answer=answer, pred_start=start, pred_end=end,
            is_correct=answer is not None and answer == sample['Answer'], iou=iou,
        )
        scored.append(sample)

    answer_evaluated = sum(
        s['pred_answer'] is not None and s['Answer'] in ('A', 'B', 'C', 'D', 'E')
        for s in scored
    )
    ious = [s['iou'] for s in scored if s['iou'] is not None]
    correct = sum(s['is_correct'] for s in scored)
    # Retain the parsed-response denominators used in the reported experiments.
    metrics = {
        'total': len(scored), 'correct': correct,
        'accuracy': correct / answer_evaluated if answer_evaluated else 0.0,
        'mIoU': sum(ious) / len(ious) if ious else 0.0,
        'answer_evaluated': answer_evaluated,
        'answer_unparsed': len(scored) - answer_evaluated,
        'timestamp_evaluated': len(ious),
        'timestamp_unparsed': len(scored) - len(ious),
    }
    for threshold in (0.3, 0.5, 0.7):
        metrics['R@{}'.format(threshold)] = sum(iou >= threshold for iou in ious) / len(ious) if ious else 0.0
    return metrics, scored
