import re
from .qa import ROOT, read_annotations, sample_row, require_default_prompt
from .cgbench import parse_prediction
from ..parsing import time_to_seconds

DEFAULT_ANNOTATIONS = ROOT / 'mmou' / 'MMOU_TEST_MINI.json'
METRIC_NAMES = ('accuracy', 'mIoU', 'IoU@0.3', 'IoU@0.5', 'IoU@0.7')
EXCLUDED_QUESTION_IDS = ('f9cac606-9a11-4e0d-9821-b7b0227aa090', '31e0cbb2-cc52-4592-9d5f-5eb033f580dc', '4b6e2c72-97e0-4d20-80e3-29e1765597cc', '654f2cb3-bdff-43eb-a292-b290a4a43f90', '9005a87e-4587-4ea5-987e-e5c0693d8ef4', 'a99f9cb3-263b-4ab5-b002-cd3209df57be', 'e4d8a39f-6b4d-474b-9dd6-38c152a0c1ab', '1091bfdf-47ac-413c-8a67-27f0413b3160', '5fa77dde-2226-4342-b789-489505bdfbad', '7a37a756-5d37-439a-9e3a-5aa4760889e6', 'fae253ae-cd61-460e-b058-a3953114ec54')
PROMPT = """
            You must answer the multiple-choice question using the video and audio.

            QUESTION:
            {question}

            OPTIONS:
            {options}

            STRICT OUTPUT RULES:
            - Your response MUST contain exactly 2 lines.
            - Line 1 MUST be exactly in this format:
            Evidence: [MM:SS - MM:SS]
            - Line 2 MUST be exactly in this format:
            Answer: X
            - X MUST be exactly one uppercase letter: A, B, C, D, E, F, G, H, I, or J.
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
    require_default_prompt(prompt_style)
    return PROMPT.format(question=question, options='\n'.join(choices))


def load_annotations(path, video_dir=None):
    samples = []
    for row in read_annotations(path):
        if row['question_id'] in EXCLUDED_QUESTION_IDS:
            continue
        video_id = re.search(r'[?&]v=([A-Za-z0-9_-]+)', row['video_url']).group(1)
        choices = ['{}. {}'.format(letter, row['options'][letter]) for letter in 'ABCDEFGHIJ' if letter in row['options']]
        sample = sample_row(row, row['question_id'], row['question'], choices,
                            row['correct_option_letter'], video_dir, video_id + '.mp4')
        sample.update(gt_start=time_to_seconds(row['start_time']), gt_end=time_to_seconds(row['end_time']))
        samples.append(sample)
    return samples


def evaluate(records):
    scored = []
    for row in records:
        answer, start, end = parse_prediction(row['model_answer'])
        iou = 0.0
        if start is not None:
            start, end = sorted((start, end))
            gs, ge = sorted((row['gt_start'], row['gt_end']))
            overlap = max(0.0, min(ge, end) - max(gs, start))
            union = ge - gs + end - start - overlap
            if end - start > 1e-9 and union > 1e-9:
                iou = overlap / union
        scored.append(dict(row, pred_answer=answer, pred_start=start, pred_end=end,
                           is_correct=answer == row['Answer'].upper(), iou=iou))
    correct = sum(row['is_correct'] for row in scored)
    metrics = {'total': len(scored), 'correct': correct, 'accuracy': correct / len(scored),
               'mIoU': sum(row['iou'] for row in scored) / len(scored)}
    for threshold in (0.3, 0.5, 0.7):
        metrics['IoU@{}'.format(threshold)] = sum(row['iou'] >= threshold for row in scored) / len(scored)
    return metrics, scored
