import math
import re

AV_PROMPT = """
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
            - X MUST be exactly one uppercase letter from A to {last_letter}.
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


def build_av_prompt(question, choices, prompt_style='detailed'):
    if prompt_style != 'detailed':
        raise ValueError('This benchmark supports only the detailed prompt')
    options = '\n'.join(choices)
    letters = re.findall(r'^\s*([A-Z])\.\s+', options, re.M)
    if not letters or letters != [chr(65 + i) for i in range(len(letters))]:
        raise ValueError('Expected consecutive option labels beginning at A')
    return AV_PROMPT.format(question=question, options=options, last_letter=letters[-1])


def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def interval_set_iou(predicted, reference):
    predicted, reference = merge_intervals(predicted), merge_intervals(reference)
    intersection = math.fsum(max(0.0, min(pe, re) - max(ps, rs))
                             for ps, pe in predicted for rs, re in reference)
    union = math.fsum(end - start for start, end in merge_intervals(predicted + reference))
    return intersection / union if union else 0.0


def evidence_coverage(predicted, reference):
    hits = sum(any(min(pe, re) > max(ps, rs) for ps, pe in predicted)
               for rs, re in reference)
    return hits / len(reference) if reference else 0.0


def reference_interval(timestamp):
    parts = timestamp.strip('[] ').split(',')
    def seconds(value):
        return sum(float(part) * 60 ** i for i, part in enumerate(reversed(value.strip().split(':'))))
    return tuple(seconds(value) for value in parts)
