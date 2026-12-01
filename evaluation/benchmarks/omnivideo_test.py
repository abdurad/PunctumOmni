from .qa import ROOT, METRIC_NAMES, read_annotations, sample_row, evaluate, require_default_prompt

DEFAULT_ANNOTATIONS = ROOT / 'omnivideo_test' / 'test_505.jsonl'


def build_prompt(question, choices, prompt_style='detailed'):
    require_default_prompt(prompt_style)
    options = '\n'.join(choices)
    return f"""These are the frames of a video and the corresponding audio.
Select the best answer to the following multiple-choice question based on the video and audio content.
Respond with only the letter (A, B, C, or D) of the correct option.
Question: {question}\n{options}\nAnswer:
"""


def load_annotations(path, video_dir=None):
    return [sample_row(row, row['question_id'], row['question'],
                       ['{}. {}'.format(chr(65 + i), option) for i, option in enumerate(row['options'])],
                       row['answer'], video_dir, row['question_id'] + '.mp4')
            for row in read_annotations(path)]
