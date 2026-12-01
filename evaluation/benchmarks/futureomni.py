from .qa import ROOT, METRIC_NAMES, read_annotations, sample_row, evaluate, require_default_prompt

DEFAULT_ANNOTATIONS = ROOT / 'futureomni' / 'futureomni_test.json'

PROMPT = """
These are the frames of a video and the corresponding audio.
Please answer the following multiple-choice question based on the video and audio content.
Choose the correct option and respond with ONLY the letter (A, B, C, D, E and F) of your choice.
"""


def build_prompt(question, choices, prompt_style='detailed'):
    require_default_prompt(prompt_style)
    return PROMPT + 'Question: {}\nAnswer: '.format(question + '\n'.join(choices))


def load_annotations(path, video_dir=None):
    return [sample_row(row, row['qid'], row['question'], row['options'], row['answer'],
                       video_dir, str(row['qid']) + '.mp4') for row in read_annotations(path)]
