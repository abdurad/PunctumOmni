from .qa import ROOT, METRIC_NAMES, read_annotations, sample_row, require_default_prompt
from .qa import evaluate as evaluate_qa

DEFAULT_ANNOTATIONS = ROOT / 'lvomnibench' / 'data.json'


def build_prompt(question, choices, prompt_style='detailed'):
    require_default_prompt(prompt_style)
    options = '\n'.join(choices)
    return (
        'Your task is to accurately answer multiple-choice '
        'questions based on the given video and audio together.\n'
        'Select the single most accurate answer from the given choices.\n'
        f'Question: {question}\n'
        f'Choices:\n{options}\n'
        'Your answer should be a capital letter representing '
        "your choice: A, B, C, or D. Don't generate any other text."
    )


def load_annotations(path, video_dir=None):
    return [sample_row(row, row['question_id'], row['question'], row['options'], row['correct_option'],
                       video_dir, row['video_id'] + '.mp4') for row in read_annotations(path)]


def evaluate(records):
    return evaluate_qa(records, legacy=True)
