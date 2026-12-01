from pathlib import Path
from .qa import ROOT, METRIC_NAMES, sample_row, evaluate, require_default_prompt

DEFAULT_ANNOTATIONS = ROOT / 'omnivideobench' / 'data.parquet'


def build_prompt(question, choices, prompt_style='detailed'):
    require_default_prompt(prompt_style)
    options = '\n'.join(choices)
    return (
        'You are given a video. Based on the content of the video, answer the following question:\n\n'
        f'Question:\n{question}\n\n'
        f'Options:\n{options}\n\n'
        "Answer with the option's letter directly(e.g., A, B, C, or D)."
        'If your access to the video content is limited, at least one option that is more likely than the others must be chosen.'
        "Mustn't give any other reason for can not choose!"
    )


def load_annotations(path, video_dir=None):
    import pyarrow.parquet as pq
    return [sample_row(row, 'omnivideobench_{}'.format(index), row['question'],
                       row['options'], row['correct_option'], video_dir,
                       str(Path(row['video']).relative_to('videos')))
            for index, row in enumerate(pq.read_table(path).to_pylist())]
