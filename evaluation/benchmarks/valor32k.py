from pathlib import Path
from .qa import ROOT, METRIC_NAMES, read_annotations, sample_row, build_prompt, evaluate

DEFAULT_ANNOTATIONS = ROOT / 'valor32k' / 'test.jsonl'


def load_annotations(path, video_dir=None):
    videos = {}
    if video_dir is not None:
        for video in Path(video_dir).glob('*.mp4'):
            videos[video.stem.rsplit('_', 2)[0]] = video.name
    samples = []
    for row in read_annotations(path):
        video = videos[row['video_id']] if video_dir is not None else None
        samples.append(sample_row(row, row['id'], row['question'],
                                  ['{}. {}'.format(chr(65 + i), option) for i, option in enumerate(row['options'])],
                                  chr(65 + row['correct_answer_idx']), video_dir, video))
    return samples
