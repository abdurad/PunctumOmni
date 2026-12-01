from pathlib import Path
from .qa import ROOT, METRIC_NAMES, read_annotations, build_prompt, parse_answer, evaluate

DEFAULT_ANNOTATIONS = ROOT / 'dailyomni' / 'qa.json'


def load_annotations(path, video_dir=None):
    records = read_annotations(path)
    samples = []
    for index, row in enumerate(records):
        sample = dict(row, question_id='dailyomni_{}'.format(index))
        sample['prompt'] = build_prompt(sample['Question'], sample['Choice'])
        if video_dir is not None:
            sample['video_path'] = str(Path(video_dir) / row['video_id'] / (row['video_id'] + '_video.mp4'))
        samples.append(sample)
    return samples
