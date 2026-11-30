import json
import re
from pathlib import Path

from .parsing import time_to_seconds
from .prompts import build_prompt


def format_timestamp(timestamp):
    seconds = int(time_to_seconds(timestamp))
    return '{:02d}:{:02d}'.format(seconds // 60, seconds % 60)


def prepare_sample(sample, video_dir=None):
    video_id = sample['Video_id']
    start, end = re.split(r'\s*[-–]\s*', sample['Timestamp'])

    prepared = {
        'question_id': str(sample['Q_id']),
        'video_id': video_id,
        'duration': sample['Duration'],
        'Question': sample['Question'],
        'Choice': sample['Choice'],
        'Answer': sample['Answer'],
        'start_time': format_timestamp(start),
        'end_time': format_timestamp(end),
        'question_type': sample['Type'],
        'modality': sample['Modality'],
        'category': sample['Category'],
        'prompt': build_prompt(sample['Question'], sample['Choice']),
    }

    if video_dir is not None:
        prepared['video_path'] = str(Path(video_dir) / (video_id + '.mp4'))

    return prepared


def load_annotations(path, video_dir=None):
    with Path(path).open(encoding='utf-8') as stream:
        samples = json.load(stream)

    return [prepare_sample(sample, video_dir) for sample in samples]
