import json
import logging
from pathlib import Path

from torch.utils.data import Dataset


logger = logging.getLogger(__name__)


SYSTEM_PROMPT = (
    "Use both the video and audio to answer the multiple-choice question. "
    "Locate the temporal evidence before selecting the answer."
)
OUTPUT_FORMAT = (
    "Return exactly these two lines and no other text:\n"
    "Evidence: [MM:SS - MM:SS]\n"
    "Answer: <one capital letter: A, B, C, or D>"
)


def timestamp_seconds(value):
    seconds = 0.0
    for part in str(value).strip().split(':'):
        seconds = seconds * 60 + float(part)
    return int(seconds)


def read_annotations(path):
    with Path(path).open(encoding='utf-8') as stream:
        if Path(path).suffix == '.jsonl':
            return [json.loads(line) for line in stream if line.strip()]
        return json.load(stream)


class PunctumOmniDataset(Dataset):
    def __init__(self, annotations, video_dir, audio_dir=None, **media_settings):
        self.list_data_dict = []
        video_dir = Path(video_dir)
        audio_dir = Path(audio_dir) if audio_dir else video_dir
        for record in read_annotations(annotations):
            annotation = record.get('metadata', record)
            video_id = annotation['Video_id']
            video = video_dir / f'{video_id}.mp4'
            audio = audio_dir / f'{video_id}.wav'
            if not video.is_file() or not audio.is_file():
                logger.warning('Skipping missing media for %s', video_id)
                continue
            start, end = map(timestamp_seconds, annotation['Timestamp'].split(' - '))
            if end <= start:
                logger.warning('Skipping degenerate evidence interval for %s', video_id)
                continue
            choices = '\n'.join(annotation['Choice'])
            question = record.get('Q', annotation['Question'])
            prompt = f'Question: {question}\nChoices:\n{choices}\n\n{OUTPUT_FORMAT}'
            target = {
                'answer': record.get('A', annotation['Answer']).strip().upper(),
                'segment': [start, end],
                'duration': max(float(annotation['Duration']), end),
            }
            self.list_data_dict.append({
                'messages': [
                    {'role': 'system', 'content': SYSTEM_PROMPT},
                    {'role': 'user', 'content': [
                        {'type': 'video', 'video': str(video), **media_settings},
                        {'type': 'text', 'text': prompt},
                    ]},
                ],
                'response': target,
                'problem_type': 'evidence_gqa',
                'audio_path': str(audio),
                'id': record.get('id', annotation['Q_id']),
            })

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, index):
        return self.list_data_dict[index]
