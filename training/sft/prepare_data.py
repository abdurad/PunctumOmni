import argparse
import json
from pathlib import Path


INSTRUCTION = (
    'First, state the evidence timestamp in [MM:SS - MM:SS] format, '
    'then provide the correct choice letter.'
)


def format_timestamp(value):
    def to_mmss(timestamp):
        seconds = 0.0
        for part in timestamp.strip().split(':'):
            seconds = seconds * 60 + float(part)
        return f'{int(seconds // 60):02d}:{int(seconds % 60):02d}'

    start, end = value.split('-')
    return f'{to_mmss(start)} - {to_mmss(end)}'


def convert_record(record, media_subdir='videos'):
    annotation = record.get('metadata', record)
    question = record.get('Q') or annotation['Question']
    answer = record.get('A') or annotation['Answer']
    choices = '\n'.join(annotation['Choice'])
    timestamp = format_timestamp(annotation['Timestamp'])
    video_id = annotation['Video_id']
    media = Path(media_subdir)
    return {
        'messages': [
            {
                'role': 'user',
                'content': f'<video><audio>Question: {question}\n\nOptions:\n{choices}\n\n{INSTRUCTION}',
            },
            {'role': 'assistant', 'content': f'Evidence: [{timestamp}]\nAnswer: {answer}'},
        ],
        'videos': [(media / f'{video_id}.mp4').as_posix()],
        'audios': [(media / f'{video_id}.wav').as_posix()],
        'question_id': record.get('id') or record.get('question_id') or annotation['Q_id'],
    }


def main():
    parser = argparse.ArgumentParser(description='Prepare evidence-first SFT data for LLaMA-Factory.')
    parser.add_argument('--input', required=True, help='PunctumOmni training annotations (JSON or JSONL).')
    parser.add_argument('--output', default='data/PunctumOmni/sharegpt_train_stage1.json')
    parser.add_argument('--media-subdir', default='videos', help='Video/audio subdirectory relative to MEDIA_DIR.')
    args = parser.parse_args()
    source = Path(args.input)
    with source.open(encoding='utf-8') as stream:
        records = [json.loads(line) for line in stream if line.strip()] if source.suffix == '.jsonl' else json.load(stream)
    converted = [convert_record(record, args.media_subdir) for record in records]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(converted, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Saved {len(converted)} examples to {output}')


if __name__ == '__main__':
    main()
