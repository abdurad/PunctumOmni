import argparse
import glob
import json
from pathlib import Path
from .benchmarks import NAMES, get_benchmark
from .benchmarks.punctumomni import DEFAULT_ANNOTATIONS

SUCCESS = {'success', 'ok', 'completed'}


def read_records(path):
    path = Path(path)
    if path.suffix.lower() == '.json':
        value = json.loads(path.read_text(encoding='utf-8'))
        rows = value.get('data') if isinstance(value, dict) else value
        if not isinstance(rows, list):
            raise ValueError('Expected a JSON array (or a data array): ' + str(path))
        for index, row in enumerate(rows, 1):
            if not isinstance(row, dict):
                raise ValueError('Record {} is not an object: {}'.format(index, path))
            yield row
    else:
        with path.open(encoding='utf-8') as stream:
            for line_number, text in enumerate(stream, 1):
                if not text.strip():
                    continue
                try:
                    value = json.loads(text)
                except ValueError as exc:
                    raise ValueError('{}:{}: {}'.format(path, line_number, exc))
                if not isinstance(value, dict):
                    raise ValueError('{}:{}: expected an object'.format(path, line_number))
                yield value


def prediction_files(paths):
    files = []
    for value in paths:
        path = Path(value)
        if path.is_dir():
            matches = sorted(path.rglob('predictions.jsonl'))
        elif path.is_file():
            matches = [path]
        else:
            matches = [Path(p) for p in sorted(glob.glob(value))]
        if not matches:
            raise ValueError('No prediction files matched: ' + str(value))
        files.extend(matches)
    # The same shard passed twice must not inflate question counts.
    return list(dict.fromkeys(p.resolve() for p in files))


def load_predictions(paths, expected_ids):
    predictions = {}
    for path in prediction_files(paths):
        for row in read_records(path):
            item = row.get('item', row)
            qid = row.get('question_id', item.get('question_id'))
            if qid is None:
                raise ValueError('Prediction without question_id in ' + str(path))
            qid = str(qid)
            if qid not in expected_ids:
                raise ValueError('Prediction question_id not in benchmark: ' + qid)
            text = item.get('model_answer', item.get('raw_response', item.get('prediction', '')))
            if text is None:
                text = ''
            if not isinstance(text, str):
                raise ValueError('Prediction must be raw text: ' + qid)
            success = row.get('status', item.get('status', 'success')) in SUCCESS
            candidate = {'model_answer': text if success else '', 'success': success}
            prior = predictions.get(qid)
            if prior is not None:
                if prior['success'] and success and prior['model_answer'] != text:
                    raise ValueError('Conflicting successful predictions for ' + qid)
                # Resume logs may contain failure -> success, or repeated identical success.
                if prior['success'] or not success:
                    continue
            predictions[qid] = candidate
    return predictions


def score_predictions(annotations, predictions, benchmark='punctumomni'):
    missing = [r['question_id'] for r in annotations if r['question_id'] not in predictions]
    if missing:
        raise ValueError('Predictions are missing for {} questions. Complete inference before scoring.'.format(len(missing)))
    rows = [dict(row, model_answer=predictions[row['question_id']]['model_answer'],
                 inference_success=predictions[row['question_id']]['success'])
            for row in annotations]
    benchmark = get_benchmark(benchmark)
    metrics, scored = benchmark.evaluate(rows)
    result = {
        'metric_unit': 'fraction', 'metrics': metrics,
        'percentages': {key: metrics[key] * 100 for key in benchmark.METRIC_NAMES},
        'coverage': {'expected': len(rows), 'saved': len(predictions),
                     'successful': sum(p['success'] for p in predictions.values()),
                     'failed': sum(not p['success'] for p in predictions.values()),
                     'missing': len(missing)},
    }
    return result, scored


def main():
    parser = argparse.ArgumentParser(description='Score saved benchmark predictions.')
    parser.add_argument('--benchmark', choices=NAMES, default='punctumomni')
    parser.add_argument('--annotations', help='Override the bundled benchmark annotations')
    parser.add_argument('--predictions', nargs='+', required=True, help='Prediction files or a directory containing predictions.jsonl files')
    parser.add_argument('--output-dir', required=True, help='Directory for scores and parsed predictions')
    args = parser.parse_args()
    benchmark = get_benchmark(args.benchmark)
    annotations = benchmark.load_annotations(args.annotations or benchmark.DEFAULT_ANNOTATIONS)
    predictions = load_predictions(args.predictions, {r['question_id'] for r in annotations})
    result, scored = score_predictions(annotations, predictions, args.benchmark)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    with (output / 'parsed_predictions.jsonl').open('w', encoding='utf-8') as stream:
        for row in scored:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps({'coverage': result['coverage'], 'percentages': result['percentages']}, indent=2))


if __name__ == '__main__':
    main()
