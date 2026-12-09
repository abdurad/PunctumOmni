import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from ..dataset import load_annotations
from ..score import score_predictions

ROOT = Path(__file__).resolve().parents[2]


def prepare_media(row, cache, audio_dir=None):
    import av
    import cv2
    import decord
    import numpy as np
    import soundfile as sf

    folder = cache / row['video_id']
    folder.mkdir(parents=True, exist_ok=True)
    metadata = folder / 'meta.json'
    if metadata.exists():
        return json.loads(metadata.read_text())
    video = decord.VideoReader(row['video_path'], num_threads=1)
    fps = float(video.get_avg_fps())
    indices = np.linspace(0, len(video)-1, 64).round().astype(int)
    frames = video.get_batch(indices.tolist()).asnumpy()
    for i, frame in enumerate(frames):
        h, w = frame.shape[:2]
        scale = min(1.0, 768/max(h, w))
        if scale < 1:
            frame = cv2.resize(frame, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode('.jpg', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError('JPEG encoding failed')
        (folder / ('frame_%02d.jpg' % i)).write_bytes(jpeg.tobytes())
    wav = Path(audio_dir) / (row['video_id'] + '.wav') if audio_dir else folder / 'audio.wav'
    if audio_dir is None:
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-threads', '1', '-y',
                        '-i', row['video_path'], '-vn', '-ac', '1', '-ar', '16000',
                        str(wav)], check=True, timeout=900)
    audio, sample_rate = sf.read(str(wav), dtype='float32')
    if audio.ndim > 1:
        audio = audio.mean(1)
    with av.open(str(folder / 'audio.mp3'), 'w', format='mp3') as container:
        stream = container.add_stream('libmp3lame', rate=sample_rate)
        stream.bit_rate, stream.layout = 32000, 'mono'
        chunk = av.AudioFrame.from_ndarray(audio[None, :], format='flt', layout='mono')
        chunk.sample_rate = sample_rate
        for packet in list(stream.encode(chunk)) + list(stream.encode(None)):
            container.mux(packet)
    meta = dict(duration=len(video)/fps, frame_indices=indices.tolist(),
                frame_timestamps=(indices/fps).round(3).tolist(),
                audio_sample_rate=sample_rate, audio_duration=len(audio)/sample_rate)
    metadata.write_text(json.dumps(meta, indent=2)+'\n')
    return meta


def mmss(value):
    return '%02d:%02d' % (int(value)//60, int(value)%60)


def request_body(row, cache, config):
    folder = cache/row['video_id']
    meta = json.loads((folder/'meta.json').read_text())
    duration = meta['duration']
    parts = [{'text': 'The video is %s long (%.1f seconds). Below are %d frames sampled uniformly over the whole '
                      'video; each frame is preceded by its timestamp [MM:SS].' % (mmss(duration), duration, 64)}]
    for i, timestamp in enumerate(meta['frame_timestamps']):
        parts.append({'text': '[%s]' % mmss(timestamp)})
        parts.append({'inlineData': {'mimeType': 'image/jpeg', 'data': base64.b64encode(
            (folder/('frame_%02d.jpg' % i)).read_bytes()).decode()}})
    parts.append({'text': 'The complete audio track of the video (starting at 00:00):'})
    parts.append({'inlineData': {'mimeType': 'audio/mp3', 'data': base64.b64encode((folder/'audio.mp3').read_bytes()).decode()}})
    parts.append({'text': row['prompt']})
    return {'contents': [{'role': 'user', 'parts': parts}], 'generationConfig': config}


def generate(args, row, cache, key):
    import requests
    record = dict(question_id=row['question_id'], status='failed', model_answer='')
    config = {'temperature': 0.0, 'maxOutputTokens': args.max_output_tokens,
              'thinkingConfig': {'includeThoughts': True}}
    if args.thinking_budget is not None:
        config['thinkingConfig']['thinkingBudget'] = args.thinking_budget
    body = request_body(row, cache, config)
    url = 'https://generativelanguage.googleapis.com/v1beta/models/' + args.model + ':generateContent'
    for attempt in range(args.retries):
        try:
            response = requests.post(url, headers={'x-goog-api-key': key}, json=body, timeout=600)
            if response.status_code in (429, 500, 502, 503, 504):
                response.raise_for_status()
            if response.status_code != 200:
                raise ValueError('Gemini HTTP %d: %s' % (response.status_code, response.text[:500]))
            payload = response.json()
            candidate = (payload.get('candidates') or [{}])[0]
            text = ''.join(p.get('text', '') for p in candidate.get('content', {}).get('parts', []) if not p.get('thought')).strip()
            if not text:
                raise ValueError('No answer text returned: '+str(candidate.get('finishReason')))
            record.update(status='success', model_answer=text, response=payload)
            return record
        except ValueError as error:
            record['error'] = str(error).replace(key, '[redacted]')
            break
        except requests.RequestException as error:
            # Never include request headers or the API key in saved errors.
            record['error'] = type(error).__name__
            if attempt+1 < args.retries:
                time.sleep(min(2**attempt*5, 60))
    return record


def main():
    p = argparse.ArgumentParser(description='Evaluate Gemini on PunctumOmni-Bench')
    p.add_argument('--model', required=True, help='Gemini API model ID available to your account')
    p.add_argument('--annotations', default=str(ROOT/'data/PunctumOmni-Bench/test.json'))
    p.add_argument('--video-dir', required=True)
    p.add_argument('--audio-dir', help='Optional directory of original mono WAV sidecars')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--retries', type=int, default=5)
    p.add_argument('--max-output-tokens', type=int, default=16384)
    p.add_argument('--thinking-budget', type=int)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--score-only', action='store_true')
    args = p.parse_args()
    if args.workers < 1 or args.retries < 1 or (args.limit is not None and args.limit < 1):
        p.error('Workers, retries and limit must be positive')
    rows = load_annotations(args.annotations, args.video_dir)
    if args.limit is not None:
        rows = rows[:args.limit]
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    cache = output/'media_cache'
    config = output/'settings.json'
    settings = dict(model=args.model, annotations_sha256=hashlib.sha256(Path(args.annotations).read_bytes()).hexdigest(),
                    video_dir=str(Path(args.video_dir).resolve()), audio_dir=str(Path(args.audio_dir).resolve()) if args.audio_dir else None,
                    max_output_tokens=args.max_output_tokens, thinking_budget=args.thinking_budget, limit=args.limit)
    if not args.score_only:
        if config.exists() and (json.loads(config.read_text()) != settings or not (args.resume or args.prepare_only)):
            raise ValueError('Use a new output directory, or --resume with matching settings')
        config.write_text(json.dumps(settings, indent=2)+'\n')
    raw = output/'predictions/worker_0/predictions.jsonl'
    saved = {}
    if raw.exists():
        for line in raw.read_text().splitlines():
            r = json.loads(line)
            if saved.get(r['question_id'], {}).get('status') != 'success':
                saved[r['question_id']] = r
    if not args.score_only:
        key = os.environ.get('GEMINI_API_KEY')
        if not args.prepare_only and not key:
            raise ValueError('Set GEMINI_API_KEY in your terminal')
        unique = {r['video_id']: r for r in rows}
        for row in unique.values():
            prepare_media(row, cache, args.audio_dir)
        if args.prepare_only:
            return
        todo = [r for r in rows if saved.get(r['question_id'], {}).get('status') != 'success']
        raw.parent.mkdir(parents=True, exist_ok=True)
        with raw.open('a') as stream, ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(generate, args, row, cache, key) for row in todo]
            for future in as_completed(futures):
                r = future.result(); saved[r['question_id']] = r
                stream.write(json.dumps(r)+'\n'); stream.flush()
                print(r['question_id'], r['status'], flush=True)
    predictions = {qid: dict(row, success=row['status']=='success') for qid, row in saved.items()}
    result, scored = score_predictions(rows, predictions, 'punctumomni')
    (output/'metrics.json').write_text(json.dumps(result, indent=2)+'\n')
    (output/'parsed_predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in scored))
    print(json.dumps(result['percentages'], indent=2))
    if result['coverage']['failed'] or result['coverage']['missing']:
        raise RuntimeError('Incomplete evaluation; inspect predictions and rerun with --resume')


if __name__ == '__main__':
    main()
