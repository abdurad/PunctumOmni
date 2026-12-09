# Gemini

Evaluate PunctumOmni-Bench through Google's [Gemini API](https://ai.google.dev/api/generate-content), using the detailed evaluation prompt, 64 uniformly sampled timestamped frames, and the complete audio track.

## Setup

```bash
python -m pip install -r evaluation/requirements-gemini.txt
```

Ensure `ffmpeg` is on your PATH. Set your Gemini API key in the terminal:

```bash
read -rsp 'Gemini API key: ' GEMINI_API_KEY
export GEMINI_API_KEY
printf '\n'
```

## Run

Download the videos following the [PunctumOmni-Bench guide](../benchmarks/punctumomni.md). From the repository root:

```bash
MODEL=gemini-2.5-pro \
VIDEO_DIR=data/PunctumOmni-Bench/videos \
OUTPUT_DIR=results/punctumomni/gemini-2.5-pro \
bash scripts/evaluation/run_gemini.sh
```

Select the API model ID available to your account. Set `WORKERS` to control concurrent requests.

For a one-question check:

```bash
python -m evaluation.models.gemini \
  --model gemini-2.5-pro \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/gemini-check \
  --limit 1 --workers 1
```

If original WAV sidecars are available, add `--audio-dir /path/to/wav_files`; otherwise audio is extracted from the MP4 files. WAV sidecars are encoded to mono MP3 at their sample rate, matching the paper's preprocessing.

Add `--prepare-only` to prepare media without API requests, `--resume` to continue a run with the same settings, or `--score-only` to score saved responses without API requests.

Generation uses temperature 0, up to 16,384 output tokens, and the model's default thinking budget. Set `--thinking-budget` when an explicit budget is needed and supported by the selected model.

## Results

The output directory contains `metrics.json`, `parsed_predictions.jsonl`, raw responses and token usage under `predictions/`, and prepared media under `media_cache/`. Metrics include accuracy, mIoU, and Joint@0.5.
