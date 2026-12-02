# Gemini

This API wrapper evaluates PunctumOmni-Bench using 64 uniformly sampled, timestamped frames and the complete audio track. It uses the detailed benchmark prompt and reports accuracy, mIoU, and Joint@0.5.

## Setup

```bash
python -m pip install requests numpy decord opencv-python
```

Ensure `ffmpeg` is on your PATH. Set your own Gemini API key in the terminal:

```bash
read -rsp 'Gemini API key: ' GEMINI_API_KEY
export GEMINI_API_KEY
printf '\n'
```

## Run

Download the videos following the [PunctumOmni-Bench guide](../benchmarks/punctumomni.md). From the repository root:

```bash
bash scripts/evaluation/run_gemini.sh
```

Set `--model` in the script to the API model ID available to your account. The public wrapper uses Google's [Gemini API](https://ai.google.dev/api/generate-content); the paper runs used an institutional gateway. Model access and model versions may differ.

Use `--limit 8` for a small check. Add `--resume` to continue a run, or `--prepare-only` to prepare media without API requests. Use `--workers 4` to control concurrent requests. If original WAV sidecars are available, supply their directory with `--audio-dir`; otherwise audio is extracted from the MP4 files.

Generation uses temperature 0, a maximum output length of 16,384 tokens, and the model's default thinking budget. An explicit budget can be passed with `--thinking-budget` when the selected model supports it.

## Results

The output directory contains `metrics.json`, `parsed_predictions.jsonl`, raw responses and token usage under `predictions/`, and prepared media under `media_cache/`. Add `--score-only` to recompute metrics without API requests.

The public API wrapper has not been validated with a paid API run.
