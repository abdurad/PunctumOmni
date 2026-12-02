# TimeLens

Evaluation is grounding-only. The question is used as the event query, without options or the reference answer. The wrapper retains native timestamp-aware preprocessing at 2 fps and the native output parser.

## Setup

From the PunctumOmni repository root:

```bash
git clone https://github.com/TencentARC/TimeLens.git external/TimeLens
git -C external/TimeLens checkout 271519a5437404ef60b7bc79d9bf40eea160f5fb
```

Prepare a separate environment following the [official instructions](https://github.com/TencentARC/TimeLens). Ensure `ffmpeg` and `ffprobe` are on your PATH. The experiment used Transformers 4.57.1 and `qwen-vl-utils==0.0.14`; the wrapper uses SDPA.

Download the weights and processor files from [TencentARC/TimeLens-8B](https://huggingface.co/TencentARC/TimeLens-8B) into `checkpoints/TimeLens-8B/`, or pass another local checkpoint with `--model`.

## Run

Download the benchmark videos following the [PunctumOmni-Bench guide](../benchmarks/punctumomni.md). From the repository root:

```bash
bash scripts/evaluation/run_timelens.sh
```

The launch script runs:

```bash
python -m evaluation.models.timelens \
  --model checkpoints/TimeLens-8B \
  --task grounding \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/timelens/grounding \
  --gpus 1
```

Use `--gpus 8` for eight independent GPU workers. Add `--limit 8` for a quick check, or `--resume` to continue the same run. Each model copy uses one GPU with sufficient memory.

## Results

The output directory contains `metrics.json`, `parsed_predictions.jsonl`, worker logs, and raw responses under `predictions/`. Add `--score-only` to the Python command to recompute scores without loading the model.

This release wrapper has not yet been validated in a new GPU run.
