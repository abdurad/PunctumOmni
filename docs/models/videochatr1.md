# VideoChat-R1

The wrapper uses the official grounded-QA prompt and video processor. Accuracy, temporal interval-set IoU, and Joint@0.5 are computed from the same response using the native output format.

## Setup

From the PunctumOmni repository root:

```bash
git clone https://github.com/OpenGVLab/VideoChat-R1.git external/VideoChat-R1
git -C external/VideoChat-R1 checkout 16f03aa4bb470ade41b34bf09272c5466161cc5f
```

Prepare a separate environment following the [official instructions](https://github.com/OpenGVLab/VideoChat-R1). Ensure `ffmpeg` and `ffprobe` are on your PATH. The wrapper uses SDPA in place of FlashAttention and retains the native generation settings.

Download the weights and processor files from [OpenGVLab/VideoChat-R1_7B](https://huggingface.co/OpenGVLab/VideoChat-R1_7B) into `checkpoints/VideoChat-R1_7B/`, or pass another local checkpoint with `--model`.

## Run

Download the benchmark videos following the [PunctumOmni-Bench guide](../benchmarks/punctumomni.md). From the repository root:

```bash
bash scripts/evaluation/run_videochatr1.sh
```

The launch script runs:

```bash
python -m evaluation.models.videochatr1 \
  --model checkpoints/VideoChat-R1_7B \
  --task gqa \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/videochatr1/gqa \
  --gpus 1
```

Use `--gpus 8` for eight independent GPU workers. Add `--limit 8` for a quick check, or `--resume` to continue the same run. Each model copy uses one GPU with sufficient memory.

## Results

The output directory contains `metrics.json`, `parsed_predictions.jsonl`, worker logs, and raw responses under `predictions/`. Add `--score-only` to the Python command to recompute scores without loading the model.

This release wrapper has not yet been validated in a new GPU run.
