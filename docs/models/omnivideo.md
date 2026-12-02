# OmniVideo

This wrapper evaluates the Qwen2.5-Omni-based OmniVideo checkpoint using the shared Qwen audiovisual inference pipeline and benchmark prompt. Only answer accuracy is reported.

## Setup

Use the Qwen2.5-Omni environment described in the [evaluation guide](../../evaluation/README.md). 

Download the weights and processor files from [MiG-NJU/OmniVideo-7B_Qwen2.5-Omni](https://huggingface.co/MiG-NJU/OmniVideo-7B_Qwen2.5-Omni) into `checkpoints/OmniVideo-7B_Qwen2.5-Omni/`, or pass another local checkpoint with `--model`.

## Run

Download the benchmark videos following the [PunctumOmni-Bench guide](../benchmarks/punctumomni.md). From the repository root:

```bash
bash scripts/evaluation/run_omnivideo.sh
```

The launch script runs:

```bash
python -m evaluation.models.omnivideo \
  --model checkpoints/OmniVideo-7B_Qwen2.5-Omni \
  --task mcq \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/omnivideo/mcq \
  --gpus 1
```

Use `--gpus 8` for eight independent GPU workers. Add `--limit 8` for a quick check, or `--resume` to continue the same run. Each model copy uses one GPU with sufficient memory.

## Results

The output directory contains `metrics.json`, `parsed_predictions.jsonl`, worker logs, and raw responses under `predictions/`. Add `--score-only` to the Python command to recompute scores without loading the model.

This release wrapper has not yet been validated in a new GPU run.
