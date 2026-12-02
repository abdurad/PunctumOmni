# Time-R1

Grounding and multiple-choice answering use separate native prompts and runs. The wrapper calls the official vLLM backend and preprocessing. Grounding uses the question as the event query, without options or the reference answer.

## Setup

From the PunctumOmni repository root:

```bash
git clone https://github.com/xiaomi-research/Time-R1.git external/Time-R1
git -C external/Time-R1 checkout 7f2b5944a0c35993da80634a459d5a48a3a5431e
```

Prepare a separate environment following the [official instructions](https://github.com/xiaomi-research/Time-R1). Ensure `ffmpeg` and `ffprobe` are on your PATH. The original experiments used the native vLLM backend.

In `external/Time-R1/src/vllm_inference/vllm_infer.py`, replace the two engine settings below so the wrapper can request the context length used for evaluation:

```python
"max_model_len": getattr(args, "max_model_len", args.total_pixels // 28 // 28 + 4096 + args.max_new_tokens),
"max_num_batched_tokens": getattr(args, "max_num_batched_tokens", 8192),
```

Download the weights and processor files from [Boshenxx/Time-R1-7B](https://huggingface.co/Boshenxx/Time-R1-7B) into `checkpoints/Time-R1-7B/`, or pass another local checkpoint with `--model`.

## Run

Download the benchmark videos following the [PunctumOmni-Bench guide](../benchmarks/punctumomni.md). From the repository root:

```bash
bash scripts/evaluation/run_timer1.sh
```

The launch script runs:

```bash
python -m evaluation.models.timer1 \
  --model checkpoints/Time-R1-7B \
  --task grounding \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/timer1/grounding \
  --gpus 1
```

Use `--task mcq` and a separate output directory for answer accuracy.

Use `--gpus 8` for eight independent GPU workers. Add `--limit 8` for a quick check, or `--resume` to continue the same run. Each model copy uses one GPU with sufficient memory.

## Results

The output directory contains `metrics.json`, `parsed_predictions.jsonl`, worker logs, and raw responses under `predictions/`. Add `--score-only` to the Python command to recompute scores without loading the model.

This release wrapper has not yet been validated in a new GPU run.
