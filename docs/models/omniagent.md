# OmniAgent

The wrapper launches the official agent evaluator, preserving its observation–thought–action loop and perception tools. MCQ and temporal grounding (TR) are separate runs; no Joint@0.5 is reported. TR wraps the question as a query without options or an answer-derived description.

## Setup

From the PunctumOmni repository root:

```bash
git clone https://github.com/HarryHsing/OmniAgent.git external/OmniAgent
git -C external/OmniAgent checkout 921a344ee55d13f5285d3d26f9f591c8dd631c9a
```

Prepare a separate environment following the [official instructions](https://github.com/HarryHsing/OmniAgent). Ensure `ffmpeg` and `ffprobe` are on your PATH. The original evaluation used Transformers 4.52.4, TensorDict 0.6.2, Hydra 1.3.2, and OmegaConf 2.3.0 with the native vLLM backend.

The downloaded source must include `demo/omniagent_eval.py`. For headless evaluation, in `demo/omniagent_demo_pro.py`, make the Gradio import optional:

```python
try:
    import gradio as gr
except ImportError:
    gr = None
```

In the same file, replace the hardcoded `FORCE_QWENVL_VIDEO_READER` value with:

```python
"FORCE_QWENVL_VIDEO_READER": os.environ.get("FORCE_QWENVL_VIDEO_READER", "True"),
```

The wrapper selects torchvision decoding, 32 maximum agent steps, dynamic steps, temperature 1.0, top-p 0.95, and top-k 20. Native traces and temporary media are directed to the output directory.

Download the weights and processor files from [harryhsing/OmniAgent-RL-7B](https://huggingface.co/harryhsing/OmniAgent-RL-7B) into `checkpoints/OmniAgent-RL-7B/`, or pass another local checkpoint with `--model`.

## Run

Download the benchmark videos following the [PunctumOmni-Bench guide](../benchmarks/punctumomni.md). From the repository root:

```bash
bash scripts/evaluation/run_omniagent.sh
```

The launch script runs:

```bash
python -m evaluation.models.omniagent \
  --model checkpoints/OmniAgent-RL-7B \
  --task MCQ \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/omniagent/MCQ \
  --gpus 1
```

Use `--task TR` and a separate output directory for temporal grounding.

Use `--gpus 8` for eight independent GPU workers. Add `--limit 8` for a quick check, or `--resume` to continue the same run. Each model copy uses one GPU with sufficient memory.

## Results

The output directory contains `metrics.json`, `parsed_predictions.jsonl`, worker logs, and raw responses under `predictions/`. Add `--score-only` to the Python command to recompute scores without loading the model.

This release wrapper has not yet been validated in a new GPU run.
