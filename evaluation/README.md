# Evaluation

Evaluate PunctumOmni and their corresponding base models on **PunctumOmni-Bench**, **NExT-GQA**, **CG-Bench Mini**, **EVA-Omni**, and **RVG-Bench**.

Run all commands from the repository root:

```bash
cd PunctumOmni
```

## Installation

Use Python 3.11 and install the requirements for your model family:

```bash
# Qwen2.5-Omni and Qwen3-Omni
python -m pip install -r evaluation/requirements-qwen.txt
```

```bash
# MiniCPM-o-4.5: use a separate environment
python -m pip install -r evaluation/requirements-minicpm.txt
```

Install the PyTorch build appropriate for your GPU. Video processing also requires `ffmpeg` and `ffprobe` on your PATH.

## Benchmarks

| Benchmark | Selection | Included annotations | Instructions |
|---|---|---|---|
| PunctumOmni-Bench | `--benchmark punctumomni` (default) | `data/PunctumOmni-Bench/test.json` | Below |
| NExT-GQA | `--benchmark nextgqa` | `data/nextgqa/test.parquet` | [Setup and command](../docs/benchmarks/nextgqa.md) |
| CG-Bench Mini | `--benchmark cgbench` | `data/cgbench/cgbench_mini.json` | [Setup and command](../docs/benchmarks/cgbench.md) |
| EVA-Omni | `--benchmark evaomni` | `data/evaomni/test_file.json` | [Setup and command](../docs/benchmarks/evaomni.md) |
| RVG-Bench | `--benchmark rvgbench` | `data/rvgbench/annotations.jsonl` | [Setup and command](../docs/benchmarks/rvgbench.md) |

Each benchmark uses its own prompt and scoring. Users download videos from the respective source repositories; no media is included here.

## PunctumOmni-Bench videos

Annotations are included in `data/PunctumOmni-Bench/test.json`. Our benchmark video release is coming soon. For now, obtain source videos from [ChronusAV](https://huggingface.co/datasets/mxxxxxxxxxxxxxxxxx/ChronusAV/tree/main/raw_videos), following its access conditions, and place the required MP4 files together in a directory:

```text
/path/to/videos/
├── <Video_id>.mp4
├── <Video_id>.mp4
└── ...
```

Pass this directory as `--video-dir`.

## Run evaluation

Pass either a **Hugging Face model ID** or a **local checkpoint path** to `--model`. Hugging Face weights are downloaded automatically and cached; no separate download step is needed.

For example, evaluate Punctum2.5-Omni-SFT directly from [Hugging Face](https://huggingface.co/abdurad/PunctumOmni):

```bash
python -m evaluation.run \
  --model abdurad/PunctumOmni \
  --subfolder Punctum2.5-Omni-SFT \
  --family qwen25 \
  --benchmark punctumomni \
  --prompt-style detailed \
  --video-dir /path/to/videos \
  --output-dir results/punctum25_sft \
  --gpus 1
```

To use another checkpoint, replace the model arguments above:

| Checkpoint | Arguments |
|---|---|
| PunctumOmni on HF | `--model abdurad/PunctumOmni --subfolder Punctum2.5-Omni-SFT` |
| Base model on HF | `--model Qwen/Qwen2.5-Omni-7B` |
| Local checkpoint | `--model /path/to/checkpoint` |

Omit `--subfolder` for base models and complete local checkpoint directories. Local checkpoints must include the model configuration, tokenizer, and processor files.

Alternatively, edit the paths and settings in `scripts/evaluation/run.sh`, then run:

```bash
bash scripts/evaluation/run.sh
```

Choose the matching family:

| Model family | `--family` |
|---|---|
| Qwen2.5-Omni / Punctum2.5-Omni | `qwen25` |
| Qwen3-Omni / Punctum3-Omni | `qwen3` |
| MiniCPM-o-4.5 / Punctum-MiniCPM | `minicpm` |

## Options and results

- Use `--gpus 8` to split questions across eight GPUs, with one model copy per GPU.
- For larger Qwen models, `--gpus 8 --gpus-per-model 2` runs four model copies, each spanning two GPUs.
- Add `--resume` to continue an interrupted run with the same settings and output directory.
- Add `--limit 8` and use a separate output directory for a quick test.
- For PunctumOmni-Bench only, `--prompt-style simple` enables the original short prompt. Our Qwen2.5-Omni comparison showed stronger base-model grounding with detailed instructions, so reported evaluations use the detailed prompt for both base and fine-tuned models. External benchmarks support only their detailed prompts; RVG-Bench uses an evidence-only prompt.

Scoring runs automatically after inference. The output directory contains `metrics.json` with the selected benchmark’s metrics (accuracy, mIoU, Joint scores, and breakdowns for PunctumOmni-Bench), plus `parsed_predictions.jsonl`, raw predictions under `shards/`, and worker logs.

