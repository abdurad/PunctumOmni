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
| PunctumOmni-Bench | `--benchmark punctumomni` (default) | `data/PunctumOmni-Bench/test.json` | [Benchmark notes](../data/PunctumOmni-Bench/README.md) |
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

Pass a **PunctumOmni model name**, a **Hugging Face base-model ID**, or a **local checkpoint path** to `--model`. Model files download automatically when needed and are cached for later runs.

For example:

```bash
python -m evaluation.run \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --benchmark punctumomni \
  --video-dir /path/to/videos \
  --output-dir results/punctum25_sft \
  --gpus 1
```

| Model | `--model` | `--family` |
|---|---|---|
| Punctum2.5-Omni-SFT | `Punctum2.5-Omni-SFT` | `qwen25` |
| Punctum2.5-Omni-RL | `Punctum2.5-Omni-RL` | `qwen25` |
| Punctum2.5-Omni-SFT+RL | `Punctum2.5-Omni-SFT-RL` | `qwen25` |
| Punctum3-Omni-SFT | `Punctum3-Omni-SFT` | `qwen3` |
| Punctum-MiniCPM-SFT | `Punctum-MiniCPM-SFT` | `minicpm` |
| Qwen2.5-Omni base | `Qwen/Qwen2.5-Omni-7B` | `qwen25` |
| Qwen3-Omni base | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | `qwen3` |
| MiniCPM-o-4.5 base | `openbmb/MiniCPM-o-4_5` | `minicpm` |

### Local weights

If you already downloaded or trained a model, place its complete Hugging Face checkpoint under the repository's `checkpoints/` directory:

```text
PunctumOmni/
└── checkpoints/
    └── Punctum2.5-Omni-SFT/
        ├── config.json
        ├── model*.safetensors
        └── tokenizer and processor files
```

Using `--model Punctum2.5-Omni-SFT` automatically uses this local copy when present. To use a checkpoint elsewhere, set `--model /path/to/checkpoint`. The checkpoint directory must contain the model configuration, weights, tokenizer, and processor files.

Alternatively, edit the paths and settings in `scripts/evaluation/run.sh`, then run:

```bash
bash scripts/evaluation/run.sh
```

## Options and results

- Use `--gpus 8` to split questions across eight GPUs, with one model copy per GPU.
- For larger Qwen models, `--gpus 8 --gpus-per-model 2` runs four model copies, each spanning two GPUs.
- Add `--resume` to continue an interrupted run with the same settings and output directory.
- Add `--limit 8` and use a separate output directory for a quick test.

Scoring runs automatically after inference. The output directory contains `metrics.json` with the selected benchmark’s metrics (accuracy, mIoU, Joint scores, and breakdowns for PunctumOmni-Bench), plus `parsed_predictions.jsonl`, raw predictions under `predictions/`, and worker logs.

