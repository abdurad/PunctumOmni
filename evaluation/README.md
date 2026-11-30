# Evaluation

Evaluate PunctumOmni and their corresponding base models on **PunctumOmni-Bench**. External benchmark support will be added separately.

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

## Benchmark videos

Annotations are included in `data/test.json`. Our benchmark video release is coming soon. For now, obtain source videos from [ChronusAV](https://huggingface.co/datasets/mxxxxxxxxxxxxxxxxx/ChronusAV/tree/main/raw_videos), following its access conditions, and place the required MP4 files together in a directory:

```text
/path/to/videos/
├── <Video_id>.mp4
├── <Video_id>.mp4
└── ...
```

Pass this directory as `--video-dir`.

## Run evaluation

Download the weights from our [Hugging Face model repository](https://huggingface.co/abdurad/PunctumOmni), or use the weights from your own training. Place the model in a local directory, for example `checkpoints/Punctum2.5-Omni-SFT/`. The loader expects a complete Hugging Face model checkpoint.

```bash
python -m evaluation.run \
  --model checkpoints/Punctum2.5-Omni-SFT \
  --family qwen25 \
  --annotations data/test.json \
  --prompt-style detailed \
  --video-dir /path/to/videos \
  --output-dir results/punctum25_sft \
  --gpus 1
```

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
- Add `--prompt-style simple` to use the original short prompt. The default is `detailed`; retain it and the default preprocessing settings when reproducing the reported results.

Scoring runs automatically after inference. The output directory contains `metrics.json` with accuracy, mIoU, Joint scores, and breakdowns, plus `parsed_predictions.jsonl`, raw predictions under `shards/`, and worker logs.

