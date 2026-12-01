# AVUT (AV-Human)

The 1,734 evaluation questions use `data/avut/data.json`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official dataset](https://huggingface.co/datasets/tsinghua-ee/AVUTBenchmark). Preserve the relative paths in the annotation’s `video_path` field. Our evaluations use the AV-Human annotations. Place the media under `data/avut/videos/`:

```text
data/avut/
├── data.json
└── videos/
    └── <relative video_path>
```

Use `--video-dir data/avut/videos`.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark avut \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/avut/videos \
  --output-dir results/avut/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check.

## Scores

Answer accuracy and the evaluated count are saved in `metrics.json` under `--output-dir`.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark avut \
  --predictions results/avut/punctum25_sft/predictions \
  --output-dir results/avut/punctum25_sft/scores
```

## Attribution and license

Annotations are from [AVUT (AV-Human)](https://huggingface.co/datasets/tsinghua-ee/AVUTBenchmark). The source dataset card does not specify an annotation license. This copy does not assign a new license. The supplied file is the AV-Human experiment version with question IDs. Source videos retain their original terms.
