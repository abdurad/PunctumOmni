# WorldSense

The 3,172 evaluation questions use `data/worldsense/worldsense_flat.json`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official dataset](https://huggingface.co/datasets/honglyhly/WorldSense). Keep the released video identifiers as filenames. Place the media under `data/worldsense/videos/`:

```text
data/worldsense/
├── worldsense_flat.json
└── videos/
    └── <video_id>.mp4
```

Use `--video-dir data/worldsense/videos`.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark worldsense \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/worldsense/videos \
  --output-dir results/worldsense/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check.

## Scores

Answer accuracy and the evaluated count are saved in `metrics.json` under `--output-dir`.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark worldsense \
  --predictions results/worldsense/punctum25_sft/predictions \
  --output-dir results/worldsense/punctum25_sft/scores
```

## Attribution and license

Annotations are from [WorldSense](https://huggingface.co/datasets/honglyhly/WorldSense). The source dataset card declares **CC BY 4.0**. This is the flattened annotation file used in our experiments. Source videos retain their original terms.
