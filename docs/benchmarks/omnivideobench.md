# OmniVideoBench

The 1,000 evaluation questions use `data/omnivideobench/data.parquet`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official dataset](https://huggingface.co/datasets/NJU-LINK/OmniVideoBench). Place the contents of the source’s `videos/` directory here. Place the media under `data/omnivideobench/videos/`:

```text
data/omnivideobench/
├── data.parquet
└── videos/
    └── <video_filename>.mp4
```

Use `--video-dir data/omnivideobench/videos`.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark omnivideobench \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/omnivideobench/videos \
  --output-dir results/omnivideobench/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check.

## Scores

Answer accuracy and the evaluated count are saved in `metrics.json` under `--output-dir`.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark omnivideobench \
  --predictions results/omnivideobench/punctum25_sft/predictions \
  --output-dir results/omnivideobench/punctum25_sft/scores
```

## Attribution and license

Annotations are from [OmniVideoBench](https://huggingface.co/datasets/NJU-LINK/OmniVideoBench). The source dataset card declares **CC BY-NC-ND 4.0**, while its [GitHub README](https://github.com/NJU-LINK/OmniVideoBench#-license) declares **CC BY-NC-SA 4.0**. Both specify research/access conditions; these conflicting annotation terms require clarification before public redistribution. The supplied parquet file is copied byte-for-byte from our experiment source. Source videos retain their original terms.
