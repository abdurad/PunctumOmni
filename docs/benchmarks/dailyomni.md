# Daily-Omni

The 1,197 evaluation rows are included in `data/dailyomni/qa.json`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official dataset](https://huggingface.co/datasets/liarliar/Daily-Omni). Place the contents of its `Videos/` folder in `data/dailyomni/videos/`, retaining the video-ID subdirectories:

```text
data/dailyomni/
├── qa.json
└── videos/
    └── <video_id>/
        └── <video_id>_video.mp4
```

Use `--video-dir data/dailyomni/videos`.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark dailyomni \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/dailyomni/videos \
  --output-dir results/dailyomni/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check.

## Scores

Answer accuracy and the evaluated count are saved in `metrics.json` under `--output-dir`.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark dailyomni \
  --predictions results/dailyomni/punctum25_sft/predictions \
  --output-dir results/dailyomni/punctum25_sft/scores
```

## Attribution and license

Annotations are from [Daily-Omni](https://huggingface.co/datasets/liarliar/Daily-Omni) ([official repository](https://github.com/Lliar-liar/Daily-Omni)), whose dataset card declares **CC BY-NC-SA 4.0**. The annotation file is copied from the source used in our experiments without edits. Its repository supplies a separate [GPL v3 code license](../licenses/dailyomni/UPSTREAM_CODE_LICENSE). Source videos retain their original terms.
