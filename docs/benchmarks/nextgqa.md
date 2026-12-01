# NExT-GQA

The 5,553 test annotations are included in `data/nextgqa/test.parquet`. Install the requirements for your model family as described in the [evaluation README](../../evaluation/README.md).

## Videos

Download the raw videos using the [official NExT-GQA instructions](https://github.com/doc-doc/NExT-GQA#preparation). Keep their batch directories:

```text
/path/to/videos/
├── <batch_id>/
│   └── <video_id>.mp4
└── ...
```

Pass `/path/to/videos` as `--video-dir`. Do not extract only the annotated segments; evaluate using the full videos.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark nextgqa \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir /path/to/videos \
  --output-dir results/nextgqa/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check.

## Scores

Results are saved in `metrics.json`, including the actual evaluated count for each run.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark nextgqa \
  --predictions results/nextgqa/punctum25_sft/predictions \
  --output-dir results/nextgqa/punctum25_sft/scores
```
