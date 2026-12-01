# NExT-GQA

The 5,553 test annotations are included in `data/nextgqa/test.parquet`. Install the requirements for your model family as described in the [evaluation README](../../evaluation/README.md).

## Videos

Download the full videos using the [official instructions](https://github.com/doc-doc/NExT-GQA#preparation). Keep the batch subdirectories. Place them beside the annotations in a `videos/` directory:

```text
data/nextgqa/
├── test.parquet
└── videos/
    └── <batch_id>/<video_id>.mp4
```

Use `--video-dir data/nextgqa/videos`. Videos are downloaded separately and are not included in this repository.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark nextgqa \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/nextgqa/videos \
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

## Attribution and license

Annotations are from [NExT-GQA](https://github.com/doc-doc/NExT-GQA), by Junbin Xiao, Angela Yao, Yicong Li, and Tat-Seng Chua (CVPR 2024). The upstream [MIT license](../licenses/nextgqa/LICENSE) is retained. Third-party annotations retain their source terms.
