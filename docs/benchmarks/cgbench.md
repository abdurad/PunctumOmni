# CG-Bench Mini

The 3,000 annotations used in our experiments are included in `data/cgbench/cgbench_mini.json`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official source](https://github.com/CG-Bench/CG-Bench). Keep the original video filenames. Place them beside the annotations in a `videos/` directory:

```text
data/cgbench/
├── cgbench_mini.json
└── videos/
    └── <video_uid>.mp4
```

Use `--video-dir data/cgbench/videos`. Videos are downloaded separately and are not included in this repository.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark cgbench \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/cgbench/videos \
  --output-dir results/cgbench/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check.

## Scores

Results are saved in `metrics.json`, including the actual evaluated count for each run.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark cgbench \
  --predictions results/cgbench/punctum25_sft/predictions \
  --output-dir results/cgbench/punctum25_sft/scores
```

## Attribution and license

Annotations are from [CG-Bench](https://github.com/CG-Bench/CG-Bench) and its [Hugging Face dataset](https://huggingface.co/datasets/CG-Bench/CG-Bench). The source dataset card declares MIT and specifies additional access conditions. Video copyrights remain with their original creators or platforms; annotations are not relicensed under this repository’s code license.
