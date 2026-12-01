# CG-Bench Mini

The 3,000 annotations used in our experiments are included in `data/cgbench/cgbench_mini.json`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official source](https://github.com/CG-Bench/CG-Bench). Pass `/path/to/CG-Bench/videos` as `--video-dir`. Preserve the released filenames and subdirectories. Media are not included in this repository.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark cgbench \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir /path/to/CG-Bench/videos \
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
