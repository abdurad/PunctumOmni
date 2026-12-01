# JointAVBench

The 2,844 evaluation questions use `data/jointavbench/jointavbench_fixed.json`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official dataset](https://huggingface.co/datasets/roverx12345/jointavbench). Use the question-specific released clips, named by `qid`, rather than the full source videos. Place the media under `data/jointavbench/videos/`:

```text
data/jointavbench/
├── jointavbench_fixed.json
└── videos/
    └── <qid>.mp4
```

Use `--video-dir data/jointavbench/videos`.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark jointavbench \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/jointavbench/videos \
  --output-dir results/jointavbench/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check.

## Scores

Answer accuracy and the evaluated count are saved in `metrics.json` under `--output-dir`.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark jointavbench \
  --predictions results/jointavbench/punctum25_sft/predictions \
  --output-dir results/jointavbench/punctum25_sft/scores
```

## Attribution and license

Annotations are from [JointAVBench](https://huggingface.co/datasets/roverx12345/jointavbench). The source dataset card declares **CC BY-SA 4.0** and includes a research-use access agreement. This experiment annotation version contains reordered options and matching `correct_prefix` labels; nine deprecated questions are excluded during loading. Source videos retain their original terms.
