# RVG-Bench

The 1,890 annotations used in our experiments are included in `data/rvgbench/annotations.jsonl`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official source](https://huggingface.co/datasets/fyrisk159/RVG-Bench/tree/d2f9126109a8945283a0f722ef5a540f81636287/videos). Keep the source subdirectories. Place them beside the annotations in a `videos/` directory:

```text
data/rvgbench/
├── annotations.jsonl
└── videos/
    └── <source>/<video_filename>.mp4
```

Use `--video-dir data/rvgbench/videos`. Videos are downloaded separately and are not included in this repository.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark rvgbench \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/rvgbench/videos \
  --output-dir results/rvgbench/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check.

## Scores

Results are saved in `metrics.json`, including the actual evaluated count for each run.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark rvgbench \
  --predictions results/rvgbench/punctum25_sft/predictions \
  --output-dir results/rvgbench/punctum25_sft/scores
```

## Attribution and license

Annotations are from [RVG-Bench](https://huggingface.co/datasets/fyrisk159/RVG-Bench), revision `d2f9126109a8945283a0f722ef5a540f81636287`, under **CC BY-NC-SA 4.0**. Original [license](../licenses/rvgbench/LICENSE) and [source notices](../licenses/rvgbench/LICENSES.md) are retained. Third-party media retain their respective terms.
