# LVOmniBench

The 1,014 evaluation questions use `data/lvomnibench/data.json`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official dataset](https://huggingface.co/datasets/KD-TAO/LVOmniBench). Keep the released video identifiers as filenames. Place the media under `data/lvomnibench/videos/`:

```text
data/lvomnibench/
├── data.json
└── videos/
    └── <video_id>.mp4
```

Use `--video-dir data/lvomnibench/videos`.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark lvomnibench \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/lvomnibench/videos \
  --output-dir results/lvomnibench/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check.

## Scores

Answer accuracy and the evaluated count are saved in `metrics.json` under `--output-dir`.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark lvomnibench \
  --predictions results/lvomnibench/punctum25_sft/predictions \
  --output-dir results/lvomnibench/punctum25_sft/scores
```

## Attribution and license

Annotations are from [LVOmniBench](https://huggingface.co/datasets/KD-TAO/LVOmniBench). The source dataset card does not specify an annotation license. This copy does not assign a new license. The supplied file retains the question IDs used in our experiments. Source videos retain their original terms.
