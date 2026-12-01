# FutureOmni

The 1,034 evaluation questions use `data/futureomni/futureomni_test.json`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official dataset](https://huggingface.co/datasets/OpenMOSS-Team/FutureOmni). Use the question-specific clips from the released test split, named by `qid`, rather than the full source videos. Place the media under `data/futureomni/videos/`:

```text
data/futureomni/
├── futureomni_test.json
└── videos/
    └── <qid>.mp4
```

Use `--video-dir data/futureomni/videos`.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark futureomni \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/futureomni/videos \
  --output-dir results/futureomni/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check.

## Scores

Answer accuracy and the evaluated count are saved in `metrics.json` under `--output-dir`.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark futureomni \
  --predictions results/futureomni/punctum25_sft/predictions \
  --output-dir results/futureomni/punctum25_sft/scores
```

## Attribution and license

Annotations are from [FutureOmni](https://huggingface.co/datasets/OpenMOSS-Team/FutureOmni). The source dataset card declares **Apache 2.0**. The supplied file retains the question IDs and clip mapping used in our experiments. Source videos retain their original terms.
