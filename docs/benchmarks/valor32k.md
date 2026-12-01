# VALOR32K-AVQA v2

The 26,088 evaluation questions use `data/valor32k/test.jsonl`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official dataset](https://huggingface.co/datasets/inesriahi/valor32k-avqa-v2). Place the released video clips directly here, retaining their original filenames and timestamp suffixes. Place the media under `data/valor32k/videos/`:

```text
data/valor32k/
├── test.jsonl
└── videos/
    └── <video_id>_<start>_<end>.mp4
```

Use `--video-dir data/valor32k/videos`.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark valor32k \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/valor32k/videos \
  --output-dir results/valor32k/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check.

## Scores

Answer accuracy and the evaluated count are saved in `metrics.json` under `--output-dir`.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark valor32k \
  --predictions results/valor32k/punctum25_sft/predictions \
  --output-dir results/valor32k/punctum25_sft/scores
```

## Attribution and license

Annotations are from [VALOR32K-AVQA v2](https://huggingface.co/datasets/inesriahi/valor32k-avqa-v2). The source README specifies **research use only**, and its [original LICENSE](../licenses/valor32k/LICENSE) contains **CC BY-NC 4.0**; see the [source repository](https://github.com/inesriahi/valor32k-avqa-2). The supplied file is the flattened test annotation version used in our experiments. Source videos retain their original terms.
