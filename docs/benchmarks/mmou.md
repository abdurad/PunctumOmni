# MMOU (Test-Mini)

The 4,989 evaluation questions use `data/mmou/MMOU_TEST_MINI.json`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Annotations are provided by the [official dataset](https://huggingface.co/datasets/nvidia/MMOU). Download the full videos from the [community-hosted media](https://huggingface.co/datasets/sonalkum/MMOU-Videos). Use the YouTube ID from each annotation’s `video_url` as the filename. Place the media under `data/mmou/videos/`:

```text
data/mmou/
├── MMOU_TEST_MINI.json
└── videos/
    └── <YouTube_video_id>.mp4
```

Use `--video-dir data/mmou/videos`.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark mmou \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/mmou/videos \
  --output-dir results/mmou/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check.

## Scores

Answer accuracy and the evaluated count are saved in `metrics.json` under `--output-dir`.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark mmou \
  --predictions results/mmou/punctum25_sft/predictions \
  --output-dir results/mmou/punctum25_sft/scores
```

## Attribution and license

Annotations are from [MMOU (Test-Mini)](https://huggingface.co/datasets/nvidia/MMOU). The annotation source declares **Apache 2.0**. The file contains 5,000 Test-Mini questions; loading selects the 4,989 questions included in our reported experiments. Grounding scores, when reported, are our adapted evaluation of its temporal annotations. Source videos retain their original terms.
