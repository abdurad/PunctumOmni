# OmniVideo-Test

The 505 evaluation questions use `data/omnivideo_test/test_505.jsonl`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official dataset](https://huggingface.co/datasets/MiG-NJU/OmniVideo-100K). Use the question-specific test clips, named by `question_id`, rather than the full source videos. Place the media under `data/omnivideo_test/videos/`:

```text
data/omnivideo_test/
├── test_505.jsonl
└── videos/
    └── <question_id>.mp4
```

Use `--video-dir data/omnivideo_test/videos`.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark omnivideo_test \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/omnivideo_test/videos \
  --output-dir results/omnivideo_test/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check.

## Scores

Answer accuracy and the evaluated count are saved in `metrics.json` under `--output-dir`.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark omnivideo_test \
  --predictions results/omnivideo_test/punctum25_sft/predictions \
  --output-dir results/omnivideo_test/punctum25_sft/scores
```

## Attribution and license

Annotations are from [OmniVideo-Test](https://huggingface.co/datasets/MiG-NJU/OmniVideo-100K). The source dataset card declares **Apache 2.0**; the [source repository license](../licenses/omnivideo100k/LICENSE) is retained. The supplied file is the 505-question test annotation version used in our experiments. Source videos retain their original terms.
