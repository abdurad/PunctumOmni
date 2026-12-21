# PunctumOmni-Bench

The 784 human-reviewed benchmark questions are included in `data/PunctumOmni-Bench/test.json`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Benchmark videos are available as `test_videos.zip` (675 videos, 10.55 GB). Request access on the [dataset page](https://huggingface.co/datasets/abdurad/PunctumOmni); approval is automatic. Authenticate and download from the repository root:

```bash
hf auth login
```

```python
from huggingface_hub import hf_hub_download
from zipfile import ZipFile

archive = hf_hub_download(
    repo_id="abdurad/PunctumOmni",
    repo_type="dataset",
    filename="test_videos.zip",
    local_dir="data/PunctumOmni-Bench",
    token=True,
)
with ZipFile(archive) as videos:
    videos.extractall("data/PunctumOmni-Bench")
```

The archive contains full-length MP4 videos with audio. After extraction:

```text
data/PunctumOmni-Bench/
├── test.json
└── videos/
    └── <Video_id>.mp4
```

Use `--video-dir data/PunctumOmni-Bench/videos`.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark punctumomni \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check.

## Scores

Results are saved in `metrics.json`, including the actual evaluated count for each run.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark punctumomni \
  --predictions results/punctumomni/punctum25_sft/predictions \
  --output-dir results/punctumomni/punctum25_sft/scores
```

## Optional prompt comparison

Reported evaluations use the detailed prompt for both base and fine-tuned models. In our Qwen2.5-Omni comparison, detailed instructions gave the base model stronger grounding performance. This prompt is selected automatically.

To test the original short prompt on PunctumOmni-Bench, add `--prompt-style simple` and use a separate results directory:

```bash
python -m evaluation.run \
  --benchmark punctumomni \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctum25_sft_simple \
  --gpus 1 \
  --prompt-style simple
```

You can also select a base model with its Hugging Face ID. The short-prompt option is available only for PunctumOmni-Bench.

## Attribution and license

PunctumOmni annotations are available from our [Hugging Face dataset](https://huggingface.co/datasets/abdurad/PunctumOmni) under CC BY-NC 4.0. Source videos retain their original terms.
