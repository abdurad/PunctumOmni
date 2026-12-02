# Evaluation

Evaluate PunctumOmni and their corresponding base models on the benchmarks listed below.

Run all commands from the repository root:

```bash
cd PunctumOmni
```

## Installation

Use Python 3.11 and install the requirements for your model family:

```bash
# Qwen2.5-Omni and Qwen3-Omni
python -m pip install -r evaluation/requirements-qwen.txt
```

```bash
# MiniCPM-o-4.5: use a separate environment
python -m pip install -r evaluation/requirements-minicpm.txt
```

Install the PyTorch build appropriate for your GPU. Video processing also requires `ffmpeg` and `ffprobe` on your PATH.

## Benchmarks

| Benchmark | Selection | Included annotations | Instructions |
|---|---|---|---|
| PunctumOmni-Bench | `--benchmark punctumomni` (default) | `data/PunctumOmni-Bench/test.json` | [Setup and command](../docs/benchmarks/punctumomni.md) |
| NExT-GQA | `--benchmark nextgqa` | `data/nextgqa/test.parquet` | [Setup and command](../docs/benchmarks/nextgqa.md) |
| CG-Bench Mini | `--benchmark cgbench` | `data/cgbench/cgbench_mini.json` | [Setup and command](../docs/benchmarks/cgbench.md) |
| EVA-Omni | `--benchmark evaomni` | `data/evaomni/test_file.json` | [Setup and command](../docs/benchmarks/evaomni.md) |
| RVG-Bench | `--benchmark rvgbench` | `data/rvgbench/annotations.jsonl` | [Setup and command](../docs/benchmarks/rvgbench.md) |
| Daily-Omni | `--benchmark dailyomni` | `data/dailyomni/qa.json` | [Setup and command](../docs/benchmarks/dailyomni.md) |
| WorldSense | `--benchmark worldsense` | `data/worldsense/worldsense_flat.json` | [Setup and command](../docs/benchmarks/worldsense.md) |
| OmniVideoBench | `--benchmark omnivideobench` | `data/omnivideobench/data.parquet` | [Setup and command](../docs/benchmarks/omnivideobench.md) |
| FutureOmni | `--benchmark futureomni` | `data/futureomni/futureomni_test.json` | [Setup and command](../docs/benchmarks/futureomni.md) |
| JointAVBench | `--benchmark jointavbench` | `data/jointavbench/jointavbench_fixed.json` | [Setup and command](../docs/benchmarks/jointavbench.md) |
| OmniVideo-Test | `--benchmark omnivideo_test` | `data/omnivideo_test/test_505.jsonl` | [Setup and command](../docs/benchmarks/omnivideo_test.md) |
| LVOmniBench | `--benchmark lvomnibench` | `data/lvomnibench/data.json` | [Setup and command](../docs/benchmarks/lvomnibench.md) |
| AVUT (AV-Human) | `--benchmark avut` | `data/avut/data.json` | [Setup and command](../docs/benchmarks/avut.md) |
| VALOR32K-AVQA v2 | `--benchmark valor32k` | `data/valor32k/test.jsonl` | [Setup and command](../docs/benchmarks/valor32k.md) |
| MMOU (Test-Mini) | `--benchmark mmou` | `data/mmou/MMOU_TEST_MINI.json` | [Setup and command](../docs/benchmarks/mmou.md) |

Each benchmark uses its own prompt and scoring. Users download videos from the respective source repositories; no media is included here.

## Run evaluation

Pass a **PunctumOmni model name**, a **Hugging Face base-model ID**, or a **local checkpoint path** to `--model`. Model files download automatically when needed and are cached for later runs.

For example:

```bash
python -m evaluation.run \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --benchmark punctumomni \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctum25_sft \
  --gpus 1
```

| Model | `--model` | `--family` |
|---|---|---|
| Punctum2.5-Omni-SFT | `Punctum2.5-Omni-SFT` | `qwen25` |
| Punctum2.5-Omni-RL | `Punctum2.5-Omni-RL` | `qwen25` |
| Punctum2.5-Omni-SFT+RL | `Punctum2.5-Omni-SFT-RL` | `qwen25` |
| Punctum3-Omni-SFT | `Punctum3-Omni-SFT` | `qwen3` |
| Punctum-MiniCPM-SFT | `Punctum-MiniCPM-SFT` | `minicpm` |
| Qwen2.5-Omni base | `Qwen/Qwen2.5-Omni-7B` | `qwen25` |
| Qwen3-Omni base | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | `qwen3` |
| MiniCPM-o-4.5 base | `openbmb/MiniCPM-o-4_5` | `minicpm` |

### Local weights

If you already downloaded or trained a model, place its complete Hugging Face checkpoint under the repository's `checkpoints/` directory:

```text
PunctumOmni/
└── checkpoints/
    └── Punctum2.5-Omni-SFT/
        ├── config.json
        ├── model*.safetensors
        └── tokenizer and processor files
```

Using `--model Punctum2.5-Omni-SFT` automatically uses this local copy when present. To use a checkpoint elsewhere, set `--model /path/to/checkpoint`. The checkpoint directory must contain the model configuration, weights, tokenizer, and processor files.

Alternatively, edit the paths and settings in `scripts/evaluation/run.sh`, then run:

```bash
bash scripts/evaluation/run.sh
```

## Options and results

- Use `--gpus 8` to split questions across eight GPUs, with one model copy per GPU.
- For Qwen models requiring multiple GPUs, `--gpus 8 --gpus-per-model 2` runs four model copies, each spanning two GPUs.
- Add `--resume` to continue an interrupted run with the same settings and output directory.
- Add `--limit 8` and use a separate output directory for a quick test.

Scoring runs automatically after inference. The output directory contains `metrics.json` with the selected benchmark’s metrics (accuracy, mIoU, Joint scores, and breakdowns for PunctumOmni-Bench), plus `parsed_predictions.jsonl`, raw predictions under `predictions/`, and worker logs.

## External baseline models

| Model | Inference | Instructions |
|---|---|---|
| Uni-MoE-2.0-Omni | Official model classes | [Model guide](../docs/models/unimoe.md) |
| ChronusOmni | Official audiovisual pipeline | [Model guide](../docs/models/chronus.md) |
| OmniAgent | Native agent evaluator | [Model guide](../docs/models/omniagent.md) |
| OmniVideo | Qwen2.5-Omni audiovisual pipeline | [Model guide](../docs/models/omnivideo.md) |
| Time-R1 | Official vLLM pipeline | [Model guide](../docs/models/timer1.md) |
| VideoChat-R1 | Official grounded-QA pipeline | [Model guide](../docs/models/videochatr1.md) |
| TimeLens | Native grounding pipeline | [Model guide](../docs/models/timelens.md) |
| Gemini | Gemini API | [API guide](../docs/models/gemini.md) |

Follow each guide for environment setup, weights, and its launch command. Uni-MoE has completed GPU validation; the new wrappers await GPU/API validation.
