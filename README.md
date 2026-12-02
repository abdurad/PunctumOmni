<h2 align="center">
  <img src="assets/branding/punctumomni-wordmark.png" width="560" alt="PunctumOmni"><br>
  An Evidence-Centric Audiovisual Question Answering Dataset<br> for Temporally Grounded Omni-MLLMs
</h2>

<p align="center">
  <!-- Replace each # with the author's webpage or Google Scholar URL. -->
  <a href="https://scholar.google.com/citations?user=IHrBjIEAAAAJ&hl=en">Abduljalil Radman</a> ·
  <a href="">Iram Fatima Aulakh</a> ·
  <a href="https://scholar.google.com/citations?user=Iw3PdBIAAAAJ&hl=fr">Ines Riahi</a> ·
  <a href="https://scholar.google.com/citations?user=XnrVKRoAAAAJ&hl=en">Zixin Guo</a> ·
  <a href="https://scholar.google.com/citations?user=qQP6WXIAAAAJ&hl=en">Jorma Laaksonen</a>
</p>

<p align="center">
  <a href="https://abdurad.github.io/PunctumOmni/"><img src="assets/badges/project-page.svg" alt="Project Page"></a>
  <img src="assets/badges/arxiv.svg" alt="arXiv">
  <img src="assets/badges/paper.svg" alt="Paper">
  <a href="https://huggingface.co/datasets/abdurad/PunctumOmni"><img src="assets/badges/dataset.svg" alt="Dataset"></a>
  <a href="https://huggingface.co/abdurad/PunctumOmni"><img src="assets/badges/models.svg" alt="Models"></a>
  <img src="assets/badges/leaderboard.svg" alt="Leaderboard">
</p>

This is the official repository for the paper **"PunctumOmni: An Evidence-Centric Audiovisual Question Answering Dataset for Temporally Grounded Omni-MLLMs"**.

## Overview

**PunctumOmni** provides supervision for training omni-modal large language models (omni-MLLMs) to identify supporting temporal evidence and predict answers to audiovisual questions. It includes a training dataset and **PunctumOmni-Bench**, a human-reviewed benchmark that jointly evaluates answer correctness and supporting temporal evidence.

Our PunctumOmni models are developed through supervised fine-tuning (SFT) of Qwen2.5-Omni, Qwen3-Omni, and MiniCPM-o-4.5, and reinforcement learning (RL) of Qwen2.5-Omni.

## Release status

- [x] PunctumOmni-Bench annotations and dataset card.
- [x] Evaluation code for PunctumOmni-Bench and external benchmarks.
- [x] External baseline evaluation wrappers and guides.
- [x] Qwen2.5-based SFT, RL, and SFT+RL weights uploaded to Hugging Face.
- [ ] Remaining model releases.
- [ ] Training annotations and benchmark video download.
- [ ] SFT and RL training code.
- [ ] Data-construction pipeline code.
- [ ] Project page, paper, and leaderboard.

See the [release checklist](docs/release_status.md) for detailed progress.

## Dataset

| Split | Videos | Question–answer pairs |
|---|---:|---:|
| PunctumOmni training set | 20,767 | 27,672 |
| PunctumOmni-Bench | 675 | 784 |

Questions cover **Audio**, **Visual**, and **Audio-Visual** evidence requirements and five question types: Temporal-Order, Causal-Reasoning, Relational-Reasoning, Contextual-Understanding, and Event-Recognition. Each question has four answer options and an annotated supporting temporal interval. The benchmark has 196 correct answers for each option letter.

Benchmark annotations are included in [`data/PunctumOmni-Bench/test.json`](data/PunctumOmni-Bench/test.json) and hosted on [Hugging Face](https://huggingface.co/datasets/abdurad/PunctumOmni). Each annotation contains:

```text
Video_id, Duration, Timestamp, Category, Type,
Modality, Question, Choice, Answer, Q_id
```

**Training annotations and benchmark videos: Coming soon.** Source videos can currently be obtained from [ChronusAV](https://huggingface.co/datasets/mxxxxxxxxxxxxxxxxx/ChronusAV/tree/main/raw_videos). See the [benchmark setup guide](docs/benchmarks/punctumomni.md) for video placement.

## Models

| Model | Base model | Training | Weights |
|---|---|---|---|
| Punctum2.5-Omni-SFT | Qwen2.5-Omni-7B | SFT | [Hugging Face](https://huggingface.co/abdurad/PunctumOmni/tree/main/Punctum2.5-Omni-SFT) |
| Punctum2.5-Omni-RL | Qwen2.5-Omni-7B | Direct RL | [Hugging Face](https://huggingface.co/abdurad/PunctumOmni/tree/main/Punctum2.5-Omni-RL) |
| Punctum2.5-Omni-SFT+RL | Qwen2.5-Omni-7B | SFT followed by RL | [Hugging Face](https://huggingface.co/abdurad/PunctumOmni/tree/main/Punctum2.5-Omni-SFT-RL) |
| Punctum3-Omni-SFT | Qwen3-Omni-30B-A3B-Instruct | SFT | Coming soon |
| Punctum-MiniCPM-SFT | MiniCPM-o-4.5 | SFT | Coming soon |

The SFT+RL checkpoint is named `Punctum2.5-Omni-SFT-RL` in the Hugging Face repository and evaluation commands.

## Evaluation

Run commands from the repository root. Install the requirements for your model family and download the benchmark videos following the [evaluation guide](evaluation/README.md).

For Qwen2.5-Omni-based models:

```bash
python -m pip install -r evaluation/requirements-qwen.txt

python -m evaluation.run \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --benchmark punctumomni \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/punctum25_sft \
  --gpus 1
```

Model files download automatically from Hugging Face. A local checkpoint path can also be supplied with `--model`. Use `--gpus 8` for eight GPU workers or add `--resume` to continue an interrupted run. Results are saved under `--output-dir`, including `metrics.json` and raw predictions.

- **PunctumOmni-Bench:** [data setup and evaluation](docs/benchmarks/punctumomni.md).
- **External benchmarks:** [benchmark guides](evaluation/README.md#benchmarks).
- **External baseline models:** [model-specific guides](evaluation/README.md#external-baseline-models).

## Training

SFT and RL training scripts, configurations, and instructions are **coming soon** under [`training/`](training/).

## Data construction

PunctumOmni is constructed using open-weight models with audiovisual temporal references from ChronusAV. The construction pipeline includes question–answer generation and automated screening, followed by human review for PunctumOmni-Bench.

Pipeline code and prompts are **coming soon** under [`data_construction/`](data_construction/).

## Results

Performance on **PunctumOmni-Bench**, as reported in the paper. All scores are percentages. Joint@0.5 requires both a correct answer and temporal evidence IoU ≥ 0.5.

| Model | Accuracy ↑ | mIoU ↑ | Joint@0.5 ↑ |
|---|---:|---:|---:|
| Gemini-2.5-Pro | 70.79 | 24.61 | 17.09 |
| Gemini-3.5-Flash | 70.03 | 32.75 | 26.28 |
| Time-R1 (7B) | 43.24 | 18.26 | — |
| VideoChat-R1 (7B) | 37.37 | 20.35 | 6.63 |
| TimeLens (7B) | — | 17.88 | — |
| ChronusOmni | 53.83 | 16.69 | — |
| OmniAgent | 53.19 | 13.71 | — |
| OmniVideo | 60.20 | — | — |
| Qwen2.5-Omni | 48.09 | 8.08 | 2.93 |
| MiniCPM-o-4.5 | 63.52 | 5.25 | 1.53 |
| Uni-MoE-2.0-Omni | 52.04 | 13.45 | 6.76 |
| Qwen3-Omni | 57.78 | 8.66 | 3.32 |
| **Punctum2.5-Omni-SFT** | 67.35 | 35.48 | 25.13 |
| **Punctum-MiniCPM-SFT** | 71.30 | 17.05 | 10.33 |
| **Punctum3-Omni-SFT** | **74.36** | 33.17 | **27.81** |
| **Punctum2.5-Omni-RL** | 54.46 | 31.71 | 17.22 |
| **Punctum2.5-Omni-SFT+RL** | 67.60 | **38.02** | 27.30 |

A dash indicates an unreported metric. Time-R1, ChronusOmni, and OmniAgent use separate answering and grounding evaluations; TimeLens is evaluated for grounding only, and OmniVideo for answer accuracy only.

## Acknowledgements

We thank the authors of [OmniVideo-100K](https://github.com/MiG-NJU/OmniVideo-100K) for providing their training and evaluation code, the authors of [VideoAuto-R1](https://github.com/IVUL-KAUST/VideoAuto-R1) for their RL training framework, and the authors of [ChronusAV](https://huggingface.co/datasets/mxxxxxxxxxxxxxxxxx/ChronusAV) for making their audiovisual data available. We also thank the developers of [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), [Qwen2.5-Omni](https://huggingface.co/Qwen/Qwen2.5-Omni-7B), [Qwen3-Omni](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct), and [MiniCPM-o-4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) for their models and tools, and the authors of the [external benchmarks](evaluation/README.md#benchmarks) for their evaluation resources.

## License

The code is licensed under the [PunctumOmni Research License](LICENSE) for noncommercial academic research and education. Commercial or production use requires separate written permission. Upstream components and datasets retain their respective licenses; see the [benchmark guides](docs/benchmarks/) and [third-party license notices](docs/licenses/README.md).

## Citation

The citation will be added when the paper is available.
