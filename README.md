<h2 align="center">
  <img src="assets/branding/punctumomni-wordmark.png" width="560" alt="PunctumOmni"><br>
  An Evidence-Centric Audiovisual Question Answering Dataset<br> for Temporally Grounded Omni-MLLMs
</h2>

<p align="center">
  <!-- Replace each # with the author's webpage or Google Scholar URL. -->
  <a href="https://scholar.google.com/citations?user=IHrBjIEAAAAJ&hl=en">Abduljalil Radman</a> ·
  <a href="https://www.kau.se/en/employees/iram-fatima-aulakh">Iram Fatima Aulakh</a> ·
  <a href="https://scholar.google.com/citations?user=Iw3PdBIAAAAJ&hl=fr">Ines Riahi</a> ·
  <a href="https://scholar.google.com/citations?user=XnrVKRoAAAAJ&hl=en">Zixin Guo</a> ·
  <a href="https://scholar.google.com/citations?user=qQP6WXIAAAAJ&hl=en">Jorma Laaksonen</a>
</p>

<p align="center">
  <a href="https://abdurad.github.io/PunctumOmni/?v=20261204"><img src="assets/badges/project-page.svg" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.05855"><img src="assets/badges/arxiv.svg" alt="arXiv"></a>
  <!-- <img src="assets/badges/paper.svg" alt="Paper"> -->
  <a href="https://huggingface.co/datasets/abdurad/PunctumOmni"><img src="assets/badges/dataset.svg" alt="Dataset"></a>
  <a href="https://huggingface.co/abdurad/PunctumOmni"><img src="assets/badges/models.svg" alt="Models"></a>
  <a href="https://abdurad.github.io/PunctumOmni/?v=20261204#results"><img src="assets/badges/leaderboard.svg" alt="Leaderboard"></a>
</p>

This is the official repository for the paper **"PunctumOmni: An Evidence-Centric Audiovisual Question Answering Dataset for Temporally Grounded Omni-MLLMs"**.

<a id="news"></a>

## 📰 News

- **2026.12.21:** Training and benchmark videos are available on our [Hugging Face dataset](https://huggingface.co/datasets/abdurad/PunctumOmni) with automatically approved gated access.

- **2026.12.09:** [PunctumOmni training annotations](https://huggingface.co/datasets/abdurad/PunctumOmni), [Gemini API evaluation code](docs/models/gemini.md), and Qwen3-Omni [SFT training code](training/sft/README-qwen3.md) and [model weights](https://huggingface.co/abdurad/PunctumOmni/tree/main/Punctum3-Omni-SFT) are available.
- **2026.12.08:** The [dataset construction pipeline](data_construction/README.md), MiniCPM-o-4.5 [SFT training code](training/sft/README-minicpm.md), and [model weights](https://huggingface.co/abdurad/PunctumOmni/tree/main/Punctum-MiniCPM-SFT) are available.
- **2026.12.07:** Qwen2.5-Omni [SFT](training/sft/README.md) and [GRPO training code](training/rl/README.md), configurations, and launch instructions are now available.
- **2026.12.04:** The [arXiv paper](https://arxiv.org/abs/2612.05855) and [project page](https://abdurad.github.io/PunctumOmni/) are available, including interactive dataset examples, statistics, results, and the [leaderboard](https://abdurad.github.io/PunctumOmni/#results). Leaderboard results can be [submitted for review](https://github.com/abdurad/PunctumOmni/issues/new?template=leaderboard_submission.yml).
- **2026.12.03:** Evaluation code for PunctumOmni-Bench and external benchmarks, together with external baseline model guides, is available in this repository.

<a id="release-status"></a>

## ✅ Release status

- [x] Paper, project page, and leaderboard.
- [x] PunctumOmni-Bench annotations.
- [x] PunctumOmni training annotations.
- [x] Benchmark evaluation code and baseline guides.
- [x] Gemini API evaluation wrapper and launcher.
- [x] Qwen2.5-Omni SFT and RL training code.
- [x] MiniCPM-o-4.5 SFT training code.
- [x] Qwen3-Omni SFT training code.
- [x] Qwen2.5-based SFT and RL model weights.
- [x] MiniCPM-o-4.5 model weights.
- [x] Qwen3-Omni model weights.
- [x] Dataset construction pipeline.
- [x] PunctumOmni training and benchmark videos.

<a id="overview"></a>

## 🔎 Overview

**PunctumOmni** provides supervision for training omni-modal large language models (omni-MLLMs) to identify supporting temporal evidence and predict answers to audiovisual questions. It includes a training dataset and **PunctumOmni-Bench**, a human-reviewed benchmark that jointly evaluates answer correctness and supporting temporal evidence.

PunctumOmni models are developed through supervised fine-tuning (SFT) of Qwen2.5-Omni, Qwen3-Omni, and MiniCPM-o-4.5, and reinforcement learning (RL) of Qwen2.5-Omni, using the training set of PunctumOmni.

<a id="quick-navigation"></a>

## 🧭 Quick Navigation

- **[Installation](#installation)** — environment setup for inference and evaluation.
- **[PunctumOmni Models](#punctumomni-models)** — checkpoints and model usage.
- **[Evaluation on PunctumOmni-Bench](#evaluation-on-punctumomni-bench)** — benchmark setup and evaluation commands.
- **[Training on PunctumOmni](#training-on-punctumomni)** — SFT and RL training guides and configurations.
- **[Data Construction](#data-construction)** — caption-based QA generation, screening, and refinement.

<a id="installation"></a>

## 📦 Installation

Clone the repository and enter its root directory:

```bash
git clone https://github.com/abdurad/PunctumOmni.git
cd PunctumOmni
```

Use Python 3.11 in a separate environment. For Qwen2.5-Omni and Qwen3-Omni:

```bash
conda create -n punctumomni python=3.11 -y
conda activate punctumomni
python -m pip install -r evaluation/requirements-qwen.txt
```

For MiniCPM-o-4.5, use a separate environment:

```bash
conda create -n punctumomni-minicpm python=3.11 -y
conda activate punctumomni-minicpm
python -m pip install -r evaluation/requirements-minicpm.txt
```

Install the PyTorch build appropriate for your GPU. Video processing requires `ffmpeg` and `ffprobe` on your PATH. External baseline models use their own environments; follow the [model guides](evaluation/README.md#external-baseline-models).

<a id="punctumomni-models"></a>

## 🤖 PunctumOmni Models

The models predict supporting temporal evidence and answers to audiovisual questions. Available checkpoints are hosted in our [Hugging Face model repository](https://huggingface.co/abdurad/PunctumOmni).

| Model | Base model | Training | Weights |
|---|---|---|---|
| Punctum2.5-Omni-SFT | Qwen2.5-Omni-7B | SFT | [Hugging Face](https://huggingface.co/abdurad/PunctumOmni/tree/main/Punctum2.5-Omni-SFT) |
| Punctum2.5-Omni-RL | Qwen2.5-Omni-7B | Direct RL | [Hugging Face](https://huggingface.co/abdurad/PunctumOmni/tree/main/Punctum2.5-Omni-RL) |
| Punctum2.5-Omni-SFT+RL | Qwen2.5-Omni-7B | SFT followed by RL | [Hugging Face](https://huggingface.co/abdurad/PunctumOmni/tree/main/Punctum2.5-Omni-SFT-RL) |
| Punctum3-Omni-SFT | Qwen3-Omni-30B-A3B-Instruct | SFT | [Hugging Face](https://huggingface.co/abdurad/PunctumOmni/tree/main/Punctum3-Omni-SFT) |
| Punctum-MiniCPM-SFT | MiniCPM-o-4.5 | SFT | [Hugging Face](https://huggingface.co/abdurad/PunctumOmni/tree/main/Punctum-MiniCPM-SFT) |

The SFT+RL checkpoint is named `Punctum2.5-Omni-SFT-RL` in the Hugging Face repository and evaluation commands.

The evaluation code accepts a PunctumOmni model name, a Hugging Face base-model ID, or a local checkpoint path. Model files download automatically when needed:

| Model source | Example argument |
|---|---|
| PunctumOmni checkpoint | `--model Punctum2.5-Omni-SFT` |
| Corresponding base model | `--model Qwen/Qwen2.5-Omni-7B` |
| Local checkpoint | `--model checkpoints/Punctum2.5-Omni-SFT` |

Select `--family qwen25`, `--family qwen3`, or `--family minicpm` for the corresponding model family. A complete evaluation command is provided below.

<a id="evaluation-on-punctumomni-bench"></a>

## 📊 Evaluation on PunctumOmni-Bench

Benchmark annotations are included in [`data/PunctumOmni-Bench/test.json`](data/PunctumOmni-Bench/test.json) and available on [Hugging Face](https://huggingface.co/datasets/abdurad/PunctumOmni). Benchmark videos are available from the same dataset as `test_videos.zip`. Request access on Hugging Face before downloading; approval is automatic.

Follow the [benchmark setup guide](docs/benchmarks/punctumomni.md) and place the videos under `data/PunctumOmni-Bench/videos/`. Run evaluation from the repository root:

```bash
python -m evaluation.run \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --benchmark punctumomni \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers or add `--resume` to continue an interrupted run. Scores and predictions are saved under `--output-dir`, including `metrics.json`.

For external benchmarks and baseline models, see the [evaluation guide](evaluation/README.md).

<a id="training-on-punctumomni"></a>

## 🏋️ Training on PunctumOmni

For Qwen2.5-Omni, see the [SFT guide](training/sft/README.md) for LLaMA-Factory setup and the [RL guide](training/rl/README.md) for direct RL or RL following SFT.

For MiniCPM-o-4.5 and Qwen3-Omni, see the [MiniCPM SFT guide](training/sft/README-minicpm.md) and [Qwen3 SFT guide](training/sft/README-qwen3.md).

Training annotations are available on [Hugging Face](https://huggingface.co/datasets/abdurad/PunctumOmni), with training videos available as `train_videos.zip`. See the [training-data instructions](training/sft/README.md#training-data) for access, downloads, and ShareGPT conversion.

<a id="data-construction"></a>

## 🛠️ Data Construction

Use our [data-construction tools](data_construction/README.md) to generate and refine QA annotations from temporally aligned audio and visual captions using open-weight models. The guide provides input examples, prompts, and launch commands.

<a id="acknowledgements"></a>

## 🙏 Acknowledgements

We thank the authors of [OmniVideo-100K](https://github.com/MiG-NJU/OmniVideo-100K) for providing their training and evaluation code, the authors of [VideoAuto-R1](https://github.com/IVUL-KAUST/VideoAuto-R1) for their RL training framework, and the authors of [ChronusAV](https://huggingface.co/datasets/mxxxxxxxxxxxxxxxxx/ChronusAV) for making their audiovisual data available. We also thank the developers of [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), [Qwen2.5-Omni](https://huggingface.co/Qwen/Qwen2.5-Omni-7B), [Qwen3-Omni](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct), and [MiniCPM-o-4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) for their models and tools, and the authors of the [external benchmarks](evaluation/README.md#benchmarks) for their evaluation resources.

<a id="license"></a>

## 📄 License

The code is licensed under the [PunctumOmni Research License](LICENSE) for noncommercial academic research and education. Commercial or production use requires separate written permission. Upstream components and datasets retain their respective licenses; see the [benchmark guides](docs/benchmarks/) and [third-party license notices](docs/licenses/README.md).

We respect the rights of content creators and copyright holders. If you believe any video included in PunctumOmni infringes your rights or should be excluded, please [contact us](https://github.com/abdurad/PunctumOmni/issues/new). We will review your request and remove the corresponding content from this website and future dataset releases as appropriate.

<a id="citation"></a>

## 📚 Citation

If you use PunctumOmni in your research, please cite:

```bibtex
@misc{radman2026punctumomnievidencecentricaudiovisualquestion,
  title={PunctumOmni: An Evidence-Centric Audiovisual Question Answering Dataset for Temporally Grounded Omni-MLLMs},
  author={Abduljalil Radman and Iram Fatima Aulakh and Ines Riahi and Zixin Guo and Jorma Laaksonen},
  year={2026},
  eprint={2612.05855},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.05855},
}
```
