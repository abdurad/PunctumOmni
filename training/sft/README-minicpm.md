# MiniCPM-o-4.5 supervised fine-tuning

SFT of MiniCPM-o-4.5 on PunctumOmni using LLaMA-Factory.

## Installation

Use a separate Python 3.11 environment with PyTorch builds compatible with your GPUs. Run from the repository root:

```bash
git clone https://github.com/hiyouga/LLaMA-Factory.git external/LLaMA-Factory-MiniCPM
git -C external/LLaMA-Factory-MiniCPM checkout 8bedfafa4e9f677b20fb5c61fd3a86a60efcd99d
python -m pip install -r training/sft/requirements-minicpm.txt
python -m pip install -e ./external/LLaMA-Factory-MiniCPM
cp training/sft/support/minicpm/mm_plugin.py external/LLaMA-Factory-MiniCPM/src/llamafactory/data/mm_plugin.py
cp training/sft/support/minicpm/template.py external/LLaMA-Factory-MiniCPM/src/llamafactory/data/template.py
```

FFmpeg is required for audiovisual decoding. The supplied support files follow the MiniCPM training checkout and retain the original LLaMA-Factory license notices.

## Training data

Follow the shared [training-data instructions](README.md#training-data) to download `train.json` from Hugging Face and convert it to `sharegpt_train_stage1.json`. MiniCPM uses the same converted file and media layout as Qwen2.5-Omni.

## Train

```bash
MODEL=openbmb/MiniCPM-o-4_5 \
OUTPUT_DIR=results/training/punctum_minicpm_sft \
bash scripts/training/run_sft_minicpm.sh
```

`MODEL` also accepts a local checkpoint directory. Training uses eight GPU processes by default. Settings are in [configs/minicpm_o45.yaml](configs/minicpm_o45.yaml).

For Weights & Biases:

```bash
wandb login
WANDB_PROJECT=PunctumOmni REPORT_TO=wandb \
bash scripts/training/run_sft_minicpm.sh
```

Set `DATA`, `MEDIA_DIR`, or `LLAMAFACTORY_DIR` if your files are elsewhere. Set `RESUME_FROM_CHECKPOINT` to resume training with the same configuration and output directory.
