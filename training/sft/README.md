# Supervised fine-tuning

SFT of Qwen2.5-Omni-7B on PunctumOmni using LLaMA-Factory. For MiniCPM-o-4.5 and Qwen3-Omni, see the [MiniCPM guide](README-minicpm.md) and [Qwen3 guide](README-qwen3.md).

## Installation

Use a separate Python 3.11 environment with PyTorch builds compatible with your GPUs. Run these commands from the PunctumOmni repository root:

```bash
git clone https://github.com/hiyouga/LLaMA-Factory.git external/LLaMA-Factory
git -C external/LLaMA-Factory checkout d0eaa10b0c1c198101820572e995fed5ff014178
python -m pip install -r training/sft/requirements.txt
python -m pip install -e ./external/LLaMA-Factory
```

Copy the supplied audiovisual support files into the checkout:

```bash
cp training/sft/support/mm_plugin.py external/LLaMA-Factory/src/llamafactory/data/mm_plugin.py
cp training/sft/support/template.py external/LLaMA-Factory/src/llamafactory/data/template.py
```

`mm_plugin.py` is sourced from [OmniVideo-100K](https://github.com/MiG-NJU/OmniVideo-100K/tree/main/finetune/llamafactory). `template.py` follows the same source with the `discarding_history_cot` compatibility argument from our training checkout. Both retain their original copyright and license notices.

FFmpeg is required for audiovisual decoding.

## Training data

Request access on the [PunctumOmni dataset page](https://huggingface.co/datasets/abdurad/PunctumOmni); approval is automatic. Authenticate, then download `train.json`:

```bash
hf auth login
```

```python
from huggingface_hub import hf_hub_download

hf_hub_download(
    repo_id="abdurad/PunctumOmni",
    repo_type="dataset",
    filename="train.json",
    local_dir="data/PunctumOmni",
    token=True,
)
```

Training videos are available as `train_videos.zip` (20,767 videos, 311.88 GB). Download and extract them:

```python
from zipfile import ZipFile

archive = hf_hub_download(
    repo_id="abdurad/PunctumOmni",
    repo_type="dataset",
    filename="train_videos.zip",
    local_dir="data/PunctumOmni",
    token=True,
)
with ZipFile(archive) as videos:
    videos.extractall("data/PunctumOmni")
```

The MP4 files include audio. Extract the mono 16 kHz WAV tracks required for training, skipping existing files:

```bash
for video in data/PunctumOmni/videos/*.mp4; do
  audio="${video%.mp4}.wav"
  if [ ! -f "$audio" ]; then
    ffmpeg -nostdin -v error -i "$video" -vn -ac 1 -ar 16000 "$audio"
  fi
done
```

The resulting layout is:

```text
data/PunctumOmni/
├── train.json
└── videos/
    ├── <Video_id>.mp4
    └── <Video_id>.wav
```

Convert the annotations into the ShareGPT file used for SFT:

```bash
python training/sft/prepare_data.py \
  --input data/PunctumOmni/train.json \
  --output data/PunctumOmni/sharegpt_train_stage1.json
```

This preserves the evidence-before-answer instruction and truncates timestamps to whole seconds. Media paths are relative to `MEDIA_DIR`.

## Train

```bash
MODEL=Qwen/Qwen2.5-Omni-7B \
OUTPUT_DIR=results/training/punctum25_sft \
bash scripts/training/run_sft.sh
```

`MODEL` also accepts a local checkpoint directory. Set `LLAMAFACTORY_DIR`, `DATA`, or `MEDIA_DIR` if your files are elsewhere. The launcher creates the dataset registration and runtime configuration beside the output directory.

Training defaults to one node with eight GPU processes. Set `GPUS_PER_NODE` to change this; the effective batch size changes with it. Settings are in [configs/qwen25_omni.yaml](configs/qwen25_omni.yaml).

For Weights & Biases:

```bash
wandb login
WANDB_PROJECT=PunctumOmni REPORT_TO=wandb \
bash scripts/training/run_sft.sh
```

To resume, set `RESUME_FROM_CHECKPOINT` and retain the same configuration and output directory.

## Output

LLaMA-Factory saves the trained Thinker checkpoint. Its official merge utility can restore the full model with the base speech-generation components:

```bash
python external/LLaMA-Factory/scripts/qwen_omni_merge.py save_full \
  --model_path Qwen/Qwen2.5-Omni-7B \
  --thinker_path results/training/punctum25_sft \
  --save_path results/training/punctum25_sft_full
```

## Acknowledgments

Training uses [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) and audiovisual support from [OmniVideo-100K](https://github.com/MiG-NJU/OmniVideo-100K). Their original licenses are retained under [docs/licenses](../../docs/licenses/README.md).
