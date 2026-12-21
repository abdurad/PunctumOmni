# Reinforcement learning

GRPO training for Qwen2.5-Omni-7B, initialized from the base model or Punctum2.5-Omni-SFT.

## Installation

Use a separate Python 3.12 environment. Install PyTorch and vLLM builds compatible with your GPUs, then run from the repository root:

```bash
python -m pip install -r training/rl/requirements.txt
python -m pip install flash-attn --no-build-isolation
```

FFmpeg is required for audiovisual decoding. The configuration uses FlashAttention 2; select `sdpa` in `training/rl/configs/qwen25_omni.yaml` if FlashAttention is unavailable on your hardware.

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

RL reads `train.json` directly; ShareGPT conversion is only needed for SFT. Follow the [shared video download and audio preparation instructions](../sft/README.md#training-data) to obtain the full-length MP4 videos and WAV tracks:

```text
data/PunctumOmni/
├── train.json
└── videos/
    ├── <Video_id>.mp4
    └── <Video_id>.wav
```

## Train

Direct RL from the base model:

```bash
MODEL=Qwen/Qwen2.5-Omni-7B \
OUTPUT_DIR=results/training/punctum25_rl \
bash scripts/training/run_rl.sh
```

RL following SFT:

```bash
MODEL=Punctum2.5-Omni-SFT \
OUTPUT_DIR=results/training/punctum25_sft_rl \
RUN_NAME=Punctum2.5-Omni-SFT+RL \
bash scripts/training/run_rl.sh
```

`MODEL` also accepts a local checkpoint directory. Select the SFT checkpoint as initialization, not an already RL-trained checkpoint. Each run must use a separate output directory. Set `DATA`, `VIDEO_DIR`, and `AUDIO_DIR` if your files are elsewhere.

The launcher defaults to eight GPU processes on one node. The paper runs used 16 nodes with eight GPU processes per node. To launch across nodes, run this on every allocated node, with its own `NODE_RANK`:

```bash
NNODES=16 NODE_RANK=0 MASTER_ADDR="address-of-node-0" \
MASTER_PORT=29500 GPUS_PER_NODE=8 \
MODEL=Punctum2.5-Omni-SFT \
OUTPUT_DIR=results/training/punctum25_sft_rl \
RUN_NAME=Punctum2.5-Omni-SFT+RL \
bash scripts/training/run_rl.sh
```

All nodes need access to the same annotations, media, model files, and output directory. Changing the number of GPU processes changes the effective training and generation batch sizes.

## Weights & Biases and resume

```bash
wandb login
WANDB_PROJECT=PunctumOmni REPORT_TO=wandb \
bash scripts/training/run_rl.sh
```

To resume a run, set `RESUME_FROM_CHECKPOINT` to its checkpoint directory and retain the same configuration, GPU count, and output directory. For W&B continuity, also retain `WANDB_RUN_ID` and set `WANDB_RESUME=allow`.

The output is a text-generation Thinker checkpoint; speech-generation weights are not trained or exported by this script.

## Acknowledgments

The trainer is based on [VideoAuto-R1](https://github.com/IVUL-KAUST/VideoAuto-R1), with PunctumOmni evidence rewards and audiovisual training support. See [NOTICE](NOTICE) and the [upstream license](../../docs/licenses/videoauto_r1/LICENSE).
