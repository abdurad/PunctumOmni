# Qwen3-Omni supervised fine-tuning

SFT of Qwen3-Omni-30B-A3B-Instruct on PunctumOmni using LLaMA-Factory.

## Installation

Use the same [environment and audiovisual support files](README.md#installation) as Qwen2.5-Omni. No additional support files are required.

## Training data

Follow the shared [training-data instructions](README.md#training-data) to download `train.json` and convert it to `sharegpt_train_stage1.json`. Qwen3 uses the same converted file and media layout.

## Train

The configuration uses two nodes with eight GPU processes per node. Run the following command on **each node**, setting `NODE_RANK` to `0` on the first and `1` on the second:

```bash
NNODES=2 NODE_RANK=0 \
MASTER_ADDR="address-of-node-0" MASTER_PORT=29500 \
GPUS_PER_NODE=8 \
MODEL=Qwen/Qwen3-Omni-30B-A3B-Instruct \
OUTPUT_DIR=results/training/punctum3_sft \
bash scripts/training/run_sft_qwen3.sh
```

Both nodes must use the same `MASTER_ADDR`, `MASTER_PORT`, and shared output directory, and have access to the same annotations, media, model, and LLaMA-Factory checkout. `MODEL` also accepts a local checkpoint path.

Settings are in [configs/qwen3_omni.yaml](configs/qwen3_omni.yaml). Training uses the `qwen3_omni_nothink` template, a learning rate of `5e-6`, and two gradient-accumulation steps. With 16 GPU processes, the effective batch size is 32. Changing the GPU count changes the effective batch size.

For a single-node run on hardware with sufficient memory, set `NNODES=1`.

## Weights & Biases and resume

```bash
wandb login
```

Add `WANDB_PROJECT=PunctumOmni REPORT_TO=wandb` to the launch command on both nodes to enable tracking. To resume, set `RESUME_FROM_CHECKPOINT` on both nodes and retain the same configuration, GPU count, and output directory.

Set `DATA`, `MEDIA_DIR`, or `LLAMAFACTORY_DIR` if your files are elsewhere.

## Output

The trained checkpoint contains the Thinker components. To restore the complete model with the base speech-generation components:

```bash
python external/LLaMA-Factory/scripts/qwen_omni_merge.py save_full \
  --model_path Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --thinker_path results/training/punctum3_sft \
  --save_path results/training/punctum3_sft_full
```
