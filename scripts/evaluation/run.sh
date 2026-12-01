#!/usr/bin/env bash
set -euo pipefail

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export DECORD_NUM_THREADS="${DECORD_NUM_THREADS:-1}"

# PunctumOmni: --model Punctum2.5-Omni-SFT (downloads from HF automatically).
# Base model: --model Qwen/Qwen2.5-Omni-7B
# Local model: --model checkpoints/Punctum2.5-Omni-SFT or another checkpoint path.
# --family: qwen25 for Qwen2.5-Omni, qwen3 for Qwen3-Omni, and minicpm for MiniCPM-o-4.5.
python -m evaluation.run \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --benchmark punctumomni \
  --annotations data/PunctumOmni-Bench/test.json \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/qwen25 \
  --gpus 1
