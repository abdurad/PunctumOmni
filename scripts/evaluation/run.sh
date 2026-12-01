#!/usr/bin/env bash
set -euo pipefail

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export DECORD_NUM_THREADS="${DECORD_NUM_THREADS:-1}"

# PunctumOmni: --model abdurad/PunctumOmni --subfolder Punctum2.5-Omni-SFT
# Base model: --model Qwen/Qwen2.5-Omni-7B (remove --subfolder below).
# Local model: --model /path/to/checkpoint (remove --subfolder below).
# --family: qwen25 for Qwen2.5-Omni, qwen3 for Qwen3-Omni, and minicpm for MiniCPM-o-4.5.
python -m evaluation.run \
  --model abdurad/PunctumOmni \
  --subfolder Punctum2.5-Omni-SFT \
  --family qwen25 \
  --benchmark punctumomni \
  --annotations data/PunctumOmni-Bench/test.json \
  --prompt-style detailed \
  --video-dir /path/to/videos \
  --output-dir results/qwen25 \
  --gpus 1
