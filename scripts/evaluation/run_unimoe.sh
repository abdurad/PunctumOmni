#!/usr/bin/env bash
set -euo pipefail

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export DECORD_NUM_THREADS="${DECORD_NUM_THREADS:-1}"

# Run from the repository root after following docs/models/unimoe.md.
# --model points to the downloaded Uni-MoE checkpoint directory.
# For four model copies on eight GPUs, set --gpus 8 --gpus-per-model 2.
python -m evaluation.models.unimoe \
  --model checkpoints/Uni-MoE-2.0-Omni \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/unimoe \
  --gpus 2 \
  --gpus-per-model 2
