#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root in the MiniCPM training environment.
export LLAMAFACTORY_DIR="${LLAMAFACTORY_DIR:-external/LLaMA-Factory-MiniCPM}"
export MODEL="${MODEL:-openbmb/MiniCPM-o-4_5}"
export OUTPUT_DIR="${OUTPUT_DIR:-results/training/punctum_minicpm_sft}"
export RUN_NAME="${RUN_NAME:-Punctum-MiniCPM-SFT}"
export CONFIG="${CONFIG:-training/sft/configs/minicpm_o45.yaml}"
export SUPPORT_DIR="training/sft/support/minicpm"

bash scripts/training/run_sft.sh
