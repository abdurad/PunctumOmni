#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. MODEL accepts an HF model ID or local path.
MODEL="${MODEL:-deepseek-ai/DeepSeek-V3}"
INPUT="${INPUT:-data_construction/examples/questions.json}"
OUTPUT="${OUTPUT:-results/data_construction/screen.jsonl}"

python -m data_construction.screening.screen \
  --model "$MODEL" \
  --input "$INPUT" \
  --output "$OUTPUT" \
  --tensor-parallel "${TENSOR_PARALLEL:-8}" \
  --pipeline-parallel "${PIPELINE_PARALLEL:-2}"
