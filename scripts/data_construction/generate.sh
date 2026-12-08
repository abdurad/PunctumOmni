#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. MODEL accepts an HF model ID or local path.
MODEL="${MODEL:-Qwen/Qwen3-235B-A22B-Instruct-2507}"
INPUT="${INPUT:-data_construction/examples/captions.json}"
OUTPUT="${OUTPUT:-results/data_construction/generate.jsonl}"

python -m data_construction.generation.generate \
  --model "$MODEL" \
  --input "$INPUT" \
  --output "$OUTPUT" \
  --tensor-parallel "${TENSOR_PARALLEL:-8}" \
  --pipeline-parallel "${PIPELINE_PARALLEL:-2}"
