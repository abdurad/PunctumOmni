#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. MODEL accepts an HF model ID or local path.
# STAGE: assess_quality, repair_annotations, audit_timestamps, or improve_distractors.
STAGE="${STAGE:-assess_quality}"
MODEL="${MODEL:-deepseek-ai/DeepSeek-R1}"
INPUT="${INPUT:-data_construction/examples/questions.json}"
OUTPUT="${OUTPUT:-results/data_construction/refine.jsonl}"
MAX_TOKENS="${MAX_TOKENS:-4096}"

python -m data_construction.refinement.${STAGE} \
  --model "$MODEL" \
  --input "$INPUT" \
  --output "$OUTPUT" \
  --tensor-parallel "${TENSOR_PARALLEL:-8}" \
  --pipeline-parallel "${PIPELINE_PARALLEL:-2}" \
  --max-tokens "$MAX_TOKENS"
