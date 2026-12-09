#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root after setting GEMINI_API_KEY.
# MODEL is the Gemini API model ID available to your account.
MODEL="${MODEL:-gemini-2.5-pro}"
VIDEO_DIR="${VIDEO_DIR:-data/PunctumOmni-Bench/videos}"
OUTPUT_DIR="${OUTPUT_DIR:-results/punctumomni/gemini-2.5-pro}"
WORKERS="${WORKERS:-4}"

python -m evaluation.models.gemini \
  --model "$MODEL" \
  --video-dir "$VIDEO_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --workers "$WORKERS"
