#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. Increase --gpus to use independent GPU workers.
python -m evaluation.models.timelens \
  --model checkpoints/TimeLens-8B \
  --task grounding \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/timelens/grounding \
  --gpus 1
