#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. Increase --gpus to use independent GPU workers.
python -m evaluation.models.timer1 \
  --model checkpoints/Time-R1-7B \
  --task grounding \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/timer1/grounding \
  --gpus 1
