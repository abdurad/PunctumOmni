#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. Increase --gpus to use independent GPU workers.
python -m evaluation.models.videochatr1 \
  --model checkpoints/VideoChat-R1_7B \
  --task gqa \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/videochatr1/gqa \
  --gpus 1
