#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. Increase --gpus to use independent GPU workers.
python -m evaluation.models.omniagent \
  --model checkpoints/OmniAgent-RL-7B \
  --task MCQ \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/omniagent/MCQ \
  --gpus 1
