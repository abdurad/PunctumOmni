#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. Increase --gpus to use independent GPU workers.
python -m evaluation.models.omnivideo \
  --model checkpoints/OmniVideo-7B_Qwen2.5-Omni \
  --task mcq \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/omnivideo/mcq \
  --gpus 1
