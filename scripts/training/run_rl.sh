#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. Select the base model for direct RL,
# or Punctum2.5-Omni-SFT (or a local SFT checkpoint) for SFT+RL.
MODEL="${MODEL:-Qwen/Qwen2.5-Omni-7B}"
DATA="${DATA:-data/PunctumOmni/train.json}"
VIDEO_DIR="${VIDEO_DIR:-data/PunctumOmni/videos}"
AUDIO_DIR="${AUDIO_DIR:-$VIDEO_DIR}"
OUTPUT_DIR="${OUTPUT_DIR:-results/training/punctum25_rl}"
RUN_NAME="${RUN_NAME:-Punctum2.5-Omni-RL}"
REPORT_TO="${REPORT_TO:-none}"
CONFIG="${CONFIG:-training/rl/configs/qwen25_omni.yaml}"

# For multiple nodes, set NNODES, NODE_RANK, MASTER_ADDR, and MASTER_PORT,
# and run this command once on every node. GPU count is per node.
launch=(--nnodes "${NNODES:-1}" --nproc_per_node "${GPUS_PER_NODE:-8}")
if [[ "${NNODES:-1}" -eq 1 ]]; then
    launch+=(--standalone)
else
    launch+=(--node_rank "${NODE_RANK:?Set NODE_RANK for each node}")
    launch+=(--master_addr "${MASTER_ADDR:?Set MASTER_ADDR for all nodes}")
    launch+=(--master_port "${MASTER_PORT:-29500}")
fi
resume=()
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
    resume=(--resume-from-checkpoint "$RESUME_FROM_CHECKPOINT")
fi

torchrun "${launch[@]}" --module training.rl.train \
    --config "$CONFIG" \
    --model "$MODEL" \
    --data "$DATA" \
    --video-dir "$VIDEO_DIR" \
    --audio-dir "$AUDIO_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --run-name "$RUN_NAME" \
    --report-to "$REPORT_TO" \
    "${resume[@]}"
