#!/bin/bash
# Launch TensorBoard for Korean Saturi ASR Training
# Usage: ./scripts/train/tensorboard.sh [workspace_dir] [port]

OUTPUT_DIR="${1:-/mnt/d/models/saturi_korean_finetuned}"
PORT="${2:-6006}"

WORKSPACE=$(ls -td "$OUTPUT_DIR"/ws_1.* 2>/dev/null | head -1)

if [ -z "$WORKSPACE" ]; then
    echo "ERROR: No workspace found in $OUTPUT_DIR"
    exit 1
fi

if [ ! -d "$WORKSPACE/tb" ]; then
    echo "ERROR: TensorBoard directory not found: $WORKSPACE/tb"
    exit 1
fi

echo "=================================================="
echo "Launching TensorBoard"
echo "=================================================="
echo "Workspace: $WORKSPACE"
echo "Port:      $PORT"
echo "=================================================="
echo ""
echo "TensorBoard will be available at:"
echo "  http://localhost:$PORT"
echo ""
echo "Press Ctrl+C to stop"
echo ""

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate project-stt

tensorboard --logdir="$WORKSPACE/tb" --port="$PORT"
