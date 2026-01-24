#!/bin/bash
# Monitor Korean Saturi ASR Training
# Usage: ./scripts/train/monitor.sh [workspace_dir]

OUTPUT_DIR="${1:-/mnt/d/models/saturi_korean_finetuned}"

WORKSPACE=$(ls -td "$OUTPUT_DIR"/ws_1.* 2>/dev/null | head -1)

if [ -z "$WORKSPACE" ]; then
    echo "ERROR: No workspace found in $OUTPUT_DIR"
    exit 1
fi

echo "=================================================="
echo "Training Monitor - Korean Saturi ASR"
echo "=================================================="
echo "Workspace: $WORKSPACE"
echo "=================================================="
echo ""

if ! pgrep -f "wav2vec2.asr" > /dev/null; then
    echo "⚠️  WARNING: No training process found"
else
    echo "✓ Training process is running (PID: $(pgrep -f 'wav2vec2.asr'))"
fi

echo ""
echo "=== GPU Usage ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv

echo ""
echo "=== Disk Usage ==="
du -sh "$WORKSPACE"
echo ""
du -sh "$WORKSPACE"/{checkpoints,tb,logs,transcriptions} 2>/dev/null || true

echo ""
echo "=== Latest Training Steps ==="
if [ -f "$WORKSPACE/logs/rank_0.log" ]; then
    grep "Train Metrics" "$WORKSPACE/logs/rank_0.log" | tail -5 | while read -r line; do
        step=$(echo "$line" | grep -oP 'step \K[0-9]+')
        loss=$(echo "$line" | grep -oP 'CTC Loss: \K[0-9.]+')
        echo "  Step $step - Loss: $loss"
    done
else
    echo "  No training logs found yet"
fi

echo ""
echo "=== Validation Results ==="
if [ -f "$WORKSPACE/logs/rank_0.log" ]; then
    grep "Valid Metrics" "$WORKSPACE/logs/rank_0.log" | tail -5 | while read -r line; do
        step=$(echo "$line" | grep -oP 'step \K[0-9]+')
        wer=$(echo "$line" | grep -oP 'WER: \K[0-9.]+' || echo "N/A")
        uer=$(echo "$line" | grep -oP 'UER: \K[0-9.]+' || echo "N/A")
        echo "  Step $step - WER: $wer, UER: $uer"
    done
else
    echo "  No validation results yet"
fi

echo ""
echo "=== Checkpoints ==="
if [ -d "$WORKSPACE/checkpoints" ]; then
    ls -lh "$WORKSPACE/checkpoints" | tail -n +2 | awk '{print "  " $9, "-", $5}'
else
    echo "  No checkpoints yet"
fi

echo ""
echo "=================================================="
echo "Commands:"
echo "  Follow logs:    tail -f $WORKSPACE/logs/rank_0.log"
echo "  TensorBoard:    ./scripts/train/tensorboard.sh"
echo "  Watch GPU:      watch -n 1 nvidia-smi"
echo "  Stop training:  ./scripts/train/stop.sh"
echo "=================================================="
