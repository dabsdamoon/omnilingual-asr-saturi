#!/bin/bash
# Korean Saturi ASR Training Script
# Usage: ./scripts/train/train.sh [OPTIONS]
#
# Options:
#   --foreground    Run in foreground (see live logs)
#   --resume        Resume from latest checkpoint
#   --help          Show this help message
#
# Examples:
#   ./scripts/train/train.sh                    # Start new training in background
#   ./scripts/train/train.sh --foreground       # Start in foreground
#   ./scripts/train/train.sh --resume           # Resume from checkpoint
#   ./scripts/train/train.sh --resume --foreground

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CONDA_ENV="project-stt"
OUTPUT_DIR="/mnt/d/models/saturi_korean_finetuned"
CONFIG_FILE="workflows/recipes/wav2vec2/asr/configs/saturi-korean-finetune.yaml"

FOREGROUND=false
RESUME=false

show_help() {
    cat << EOF
Korean Saturi ASR Training Script

Usage: $0 [OPTIONS]

Options:
    --foreground    Run in foreground (see live logs, terminal must stay open)
    --resume        Resume training from latest checkpoint
    --help          Show this help message

Examples:
    $0                          # Start new training in background
    $0 --foreground             # Start in foreground with live logs
    $0 --resume                 # Resume from last checkpoint (background)
    $0 --resume --foreground    # Resume in foreground

Output:
    Training logs:  $OUTPUT_DIR/ws_1.*/logs/rank_0.log
    Checkpoints:    $OUTPUT_DIR/ws_1.*/checkpoints/
    TensorBoard:    tensorboard --logdir=$OUTPUT_DIR/ws_1.*/tb --port=6006

Monitoring:
    ./scripts/train/monitor.sh              # Check training status
    ./scripts/train/tensorboard.sh          # Launch TensorBoard
    ./scripts/train/stop.sh                 # Stop training

EOF
    exit 0
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --foreground)
            FOREGROUND=true
            shift
            ;;
        --resume)
            RESUME=true
            shift
            ;;
        --help|-h)
            show_help
            ;;
        *)
            echo "ERROR: Unknown option: $1"
            echo "Run '$0 --help' for usage"
            exit 1
            ;;
    esac
done

echo "=================================================="
echo "Korean Saturi ASR Training"
echo "=================================================="
echo "Mode:         $([ "$RESUME" = true ] && echo "Resume from checkpoint" || echo "New training")"
echo "Output:       $([ "$FOREGROUND" = true ] && echo "Foreground" || echo "Background")"
echo "Project Root: $PROJECT_ROOT"
echo "Output Dir:   $OUTPUT_DIR"
echo "Config:       $CONFIG_FILE"
echo "=================================================="

cd "$PROJECT_ROOT"

if ! conda info --envs | grep -q "$CONDA_ENV"; then
    echo "ERROR: Conda environment '$CONDA_ENV' not found"
    echo "Available environments:"
    conda info --envs
    exit 1
fi

if [ ! -f "$CONFIG_FILE" ]; then
    echo "ERROR: Config file not found: $CONFIG_FILE"
    exit 1
fi

if [ "$RESUME" = true ]; then
    WORKSPACE=$(ls -td "$OUTPUT_DIR"/ws_1.* 2>/dev/null | head -1)
    
    if [ -z "$WORKSPACE" ]; then
        echo "ERROR: No workspace found in $OUTPUT_DIR"
        echo "Cannot resume - no previous training found"
        echo "Run without --resume to start new training"
        exit 1
    fi
    
    LAST_CHECKPOINT=$(ls -d "$WORKSPACE"/checkpoints/step_* 2>/dev/null | sort -V | tail -1)
    
    if [ -z "$LAST_CHECKPOINT" ]; then
        echo "ERROR: No checkpoint found in $WORKSPACE/checkpoints"
        exit 1
    fi
    
    LAST_STEP=$(basename "$LAST_CHECKPOINT" | grep -oP '\d+')
    echo "Resuming from: Step $LAST_STEP"
    echo ""
fi

echo "Activating conda environment: $CONDA_ENV"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

echo ""
echo "GPU Status:"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
echo ""

read -p "$([ "$RESUME" = true ] && echo "Resume" || echo "Start") training? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Training cancelled"
    exit 0
fi

if [ "$FOREGROUND" = true ]; then
    echo ""
    echo "Starting training in foreground..."
    echo "Press Ctrl+C to stop"
    echo ""
    
    python -m workflows.recipes.wav2vec2.asr \
        "$OUTPUT_DIR" \
        --config-file "$CONFIG_FILE"
else
    LOG_FILE="/tmp/train_saturi_$(date +%Y%m%d_%H%M%S).log"
    
    echo ""
    echo "Starting training in background..."
    
    nohup python -m workflows.recipes.wav2vec2.asr \
        "$OUTPUT_DIR" \
        --config-file "$CONFIG_FILE" \
        > "$LOG_FILE" 2>&1 &
    
    TRAIN_PID=$!
    
    echo "Training started!"
    echo "  PID:     $TRAIN_PID"
    echo "  Log:     $LOG_FILE"
    [ "$RESUME" = true ] && echo "  Resumed: Step $LAST_STEP"
    echo ""
    echo "Monitor training:"
    echo "  ./scripts/train/monitor.sh"
    echo "  tail -f $LOG_FILE"
    echo "  tail -f $OUTPUT_DIR/ws_1.*/logs/rank_0.log"
    echo ""
    echo "TensorBoard:"
    echo "  ./scripts/train/tensorboard.sh"
    echo ""
    echo "Stop training:"
    echo "  ./scripts/train/stop.sh"
    echo ""
    
    sleep 5
    if ps -p $TRAIN_PID > /dev/null; then
        echo "✓ Training process is running (PID: $TRAIN_PID)"
    else
        echo "✗ Training process failed to start. Check log:"
        echo "  tail -100 $LOG_FILE"
        exit 1
    fi
fi
