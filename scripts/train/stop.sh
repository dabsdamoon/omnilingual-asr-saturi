#!/bin/bash
# Stop Korean Saturi ASR Training
# Usage: ./scripts/train/stop.sh [--force]

FORCE=false
if [ "$1" = "--force" ]; then
    FORCE=true
fi

PID=$(pgrep -f "wav2vec2.asr" | head -1)

if [ -z "$PID" ]; then
    echo "No training process found"
    exit 0
fi

echo "=================================================="
echo "Stop Training"
echo "=================================================="
echo "Found training process: PID $PID"
echo ""

if [ "$FORCE" = true ]; then
    echo "Force killing process..."
    kill -9 "$PID"
    echo "✓ Process killed (forced)"
else
    echo "Sending graceful shutdown signal..."
    kill "$PID"
    echo "Waiting for process to finish (max 30 seconds)..."
    
    for i in {1..30}; do
        if ! ps -p "$PID" > /dev/null 2>&1; then
            echo "✓ Process stopped gracefully"
            exit 0
        fi
        sleep 1
        echo -n "."
    done
    
    echo ""
    echo "⚠️  Process did not stop gracefully"
    read -p "Force kill? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        kill -9 "$PID"
        echo "✓ Process killed (forced)"
    else
        echo "Process still running (PID: $PID)"
    fi
fi
