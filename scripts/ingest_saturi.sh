#!/bin/bash
set -e

# Setup logging
LOG_DIR="/mnt/c/Users/dabsd/projects/project-stt/omnilingual-asr/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/ingest_saturi_$(date +%Y%m%d_%H%M%S).log"

# Redirect all output to both terminal and log file
exec > >(tee -a "$LOG_FILE") 2>&1

echo "Log file: $LOG_FILE"

# Track timing
SCRIPT_START=$(date +%s)

format_duration() {
    local seconds=$1
    local hours=$((seconds / 3600))
    local minutes=$(((seconds % 3600) / 60))
    local secs=$((seconds % 60))
    printf "%02d:%02d:%02d" $hours $minutes $secs
}

# Define Paths
REPO_ROOT=$(pwd)
WORKFLOW_DIR="$REPO_ROOT/workflows/dataprep"
SCRIPT_PATH="$WORKFLOW_DIR/fast_import_custom_data.py"

# Custom Data Paths (WSL)
TRAIN_MANIFEST="/mnt/d/datasets/saturi/transcripts/train_transcripts.tsv"
TRAIN_AUDIO_DIR="/mnt/d/datasets/saturi/139-1.중·노년층 한국어 방언 데이터 (강원도, 경상도)/01-1.정식개방데이터/Training/01.원천데이터"

VAL_MANIFEST="/mnt/d/datasets/saturi/transcripts/val_transcripts.tsv"
VAL_AUDIO_DIR="/mnt/d/datasets/saturi/139-1.중·노년층 한국어 방언 데이터 (강원도, 경상도)/01-1.정식개방데이터/Validation/01.원천데이터"

# Output Directories
# Use fast Linux filesystem for processing, then move to Windows
TEMP_OUT_DIR="/tmp/saturi_processed"
FINAL_OUT_DIR="/mnt/d/datasets/saturi/processed"

# Language configuration for Korean dialect data
LANGUAGE="kor_Hang"
CORPUS_NAME="saturi"

# ULTRA memory-safe settings for 16GB RAM
# Process minimal data at a time to prevent any memory buildup
NUM_WORKERS=1
PARALLELISM=1
READ_BLOCK_SIZE_MB=32
TEXT_BATCH_SIZE=500
AUDIO_BATCH_SIZE=8
SCHEMA_BATCH_SIZE=50
MIN_ROWS_PER_FILE=250
ROW_GROUP_SIZE=50
RAY_NUM_CPUS=1
RAY_OBJECT_STORE_GB=1.5

# Force Ray to be extremely aggressive about memory management
export RAY_memory_usage_threshold=0.5
export RAY_memory_monitor_refresh_ms=50
export RAY_OBJECT_STORE_MEMORY=$((1024 * 1024 * 1024))
export RAY_max_pending_lease_requests_per_scheduling_category=1
export RAY_plasma_unlimited=0
# Additional memory controls
export RAY_worker_killing_policy=retriable_lifo
export RAY_memory_usage_threshold_fraction=0.5
# Limit spilling to prevent disk exhaustion
export RAY_object_spilling_threshold=0.3

# Ray Data streaming executor backpressure controls
export RAY_DATA_OP_RESERVATION_RATIO=0.3
export RAY_DATA_ACTOR_PREFETCHER_CONCURRENCY=1
export RAY_DATA_STREAMING_OUTPUT_BUFFER_SIZE=1
export RAY_DATA_MAX_BLOCK_SIZE_BYTES=$((8 * 1024 * 1024))

# Disable Ray's verbose output that causes terminal flickering
export RAY_DISABLE_IMPORT_WARNING=1
export RAY_DEDUP_LOGS=1
export PYTHONUNBUFFERED=1
# Progress bars enabled (like test script)

# Write mode: "overwrite" to replace existing data, "append" to add to existing
# Use "overwrite" when re-running to avoid duplicate parquet files
WRITE_MODE="overwrite"

for path in "$TRAIN_MANIFEST" "$TRAIN_AUDIO_DIR" "$VAL_MANIFEST" "$VAL_AUDIO_DIR"; do
  if [[ ! -e "$path" ]]; then
    echo "ERROR: Missing path: $path"
    exit 1
  fi
done

# Clean temp directory for fresh start
echo "Preparing temp output directory: $TEMP_OUT_DIR"
rm -rf "$TEMP_OUT_DIR"
mkdir -p "$TEMP_OUT_DIR"

# Show dataset statistics for progress estimation
VAL_ROWS=$(($(wc -l < "$VAL_MANIFEST") - 1))
TRAIN_ROWS=$(($(wc -l < "$TRAIN_MANIFEST") - 1))
TOTAL_ROWS=$((VAL_ROWS + TRAIN_ROWS))

echo "================================================================"
echo "Dataset Statistics:"
echo "  Validation: $VAL_ROWS rows"
echo "  Training:   $TRAIN_ROWS rows"
echo "  Total:      $TOTAL_ROWS rows"
echo "================================================================"

echo ""
echo "----------------------------------------------------------------"
echo "[1/2] Starting Validation Data Ingestion... ($VAL_ROWS rows)"
echo "Manifest: $VAL_MANIFEST"
echo "Audio Dir: $VAL_AUDIO_DIR"
echo "----------------------------------------------------------------"

VAL_START=$(date +%s)

python "$SCRIPT_PATH" run \
    --name "saturi" \
    --audio_dir "$VAL_AUDIO_DIR" \
    --manifest_path "$VAL_MANIFEST" \
    --output_dir "$TEMP_OUT_DIR" \
    --split "dev" \
    --language "$LANGUAGE" \
    --corpus_name "$CORPUS_NAME" \
    --audio_format "wav" \
    --manifest_format "tsv" \
    --manifest_reader "pandas" \
    --read_block_size_mb "$READ_BLOCK_SIZE_MB" \
    --parallelism "$PARALLELISM" \
    --num_workers "$NUM_WORKERS" \
    --text_batch_size "$TEXT_BATCH_SIZE" \
    --audio_batch_size "$AUDIO_BATCH_SIZE" \
    --schema_batch_size "$SCHEMA_BATCH_SIZE" \
    --min_rows_per_file "$MIN_ROWS_PER_FILE" \
    --row_group_size "$ROW_GROUP_SIZE" \
    --ray_num_cpus "$RAY_NUM_CPUS" \
    --ray_object_store_gb "$RAY_OBJECT_STORE_GB" \
    --write_mode "$WRITE_MODE" \
    --diagnostics True \
    --diagnostics_audio_log_every 10 \
    --diagnostics_audio_slow_sec 5.0 \
    --diagnostics_audio_sample 3

VAL_END=$(date +%s)
VAL_DURATION=$((VAL_END - VAL_START))
VAL_RATE=$(echo "scale=1; $VAL_ROWS / $VAL_DURATION" | bc 2>/dev/null || echo "N/A")

echo ""
echo "================================================================"
echo "[1/2] Validation Complete!"
echo "  Duration: $(format_duration $VAL_DURATION)"
echo "  Rate: $VAL_RATE rows/sec"
echo "================================================================"

# Move validation data to final destination immediately
echo "Moving validation data to final destination..."
mkdir -p "$FINAL_OUT_DIR"
if command -v rsync &> /dev/null; then
    rsync -av "$TEMP_OUT_DIR/" "$FINAL_OUT_DIR/"
else
    cp -rv "$TEMP_OUT_DIR/"* "$FINAL_OUT_DIR/"
fi
echo "Validation data saved to: $FINAL_OUT_DIR"

# Estimate remaining time based on validation rate
if [[ "$VAL_RATE" != "N/A" && "$VAL_RATE" != "0" ]]; then
    EST_TRAIN_SEC=$(echo "scale=0; $TRAIN_ROWS / $VAL_RATE" | bc 2>/dev/null || echo "")
    if [[ -n "$EST_TRAIN_SEC" ]]; then
        echo "  Estimated time for training: $(format_duration $EST_TRAIN_SEC)"
    fi
fi

echo ""
echo "----------------------------------------------------------------"
echo "[2/2] Starting Training Data Ingestion... ($TRAIN_ROWS rows)"
echo "Manifest: $TRAIN_MANIFEST"
echo "Audio Dir: $TRAIN_AUDIO_DIR"
echo "----------------------------------------------------------------"

TRAIN_START=$(date +%s)

python "$SCRIPT_PATH" run \
    --name "saturi" \
    --audio_dir "$TRAIN_AUDIO_DIR" \
    --manifest_path "$TRAIN_MANIFEST" \
    --output_dir "$TEMP_OUT_DIR" \
    --split "train" \
    --language "$LANGUAGE" \
    --corpus_name "$CORPUS_NAME" \
    --audio_format "wav" \
    --manifest_format "tsv" \
    --manifest_reader "pandas" \
    --read_block_size_mb "$READ_BLOCK_SIZE_MB" \
    --parallelism "$PARALLELISM" \
    --num_workers "$NUM_WORKERS" \
    --text_batch_size "$TEXT_BATCH_SIZE" \
    --audio_batch_size "$AUDIO_BATCH_SIZE" \
    --schema_batch_size "$SCHEMA_BATCH_SIZE" \
    --min_rows_per_file "$MIN_ROWS_PER_FILE" \
    --row_group_size "$ROW_GROUP_SIZE" \
    --ray_num_cpus "$RAY_NUM_CPUS" \
    --ray_object_store_gb "$RAY_OBJECT_STORE_GB" \
    --write_mode "$WRITE_MODE" \
    --diagnostics True \
    --diagnostics_audio_log_every 10 \
    --diagnostics_audio_slow_sec 5.0 \
    --diagnostics_audio_sample 3

TRAIN_END=$(date +%s)
TRAIN_DURATION=$((TRAIN_END - TRAIN_START))
TRAIN_RATE=$(echo "scale=1; $TRAIN_ROWS / $TRAIN_DURATION" | bc 2>/dev/null || echo "N/A")

echo ""
echo "================================================================"
echo "[2/2] Training Complete!"
echo "  Duration: $(format_duration $TRAIN_DURATION)"
echo "  Rate: $TRAIN_RATE rows/sec"
echo "================================================================"

# Move training data to final destination immediately
echo "Moving training data to final destination..."
if command -v rsync &> /dev/null; then
    rsync -av "$TEMP_OUT_DIR/" "$FINAL_OUT_DIR/"
else
    cp -rv "$TEMP_OUT_DIR/"* "$FINAL_OUT_DIR/"
fi
echo "Training data saved to: $FINAL_OUT_DIR"

# Clean up temp directory
rm -rf "$TEMP_OUT_DIR"

SCRIPT_END=$(date +%s)
TOTAL_DURATION=$((SCRIPT_END - SCRIPT_START))
TOTAL_RATE=$(echo "scale=1; $TOTAL_ROWS / $TOTAL_DURATION" | bc 2>/dev/null || echo "N/A")

echo ""
echo "================================================================"
echo "                    ALL DONE!"
echo "================================================================"
echo "  Total rows processed: $TOTAL_ROWS"
echo "  Total duration:       $(format_duration $TOTAL_DURATION)"
echo "  Average rate:         $TOTAL_RATE rows/sec"
echo "  Output:               $FINAL_OUT_DIR"
echo "================================================================"
