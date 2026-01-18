#!/bin/bash
set -e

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

# Large-manifest tuning (adjust as needed)
NUM_WORKERS=4
PARALLELISM=16
READ_BLOCK_SIZE_MB=128
TEXT_BATCH_SIZE=10000
AUDIO_BATCH_SIZE=32
SCHEMA_BATCH_SIZE=200
MIN_ROWS_PER_FILE=10000
ROW_GROUP_SIZE=1000
RAY_NUM_CPUS=0
RAY_OBJECT_STORE_GB=4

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

echo "----------------------------------------------------------------"
echo "Starting Validation Data Ingestion..."
echo "Manifest: $VAL_MANIFEST"
echo "Audio Dir: $VAL_AUDIO_DIR"
echo "----------------------------------------------------------------"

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
    --manifest_reader "auto" \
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
    --diagnostics False

echo "----------------------------------------------------------------"
echo "Starting Training Data Ingestion..."
echo "Manifest: $TRAIN_MANIFEST"
echo "Audio Dir: $TRAIN_AUDIO_DIR"
echo "----------------------------------------------------------------"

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
    --manifest_reader "auto" \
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
    --diagnostics False

echo "----------------------------------------------------------------"
echo "Ingestion Complete! Moving to final destination..."
echo "----------------------------------------------------------------"

# Move from fast temp to final Windows path
echo "Moving: $TEMP_OUT_DIR -> $FINAL_OUT_DIR"
mkdir -p "$FINAL_OUT_DIR"

# Use rsync for robust copy with progress, then clean temp
if command -v rsync &> /dev/null; then
    rsync -av --progress "$TEMP_OUT_DIR/" "$FINAL_OUT_DIR/"
else
    cp -rv "$TEMP_OUT_DIR/"* "$FINAL_OUT_DIR/"
fi

rm -rf "$TEMP_OUT_DIR"

echo "----------------------------------------------------------------"
echo "All Done!"
echo "Data saved to: $FINAL_OUT_DIR"
echo "----------------------------------------------------------------"
