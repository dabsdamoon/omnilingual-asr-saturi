#!/bin/bash
set -e

# Test script with sampling to debug ingestion issues

# Setup logging
LOG_DIR="/mnt/c/Users/dabsd/projects/project-stt/omnilingual-asr/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/test_ingest_saturi_$(date +%Y%m%d_%H%M%S).log"

# Redirect all output to both terminal and log file
exec > >(tee -a "$LOG_FILE") 2>&1

echo "Log file: $LOG_FILE"

REPO_ROOT=$(pwd)
WORKFLOW_DIR="$REPO_ROOT/workflows/dataprep"
SCRIPT_PATH="$WORKFLOW_DIR/fast_import_custom_data.py"

# Source data
VAL_MANIFEST="/mnt/d/datasets/saturi/transcripts/val_transcripts.tsv"
VAL_AUDIO_DIR="/mnt/d/datasets/saturi/139-1.중·노년층 한국어 방언 데이터 (강원도, 경상도)/01-1.정식개방데이터/Validation/01.원천데이터"

# Test output directory - use fast Linux filesystem
TEST_OUT_DIR="/tmp/saturi_processed_test"
FINAL_TEST_DIR="/mnt/d/datasets/saturi/processed_test"
SAMPLE_MANIFEST="/tmp/val_sample.tsv"

# Sample size for testing
SAMPLE_SIZE=10000

echo "================================================================"
echo "Creating sampled manifest for testing..."
echo "================================================================"

# Create sampled manifest (header + N random lines)
head -1 "$VAL_MANIFEST" > "$SAMPLE_MANIFEST"
tail -n +2 "$VAL_MANIFEST" | shuf | head -n "$SAMPLE_SIZE" >> "$SAMPLE_MANIFEST"

echo "Sampled $SAMPLE_SIZE rows to $SAMPLE_MANIFEST"
wc -l "$SAMPLE_MANIFEST"

# Clean test output directory to avoid append issues
if [[ -d "$TEST_OUT_DIR" ]]; then
    echo "Cleaning previous test output..."
    rm -rf "$TEST_OUT_DIR"
fi
mkdir -p "$TEST_OUT_DIR"

echo "================================================================"
echo "Running test ingestion with diagnostics..."
echo "================================================================"

# Optimized settings for small test
# - Use pandas reader (faster for small files)
# - Enable diagnostics
# - Use correct language code for Korean
# - Correct corpus name
python "$SCRIPT_PATH" run \
    --name "saturi_test" \
    --audio_dir "$VAL_AUDIO_DIR" \
    --manifest_path "$SAMPLE_MANIFEST" \
    --output_dir "$TEST_OUT_DIR" \
    --split "dev" \
    --audio_format "wav" \
    --manifest_format "tsv" \
    --manifest_reader "pandas" \
    --language "kor_Hang" \
    --corpus_name "saturi" \
    --num_workers 4 \
    --audio_batch_size 32 \
    --text_batch_size 1000 \
    --diagnostics True \
    --diagnostics_audio_log_every 1 \
    --diagnostics_audio_slow_sec 5.0 \
    --diagnostics_audio_sample 3

echo "================================================================"
echo "Test Complete!"
echo "Output: $TEST_OUT_DIR"
echo "================================================================"

# Show results
echo ""
echo "Generated files:"
find "$TEST_OUT_DIR" -name "*.parquet" -exec ls -lh {} \;

echo ""
echo "Directory structure:"
find "$TEST_OUT_DIR" -type d

echo ""
echo "================================================================"
echo "Moving to final destination: $FINAL_TEST_DIR"
echo "================================================================"
mkdir -p "$FINAL_TEST_DIR"
if command -v rsync &> /dev/null; then
    rsync -av --progress "$TEST_OUT_DIR/" "$FINAL_TEST_DIR/"
else
    cp -rv "$TEST_OUT_DIR/"* "$FINAL_TEST_DIR/"
fi
rm -rf "$TEST_OUT_DIR"

echo ""
echo "Final output: $FINAL_TEST_DIR"
find "$FINAL_TEST_DIR" -name "*.parquet" -exec ls -lh {} \;
