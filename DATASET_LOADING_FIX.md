# Dataset Loading Fix - Full Dataset Now Loaded

## Problem Identified

Training was only completing **36 steps per epoch** instead of expected **~10,080 steps**.

### Root Causes

1. **Dataset Card Override**
   - File: `src/omnilingual_asr/cards/datasets/saturi_korean.yaml`
   - Line 10 hardcoded: `data: /mnt/d/datasets/saturi/minimal_test/saturi/version=0`
   - This overrode the config's `dataset_summary_path`
   - Was loading from `minimal_test` instead of `processed`

2. **Fragment Loading Limitation**
   - Config had: `num_parallel_fragments: 1`
   - With 70 parquet files, only loaded 1 file per epoch
   - Only seeing 1/70th of the dataset (576 samples instead of 40,320)

## Dataset Statistics

```
Total parquet files: 70
Rows per file (avg): ~576
Total audio samples: ~40,320
Total hours: 203.5 hours
Dataset location: /mnt/d/datasets/saturi/processed/saturi/
```

## Fixes Applied

### 1. Dataset Card Path Correction
**File**: `src/omnilingual_asr/cards/datasets/saturi_korean.yaml`

```yaml
# Before:
data: /mnt/d/datasets/saturi/minimal_test/saturi/version=0

# After:
data: /mnt/d/datasets/saturi/processed/saturi/version=0
```

### 2. Fragment Loading Configuration
**File**: `workflows/recipes/wav2vec2/asr/configs/saturi-korean-finetune.yaml`

```yaml
# Before:
fragment_loading:
  cache: False
  nb_prefetch: 1
  num_parallel_fragments: 1

# After:
fragment_loading:
  cache: False
  nb_prefetch: 4
  num_parallel_fragments: 70  # Load all 70 parquet files
```

## Expected Training Behavior After Fix

### Per Epoch
```
Total samples: 40,320
Batch size: 1
Gradient accumulation: 4
Steps per epoch: ~10,080
```

### Training Timeline
```
Regime: 10,000 steps total
Validation: Every 500 steps
Checkpoints: Every 500 steps

Expected completion: ~1 epoch to reach 10,000 steps
```

### First Epoch Breakdown
- Step 500: First validation (~30 min)
- Step 1000: Second validation (~1 hour)
- Step 5000: Mid-training (~5 hours)
- Step 10000: Training complete (~10 hours)

## Verification Commands

### Check dataset is loading correctly:
```bash
# After starting training, check logs for:
grep "Creating a parquet reader" /mnt/d/models/saturi_korean_finetuned/ws_*/logs/rank_0.log

# Should show:
# - Path: /mnt/d/datasets/saturi/processed/saturi/...
# - num_parallel_fragments: 70
```

### Monitor epoch progress:
```bash
# Watch for epoch completion messages
tail -f /mnt/d/models/saturi_korean_finetuned/ws_*/logs/rank_0.log | grep -i epoch
```

## Action Required

1. **Stop current training** (if running):
   ```bash
   ./scripts/train/stop.sh --force
   ```

2. **Delete old workspace** (optional, uses wrong config):
   ```bash
   rm -rf /mnt/d/models/saturi_korean_finetuned/ws_1.*
   ```

3. **Start fresh training**:
   ```bash
   ./scripts/train/train.sh
   ```

4. **Verify in logs** that dataset path shows `processed` not `minimal_test`:
   ```bash
   grep "parquet_path" /mnt/d/models/saturi_korean_finetuned/ws_*/logs/rank_0.log | head -5
   ```

## Config Hash Change

The config changes will create a **new workspace hash**:
- Old: `ws_1.085c8cd0` (wrong config)
- New: `ws_1.XXXXXXXX` (correct config with all data)

This is expected and ensures clean separation from the broken training run.
