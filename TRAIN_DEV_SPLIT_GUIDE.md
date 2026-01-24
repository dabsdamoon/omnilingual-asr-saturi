# Train/Dev Dataset Split Guide

## Problem

Current setup uses the entire dataset for both training AND validation:
- Config: `train_split="dev"` and `valid_split="dev"`
- All 40,320 samples used for both training and validation
- Validation takes 40+ minutes every 500 steps
- No true generalization measurement

## Solution

Split dataset into 90% train / 10% dev for proper train/validation separation.

---

## Step-by-Step Instructions

### 1. Split the Dataset

Run the split script (takes ~5-10 minutes):

```bash
cd /mnt/c/Users/dabsd/projects/project-stt/omnilingual-asr

python scripts/split_dataset.py \
  --input /mnt/d/datasets/saturi/processed/saturi \
  --output /mnt/d/datasets/saturi/train_dev_split/saturi \
  --dev-ratio 0.1 \
  --seed 42
```

**What this does:**
- Reads all 70 parquet files from the original dataset
- Randomly splits each file's rows into 90% train / 10% dev
- Writes new parquet files to separate `split=train/` and `split=dev/` directories
- Updates the `language_distribution_0.tsv` summary file
- Uses seed 42 for reproducible splits

**Output:**
```
Input: /mnt/d/datasets/saturi/processed/saturi
Output: /mnt/d/datasets/saturi/train_dev_split/saturi
Dev ratio: 10.0%
Train ratio: 90.0%
Random seed: 42

Processing corpus: saturi
  Language: kor_Hang (70 files)
    [1/70] 5_ae3f2d5021224930870cb6ff6d43f78f_000000_000000-0.parquet: 576 rows → 518 train + 58 dev
    [2/70] 5_ae3f2d5021224930870cb6ff6d43f78f_000001_000000-0.parquet: 576 rows → 518 train + 58 dev
    ...
    [70/70] 5_ae3f2d5021224930870cb6ff6d43f78f_000069_000000-0.parquet: 576 rows → 518 train + 58 dev

Total files processed: 70
Total train samples: 36,288
Total dev samples: 4,032
Total samples: 40,320
Actual dev ratio: 10.00%

✅ Dataset split complete!
New dataset location: /mnt/d/datasets/saturi/train_dev_split/saturi
```

### 2. Verify Split (Optional)

Check the new directory structure:

```bash
ls -la /mnt/d/datasets/saturi/train_dev_split/saturi/version=0/corpus=saturi/

# Should show:
# split=train/
# split=dev/
```

Count samples in each split:

```bash
python3 -c "
import pyarrow.parquet as pq
from pathlib import Path

train_dir = Path('/mnt/d/datasets/saturi/train_dev_split/saturi/version=0/corpus=saturi/split=train/language=kor_Hang')
dev_dir = Path('/mnt/d/datasets/saturi/train_dev_split/saturi/version=0/corpus=saturi/split=dev/language=kor_Hang')

train_count = sum(len(pq.read_table(f)) for f in train_dir.glob('*.parquet'))
dev_count = sum(len(pq.read_table(f)) for f in dev_dir.glob('*.parquet'))

print(f'Train samples: {train_count:,}')
print(f'Dev samples: {dev_count:,}')
print(f'Total: {train_count + dev_count:,}')
print(f'Dev ratio: {dev_count / (train_count + dev_count) * 100:.2f}%')
"
```

### 3. Configuration Already Updated

The following files have been updated automatically:

**Dataset Card:** `src/omnilingual_asr/cards/datasets/saturi_korean.yaml`
```yaml
dataset_config:
  data: /mnt/d/datasets/saturi/train_dev_split/saturi/version=0  # Updated path
```

**Training Config:** `workflows/recipes/wav2vec2/asr/configs/saturi-korean-finetune.yaml`
```yaml
dataset:
  name: "saturi_korean"
  train_split: "train"  # Changed from "dev"
  valid_split: "dev"    # Stays "dev"
  
  mixture_parquet_storage_config:
    dataset_summary_path: "/mnt/d/datasets/saturi/train_dev_split/saturi/language_distribution_0.tsv"  # Updated
```

### 4. Clean Old Workspace (Optional but Recommended)

```bash
rm -rf /mnt/d/models/saturi_korean_finetuned/ws_1.*
```

This removes the old workspace that was using the wrong configuration. A new workspace will be created automatically when you start training.

### 5. Start Training

```bash
cd /mnt/c/Users/dabsd/projects/project-stt/omnilingual-asr
./scripts/train/train.sh
```

---

## Expected Behavior After Split

### Training
- Uses `split=train/` (36,288 samples)
- Infinite epochs, shuffled
- Processes ~36 samples per step (with grad accumulation 4)

### Validation
- Uses `split=dev/` (4,032 samples)
- Single epoch per validation
- **~10x faster** than before (4-5 minutes instead of 40+ minutes)
- Runs every 500 steps

### Training Timeline
```
Step 500:  First validation (~15 min training + 5 min validation)
Step 1000: Second validation (~15 min training + 5 min validation)
Step 1500: Third validation + checkpoint
...
Step 10000: Training complete (~3-4 hours total)
```

**Before split:** 40+ minutes validation every 500 steps = training mostly idle  
**After split:** 4-5 minutes validation every 500 steps = efficient training

---

## Validation Metrics Interpretation

### Before Split (train=dev, valid=dev)
```
Step 1000: WER 56.5% on dev
```
This WER is **optimistically low** because the model trained on the same data it's being validated on.

### After Split (train=train, valid=dev)
```
Step 1000: WER ~60-70% on dev (estimated)
```
This WER is **realistic** because the model has never seen the dev samples during training. This is the true generalization performance.

**Expect WER to be 5-10% higher initially** with proper split. This is normal and correct.

---

## Split Script Options

```bash
python scripts/split_dataset.py \
  --input /path/to/input/dataset \
  --output /path/to/output/dataset \
  --dev-ratio 0.1 \        # Fraction for dev (0.1 = 10%)
  --seed 42 \              # Random seed for reproducibility
  --dry-run                # Preview without writing files
```

**Common split ratios:**
- `--dev-ratio 0.1` (90/10): Standard for small datasets
- `--dev-ratio 0.15` (85/15): More validation data
- `--dev-ratio 0.2` (80/20): Classic split

---

## Troubleshooting

### Q: Split script is slow
**A:** It's reading and writing 70 large parquet files (~12GB total). Expect 5-10 minutes. Progress is shown per file.

### Q: Training still shows wrong split
**A:** 
1. Check workspace hash changed (new config = new hash)
2. Verify dataset card points to `train_dev_split/` directory
3. Check logs show correct parquet paths

### Q: Validation still slow
**A:**
1. Verify config has `train_split: "train"` and `valid_split: "dev"`
2. Check validation log shows ~4,000 samples, not 40,000
3. Ensure new workspace is being used (old workspace may have cached old config)

### Q: Want to use existing checkpoint
**A:** 
Not recommended - the checkpoint was trained on train+dev mixed data. Better to start fresh with proper split for clean experiment.

---

## Files Modified

1. `src/omnilingual_asr/cards/datasets/saturi_korean.yaml` - Dataset path updated
2. `workflows/recipes/wav2vec2/asr/configs/saturi-korean-finetune.yaml` - Split names and TSV path updated
3. New file: `scripts/split_dataset.py` - Dataset splitting utility

---

## Quick Commands Summary

```bash
# 1. Split dataset
python scripts/split_dataset.py \
  --input /mnt/d/datasets/saturi/processed/saturi \
  --output /mnt/d/datasets/saturi/train_dev_split/saturi \
  --dev-ratio 0.1 --seed 42

# 2. Clean old workspace
rm -rf /mnt/d/models/saturi_korean_finetuned/ws_1.*

# 3. Start training
./scripts/train/train.sh

# 4. Monitor
./scripts/train/monitor.sh

# 5. TensorBoard (after step 500)
./scripts/train/tensorboard.sh
```
