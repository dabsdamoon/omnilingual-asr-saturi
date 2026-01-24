# Scripts Directory

Collection of utility scripts for the Omnilingual ASR project.

## Directory Structure

```
scripts/
├── train/                  # Training scripts for Korean Saturi ASR
│   ├── train_saturi.sh
│   ├── monitor_training.sh
│   ├── launch_tensorboard.sh
│   ├── stop_training.sh
│   ├── resume_training.sh
│   ├── train_saturi_foreground.sh
│   ├── README.md
│   └── QUICKSTART.md
├── ingest_saturi.sh        # Data ingestion for Saturi dataset
├── test_ingest_saturi.sh   # Test data ingestion
└── validate_parquet.py     # Validate parquet dataset files
```

## Quick Links

### Training Scripts

📁 **Location**: `scripts/train/`

**Quick Start**:
```bash
cd /mnt/c/Users/dabsd/projects/project-stt/omnilingual-asr
./scripts/train/train_saturi.sh
```

**Documentation**:
- **Quick Start**: See [`train/QUICKSTART.md`](train/QUICKSTART.md)
- **Full Guide**: See [`train/README.md`](train/README.md)

**Available Scripts**:
- `train_saturi.sh` - Start training in background
- `monitor_training.sh` - Monitor training progress
- `launch_tensorboard.sh` - Launch TensorBoard UI
- `stop_training.sh` - Stop training gracefully
- `resume_training.sh` - Resume from checkpoint
- `train_saturi_foreground.sh` - Start training in foreground

### Data Scripts

📁 **Location**: `scripts/`

- **`ingest_saturi.sh`** - Ingest Korean Saturi dataset into parquet format
- **`test_ingest_saturi.sh`** - Test data ingestion pipeline
- **`validate_parquet.py`** - Validate parquet dataset integrity

## Usage Examples

### Training

```bash
# Start training
./scripts/train/train_saturi.sh

# Monitor progress
./scripts/train/monitor_training.sh

# View TensorBoard
./scripts/train/launch_tensorboard.sh
```

### Data Processing

```bash
# Ingest Saturi dataset
./scripts/ingest_saturi.sh

# Validate parquet files
python scripts/validate_parquet.py /mnt/d/datasets/saturi/processed/
```

## Getting Help

- Training: `cat scripts/train/README.md`
- Quick reference: `cat scripts/train/QUICKSTART.md`
