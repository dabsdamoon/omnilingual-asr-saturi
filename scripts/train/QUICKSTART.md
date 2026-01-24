# Quick Start - Korean Saturi ASR Training

## TL;DR

```bash
cd /mnt/c/Users/dabsd/projects/project-stt/omnilingual-asr

# Start training (background)
./scripts/train/train.sh

# Monitor progress
./scripts/train/monitor.sh

# View TensorBoard
./scripts/train/tensorboard.sh

# Stop training
./scripts/train/stop.sh
```

---

## All Scripts

| Script | Purpose |
|--------|---------|
| `train.sh` | Start/resume training (with options) |
| `monitor.sh` | Check training status |
| `tensorboard.sh` | Launch TensorBoard UI |
| `stop.sh` | Stop training gracefully |

---

## Training Options

### Start New Training
```bash
# Background (recommended)
./scripts/train/train.sh

# Foreground (see live logs)
./scripts/train/train.sh --foreground
```

### Resume from Checkpoint
```bash
# Resume in background
./scripts/train/train.sh --resume

# Resume in foreground
./scripts/train/train.sh --resume --foreground
```

### Get Help
```bash
./scripts/train/train.sh --help
```

---

## Training Checklist

### Before Starting
- [ ] Conda environment: `conda activate project-stt`
- [ ] GPU available: `nvidia-smi`
- [ ] Disk space: 20GB+ free on `/mnt/d/`
- [ ] Dataset exists: `/mnt/d/datasets/saturi/processed/`

### During Training
- [ ] Monitor GPU: `watch -n 1 nvidia-smi`
- [ ] Check progress: `./scripts/train/monitor.sh`
- [ ] View metrics: `./scripts/train/tensorboard.sh`

### After Completion
- [ ] Check final WER: `./scripts/train/monitor.sh`
- [ ] Verify checkpoints exist
- [ ] Review TensorBoard: Audio + hypothesis evolution

---

## Expected Training Time

- **Total**: 24-30 hours (10,000 steps)
- **First checkpoint**: ~1.5 hours (step 500)
- **First validation**: ~1.5 hours (step 500)
- **Audio logging**: First validation only (saves disk space)

---

## Troubleshooting One-Liners

```bash
# Check if training is running
pgrep -f wav2vec2.asr

# Find latest log file
ls -lt /tmp/train_saturi_*.log | head -1

# Check GPU memory
nvidia-smi --query-gpu=memory.used,memory.total --format=csv

# Get latest validation WER
./scripts/train/monitor.sh | grep WER
```

---

## Help

Full documentation: `cat scripts/train/README.md`

Script help: `./scripts/train/train.sh --help`
