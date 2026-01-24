# Korean Saturi ASR Training Scripts

Simplified training scripts with option flags for different modes.

## Scripts Overview

| Script | Purpose |
|--------|---------|
| `train.sh` | Start or resume training (with `--foreground`, `--resume` options) |
| `monitor.sh` | Monitor training progress (GPU, loss, WER, checkpoints) |
| `tensorboard.sh` | Launch TensorBoard visualization |
| `stop.sh` | Stop training gracefully (or `--force`) |

---

## Quick Start

```bash
cd /mnt/c/Users/dabsd/projects/project-stt/omnilingual-asr

# Start training
./scripts/train/train.sh

# Monitor (in another terminal)
./scripts/train/monitor.sh

# Launch TensorBoard (in another terminal)
./scripts/train/tensorboard.sh
```

---

## `train.sh` - Unified Training Script

Start new training or resume from checkpoint with option flags.

### Usage

```bash
./scripts/train/train.sh [OPTIONS]
```

### Options

- `--foreground` - Run in foreground (see live logs, terminal must stay open)
- `--resume` - Resume from latest checkpoint
- `--help` - Show help message

### Examples

```bash
# Start new training in background (most common)
./scripts/train/train.sh

# Start in foreground (for debugging or screen/tmux)
./scripts/train/train.sh --foreground

# Resume from last checkpoint (background)
./scripts/train/train.sh --resume

# Resume in foreground
./scripts/train/train.sh --resume --foreground

# Show help
./scripts/train/train.sh --help
```

### What it does

1. Validates environment (conda, GPU, config file)
2. Shows training mode (new vs resume, background vs foreground)
3. Detects last checkpoint if `--resume` is used
4. Asks for confirmation
5. Starts training
6. Shows monitoring commands

---

## `monitor.sh` - Training Monitor

Check training progress, GPU usage, and latest results.

### Usage

```bash
# Monitor default workspace
./scripts/train/monitor.sh

# Monitor specific workspace
./scripts/train/monitor.sh /mnt/d/models/custom_output_dir
```

### Shows

- Process status (running/stopped)
- GPU utilization & memory
- Disk usage
- Last 5 training steps with loss
- Last 5 validation results (WER/UER)
- Available checkpoints
- Helpful commands

### Refresh

Run script again to update information.

---

## `tensorboard.sh` - TensorBoard Launcher

Launch TensorBoard web interface for visualization.

### Usage

```bash
# Default (port 6006)
./scripts/train/tensorboard.sh

# Custom workspace
./scripts/train/tensorboard.sh /mnt/d/models/custom_output_dir

# Custom port
./scripts/train/tensorboard.sh /mnt/d/models/custom_output_dir 6007
```

### Access

Open browser: http://localhost:6006

### Tabs

- **AUDIO**: Listen to 5 validation audio samples (logged once)
- **TEXT**: View reference & hypothesis transcriptions (updated each validation)
- **SCALARS**: Training/validation metrics (loss, WER, UER)

### Stop

Press `Ctrl+C` in terminal

---

## `stop.sh` - Stop Training

Stop training gracefully or forcefully.

### Usage

```bash
# Graceful shutdown (recommended)
./scripts/train/stop.sh

# Force kill (if not responding)
./scripts/train/stop.sh --force
```

### Graceful vs Force

- **Graceful**: Sends SIGTERM, waits 30 seconds, saves state
- **Force**: Sends SIGKILL, immediate stop, may corrupt checkpoint

Always try graceful first.

---

## Training Configuration

**File**: `workflows/recipes/wav2vec2/asr/configs/saturi-korean-finetune.yaml`

### Key Parameters

```yaml
model: omniASR_CTC_300M_v2
dataset:
  name: saturi_korean
regime:
  num_steps: 10_000
  validate_every_n_steps: 500
  checkpoint_every_n_steps: 500
```

Edit this file before training to change settings.

---

## Output Structure

```
/mnt/d/models/saturi_korean_finetuned/
└── ws_1.<hash>/
    ├── config.yaml              # Saved configuration
    ├── logs/rank_0.log          # Training logs
    ├── checkpoints/step_*/      # Model checkpoints (3.7GB each)
    ├── tb/                      # TensorBoard logs
    │   ├── train/               # Training metrics
    │   └── valid/               # Validation metrics + audio
    ├── transcriptions/          # Reference & hypothesis texts
    └── metrics/                 # Metrics in JSON format
```

---

## Expected Timeline

| Step | Time | Checkpoint | Validation | Expected WER |
|------|------|------------|------------|--------------|
| 500 | ~1.5h | ✅ | ✅ | ~40-50% |
| 1,000 | ~3h | ✅ | ✅ | ~30-40% |
| 2,000 | ~6h | ✅ | ✅ | ~20-30% |
| 5,000 | ~15h | ✅ | ✅ | ~15-25% |
| 10,000 | ~24-30h | ✅ | ✅ | ~10-20% |

---

## Troubleshooting

### Training won't start

```bash
# Check environment
conda activate project-stt
conda info --envs

# Check GPU
nvidia-smi

# Check disk space
df -h /mnt/d/

# Check config
ls -la workflows/recipes/wav2vec2/asr/configs/saturi-korean-finetune.yaml
```

### Out of memory (OOM)

Edit `saturi-korean-finetune.yaml`:
```yaml
trainer:
  grad_accumulation:
    num_batches: 8  # Increase from 4
```

### Process died

Check logs:
```bash
tail -100 /tmp/train_saturi_*.log
tail -100 /mnt/d/models/saturi_korean_finetuned/ws_1.*/logs/rank_0.log
```

### Resume failed

```bash
# Check checkpoints exist
ls /mnt/d/models/saturi_korean_finetuned/ws_1.*/checkpoints/

# Start fresh if needed
rm -rf /mnt/d/models/saturi_korean_finetuned/ws_1.*
./scripts/train/train.sh
```

---

## Manual Commands

If scripts fail:

### Start Training
```bash
conda activate project-stt
cd /mnt/c/Users/dabsd/projects/project-stt/omnilingual-asr

python -m workflows.recipes.wav2vec2.asr \
  /mnt/d/models/saturi_korean_finetuned \
  --config-file workflows/recipes/wav2vec2/asr/configs/saturi-korean-finetune.yaml
```

### Monitor
```bash
tail -f /mnt/d/models/saturi_korean_finetuned/ws_1.*/logs/rank_0.log
```

### Stop
```bash
pkill -f wav2vec2.asr
```

---

## Tips

✅ Use `screen` or `tmux` for long training (survives SSH disconnects)

✅ Run `monitor.sh` regularly to check progress

✅ Don't delete checkpoints until training completes

✅ Check logs if training seems stuck (first data load is slow)
