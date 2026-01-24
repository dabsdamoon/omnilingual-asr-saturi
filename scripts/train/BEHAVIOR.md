# Training Script Behavior - Output Directory Handling

## Quick Answer

**When you run `./scripts/train/train.sh`:**

1. **Output directory already exists** → ✅ **Safe! No overwrite**
2. **Checkpoints found** → ✅ **Auto-resumes from last checkpoint**
3. **No checkpoints found** → ✅ **Starts fresh training**

**You DON'T need the `--resume` flag!** fairseq2 automatically handles resumption.

---

## Detailed Behavior

### What Happens When Output Directory Exists?

#### **Scenario 1: First Training Run**

```bash
./scripts/train/train.sh
# Output: /mnt/d/models/saturi_korean_finetuned
```

**Result:**
```
/mnt/d/models/saturi_korean_finetuned/
└── ws_1.a1b2c3d4/          # ← Workspace subdirectory (auto-created)
    ├── checkpoints/
    │   └── step_500/
    ├── tb/
    ├── logs/
    └── ...
```

- Creates workspace subdirectory: `ws_1.{hash}`
- `ws_1` = single GPU training
- `{hash}` = 8-char hash of config parameters
- Training starts from step 0

#### **Scenario 2: Training Crashes/Stopped**

```bash
./scripts/train/train.sh
# Same output directory, checkpoints exist
```

**Result:**
```
/mnt/d/models/saturi_korean_finetuned/
└── ws_1.a1b2c3d4/          # ← Same workspace (same config hash)
    ├── checkpoints/
    │   ├── step_500/       # ← Existing checkpoint
    │   ├── step_1000/      # ← Continues saving here
    │   └── step_1500/
    ...
```

- **Automatically resumes** from `step_500` (or latest checkpoint)
- Uses same workspace (config hash matches)
- No data loss, continues seamlessly

#### **Scenario 3: Different Config**

```bash
# Edit config file (change learning rate, batch size, etc.)
./scripts/train/train.sh
```

**Result:**
```
/mnt/d/models/saturi_korean_finetuned/
├── ws_1.a1b2c3d4/          # ← Old workspace (old config)
└── ws_1.e5f6g7h8/          # ← New workspace (NEW config hash)
    ├── checkpoints/
    │   └── step_500/
    ...
```

- Creates **new workspace** with different hash
- Old workspace untouched
- Training starts fresh from step 0
- Both workspaces coexist

---

## The `--resume` Flag

### When Do You Need It?

**Short answer: You probably DON'T!**

fairseq2 automatically resumes if checkpoints exist. The `--resume` flag in our script is mainly for:

1. **Validation** - Checks that checkpoints exist before starting
2. **User clarity** - Shows which step will be resumed from
3. **Confirmation** - Asks "Resume from step X?"

### Behavior Comparison

| Command | Behavior |
|---------|----------|
| `./train.sh` | Auto-resumes if checkpoints found, otherwise starts fresh |
| `./train.sh --resume` | Same as above, but **validates** checkpoint exists first |

**Both do the same thing!** The `--resume` flag just adds validation.

---

## Workspace Naming

### Format: `ws_{world_size}.{hash}`

- **`world_size`**: Number of GPUs/processes
  - `ws_1` = Single GPU
  - `ws_4` = 4 GPUs
  - `ws_8` = 8 GPUs

- **`{hash}`**: 8-character SHA1 hash of:
  - Model architecture
  - Training hyperparameters
  - Dataset configuration
  - All config parameters

**Same config = Same hash = Same workspace**

---

## Does It Overwrite?

### Short Answer: **NO**

fairseq2 **NEVER** overwrites existing files. Here's what happens:

| File/Directory | Behavior |
|----------------|----------|
| **Checkpoints** | Appends new checkpoints (`step_1500`, `step_2000`, etc.) |
| **Logs** | Appends to existing log file |
| **TensorBoard** | Appends new events to TensorBoard logs |
| **Transcriptions** | Overwrites per validation (expected) |
| **Workspace** | Reuses if hash matches, creates new if different |

### Safe Operations

✅ **Safe to rerun** - Training resumes, no data lost  
✅ **Safe to stop** - Can always resume from last checkpoint  
✅ **Safe to have multiple workspaces** - They coexist peacefully  

### Destructive Operations

❌ **Deleting checkpoints/** - Can't resume (starts fresh)  
❌ **Deleting entire workspace** - All progress lost  
❌ **Changing output_dir** - Creates new workspace, old data inaccessible  

---

## How to Force Fresh Training

If you want to start over (ignore existing checkpoints):

### Option 1: New Output Directory
```bash
# Edit train.sh or pass different output dir
OUTPUT_DIR="/mnt/d/models/saturi_korean_v2"
./scripts/train/train.sh
```

### Option 2: Delete Checkpoints
```bash
rm -rf /mnt/d/models/saturi_korean_finetuned/ws_1.*/checkpoints
./scripts/train/train.sh
```

### Option 3: Delete Entire Workspace
```bash
rm -rf /mnt/d/models/saturi_korean_finetuned/ws_1.*
./scripts/train/train.sh
```

---

## Automatic Resume Logic

### How fairseq2 Decides

```python
# Simplified pseudocode
if checkpoints_found_in_output_dir():
    last_step = find_highest_step_number()
    log(f"Restoring from step {last_step}")
    load_checkpoint(last_step)
    resume_training_from(last_step + 1)
else:
    log("No checkpoint found, starting fresh")
    start_training_from(step=0)
```

### What Gets Restored

When resuming, fairseq2 restores:
- ✅ Model weights
- ✅ Optimizer state (momentum, learning rate schedule)
- ✅ Training step number
- ✅ Data reader position (which samples were processed)
- ✅ Random number generator state

**Result**: Training continues exactly where it left off, as if it never stopped.

---

## Logs Show Resume

Check logs to see if training resumed:

```bash
tail -100 /mnt/d/models/saturi_korean_finetuned/ws_1.*/logs/rank_0.log | grep -i "restor"
```

**If resumed, you'll see:**
```
[Rank 0] 2026-01-24 12:34:56 INFO fairseq2 - Restoring training from the last checkpoint at step 500.
[Rank 0] 2026-01-24 12:35:10 INFO fairseq2 - Training restored. Resuming from step 501.
```

**If starting fresh:**
```
(No "Restoring" message - training starts from step 1)
```

---

## FAQ

### Q: Will running `train.sh` twice corrupt my data?
**A**: No. It will either resume or start fresh (if config changed). Never corrupts.

### Q: Can I have multiple training runs in the same output directory?
**A**: Yes! Different configs → different workspace hashes → different subdirectories.

### Q: What if I want to resume but the script says "No checkpoints found"?
**A**: Check:
1. Are you using the correct output directory?
2. Do checkpoints exist? `ls /mnt/d/models/saturi_korean_finetuned/ws_1.*/checkpoints/`
3. Did the config change? (Different hash = new workspace)

### Q: How do I resume from a specific checkpoint (not the latest)?
**A**: fairseq2 doesn't support this directly. You'd need to:
1. Delete checkpoints after your target
2. Or manually edit checkpoint manager code

### Q: Can I move the output directory?
**A**: Yes, but update the path in `train.sh` first. fairseq2 uses absolute paths internally.

---

## Summary

✅ **Safe**: Output directory can exist - no overwrites  
✅ **Smart**: Auto-resumes if checkpoints found  
✅ **Isolated**: Different configs = different workspaces  
✅ **Reliable**: Can stop/start training anytime  

**Just run `./scripts/train/train.sh` and it does the right thing!**
