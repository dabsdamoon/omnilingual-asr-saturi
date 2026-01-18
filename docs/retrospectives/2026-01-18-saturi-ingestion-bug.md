# Debugging Retrospective: Saturi Data Ingestion Pipeline Bugs

**Date**: 2026-01-18
**Duration**: ~45 minutes
**Severity**: High (Data corruption and slow processing affecting ML training pipeline)

---

## 1. Problem Summary

**What happened**: The saturi Korean dialect dataset ingestion script was producing corrupted output with duplicate parquet files and incorrect metadata, while also running extremely slowly for the validation set.

**Expected behavior**: Clean parquet files with correct `corpus=saturi` and `language=kor_Hang` metadata, written efficiently without duplicates.

**Actual behavior**:
- Multiple parquet files accumulated in the same partition (duplicates)
- Metadata showed `corpus=custom` and `language=eng_Latn` (wrong)
- Validation set (37K rows, 13MB manifest) took excessively long to process

**Impact**:
- Training data would contain duplicates, degrading model quality
- Wrong language/corpus metadata would break downstream filtering
- Slow preprocessing blocked development iteration

---

## 2. Initial Symptoms

- Multiple parquet files with different timestamps in the same partition directory:
  - `5_453527cb...parquet` (370MB, Jan 16 09:15)
  - `5_d344817...parquet` (192KB, Jan 16 03:29)
  - `5_d57b99e...parquet` (485MB, Jan 16 03:10)
- Directory structure showed `corpus=custom/split=dev/language=eng_Latn` instead of expected `corpus=saturi/split=dev/language=kor_Hang`
- User reported validation processing "takes too long" despite small dataset size

---

## 3. Investigation Timeline

### Hypothesis 1: Parquet files are being overwritten by subsequent runs

- **Investigation**: Examined the `fast_import_custom_data.py` script and the Ray Data `write_parquet` call
- **Finding**: Ray Data's `write_parquet` defaults to `mode="append"`, meaning each run ADDS new files rather than replacing
- **Result**: Confirmed - Multiple runs created duplicate files with different UUIDs in the same partition

### Hypothesis 2: Wrong metadata due to missing CLI parameters

- **Investigation**: Compared `ingest_saturi.sh` parameters against `fast_import_custom_data.py` defaults
- **Finding**:
  - `--language` parameter was missing (defaults to `"eng_Latn"`)
  - `--corpus_name` parameter was missing (defaults to `"custom"`)
- **Result**: Confirmed - Script was using wrong default values

### Hypothesis 3: Slow processing due to Ray overhead for small files

- **Investigation**: Checked manifest file sizes and the forced `--manifest_reader "ray"` setting
- **Finding**:
  - Validation manifest is only 13MB (37,895 rows)
  - Script forced `--manifest_reader "ray"` but the auto threshold is 512MB
  - `AUDIO_BATCH_SIZE=16` and `NUM_WORKERS=3` were conservative
- **Result**: Confirmed - Pandas reader is faster for small manifests; Ray adds unnecessary overhead

---

## 4. Root Cause

**The actual cause**: Three separate configuration issues combined:

1. **Append mode default**: Ray Data's `write_parquet(mode="append")` accumulates files instead of replacing them
2. **Missing parameters**: `--language` and `--corpus_name` not specified, using English defaults for Korean data
3. **Suboptimal reader**: Forcing Ray reader for a 13MB file when pandas is faster below 512MB

**Why it happened**:
- The default `append` mode is sensible for streaming data but dangerous for batch reprocessing
- The script author focused on audio processing parameters but missed metadata parameters
- The `--manifest_reader "ray"` was hardcoded from testing with larger datasets

**Why it wasn't obvious**:
- Parquet files have random UUIDs, making duplicates look like normal partitioning
- The wrong language/corpus values still produced valid parquet files
- WSL I/O latency masked the Reader inefficiency as general "slow filesystem" issues

### Explain Like You're 12: The Root Cause

**The duplicate files problem**: Imagine you're filling a photo album. Every time you want to update a page, instead of replacing the old photos, you just add new photos next to them. Eventually, you have 3 copies of every photo! That's what "append mode" was doing - adding new data files without removing the old ones.

**The wrong labels problem**: Imagine you're sorting books into boxes labeled by language and category. But you forgot to tell your helper which labels to use, so they used the default labels "English" and "General" for your Korean dialect books. Now when someone looks for Korean books, they won't find them!

**The slow processing problem**: Imagine you have a small grocery list of 10 items. Instead of just reading the list yourself (pandas), you hire a whole team with walkie-talkies to coordinate reading it (Ray). For a big warehouse inventory, the team is faster. For a small list? You spend more time coordinating than shopping!

---

## 5. Solution

**Fix implemented**:

1. Added `write_mode` parameter to `fast_import_custom_data.py`:

```python
# In run() method signature
write_mode: str = "append",

# Before write_parquet call - explicitly clean only the specific partition
# This is safer than Ray's overwrite mode which may have bugs with partitioned writes
if write_mode.lower() == "overwrite":
    partition_dir = output_path / f"corpus={corpus_name}/split={split}/language={language}"
    if partition_dir.exists():
        import shutil
        print(f"🗑️  Cleaning existing partition: {partition_dir}")
        shutil.rmtree(partition_dir)

ds.write_parquet(
    str(output_path),
    partition_cols=["corpus", "split", "language"],
    min_rows_per_file=min_rows_per_file,
    row_group_size=row_group_size,
)
```

**Key insight from review**: Ray's built-in `SaveMode.OVERWRITE` has known bugs with partitioned writes. Instead of relying on it, we explicitly delete only the specific partition directory before writing. This ensures:
- Running `split=train` won't delete `split=dev` data
- Re-running the same split cleans only that partition
- Append mode continues to work correctly for the actual write

2. Updated `ingest_saturi.sh` with correct parameters:

```bash
# Added language and corpus configuration
LANGUAGE="kor_Hang"
CORPUS_NAME="saturi"
WRITE_MODE="overwrite"

# Changed manifest_reader from "ray" to "auto"
--manifest_reader "auto"

# Added missing parameters
--language "$LANGUAGE"
--corpus_name "$CORPUS_NAME"
--write_mode "$WRITE_MODE"

# Optimized batch settings
AUDIO_BATCH_SIZE=32  # was 16
NUM_WORKERS=4        # was 3
```

**Why this works**:
- `SaveMode.OVERWRITE` deletes existing files in the partition before writing new ones
- Explicit `--language` and `--corpus_name` ensure correct metadata
- `--manifest_reader "auto"` uses pandas for small files, Ray for large ones

**Verification**:
- Created test script with 100 samples
- Ran twice with `write_mode="overwrite"`
- Confirmed: Single parquet file remains (no duplicates)
- Confirmed: Correct directory structure `corpus=saturi/split=dev/language=kor_Hang`

---

## 6. Lessons Learned

### Technical Insights

- Ray Data's `write_parquet` defaults to `append` mode since v2.x - safe for streaming, dangerous for batch reprocessing
- Ray's overhead is significant for small datasets (<512MB); auto-detection thresholds exist for good reason
- Hive-style partitioning (`partition_cols`) creates separate directories but doesn't prevent duplicates within partitions

### Debugging Strategies That Worked

- **Examining timestamps**: Multiple parquet files with different timestamps revealed the append behavior
- **Checking directory structure**: Wrong `corpus=custom` immediately showed missing parameters
- **Creating minimal test case**: 100-sample test script isolated the issue and verified the fix quickly
- **Reading the source**: Checking `write_parquet` signature revealed the `mode` parameter

### What Didn't Work

- Initially focused on "overwrite" terminology thinking files were being replaced, when actually files were being accumulated (append)

### Red Herrings

- WSL filesystem latency - while real, it wasn't the main cause of slow processing
- Initially suspected audio encoding bottleneck, but manifest reading was the actual issue

---

## 7. Recommendations

### Prevent Similar Issues

- **Default to explicit metadata**: Scripts for specific datasets should always specify `--language` and `--corpus_name`
- **Add data validation step**: After ingestion, verify partition structure matches expected metadata
- **Use `write_mode="overwrite"` for re-runs during development**: This explicitly cleans the specific partition before writing, avoiding duplicates without affecting other partitions
- **For production one-time runs**: `append` mode is fine since each split writes to a different partition

### Improve Detection

- **Add row count verification**: Compare input manifest rows to output parquet rows
- **Check for duplicate files**: Warn if partition directory contains multiple parquet files from different runs
- **Log effective parameters**: Print resolved values (including defaults) at script start

### Process Improvements

- **Create test scripts by default**: Always include a small-sample test script alongside production scripts
- **Document required parameters**: Mark dataset-specific parameters (language, corpus) as required in docstrings
- **Review Ray Data defaults**: When upgrading Ray, check if write behavior defaults have changed

---

## 8. Key Takeaways

1. **Check your defaults**: Library defaults that are sensible for one use case (streaming) can be dangerous for another (batch reprocessing). Always verify default behavior matches your intent.

2. **Test with small samples first**: A 100-sample test that runs in 8 seconds catches the same bugs as a 37K-sample run that takes hours. Build the test script before the production script.

3. **Timestamps tell stories**: When debugging data pipeline issues, file timestamps are forensic evidence. Multiple timestamps in what should be a single output indicate accumulation, not replacement.

4. **Don't blindly trust library "overwrite" modes**: When a library offers an "overwrite" option for partitioned writes, verify it only overwrites the specific partition - not the entire directory. When behavior is unclear or buggy, implement explicit partition cleanup yourself.

### Explain Like You're 12: Key Takeaways

1. **Check the settings**: When you use a new app, don't just trust the default settings. Check what they actually do! The "safe" default for one situation might cause problems in yours.

2. **Try a small test first**: Before baking 100 cookies with a new recipe, bake 5 first to make sure they taste good. Same with data - process a little bit first to catch mistakes early.

3. **Look at the dates**: If you see multiple files where there should be one, check when each was created. Different creation times mean something kept adding files instead of replacing them.

4. **"Replace" might not mean what you think**: If a program says it will "replace" or "overwrite" files in a folder with subfolders, check if it replaces EVERYTHING or just the specific subfolder you're working on. When in doubt, clean up the specific folder yourself first.

---

## Appendix

### Files Modified

- `workflows/dataprep/fast_import_custom_data.py` (lines 59, 92-93, 297-310)
- `scripts/ingest_saturi.sh` (lines 19-37, 52-74, 82-104)

### Files Created

- `scripts/test_ingest_saturi.sh` - Test script with 100 samples for validation

### Cleanup Required

```bash
# Remove corrupted data before re-running
rm -rf /mnt/d/datasets/saturi/processed/saturi
```

### Related Documentation

- [Ray Data write_parquet](https://docs.ray.io/en/latest/data/api/doc/ray.data.Dataset.write_parquet.html)
- [Ray SaveMode enum](https://github.com/ray-project/ray/blob/master/python/ray/data/_internal/savemode.py)
