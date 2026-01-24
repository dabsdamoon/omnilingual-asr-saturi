# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
import os
from functools import partial
from pathlib import Path

import fire
import pandas as pd
import pyarrow as pa
import ray
from audio_tools import AudioTableProcessor, map_to_target_schema
from text_tools import text_normalize

class CustomDataIngestion:
    """
    Ingest custom audio datasets into the Omnilingual ASR Parquet format.
    
    Expected Input:
      - A directory containing audio files.
      - A metadata file (default: transcripts.tsv) with columns: `filename` and `text`.
        - filename: relative path to audio file from the audio directory.
        - text: the transcription.
    """

    def run(
        self,
        audio_dir: str,
        output_dir: str,
        manifest_path: str = None,
        language: str = "eng_Latn",
        corpus_name: str = "custom",
        split: str = "train",
        audio_format: str = "flac",
        name: str = "custom_asr",
        version: str = "0",
        num_workers: int = 10,
        manifest_reader: str = "auto",
        manifest_format: str = None,
        read_block_size_mb: int = None,
        parallelism: int = 0,
        text_batch_size: int = 10_000,
        audio_batch_size: int = 100,
        schema_batch_size: int = 1_000,
        audio_threads: int = 0,
        ray_num_cpus: int = 0,
        ray_object_store_gb: float = 0.0,
        diagnostics: bool = False,
        diagnostics_audio_log_every: int = 0,
        diagnostics_audio_slow_sec: float = 0.0,
        diagnostics_audio_sample: int = 0,
        diagnostics_audio_log_start: bool = False,
        min_rows_per_file: int = None,
        row_group_size: int = None,
        write_mode: str = "append",
    ):
        """
        Run the data ingestion pipeline.

        Args:
            audio_dir: Directory containing audio files.
            output_dir: Directory to save the processed Parquet dataset.
            manifest_path: Path to the transcript file (TSV). If None, looks for 'transcripts.tsv' in audio_dir.
            language: Language code (e.g., 'eng_Latn').
            corpus_name: Name of the corpus (e.g., 'custom_dataset').
            split: Dataset split (e.g., 'train', 'dev').
            audio_format: Output audio format for Parquet (default: 'flac').
            name: Name of the dataset for the directory structure.
            version: Version of the dataset.
            num_workers: Number of parallel workers/threads.
            manifest_reader: 'auto', 'pandas', or 'ray' for manifest ingestion.
            manifest_format: 'csv' or 'tsv'. If None, inferred from extension.
            read_block_size_mb: Ray CSV read block size in MB; auto if None.
            parallelism: Number of blocks for dataset repartitioning; auto if 0.
            text_batch_size: Batch size for text normalization.
            audio_batch_size: Batch size for audio processing.
            schema_batch_size: Batch size for schema mapping.
            audio_threads: Threads per audio worker; auto if 0.
            ray_num_cpus: Ray init CPU count; default uses Ray auto-detect.
            ray_object_store_gb: Ray object store size in GB; 0 uses Ray default.
            diagnostics: Enable extra logging and progress diagnostics.
            diagnostics_audio_log_every: Log every N audio batches (0 disables).
            diagnostics_audio_slow_sec: Log slow audio batches in seconds (0 disables).
            diagnostics_audio_sample: Sample paths to print when logging (0 disables).
            diagnostics_audio_log_start: Log every audio batch start.
            min_rows_per_file: Parquet min rows per file; auto if None.
            row_group_size: Parquet row group size; auto if None.
            write_mode: 'append' (default) or 'overwrite'. Use 'overwrite' to replace
                existing partition data instead of appending duplicate files.
        """
        
        audio_dir = Path(audio_dir)
        if manifest_path is None:
            manifest_path = audio_dir / "transcripts.tsv"
        else:
            manifest_path = Path(manifest_path)

        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

        print(f"🚀 Starting Custom Data Ingestion")
        print(f"📂 Audio Dir: {audio_dir}")
        print(f"📝 Manifest: {manifest_path}")
        print(f"🌍 Language: {language}")

        manifest_size_bytes = manifest_path.stat().st_size
        manifest_size_mb = manifest_size_bytes / (1024 * 1024)

        if manifest_format:
            fmt = manifest_format.strip().lower()
            if fmt in ("tsv", "tab", "txt"):
                delimiter = "\t"
            elif fmt in ("csv",):
                delimiter = ","
            else:
                raise ValueError(f"Unsupported manifest_format: {manifest_format}")
        else:
            ext = manifest_path.suffix.lower()
            delimiter = "\t" if ext in (".tsv", ".tab") else ","

        if read_block_size_mb is None:
            if manifest_size_mb >= 2048:
                read_block_size_mb = 256
            elif manifest_size_mb >= 512:
                read_block_size_mb = 128
            else:
                read_block_size_mb = 64

        manifest_reader = manifest_reader.strip().lower()
        if manifest_reader == "auto":
            manifest_reader = "ray" if manifest_size_mb >= 512 else "pandas"

        num_workers = max(1, int(num_workers))
        if parallelism <= 0:
            parallelism = max(num_workers, int(math.ceil(manifest_size_mb / read_block_size_mb)))

        if audio_threads <= 0:
            cpu_count = os.cpu_count() or 1
            audio_threads = max(1, min(4, cpu_count // max(1, num_workers)))

        if min_rows_per_file is None:
            min_rows_per_file = 10_000 if manifest_size_mb < 512 else 50_000
        if row_group_size is None:
            row_group_size = 100 if manifest_size_mb < 512 else 1_000

        # 2. Initialize Ray
        if not ray.is_initialized():
            ray_init_kwargs = {}
            if ray_num_cpus > 0:
                ray_init_kwargs["num_cpus"] = int(ray_num_cpus)
            if ray_object_store_gb > 0:
                ray_init_kwargs["object_store_memory"] = int(ray_object_store_gb * (1024**3))
            ray.init(**ray_init_kwargs)

        # Enable progress bars and configure memory-safe execution
        try:
            from ray.data import DataContext
            ctx = DataContext.get_current()
            # Enable rich progress bars for better visualization
            ctx.enable_progress_bars = True
            ctx.use_ray_tqdm = True

            # ULTRA memory-safe execution settings
            ctx.target_max_block_size = 8 * 1024 * 1024  # 8MB max block size (very conservative)

            # Limit concurrent tasks and in-flight data
            exec_opts = ctx.execution_options
            if ray_object_store_gb > 0:
                # Set hard memory limit
                exec_opts.resource_limits.object_store_memory = ray_object_store_gb * (1024**3)

            # CRITICAL: Limit in-flight data to prevent unbounded buffering
            # This is the key fix for the memory overflow
            exec_opts.actor_task_locality_enabled = True

            # Preserve order to prevent excessive buffering
            exec_opts.preserve_order = True

            if diagnostics:
                exec_opts.verbose_progress = True

            print(f"🔧 Memory settings: block_size=8MB, object_store={ray_object_store_gb}GB, preserve_order=True")
        except Exception as e:
            print(f"⚠️ Unable to configure execution options: {e}")

        if diagnostics:
            print(
                f"🔎 Manifest size: {manifest_size_mb:.1f} MB | "
                f"reader={manifest_reader} | delimiter={repr(delimiter)} | "
                f"block={read_block_size_mb} MB | parallelism={parallelism} | "
                f"audio_threads={audio_threads} | audio_batch={audio_batch_size} | "
                f"min_rows_per_file={min_rows_per_file} | row_group_size={row_group_size} | "
                f"audio_log_every={diagnostics_audio_log_every} | "
                f"audio_slow_sec={diagnostics_audio_slow_sec} | "
                f"audio_log_start={diagnostics_audio_log_start} | "
                f"audio_sample={diagnostics_audio_sample}"
            )

        # 3. Load Manifest -> Ray Dataset
        print("📖 Loading manifest...")
        if manifest_reader == "ray":
            try:
                import pyarrow.csv as pa_csv

                read_options = pa_csv.ReadOptions(
                    block_size=int(read_block_size_mb * 1024 * 1024),
                    use_threads=True,
                )
                parse_options = pa_csv.ParseOptions(delimiter=delimiter)
                convert_options = pa_csv.ConvertOptions(
                    include_columns=["filename", "text"]
                )
                ds = ray.data.read_csv(
                    str(manifest_path),
                    read_options=read_options,
                    parse_options=parse_options,
                    convert_options=convert_options,
                )
            except TypeError:
                ds = ray.data.read_csv(str(manifest_path))
            except Exception as e:
                print(f"⚠️ Ray CSV read options failed, falling back: {e}")
                ds = ray.data.read_csv(str(manifest_path))
            ds = ds.select_columns(["filename", "text"])
        elif manifest_reader == "pandas":
            df = pd.read_csv(
                manifest_path, sep=delimiter, usecols=["filename", "text"]
            )
            if "filename" not in df.columns or "text" not in df.columns:
                raise ValueError("Manifest must contain 'filename' and 'text' columns.")
            if not df.empty:
                sample_path = str(audio_dir / df["filename"].iloc[0])
                if not os.path.exists(sample_path):
                    print(
                        f"⚠️ Warning: Check paths. First file not found: {sample_path}"
                    )
            ds = ray.data.from_pandas(df)
        else:
            raise ValueError("manifest_reader must be one of: auto, ray, pandas")

        if parallelism > 0:
            ds = ds.repartition(parallelism)

        total_rows = ds.count()
        print(f"📊 Dataset contains {total_rows} rows")

        # 4. Define Processors
        
        # Text Normalization
        def process_text(batch: pd.DataFrame) -> pd.DataFrame:
            # Silence SettingWithCopyWarning
            pd.options.mode.chained_assignment = None
            
            # Simple wrapper to apply text_normalize
            # Infer iso_code from language (e.g. eng_Latn -> en) or just use default *
            iso_code = language.split("_")[0] if "_" in language else "*"
            
            batch["transcription"] = batch["text"].apply(
                lambda x: text_normalize(str(x), iso_code=iso_code)
            )
            
            # Map language column
            batch["language"] = language

            # Convert filenames to absolute paths
            batch["audio_path"] = batch["filename"].apply(lambda x: str(audio_dir / x))
            
            return batch

        # 5. Execute Pipeline
        print("🔄 Processing data...")
        
        # Normalize Text
        ds = ds.map_batches(
            process_text,
            batch_format="pandas",
            batch_size=text_batch_size,
        )

        if diagnostics:
            try:
                sample = ds.take(1)
                if sample:
                    sample_path = sample[0].get("audio_path")
                    if sample_path and not os.path.exists(sample_path):
                        print(
                            f"⚠️ Warning: Check paths. First file not found: {sample_path}"
                        )
            except Exception as e:
                print(f"⚠️ Diagnostics: Unable to sample audio paths: {e}")

        # Process Audio (Read -> Resample -> Compress -> Bytes)
        # AudioTableProcessor expects a column with audio paths or bytes. 
        # We start with 'audio_path'.
        
        ds = ds.map_batches(
            AudioTableProcessor,
            fn_constructor_kwargs={
                "audio_column": "audio_path", # Input column containing paths
                "audio_format": audio_format,
                "nb_threads": audio_threads,
                "diagnostics": diagnostics,
                "diagnostics_log_every": diagnostics_audio_log_every,
                "diagnostics_slow_sec": diagnostics_audio_slow_sec,
                "diagnostics_sample": diagnostics_audio_sample,
                "diagnostics_log_start": diagnostics_audio_log_start,
                "total_rows": total_rows,
            },
            batch_size=audio_batch_size,
            batch_format="pyarrow",
            concurrency=num_workers,
        )

        # Map to Target Schema
        ds = ds.map_batches(
            partial(map_to_target_schema, split=split, corpus=corpus_name),
            batch_size=schema_batch_size,
            batch_format="pyarrow",
        )

        # 6. Write to Parquet
        import shutil
        import uuid

        output_path = Path(output_dir) / f"{name}/version={version}/"
        partition_subpath = f"corpus={corpus_name}/split={split}/language={language}"
        final_partition_dir = output_path / partition_subpath

        use_atomic_write = write_mode.lower() == "overwrite"

        if use_atomic_write:
            # Atomic overwrite: write to temp directory first, then swap on success
            # This prevents data loss if the job crashes midway
            temp_id = uuid.uuid4().hex[:8]
            temp_output_path = Path(output_dir) / f"{name}/.tmp_{split}_{temp_id}/"
            temp_partition_dir = temp_output_path / partition_subpath
            write_path = temp_output_path
            print(f"💾 Writing partition to temp: {temp_partition_dir}")
        else:
            write_path = output_path
            print(f"💾 Writing partition to: {final_partition_dir}")

        try:
            ds.write_parquet(
                str(write_path),
                partition_cols=["corpus", "split", "language"],
                min_rows_per_file=min_rows_per_file,
                row_group_size=row_group_size,
            )

            if use_atomic_write:
                # Atomic swap: delete old, move temp to final
                print(f"🔄 Atomic swap: replacing {final_partition_dir}")
                if final_partition_dir.exists():
                    shutil.rmtree(final_partition_dir)
                # Ensure parent directories exist
                final_partition_dir.parent.mkdir(parents=True, exist_ok=True)
                temp_partition_dir.rename(final_partition_dir)
                # Clean up temp directory structure
                shutil.rmtree(temp_output_path, ignore_errors=True)
                print(f"✅ Atomic swap complete")

        except Exception as e:
            if use_atomic_write:
                print(f"❌ Write failed, cleaning temp directory: {temp_output_path}")
                shutil.rmtree(temp_output_path, ignore_errors=True)
                print(f"💡 Previous data preserved at: {final_partition_dir}")
            raise e

        # 7. Compute Stats (Optional but recommended)
        stats_file = Path(output_dir) / f"{name}/language_distribution_{version}.tsv"
        self.compute_stats(str(output_path), str(stats_file))
        
        print("✅ Ingestion complete!")

    def compute_stats(self, parquet_dataset_root: str, output_path: str):
        """Compute distribution statistics from processed datasets."""
        import pyarrow.dataset as pa_ds
        import polars as pl
        
        print(f"📊 Computing statistics...")
        try:
            table = pa_ds.dataset(
                parquet_dataset_root, partitioning="hive", exclude_invalid_files=True
            ).to_table(columns=["language", "corpus", "audio_size"])
            pl_table = pl.from_arrow(table.combine_chunks())
            
            stats = pl_table.group_by(["corpus", "language"]).agg(
                (pl.col("audio_size").sum() / 3600 / 16_000).alias("hours")
            )
            stats.write_csv(output_path, separator="\t")
            print(f"   Stats saved to: {output_path}")
        except Exception as e:
            print(f"⚠️ Failed to compute stats: {e}")

if __name__ == "__main__":
    fire.Fire(CustomDataIngestion)
