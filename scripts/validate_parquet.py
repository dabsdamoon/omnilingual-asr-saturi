#!/usr/bin/env python3
"""
Validate parquet files created by the ingestion pipeline.
Checks schema, metadata, and audio integrity.
"""

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pyarrow.dataset as pa_ds
import pyarrow.parquet as pq


def validate_parquet(
    parquet_path: str,
    num_samples: int = 5,
    save_audio: bool = False,
    output_dir: str = "/mnt/d/datasets/saturi/result_test",
):
    """
    Validate parquet dataset.

    Args:
        parquet_path: Path to parquet file or directory
        num_samples: Number of audio samples to validate
        save_audio: Whether to save sample audio files for manual inspection
        output_dir: Directory to save validation results (audio + text pairs)
    """
    parquet_path = Path(parquet_path)

    print("=" * 60)
    print(f"Validating: {parquet_path}")
    print("=" * 60)

    # 1. Load dataset
    print("\n[1] Loading dataset...")
    try:
        if parquet_path.is_file():
            table = pq.read_table(parquet_path)
            partition_info = None
        else:
            # Find parquet files, excluding other file types
            parquet_files = list(parquet_path.rglob("*.parquet"))
            if not parquet_files:
                print(f"    ERROR: No parquet files found in {parquet_path}")
                return False
            print(f"    Found {len(parquet_files)} parquet file(s)")

            # Try to detect Hive partitioning from directory structure
            # Look for patterns like corpus=X/split=Y/language=Z
            sample_path = parquet_files[0]
            partition_info = {}
            for part in sample_path.parts:
                if "=" in part:
                    key, value = part.split("=", 1)
                    partition_info[key] = value

            if partition_info:
                print(f"    Detected partitions: {partition_info}")

            # Load with Hive partitioning to include partition columns
            ds = pa_ds.dataset(
                parquet_path,
                format="parquet",
                partitioning="hive",
                exclude_invalid_files=True
            )
            table = ds.to_table()
        print(f"    Rows: {len(table):,}")
    except Exception as e:
        print(f"    ERROR: Failed to load dataset: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 2. Check schema
    print("\n[2] Schema validation...")
    schema = table.schema
    expected_cols = ["text", "audio_bytes", "language", "split", "corpus", "audio_size"]

    for col in expected_cols:
        if col in schema.names:
            print(f"    ✓ {col}: {schema.field(col).type}")
        else:
            print(f"    ✗ {col}: MISSING")

    extra_cols = set(schema.names) - set(expected_cols)
    if extra_cols:
        print(f"    Extra columns: {extra_cols}")

    # 3. Check metadata values
    print("\n[3] Metadata distribution...")
    available_cols = [c for c in ["language", "split", "corpus"] if c in schema.names]

    if available_cols:
        df = table.select(available_cols).to_pandas()
        for col in available_cols:
            values = df[col].value_counts()
            print(f"    {col}:")
            for val, count in values.items():
                print(f"      - {val}: {count:,}")
    else:
        print("    (No partition columns found in table)")

    # 4. Audio statistics
    print("\n[4] Audio statistics...")
    audio_sizes = table.column("audio_size").to_pylist()
    valid_sizes = [s for s in audio_sizes if s is not None and s > 0]

    if valid_sizes:
        total_samples = sum(valid_sizes)
        hours = total_samples / 16000 / 3600
        print(f"    Total audio samples: {total_samples:,}")
        print(f"    Estimated hours (16kHz): {hours:.2f}")
        print(f"    Min size: {min(valid_sizes):,} samples ({min(valid_sizes)/16000:.2f}s)")
        print(f"    Max size: {max(valid_sizes):,} samples ({max(valid_sizes)/16000:.2f}s)")
        print(f"    Mean size: {np.mean(valid_sizes):,.0f} samples ({np.mean(valid_sizes)/16000:.2f}s)")

    null_count = len(audio_sizes) - len(valid_sizes)
    if null_count > 0:
        print(f"    ⚠ Null/zero audio_size: {null_count}")

    # 5. Validate audio bytes (decode samples)
    print(f"\n[5] Audio integrity check ({num_samples} samples)...")

    try:
        import torchaudio
    except ImportError:
        print("    ⚠ torchaudio not installed, skipping audio decode check")
        return True

    audio_bytes_col = table.column("audio_bytes")
    text_col = table.column("text")
    indices = np.random.choice(len(table), min(num_samples, len(table)), replace=False)

    # Setup output directory for saving samples
    samples_dir = None
    manifest_entries = []

    if save_audio:
        samples_dir = Path(output_dir) / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)
        print(f"    Saving samples to: {samples_dir}")

    success_count = 0
    for i, idx in enumerate(indices):
        audio_bytes = audio_bytes_col[idx].as_py()
        text = text_col[idx].as_py()

        if audio_bytes is None:
            print(f"    [{i+1}] ✗ Row {idx}: audio_bytes is None")
            continue

        try:
            # Convert list of int8 to bytes
            if isinstance(audio_bytes, list):
                audio_bytes = bytes(np.array(audio_bytes, dtype=np.int8).tobytes())

            # Decode audio
            buffer = io.BytesIO(audio_bytes)
            waveform, sample_rate = torchaudio.load(buffer)

            duration = waveform.shape[1] / sample_rate
            text_preview = text[:50] + "..." if len(text) > 50 else text

            print(f"    [{i+1}] ✓ Row {idx}: {duration:.2f}s, {sample_rate}Hz, shape={tuple(waveform.shape)}")
            print(f"        Text: {text_preview}")

            if save_audio and samples_dir:
                # Save audio file
                audio_file = samples_dir / f"sample_{idx:04d}.wav"
                torchaudio.save(str(audio_file), waveform, sample_rate)

                # Save corresponding text file
                text_file = samples_dir / f"sample_{idx:04d}.txt"
                text_file.write_text(text, encoding="utf-8")

                # Add to manifest
                manifest_entries.append({
                    "idx": idx,
                    "audio_file": audio_file.name,
                    "text_file": text_file.name,
                    "duration_sec": f"{duration:.2f}",
                    "text": text,
                })

                print(f"        Saved: {audio_file.name} + {text_file.name}")

            success_count += 1

        except Exception as e:
            print(f"    [{i+1}] ✗ Row {idx}: Failed to decode - {e}")

    print(f"\n    Audio decode success: {success_count}/{len(indices)}")

    # Save manifest TSV for easy review
    if save_audio and manifest_entries:
        manifest_file = Path(output_dir) / "manifest.tsv"
        with open(manifest_file, "w", encoding="utf-8") as f:
            f.write("idx\taudio_file\ttext_file\tduration_sec\ttext\n")
            for entry in manifest_entries:
                f.write(f"{entry['idx']}\t{entry['audio_file']}\t{entry['text_file']}\t{entry['duration_sec']}\t{entry['text']}\n")
        print(f"    Manifest saved: {manifest_file}")

    # 6. Text validation
    print("\n[6] Text validation...")
    texts = table.column("text").to_pylist()
    empty_texts = sum(1 for t in texts if not t or not t.strip())
    avg_len = np.mean([len(t) for t in texts if t])

    print(f"    Empty texts: {empty_texts}")
    print(f"    Average text length: {avg_len:.1f} chars")

    # Sample texts
    print(f"\n    Sample texts:")
    for idx in indices[:3]:
        text = texts[idx]
        print(f"      [{idx}] {text[:80]}{'...' if len(text) > 80 else ''}")

    print("\n" + "=" * 60)
    print("Validation complete!")
    print("=" * 60)

    return True


def main():
    parser = argparse.ArgumentParser(description="Validate parquet files from ingestion pipeline")
    parser.add_argument(
        "path",
        nargs="?",
        default="/mnt/d/datasets/saturi/processed_test",
        help="Path to parquet file or directory (default: /mnt/d/datasets/saturi/processed_test)"
    )
    parser.add_argument(
        "-n", "--num-samples",
        type=int,
        default=5,
        help="Number of audio samples to validate (default: 5)"
    )
    parser.add_argument(
        "-s", "--save-audio",
        action="store_true",
        help="Save sample audio files and corresponding texts for manual inspection"
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=str,
        default="/mnt/d/datasets/saturi/result_test",
        help="Directory to save validation results (default: /mnt/d/datasets/saturi/result_test)"
    )

    args = parser.parse_args()

    if not Path(args.path).exists():
        print(f"ERROR: Path does not exist: {args.path}")
        sys.exit(1)

    success = validate_parquet(
        args.path,
        args.num_samples,
        args.save_audio,
        args.output_dir,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
