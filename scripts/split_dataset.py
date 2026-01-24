#!/usr/bin/env python3
"""
Split parquet dataset into train and dev splits.

Creates a new dataset directory with train/dev splits by modifying the 'split' 
column in parquet files.

Usage:
    python scripts/split_dataset.py \\
        --input /mnt/d/datasets/saturi/processed/saturi \\
        --output /mnt/d/datasets/saturi/train_dev_split/saturi \\
        --dev-ratio 0.1 \\
        --seed 42

Arguments:
    --input: Input dataset directory (contains version=0/)
    --output: Output dataset directory (will be created)
    --dev-ratio: Fraction of data for dev split (default: 0.1 = 10%)
    --seed: Random seed for reproducible splits (default: 42)
"""

import argparse
import random
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow as pa
import shutil


def split_parquet_file(
    input_path: Path,
    output_train_path: Path,
    output_dev_path: Path,
    dev_ratio: float,
    seed: int,
):
    table = pq.read_table(input_path)
    
    num_rows = len(table)
    num_dev = int(num_rows * dev_ratio)
    num_train = num_rows - num_dev
    
    indices = list(range(num_rows))
    random.Random(seed).shuffle(indices)
    
    dev_indices = sorted(indices[:num_dev])
    train_indices = sorted(indices[num_dev:])
    
    train_table = table.take(train_indices)
    dev_table = table.take(dev_indices)
    
    train_table = train_table.set_column(
        train_table.schema.get_field_index('split'),
        'split',
        pa.array(['train'] * len(train_table), type=pa.dictionary(pa.int32(), pa.string()))
    )
    
    dev_table = dev_table.set_column(
        dev_table.schema.get_field_index('split'),
        'split',
        pa.array(['dev'] * len(dev_table), type=pa.dictionary(pa.int32(), pa.string()))
    )
    
    output_train_path.parent.mkdir(parents=True, exist_ok=True)
    output_dev_path.parent.mkdir(parents=True, exist_ok=True)
    
    pq.write_table(train_table, output_train_path)
    pq.write_table(dev_table, output_dev_path)
    
    return num_train, num_dev


def main():
    parser = argparse.ArgumentParser(description='Split parquet dataset into train/dev')
    parser.add_argument('--input', type=str, required=True,
                       help='Input dataset directory')
    parser.add_argument('--output', type=str, required=True,
                       help='Output dataset directory')
    parser.add_argument('--dev-ratio', type=float, default=0.1,
                       help='Fraction for dev split (default: 0.1)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--dry-run', action='store_true',
                       help='Show what would be done without writing files')
    
    args = parser.parse_args()
    
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    
    if not input_dir.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    
    version_dir = input_dir / "version=0"
    if not version_dir.exists():
        raise ValueError(f"version=0 directory not found in {input_dir}")
    
    corpus_dirs = list(version_dir.glob("corpus=*"))
    if not corpus_dirs:
        raise ValueError(f"No corpus directories found in {version_dir}")
    
    print(f"Input: {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Dev ratio: {args.dev_ratio * 100:.1f}%")
    print(f"Train ratio: {(1 - args.dev_ratio) * 100:.1f}%")
    print(f"Random seed: {args.seed}")
    print()
    
    total_train = 0
    total_dev = 0
    total_files = 0
    
    for corpus_dir in corpus_dirs:
        corpus_name = corpus_dir.name.split('=')[1]
        print(f"Processing corpus: {corpus_name}")
        
        split_dirs = list(corpus_dir.glob("split=*"))
        
        for split_dir in split_dirs:
            old_split = split_dir.name.split('=')[1]
            
            lang_dirs = list(split_dir.glob("language=*"))
            
            for lang_dir in lang_dirs:
                lang_name = lang_dir.name.split('=')[1]
                
                parquet_files = list(lang_dir.glob("*.parquet"))
                
                if not parquet_files:
                    continue
                
                print(f"  Language: {lang_name} ({len(parquet_files)} files)")
                
                for i, parquet_file in enumerate(sorted(parquet_files)):
                    output_train_dir = (
                        output_dir / "version=0" / f"corpus={corpus_name}" / 
                        "split=train" / f"language={lang_name}"
                    )
                    output_dev_dir = (
                        output_dir / "version=0" / f"corpus={corpus_name}" / 
                        "split=dev" / f"language={lang_name}"
                    )
                    
                    output_train_path = output_train_dir / parquet_file.name
                    output_dev_path = output_dev_dir / parquet_file.name
                    
                    if args.dry_run:
                        table = pq.read_table(parquet_file)
                        num_rows = len(table)
                        num_dev = int(num_rows * args.dev_ratio)
                        num_train = num_rows - num_dev
                        print(f"    [{i+1}/{len(parquet_files)}] {parquet_file.name}: {num_rows} rows → {num_train} train + {num_dev} dev")
                        total_train += num_train
                        total_dev += num_dev
                    else:
                        num_train, num_dev = split_parquet_file(
                            parquet_file,
                            output_train_path,
                            output_dev_path,
                            args.dev_ratio,
                            args.seed + i
                        )
                        print(f"    [{i+1}/{len(parquet_files)}] {parquet_file.name}: {num_train + num_dev} rows → {num_train} train + {num_dev} dev")
                        total_train += num_train
                        total_dev += num_dev
                    
                    total_files += 1
    
    print()
    print("=" * 60)
    print(f"Total files processed: {total_files}")
    print(f"Total train samples: {total_train:,}")
    print(f"Total dev samples: {total_dev:,}")
    print(f"Total samples: {total_train + total_dev:,}")
    print(f"Actual dev ratio: {total_dev / (total_train + total_dev) * 100:.2f}%")
    
    if not args.dry_run:
        tsv_path = input_dir / "language_distribution_0.tsv"
        if tsv_path.exists():
            output_tsv_path = output_dir / "language_distribution_0.tsv"
            
            with open(tsv_path, 'r') as f:
                lines = f.readlines()
            
            header = lines[0]
            data_lines = lines[1:]
            
            new_lines = [header]
            for line in data_lines:
                parts = line.strip().split('\t')
                if len(parts) >= 3:
                    corpus, language, hours = parts[0], parts[1], float(parts[2])
                    train_hours = hours * (1 - args.dev_ratio)
                    dev_hours = hours * args.dev_ratio
                    new_lines.append(f"{corpus}\t{language}\t{train_hours}\ttrain\n")
                    new_lines.append(f"{corpus}\t{language}\t{dev_hours}\tdev\n")
            
            output_tsv_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_tsv_path, 'w') as f:
                f.writelines(new_lines)
            
            print(f"\nUpdated TSV file: {output_tsv_path}")
        
        print()
        print("✅ Dataset split complete!")
        print(f"New dataset location: {output_dir}")
    else:
        print()
        print("🔍 Dry run complete. Use without --dry-run to create the split.")


if __name__ == "__main__":
    main()
