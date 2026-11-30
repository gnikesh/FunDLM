"""Bundle DNA windows into a training dataset for pretrain.py.

Input : a folder with window files (for example made by make_windows.py). Each file has
        one window per line. A second, tab-separated column may hold the "repeat index"
        of the window (see README.md in this folder); it is called median_count.
Output: a folder with train.parquet, validation.parquet and test.parquet
        (90%, 5% and 5% of the windows), with the columns seq and median_count.

Two filters remove repeats, as for the released FunDLM datasets:
    --remove_all_lower        drop windows that are written in lower case from start to end
                              (soft-masked repeats)
    --max_median_count 5      drop windows with a repeat index above 5
                              (only possible when the files have the second column)

Run from the repository folder:
    python pretrain/make_dataset.py --input_dir outputs/windows \
        --output_dir outputs/pretrain_dataset --remove_all_lower

All windows are held in memory, so a large collection of genomes needs a lot of RAM.
"""

import argparse
import glob
import os

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--input_dir", required=True, help="folder with the window files")
parser.add_argument("--output_dir", required=True, help="folder for the three parquet files")
parser.add_argument("--remove_all_lower", action="store_true", help="drop windows that are fully lower case")
parser.add_argument("--max_median_count", type=float, default=None, help="drop windows with a larger repeat index")
parser.add_argument("--seed", type=int, default=42, help="number that fixes the random shuffling")
args = parser.parse_args()

# 1. Read all window files into one table.
tables = []
for path in sorted(glob.glob(f"{args.input_dir}/*")):
    tables.append(pd.read_csv(path, sep="\t", header=None, names=["seq", "median_count"]))
windows = pd.concat(tables, ignore_index=True)
print(f"Read {len(windows):,} windows from {len(tables)} files")

# 2. Remove repeats.
if args.remove_all_lower:
    windows = windows[~windows["seq"].str.islower()]
if args.max_median_count is not None:
    windows = windows[windows["median_count"] <= args.max_median_count]
print(f"{len(windows):,} windows left after filtering")

# 3. Shuffle, then split: 90% training, 5% validation, 5% test.
windows = windows.sample(frac=1, random_state=args.seed).reset_index(drop=True)
train_end = int(len(windows) * 0.90)
valid_end = int(len(windows) * 0.95)
splits = {
    "train": windows[:train_end],
    "validation": windows[train_end:valid_end],
    "test": windows[valid_end:],
}

# 4. Save each part as a parquet file (a compact table format that pretrain.py reads).
os.makedirs(args.output_dir, exist_ok=True)
for name, table in splits.items():
    table.to_parquet(f"{args.output_dir}/{name}.parquet", index=False)
    print(f"{name}: {len(table):,} windows")
