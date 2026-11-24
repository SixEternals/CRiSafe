#!/usr/bin/env python3
"""Convert the CCLMoff CSV into the NPZ consumed by scripts/train_bl5.py.

The released models read three arrays from the NPZ:

    y       float32  (N,)    0/1 label, 0 = never observed (see DATA.md)
    on_seq  <U24     (N,)    guide (sgRNA_seq), as stored in the CSV
    off_seq <U24     (N,)    candidate site (off_seq), as stored in the CSV

Sequence lengths are preserved exactly as they appear in the CSV. Two lengths
occur in CCLMoff: 23 nt (20 nt protospacer + 3 nt PAM) and 24 nt (21 nt
protospacer + 3 nt PAM), plus a handful of 22 nt records. Nothing is truncated
here; the run view slices positions 1-20 itself, and the PAM view consumes the
fixed window off_seq[20:23] (positions 21-23) that the released checkpoints
consumed (Supplementary Note S11).

Group labels are *not* stored in the NPZ: the training script reads them from
the CSV (`data.group_column`, default `sgRNA_type`) when it builds the split.

Usage:
    python scripts/convert_cclmoff_to_npz.py \
        --csv data/cclmoff/09212024_CCLMoff_dataset.csv \
        --out data/cclmoff/cclmoff_9bit.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["sgRNA_seq", "off_seq", "label"]


def convert(csv_path: Path, out_path: Path, chunk_size: int) -> None:
    on_parts, off_parts, y_parts = [], [], []
    n_rows = 0
    for chunk in pd.read_csv(csv_path, usecols=COLUMNS, chunksize=chunk_size,
                             on_bad_lines="skip"):
        on_parts.append(chunk["sgRNA_seq"].to_numpy(dtype="U"))
        off_parts.append(chunk["off_seq"].to_numpy(dtype="U"))
        y_parts.append(chunk["label"].to_numpy(dtype=np.float32))
        n_rows += len(chunk)
        print(f"  read {n_rows:,} rows", end="\r", flush=True)

    on_seq = np.concatenate(on_parts)
    off_seq = np.concatenate(off_parts)
    y = np.concatenate(y_parts).astype(np.float32, copy=False)

    if not (len(on_seq) == len(off_seq) == len(y)):
        raise RuntimeError("column length mismatch after concatenation")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, y=y, on_seq=on_seq, off_seq=off_seq)

    lengths = pd.Series([len(s) for s in off_seq]).value_counts().sort_index()
    print(f"\nwrote {out_path}  rows={n_rows:,}  positives={int(y.sum()):,}")
    print("off_seq length distribution:")
    for length, count in lengths.items():
        print(f"  {length:>2} nt : {count:,}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/cclmoff/09212024_CCLMoff_dataset.csv")
    ap.add_argument("--out", default="data/cclmoff/cclmoff_9bit.npz")
    ap.add_argument("--chunk-size", type=int, default=500_000)
    a = ap.parse_args()
    convert(Path(a.csv), Path(a.out), a.chunk_size)


if __name__ == "__main__":
    main()
