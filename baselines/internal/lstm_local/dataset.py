"""
Protocol: [use_rnafm=false, split_mode=sgrna_safe, pos_weight<=50]
Data loading with formal_split_bl5_seed42.json support.
encoding is done in collate_fn for DataLoader parallelism.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

REQUIRED_COLUMNS = ["sgRNA_seq", "off_seq", "label", "sgRNA_type", "id"]

# Character → index: A=0, C=1, G=2, T/U=3, others=4 (sentinel 0-vec)
_BASE_IDX = {c: i for i, c in enumerate("ACGT")}  # A=0,C=1,G=2,T=3

def _str_to_indices(seq: str, max_len: int = 23) -> np.ndarray:
    """Convert a sequence string to integer indices [0, max_len)."""
    s = str(seq).upper().replace("_", "-")
    n = min(len(s), max_len)
    arr = np.full(max_len, 4, dtype=np.int64)  # 4 = unknown
    for i in range(n):
        arr[i] = _BASE_IDX.get(s[i], 4)
    return arr


def collate_fn(batch: list[tuple]) -> tuple[torch.Tensor, torch.Tensor, list, list]:
    """Vectorized batch encoding: strings → (batch, max_len, 10) tensor."""
    max_len = 23
    n = len(batch)
    features = np.zeros((n, max_len, 10), dtype=np.float32)

    sgrna_indices = np.full((n, max_len), 4, dtype=np.int64)
    off_indices = np.full((n, max_len), 4, dtype=np.int64)

    labels = np.zeros(n, dtype=np.float32)
    ids_out = []
    sgrnas_out = []

    for i, (sgrna_seq, off_seq, label, sid, stype) in enumerate(batch):
        labels[i] = float(label)
        ids_out.append(str(sid) if sid is not None and str(sid) != "nan" else f"row_{i}")
        sgrnas_out.append(str(stype))
        si = _str_to_indices(sgrna_seq, max_len)
        oi = _str_to_indices(off_seq, max_len)
        sgrna_indices[i] = si
        off_indices[i] = oi

    # One-hot encoding via scatter: features[i, p, 0:4] = sgRNA base
    for d in range(4):
        features[:, :, d] = (sgrna_indices == d).astype(np.float32)
        features[:, :, 4 + d] = (off_indices == d).astype(np.float32)

    # Feature 8: match flag
    features[:, :, 8] = (sgrna_indices == off_indices).astype(np.float32)

    # Feature 9: normalized position
    features[:, :, 9] = np.arange(1, max_len + 1, dtype=np.float32) / float(max_len)

    return (
        torch.from_numpy(features),
        torch.from_numpy(labels),
        ids_out,
        sgrnas_out,
    )


class PairDataset(Dataset):
    """Stores strings only; encoding is done in collate_fn."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe.reset_index(drop=True)
        self.sgrna_col = self.df["sgRNA_seq"].astype(str).values
        self.off_col = self.df["off_seq"].astype(str).values
        self.label_col = self.df["label"].astype(np.int64).values
        self.id_col = self.df["id"].values
        self.sgtype_col = self.df["sgRNA_type"].astype(str).values

    def __getitem__(self, index: int) -> tuple:
        return (
            self.sgrna_col[index],
            self.off_col[index],
            self.label_col[index],
            self.id_col[index],
            self.sgtype_col[index],
        )

    def __len__(self) -> int:
        return len(self.df)

    def label_counts(self) -> dict[str, int]:
        c = self.df["label"].value_counts().to_dict()
        return {
            "observed_positive": int(c.get(1, 0)),
            "unobserved_candidate": int(c.get(0, 0)),
        }


def load_and_split(
    csv_path: str | Path,
    formal_split_json: str | Path,
    max_rows: int | None = None,
    allow_debug_subset: bool = False,
) -> tuple[dict[str, PairDataset], dict[str, Any]]:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path, nrows=max_rows)
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            raise KeyError(f"Missing column: {col}")

    with open(formal_split_json) as f:
        formal = json.load(f)

    split_mode = formal.get("split_mode")
    if not split_mode or split_mode not in {"sgrna_safe", "random", "loo"}:
        raise KeyError(f"formal_split_json missing valid split_mode; got {split_mode!r}")

    json_splits = formal.get("splits", {})
    assigned: dict[str, set[str]] = {}
    for name in ["train", "val", "test"]:
        assigned[name] = set(json_splits[name]["sgRNA_types"])

    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        if assigned[a] & assigned[b]:
            raise ValueError(f"sgRNA_type leakage: {a} ∩ {b}")

    datasets: dict[str, PairDataset] = {}
    label_counts: dict[str, dict[str, int]] = {}
    for name in ["train", "val", "test"]:
        sdf = df[df["sgRNA_type"].isin(assigned[name])].copy()
        datasets[name] = PairDataset(sdf)
        c = sdf["label"].value_counts().to_dict()
        label_counts[name] = {
            "observed_positive": int(c.get(1, 0)),
            "unobserved_candidate": int(c.get(0, 0)),
        }

    debug_subset = max_rows is not None and len(df) < formal.get("data", {}).get("rows", float("inf"))
    if debug_subset and not allow_debug_subset:
        raise RuntimeError("Debug subset detected; use allow_debug_subset=True for smoke.")

    meta = {
        "split_mode": split_mode,
        "split_sizes": {k: len(v) for k, v in datasets.items()},
        "split_label_counts": label_counts,
        "debug_subset": debug_subset,
    }
    return datasets, meta
