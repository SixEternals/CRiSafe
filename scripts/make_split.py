#!/usr/bin/env python3
"""Rebuild the formal grouped split and check it against the shipped file.

The split logic is not re-implemented here: the function `make_split` is loaded
from `scripts/train_bl5.py`, so the file produced by this script is by
construction the split the training script uses.

Usage:
    # rebuild and compare with the shipped file
    python scripts/make_split.py --check

    # write a fresh copy
    python scripts/make_split.py --out /tmp/split_seed42.json --seed 42
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ROOT / "splits" / "formal_split_bl5_seed42.json"


def load_make_split():
    spec = importlib.util.spec_from_file_location(
        "_train_bl5", ROOT / "scripts" / "train_bl5.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_split


def build(csv_path: Path, group_column: str, seed: int) -> dict:
    frame = pd.read_csv(csv_path, usecols=[group_column, "label"])
    groups = frame[group_column].to_numpy()
    labels = frame["label"].to_numpy(dtype=np.float32)

    split = load_make_split()(labels, seed, groups)

    def describe(name: str) -> dict:
        idx = split[name]
        g = groups[idx]
        n_pos = int(labels[idx].sum())
        uniq = sorted({str(x) for x in g})
        return {
            "samples": int(len(idx)),
            "observed_positive": n_pos,
            "unobserved_candidate": int(len(idx) - n_pos),
            "positive_ratio": float(n_pos / len(idx)) if len(idx) else 0.0,
            "sgRNA_type_count": len(uniq),
            "sgRNA_types": uniq,
        }

    names = ("train", "val", "test")
    sets = {n: set(describe(n)["sgRNA_types"]) for n in names}
    return {
        "version": f"formal_split_bl5_seed{seed}",
        "seed": seed,
        "split_mode": "sgrna_safe",
        "split_logic": (
            "BL5 make_split: np.unique(group_labels), rng.shuffle(seed), "
            "cumulative group counts at 70%/85%"
        ),
        "fractions": {"train": 0.7, "val": 0.15, "test": 0.15},
        "data": {
            "cclmoff_csv": str(csv_path),
            "npz_path": "data/cclmoff/cclmoff_9bit.npz",
            "group_column": group_column,
            "rows": int(len(labels)),
            "unique_groups": int(len(set(groups.astype(str)))),
            "label_source": "CSV label column",
        },
        "splits": {n: describe(n) for n in names},
        "leakage_check": {
            "train_val_overlap": sorted(sets["train"] & sets["val"]),
            "train_test_overlap": sorted(sets["train"] & sets["test"]),
            "val_test_overlap": sorted(sets["val"] & sets["test"]),
        },
    }


def compare(built: dict, shipped: dict) -> list:
    problems = []
    for name in ("train", "val", "test"):
        a, b = built["splits"][name], shipped["splits"][name]
        for key in ("samples", "observed_positive", "sgRNA_type_count"):
            if a[key] != b[key]:
                problems.append(f"{name}.{key}: rebuilt {a[key]} != shipped {b[key]}")
        if sorted(a["sgRNA_types"]) != sorted(b["sgRNA_types"]):
            only_a = set(a["sgRNA_types"]) - set(b["sgRNA_types"])
            only_b = set(b["sgRNA_types"]) - set(a["sgRNA_types"])
            problems.append(
                f"{name}: group sets differ "
                f"({len(only_a)} only in rebuilt, {len(only_b)} only in shipped)"
            )
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--csv", default=str(ROOT / "data" / "cclmoff" / "09212024_CCLMoff_dataset.csv")
    )
    ap.add_argument("--group-column", default="sgRNA_type")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    built = build(Path(a.csv), a.group_column, a.seed)
    for name in ("train", "val", "test"):
        d = built["splits"][name]
        print(
            f"{name:<5} sites={d['samples']:>9,}  "
            f"positives={d['observed_positive']:>6,}  "
            f"guides={d['sgRNA_type_count']:>3}"
        )

    if a.check:
        if not SHIPPED.exists():
            raise SystemExit(f"shipped split not found: {SHIPPED}")
        problems = compare(built, json.loads(SHIPPED.read_text(encoding="utf-8")))
        if problems:
            print("\nMISMATCH")
            for p in problems:
                print("  -", p)
            raise SystemExit(1)
        print("\nOK: rebuilt split is identical to", SHIPPED.relative_to(ROOT))

    if a.out:
        Path(a.out).write_text(json.dumps(built, indent=2), encoding="utf-8")
        print("written", a.out)


if __name__ == "__main__":
    main()
