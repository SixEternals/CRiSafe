#!/usr/bin/env python3
"""Recompute the numbers reported in the paper from the published predictions.

No model, no GPU, no checkpoint: this recomputes AUROC/AUPRC and top-k recall
from the two per-site prediction tables in `predictions/`, and prints them next
to the values printed in the manuscript.

Usage:
    python scripts/verify_reported_numbers.py
    python scripts/verify_reported_numbers.py --crisafe <csv[.gz]> --control <csv[.gz]>

Exit code is 0 when every reported number is reproduced to within --tol.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]

REPORTED = {
    "crisafe": {
        "auroc": 0.9842,
        "auprc": 0.5313,
        "macro@10": 0.412,
        "macro@100": 0.781,
        "macro@500": 0.954,
    },
    "control": {
        "auroc": 0.9837,
        "auprc": 0.5413,
        "macro@10": None,
        "macro@100": None,
        "macro@500": None,
    },
}


def load_recall_at_k():
    path = ROOT / "evaluation" / "topk_recalculation.py"
    spec = importlib.util.spec_from_file_location("_topk", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.recall_at_k


def describe(path: Path) -> dict:
    frame = pd.read_csv(path)
    for col in ("label", "probability", "sgRNA_type"):
        if col not in frame.columns:
            raise SystemExit(f"{path}: missing column {col!r}")
    y = frame["label"].to_numpy()
    p = frame["probability"].to_numpy()
    out = {
        "n_sites": int(len(frame)),
        "n_positives": int(y.sum()),
        "n_guides": int(frame["sgRNA_type"].nunique()),
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
    }
    topk = load_recall_at_k()(frame, "sgRNA_type", "probability", [10, 100, 500])
    for _, row in topk.iterrows():
        k = int(row["k"])
        out[f"macro@{k}"] = float(row["macro_recall"])
        out[f"micro@{k}"] = float(row["micro_recall"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--crisafe",
        default=str(ROOT / "predictions" / "crisafe_test_predictions.csv.gz"),
    )
    ap.add_argument(
        "--control",
        default=str(ROOT / "predictions" / "pm_cnn_test_predictions.csv.gz"),
    )
    ap.add_argument("--tol", type=float, default=5e-4)
    a = ap.parse_args()

    results = {
        "crisafe": describe(Path(a.crisafe)),
        "control": describe(Path(a.control)),
    }

    for name, res in results.items():
        print(
            f"\n== {name}: {res['n_sites']:,} sites, "
            f"{res['n_positives']:,} positives, {res['n_guides']} guides"
        )
        for key, expected in REPORTED[name].items():
            got = res[key]
            if expected is None:
                print(f"  {key:<10} {got:.6f}")
                continue
            delta = got - expected
            flag = "ok" if abs(delta) <= a.tol else "MISMATCH"
            print(
                f"  {key:<10} recomputed {got:.6f}   reported {expected:.6f}   "
                f"delta {delta:+.6f}   {flag}"
            )

    failures = []
    for name, res in results.items():
        for key, expected in REPORTED[name].items():
            if expected is not None and abs(res[key] - expected) > a.tol:
                failures.append(f"{name}.{key}")
    if failures:
        raise SystemExit("\nNOT REPRODUCED: " + ", ".join(failures))
    print("\nAll reported numbers reproduced within tolerance.")


if __name__ == "__main__":
    main()
