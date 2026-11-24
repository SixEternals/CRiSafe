#!/usr/bin/env python3
"""Paired guide-clustered bootstrap across the reported comparison axes.

Reproduces the axis-by-axis paired comparison behind Table S10 (Supplementary
Note S9): the 72 test guides are resampled with replacement, both models are
scored on the same resampled guides in every replicate, and each axis is
reported as Δ = CRISafe − control with percentile 95% CIs (2.5/97.5). Every
replicate keeps all candidate rows of a selected guide; a guide is never split.
Guides without positives would be dropped from the per-guide axes (the formal
test cohort has none).

Reads two per-site prediction tables with the schema of the training export
(`sample_index`, `sgRNA_type`, `label`, `probability`); the shipped files in
`predictions/` are the ones behind the table. No model, no training.

Axes (13): macro Recall@10/50/100/200/500, AUROC, AUPRC, Brier score,
per-guide mean AP, MCC/precision/recall/F1 at the 0.5 threshold.

Usage:
    python evaluation/guide_clustered_bootstrap.py \
        --crisafe predictions/crisafe_test_predictions.csv.gz \
        --control predictions/pm_cnn_test_predictions.csv.gz

Defaults: 1,000 replicates, seed 20261123, threshold 0.5, ks 10,50,100,200,500.
Writes <out>_summary.csv (the Table S10 table) and <out>_replicates.csv.
"""
from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score,
                             matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)

REQUIRED = ("sample_index", "sgRNA_type", "label", "probability")


def read_predictions(path: str, score_col: str) -> pd.DataFrame:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        df = pd.read_csv(f)
    missing = [c for c in ("sample_index", "sgRNA_type", "label", score_col)
               if c not in df.columns]
    if missing:
        raise SystemExit(f"{path}: missing column(s) {missing}")
    return df.sort_values("sample_index").reset_index(drop=True)


def brier(scores: np.ndarray, labels: np.ndarray) -> float:
    d = scores - labels.astype(np.float64)
    return float(np.mean(d * d))


def threshold_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (scores >= threshold).astype(int)
    return {
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, pred)),
    }


def direction_label(delta: float, lo: float, hi: float, lower_better: bool) -> str:
    """Name the side whose interval excludes zero ('indistinguishable' if it includes zero)."""
    if lo <= 0.0 <= hi:
        return "indistinguishable"
    favours_crisafe = delta < 0.0 if lower_better else delta > 0.0
    return "CRISafe" if favours_crisafe else "control"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--crisafe", required=True, help="per-site prediction table of CRISafe")
    ap.add_argument("--control", required=True, help="per-site prediction table of the control model")
    ap.add_argument("--guide-col", default="sgRNA_type")
    ap.add_argument("--score-col", default="probability")
    ap.add_argument("--ks", default="10,50,100,200,500")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--replicates", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--out", default="guide_clustered_bootstrap",
                    help="Base name for <out>_summary.csv and <out>_replicates.csv")
    a = ap.parse_args()
    ks = [int(x) for x in a.ks.split(",")]

    df_a = read_predictions(a.crisafe, a.score_col)
    df_b = read_predictions(a.control, a.score_col)
    if len(df_a) != len(df_b):
        raise SystemExit(f"row count mismatch: {len(df_a)} vs {len(df_b)}")
    if not (df_a["sample_index"].to_numpy() == df_b["sample_index"].to_numpy()).all():
        raise SystemExit("sample_index sequences differ between the two tables")
    if not (df_a["label"].to_numpy() == df_b["label"].to_numpy()).all():
        raise SystemExit("label columns differ between the two tables")

    y = df_a["label"].to_numpy().astype(np.int64)
    s_a = df_a[a.score_col].to_numpy().astype(np.float64)
    s_b = df_b[a.score_col].to_numpy().astype(np.float64)

    gcol = df_a[a.guide_col].astype(str)
    codes, uniq = pd.factorize(gcol, sort=True)
    idx_by_guide = {g: np.flatnonzero(codes == i) for i, g in enumerate(uniq)}
    gu = [g for g in uniq if int(y[idx_by_guide[g]].sum()) > 0]
    dropped = len(uniq) - len(gu)
    print(f"rows={len(y):,}  positives={int(y.sum()):,}  guides={len(uniq)}"
          + (f"  (dropped {dropped} guide(s) without positives)" if dropped else ""))

    # ---- per-guide memoized statistics (same rows whenever a guide is drawn) ----
    ap_a = np.empty(len(uniq)); ap_b = np.empty(len(uniq))
    rec_a = {k: np.empty(len(uniq)) for k in ks}
    rec_b = {k: np.empty(len(uniq)) for k in ks}
    for i, g in enumerate(uniq):
        rows = idx_by_guide[g]
        gy = y[rows]
        sa, sb = s_a[rows], s_b[rows]
        ap_a[i] = average_precision_score(gy, sa)
        ap_b[i] = average_precision_score(gy, sb)
        npos = float(int(gy.sum()))
        for k in ks:
            order_a = np.argsort(-sa, kind="mergesort")[: min(k, len(rows))]
            order_b = np.argsort(-sb, kind="mergesort")[: min(k, len(rows))]
            rec_a[k][i] = int(gy[order_a].sum()) / npos
            rec_b[k][i] = int(gy[order_b].sum()) / npos

    # ---- bootstrap ----
    rng = np.random.default_rng(a.seed)
    G = len(gu)
    guide_pos = {g: idx_by_guide[g] for g in gu}
    guide_arr = [guide_pos[g] for g in gu]
    pos_index = {g: i for i, g in enumerate(uniq)}
    gu_codes = np.array([pos_index[g] for g in gu])
    ap_a_g = ap_a[gu_codes]; ap_b_g = ap_b[gu_codes]
    rec_a_g = {k: rec_a[k][gu_codes] for k in ks}
    rec_b_g = {k: rec_b[k][gu_codes] for k in ks}

    axes: list[tuple[str, bool]] = [(f"Macro recall@{k}", False) for k in ks]
    axes += [("AUROC", False), ("AUPRC", False), ("Brier score (lower is better)", True),
             ("Per-guide mean AP", False), (f"MCC at {a.threshold}", False),
             (f"Precision at {a.threshold}", False), (f"Recall at {a.threshold}", False),
             (f"F1 at {a.threshold}", False)]

    key_of = {"MCC": "mcc", "Precision": "precision", "Recall": "recall", "F1": "f1"}
    tm_a = threshold_metrics(s_a, y, a.threshold)
    tm_b = threshold_metrics(s_b, y, a.threshold)
    point = {}
    for k in ks:
        point[f"Macro recall@{k}"] = (float(rec_a_g[k].mean()), float(rec_b_g[k].mean()))
    point["AUROC"] = (float(roc_auc_score(y, s_a)), float(roc_auc_score(y, s_b)))
    point["AUPRC"] = (float(average_precision_score(y, s_a)), float(average_precision_score(y, s_b)))
    point["Brier score (lower is better)"] = (brier(s_a, y), brier(s_b, y))
    point["Per-guide mean AP"] = (float(ap_a_g.mean()), float(ap_b_g.mean()))
    for short, kk in key_of.items():
        point[f"{short} at {a.threshold}"] = (tm_a[kk], tm_b[kk])

    delta_cols = {name: np.empty(a.replicates) for name, _ in axes}

    for b in range(a.replicates):
        pick = rng.integers(0, G, G)
        idx = np.concatenate([guide_arr[i] for i in pick])
        y_r = y[idx]
        sa_r = s_a[idx]
        sb_r = s_b[idx]
        for name, _ in axes:
            if name.startswith("Macro recall@"):
                k = int(name.split("@")[1])
                d = rec_a_g[k][pick].mean() - rec_b_g[k][pick].mean()
            elif name == "AUROC":
                d = roc_auc_score(y_r, sa_r) - roc_auc_score(y_r, sb_r)
            elif name == "AUPRC":
                d = average_precision_score(y_r, sa_r) - average_precision_score(y_r, sb_r)
            elif name.startswith("Brier"):
                d = brier(sa_r, y_r) - brier(sb_r, y_r)
            elif name == "Per-guide mean AP":
                d = ap_a_g[pick].mean() - ap_b_g[pick].mean()
            else:
                kk = key_of[name.split(" at ")[0]]
                d = threshold_metrics(sa_r, y_r, a.threshold)[kk] - threshold_metrics(sb_r, y_r, a.threshold)[kk]
            delta_cols[name][b] = d
        if (b + 1) % 100 == 0:
            print(f"  replicate {b + 1}/{a.replicates}", flush=True)

    # ---- summary ----
    rows = []
    for name, lower_better in axes:
        pa, pb = point[name]
        d = delta_cols[name]
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({
            "metric": name,
            "crisafe": pa,
            "control": pb,
            "delta": pa - pb,
            "ci_low": lo,
            "ci_high": hi,
            "direction": direction_label(pa - pb, lo, hi, lower_better),
        })
    summary = pd.DataFrame(rows)

    out_summary = Path(f"{a.out}_summary.csv")
    out_reps = Path(f"{a.out}_replicates.csv")
    summary.to_csv(out_summary, index=False)
    rep_df = pd.DataFrame({"replicate": np.arange(1, a.replicates + 1)})
    for name, _ in axes:
        rep_df[f"delta_{name.lower().replace(' ', '_').replace('(', '').replace(')', '')}"] = delta_cols[name]
    rep_df.to_csv(out_reps, index=False)

    print(f"\nPaired guide-cluster bootstrap: {a.replicates} replicates, seed {a.seed}, "
          f"unit = guide ({G} clusters), Δ = CRISafe − control")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print(f"\nwritten {out_summary} and {out_reps}")


if __name__ == "__main__":
    main()