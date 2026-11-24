#!/usr/bin/env python3
"""Export DeepCRISPR-v1 test predictions from best.pt checkpoint.
Data is precomputed, in same order as test_labels sorted by sample_index (verified 100% label match).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import DeepCRISPRModel
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score


def ses(auc: float, apr: float) -> float:
    return auc * apr / 0.60 * 100.0


def main():
    ap = argparse.ArgumentParser(description="DeepCRISPR-v1 test export")
    ap.add_argument("--checkpoint", default="results/external_baselines/deepcrispr_current_formal_v1/full/checkpoints/best.pt")
    ap.add_argument("--precomputed_dir", default="results/external_baselines/deepcrispr_current_formal_v1/precomputed")
    ap.add_argument("--test_labels", default="results/topk_analysis/test_labels.csv")
    ap.add_argument("--output_dir", default="results/external_baselines/deepcrispr_current_formal_v1/full")
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load precomputed test data ──
    precomp = Path(args.precomputed_dir)
    Xsg = np.load(precomp / "Xsg_test.npy", mmap_mode='r')
    Xot = np.load(precomp / "Xot_test.npy", mmap_mode='r')
    y_test = np.load(precomp / "y_test.npy")
    n = len(y_test)
    print(f"Test samples: {n:,}")

    # ── Load test labels (for sample_index + sgRNA_type mapping) ──
    labels_df = pd.read_csv(args.test_labels)
    labels_sorted = labels_df.sort_values("sample_index").reset_index(drop=True)

    # Verify label alignment (should be 100%)
    align_match = (y_test == labels_sorted["label"].values).sum()
    print(f"Label alignment: {align_match}/{n} = {align_match/n*100:.2f}%")
    assert align_match == n, f"Label mismatch: {align_match}/{n}"

    # ── Load model ──
    ckpt_path = Path(args.checkpoint)
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = DeepCRISPRModel().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params:,}")
    print(f"Checkpoint epoch: {ckpt.get('epoch', '?')}, val_auprc={ckpt.get('val_auprc', '?')}")

    # ── Inference ──
    bs = args.batch_size
    all_probs = []
    t0 = time.time()

    with torch.no_grad():
        for start in range(0, n, bs):
            end = min(start + bs, n)
            xs = torch.from_numpy(Xsg[start:end].copy()).float().to(device)
            xo = torch.from_numpy(Xot[start:end].copy()).float().to(device)
            logits = model(xs, xo)
            probs = torch.softmax(logits, dim=1)[:, 1]
            all_probs.append(probs.cpu().numpy())

    probs = np.concatenate(all_probs)
    elapsed = time.time() - t0
    print(f"Inference done in {elapsed:.1f}s ({n/elapsed:.0f} samples/s)")

    # ── Build output ──
    df_out = pd.DataFrame({
        "id": labels_sorted["sample_index"].values,
        "sgRNA_type": labels_sorted["sgRNA_type"].values,
        "label": y_test.astype(int),
        "pred": probs.astype(np.float32),
    })

    # ── Metrics ──
    pr = probs
    lb = y_test.astype(int)
    n_pos = int(lb.sum())
    auroc = float(roc_auc_score(lb, pr))
    auprc = float(average_precision_score(lb, pr))
    f1 = float(f1_score(lb, (pr >= 0.5).astype(int)))
    mcc = float(matthews_corrcoef(lb, (pr >= 0.5).astype(int)))
    s = ses(auroc, auprc)

    metrics = {
        "n_predictions": n, "observed_positive": n_pos,
        "unobserved_candidate": n - n_pos,
        "positive_rate": float(n_pos / n),
        "auroc": auroc, "auprc": auprc, "ses": s,
        "f1": f1, "mcc": mcc,
        "metrics_research_valid": bool(n == 954326 and n_pos == 3057),
    }
    print(json.dumps(metrics, indent=2))

    # ── Save ──
    pred_path = output_dir / "test_predictions.csv"
    df_out.to_csv(pred_path, index=False)
    size_mb = pred_path.stat().st_size / 1024 / 1024
    print(f"Saved: {pred_path} ({size_mb:.1f} MB, {len(df_out):,} rows)")

    export_path = output_dir / "export_summary.json"
    export_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved: {export_path}")

    # ── Verify per-sgRNA positive count ──
    pred_pos = df_out[df_out["label"] == 1].groupby("sgRNA_type").size()
    test_pos = labels_df[labels_df["label"] == 1].groupby("sgRNA_type").size()
    common = set(pred_pos.index) & set(test_pos.index)
    mismatches = sum(1 for s in common if pred_pos[s] != test_pos[s])
    print(f"Per-sgRNA positive count: {len(common)-mismatches}/{len(common)} match"
          + (f" (⚠️ {mismatches} mismatches)" if mismatches else " ✅"))


if __name__ == "__main__":
    main()
