"""
Protocol: [use_rnafm=false, split_mode=sgrna_safe, pos_weight<=50]
Test export: best.pt → test_predictions.csv + export_summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import load_and_split, collate_fn
from model import BiLSTMPool
from metrics import compute_all_metrics
from utils.guardrails import check_eval_procedure, check_model_config


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LSTM local baseline test export")
    p.add_argument("--data_path", required=True)
    p.add_argument("--formal_split_json", required=True)
    p.add_argument("--checkpoint_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--split", default="test", choices=["test", "val", "train"])
    p.add_argument("--split_mode", required=True)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--max_eval_batches", type=int, default=None)
    p.add_argument("--debug_max_rows", type=int, default=None)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else args.device)
    gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0

    # ---- Guardrails ----
    ckpt_path = Path(args.checkpoint_path)
    check_eval_procedure(str(ckpt_path), checkpoint_type="best", require_exists=True)
    check_model_config({
        "use_rnafm": False,
        "split_mode": args.split_mode,
        "pos_weight": None,
    })
    ckpt = torch.load(str(ckpt_path), map_location="cpu")

    # Data
    debug_subset = args.debug_max_rows is not None
    datasets, meta = load_and_split(
        args.data_path, args.formal_split_json,
        max_rows=args.debug_max_rows, allow_debug_subset=debug_subset,
    )
    ds = datasets[args.split]
    print(f"[export] {args.split}: {len(ds)} samples, debug={debug_subset}")

    # Split consistency
    if meta["split_mode"] != args.split_mode:
        raise RuntimeError(
            f"Formal split JSON split_mode={meta['split_mode']!r} "
            f"does not match CLI --split_mode={args.split_mode!r}"
        )

    # Model — config is stored as dict from train.py
    cfg = ckpt.get("config", {})
    if isinstance(cfg, dict):
        hd = cfg.get("hidden_dim", 128)
        nl = cfg.get("num_layers", 2)
        dp = cfg.get("dropout", 0.2)
        pool = cfg.get("pooling", "max")
    else:
        hd, nl, dp, pool = 128, 2, 0.2, "max"

    model = BiLSTMPool(hidden_dim=hd, num_layers=nl, dropout=dp, pooling=pool).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    print(f"[export] model loaded. best_epoch={ckpt.get('epoch','?')}")

    loader = DataLoader(ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_fn)

    all_ids, all_sgrna, all_labels, all_preds = [], [], [], []
    t0 = time.monotonic()
    with torch.no_grad():
        for bi, (x, y, ids, sgrnas) in enumerate(loader):
            if args.max_eval_batches and bi >= args.max_eval_batches:
                break
            probs = model(x.to(device), return_logits=False).squeeze(-1).cpu().tolist()
            all_ids.extend(ids)
            all_sgrna.extend(sgrnas)
            all_labels.extend(y.tolist())
            all_preds.extend(probs)

    elapsed = time.monotonic() - t0
    n = len(all_labels)
    sps = n / elapsed if elapsed > 0 else 0

    # Predictions CSV
    pred_df = pd.DataFrame({
        "id": all_ids, "sgRNA_type": all_sgrna,
        "label": [int(l) for l in all_labels],
        "pred": all_preds, "split": [args.split] * n,
    })
    pred_csv = output_dir / "test_predictions.csv"
    pred_df.to_csv(pred_csv, index=False)
    print(f"[export] wrote {n} predictions → {pred_csv}")

    # Metrics
    metrics_valid = False
    test_metrics = None
    warning = None
    try:
        test_metrics = compute_all_metrics(all_labels, all_preds, split_mode=args.split_mode)
        metrics_valid = test_metrics["auroc"] >= 0.0 and test_metrics["auprc"] >= 0.0
    except ValueError as e:
        if debug_subset:
            warning = str(e)
        else:
            raise

    payload = {
        "generated_at": _utc_now(), "model_id": "local_lstm_baseline",
        "checkpoint_path": str(ckpt_path), "split": args.split, "split_mode": args.split_mode,
        "debug_subset": debug_subset, "n_predictions": n,
        "prediction_csv": str(pred_csv),
        "metrics_valid": metrics_valid, "test_metrics": test_metrics,
        "elapsed_seconds": round(elapsed, 1), "samples_per_second": round(sps, 1),
        "gpu_count": gpu_count,
        "split_sizes": meta["split_sizes"], "split_label_counts": meta["split_label_counts"],
        "warning": warning,
        "metrics_research_valid": metrics_valid and not debug_subset and args.split == "test",
        "status": "completed" if metrics_valid else "completed_debug_no_valid_metrics",
        "source_type": "same_formal_split_local_reimplementation",
        "source_boundary": "LSTM baseline retrained on this project’s formal split; not an official LSTM repository.",
    }
    (output_dir / "export_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    if metrics_valid:
        print(f"  AUROC={test_metrics['auroc']:.4f} AUPRC={test_metrics['auprc']:.4f} "
              f"SES={test_metrics['ses']:.1f} F1={test_metrics['f1']:.4f} MCC={test_metrics['mcc']:.4f}")

    print(f"[export] done. {elapsed:.1f}s, {sps:.0f} samp/s")


if __name__ == "__main__":
    main()
