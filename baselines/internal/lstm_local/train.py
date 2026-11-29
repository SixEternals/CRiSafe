"""
Protocol: [use_rnafm=false, split_mode=sgrna_safe, pos_weight<=50]
Constraints honoured by this file:
- use_rnafm=false is declared explicitly (the LSTM does not use RNA-FM).
- split_mode must be passed explicitly.
- Test evaluation uses the best.pt with the highest validation AUPRC.
- AUROC/AUPRC/SES/F1/MCC are all reported.
- label=1 = observed_positive, label=0 = unobserved_candidate.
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

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import load_and_split, PairDataset, collate_fn
from model import BiLSTMPool
from metrics import compute_all_metrics
from utils.guardrails import check_model_config


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _focal_loss_with_logits(logits: torch.Tensor, labels: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits.squeeze(-1), labels, reduction="none")
    p_t = torch.exp(-bce)
    return ((1 - p_t) ** gamma * bce).mean()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P2a: LSTM local baseline training")
    p.add_argument("--data_path", required=True)
    p.add_argument("--formal_split_json", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name", default="lstm_baseline")
    p.add_argument("--split_mode", required=True, choices=["sgrna_safe", "random", "loo"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--loss_type", default="focal", choices=["focal", "bce"])
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--pos_weight", type=float, default=None)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--pooling", default="max", choices=["max", "mean", "last"])
    p.add_argument("--max_len", type=int, default=23)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--debug_max_rows", type=int, default=None)
    p.add_argument("--max_train_batches", type=int, default=None)
    p.add_argument("--max_eval_batches", type=int, default=None)
    p.add_argument("--use_data_parallel", action="store_true")
    p.add_argument("--precompute_encoding", action="store_true", default=True,
                   help="Pre-encode pairs to tensor (PairDataset). Always on for LSTM.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else args.device)
    gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
    print(f"[train] device={device}, gpus={gpu_count}")

    # ---- Guardrails ----
    pos_weight_val = args.pos_weight
    check_model_config({
        "use_rnafm": False,
        "split_mode": args.split_mode,
        "pos_weight": pos_weight_val,
    })

    # Data
    debug_subset = args.debug_max_rows is not None
    print(f"[train] loading data (debug_max_rows={args.debug_max_rows})...")
    datasets, meta = load_and_split(
        args.data_path, args.formal_split_json,
        max_rows=args.debug_max_rows,
        allow_debug_subset=debug_subset,
    )
    print(f"[train] splits: {meta['split_sizes']}, labels: {meta['split_label_counts']}")

    # Split consistency check
    if meta["split_mode"] != args.split_mode:
        raise RuntimeError(
            f"Formal split JSON split_mode={meta['split_mode']!r} "
            f"does not match CLI --split_mode={args.split_mode!r}"
        )

    # Model
    model = BiLSTMPool(
        feature_dim=10, hidden_dim=args.hidden_dim,
        num_layers=args.num_layers, dropout=args.dropout,
        pooling=args.pooling,
    ).to(device)

    if args.use_data_parallel and gpu_count >= 2:
        model = nn.DataParallel(model)
        print("[train] DataParallel enabled")

    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)
    val_loader = DataLoader(datasets["val"], batch_size=args.eval_batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)

    # Loss & optimizer
    if args.loss_type == "focal":
        loss_fn = lambda logits, labels: _focal_loss_with_logits(logits, labels, args.focal_gamma)
    else:
        pw = torch.tensor([args.pos_weight], device=device) if args.pos_weight else None
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Training loop
    best_val_auprc = -float("inf")
    best_epoch = -1
    best_val_metrics = None
    log_entries = []
    t0 = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        n_train = 0
        for bi, (x, y, *_) in enumerate(train_loader):
            if args.max_train_batches and bi >= args.max_train_batches:
                break
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x, return_logits=True)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
            n_train += len(y)
        train_loss /= max(n_train, 1)

        # Validation
        model.eval()
        val_labels, val_preds = [], []
        with torch.no_grad():
            for bi, (x, y, *_) in enumerate(val_loader):
                if args.max_eval_batches and bi >= args.max_eval_batches:
                    break
                probs = model(x.to(device), return_logits=False).squeeze(-1).cpu()
                val_labels.extend(y.tolist())
                val_preds.extend(probs.tolist())

        try:
            vm = compute_all_metrics(val_labels, val_preds, split_mode=args.split_mode)
            va, vp = vm["auroc"], vm["auprc"]
        except ValueError:
            va, vp = -1.0, -1.0
            vm = {"auroc": -1.0, "auprc": -1.0, "ses": -1.0, "f1": -1.0, "mcc": -1.0,
                  "split_mode": args.split_mode}

        entry = {"epoch": epoch, "train_loss": round(train_loss, 6),
                 "val_auroc": round(va, 6), "val_auprc": round(vp, 6)}
        log_entries.append(entry)
        print(f"  epoch {epoch:3d} | train_loss={train_loss:.4f} | val_auroc={va:.4f} val_auprc={vp:.4f}")

        # Best by val AUPRC
        if vp >= 0.0 and vp > best_val_auprc:
            best_val_auprc = vp
            best_epoch = epoch
            best_val_metrics = vm
            torch.save({
                "model_state_dict": (model.module if isinstance(model, nn.DataParallel) else model).state_dict(),
                "epoch": epoch, "val_metrics": vm, "config": vars(args),
            }, ckpt_dir / "best.pt")
        elif debug_subset and best_epoch == -1 and epoch == 1:
            best_epoch = epoch
            best_val_metrics = vm
            torch.save({
                "model_state_dict": (model.module if isinstance(model, nn.DataParallel) else model).state_dict(),
                "epoch": epoch, "val_metrics": vm, "config": vars(args),
            }, ckpt_dir / "best.pt")

        torch.save({
            "model_state_dict": (model.module if isinstance(model, nn.DataParallel) else model).state_dict(),
            "epoch": epoch, "val_metrics": vm, "config": vars(args),
        }, ckpt_dir / "last.pt")

    total_sec = time.monotonic() - t0

    # Summary
    smoke_fallback = debug_subset and best_val_metrics is not None and best_val_metrics.get("auprc", -1) < 0.0
    payload = {
        "run_name": args.run_name, "generated_at": _utc_now(),
        "model_id": "local_lstm_baseline", "source_type": "same_formal_split_local_reimplementation",
        "use_rnafm": False, "split_mode": args.split_mode, "debug_subset": debug_subset,
        "data_path": args.data_path, "formal_split_json": args.formal_split_json,
        "loss_type": args.loss_type, "focal_gamma": args.focal_gamma,
        "epochs": args.epochs, "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics, "smoke_fallback_best": smoke_fallback,
        "split_sizes": meta["split_sizes"], "split_label_counts": meta["split_label_counts"],
        "train_seconds": round(total_sec, 1),
        "gpu_count": gpu_count, "data_parallel": args.use_data_parallel and gpu_count >= 2,
        "status": "completed_smoke_no_valid_val_metrics" if smoke_fallback else "completed",
    }
    (output_dir / "training_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    pd.DataFrame(log_entries).to_csv(output_dir / "training_log.csv", index=False)

    print(f"\n[train] done. best_epoch={best_epoch}, total_time={total_sec:.0f}s")
    print(f"[train] outputs → {output_dir}")


if __name__ == "__main__":
    main()
