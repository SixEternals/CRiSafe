"""
Train the CCLMoff reference model (RNA-FM backbone + MLP head) on the formal split.

Protocol: [use_rnafm=true, freeze_rnafm=explicit, split_mode=sgrna_safe,
           pos_weight<=50]
- freeze_rnafm is passed explicitly to ProtRNA.
- split_mode is passed explicitly on the CLI and enforced both by the data
  split and by compute_metrics.
- Raw sequence strings never enter the model directly; the collate function
  tokenizes through utils.rnafm.tokenize_rnafm_sequences using the model's
  alphabet (which handles the <sep> pair marker as one logical token).
- best.pt is selected on validation AUPRC; test evaluation is done from
  best.pt only, by export_predictions.py.
- AUROC and AUPRC are reported together.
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

# -- Ensure repo root is on sys.path for utils imports --
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataloader import (
    CCLMoffFrameDataset,
    load_cclmoff_dataframe,
    make_balanced_sampler,
    split_by_formal_json,
)
from evaluate import compute_metrics
from my_model import ProtRNA
from token_dataset import PrecomputedTokenDataset
from utils.guardrails import check_model_config
from utils.rnafm import tokenize_rnafm_sequences

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _to_float_or_none(value: str | None) -> float | None:
    """Parse CLI pos_weight: 'none' → None, else float."""
    if value is None or value.lower() == "none":
        return None
    return float(value)


# ---------------------------------------------------------------------------
# Collate
# ---------------------------------------------------------------------------

def _make_collate_fn(alphabet: Any):
    """Return a collate_fn that tokenizes CCLMoff sequences via the alphabet.

    Uses ``utils.rnafm.tokenize_rnafm_sequences`` instead of the raw
    ``alphabet.get_batch_converter()`` because the latter would split the
    ``<sep>`` marker into 5 individual ``<unk>`` tokens, losing the pair
    boundary.  ``tokenize_rnafm_sequences`` treats ``<sep>`` as a single
    logical token and maps it to a single ``<unk>`` (idx=3), consistent
    with the repository's RNA-FM pair tokenization.
    """
    def collate_fn(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
        seqs = [item["seq"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
        tokens = tokenize_rnafm_sequences(alphabet, seqs)
        return tokens, labels
    return collate_fn


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def _make_loss_fn(loss_type: str, focal_gamma: float, pos_weight: float | None):
    """Build a loss function from CLI args.

    Returns a callable ``(logits, labels) -> scalar loss``.
    """
    if loss_type == "focal":
        if pos_weight is not None:
            print(f"[train] WARNING: focal loss selected; "
                  f"pos_weight={pos_weight} is ignored (focal handles imbalance internally).")

        def focal_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            bce = nn.functional.binary_cross_entropy_with_logits(
                logits.squeeze(-1), labels, reduction="none"
            )
            p_t = torch.exp(-bce)
            return ((1 - p_t) ** focal_gamma * bce).mean()

        return focal_loss

    # BCE
    weight = None
    if pos_weight is not None:
        weight = torch.tensor([pos_weight])
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=weight)

    def bce_fn(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return bce_loss(logits.squeeze(-1), labels)

    return bce_fn


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

def _build_optimizer(
    model: nn.Module,
    head_lr: float,
    rnafm_lr: float | None,
) -> torch.optim.Optimizer:
    """Build Adam optimizer with separate param groups for RNA-FM vs head.

    Only parameters with ``requires_grad=True`` are passed to the optimizer,
    so accidentally frozen parameters never receive gradient updates.
    Accepts DataParallel-wrapped models (unwraps internally).
    """
    base = model.module if isinstance(model, nn.DataParallel) else model

    if base.freeze_rnafm:
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError(
                "No trainable parameters found in frozen mode — "
                "check model.freeze_rnafm and weight initialization."
            )
        return torch.optim.Adam(trainable_params, lr=head_lr)

    # Fine-tune: separate LRs for RNA-FM backbone vs MLP head
    rnafm_params = [p for p in base.rna_model.parameters() if p.requires_grad]
    rnafm_param_ids = {id(p) for p in rnafm_params}
    head_params = [
        p for p in model.parameters()
        if id(p) not in rnafm_param_ids and p.requires_grad
    ]

    return torch.optim.Adam([
        {"params": rnafm_params, "lr": rnafm_lr or head_lr},
        {"params": head_params, "lr": head_lr},
    ])


# ---------------------------------------------------------------------------
# Training / evaluation loops
# ---------------------------------------------------------------------------

def _run_batches(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: Any,
    optimizer: torch.optim.Optimizer | None,
    max_batches: int | None,
    training: bool,
    scaler: torch.cuda.amp.GradScaler | None = None,
) -> float:
    """Run passes over *loader*, return average loss.

    When *training* is True, backprop + optimizer step.  When False (eval),
    gradients are disabled and optimizer is ignored.
    If *scaler* is provided, uses AMP autocast + gradient scaling.
    """
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    n_batches = 0

    use_amp = scaler is not None and training

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_idx, (tokens, labels) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            tokens = tokens.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if use_amp:
                with torch.cuda.amp.autocast():
                    logits = model(tokens, return_logits=True)
                    loss = loss_fn(logits, labels)
            else:
                logits = model(tokens, return_logits=True)
                loss = loss_fn(logits, labels)

            if training:
                optimizer.zero_grad()
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item()
            n_batches += 1

    if n_batches == 0:
        return 0.0
    return total_loss / n_batches


def _eval_on_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    split_mode: str,
    max_batches: int | None,
) -> dict[str, Any]:
    """Run inference on a split and return scalar metrics via compute_metrics."""
    model.eval()
    all_labels: list[int] = []
    all_preds: list[float] = []

    with torch.no_grad():
        for batch_idx, (tokens, labels) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            tokens = tokens.to(device, non_blocking=True)
            probs = model(tokens, return_logits=False).squeeze(-1)
            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(probs.cpu().tolist())

    if len(all_labels) == 0:
        raise RuntimeError("eval split is empty — check split assignment and data loading.")

    try:
        return compute_metrics(all_labels, all_preds, split_mode=split_mode)
    except ValueError as exc:
        # Single-class val split in tiny smoke runs: return sentinel metrics
        # so the training loop can continue.  These are NOT valid research
        # metrics and are marked as such.
        unique = set(all_labels)
        if "only one label class" not in str(exc):
            raise
        return {
            "n_samples": len(all_labels),
            "observed_positive": int(sum(1 for l in all_labels if l == 1)),
            "unobserved_candidate": int(sum(1 for l in all_labels if l == 0)),
            "positive_rate": float(np.mean(all_labels)),
            "auroc": -1.0,   # sentinel: single-class, not computable
            "auprc": -1.0,
            "accuracy": -1.0,
            "precision": -1.0,
            "recall": -1.0,
            "f1": -1.0,
            "ses": -1.0,
            "split_mode": split_mode,
            "threshold": 0.5,
            "ses_anchor": 0.60,
            "AUC": -1.0,
            "AUROC": -1.0,
            "AUPRC": -1.0,
            "SES": -1.0,
            "Accuracy": -1.0,
            "Precision": -1.0,
            "Recall": -1.0,
            "F1": -1.0,
            "SES_anchor": 0.60,
            "_warning": f"single-class val split (labels={sorted(unique)}), "
                        f"metrics are sentinel -1.  Use more val data for real metrics.",
        }


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    val_metrics: dict[str, Any] | None,
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unwrap DataParallel so state_dict keys don't have "module." prefix
    base_model = model.module if isinstance(model, nn.DataParallel) else model
    checkpoint: dict[str, Any] = {
        "model_state_dict": base_model.state_dict(),
        "epoch": epoch,
        "config": config,
    }
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    if val_metrics is not None:
        checkpoint["val_metrics"] = {k: v for k, v in val_metrics.items()
                                      if isinstance(v, (int, float, str, bool))}
    torch.save(checkpoint, str(path))


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _write_summary(
    output_dir: Path,
    *,
    args: argparse.Namespace,
    split_meta: dict[str, Any],
    best_epoch: int,
    best_val_metrics: dict[str, Any] | None,
    smoke_fallback_best: bool | None,
    log_entries: list[dict[str, Any]],
    status: str,
    debug_subset: bool,
    train_seconds: float,
    dp_effective: bool = False,
    gpu_count: int = 0,
) -> None:
    # Extract raw (non-rounded) best metrics from saved val_metrics
    best_auprc_raw = None
    best_auroc_raw = None
    metric_valid = False
    if best_val_metrics is not None:
        best_auprc_raw = best_val_metrics.get("auprc")
        best_auroc_raw = best_val_metrics.get("auroc")
        metric_valid = (
            best_auprc_raw is not None
            and best_auroc_raw is not None
            and best_auprc_raw >= 0.0
        )

    payload: dict[str, Any] = {
        "run_name": args.run_name,
        "generated_at": _utc_now(),
        "use_rnafm": True,
        "freeze_rnafm": args.freeze_rnafm == "true",
        "split_mode": args.split_mode,
        "data_parallel": dp_effective,
        "gpu_count": gpu_count,
        "debug_subset": debug_subset,
        "smoke_fallback_best": smoke_fallback_best,
        "metric_valid_for_best": metric_valid,
        "data_path": args.data_path,
        "formal_split_json": args.formal_split_json,
        "loss_type": args.loss_type,
        "focal_gamma": args.focal_gamma if args.loss_type == "focal" else None,
        "pos_weight": _to_float_or_none(args.pos_weight),
        "epochs": args.epochs,
        "best_epoch": best_epoch if best_epoch > 0 else None,
        "best_val_auprc": best_auprc_raw if metric_valid else None,
        "best_val_auroc": best_auroc_raw if metric_valid else None,
        "best_val_metrics": best_val_metrics,
        "split_sizes": split_meta.get("split_sizes", {}),
        "split_label_counts": split_meta.get("split_label_counts", {}),
        "train_seconds": round(train_seconds, 1),
        "output_dir": str(output_dir),
        "checkpoint_best": str(output_dir / "checkpoints" / "best.pt"),
        "checkpoint_last": str(output_dir / "checkpoints" / "last.pt"),
        "training_log": str(output_dir / "training_log.csv"),
        "training_summary": str(output_dir / "training_summary.json"),
        "status": status,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "training_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _write_training_log(path: Path, entries: list[dict[str, Any]]) -> None:
    if not entries:
        return
    df = pd.DataFrame(entries)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CCLMoff RNA-FM + MLP training (smoke / dry-run only by default)."
    )

    # --- Data ---
    p.add_argument("--data_path", required=True,
                   help="Path to 09212024_CCLMoff_dataset.csv.")
    p.add_argument("--formal_split_json", required=True,
                   help="Path to formal_split_bl5_seed42.json.")
    p.add_argument("--output_dir", required=True,
                   help="Output directory for checkpoints / logs / summary.")
    p.add_argument("--run_name", required=True,
                   help="Human-readable run name.")

    # --- Model config ---
    p.add_argument("--use_rnafm", required=True, choices=["true", "false"],
                   help="Must be 'true' for CCLMoff (RNA-FM backbone).")
    p.add_argument("--freeze_rnafm", required=True, choices=["true", "false"],
                   help="Freeze RNA-FM backbone? Must be explicit.")
    p.add_argument("--split_mode", required=True,
                   choices=["sgrna_safe", "random", "loo"],
                   help="Split mode — must be explicit.")

    # --- Loss ---
    p.add_argument("--loss_type", default="focal", choices=["focal", "bce"],
                   help="Loss function (default: focal).")
    p.add_argument("--focal_gamma", type=float, default=2.0,
                   help="Focal loss gamma (ignored when loss_type=bce).")
    p.add_argument("--pos_weight", default="none",
                   help="BCE pos_weight (float) or 'none'. Must be <=50.")

    # --- Training ---
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--rnafm_lr", type=float, default=5e-5)
    p.add_argument("--max_train_batches", type=int, default=None)
    p.add_argument("--max_eval_batches", type=int, default=None)
    p.add_argument("--debug_max_rows", type=int, default=None,
                   help="Max CSV rows for smoke/debug (None = full dataset).")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--use_data_parallel", choices=["true", "false"], default="false",
                   help="Wrap model in nn.DataParallel for multi-GPU training.")
    p.add_argument("--precomputed_tokens_dir", default=None,
                   help="Directory with precomputed train_tokens.pt / val_tokens.pt / test_tokens.pt. "
                        "When set, skips CSV loading and CPU tokenization entirely.")
    p.add_argument("--use_amp", choices=["true", "false"], default="false",
                   help="Enable torch.cuda.amp mixed precision (FP16) for ~2× speedup.")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    # ---- Parse flags ----
    freeze_rnafm: bool = args.freeze_rnafm == "true"
    use_rnafm: bool = args.use_rnafm == "true"

    if not use_rnafm:
        raise ValueError("CCLMoff requires use_rnafm=true (RNA-FM backbone is the model).")

    pos_weight = _to_float_or_none(args.pos_weight)

    # ---- Guardrails ----
    config = {
        "use_rnafm": use_rnafm,
        "freeze_rnafm": freeze_rnafm,
        "split_mode": args.split_mode,
        "pos_weight": pos_weight,
        "loss_type": args.loss_type,
    }
    check_model_config(config)

    # ---- Device ----
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.device == "cuda":
        print("[train] CUDA not available, falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"[train] device: {device}")

    # ---- Data ----
    debug_subset = args.debug_max_rows is not None
    precomputed_dir = getattr(args, "precomputed_tokens_dir", None)
    t0 = time.monotonic()

    if precomputed_dir:
        # ---- Precomputed token path: skip CSV + CPU tokenization ----
        precomp = Path(precomputed_dir)
        print(f"[train] loading precomputed tokens from {precomp}...")
        train_ds = PrecomputedTokenDataset(precomp / "train_tokens.pt")
        val_ds = PrecomputedTokenDataset(precomp / "val_tokens.pt")
        test_ds_obj = PrecomputedTokenDataset(precomp / "test_tokens.pt")
        split_meta = {
            "split_sizes": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds_obj)},
            "split_label_counts": {
                "train": train_ds.label_counts(),
                "val": val_ds.label_counts(),
                "test": test_ds_obj.label_counts(),
            },
            "split_mode": args.split_mode,
        }

        def _identity_collate(batch):
            tokens = torch.stack([item[0] for item in batch])
            labels = torch.stack([item[1] for item in batch])
            return tokens, labels

        collate_fn = _identity_collate
        need_alphabet = False
    else:
        # ---- Standard CSV path (with CPU tokenization) ----
        print(f"[train] loading data (debug_max_rows={args.debug_max_rows})...")
        df = load_cclmoff_dataframe(args.data_path, max_rows=args.debug_max_rows)
        splits, split_meta = split_by_formal_json(
            df, args.formal_split_json,
            allow_debug_subset=debug_subset,
        )
        train_ds = CCLMoffFrameDataset(splits["train"])
        val_ds = CCLMoffFrameDataset(splits["val"])
        need_alphabet = True

    print(f"[train] split sizes: {split_meta['split_sizes']}")
    print(f"[train] debug_subset: {debug_subset}")
    print(f"[train] train labels: {train_ds.label_counts()}")
    print(f"[train] val labels: {val_ds.label_counts()}")

    # ---- Model ----
    print(f"[train] building ProtRNA(freeze_rnafm={freeze_rnafm})...")
    model = ProtRNA(freeze_rnafm=freeze_rnafm)
    if need_alphabet:
        alphabet = model.get_alphabet()
        collate_fn = _make_collate_fn(alphabet)
    model.to(device)

    # ---- DataParallel ----
    use_dp = getattr(args, "use_data_parallel", "false") == "true"
    dp_effective = False
    gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
    if use_dp and gpu_count >= 2:
        model = torch.nn.DataParallel(model)
        dp_effective = True
        print(f"[train] DataParallel enabled on {gpu_count} GPUs")
    elif use_dp:
        print("[train] WARNING: --use_data_parallel=true but < 2 GPUs available. Running single-GPU.")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.eval_batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )

    # ---- Loss ----
    loss_fn = _make_loss_fn(args.loss_type, args.focal_gamma, pos_weight)

    # ---- Optimizer (built after DataParallel wrap) ----
    optimizer = _build_optimizer(model, head_lr=args.head_lr, rnafm_lr=args.rnafm_lr)

    # ---- AMP scaler ----
    use_amp = getattr(args, "use_amp", "false") == "true"
    scaler = torch.cuda.amp.GradScaler() if use_amp and device.type == "cuda" else None
    if scaler is not None:
        print("[train] AMP (FP16 mixed precision) enabled")
    elif use_amp:
        print("[train] WARNING: --use_amp=true but device is not cuda, AMP disabled.")

    # ---- Output dir ----
    output_dir = Path(args.output_dir)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ---- Training loop ----
    best_val_auprc = -float("inf")
    best_val_auroc = -float("inf")
    best_epoch = -1
    best_val_metrics: dict[str, Any] | None = None
    smoke_fallback_best: bool | None = None  # None → not yet decided
    log_entries: list[dict[str, Any]] = []

    print(f"\n[train] starting {args.epochs} epoch(s)...\n")

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.monotonic()

        # Train
        train_loss = _run_batches(
            model, train_loader, device, loss_fn, optimizer,
            max_batches=args.max_train_batches, training=True, scaler=scaler,
        )

        # Val
        val_metrics = _eval_on_split(
            model, val_loader, device,
            split_mode=args.split_mode,
            max_batches=args.max_eval_batches,
        )
        val_auroc = val_metrics["auroc"]
        val_auprc = val_metrics["auprc"]
        val_loss = val_metrics.get("loss", val_metrics.get("avg_loss", 0.0))

        epoch_sec = time.monotonic() - epoch_start

        # Log (rounded for human readability; raw metrics saved separately)
        entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(float(val_loss), 6),
            "val_auroc": round(val_auroc, 6),
            "val_auprc": round(val_auprc, 6),
            "val_ses": round(val_metrics["ses"], 4),
            "val_positive_rate": round(val_metrics["positive_rate"], 6),
            "epoch_seconds": round(epoch_sec, 1),
        }
        log_entries.append(entry)

        print(
            f"  epoch {epoch:3d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_auroc={val_auroc:.4f} "
            f"val_auprc={val_auprc:.4f} "
            f"val_ses={val_metrics['ses']:.1f} | "
            f"{epoch_sec:.0f}s"
        )

        # ---- Best checkpoint selection ----
        valid_for_best = val_auprc is not None and val_auprc >= 0.0

        if valid_for_best and val_auprc > best_val_auprc:
            # Genuine best by val AUPRC (normal case)
            smoke_fallback_best = False
            best_val_auprc = val_auprc
            best_val_auroc = val_auroc
            best_epoch = epoch
            best_val_metrics = val_metrics
            _save_checkpoint(
                ckpt_dir / "best.pt", model, optimizer,
                epoch, val_metrics, config,
            )
        elif debug_subset and best_epoch == -1 and epoch == 1:
            # Smoke fallback: save a best.pt even when metrics are
            # sentinel -1 (single-class val).  Marked explicitly so
            # downstream consumers do not treat this as a real result.
            smoke_fallback_best = True
            best_epoch = epoch
            best_val_metrics = val_metrics
            _save_checkpoint(
                ckpt_dir / "best.pt", model, optimizer,
                epoch, val_metrics, config,
            )
        elif not debug_subset and not valid_for_best:
            raise RuntimeError(
                "Validation AUPRC is not computable on a formal/full run "
                f"(val_auprc={val_auprc}).  Cannot select best.pt.  "
                "Check that the val split contains both observed_positive "
                "and unobserved_candidate samples."
            )

        # Last checkpoint
        _save_checkpoint(
            ckpt_dir / "last.pt", model, optimizer,
            epoch, val_metrics, config,
        )

    total_sec = time.monotonic() - t0

    # ---- Determine status ----
    if best_epoch <= 0:
        status = "no_best_found"
    elif smoke_fallback_best:
        status = "completed_smoke_no_valid_val_metrics"
    else:
        status = "completed"

    # ---- Summary ----
    _write_summary(
        output_dir,
        args=args,
        split_meta=split_meta,
        best_epoch=best_epoch,
        best_val_metrics=best_val_metrics,
        smoke_fallback_best=smoke_fallback_best,
        log_entries=log_entries,
        status=status,
        debug_subset=debug_subset,
        train_seconds=total_sec,
        dp_effective=dp_effective,
        gpu_count=gpu_count,
    )
    _write_training_log(output_dir / "training_log.csv", log_entries)

    print(f"\n[train] done. status={status}, best_epoch={best_epoch}, "
          f"smoke_fallback_best={smoke_fallback_best}, "
          f"total_time={total_sec:.0f}s")
    print(f"[train] outputs → {output_dir}")


if __name__ == "__main__":
    main()
