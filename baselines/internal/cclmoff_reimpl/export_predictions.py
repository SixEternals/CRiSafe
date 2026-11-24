"""
Export test predictions from a best.pt checkpoint of the CCLMoff reference model.

Protocol: [use_rnafm=true, freeze_rnafm=explicit, split_mode=sgrna_safe,
           pos_weight<=50]
- Test export uses best.pt (enforced by check_eval_procedure).
- AUROC and AUPRC are reported together (report_metrics).
- Raw sequence strings never enter the model directly; the collate function
  tokenizes through utils.rnafm.tokenize_rnafm_sequences.
- label=1 = observed_positive, label=0 = unobserved_candidate.
- The checkpoint config is validated by check_model_config; freeze_rnafm
  must be an explicit bool.
- A single-class debug subset does not fake metrics; the summary marks
  metrics_valid=false.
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
from torch.utils.data import DataLoader

from dataloader import (
    CCLMoffFrameDataset,
    load_cclmoff_dataframe,
    split_by_formal_json,
)
from evaluate import compute_metrics
from my_model import ProtRNA
from utils.guardrails import check_eval_procedure, check_model_config, report_metrics
from utils.rnafm import tokenize_rnafm_sequences

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _gpu_memory_str(device: torch.device) -> str:
    if device.type != "cuda":
        return "N/A"
    try:
        allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(device) / (1024 ** 3)
        return f"{allocated:.1f}G allocated / {reserved:.1f}G reserved"
    except Exception:
        return "unavailable"


def _load_formal_expected_metadata(formal_split_json: str | Path) -> dict[str, Any]:
    """Read the formal-split JSON and return per-split expected sizes."""
    path = Path(formal_split_json)
    with path.open("r", encoding="utf-8") as f:
        formal = json.load(f)
    expected: dict[str, dict[str, int]] = {}
    for split_name in ["train", "val", "test"]:
        js = formal.get("splits", {}).get(split_name, {})
        expected[split_name] = {
            "samples": int(js.get("samples", 0)),
            "observed_positive": int(js.get("observed_positive", 0)),
            "unobserved_candidate": int(js.get("unobserved_candidate", 0)),
        }
    return expected


# ---------------------------------------------------------------------------
# Collate with metadata
# ---------------------------------------------------------------------------

def _make_export_collate_fn(alphabet: Any):
    """Collate that preserves id and sgRNA_type for prediction export."""

    def collate_fn(batch: list[dict[str, Any]]) -> tuple[
        torch.Tensor, torch.Tensor, list[Any], list[Any]
    ]:
        seqs = [item["seq"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
        ids = [item["id"] for item in batch]
        sgrna_types = [item["sgRNA_type"] for item in batch]
        tokens = tokenize_rnafm_sequences(alphabet, seqs)
        return tokens, labels, ids, sgrna_types

    return collate_fn


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def _load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
    use_data_parallel: bool,
    cli_split_mode: str,
) -> tuple[torch.nn.Module, dict[str, Any], bool]:
    """Load model from a best.pt checkpoint with strict validation.

    Returns ``(model, config, is_data_parallel)``.
    DataParallel wraps AFTER loading state_dict (no ``module.`` prefix).
    """
    ckpt = torch.load(str(checkpoint_path), map_location="cpu")

    # -- Config must exist and pass guardrails --
    if "config" not in ckpt or not isinstance(ckpt["config"], dict):
        raise RuntimeError(
            f"Checkpoint {checkpoint_path} is missing a 'config' dict. "
            "Cannot validate model configuration."
        )
    config: dict[str, Any] = ckpt["config"]

    # Validate use_rnafm
    if config.get("use_rnafm") is not True:
        raise RuntimeError(
            f"Checkpoint config: use_rnafm must be True for CCLMoff model, "
            f"got {config.get('use_rnafm')!r}."
        )

    # Validate freeze_rnafm is explicit bool
    freeze_rnafm = config.get("freeze_rnafm")
    if not isinstance(freeze_rnafm, bool):
        raise RuntimeError(
            f"Checkpoint config: freeze_rnafm must be an explicit bool, "
            f"got {type(freeze_rnafm).__name__} = {freeze_rnafm!r}. "
            "The training script that produced this checkpoint must record an "
            "explicit freeze_rnafm bool."
        )

    # Validate split_mode consistency
    ckpt_split_mode = config.get("split_mode")
    if ckpt_split_mode != cli_split_mode:
        raise RuntimeError(
            f"Checkpoint config split_mode ({ckpt_split_mode!r}) does not match "
            f"CLI --split_mode ({cli_split_mode!r}). "
            "Using a different split for export than for training would produce "
            "misleading results."
        )

    # Full guardrails check
    check_model_config(config)

    # -- Build model and load weights (strict=True) --
    model = ProtRNA(freeze_rnafm=freeze_rnafm)

    state_dict = ckpt["model_state_dict"]
    # Strip DataParallel 'module.' prefix if present
    if any(k.startswith("module.") for k in state_dict):
        print("[export] stripping DataParallel 'module.' prefix from checkpoint keys")
        state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}

    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing:
        raise RuntimeError(
            f"Checkpoint state_dict load: missing keys: {missing}"
        )
    if unexpected:
        raise RuntimeError(
            f"Checkpoint state_dict load: unexpected keys: {unexpected}"
        )
    print(f"[export] state_dict loaded OK (missing={len(missing)}, "
          f"unexpected={len(unexpected)})")

    model.to(device)
    model.eval()

    # -- DataParallel wrap (after loading) --
    dp_effective = False
    if use_data_parallel and torch.cuda.device_count() >= 2:
        model = torch.nn.DataParallel(model)
        dp_effective = True
        print(f"[export] DataParallel enabled on {torch.cuda.device_count()} GPUs")
    elif use_data_parallel:
        print("[export] WARNING: --use_data_parallel=true but < 2 GPUs available. "
              "Running single-GPU.")
        dp_effective = False

    return model, config, dp_effective


# ---------------------------------------------------------------------------
# Export run
# ---------------------------------------------------------------------------

def _run_export(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    split: str,
    split_mode: str,
    max_eval_batches: int | None,
    log_every_batches: int,
    formal_expected_size: int | None,
    output_dir: Path,
    debug_subset: bool,
) -> dict[str, Any]:
    """Run inference on a split and export predictions + summary."""
    model.eval()

    all_ids: list[Any] = []
    all_sgrna_types: list[str] = []
    all_labels: list[int] = []
    all_preds: list[float] = []

    t0 = time.monotonic()
    n_samples = 0
    row_index: int = 0  # fallback for empty ids

    with torch.no_grad():
        for batch_idx, (tokens, labels, ids, sgrna_types) in enumerate(loader):
            if max_eval_batches is not None and batch_idx >= max_eval_batches:
                break

            tokens = tokens.to(device)

            # Uniform call — DataParallel splits + gathers automatically
            probs = model(tokens, return_logits=False).squeeze(-1)

            labels_cpu = labels.cpu().tolist()
            probs_cpu = probs.cpu().tolist()

            # Fill empty ids with row index for traceability
            resolved_ids: list[Any] = []
            for item_id in ids:
                if item_id is None or (isinstance(item_id, float) and np.isnan(item_id)) or item_id == "":
                    resolved_ids.append(f"row_{row_index}")
                else:
                    resolved_ids.append(item_id)
                row_index += 1

            all_ids.extend(resolved_ids)
            all_sgrna_types.extend(sgrna_types)
            all_labels.extend(labels_cpu)
            all_preds.extend(probs_cpu)
            n_samples += len(labels_cpu)

            # Progress log
            if log_every_batches > 0 and (batch_idx + 1) % log_every_batches == 0:
                elapsed = time.monotonic() - t0
                sps = n_samples / elapsed if elapsed > 0 else 0.0
                eta_str = ""
                if formal_expected_size and sps > 0:
                    est_sec = formal_expected_size / sps
                    eta_str = (f" | est formal {formal_expected_size} samples: "
                               f"{est_sec:.0f}s ({est_sec / 60:.1f}min)")
                gpu_str = _gpu_memory_str(device)
                print(f"  [{batch_idx + 1:5d} batches] "
                      f"{n_samples:8d} samples | "
                      f"{elapsed:6.1f}s | "
                      f"{sps:7.0f} samp/s"
                      f"{eta_str}"
                      f" | GPU: {gpu_str}")

    elapsed = time.monotonic() - t0
    n_predictions = len(all_labels)
    samples_per_second = n_predictions / elapsed if elapsed > 0 else 0.0

    if n_predictions == 0:
        raise RuntimeError(f"No predictions generated for split '{split}'.")

    # -- Write predictions CSV (label as int, not float) --
    pred_csv = output_dir / f"{split}_predictions.csv"
    pred_df = pd.DataFrame({
        "id": all_ids,
        "sgRNA_type": all_sgrna_types,
        "label": [int(l) for l in all_labels],
        "pred": all_preds,
        "split": [split] * n_predictions,
    })
    pred_df.to_csv(pred_csv, index=False)
    print(f"[export] wrote {n_predictions} predictions to {pred_csv}")

    # -- Compute metrics --
    metrics_valid = False
    test_metrics: dict[str, Any] | None = None
    warning: str | None = None

    try:
        test_metrics = compute_metrics(all_labels, all_preds, split_mode=split_mode)
        # Explicit check: both must be >= 0 (not sentinel -1)
        auroc_ok = test_metrics.get("auroc", -1.0) is not None and test_metrics["auroc"] >= 0.0
        auprc_ok = test_metrics.get("auprc", -1.0) is not None and test_metrics["auprc"] >= 0.0
        metrics_valid = auroc_ok and auprc_ok

        if metrics_valid:
            report_metrics(test_metrics["auroc"], test_metrics["auprc"], split_mode)
        elif debug_subset:
            warning = (
                f"Split '{split}' metrics are sentinel/invalid ({test_metrics.get('auroc')}, "
                f"{test_metrics.get('auprc')}). This is expected for debug subsets. "
                "Re-run with full data for valid research metrics."
            )
        else:
            raise RuntimeError(
                f"Formal (non-debug) export produced invalid metrics: "
                f"auroc={test_metrics.get('auroc')}, auprc={test_metrics.get('auprc')}. "
                "This is a critical error — the full test split should contain both classes."
            )
    except ValueError as exc:
        if debug_subset and "only one label class" in str(exc):
            warning = (
                f"Single-class split '{split}': {exc}. "
                "Metrics are null because this is a debug subset. "
                "Re-run with full data for valid research metrics."
            )
        else:
            raise

    # -- ETA: always based on formal expected size, not debug size --
    estimated_formal_split_seconds: float | None = None
    if formal_expected_size and samples_per_second > 0:
        estimated_formal_split_seconds = formal_expected_size / samples_per_second

    metrics_research_valid = (
        metrics_valid and (not debug_subset) and split == "test"
    )

    return {
        "n_predictions": n_predictions,
        "prediction_csv": str(pred_csv),
        "metrics_valid": metrics_valid,
        "metrics_research_valid": metrics_research_valid,
        "test_metrics": test_metrics,
        "elapsed_seconds": round(elapsed, 1),
        "samples_per_second": round(samples_per_second, 1),
        "estimated_formal_split_seconds": (
            round(estimated_formal_split_seconds, 1)
            if estimated_formal_split_seconds is not None else None
        ),
        "current_split_size": n_predictions,
        "warning": warning,
    }


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _write_export_summary(
    output_dir: Path,
    *,
    args: argparse.Namespace,
    export_meta: dict[str, Any],
    dp_effective: bool,
    gpu_count: int,
    debug_subset: bool,
    formal_expected: dict[str, int],
    split_meta: dict[str, Any],
) -> None:
    split_name = args.split
    formal_exp = formal_expected.get(split_name, {})

    # Status: debug subset can never be "completed"
    if debug_subset and not export_meta.get("metrics_valid"):
        status = "completed_debug_single_class_no_metrics"
    elif debug_subset and export_meta.get("metrics_valid"):
        status = "completed_debug_metrics_not_research"
    elif export_meta.get("metrics_research_valid"):
        status = "completed"
    else:
        status = "completed_no_valid_research_metrics"

    payload: dict[str, Any] = {
        "run_name": "export",
        "generated_at": _utc_now(),
        "checkpoint_path": args.checkpoint_path,
        "checkpoint_type": args.checkpoint_type,
        "split": split_name,
        "split_mode": args.split_mode,
        "debug_subset": debug_subset,
        "data_parallel": dp_effective,
        "gpu_count": gpu_count,
        "data_path": args.data_path,
        "formal_split_json": args.formal_split_json,
        "eval_batch_size": args.eval_batch_size,
        "max_eval_batches": args.max_eval_batches,
        # Distinguish current (possibly debug) from formal expected
        "current_split_size": export_meta.get("current_split_size"),
        "formal_expected_split_size": formal_exp.get("samples"),
        "formal_expected_observed_positive": formal_exp.get("observed_positive"),
        "formal_expected_unobserved_candidate": formal_exp.get("unobserved_candidate"),
        "n_predictions": export_meta.get("n_predictions"),
        "prediction_csv": export_meta.get("prediction_csv"),
        "metrics_valid": export_meta.get("metrics_valid"),
        "metrics_research_valid": export_meta.get("metrics_research_valid"),
        "test_metrics": export_meta.get("test_metrics"),
        "status": status,
        "elapsed_seconds": export_meta.get("elapsed_seconds"),
        "samples_per_second": export_meta.get("samples_per_second"),
        "estimated_formal_split_seconds": export_meta.get("estimated_formal_split_seconds"),
        "split_sizes": split_meta.get("split_sizes", {}),
        "split_label_counts": split_meta.get("split_label_counts", {}),
        "warning": export_meta.get("warning"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "export_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[export] summary → {output_dir / 'export_summary.json'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CCLMoff export/eval — load best.pt, generate test_predictions.csv + summary."
    )

    p.add_argument("--data_path", required=True)
    p.add_argument("--formal_split_json", required=True)
    p.add_argument("--checkpoint_path", required=True,
                   help="Path to best.pt (last.pt is rejected).")
    p.add_argument("--checkpoint_type", required=True, choices=["best", "last"],
                   help="Must be 'best'. 'last' will be rejected.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--split_mode", required=True,
                   choices=["sgrna_safe", "random", "loo"])
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--max_eval_batches", type=int, default=None)
    p.add_argument("--debug_max_rows", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--use_data_parallel", choices=["true", "false"], default="false")
    p.add_argument("--log_every_batches", type=int, default=10)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    # ---- Guardrails ----
    checkpoint_path = Path(args.checkpoint_path)
    check_eval_procedure(
        str(checkpoint_path),
        checkpoint_type=args.checkpoint_type,
        require_exists=True,
    )

    # ---- Device ----
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.device == "cuda":
        print("[export] CUDA not available, falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
    print(f"[export] device: {device}, gpu_count: {gpu_count}")

    # ---- Read formal expected metadata from JSON ----
    formal_expected = _load_formal_expected_metadata(args.formal_split_json)
    formal_exp_split = formal_expected.get(args.split, {})
    print(f"[export] formal expected '{args.split}': "
          f"samples={formal_exp_split.get('samples')}, "
          f"observed_positive={formal_exp_split.get('observed_positive')}, "
          f"unobserved_candidate={formal_exp_split.get('unobserved_candidate')}")

    # ---- Checkpoint ----
    print(f"[export] loading checkpoint: {checkpoint_path}")
    use_dp = args.use_data_parallel == "true"
    model, ckpt_config, dp_effective = _load_model_from_checkpoint(
        checkpoint_path, device, use_dp, cli_split_mode=args.split_mode,
    )

    # ---- Data ----
    debug_subset = args.debug_max_rows is not None
    t0 = time.monotonic()

    print(f"[export] loading data (debug_max_rows={args.debug_max_rows})...")
    df = load_cclmoff_dataframe(args.data_path, max_rows=args.debug_max_rows)
    splits, split_meta = split_by_formal_json(
        df, args.formal_split_json,
        allow_debug_subset=debug_subset,
    )
    split_df = splits[args.split]
    current_split_size = len(split_df)
    print(f"[export] split '{args.split}': {current_split_size} samples (current), "
          f"{formal_exp_split.get('samples')} (formal expected)")

    # ---- Dataset & loader ----
    ds = CCLMoffFrameDataset(split_df)
    # Get alphabet from underlying model (unwrap DataParallel for this)
    base_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    alphabet = base_model.get_alphabet()
    collate_fn = _make_export_collate_fn(alphabet)

    loader = DataLoader(
        ds, batch_size=args.eval_batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    # ---- Run export ----
    print(f"\n[export] starting inference on split '{args.split}'...\n")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    export_meta = _run_export(
        model=model,
        loader=loader,
        device=device,
        split=args.split,
        split_mode=args.split_mode,
        max_eval_batches=args.max_eval_batches,
        log_every_batches=args.log_every_batches,
        formal_expected_size=formal_exp_split.get("samples"),
        output_dir=output_dir,
        debug_subset=debug_subset,
    )

    # ---- Write summary ----
    _write_export_summary(
        output_dir,
        args=args,
        export_meta=export_meta,
        dp_effective=dp_effective,
        gpu_count=gpu_count,
        debug_subset=debug_subset,
        formal_expected=formal_expected,
        split_meta=split_meta,
    )

    total_sec = time.monotonic() - t0
    print(f"\n[export] done. "
          f"n_predictions={export_meta['n_predictions']}, "
          f"metrics_valid={export_meta['metrics_valid']}, "
          f"elapsed={export_meta['elapsed_seconds']}s, "
          f"samples/sec={export_meta['samples_per_second']}")
    if export_meta.get("estimated_formal_split_seconds"):
        est = export_meta["estimated_formal_split_seconds"]
        print(f"[export] estimated formal split ({formal_exp_split.get('samples')} "
              f"samples): {est:.0f}s ({est / 60:.1f}min)")
    print(f"[export] outputs → {output_dir}")


if __name__ == "__main__":
    main()
