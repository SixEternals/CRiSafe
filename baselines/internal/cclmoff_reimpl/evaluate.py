"""
Metrics for the CCLMoff reference model: AUROC / AUPRC plus threshold metrics.

- AUROC and AUPRC are reported together.
- Test evaluation uses the best checkpoint (guaranteed by the caller; this
  module does not depend on checkpoints).
- label=1 = observed_positive, label=0 = unobserved_candidate.
- Accuracy is a sanity metric, not the primary comparison under imbalance.
- SES is a secondary summary score; it does not replace AUROC/AUPRC.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_VALID_SPLIT_MODES = frozenset({"random", "sgrna_safe", "loo"})
_VALID_LABELS = frozenset({0, 1})


# ---------------------------------------------------------------------------
# Core metrics function (stable API for train.py / export)
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray | list[int],
    y_score: np.ndarray | list[float],
    threshold: float = 0.5,
    split_mode: str = "sgrna_safe",
    ses_anchor: float = 0.60,
) -> dict[str, Any]:
    """Compute classification metrics for imbalanced off-target prediction.

    Parameters
    ----------
    y_true : array-like of int
        Ground-truth labels (0 or 1).
    y_score : array-like of float
        Continuous prediction scores in [0, 1].
    threshold : float
        Decision threshold for binary metrics (default 0.5).
    split_mode : str
        One of ``"random"``, ``"sgrna_safe"``, ``"loo"``.  Must be explicit.
    ses_anchor : float
        Anchor value for SES normalization (default 0.60).

    Returns
    -------
    dict
        Keys: ``n_samples``, ``observed_positive``, ``unobserved_candidate``,
        ``positive_rate``, ``auroc``, ``auprc``, ``accuracy``, ``precision``,
        ``recall``, ``f1``, ``ses``, ``split_mode``, ``threshold``,
        ``ses_anchor``.  Legacy keys ``AUC`` and ``AUROC`` are included for
        backward compatibility.

    Raises
    ------
    ValueError
        If labels are not strictly {0, 1}, contain only one class, or
        *split_mode* is invalid.
    """
    # -- Coerce & validate --
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)

    if len(y_true) == 0:
        raise ValueError("y_true is empty — cannot compute metrics on 0 samples.")
    if len(y_true) != len(y_score):
        raise ValueError(
            f"Length mismatch: y_true has {len(y_true)} samples, "
            f"y_score has {len(y_score)}."
        )

    unique_labels = set(np.unique(y_true))
    if not unique_labels.issubset(_VALID_LABELS):
        raise ValueError(
            f"Labels must be in {{0, 1}}; found {sorted(unique_labels)}."
        )
    if len(unique_labels) < 2:
        raise ValueError(
            f"Cannot compute AUROC/AUPRC with only one label class. "
            f"Found label(s): {sorted(unique_labels)}."
        )

    if np.any(np.isnan(y_score)) or np.any(np.isinf(y_score)):
        raise ValueError("y_score contains NaN or inf values.")

    if split_mode not in _VALID_SPLIT_MODES:
        raise ValueError(
            f"split_mode must be one of {sorted(_VALID_SPLIT_MODES)}, "
            f"got '{split_mode}'."
        )

    # -- Counts --
    observed_positive = int((y_true == 1).sum())
    unobserved_candidate = int((y_true == 0).sum())
    n_samples = len(y_true)
    positive_rate = float(observed_positive / n_samples) if n_samples > 0 else 0.0

    # -- Core metrics --
    auroc = float(roc_auc_score(y_true, y_score))
    auprc = float(average_precision_score(y_true, y_score))

    y_pred = (y_score >= threshold).astype(int)

    accuracy = float(accuracy_score(y_true, y_pred))
    # zero_division=0 avoids warnings when model predicts all-0 on imbalanced data
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    # -- SES (secondary summary score) --
    ses = float(auroc * auprc / ses_anchor * 100.0)

    return {
        "n_samples": n_samples,
        "observed_positive": observed_positive,
        "unobserved_candidate": unobserved_candidate,
        "positive_rate": positive_rate,
        "auroc": auroc,
        "auprc": auprc,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ses": ses,
        "split_mode": split_mode,
        "threshold": threshold,
        "ses_anchor": ses_anchor,
        # Legacy uppercase aliases (compat with old evaluate.py and display)
        "AUC": auroc,
        "AUROC": auroc,
        "AUPRC": auprc,
        "SES": ses,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "SES_anchor": ses_anchor,
    }


# ---------------------------------------------------------------------------
# CLI — backward-compatible with original CCLMoff evaluate.py
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CCLMoff evaluation — AUROC / AUPRC / SES for imbalanced off-target data."
    )
    parser.add_argument(
        "--input_file", required=True,
        help="TSV (or CSV) file with columns: label, pred (configurable via --label_col / --pred_col).",
    )
    parser.add_argument(
        "--output_file", required=True,
        help="Path to save evaluation results (text format; .json also supported).",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Threshold for converting probability to binary prediction (default 0.5).",
    )
    parser.add_argument(
        "--split_mode", required=True,
        choices=sorted(_VALID_SPLIT_MODES),
        help="Split mode — must be explicitly declared.",
    )
    parser.add_argument(
        "--ses_anchor", type=float, default=0.60,
        help="Anchor for SES normalization (default 0.60).",
    )
    parser.add_argument(
        "--sep", default="\t",
        help="Column separator in input_file (default tab).",
    )
    parser.add_argument(
        "--pred_col", default="pred",
        help="Column name for prediction scores (default 'pred').",
    )
    parser.add_argument(
        "--label_col", default="label",
        help="Column name for ground-truth labels (default 'label').",
    )
    return parser.parse_args()


def _write_text_output(path: Path, metrics: dict[str, Any]) -> None:
    """Write metrics as ``key: value`` lines."""
    lines = []
    # Primary keys in display order
    display_order = [
        "split_mode",
        "n_samples",
        "observed_positive",
        "unobserved_candidate",
        "positive_rate",
        "AUROC",
        "AUPRC",
        "SES",
        ("ses_anchor", "SES_anchor"),
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "threshold",
    ]
    # Keys already covered by display_order (lower + uppercase aliases)
    covered = {
        "AUC",
        "split_mode", "n_samples", "observed_positive", "unobserved_candidate",
        "positive_rate", "auroc", "auprc", "ses", "ses_anchor", "accuracy",
        "precision", "recall", "f1", "threshold",
        "AUROC", "AUPRC", "SES", "SES_anchor", "Accuracy",
        "Precision", "Recall", "F1",
    }
    extra_keys = [k for k in sorted(metrics) if k not in covered]

    for item in display_order:
        if isinstance(item, tuple):
            key, label = item
        else:
            key = label = item
        if key in metrics:
            value = metrics[key]
            if isinstance(value, float) and not math.isnan(value):
                lines.append(f"{label}: {value:.6f}")
            else:
                lines.append(f"{label}: {value}")

    for k in sorted(extra_keys):
        lines.append(f"{k}: {metrics[k]}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_json_output(path: Path, metrics: dict[str, Any]) -> None:
    """Write metrics as JSON."""
    # Filter out non-serializable values (unlikely, but safe)
    clean = {}
    for k, v in metrics.items():
        if isinstance(v, (np.integer,)):
            clean[k] = int(v)
        elif isinstance(v, (np.floating,)):
            clean[k] = float(v)
        else:
            clean[k] = v
    path.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    args = _parse_args()

    # -- Read input --
    input_path = Path(args.input_file)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path, sep=args.sep)

    if args.label_col not in df.columns:
        raise KeyError(
            f"Label column '{args.label_col}' not found in {input_path}. "
            f"Available columns: {list(df.columns)}"
        )
    if args.pred_col not in df.columns:
        raise KeyError(
            f"Prediction column '{args.pred_col}' not found in {input_path}. "
            f"Available columns: {list(df.columns)}"
        )

    y_true = df[args.label_col].values
    y_score = df[args.pred_col].values

    # -- Compute --
    metrics = compute_metrics(
        y_true=y_true,
        y_score=y_score,
        threshold=args.threshold,
        split_mode=args.split_mode,
        ses_anchor=args.ses_anchor,
    )

    # -- Write output --
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix == ".json":
        _write_json_output(output_path, metrics)
    else:
        _write_text_output(output_path, metrics)

    # -- Console summary --
    print(" Evaluation completed:")
    for key in ("split_mode", "n_samples", "observed_positive",
                 "unobserved_candidate", "positive_rate",
                 "AUROC", "AUPRC", "SES", "Accuracy",
                 "Precision", "Recall", "F1"):
        value = metrics.get(key, metrics.get(key.upper()))
        if isinstance(value, float):
            print(f"  {key}: {value:.6f}")
        else:
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
