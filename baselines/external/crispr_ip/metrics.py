"""
Protocol: [use_rnafm=false, split_mode=sgrna_safe, pos_weight<=50]
Metrics: AUROC, AUPRC, SES, F1, MCC, positive_rate.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

VALID_SPLIT_MODES = {"sgrna_safe", "random", "loo"}


def compute_all_metrics(
    y_true: list[int] | np.ndarray,
    y_score: list[float] | np.ndarray,
    split_mode: str,
    threshold: float = 0.5,
    ses_anchor: float = 0.60,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)

    if len(y_true) == 0:
        raise ValueError("y_true empty")
    unique = set(np.unique(y_true))
    if not unique.issubset({0, 1}):
        raise ValueError(f"Labels must be {0,1}; got {sorted(unique)}")
    if len(unique) < 2:
        raise ValueError(f"Single class: {unique}")
    if np.any(np.isnan(y_score)) or np.any(np.isinf(y_score)):
        raise ValueError("y_score has NaN/inf")
    if split_mode not in VALID_SPLIT_MODES:
        raise ValueError(f"split_mode must be in {VALID_SPLIT_MODES}; got {split_mode!r}")

    n = len(y_true)
    pos = int((y_true == 1).sum())
    unc = int((y_true == 0).sum())
    pr = pos / n

    auroc = float(roc_auc_score(y_true, y_score))
    auprc = float(average_precision_score(y_true, y_score))
    ses = float(auroc * auprc / ses_anchor * 100.0)

    y_pred = (y_score >= threshold).astype(int)
    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))

    return {
        "n_samples": n,
        "observed_positive": pos,
        "unobserved_candidate": unc,
        "positive_rate": round(pr, 10),
        "auroc": auroc,
        "auprc": auprc,
        "ses": ses,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": mcc,
        "split_mode": split_mode,
        "threshold": threshold,
        "ses_anchor": ses_anchor,
    }
