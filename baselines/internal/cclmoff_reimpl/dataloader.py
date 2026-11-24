"""
Data loading for the CCLMoff reference model.

- Sequence construction keeps the original CCLMoff convention
  (``sgRNA_seq<sep>off_seq``; ``_`` → ``-``).
- Raw strings never enter the network directly; the training scripts convert
  them to tokens through the RNA-FM alphabet.
- label=1 = observed_positive, label=0 = unobserved_candidate.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch.utils.data.sampler import WeightedRandomSampler


# ======================================================================
# 1. Original CCLMoff DatasetFromCSV (preserved, unchanged API)
# ======================================================================

class DatasetFromCSV(Dataset):
    """Original CCLMoff per-sgRNA leave-one-out dataset.

    .. note::
        This class is **preserved for backward compatibility** only.
        For formal-split training use ``CCLMoffFrameDataset`` +
        ``split_by_formal_json`` instead.
    """

    def __init__(self, csv_path, id, is_train):
        raw_data = pd.read_csv(csv_path)
        raw_data["sgRNA_seq"] = raw_data["sgRNA_seq"].astype(str)
        raw_data["off_seq"] = raw_data["off_seq"].astype(str)

        if is_train:
            raw_data = raw_data[raw_data["sgRNA_type"] != id]
        else:
            raw_data = raw_data[raw_data["sgRNA_type"] == id]

        # For re-weighting
        raw_data = raw_data.sort_values(by=["label"], ascending=True)
        count = raw_data["label"].value_counts()
        self.class_num_list = count.tolist()

        self.data = raw_data
        self.labels = np.asarray(raw_data.loc[:, ["label"]])
        self.ids = np.asarray(raw_data.loc[:, ["id"]])

    def __getitem__(self, index):
        ids = self.ids[index]
        sgrna_seq = self.data.iloc[index]["sgRNA_seq"]
        target_seq = self.data.iloc[index]["off_seq"]
        label = self.data.iloc[index]["label"]
        seq = sgrna_seq + "<sep>" + target_seq
        seq = seq.replace("_", "-")
        sample = {"seq": seq, "label": label, "id": ids}
        return sample

    def __len__(self):
        return len(self.data.index)


# ======================================================================
# 2. Formal-split DataFrame dataset
# ======================================================================

class CCLMoffFrameDataset(Dataset):
    """DataFrame-backed dataset for formal-split training.

    Expects a pre-split ``pd.DataFrame`` with at minimum the columns:
    ``sgRNA_seq``, ``off_seq``, ``label``, ``sgRNA_type``, ``id``.

    Sequence construction follows the original CCLMoff convention:
    ``sgRNA_seq + "<sep>" + off_seq``, with underscores replaced by dashes.
    The resulting string is returned as-is; the **training script** is
    responsible for tokenization via the RNA-FM alphabet / batch converter.
    """

    REQUIRED_COLUMNS = ["sgRNA_seq", "off_seq", "label", "sgRNA_type", "id"]

    def __init__(self, dataframe: pd.DataFrame):
        columns = set(dataframe.columns)
        missing = [c for c in self.REQUIRED_COLUMNS if c not in columns]
        if missing:
            raise KeyError(
                f"CCLMoffFrameDataset missing required columns: {missing}"
            )
        self.df = dataframe.reset_index(drop=True)

        # Build label arrays for sampler use
        self.labels = self.df["label"].to_numpy(dtype=np.int64)
        self.ids = self.df["id"].to_numpy()

        # Pre-compute label counts for sampler construction
        count = self.df["label"].value_counts()
        self.class_num_list = count.sort_index().tolist()

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        seq = str(row["sgRNA_seq"]) + "<sep>" + str(row["off_seq"])
        seq = seq.replace("_", "-")
        return {
            "seq": seq,
            "label": int(row["label"]),
            "id": row["id"],
            "sgRNA_type": row["sgRNA_type"],
        }

    def __len__(self) -> int:
        return len(self.df)

    def label_counts(self) -> dict[str, int]:
        """Return ``{"observed_positive": N, "unobserved_candidate": N}``."""
        counts = self.df["label"].value_counts().to_dict()
        return {
            "observed_positive": int(counts.get(1, 0)),
            "unobserved_candidate": int(counts.get(0, 0)),
        }


# ======================================================================
# 3. CSV loading helper
# ======================================================================

def load_cclmoff_dataframe(
    csv_path: str | Path,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Load the CCLMoff dataset CSV and validate required columns.

    Parameters
    ----------
    csv_path : str or Path
        Path to ``09212024_CCLMoff_dataset.csv``.
    max_rows : int or None
        If set, read only the first *max_rows* rows (for debug / smoke runs).

    Returns
    -------
    pd.DataFrame
        The full or truncated dataset.

    Raises
    ------
    FileNotFoundError
        If *csv_path* does not exist.
    KeyError
        If any required column is missing from the CSV.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CCLMoff CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, nrows=max_rows)

    # -- Validate required columns BEFORE type conversion --
    missing = [c for c in CCLMoffFrameDataset.REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(
            f"CCLMoff CSV missing required columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    df["sgRNA_seq"] = df["sgRNA_seq"].astype(str)
    df["off_seq"] = df["off_seq"].astype(str)
    df["sgRNA_type"] = df["sgRNA_type"].astype(str)

    # -- Validate label is strictly {0, 1} --
    df["label"] = df["label"].astype(int)
    unique_labels = set(df["label"].unique())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(
            f"CCLMoff CSV label column must contain only 0 or 1; "
            f"found labels: {sorted(unique_labels)}"
        )
    if len(unique_labels) < 1:
        raise ValueError("CCLMoff CSV label column is empty — no rows loaded.")

    return df


# ======================================================================
# 4. Formal split helper
# ======================================================================

def split_by_formal_json(
    df: pd.DataFrame,
    formal_split_json: str | Path,
    allow_debug_subset: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Split a CCLMoff DataFrame using the project formal-split JSON.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset (or a debug subset loaded via *max_rows*).
    formal_split_json : str or Path
        Path to ``formal_split_bl5_seed42.json``.
    allow_debug_subset : bool
        If ``True``, skip the strict row-count validation (useful for
        smoke / debug runs with ``max_rows``).  The meta dict will include
        ``debug_subset=True``.

    Returns
    -------
    splits : dict
        ``{"train": DataFrame, "val": DataFrame, "test": DataFrame}``.
    meta : dict
        Metadata about the split operation (split_mode, leakage check,
        sample counts, label counts).
    """
    formal_path = Path(formal_split_json)
    if not formal_path.exists():
        raise FileNotFoundError(f"Formal split JSON not found: {formal_split_json}")

    with formal_path.open("r", encoding="utf-8") as f:
        formal = json.load(f)

    split_mode = formal.get("split_mode", "unknown")
    group_col = formal.get("data", {}).get("group_column", "sgRNA_type")
    total_rows_expected = formal.get("data", {}).get("rows")
    unique_groups_expected = formal.get("data", {}).get("unique_groups")

    json_splits = formal.get("splits", {})
    required_keys = {"train", "val", "test"}
    if not required_keys.issubset(json_splits.keys()):
        raise KeyError(
            f"Formal split JSON must contain keys {required_keys}, "
            f"got {set(json_splits.keys())}"
        )

    # -- Collect sgRNA_type assignments from JSON --
    assigned_types: dict[str, set[str]] = {}
    for split_name in ["train", "val", "test"]:
        types = set(json_splits[split_name].get("sgRNA_types", []))
        if not types:
            raise ValueError(f"Formal split JSON: '{split_name}' has no sgRNA_types.")
        assigned_types[split_name] = types

    # -- Leakage check: no sgRNA_type may appear in more than one split --
    train_val_overlap = assigned_types["train"] & assigned_types["val"]
    train_test_overlap = assigned_types["train"] & assigned_types["test"]
    val_test_overlap = assigned_types["val"] & assigned_types["test"]
    leakage_free = not (train_val_overlap or train_test_overlap or val_test_overlap)

    if not leakage_free:
        overlaps = {}
        if train_val_overlap:
            overlaps["train ∩ val"] = sorted(train_val_overlap)
        if train_test_overlap:
            overlaps["train ∩ test"] = sorted(train_test_overlap)
        if val_test_overlap:
            overlaps["val ∩ test"] = sorted(val_test_overlap)
        raise ValueError(
            f"sgRNA_type leakage detected across formal splits: {overlaps}"
        )

    # -- Assign rows to splits --
    splits: dict[str, pd.DataFrame] = {}
    for split_name in ["train", "val", "test"]:
        splits[split_name] = df[
            df[group_col].isin(assigned_types[split_name])
        ].copy()

    # -- Determine whether this is a full-dataset run --
    is_full_dataset = (
        total_rows_expected is not None
        and len(df) == int(total_rows_expected)
    )
    debug_subset = not is_full_dataset

    # -- Debug-subset gate --
    if debug_subset and not allow_debug_subset:
        raise RuntimeError(
            f"Debug subset detected ({len(df)} rows loaded, "
            f"formal split expects {total_rows_expected}). "
            f"Use allow_debug_subset=True for smoke / debug runs."
        )

    total_assigned = sum(len(v) for v in splits.values())

    # -- Strict full-dataset validation --
    if not debug_subset:
        for split_name in ["train", "val", "test"]:
            json_split = json_splits[split_name]
            actual_len = len(splits[split_name])

            expected_samples = json_split.get("samples")
            if expected_samples is not None and actual_len != int(expected_samples):
                raise RuntimeError(
                    f"Formal split '{split_name}': sample count mismatch — "
                    f"expected {expected_samples}, got {actual_len}."
                )

            sdf = splits[split_name]
            actual_pos = int((sdf["label"] == 1).sum())
            actual_unc = int((sdf["label"] == 0).sum())

            expected_pos = json_split.get("observed_positive")
            if expected_pos is not None and actual_pos != int(expected_pos):
                raise RuntimeError(
                    f"Formal split '{split_name}': observed_positive mismatch — "
                    f"expected {expected_pos}, got {actual_pos}."
                )

            expected_unc = json_split.get("unobserved_candidate")
            if expected_unc is not None and actual_unc != int(expected_unc):
                raise RuntimeError(
                    f"Formal split '{split_name}': unobserved_candidate mismatch — "
                    f"expected {expected_unc}, got {actual_unc}."
                )

    # -- Build metadata --
    label_counts: dict[str, dict[str, int]] = {}
    for split_name, sdf in splits.items():
        c = sdf["label"].value_counts().to_dict()
        label_counts[split_name] = {
            "observed_positive": int(c.get(1, 0)),
            "unobserved_candidate": int(c.get(0, 0)),
        }

    meta: dict[str, Any] = {
        "split_mode": split_mode,
        "group_column": group_col,
        "leakage_safe_by_sgrna_type": leakage_free,
        "total_csv_rows": len(df),
        "total_assigned_rows": total_assigned,
        "total_rows_expected": total_rows_expected,
        "unique_groups_csv": int(df[group_col].nunique()),
        "unique_groups_expected": unique_groups_expected,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "split_label_counts": label_counts,
        "debug_subset": debug_subset,
        "json_source": str(formal_path),
    }

    return splits, meta


# ======================================================================
# 5. Balanced sampler helper (optional)
# ======================================================================

def make_balanced_sampler(
    labels: np.ndarray | list[int],
    replacement: bool = True,
) -> WeightedRandomSampler:
    """Create a ``WeightedRandomSampler`` balanced by class frequency.

    Each sample's weight is ``1 / count_of_its_class`` so that every class
    contributes equally in expectation per batch.

    .. important::
        This sampler is for **training only**.  Validation and test
        evaluation MUST use the original (unbalanced) distribution.

    Parameters
    ----------
    labels : array-like
        1-D array of integer labels (0 or 1).
    replacement : bool
        Whether to sample with replacement (default ``True``, recommended
        for heavy class imbalance).

    Returns
    -------
    WeightedRandomSampler
    """
    labels = np.asarray(labels, dtype=np.int64)
    classes, counts = np.unique(labels, return_counts=True)

    if len(classes) < 2:
        raise ValueError(
            "make_balanced_sampler requires labels with both "
            "observed_positive (1) and unobserved_candidate (0). "
            f"Got only class(es): {classes.tolist()}"
        )

    class_weights = 1.0 / counts.astype(np.float64)
    sample_weights = np.where(labels == classes[0], class_weights[0], class_weights[1])

    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.float64),
        num_samples=len(labels),
        replacement=replacement,
    )
