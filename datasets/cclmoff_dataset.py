from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from utils.rnafm import normalize_pair_sequence


@dataclass(frozen=True)
class CCLMoffSample:
    sequence: str
    label: float
    row_id: Any
    sgrna_type: str


class CCLMoffCSVDataset(Dataset):
    """CCLMoff CSV loader for RNA-FM pair inputs.

    Label semantics:
    - 1 = observed_positive
    - 0 = unobserved_candidate
    """

    required_columns = ("sgRNA_seq", "off_seq", "label", "sgRNA_type", "id")

    def __init__(
        self,
        csv_path: str | Path,
        *,
        max_rows: int | None = None,
        observed_positive_cap: int | None = None,
        unobserved_candidate_cap: int | None = None,
        seed: int = 42,
        replace_t_with_u: bool = True,
    ):
        self.csv_path = Path(csv_path)
        self.replace_t_with_u = bool(replace_t_with_u)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CCLMoff CSV not found: {self.csv_path}")

        df = pd.read_csv(self.csv_path, nrows=max_rows, usecols=list(self.required_columns))
        missing = [column for column in self.required_columns if column not in df.columns]
        if missing:
            raise ValueError(f"CCLMoff CSV missing required columns: {missing}")

        df["label"] = df["label"].astype(int)
        invalid_labels = sorted(set(df["label"].tolist()) - {0, 1})
        if invalid_labels:
            raise ValueError(f"CCLMoff CSV has non-binary labels: {invalid_labels}")

        df = self._cap_by_label(
            df,
            observed_positive_cap=observed_positive_cap,
            unobserved_candidate_cap=unobserved_candidate_cap,
            seed=seed,
        )
        self.data = df.reset_index(drop=True)
        self.labels = self.data["label"].to_numpy(dtype=np.int64)

    @staticmethod
    def _cap_by_label(
        df: pd.DataFrame,
        *,
        observed_positive_cap: int | None,
        unobserved_candidate_cap: int | None,
        seed: int,
    ) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        parts: list[pd.DataFrame] = []
        for label_value, cap in ((1, observed_positive_cap), (0, unobserved_candidate_cap)):
            part = df[df["label"] == label_value]
            if cap is not None and len(part) > cap:
                chosen = rng.choice(part.index.to_numpy(), size=cap, replace=False)
                part = part.loc[chosen]
            parts.append(part)
        capped = pd.concat(parts, axis=0)
        if capped.empty:
            raise ValueError("CCLMoff dataset is empty after label caps")
        order = rng.permutation(len(capped))
        return capped.iloc[order].reset_index(drop=True)

    def __len__(self) -> int:
        return int(len(self.data))

    def __getitem__(self, index: int) -> CCLMoffSample:
        row = self.data.iloc[index]
        sequence = normalize_pair_sequence(
            str(row["sgRNA_seq"]),
            str(row["off_seq"]),
            replace_t_with_u=self.replace_t_with_u,
        )
        return CCLMoffSample(
            sequence=sequence,
            label=float(row["label"]),
            row_id=row["id"],
            sgrna_type=str(row["sgRNA_type"]),
        )

    def label_counts(self) -> dict[str, int]:
        observed = int((self.labels == 1).sum())
        unobserved = int((self.labels == 0).sum())
        return {"observed_positive": observed, "unobserved_candidate": unobserved}

    def get_balanced_sampler(self) -> WeightedRandomSampler:
        counts = self.label_counts()
        if counts["observed_positive"] == 0 or counts["unobserved_candidate"] == 0:
            raise ValueError(f"balanced sampler needs both label classes, got {counts}")
        weights_by_label = {
            1: 1.0 / counts["observed_positive"],
            0: 1.0 / counts["unobserved_candidate"],
        }
        weights = torch.tensor([weights_by_label[int(label)] for label in self.labels], dtype=torch.double)
        return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


def load_cclmoff_dataframe(
    csv_path: str | Path,
    *,
    max_rows: int | None = None,
    required_columns: tuple[str, ...] = CCLMoffCSVDataset.required_columns,
) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CCLMoff CSV not found: {path}")
    df = pd.read_csv(path, nrows=max_rows, usecols=list(required_columns))
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"CCLMoff CSV missing required columns: {missing}")
    df = df.copy()
    df["source_row"] = np.arange(len(df), dtype=np.int64)
    df["sgRNA_seq"] = df["sgRNA_seq"].astype(str)
    df["off_seq"] = df["off_seq"].astype(str)
    df["sgRNA_type"] = df["sgRNA_type"].astype(str)
    df["label"] = df["label"].astype(int)
    invalid_labels = sorted(set(df["label"].tolist()) - {0, 1})
    if invalid_labels:
        raise ValueError(f"CCLMoff CSV has non-binary labels: {invalid_labels}")
    return df


class CCLMoffFrameDataset(Dataset):
    """Dataset wrapper over an already split CCLMoff DataFrame."""

    def __init__(self, dataframe: pd.DataFrame, *, replace_t_with_u: bool = True):
        self.data = dataframe.reset_index(drop=True)
        self.replace_t_with_u = bool(replace_t_with_u)
        self.labels = self.data["label"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.data))

    def __getitem__(self, index: int) -> CCLMoffSample:
        row = self.data.iloc[index]
        sequence = normalize_pair_sequence(
            str(row["sgRNA_seq"]),
            str(row["off_seq"]),
            replace_t_with_u=self.replace_t_with_u,
        )
        return CCLMoffSample(
            sequence=sequence,
            label=float(row["label"]),
            row_id=row.get("source_row", row.get("id", index)),
            sgrna_type=str(row["sgRNA_type"]),
        )

    def label_counts(self) -> dict[str, int]:
        observed = int((self.labels == 1).sum())
        unobserved = int((self.labels == 0).sum())
        return {"observed_positive": observed, "unobserved_candidate": unobserved}
