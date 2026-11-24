"""
Loads pre-tokenized training data directly from .pt files, skipping the CPU
tokenization step.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


class PrecomputedTokenDataset(Dataset):
    """Loads pre-tokenized data from a .pt file for zero-CPU training.

    The .pt file must contain:
        tokens:  LongTensor  (N, seq_len)
        labels:  FloatTensor (N,)
        ids:     list[str]   (N,)
        sgRNA_types: list[str] (N,)
    """

    def __init__(self, pt_path: str | Path):
        pt_path = Path(pt_path)
        if not pt_path.exists():
            raise FileNotFoundError(f"Precomputed token file not found: {pt_path}")

        data = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        self.tokens: torch.Tensor = data["tokens"]
        self.labels: torch.Tensor = data["labels"]
        self.ids: list = data.get("ids", [])
        self.sgrna_types: list = data.get("sgRNA_types", [])
        self.n_samples: int = int(data.get("n_samples", len(self.labels)))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.tokens[index], self.labels[index]

    def __len__(self) -> int:
        return self.n_samples

    def label_counts(self) -> dict[str, int]:
        obs = int((self.labels == 1).sum().item())
        return {
            "observed_positive": obs,
            "unobserved_candidate": self.n_samples - obs,
        }
