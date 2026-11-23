"""PAM encoder for protospacer-adjacent positions 21-23.

PAM positions 21-23 are encoded here and never enter the Run
mismatch-state computation; the model forward consumes numeric one-hot
tensors only, never raw sequence strings.

Fixed experiment settings for this encoder: use_rnafm=False
(freeze_rnafm not applicable), split_mode=sgrna_safe, pos_weight=None.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from utils.sequence import normalize_sequence


BASE_TO_INDEX = {
    "A": 0,
    "T": 1,
    "U": 1,
    "G": 2,
    "C": 3,
}


def encode_pam_onehot(
    off_seqs: Sequence[str],
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Encode off-target PAM positions 21-23 as a (B, 12) one-hot tensor.

    Unknown or gap characters are left as all-zero for that PAM position instead
    of being folded into a real base category.
    """
    rows = torch.zeros((len(off_seqs), 12), dtype=dtype, device=device)
    for row, off_seq in enumerate(off_seqs):
        # The PAM is the terminal trinucleotide of the candidate site. Records
        # may store a 21-nt protospacer plus PAM (24 characters) when the guide
        # carries an indel, so a fixed [20:23] window is invalid for those rows.
        raw = str(off_seq).strip().upper().replace("U", "T")
        pam = raw[-3:]
        if len(pam) != 3:
            pam = pam.rjust(3, "-")
        for pos, base in enumerate(pam):
            idx = BASE_TO_INDEX.get(base.upper())
            if idx is not None:
                rows[row, pos * 4 + idx] = 1.0
    return rows


class PAMEncoder(nn.Module):
    """Small MLP over numeric PAM one-hot features."""

    def __init__(self, d_out: int = 16):
        super().__init__()
        self.d_out = int(d_out)
        self.pam_seq_embed = nn.Sequential(
            nn.Linear(12, self.d_out),
            nn.ReLU(inplace=True),
            nn.Linear(self.d_out, self.d_out),
        )

    def forward(self, pam_onehot: torch.Tensor) -> torch.Tensor:
        if not isinstance(pam_onehot, torch.Tensor):
            raise TypeError("PAMEncoder.forward expects a numeric one-hot tensor, not raw sequence strings")
        if pam_onehot.dim() != 2 or pam_onehot.shape[1] != 12:
            raise ValueError(f"pam_onehot must have shape (B, 12), got {tuple(pam_onehot.shape)}")
        return self.pam_seq_embed(pam_onehot.float())


__all__ = ["PAMEncoder", "encode_pam_onehot"]
