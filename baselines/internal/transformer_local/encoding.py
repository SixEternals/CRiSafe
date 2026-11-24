"""
Protocol: [use_rnafm=false, split_mode=sgrna_safe, pos_weight<=50]
Constraints honoured by this file:
- The raw sgRNA_seq / off_seq strings never enter the network directly.
- Numeric tensors come from one-hot + match flag + position encodings.
- label=1 = observed_positive, label=0 = unobserved_candidate.
"""

from __future__ import annotations

import numpy as np
import torch

# A, C, G, T/U → 4-dim one-hot.  Others (N, -, etc.) map to all-zero.
_BASE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3}


def _base_onehot(base: str) -> list[float]:
    idx = _BASE_MAP.get(base.upper(), -1)
    if idx < 0:
        return [0.0, 0.0, 0.0, 0.0]
    vec = [0.0, 0.0, 0.0, 0.0]
    vec[idx] = 1.0
    return vec


def encode_pair(sgrna_seq: str, off_seq: str, max_len: int = 23) -> np.ndarray:
    """Encode a single sgRNA/off-target pair into a (max_len, feature_dim) matrix.

    Features (10 dims):
        0-3: sgRNA base one-hot (A/C/G/T)
        4-7: off-target base one-hot (A/C/G/T)
        8:   match flag (1.0 if same base, else 0.0)
        9:   normalized position (0.0–1.0)

    Positions 1-20 are protospacer; 21-23 are PAM (NGG).
    """
    sgrna = str(sgrna_seq).upper().replace("_", "-")
    off = str(off_seq).upper().replace("_", "-")

    seq_len = min(len(sgrna), len(off), max_len)
    features = np.zeros((max_len, 10), dtype=np.float32)

    for i in range(seq_len):
        s_base = sgrna[i]
        o_base = off[i]

        features[i, 0:4] = _base_onehot(s_base)
        features[i, 4:8] = _base_onehot(o_base)
        features[i, 8] = 1.0 if s_base == o_base else 0.0
        features[i, 9] = (i + 1) / float(max_len)

    return features


def encode_batch(sgrna_seqs: list[str], off_seqs: list[str], max_len: int = 23) -> torch.Tensor:
    """Encode a batch of pairs into (batch, max_len, feature_dim) tensor."""
    encoded = [encode_pair(s, o, max_len) for s, o in zip(sgrna_seqs, off_seqs)]
    return torch.from_numpy(np.stack(encoded, axis=0))
