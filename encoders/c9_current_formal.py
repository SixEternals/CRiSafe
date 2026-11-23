"""
Protocol-constrained C9 encoder wrapper for current-formal training.

Constraint #3: Run encoding MUST NOT cross into PAM positions 21-23.
The original encode_c9_matrix computes continuous mismatch state over all
23 positions. This wrapper zeroes bits 7-8 (run state) for positions 21-23
after encoding, preserving the original function unchanged.

Protocol: [use_rnafm=false, split_mode=sgrna_safe]
"""

from __future__ import annotations

from typing import List, Sequence

from utils.sequence import encode_c9_matrix, normalize_sequence


def encode_c9_current_formal(on_seq: str, off_seq: str) -> List[List[int]]:
    """C9 encode with PAM-safe continuous mismatch state.

    Identical to encode_c9_matrix for positions 1-20.
    For positions 21-23 (PAM region), bits 7-8 (continuous mismatch state)
    are zeroed to prevent PAM positions from participating in Run encoding.

    Returns a 23×9 integer matrix.
    """
    matrix = encode_c9_matrix(on_seq, off_seq)
    # Zero out run state bits (7-8) for PAM positions 21-23 (indices 20-22)
    for idx in range(20, 23):
        row = matrix[idx]
        row[7] = 0
        row[8] = 0
    return matrix


class C9CurrentFormalEncoder:
    """protocol-compliant C9 encoder for current-formal baseline training.

    Mirrors the C9Encoder interface but uses encode_c9_current_formal
    to guarantee PAM positions 21-23 are excluded from Run state.
    """

    length: int = 23

    def encode_pair(self, on_seq: str, off_seq: str) -> List[List[int]]:
        return encode_c9_current_formal(on_seq, off_seq)

    def encode_batch(self, pairs: Sequence[tuple[str, str]]) -> List[List[List[int]]]:
        return [self.encode_pair(on_seq, off_seq) for on_seq, off_seq in pairs]

    def normalize_pair(self, on_seq: str, off_seq: str) -> tuple[str, str]:
        return normalize_sequence(on_seq, self.length), normalize_sequence(off_seq, self.length)
