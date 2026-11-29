"""
DeepCRISPR 4-channel one-hot encoding (23 positions × A/T/G/C).
Protocol: [use_rnafm=false, split_mode=sgrna_safe]
"""
import numpy as np

LEN = 23
_MAP = {'A': 0, 'T': 1, 'G': 2, 'C': 3}


def _pad_or_trunc(seq, length=LEN):
    s = (seq or "").strip().upper().replace("U", "T")
    s = "".join(c for c in s if c in "ATGCN-_")
    if len(s) < length: s = "-" * (length - len(s)) + s
    return s[-length:]


def encode_deepcrispr(on_seq, off_seq):
    """Returns (sg_onehot, ot_onehot): two (23, 4) arrays."""
    on = _pad_or_trunc(on_seq); off = _pad_or_trunc(off_seq)
    sg = np.zeros((LEN, 4), dtype=np.float32)
    ot = np.zeros((LEN, 4), dtype=np.float32)
    for i in range(LEN):
        sg[i, _MAP.get(on[i], -1) if on[i] in _MAP else 0] = 1.0
        ot[i, _MAP.get(off[i], -1) if off[i] in _MAP else 0] = 1.0
    return sg, ot
