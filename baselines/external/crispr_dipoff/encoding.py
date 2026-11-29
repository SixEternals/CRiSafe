"""
CRISPR-DIPOFF 4-channel encoding: base union one-hot (4-dim) with direction (5-dim).
Protocol: [use_rnafm=false, split_mode=sgrna_safe]
"""
import numpy as np

MAX_LEN = 24
_BASE_MAP = {'A': 0, 'T': 1, 'G': 2, 'C': 3}


def _pad_or_trunc(seq, length=MAX_LEN):
    s = (seq or "").strip().upper().replace("U", "T")
    s = "".join(c for c in s if c in "ATGCN-_")
    if len(s) < length:
        s = "-" * (length - len(s)) + s
    return s[-length:]


def encode_dipoff(on_seq, off_seq):
    """Returns (superposed, superposed_with_dir): (24,4) and (24,5) arrays."""
    on = _pad_or_trunc(on_seq); off = _pad_or_trunc(off_seq)
    sup = np.zeros((MAX_LEN, 4), dtype=np.float32)
    sup_dir = np.zeros((MAX_LEN, 5), dtype=np.float32)
    for i in range(MAX_LEN):
        ob, db = on[i], off[i]
        oi = _BASE_MAP.get(ob, -1); di = _BASE_MAP.get(db, -1)
        if oi >= 0: sup[i, oi] = 1.0
        if di >= 0: sup[i, di] = 1.0
        sup_dir[i, :4] = sup[i]
        if oi >= 0 and di >= 0 and oi != di:
            sup_dir[i, 4] = 1.0  # direction mismatch
    return sup, sup_dir
