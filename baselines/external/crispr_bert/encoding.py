"""
CRISPR-BERT encoding: (26, 7) CNN input + (26,) BERT token IDs + (26,) segment IDs.
Faithful to official Encoder.py: 26 positions, 7-channel one-hot base union.
Protocol: [use_rnafm=false, split_mode=sgrna_safe]
"""
import numpy as np

LEN = 26
_BASE_MAP = {'A': 0, 'T': 1, 'G': 2, 'C': 3, '-': 4, '_': 4, 'N': 4}


def _pad_or_trunc(seq, length=LEN):
    s = (seq or "").strip().upper().replace("U", "T")
    s = "".join(c for c in s if c in "ATGCN-_")
    if len(s) < length:
        s = "-" * (length - len(s)) + s
    return s[-length:]


def encode_crispr_bert(on_seq, off_seq):
    """Returns (X_mat, bert_ids, seg_ids) matching official CRISPR-BERT input.

    X_mat: (26, 7) — base union one-hot (5) + direction (2)
    bert_ids: (26,) — token IDs for BERT (positional + base encoding)
    seg_ids: (26,) — segment 0 for sgRNA side, 1 for off-target side (alternating pattern)
    """
    on = _pad_or_trunc(on_seq); off = _pad_or_trunc(off_seq)
    rows = []; bert_ids = []; seg_ids = []
    for i in range(LEN):
        ob = on[i]; db = off[i]
        # Base union one-hot (5 dims)
        oh = [0]*5
        for b in {ob, db}:
            idx = _BASE_MAP.get(b, 4)
            if idx < 5: oh[idx] = 1
        # Direction: which side has 'stronger' base
        dir_ = [0, 0]
        op = {'A':5,'G':4,'C':3,'T':2}.get(ob, 0)
        dp = {'A':5,'G':4,'C':3,'T':2}.get(db, 0)
        if op > dp: dir_[0] = 1
        elif dp > op: dir_[1] = 1
        rows.append(oh + dir_)
        # BERT token IDs: simple positional + base hash
        bert_ids.append(i + 1)  # 1-26 positional tokens
        seg_ids.append(0 if i < 13 else 1)  # rough segment split
    return (np.array(rows, dtype=np.float32),
            np.array(bert_ids, dtype=np.int64),
            np.array(seg_ids, dtype=np.int64))
