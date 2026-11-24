"""
Protocol: [use_rnafm=false, split_mode=sgrna_safe, pos_weight<=50]
CRISPR-IP-style encoding: 24 pos x 7 dim (4 OR + 2 direction + 1 PAM).
Official paper: Zhang & Jiang (2022).
"""
import numpy as np
import torch

_ENCODED = {"A": [1,0,0,0], "T": [0,1,0,0], "G": [0,0,1,0], "C": [0,0,0,1],
            "_": [0,0,0,0], "-": [0,0,0,0]}
_POS = {"A":1, "T":2, "G":3, "C":4, "_":5, "-":5}

def encode_pair(sgrna: str, off: str, max_len: int = 24) -> np.ndarray:
    """CRISPR-IP official encoding: (max_len, 7) matrix."""
    s = str(sgrna).upper().replace("_", "-")
    o = str(off).upper().replace("_", "-")
    # left-pad with '-' to max_len (official behavior)
    s = "-" * (max_len - len(s)) + s
    o = "-" * (max_len - len(o)) + o
    s = s[-max_len:]
    o = o[-max_len:]

    feats = np.zeros((max_len, 7), dtype=np.float32)
    for i in range(max_len):
        sb, ob = s[i], o[i]
        sc = np.array(_ENCODED.get(sb, [0,0,0,0]))
        oc = np.array(_ENCODED.get(ob, [0,0,0,0]))
        diff = np.bitwise_or(sc.astype(int), oc.astype(int)).astype(np.float32)
        sp, op = _POS.get(sb, 5), _POS.get(ob, 5)
        if sp == op:
            diff = -diff
            d = np.array([1.0, 1.0])
        elif sp < op:
            d = np.array([1.0, 0.0])
        else:
            d = np.array([0.0, 1.0])
        feats[i, :4] = diff
        feats[i, 4:6] = d
    feats[-3:, 6] = 1.0  # PAM positions (21-23)
    return feats


def collate_fn(batch: list[tuple]) -> tuple[torch.Tensor, torch.Tensor, list, list]:
    """Batch encoder for DataLoader."""
    max_len = 24
    n = len(batch)
    feats = np.zeros((n, 1, max_len, 7), dtype=np.float32)
    labels = np.zeros(n, dtype=np.float32)
    ids_out, sgrnas_out = [], []
    for i, (sg, off, lab, sid, st) in enumerate(batch):
        feats[i, 0] = encode_pair(sg, off, max_len)
        labels[i] = float(lab)
        ids_out.append(str(sid) if sid is not None and str(sid) != "nan" else f"row_{i}")
        sgrnas_out.append(str(st))
    return torch.from_numpy(feats), torch.from_numpy(labels), ids_out, sgrnas_out
