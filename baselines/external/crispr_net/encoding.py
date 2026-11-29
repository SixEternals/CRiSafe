"""
CRISPR-Net 24x7 encoding — faithful PyTorch reimplementation.
Original: Encoder_sgRNA_off.Encoder.on_off_code, left-pad to 24, 7-dim per position.
Protocol: [use_rnafm=false, split_mode=sgrna_safe]
"""
import numpy as np

TLEN = 24

_BASE_ONEHOT = {
    'A': [1, 0, 0, 0, 0],
    'T': [0, 1, 0, 0, 0],
    'G': [0, 0, 1, 0, 0],
    'C': [0, 0, 0, 1, 0],
    '_': [0, 0, 0, 0, 1],
    '-': [0, 0, 0, 0, 0],
}
_DIR_PRIORITY = {'A': 5, 'G': 4, 'C': 3, 'T': 2, '_': 1, '-': 0}


def _left_pad(seq: str, length: int = TLEN) -> str:
    s = (seq or "").strip().upper().replace("U", "T")
    s = "".join(c for c in s if c in "ATGCN-_")
    if len(s) < length:
        s = "-" * (length - len(s)) + s
    return s[-length:]


def encode_crispr_net(on_seq: str, off_seq: str) -> np.ndarray:
    """Encode an sgRNA/off-target pair into CRISPR-Net 24x7 format.

    Returns np.ndarray of shape (24, 7), dtype float32.
    """
    on_seq = _left_pad(on_seq)
    off_seq = _left_pad(off_seq)

    rows = []
    for i in range(TLEN):
        on_b = on_seq[i]
        off_b = off_seq[i]
        # N in sgRNA → use off-target base
        if on_b == 'N':
            on_b = off_b

        # Base union (bitwise OR of one-hot vectors)
        on_hot = _BASE_ONEHOT.get(on_b, [0, 0, 0, 0, 0])
        off_hot = _BASE_ONEHOT.get(off_b, [0, 0, 0, 0, 0])
        diff = [int(on_hot[j] or off_hot[j]) for j in range(5)]

        # Direction code
        dir_code = [0, 0]
        op = _DIR_PRIORITY.get(on_b, 0)
        dp = _DIR_PRIORITY.get(off_b, 0)
        if op > dp:
            dir_code[0] = 1
        elif dp > op:
            dir_code[1] = 1

        rows.append(diff + dir_code)

    return np.array(rows, dtype=np.float32)
