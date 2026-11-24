"""
AttenToCrispr-inspired encoding: overlapping k-mer tokenization of sgRNA/off-target pairs.

Original paper encodes sequences as overlapping "words" of length word_len,
then embeds them. This implementation tokenizes sgRNA_seq and off_seq into
overlapping 3-mer tokens, producing fixed-length integer sequences for the
transformer input.

Protocol: [use_rnafm=false, split_mode=sgrna_safe]
"""
import numpy as np

KMER = 3
MAX_LEN = 23


def _clean(seq: str) -> str:
    s = (seq or "").strip().upper().replace("U", "T")
    return "".join(c for c in s if c in "ATGC")


def _kmer_tokenize(seq: str, k: int = KMER, pad: bool = True) -> list[int]:
    """Convert sequence to overlapping k-mer token indices.
    Vocabulary: 4^k possible tokens. Padding/unknown → 0.
    """
    seq = _clean(seq)
    tokens = []
    for i in range(len(seq) - k + 1):
        kmer = seq[i:i + k]
        idx = 0
        for j, base in enumerate(kmer):
            if base == 'A':
                idx += 0 * (4 ** (k - 1 - j))
            elif base == 'T':
                idx += 1 * (4 ** (k - 1 - j))
            elif base == 'G':
                idx += 2 * (4 ** (k - 1 - j))
            elif base == 'C':
                idx += 3 * (4 ** (k - 1 - j))
        tokens.append(idx + 1)  # +1 to reserve 0 for padding
    return tokens


def encode_attentocrispr(on_seq: str, off_seq: str) -> np.ndarray:
    """Encode sgRNA/off-target pair as tokenized sequences.

    Returns np.ndarray of shape (2, FIXED_LEN=23) — always fixed size for batch collation.
    Row 0 = sgRNA tokens, Row 1 = off-target tokens. Padding → 0.
    """
    FIXED_LEN = 23
    on_tokens = _kmer_tokenize(on_seq)
    off_tokens = _kmer_tokenize(off_seq)

    def pad_or_trunc(tokens):
        if len(tokens) < FIXED_LEN:
            return tokens + [0] * (FIXED_LEN - len(tokens))
        return tokens[:FIXED_LEN]

    return np.array([pad_or_trunc(on_tokens), pad_or_trunc(off_tokens)], dtype=np.int64)
