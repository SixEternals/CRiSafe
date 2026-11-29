"""
Protocol: [use_rnafm=false, use_dna_fm=true, freeze_dna_fm=true, split_mode=sgrna_safe]
Nucleotide Transformer tokenization + sequence normalization.
"""
import torch

_FM_NAME = "InstaDeepAI/nucleotide-transformer-500m-human-ref"
_tokenizer = None
_model = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        from transformers import AutoTokenizer
        _tokenizer = AutoTokenizer.from_pretrained(_FM_NAME, trust_remote_code=True)
    return _tokenizer


def get_model(device="cpu"):
    """Load frozen backbone (cached after first call)."""
    global _model
    if _model is None:
        from transformers import AutoModel
        _model = AutoModel.from_pretrained(_FM_NAME, trust_remote_code=True).to(device)
        for p in _model.parameters():
            p.requires_grad = False
        _model.eval()
    return _model


def normalize_seq(seq: str) -> tuple[str, dict]:
    """Uppercase, U→T, non-ACGT→N, -→N. Returns (normalized, stats)."""
    stats = {"len": len(seq), "U_to_T": 0, "dash_to_N": 0, "other_to_N": 0}
    chars = []
    for c in str(seq).upper():
        if c == "U":
            chars.append("T"); stats["U_to_T"] += 1
        elif c == "-":
            chars.append("N"); stats["dash_to_N"] += 1
        elif c in "ACGT":
            chars.append(c)
        elif c == "N":
            chars.append("N")
        else:
            chars.append("N"); stats["other_to_N"] += 1
    return "".join(chars), stats


def tokenize_pair(sg: str, off: str) -> torch.Tensor:
    """Tokenize sgRNA + off-target pair. Returns token_ids (1, L)."""
    tok = get_tokenizer()
    sg_norm, _ = normalize_seq(sg)
    off_norm, _ = normalize_seq(off)
    combined = sg_norm + off_norm  # concatenate, like official NT usage
    tokens = tok(combined, return_tensors="pt", truncation=True, max_length=512)
    return tokens["input_ids"]


def embed_pair(sg: str, off: str, model: torch.nn.Module, device: str) -> torch.Tensor:
    """Frozen backbone forward → mean-pooled embedding (1280,)."""
    tokens = tokenize_pair(sg, off).to(device)
    with torch.no_grad():
        out = model(input_ids=tokens)
    emb = out.last_hidden_state.mean(dim=1)  # mean pooling
    return emb.squeeze(0).cpu().half()  # float16
