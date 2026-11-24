"""
ProtRNA — the CCLMoff reference model (RNA-FM backbone + MLP head).

Sequences enter the model as RNA-FM tokens; every configuration item
(freeze_rnafm, dropout, hidden_dim, repr_layer) is passed explicitly by the
caller, with no implicit defaults inside this file.
"""

import os
from argparse import Namespace
from contextlib import nullcontext

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# RNA-FM import compatibility helpers
# ---------------------------------------------------------------------------

def _try_import_rnafm():
    """Try importing RNA-FM pretrained module.

    Attempts the current package name first (``fm``, from ``rna-fm``),
    then falls back to the legacy import path (``rnafm.fm``) used by the
    original CCLMoff codebase.
    """
    try:
        from fm import pretrained as rnapretrained  # rna-fm >= 0.2.2
    except ImportError:
        try:
            from rnafm.fm import pretrained as rnapretrained  # legacy
        except ImportError:
            raise ImportError(
                "RNA-FM package not found. Install with: pip install rna-fm"
            )
    return rnapretrained


def _torch_load_context():
    """PyTorch 2.6+ safe-globals context for the RNA-FM checkpoint.

    The checkpoint stores its training args as ``argparse.Namespace``.
    PyTorch ≥ 2.6 defaults to ``weights_only=True``, which rejects that type.
    This context allow-lists ``Namespace`` so the audited local checkpoint
    can be loaded without disabling ``weights_only`` globally.
    """
    try:
        return torch.serialization.safe_globals([Namespace])
    except AttributeError:  # torch < 2.6 — no context manager needed
        return nullcontext()


def _resolve_checkpoint_path(checkpoint_path=None):
    """Resolve RNA-FM checkpoint path.

    Priority:
    1. Explicit *checkpoint_path* argument.
    2. Project default ``data/rnafm/checkpoints/RNA-FM_pretrained.pth``
       (relative to CWD, which is expected to be the repo root).
    3. ``None`` — the loader will attempt auto-download.
    """
    if checkpoint_path is not None:
        return checkpoint_path
    default = os.path.join("data", "rnafm", "checkpoints", "RNA-FM_pretrained.pth")
    if os.path.exists(default):
        return default
    return None


def load_rnafm_backbone(checkpoint_path=None):
    """Load RNA-FM t12 backbone and return ``(model, alphabet)``.

    Tries ``rna_fm_t12()`` first (rna-fm ≥ 0.2.2), then the legacy
    ``esm1b_rna_t12()``.  If *checkpoint_path* is provided and exists,
    it is passed to the loader; otherwise the loader may auto-download.
    """
    rnapretrained = _try_import_rnafm()
    ckpt = _resolve_checkpoint_path(checkpoint_path)

    # Resolve the correct factory function
    if hasattr(rnapretrained, "rna_fm_t12"):
        load_fn = rnapretrained.rna_fm_t12
    elif hasattr(rnapretrained, "esm1b_rna_t12"):
        load_fn = rnapretrained.esm1b_rna_t12
    else:
        raise RuntimeError(
            "RNA-FM package found but neither rna_fm_t12() nor "
            "esm1b_rna_t12() is available. Check rna-fm package version."
        )

    with _torch_load_context():
        if ckpt is not None:
            return load_fn(ckpt)
        return load_fn()


# ---------------------------------------------------------------------------
# ProtRNA — CCLMoff model
# ---------------------------------------------------------------------------

class ProtRNA(nn.Module):
    """CCLMoff RNA-FM + MLP model for off-target prediction.

    Parameters
    ----------
    freeze_rnafm : bool
        Must be explicitly ``True`` or ``False``.  There is **no default** —
        callers are forced to decide at the call site.
    dropout : float
        Dropout rate for the MLP head (default 0.2, matching original CCLMoff).
    hidden_dim : int
        Hidden dimension of the MLP head (default 64).
    repr_layer : int
        Which RNA-FM layer to extract the ``[CLS]`` representation from
        (default 12 — the final layer).
    checkpoint_path : str or None
        Path to an RNA-FM checkpoint file.  When ``None``, the project default
        ``data/rnafm/checkpoints/RNA-FM_pretrained.pth`` is used if it exists;
        otherwise the loader will attempt to download from the RNA-FM server.

    Raises
    ------
    ValueError
        If *freeze_rnafm* is not explicitly ``True`` or ``False``.
    """

    _FREEZE_SENTINEL: object = object()

    def __init__(
        self,
        freeze_rnafm: bool = _FREEZE_SENTINEL,  # pyright: ignore[reportArgumentType]
        dropout: float = 0.2,
        hidden_dim: int = 64,
        repr_layer: int = 12,
        checkpoint_path: str | None = None,
    ):
        if freeze_rnafm is ProtRNA._FREEZE_SENTINEL:
            raise ValueError(
                "freeze_rnafm must be explicitly set to True or False "
                "(no default allowed)."
            )
        if not isinstance(freeze_rnafm, bool):
            raise TypeError(
                f"freeze_rnafm must be a bool, got {type(freeze_rnafm).__name__}."
            )

        super().__init__()

        self.repr_layer = repr_layer
        self.freeze_rnafm = freeze_rnafm
        self.hidden_dim = hidden_dim

        # -- RNA-FM backbone -------------------------------------------------
        self.rna_model, self.rna_alphabet = load_rnafm_backbone(checkpoint_path)

        if freeze_rnafm:
            for p in self.rna_model.parameters():
                p.requires_grad = False
            self.rna_model.eval()

        # -- MLP head --------------------------------------------------------
        self.dense1 = nn.Linear(640, hidden_dim)
        self.dense2 = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.elu = nn.ELU()

        # Kaiming-uniform init (same spirit as original CCLMoff)
        for m in [self.dense1, self.dense2]:
            torch.nn.init.kaiming_uniform_(m.weight.data)

    # ------------------------------------------------------------------ #
    #  Public helpers
    # ------------------------------------------------------------------ #

    def get_alphabet(self):
        """Return the RNA-FM alphabet (for external tokenization)."""
        return self.rna_alphabet

    def train(self, mode: bool = True):
        """Override ``nn.Module.train()`` to keep a frozen backbone in eval mode.

        When ``freeze_rnafm=True``, calling ``model.train()`` (the standard
        training-loop pattern) would normally switch the entire model to
        training mode, including the RNA-FM backbone.  This override forces the
        backbone back to eval mode so that batch-norm statistics and dropout
        inside the pretrained weights are not perturbed.
        """
        super().train(mode)
        if self.freeze_rnafm:
            self.rna_model.eval()
        return self

    # ------------------------------------------------------------------ #
    #  Forward
    # ------------------------------------------------------------------ #

    def forward(self, tokens, return_logits=False):
        """Forward pass.

        Parameters
        ----------
        tokens : torch.LongTensor
            Tokenized sequences (``[batch, seq_len]``), pre-tokenized by the
            RNA-FM alphabet / batch-converter.  Raw strings must NOT be passed
            directly.
        return_logits : bool
            - ``False`` (default): return **sigmoid probabilities** [0, 1],
              compatible with the original CCLMoff inference interface.
            - ``True``: return **raw logits** for stable training with
              ``BCEWithLogitsLoss`` or focal loss.

        Returns
        -------
        torch.Tensor
            Shape ``(batch, 1)`` — probabilities or logits depending on
            *return_logits*.
        """
        rna_results = self.rna_model(
            tokens, repr_layers=[self.repr_layer], return_contacts=False
        )
        seq_emb = rna_results["representations"][self.repr_layer]
        seq_emb = seq_emb[:, 0, :]  # [CLS] token

        dense1_out = self.elu(self.dropout(self.dense1(seq_emb)))
        logits = self.dense2(self.dropout(dense1_out))

        if return_logits:
            return logits
        return torch.sigmoid(logits)
