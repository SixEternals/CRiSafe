"""Discrete run-state input encoder for the run view.

Companion to LearnableRunEncoder: the same 20x128 position embedding and the
same two kernel-3 context convolutions, but the per-position input token is
one of five discrete run-state classes computed on the fly from the
guide/target pair:

    match    canonical guide-target match
    isolated mismatch run of length 1
    run2     mismatch run of length 2
    run3p    mismatch run of length 3 or more
    neutral  a gap or unknown character on either side

Run grouping reuses the C9 mismatch-state logic of utils/sequence.py
(_continuous_state_codes over the mismatch mask), computed over positions
1-20 only, so PAM positions 21-23 never enter the run states. The sequence
parse is the deployed one -- normalize_sequence(s, 23)[:20] on both sides --
so 24-nt records behave exactly as they do in the learnable base-pair view.

A position whose raw character is N or - on either side is neutral, whether
or not canonical_pair() folds the unknown side into the other base for the
event/run computation; a single N therefore neither breaks a mismatch run nor
counts as a match.

Select this encoder with model.run_view_input: states
(configs/bl5_v7_runstate.yaml). The default model.run_view_input: pairs keeps
the released base-pair-token run view; the four states are the manuscript's
analysis vocabulary, and this module is the variant that supplies them as
model inputs.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from utils.guardrails import check_run_encoding_positions
from utils.sequence import (
    _continuous_state_codes,
    canonical_pair,
    event_name_from_pair,
    normalize_sequence,
)


RUN_STATE_MATCH = 0
RUN_STATE_ISOLATED = 1
RUN_STATE_RUN2 = 2
RUN_STATE_RUN3P = 3
RUN_STATE_NEUTRAL = 4

RUN_STATE_NAMES = ("match", "isolated", "run2", "run3p", "neutral")
NUM_RUN_STATES = len(RUN_STATE_NAMES)


def run_state_sequence(on_seq: str, off_seq: str, *, length: int = 20) -> list[int]:
    """Classify positions 1-20 of one guide/target pair into run-state ids.

    Returns a list of `length` integers in [0, NUM_RUN_STATES).
    """
    on_20 = normalize_sequence(str(on_seq), length=23)[:length]
    off_20 = normalize_sequence(str(off_seq), length=23)[:length]
    pairs = [canonical_pair(o, d) for o, d in zip(on_20, off_20)]
    mismatch_mask = [event_name_from_pair(o, d) == "mismatch" for o, d in pairs]
    codes = _continuous_state_codes(mismatch_mask)
    states: list[int] = []
    for raw_on, raw_off, code in zip(on_20, off_20, codes):
        if raw_on in ("N", "-") or raw_off in ("N", "-"):
            states.append(RUN_STATE_NEUTRAL)
        elif code == 0:
            states.append(RUN_STATE_MATCH)
        else:
            states.append(code)
    return states


def encode_run_state_codes(
    sgrna_seqs: Sequence[str],
    off_seqs: Sequence[str],
    *,
    length: int = 20,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return run-state class ids with shape (B, 20), excluding PAM positions."""
    if len(sgrna_seqs) != len(off_seqs):
        raise ValueError(f"sequence count mismatch: {len(sgrna_seqs)} vs {len(off_seqs)}")
    rows = [run_state_sequence(s, o, length=length) for s, o in zip(sgrna_seqs, off_seqs)]
    check_run_encoding_positions(length, max_pos=20, name="RunStateEncoder.states")
    return torch.tensor(rows, dtype=torch.long, device=device)


class RunStateEncoder(nn.Module):
    """Discrete run-state embedding + position encoding + context CNN.

    Embedding(5, 128) + 20x128 position embedding + two 128->128 kernel-3
    convolutions: 640 + 2,560 + 98,560 = 101,760 parameters (the base-pair
    token encoder carries 103,168).
    """

    def __init__(self, d_model: int = 128, length: int = 20, dropout: float = 0.2):
        super().__init__()
        if length != 20:
            raise ValueError("RunStateEncoder is constrained to 20nt protospacer inputs")
        self.d_model = int(d_model)
        self.length = int(length)
        self.state_embed = nn.Embedding(NUM_RUN_STATES, self.d_model)
        self.pos_embed = nn.Parameter(torch.empty(self.length, self.d_model))
        self.context_cnn = nn.Sequential(
            nn.Conv1d(self.d_model, self.d_model, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(self.d_model, self.d_model, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.state_embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)
        for module in self.context_cnn.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_uniform_(module.weight.data)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, state_codes: torch.Tensor) -> torch.Tensor:
        """Return H_run with shape (B, 20, d_model)."""
        if not isinstance(state_codes, torch.Tensor):
            raise TypeError("RunStateEncoder.forward expects a tensor of run-state class ids")
        ids = state_codes
        if ids.dtype != torch.long:
            ids = ids.long()
        if ids.dim() != 2 or ids.shape[1] != self.length:
            raise ValueError(f"state_codes must have shape (B, 20), got {tuple(ids.shape)}")
        check_run_encoding_positions(ids.shape[1], max_pos=20, name="RunStateEncoder.forward")
        x = self.state_embed(ids.to(self.pos_embed.device))
        x = x + self.pos_embed.unsqueeze(0)
        x = self.context_cnn(x.transpose(1, 2)).transpose(1, 2)
        return x


__all__ = [
    "NUM_RUN_STATES",
    "RUN_STATE_NAMES",
    "RunStateEncoder",
    "encode_run_state_codes",
    "run_state_sequence",
]