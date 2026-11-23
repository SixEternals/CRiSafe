"""Parameter-matched plain-CNN control for the CRISafe run view.

Same information as the deployed view (per-position guide-target base-pair
identity for positions 1-20), fixed one-hot input instead of a learned token
embedding, two kernel-3 convolutions (effective receptive field 5), same
output shape (B, 20, d_model). No run-state labels are supplied.
"""
from __future__ import annotations
import torch
import torch.nn as nn


class PlainPairCNNEncoder(nn.Module):
    def __init__(self, d_model: int = 128, length: int = 20, dropout: float = 0.2,
                 mid_channels: int = 237):
        super().__init__()
        self.d_model = int(d_model)
        self.length = int(length)
        self.mid_channels = int(mid_channels)
        self.register_buffer("eye", torch.eye(16), persistent=False)
        self.pos_embed = nn.Parameter(torch.empty(self.length, 16))
        self.context_cnn = nn.Sequential(
            nn.Conv1d(16, self.mid_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(self.mid_channels, self.d_model, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)
        for m in self.context_cnn.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_uniform_(m.weight.data)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, base_pair_indices, off_seqs=None):
        ids = base_pair_indices
        if not isinstance(ids, torch.Tensor):
            raise TypeError("PlainPairCNNEncoder expects a tensor of base-pair ids")
        if ids.dtype != torch.long:
            ids = ids.long()
        if ids.dim() != 2 or ids.shape[1] != self.length:
            raise ValueError(f"expected (B, {self.length}), got {tuple(ids.shape)}")
        x = self.eye[ids.to(self.pos_embed.device)]
        x = x + self.pos_embed.unsqueeze(0)
        x = self.context_cnn(x.transpose(1, 2)).transpose(1, 2)
        return x
