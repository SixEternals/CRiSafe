"""
Protocol: [use_rnafm=false (NO RNA-FM; freeze_rnafm N/A), split_mode=sgrna_safe, pos_weight<=50]
Transformer encoder + MLP binary classifier for off-target prediction.
Local reimplementation baseline — NOT CRISPR-DNT official model.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, :x.size(1), :])


class TransformerClassifier(nn.Module):
    """Transformer encoder + max-pool MLP for off-target classification."""

    def __init__(
        self,
        feature_dim: int = 10,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.2,
        mlp_hidden_dims: list[int] | None = None,
        max_len: int = 128,
    ):
        super().__init__()
        self.input_proj = nn.Linear(feature_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        if mlp_hidden_dims is None:
            mlp_hidden_dims = [64, 32]
        prev = d_model
        layers = []
        for hd in mlp_hidden_dims:
            layers.append(nn.Linear(prev, hd))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = hd
        layers.append(nn.Linear(prev, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, return_logits: bool = True) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.encoder(x)
        x, _ = x.max(dim=1)  # max pooling over seq_len
        logits = self.head(x)
        if return_logits:
            return logits
        return torch.sigmoid(logits)
