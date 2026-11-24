"""
Protocol: [use_rnafm=false, split_mode=sgrna_safe, pos_weight<=50]
BiLSTM binary classifier for off-target prediction.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BiLSTMPool(nn.Module):
    """BiLSTM encoder with configurable pooling + MLP head."""

    def __init__(
        self,
        feature_dim: int = 10,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = True,
        pooling: str = "max",
        mlp_hidden_dims: list[int] | None = None,
        mlp_dropout: float = 0.2,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional
        self.pooling = pooling

        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        lstm_out = hidden_dim * (2 if bidirectional else 1)

        if mlp_hidden_dims is None:
            mlp_hidden_dims = [64, 32]

        layers = []
        prev = lstm_out
        for hd in mlp_hidden_dims:
            layers.append(nn.Linear(prev, hd))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(mlp_dropout))
            prev = hd
        layers.append(nn.Linear(prev, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, return_logits: bool = True) -> torch.Tensor:
        """x: (batch, seq_len, feature_dim)"""
        out, _ = self.lstm(x)  # (batch, seq_len, hidden*2)

        if self.pooling == "max":
            pooled, _ = out.max(dim=1)
        elif self.pooling == "mean":
            pooled = out.mean(dim=1)
        else:
            # last step
            pooled = out[:, -1, :]

        logits = self.head(pooled)  # (batch, 1)
        if return_logits:
            return logits
        return torch.sigmoid(logits)
