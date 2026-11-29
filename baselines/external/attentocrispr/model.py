"""
AttenToCrispr faithful PyTorch reimplementation for off-target prediction.

Based on the official architecture (attention_model.py):
  - Token embedding + positional embedding
  - Transformer encoder layers
  - Output FF → 2-class logits

Protocol: [use_rnafm=false, split_mode=sgrna_safe]
"""
import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 24, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:d_model // 2])
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])


class AttenToCrisprModel(nn.Module):
    """Faithful reimplementation of AttenToCrispr off-target transformer.

    Input: (B, 2, L) integer token indices
    Output: (B, 2) class logits for CrossEntropyLoss
    """
    def __init__(self, vocab_size: int = 65, d_model: int = 128,
                 n_layers: int = 3, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoder = PositionalEncoding(d_model, max_len=24, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dropout=dropout,
            batch_first=True, dim_feedforward=d_model * 4,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        # Pool both sequences separately and concat
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 2, L) → process each sequence through shared encoder
        B, S, L = x.shape
        # Embed both sequences
        x_on = self.embedding(x[:, 0, :])  # (B, L, d_model)
        x_off = self.embedding(x[:, 1, :])  # (B, L, d_model)
        # Stack for batch encoding
        x_all = torch.cat([x_on, x_off], dim=0)  # (2B, L, d_model)
        x_all = self.pos_encoder(x_all)
        x_all = self.encoder(x_all)
        # Mean pool each
        pooled = x_all.mean(dim=1)  # (2B, d_model)
        pooled_on = pooled[:B]
        pooled_off = pooled[B:]
        combined = torch.cat([pooled_on, pooled_off], dim=-1)  # (B, 2*d_model)
        return self.classifier(combined)  # (B, 2) — logits, NOT probabilities
