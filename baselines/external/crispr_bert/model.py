"""
CRISPR-BERT-style PyTorch reimplementation (BERT-like + CNN branch, not official checkpoint).

Official architecture (model.py):
  - BERT-tiny (L=2, H=256, A=4) on token+segment IDs → BiGRU(40)
  - CNN branch: 4 Conv2D(5,15,25,35) → concat(80) → BiGRU(40)
  - Weighted fusion: 0.2*CNN + 0.8*BERT
  - Dense(128) → Dropout(0.35) → Dense(64) → Dropout(0.35) → softmax(2)

Protocol: [use_rnafm=false, split_mode=sgrna_safe]
"""
import math
import torch
import torch.nn as nn


class MiniBERT(nn.Module):
    """2-layer, 256-dim, 4-head transformer — matches TinyBERT L2/H256/A4."""
    def __init__(self, vocab_size=32, d_model=256, n_layers=2, n_heads=4, max_len=32, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.seg_embed = nn.Embedding(2, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))
        self.dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dropout=dropout,
            batch_first=True, dim_feedforward=d_model * 4,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    def forward(self, token_ids, seg_ids):
        x = self.embed(token_ids) + self.seg_embed(seg_ids) + self.pos_embed[:, :token_ids.size(1), :]
        return self.encoder(self.dropout(x))


class CRISPRBertModel(nn.Module):
    def __init__(self, d_model=256, n_heads=4, dropout=0.35):
        super().__init__()
        self.bert = MiniBERT(d_model=d_model, n_heads=n_heads, dropout=0.1)

        # CNN branch: 4 Conv1D (faithful to official Conv2D but H=1 → Conv1D)
        self.conv1 = nn.Conv1d(7, 5, 1, padding=0)
        self.conv2 = nn.Conv1d(7, 15, 2, padding=0)  # manual pad in forward
        self.conv3 = nn.Conv1d(7, 25, 3, padding=1)
        self.conv4 = nn.Conv1d(7, 35, 5, padding=2)
        self.cnn_gru = nn.GRU(80, 40, bidirectional=True, batch_first=True)

        # BERT branch: BiGRU
        self.bert_gru = nn.GRU(d_model, 40, bidirectional=True, batch_first=True)

        # Fusion + MLP
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(26 * 80, 128), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, x_cnn, bert_ids, seg_ids):
        # CNN branch: (B, 26, 7) → (B, 7, 26) for Conv1D
        x_c = x_cnn.permute(0, 2, 1)  # (B, 7, 26)
        c1 = torch.relu(self.conv1(x_c))
        c2 = torch.relu(self.conv2(torch.nn.functional.pad(x_c, (0, 1))))  # k=2 'same'
        c3 = torch.relu(self.conv3(x_c)); c4 = torch.relu(self.conv4(x_c))
        conv_cat = torch.cat([c1, c2, c3, c4], dim=1)  # (B, 80, 26)
        conv_cat = conv_cat.permute(0, 2, 1)  # (B, 26, 80)
        cnn_out, _ = self.cnn_gru(conv_cat)  # (B, 26, 80)

        # BERT branch
        bert_out = self.bert(bert_ids, seg_ids)  # (B, 26, 256)
        bert_out, _ = self.bert_gru(bert_out)  # (B, 26, 80)

        # Weighted fusion: 0.2 CNN + 0.8 BERT
        fused = 0.2 * cnn_out + 0.8 * bert_out
        return self.classifier(fused)  # (B, 2) logits
