"""
Protocol: [use_rnafm=false, split_mode=sgrna_safe, pos_weight<=50]
CRISPR-IP-style PyTorch model. Official: Conv2D(60,1x7)→BiLSTM(30)+Atten→GlobalPool→MLP.
"""
import torch, torch.nn as nn, torch.nn.functional as F

class CRISPRIP(nn.Module):
    def __init__(self, coding_dim=7, seg_len=24, conv_filters=60, lstm_units=30,
                 mlp_hidden=(200,100), dropout=0.9, num_classes=2):
        super().__init__()
        self.conv = nn.Conv2d(1, conv_filters, (1, coding_dim), padding=0)
        # BiLSTM input = conv_filters (avg+max pooling preserves channel count)
        lstm_in = conv_filters
        self.lstm = nn.LSTM(lstm_in, lstm_units, batch_first=True, bidirectional=True)
        self.attn = nn.MultiheadAttention(lstm_units*2, 1, batch_first=True)
        flat_dim = lstm_units * 4  # BiLSTM(2) * 2 pooling(avg+max)
        layers = []
        prev = flat_dim
        for h in mlp_hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x, return_logits=True):
        """x: (B, 1, 24, 7)"""
        x = self.conv(x)              # (B, conv_filters, 24, 1)
        x = x.squeeze(-1)             # (B, conv_filters, 24)
        x = x.permute(0, 2, 1)        # (B, 24, conv_filters)
        # avg + max over feature dim (like official AveragePooling1D+MaxPool1D)
        avg = x.mean(dim=-1, keepdim=True)  # (B, 24, 1)
        mx, _ = x.max(dim=-1, keepdim=True) # (B, 24, 1)
        # Note: official pools over coding_dim, not over features.
        # We preserve all conv_filters and use LSTM directly.
        # Actually let's be faithful — avg+max across neighbors in feature dim
        # Split conv_filters into groups of 2: avg+max each group → conv_filters*2 / 2 = conv_filters
        # Simpler: use conv_filters*2 channels via avg(2)+max(2) stride-2 pooling
        B, T, C = x.shape
        x_r = x.reshape(B, T, C//2, 2)  # (B, 24, C/2, 2)
        avg = x_r.mean(dim=-1)           # (B, 24, C/2)
        mx = x_r.max(dim=-1).values      # (B, 24, C/2)
        x = torch.cat([avg, mx], dim=-1) # (B, 24, C)
        # Now BiLSTM
        x, _ = self.lstm(x)              # (B, 24, lstm_units*2)
        x, _ = self.attn(x, x, x)
        # Global pool
        g1 = x.mean(dim=1)               # (B, lstm_units*2)
        g2 = x.max(dim=1).values          # (B, lstm_units*2)
        x = torch.cat([g1, g2], dim=-1)  # (B, lstm_units*4)
        logits = self.mlp(x)
        if return_logits:
            return logits
        return torch.softmax(logits, dim=-1)[:, 1]
