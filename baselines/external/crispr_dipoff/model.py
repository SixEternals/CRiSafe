"""
CRISPR-DIPOFF-style PyTorch reimplementation: BiLSTM + MLP.
Protocol: [use_rnafm=false, split_mode=sgrna_safe]
"""
import torch
import torch.nn as nn


class CRISPRDipoffModel(nn.Module):
    def __init__(self, input_dim=5, hidden_size=512, lstm_layers=1,
                 num_hidden_layers=2, dropout_prob=0.4):
        super().__init__()
        self.bilstm = nn.LSTM(input_dim, hidden_size, num_layers=lstm_layers,
                              batch_first=True, bidirectional=True)
        h_dim = hidden_size * 2  # bidirectional
        layers = []
        in_size = h_dim
        for _ in range(num_hidden_layers):
            out_size = in_size // 2
            layers.append(nn.Linear(in_size, out_size))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout_prob))
            in_size = out_size
        self.mlp = nn.Sequential(*layers)
        self.output = nn.Linear(in_size, 2)

    def forward(self, x):
        # x: (B, 24, 5)
        out, _ = self.bilstm(x)
        out = out[:, -1, :]  # last hidden state
        out = self.mlp(out)
        return self.output(out)  # (B, 2) logits
