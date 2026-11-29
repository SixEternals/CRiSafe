"""
CRISPR-Net PyTorch faithful reimplementation.

Original Keras architecture (from structure.json + CRISPR_Net.py):
  Input: (1, 24, 7) channels_first
  Conv2D branch_0: filters=10, kernel=(1,1), activation=relu
  Conv2D branch_1: filters=10, kernel=(1,2), activation=relu
  Conv2D branch_2: filters=10, kernel=(1,3), activation=relu
  Conv2D branch_3: filters=10, kernel=(1,5), activation=relu
  Concat: [inputs, branch_0, branch_1, branch_2, branch_3] → (1, 24, 47)
  Reshape → (24, 47)
  Bidirectional LSTM: units=15, return_sequences=True → (24, 30)
  Flatten → (720,)
  Dense(80, relu)
  Dense(20, relu)
  Dropout(0.35)
  Dense(1, sigmoid)

Protocol: [use_rnafm=false, split_mode=sgrna_safe]
"""
import torch
import torch.nn as nn


class CRISPRNetModel(nn.Module):
    def __init__(self, dropout: float = 0.35):
        super().__init__()
        # Keras 'same' padding → PyTorch needs manual padding for odd kernels
        self.branch0 = nn.Sequential(
            nn.Conv2d(7, 10, kernel_size=(1, 1), padding=(0, 0)),
            nn.ReLU(inplace=True),
        )
        self.branch1 = nn.Sequential(
            nn.Conv2d(7, 10, kernel_size=(1, 2), padding=(0, 0)),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(7, 10, kernel_size=(1, 3), padding=(0, 1)),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(7, 10, kernel_size=(1, 5), padding=(0, 2)),
            nn.ReLU(inplace=True),
        )
        # After concat: 7 + 4*10 = 47 channels
        self.bilstm = nn.LSTM(
            input_size=47, hidden_size=15,
            num_layers=1, batch_first=True, bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(24 * 30, 80),
            nn.ReLU(inplace=True),
            nn.Linear(80, 20),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(20, 1),
            # NO Sigmoid — returns raw logits. Caller must apply torch.sigmoid() for probabilities.
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits (no sigmoid). Use torch.sigmoid() to get probabilities."""
        x_c = x.permute(0, 2, 1).unsqueeze(2)
        b0 = self.branch0(x_c)
        b1 = self.branch1(nn.functional.pad(x_c, (0, 1)))
        b2 = self.branch2(x_c)
        b3 = self.branch3(x_c)
        fused = torch.cat([x_c, b0, b1, b2, b3], dim=1)
        fused = fused.squeeze(2).permute(0, 2, 1)
        lstm_out, _ = self.bilstm(fused)
        flat = lstm_out.reshape(lstm_out.size(0), -1)
        return self.classifier(flat).squeeze(-1)
