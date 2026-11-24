"""
DeepCRISPR-style PyTorch reimplementation: dual Conv2D encoder + concat + classifier.
Protocol: [use_rnafm=false, split_mode=sgrna_safe]
"""
import torch
import torch.nn as nn


def _conv_block(in_ch, out_ch, kernel=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, (1, kernel), stride=(1, stride),
                  padding=(0, kernel // 2)),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class DeepCRISPRModel(nn.Module):
    def __init__(self, in_channels=4):
        super().__init__()
        # sgRNA encoder
        self.sg_conv1 = _conv_block(in_channels, 32, 3, 1)
        self.sg_conv2 = _conv_block(32, 64, 3, 2)
        self.sg_conv3 = _conv_block(64, 64, 3, 1)
        self.sg_conv4 = _conv_block(64, 256, 3, 2)
        self.sg_conv5 = _conv_block(256, 256, 3, 1)
        # off-target encoder (same structure)
        self.ot_conv1 = _conv_block(in_channels, 32, 3, 1)
        self.ot_conv2 = _conv_block(32, 64, 3, 2)
        self.ot_conv3 = _conv_block(64, 64, 3, 1)
        self.ot_conv4 = _conv_block(64, 256, 3, 2)
        self.ot_conv5 = _conv_block(256, 256, 3, 1)
        # classifier
        self.cls_conv1 = _conv_block(512, 512, 3, 2)
        self.cls_conv2 = _conv_block(512, 512, 3, 1)
        self.cls_conv3 = nn.Conv2d(512, 1024, (1, 3), stride=1, padding=0)
        self.cls_out = nn.Conv2d(1024, 2, (1, 1))

    def _encode(self, x, c1, c2, c3, c4, c5):
        x = c1(x); x = c2(x); x = c3(x); x = c4(x); x = c5(x)
        return x

    def forward(self, x_sg, x_ot):
        # x_sg, x_ot: (B, 4, 1, 23) — channels_first for Conv2D
        sg = self._encode(x_sg, self.sg_conv1, self.sg_conv2, self.sg_conv3, self.sg_conv4, self.sg_conv5)
        ot = self._encode(x_ot, self.ot_conv1, self.ot_conv2, self.ot_conv3, self.ot_conv4, self.ot_conv5)
        fused = torch.cat([sg, ot], dim=1)  # (B, 512, 1, W)
        x = self.cls_conv1(fused)
        x = self.cls_conv2(x)
        x = self.cls_conv3(x)
        x = self.cls_out(x)  # (B, 2, 1, 1)
        return x.squeeze(-1).squeeze(-1)  # (B, 2)
