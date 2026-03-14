# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from models.unet import Unet


class UnetSplit(nn.Module):
    """
    Tách UNet thành encoder/decoder “ảo” để làm feature-perturbation stream
    đúng ý UniMatch: e^w = g(x^w), p^fp = h(P(e^w)).

    Với UNet của bạn:
    - encoder trả về bottleneck x5 + skip (x4,x3,x2,x1)
    - decoder nhận (x5, skips) -> logits
    """

    def __init__(self, n_channels: int = 1, n_classes: int = 8):
        super().__init__()
        self.net = Unet(n_channels=n_channels, n_classes=n_classes)

        # trỏ alias cho dễ đọc
        self.in_conv1 = self.net.in_conv1
        self.in_conv2 = self.net.in_conv2
        self.enc_1 = self.net.enc_1
        self.enc_2 = self.net.enc_2
        self.enc_3 = self.net.enc_3
        self.enc_4 = self.net.enc_4

        self.dec_1 = self.net.dec_1
        self.dec_2 = self.net.dec_2
        self.dec_3 = self.net.dec_3
        self.dec_4 = self.net.dec_4
        self.out_conv = self.net.out_conv

    def forward_encoder(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        x = self.in_conv1(x)
        x1 = self.in_conv2(x)   # skip1
        x2 = self.enc_1(x1)     # skip2
        x3 = self.enc_2(x2)     # skip3
        x4 = self.enc_3(x3)     # skip4
        x5 = self.enc_4(x4)     # bottleneck
        return x5, (x4, x3, x2, x1)

    def forward_decoder(self, x5: torch.Tensor, skips: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        x4, x3, x2, x1 = skips
        x = self.dec_1(x5, x4)
        x = self.dec_2(x, x3)
        x = self.dec_3(x, x2)
        x = self.dec_4(x, x1)
        return self.out_conv(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
