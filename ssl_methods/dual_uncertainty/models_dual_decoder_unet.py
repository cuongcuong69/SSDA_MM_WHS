# ssl_methods/dual_uncertainty/models_dual_decoder_unet.py
# -*- coding: utf-8 -*-

"""
UNet 2D với 2 decoder (main + aux) để tính pixel-level uncertainty.

- Main decoder: UpsamplingBilinear2d + 1x1 conv
- Aux  decoder: ConvTranspose2d (upsample học được) -> khác cơ chế upsampling
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FirstFeature(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Encoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.MaxPool2d(2),
            ConvBlock(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class DecoderBilinear(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.UpsamplingBilinear2d(scale_factor=2),
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
        )
        self.conv_block = ConvBlock(out_channels * 2, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            h = min(x.shape[-2], skip.shape[-2])
            w = min(x.shape[-1], skip.shape[-1])
            x = x[..., :h, :w]
            skip = skip[..., :h, :w]
        x = torch.cat([skip, x], dim=1)
        return self.conv_block(x)


class DecoderDeconv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
        )
        self.conv_block = ConvBlock(out_channels * 2, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            h = min(x.shape[-2], skip.shape[-2])
            w = min(x.shape[-1], skip.shape[-1])
            x = x[..., :h, :w]
            skip = skip[..., :h, :w]
        x = torch.cat([skip, x], dim=1)
        return self.conv_block(x)


class FinalOutput(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DualDecoderUNet(nn.Module):
    """
    Trả về 2 logits:
      - logits_main: (B,C,H,W)
      - logits_aux : (B,C,H,W)
    """
    def __init__(self, n_channels: int = 1, n_classes: int = 5):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        # encoder
        self.in_conv1 = FirstFeature(n_channels, 64)
        self.in_conv2 = ConvBlock(64, 64)

        self.enc_1 = Encoder(64, 128)
        self.enc_2 = Encoder(128, 256)
        self.enc_3 = Encoder(256, 512)
        self.enc_4 = Encoder(512, 1024)

        # decoder main
        self.dec1_m = DecoderBilinear(1024, 512)
        self.dec2_m = DecoderBilinear(512, 256)
        self.dec3_m = DecoderBilinear(256, 128)
        self.dec4_m = DecoderBilinear(128, 64)
        self.out_m = FinalOutput(64, n_classes)

        # decoder aux
        self.dec1_a = DecoderDeconv(1024, 512)
        self.dec2_a = DecoderDeconv(512, 256)
        self.dec3_a = DecoderDeconv(256, 128)
        self.dec4_a = DecoderDeconv(128, 64)
        self.out_a = FinalOutput(64, n_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.in_conv1(x)
        x1 = self.in_conv2(x)

        x2 = self.enc_1(x1)
        x3 = self.enc_2(x2)
        x4 = self.enc_3(x3)
        x5 = self.enc_4(x4)

        # main
        m = self.dec1_m(x5, x4)
        m = self.dec2_m(m, x3)
        m = self.dec3_m(m, x2)
        m = self.dec4_m(m, x1)
        logits_main = self.out_m(m)

        # aux
        a = self.dec1_a(x5, x4)
        a = self.dec2_a(a, x3)
        a = self.dec3_a(a, x2)
        a = self.dec4_a(a, x1)
        logits_aux = self.out_a(a)

        return logits_main, logits_aux

