# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Tuple, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.unet import Unet
from models.unet_v2 import UnetV2


class UnetSplitMulti(nn.Module):
    """
    UNet with:
    - encoder/decoder split for feature perturbation
    - multi-scale decoder features
    - 1x1 projection head for prototype features
    """

    def __init__(self, n_channels: int = 1, n_classes: int = 8, proj_dim: int = 128):
        super().__init__()
        self.net = Unet(n_channels=n_channels, n_classes=n_classes)
        self.proj = nn.Conv2d(64, int(proj_dim), kernel_size=1, bias=False)

        # alias for readability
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
        x1 = self.in_conv2(x)
        x2 = self.enc_1(x1)
        x3 = self.enc_2(x2)
        x4 = self.enc_3(x3)
        x5 = self.enc_4(x4)
        return x5, (x4, x3, x2, x1)

    def forward_decoder(
        self,
        x5: torch.Tensor,
        skips: Tuple[torch.Tensor, ...],
        return_multi_scale: bool = False,
        return_proto: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]], Optional[torch.Tensor]]:
        x4, x3, x2, x1 = skips
        d1 = self.dec_1(x5, x4)
        d2 = self.dec_2(d1, x3)
        d3 = self.dec_3(d2, x2)
        d4 = self.dec_4(d3, x1)
        logits = self.out_conv(d4)

        feats: Optional[List[torch.Tensor]] = None
        if return_multi_scale:
            feats = [x5, d1, d2, d3, d4]

        proto: Optional[torch.Tensor] = None
        if return_proto:
            proto = F.normalize(self.proj(d4), dim=1)

        return logits, feats, proto

    def forward(
        self,
        x: torch.Tensor,
        return_multi_scale: bool = False,
        return_proto: bool = False,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, List[torch.Tensor]],
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor],
    ]:
        x5, skips = self.forward_encoder(x)
        logits, feats, proto = self.forward_decoder(
            x5,
            skips,
            return_multi_scale=return_multi_scale,
            return_proto=return_proto,
        )

        if return_multi_scale and return_proto:
            return logits, feats if feats is not None else [], proto
        if return_multi_scale:
            return logits, feats if feats is not None else []
        if return_proto:
            return logits, proto
        return logits


class UnetSplitMultiV2(nn.Module):
    """
    Light UNetV2 with:
    - encoder/decoder split for feature perturbation
    - multi-scale decoder features
    - 1x1 projection head for prototype features
    """

    def __init__(
        self,
        n_channels: int = 1,
        n_classes: int = 8,
        proj_dim: int = 128,
        base_ch: int = 32,
    ):
        super().__init__()
        self.net = UnetV2(n_channels=n_channels, n_classes=n_classes, base_ch=base_ch)
        self.proj = nn.Conv2d(int(base_ch), int(proj_dim), kernel_size=1, bias=False)

        # alias for readability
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
        x1 = self.in_conv2(x)
        x2 = self.enc_1(x1)
        x3 = self.enc_2(x2)
        x4 = self.enc_3(x3)
        x5 = self.enc_4(x4)
        return x5, (x4, x3, x2, x1)

    def forward_decoder(
        self,
        x5: torch.Tensor,
        skips: Tuple[torch.Tensor, ...],
        return_multi_scale: bool = False,
        return_proto: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]], Optional[torch.Tensor]]:
        x4, x3, x2, x1 = skips
        d1 = self.dec_1(x5, x4)
        d2 = self.dec_2(d1, x3)
        d3 = self.dec_3(d2, x2)
        d4 = self.dec_4(d3, x1)
        logits = self.out_conv(d4)

        feats: Optional[List[torch.Tensor]] = None
        if return_multi_scale:
            feats = [x5, d1, d2, d3, d4]

        proto: Optional[torch.Tensor] = None
        if return_proto:
            proto = F.normalize(self.proj(d4), dim=1)

        return logits, feats, proto

    def forward(
        self,
        x: torch.Tensor,
        return_multi_scale: bool = False,
        return_proto: bool = False,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, List[torch.Tensor]],
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor],
    ]:
        x5, skips = self.forward_encoder(x)
        logits, feats, proto = self.forward_decoder(
            x5,
            skips,
            return_multi_scale=return_multi_scale,
            return_proto=return_proto,
        )

        if return_multi_scale and return_proto:
            return logits, feats if feats is not None else [], proto
        if return_multi_scale:
            return logits, feats if feats is not None else []
        if return_proto:
            return logits, proto
        return logits


# Main tính số lượng param của model 1
if __name__ == "__main__":
    model = UnetSplitMulti(n_channels=1, n_classes=8, proj_dim=128)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters in UnetSplitMulti: {total_params}")

    model_v2 = UnetSplitMultiV2(n_channels=1, n_classes=8, proj_dim=128, base_ch=32)
    total_params_v2 = sum(p.numel() for p in model_v2.parameters())
    print(f"Total parameters in UnetSplitMultiV2: {total_params_v2}")