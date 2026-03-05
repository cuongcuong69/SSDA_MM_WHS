# ssl_methods/dual_uncertainty/losses_dual_uncertainty.py
# -*- coding: utf-8 -*-

"""
Loss theo paper:

- Supervised:
  L_sup = (L_ce + L_dice) / 2   (Eq.5)

- Pixel-level uncertainty:
  D_kl = KL( p_main || p_aux )  (pixel-wise) (Eq.2)

- Unsupervised (pseudo):
  L_unsup = exp(-D_kl) * L_ce_pixel + D_kl   (Eq.4)

Ghi chú implement:
- Pseudo label tạo từ trung bình xác suất 2 decoder (ổn định).
- Rectified CE tính trên logits_main của STUDENT, Dkl giữa main/aux của STUDENT.
"""

from __future__ import annotations
from typing import Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss_multiclass(
    logits: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    exclude_bg: bool = True,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    probs = torch.softmax(logits, dim=1)
    t1h = F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = torch.sum(probs * t1h, dim=dims)
    denom = torch.sum(probs + t1h, dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)  # (C,)
    dice_used = dice[1:] if (exclude_bg and num_classes > 1) else dice
    dice_loss = 1.0 - dice_used.mean()
    return dice_loss, dice


class SupDiceCELoss(nn.Module):
    """
    L_sup = (CE + DiceLoss)/2 theo Eq.(5)
    """
    def __init__(self, num_classes: int, dice_exclude_bg: bool = True) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.ce = nn.CrossEntropyLoss()
        self.dice_exclude_bg = bool(dice_exclude_bg)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        ce = self.ce(logits, target)
        dice_loss, dice_pc = soft_dice_loss_multiclass(
            logits, target, self.num_classes, exclude_bg=self.dice_exclude_bg
        )
        sup = 0.5 * (ce + dice_loss)
        return {"sup": sup, "ce": ce, "dice": dice_loss, "dice_pc_soft": dice_pc.detach()}


@torch.no_grad()
def make_pseudo_from_two_decoders(
    logits_main: torch.Tensor,
    logits_aux: torch.Tensor,
) -> torch.Tensor:
    pm = torch.softmax(logits_main, dim=1)
    pa = torch.softmax(logits_aux, dim=1)
    p = 0.5 * (pm + pa)
    pseudo = torch.argmax(p, dim=1)
    return pseudo


def pixelwise_kl_divergence(
    logits_main: torch.Tensor,
    logits_aux: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    pm = torch.softmax(logits_main, dim=1).clamp(min=eps)
    pa = torch.softmax(logits_aux, dim=1).clamp(min=eps)
    dkl = torch.sum(pm * torch.log(pm / pa), dim=1)  # (B,H,W)
    return dkl


def rectified_ce_unsup_loss(
    logits_main: torch.Tensor,
    logits_aux: torch.Tensor,
    pseudo: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    L_unsup = exp(-Dkl)*CE_pixel + Dkl  (Eq.4)
    """
    ce_pixel = F.cross_entropy(logits_main, pseudo, reduction="none")  # (B,H,W)
    dkl = pixelwise_kl_divergence(logits_main, logits_aux)            # (B,H,W)
    loss_pixel = torch.exp(-dkl) * ce_pixel + dkl
    loss = loss_pixel.mean()
    return {"unsup": loss, "unsup_ce": ce_pixel.mean(), "unsup_dkl": dkl.mean()}