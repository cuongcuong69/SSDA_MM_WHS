# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Dict, Tuple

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
    dice = (2.0 * inter + eps) / (denom + eps)

    dice_used = dice[1:] if (exclude_bg and num_classes > 1) else dice
    dice_loss = 1.0 - dice_used.mean()
    return dice_loss, dice


class DiceCELoss(nn.Module):
    def __init__(self, num_classes: int, w_ce: float = 1.0, w_dice: float = 1.0, dice_exclude_bg: bool = True):
        super().__init__()
        self.num_classes = int(num_classes)
        self.ce = nn.CrossEntropyLoss()
        self.w_ce = float(w_ce)
        self.w_dice = float(w_dice)
        self.dice_exclude_bg = bool(dice_exclude_bg)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        ce = self.ce(logits, target)
        dice_loss, dice_pc_soft = soft_dice_loss_multiclass(
            logits, target, self.num_classes, exclude_bg=self.dice_exclude_bg
        )
        total = self.w_ce * ce + self.w_dice * dice_loss
        return {"total": total, "ce": ce, "dice": dice_loss, "dice_pc_soft": dice_pc_soft.detach()}


def masked_ce_loss(
    logits: torch.Tensor,          # (B,C,H,W)
    pseudo: torch.Tensor,          # (B,H,W) long
    mask: torch.Tensor,            # (B,H,W) bool
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    CE(reduction='none') rồi chỉ lấy pixel mask==True.
    Chuẩn hoá theo số pixel hợp lệ.
    """
    loss = F.cross_entropy(logits, pseudo, reduction="none")  # (B,H,W)
    loss = loss * mask.float()
    denom = mask.float().sum().clamp_min(eps)
    return loss.sum() / denom