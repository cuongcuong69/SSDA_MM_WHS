# ssda baseline mean teacher/losses.py
# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Dict, Tuple, Any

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

    if exclude_bg and num_classes > 1:
        dice_used = dice[1:]
    else:
        dice_used = dice

    dice_loss = 1.0 - dice_used.mean()
    return dice_loss, dice


class DiceCELoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        w_ce: float = 1.0,
        w_dice: float = 1.0,
        dice_exclude_bg: bool = True,
    ) -> None:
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
        return {
            "total": total,
            "ce": ce,
            "dice": dice_loss,
            "dice_pc_soft": dice_pc_soft.detach(),
        }


def masked_ce_with_logits(
    logits: torch.Tensor,
    pseudo: torch.Tensor,
    mask_valid: torch.Tensor,
) -> torch.Tensor:
    """
    CE theo pixel, chỉ tính trên mask_valid==1
    logits: (B,C,H,W)
    pseudo: (B,H,W) int64
    mask_valid: (B,H,W) bool
    """
    loss_pix = F.cross_entropy(logits, pseudo, reduction="none")
    m = mask_valid.to(loss_pix.dtype)
    denom = m.sum().clamp_min(1.0)
    return (loss_pix * m).sum() / denom


@torch.no_grad()
def pseudo_from_teacher(teacher_logits: torch.Tensor, tau: float) -> Dict[str, Any]:
    probs = torch.softmax(teacher_logits, dim=1)
    conf, pseudo = torch.max(probs, dim=1)
    mask_valid = conf >= float(tau)

    used_ratio = float(mask_valid.float().mean().item())
    conf_mean = float(conf.mean().item())
    conf_used_mean = float(conf[mask_valid].mean().item()) if mask_valid.any() else 0.0

    return {
        "pseudo": pseudo.detach(),
        "mask_valid": mask_valid.detach(),
        "used_ratio": used_ratio,
        "conf_mean": conf_mean,
        "conf_used_mean": conf_used_mean,
    }