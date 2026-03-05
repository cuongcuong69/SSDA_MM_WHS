# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Tuple

import torch


def rand_bbox(H: int, W: int, lam: float) -> Tuple[int, int, int, int]:
    """
    Sinh bbox CutMix theo lam (tỉ lệ diện tích giữ lại).
    """
    cut_rat = (1.0 - lam) ** 0.5
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = torch.randint(0, W, (1,)).item()
    cy = torch.randint(0, H, (1,)).item()

    x1 = max(cx - cut_w // 2, 0)
    y1 = max(cy - cut_h // 2, 0)
    x2 = min(cx + cut_w // 2, W)
    y2 = min(cy + cut_h // 2, H)
    return x1, y1, x2, y2


def apply_cutmix_u(
    x_s: torch.Tensor,
    pseudo: torch.Tensor,
    conf: torch.Tensor,
    lam: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    CutMix cho unlabeled strong:
    - x_s:  (B,1,H,W)
    - pseudo:(B,H,W) long
    - conf: (B,H,W) float
    Trả về x_s_cutmixed, pseudo_cutmixed, conf_cutmixed
    """
    B, C, H, W = x_s.shape
    perm = torch.randperm(B, device=x_s.device)

    x1, y1, x2, y2 = rand_bbox(H, W, lam)

    x_s2 = x_s.clone()
    pseudo2 = pseudo.clone()
    conf2 = conf.clone()

    x_s2[:, :, y1:y2, x1:x2] = x_s[perm, :, y1:y2, x1:x2]
    pseudo2[:, y1:y2, x1:x2] = pseudo[perm, y1:y2, x1:x2]
    conf2[:, y1:y2, x1:x2] = conf[perm, y1:y2, x1:x2]
    return x_s2, pseudo2, conf2