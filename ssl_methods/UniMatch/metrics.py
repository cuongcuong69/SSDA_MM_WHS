# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Any, Dict, Optional

import torch


class DiceMeterFiltered:
    """
    Giữ nguyên “baseline metric” của bạn:
    - Slice được xét nếu (Pred có FG) hoặc (GT có FG)
    - Với từng class: denom=|Pred_c|+|GT_c| ==0 => bỏ qua
    """

    def __init__(self, num_classes: int) -> None:
        self.num_classes = int(num_classes)
        self.device: Optional[torch.device] = None
        self.inter: Optional[torch.Tensor] = None
        self.denom: Optional[torch.Tensor] = None
        self.count: Optional[torch.Tensor] = None
        self.slices_used = 0
        self.slices_total = 0

    def _ensure_device(self, device: torch.device) -> None:
        if self.device is None:
            self.device = device
            self.inter = torch.zeros(self.num_classes, dtype=torch.float64, device=device)
            self.denom = torch.zeros(self.num_classes, dtype=torch.float64, device=device)
            self.count = torch.zeros(self.num_classes, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        self._ensure_device(logits.device)
        assert self.inter is not None and self.denom is not None and self.count is not None

        pred = torch.argmax(logits, dim=1)
        B = pred.shape[0]

        gt_has_fg = (target > 0).view(B, -1).any(dim=1)
        pr_has_fg = (pred > 0).view(B, -1).any(dim=1)
        use_slice = gt_has_fg | pr_has_fg

        self.slices_total += int(B)
        if not bool(use_slice.any().item()):
            return

        pred = pred[use_slice]
        target = target[use_slice]
        b2 = int(pred.shape[0])
        self.slices_used += b2

        for c in range(self.num_classes):
            p = (pred == c).reshape(b2, -1)
            t = (target == c).reshape(b2, -1)
            p_sum = p.sum(dim=1).to(torch.float64)
            t_sum = t.sum(dim=1).to(torch.float64)
            denom = p_sum + t_sum
            valid = denom > 0
            if not bool(valid.any().item()):
                continue
            inter = (p & t).sum(dim=1).to(torch.float64)
            self.inter[c] += inter[valid].sum()
            self.denom[c] += denom[valid].sum()
            self.count[c] += valid.to(torch.float64).sum()

    def compute(self) -> Dict[str, Any]:
        if self.device is None:
            return {
                "dice_pc": torch.zeros(self.num_classes, dtype=torch.float32),
                "dice_all": 0.0,
                "dice_fg": 0.0,
                "count_pc": torch.zeros(self.num_classes, dtype=torch.float32),
                "slices_used": int(self.slices_used),
                "slices_total": int(self.slices_total),
            }

        assert self.inter is not None and self.denom is not None and self.count is not None

        dice_pc64 = torch.zeros(self.num_classes, dtype=torch.float64, device=self.device)
        valid_cls = self.count > 0
        dice_pc64[valid_cls] = (2.0 * self.inter[valid_cls]) / (self.denom[valid_cls] + 1e-12)

        dice_all = float(dice_pc64[valid_cls].mean().item()) if bool(valid_cls.any().item()) else 0.0
        if self.num_classes > 1:
            fg_valid = valid_cls.clone()
            fg_valid[0] = False
            dice_fg = float(dice_pc64[fg_valid].mean().item()) if bool(fg_valid.any().item()) else 0.0
        else:
            dice_fg = 0.0

        return {
            "dice_pc": dice_pc64.detach().to("cpu", dtype=torch.float32),
            "dice_all": dice_all,
            "dice_fg": dice_fg,
            "count_pc": self.count.detach().to("cpu", dtype=torch.float32),
            "slices_used": int(self.slices_used),
            "slices_total": int(self.slices_total),
        }