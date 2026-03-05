# -*- coding: utf-8 -*-
from __future__ import annotations

import random
from typing import Iterator, Dict, Any, Optional

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, v: float, n: int = 1) -> None:
        self.sum += float(v) * int(n)
        self.count += int(n)

    @property
    def avg(self) -> float:
        return self.sum / max(1, self.count)


def infinite_loader(dl) -> Iterator:
    """Tạo iterator vô hạn để zip labeled + unlabeled không bị lệch độ dài."""
    while True:
        for b in dl:
            yield b


def sigmoid_rampup(current: int, rampup_length: int) -> float:
    """Ramp-up kiểu MeanTeacher/FixMatch (nhẹ nhàng)."""
    if rampup_length <= 0:
        return 1.0
    current = max(0, min(current, rampup_length))
    phase = 1.0 - current / rampup_length
    return float(np.exp(-5.0 * phase * phase))


def to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


@torch.no_grad()
def softmax_confidence(logits: torch.Tensor) -> torch.Tensor:
    """(B,C,H,W) -> (B,H,W) max softmax prob"""
    prob = torch.softmax(logits, dim=1)
    conf, _ = prob.max(dim=1)
    return conf