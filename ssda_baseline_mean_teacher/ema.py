# ssda baseline mean teacher/ema.py
# -*- coding: utf-8 -*-

from __future__ import annotations

import torch
import torch.nn as nn


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, ema_decay: float) -> None:
    ema = float(ema_decay)

    for t_p, s_p in zip(teacher.parameters(), student.parameters()):
        if not t_p.requires_grad:
            continue
        t_p.data.mul_(ema).add_(s_p.data, alpha=(1.0 - ema))

    # copy buffers (bn running mean/var...) nếu có
    for t_b, s_b in zip(teacher.buffers(), student.buffers()):
        t_b.copy_(s_b)