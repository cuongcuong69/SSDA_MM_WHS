# ssl/dual_uncertainty/__init__.py
# -*- coding: utf-8 -*-
"""
Dual-Uncertainty Self-Training cho SSL segmentation (MM-WHS 2D).

- Sample-level uncertainty: xếp hạng unlabeled theo độ ổn định dự đoán giữa K snapshot (Eq.1).
- Pixel-level uncertainty: KL divergence giữa 2 decoder (Eq.2).
- Uncertainty-Rectified CE cho unlabeled: exp(-Dkl)*Lce + Dkl (Eq.4).
"""