# ssda baseline mean teacher/datasets_two_view.py
# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

import albumentations as A

# dùng lại các hàm đọc/normalize từ dataloader_2D.py
from data.dataloader_2D import _read_png_u8, _to_float01


@dataclass
class MMWHSSliceItem:
    vol_id: str
    slice_name: str
    img_path: Path


class MMWHSUnlabeledTwoViewDataset(Dataset):
    """
    Unlabeled dataset trả về 2 view của CÙNG 1 ảnh:
      - image_w: weak view (teacher)
      - image_s: strong view (student)
    """

    def __init__(
        self,
        processed_root: Path,
        domain: str,
        volume_ids: List[str],
        weak_aug: Optional[A.Compose],
        strong_aug: Optional[A.Compose],
    ) -> None:
        self.processed_root = Path(processed_root)
        self.domain = domain.upper()
        if self.domain not in ("CT", "MRI"):
            raise ValueError("domain phải là 'CT' hoặc 'MRI'")

        self.volume_ids = list(volume_ids)
        self.weak_aug = weak_aug
        self.strong_aug = strong_aug

        self.items: List[MMWHSSliceItem] = self._index_items()
        if len(self.items) == 0:
            raise RuntimeError("Không tìm thấy slice nào cho unlabeled. Kiểm tra processed_root và volume_ids.")

    def _index_items(self) -> List[MMWHSSliceItem]:
        items: List[MMWHSSliceItem] = []
        base = self.processed_root / self.domain

        for vid in self.volume_ids:
            case_dir = base / vid
            img_dir = case_dir / "img"
            if not img_dir.exists():
                raise FileNotFoundError(f"Không thấy thư mục img: {img_dir}")

            img_paths = sorted(img_dir.glob("*.png"))
            if len(img_paths) == 0:
                raise FileNotFoundError(f"Không có png trong: {img_dir}")

            for ip in img_paths:
                items.append(MMWHSSliceItem(vol_id=vid, slice_name=ip.name, img_path=ip))

        return items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        it = self.items[idx]

        img_u8 = _read_png_u8(it.img_path)
        img = _to_float01(img_u8)  # float32 [0,1], (H,W)

        img_w = img
        img_s = img

        if self.weak_aug is not None:
            outw = self.weak_aug(image=img_w)
            img_w = outw["image"]

        if self.strong_aug is not None:
            outs = self.strong_aug(image=img_s)
            img_s = outs["image"]

        img_w_t = torch.from_numpy(img_w).float().unsqueeze(0)  # (1,H,W)
        img_s_t = torch.from_numpy(img_s).float().unsqueeze(0)

        return {
            "image_w": img_w_t,
            "image_s": img_s_t,
            "vol_id": it.vol_id,
            "slice": it.slice_name,
        }