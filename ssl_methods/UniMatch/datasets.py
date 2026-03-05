# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

import albumentations as A
import cv2


def _read_png_u8(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.uint8)


def _to_float01(img_u8: np.ndarray) -> np.ndarray:
    return (img_u8.astype(np.float32) / 255.0).clip(0.0, 1.0)


@dataclass
class SliceItem:
    vol_id: str
    slice_name: str
    img_path: Path
    label_path: Optional[Path]


class MMWHSSliceIndex:
    """Dùng chung index logic với dataloader_2D.py nhưng đơn giản hoá để tạo weak/strong views."""

    def __init__(self, processed_root: Path, domain: str, volume_ids: List[str], with_label: bool):
        self.processed_root = Path(processed_root)
        self.domain = domain.upper()
        self.volume_ids = list(volume_ids)
        self.with_label = bool(with_label)
        self.items: List[SliceItem] = self._index_items()

    def _index_items(self) -> List[SliceItem]:
        items: List[SliceItem] = []
        base = self.processed_root / self.domain
        for vid in self.volume_ids:
            case_dir = base / vid
            img_dir = case_dir / "img"
            lab_dir = case_dir / "label"
            if not img_dir.exists():
                raise FileNotFoundError(f"Không thấy img_dir: {img_dir}")
            img_paths = sorted(img_dir.glob("*.png"))
            if len(img_paths) == 0:
                raise FileNotFoundError(f"Không có png trong: {img_dir}")

            for ip in img_paths:
                lp = (lab_dir / ip.name) if self.with_label else None
                if self.with_label and (lp is None or not lp.exists()):
                    raise FileNotFoundError(f"Thiếu label slice: {lp}")
                items.append(SliceItem(vid, ip.name, ip, lp))
        return items

    def __len__(self) -> int:
        return len(self.items)


class UniMatchLabeledDataset(Dataset):
    """
    Labeled: trả về ảnh (weak-aug) + mask.
    """

    def __init__(self, index: MMWHSSliceIndex, weak_aug: Optional[A.Compose]):
        self.index = index
        self.weak_aug = weak_aug

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        it = self.index.items[i]
        img = _to_float01(_read_png_u8(it.img_path))
        mask = _read_png_u8(it.label_path).astype(np.int64)

        if self.weak_aug is not None:
            out = self.weak_aug(image=img, mask=mask)
            img = out["image"]
            mask = out["mask"]

        img_t = torch.from_numpy(img).float().unsqueeze(0)
        mask_t = torch.from_numpy(mask).long()
        return {"image": img_t, "mask": mask_t, "vol_id": it.vol_id, "slice": it.slice_name}


class UniMatchUnlabeledDataset(Dataset):
    """
    Unlabeled: trả về x_w, x_s1, x_s2 theo đúng x_s = A_s(A_w(x)).
    """

    def __init__(self, index: MMWHSSliceIndex, weak_aug: A.Compose, strong_aug: A.Compose):
        self.index = index
        self.weak_aug = weak_aug
        self.strong_aug = strong_aug

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        it = self.index.items[i]
        img0 = _to_float01(_read_png_u8(it.img_path))

        # weak
        out_w = self.weak_aug(image=img0)
        x_w = out_w["image"]

        # strong 1/2: áp sau weak, chỉ intensity/noise -> align pseudo mask
        out_s1 = self.strong_aug(image=x_w)
        out_s2 = self.strong_aug(image=x_w)
        x_s1 = out_s1["image"]
        x_s2 = out_s2["image"]

        x_w_t = torch.from_numpy(x_w).float().unsqueeze(0)
        x_s1_t = torch.from_numpy(x_s1).float().unsqueeze(0)
        x_s2_t = torch.from_numpy(x_s2).float().unsqueeze(0)

        return {
            "x_w": x_w_t,
            "x_s1": x_s1_t,
            "x_s2": x_s2_t,
            "vol_id": it.vol_id,
            "slice": it.slice_name,
        }