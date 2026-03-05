# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import List, Tuple
import albumentations as A
import cv2


def build_weak_aug() -> A.Compose:
    """
    Weak augmentation (A_w):
    - flip + affine rotate nhẹ
    (hạn chế intensity để pseudo-label ổn định hơn)
    """
    aug_list: List[A.BasicTransform] = [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.Affine(
            rotate=(-10, 10),
            translate_percent=(0.0, 0.0),
            scale=(1.0, 1.0),
            shear=(0.0, 0.0),
            interpolation=cv2.INTER_LINEAR,
            mask_interpolation=cv2.INTER_NEAREST,
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            fill_mask=0,
            fit_output=False,
            p=0.35,
        ),
    ]
    return A.Compose(aug_list)


def build_strong_intensity_aug(use_mri_bias_aug: bool = True) -> A.Compose:
    """
    Strong augmentation (A_s) áp SAU weak: chỉ intensity/noise (KHÔNG đổi hình học)
    để đảm bảo pseudo mask từ weak vẫn align với strong.
    """
    aug_list: List[A.BasicTransform] = [
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        A.RandomGamma(gamma_limit=(85, 115), p=0.4),
        A.GaussNoise(
            std_range=(0.008, 0.02),
            mean_range=(0.0, 0.0),
            p=0.25
        ),
        A.GaussianBlur(blur_limit=(3, 7), p=0.15),
    ]
    # Bias-field kiểu MRI: nếu bạn muốn giữ đúng “medical flavor”
    if use_mri_bias_aug:
        # dùng Lambda để tránh phụ thuộc class custom từ dataloader_2D
        def _bias(img, **_):
            # bias field đơn giản bằng low-freq multiplicative
            h, w = img.shape[:2]
            noise = (np.random.randn(h, w)).astype("float32")
            k = int(np.random.choice([31, 41, 51, 61, 71]))
            field = cv2.GaussianBlur(noise, (k, k), 0)
            field = (field - field.mean()) / (field.std() + 1e-6)
            strength = float(np.random.uniform(0.15, 0.35))
            bias = np.exp(strength * field).astype("float32")
            out = img * bias
            return out.clip(0.0, 1.0).astype("float32")

        import numpy as np  # local
        aug_list.append(A.Lambda(image=_bias, p=0.30))

    return A.Compose(aug_list)


def build_eval_aug() -> A.Compose:
    return A.Compose([])