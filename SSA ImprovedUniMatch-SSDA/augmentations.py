# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import List

import albumentations as A
import cv2

from data.dataloader_2D import RandomMRIBiasField


def build_weak_aug() -> A.Compose:
    """
    Weak augmentation (A_w): light geometry to keep pseudo-label stable.
    """
    aug_list: List[A.BasicTransform] = [
        A.HorizontalFlip(p=0.2),
        A.VerticalFlip(p=0.1),
        A.Affine(
            rotate=(-15, 15),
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
    Strong augmentation (A_s) after weak: intensity only (no geometry).
    """
    aug_list: List[A.BasicTransform] = [
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.6),
        A.RandomGamma(gamma_limit=(80, 120), p=0.5),
        A.GaussNoise(std_range=(0.01, 0.03), mean_range=(0.0, 0.0), p=0.25),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
    ]
    if use_mri_bias_aug:
        aug_list.append(RandomMRIBiasField(p=0.30))
    return A.Compose(aug_list)


def build_style_only_aug(use_mri_bias_aug: bool = True) -> A.Compose:
    """
    Style-only augmentation (A_sa): intensity / style changes without geometry.
    """
    aug_list: List[A.BasicTransform] = [
        A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.5),
        A.RandomGamma(gamma_limit=(90, 110), p=0.5),
        A.GaussNoise(std_range=(0.006, 0.018), mean_range=(0.0, 0.0), p=0.3),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
    ]
    if use_mri_bias_aug:
        aug_list.append(RandomMRIBiasField(p=0.30))
    return A.Compose(aug_list)


def build_eval_aug() -> A.Compose:
    return A.Compose([])
