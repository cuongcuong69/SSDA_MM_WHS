# ssda baseline mean teacher/loaders_mean_teacher.py
# -*- coding: utf-8 -*-

from __future__ import annotations

from pathlib import Path
from typing import Dict

from torch.utils.data import DataLoader

from data.dataloader_2D import (
    _load_json,
    _set_seed,
    MMWHS2DDataset,
    build_train_aug,
    build_val_aug,
)

from datasets_two_view import MMWHSUnlabeledTwoViewDataset


def make_mean_teacher_loaders_from_split_json(
    split_json_path: Path,
    processed_root: Path,
    seed: int = 0,
    batch_size: int = 8,
    num_workers: int = 4,
    pin_memory: bool = True,
    use_mri_bias_aug: bool = True,
) -> Dict[str, DataLoader]:
    """
    Trả về:
    - ct_train: CT labeled
    - mri_labeled: MRI labeled (k)
    - mri_unlabeled: MRI unlabeled (two-view: weak+strong)
    - mri_test: MRI test (val/test)
    """
    _set_seed(int(seed))
    split = _load_json(Path(split_json_path))

    ct_train_ids = split["CT"]["train"]
    mri_labeled_ids = split["MRI"]["labeled"]
    mri_unlabeled_ids = split["MRI"]["unlabeled"]
    mri_test_ids = split["MRI"]["test"]

    # aug
    ct_train_aug = build_train_aug(is_mri=False, use_mri_bias_aug=False)
    mri_train_aug = build_train_aug(is_mri=True, use_mri_bias_aug=use_mri_bias_aug)
    eval_aug = build_val_aug()

    # labeled ds
    ds_ct_train = MMWHS2DDataset(processed_root, "CT", ct_train_ids, True, ct_train_aug)
    ds_mri_labeled = MMWHS2DDataset(processed_root, "MRI", mri_labeled_ids, True, mri_train_aug)

    # unlabeled two-view: weak=eval_aug (nhẹ), strong=mri_train_aug (mạnh)
    ds_mri_unlabeled = MMWHSUnlabeledTwoViewDataset(
        processed_root=processed_root,
        domain="MRI",
        volume_ids=mri_unlabeled_ids,
        weak_aug=eval_aug,
        strong_aug=mri_train_aug,
    )

    # test/val
    ds_mri_test = MMWHS2DDataset(processed_root, "MRI", mri_test_ids, True, eval_aug)

    return {
        "ct_train": DataLoader(ds_ct_train, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=pin_memory, drop_last=True),

        "mri_labeled": DataLoader(ds_mri_labeled, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=pin_memory, drop_last=True),

        "mri_unlabeled": DataLoader(ds_mri_unlabeled, batch_size=batch_size, shuffle=True,
                                    num_workers=num_workers, pin_memory=pin_memory, drop_last=True),

        "mri_test": DataLoader(ds_mri_test, batch_size=batch_size, shuffle=False,
                               num_workers=num_workers, pin_memory=pin_memory, drop_last=False),
    }