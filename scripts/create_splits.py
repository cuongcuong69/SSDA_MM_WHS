# scripts/create_mmwhs_splits_fixed_test.py
# -*- coding: utf-8 -*-

"""
TẠO SPLITS MM-WHS (FIXED MRI TEST ACROSS SEEDS)

ĐẶC ĐIỂM:
- MRI test set CỐ ĐỊNH cho mọi seed
- CT train/val CỐ ĐỊNH
- Chỉ MRI labeled/unlabeled thay đổi theo seed
- Xuất thêm protocol_summary.txt để ghi rõ cấu hình thí nghiệm

Cấu trúc đầu vào:
data/processed/
    CT/HEART-xxxx/...
    MRI/HEART-xxxx/...

Output:
splits_seed0.json
splits_seed1.json
splits_seed2.json
protocol_summary.txt
"""

import json
import random
from pathlib import Path


# ==============================
# CẤU HÌNH
# ==============================
PROCESSED_ROOT = Path("D:\SSDA_MM_WHS\data\processed")  # Thay đổi nếu cần

SEEDS = [0, 1, 2]

CT_VAL_RATIO = 0.2
MRI_TEST_RATIO = 0.2
MRI_NUM_LABELED = 4   # k-shot


# ============================================================
# LẤY DANH SÁCH VOLUME
# ============================================================
def get_volume_ids(domain_dir: Path):
    vols = sorted([p.name for p in domain_dir.iterdir() if p.is_dir()])
    return vols


# ============================================================
# TẠO PHẦN FIXED (CT + MRI TEST)
# ============================================================
def create_fixed_part():

    print("\n===== TẠO FIXED SPLIT (CT + MRI TEST) =====")

    ct_dir = PROCESSED_ROOT / "CT"
    mri_dir = PROCESSED_ROOT / "MRI"

    ct_vols = get_volume_ids(ct_dir)
    mri_vols = get_volume_ids(mri_dir)

    print(f"Tổng CT volumes: {len(ct_vols)}")
    print(f"Tổng MRI volumes: {len(mri_vols)}")

    # ----- CT fixed train/val -----
    random.seed(42)
    random.shuffle(ct_vols)

    n_ct_val = int(len(ct_vols) * CT_VAL_RATIO)
    ct_val = ct_vols[:n_ct_val]
    ct_train = ct_vols[n_ct_val:]

    # ----- MRI fixed test -----
    random.seed(2030)
    random.shuffle(mri_vols)

    n_mri_test = int(len(mri_vols) * MRI_TEST_RATIO)
    mri_test = mri_vols[:n_mri_test]
    mri_remaining = mri_vols[n_mri_test:]

    print(f"CT train: {len(ct_train)} | CT val: {len(ct_val)}")
    print(f"MRI test (fixed): {len(mri_test)}")
    print(f"MRI remaining: {len(mri_remaining)}")

    return ct_train, ct_val, mri_test, mri_remaining


# ============================================================
# TẠO SPLITS + PROTOCOL SUMMARY
# ============================================================
def create_splits_and_summary():

    ct_train, ct_val, mri_test, mri_remaining = create_fixed_part()

    summary_lines = []
    summary_lines.append("MM-WHS SSDA PROTOCOL SUMMARY\n")
    summary_lines.append("========================================\n")
    summary_lines.append(f"Processed root: {PROCESSED_ROOT.resolve()}\n")
    summary_lines.append(f"Seeds: {SEEDS}\n")
    summary_lines.append(f"CT val ratio: {CT_VAL_RATIO}\n")
    summary_lines.append(f"MRI test ratio: {MRI_TEST_RATIO}\n")
    summary_lines.append(f"MRI labeled (k-shot): {MRI_NUM_LABELED}\n\n")

    summary_lines.append("---- FIXED SPLIT ----\n")
    summary_lines.append(f"CT train volumes: {len(ct_train)}\n")
    summary_lines.append(f"CT val volumes: {len(ct_val)}\n")
    summary_lines.append(f"MRI test volumes (fixed across seeds): {len(mri_test)}\n")
    summary_lines.append(f"MRI pool for labeled/unlabeled: {len(mri_remaining)}\n\n")

    for seed in SEEDS:
        print(f"\n===== TẠO SPLIT SEED {seed} =====")

        random.seed(seed)
        mri_pool = mri_remaining.copy()
        random.shuffle(mri_pool)

        if MRI_NUM_LABELED > len(mri_pool):
            raise ValueError("MRI_NUM_LABELED lớn hơn số MRI còn lại.")

        mri_labeled = mri_pool[:MRI_NUM_LABELED]
        mri_unlabeled = mri_pool[MRI_NUM_LABELED:]

        split_dict = {
            "CT": {
                "train": ct_train,
                "val": ct_val
            },
            "MRI": {
                "labeled": mri_labeled,
                "unlabeled": mri_unlabeled,
                "test": mri_test
            }
        }

        out_json = Path(f"splits_seed{seed}.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(split_dict, f, indent=4)

        print(f"Đã lưu: {out_json.resolve()}")

        summary_lines.append(f"---- SEED {seed} ----\n")
        summary_lines.append(f"MRI labeled: {len(mri_labeled)}\n")
        summary_lines.append(f"MRI unlabeled: {len(mri_unlabeled)}\n\n")

    # ===== GHI PROTOCOL SUMMARY =====
    summary_path = Path("protocol_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.writelines(summary_lines)

    print(f"\nĐã lưu protocol summary: {summary_path.resolve()}")


# ============================================================
# MAIN
# ============================================================
def main():
    print("TẠO SPLITS MM-WHS (FIXED MRI TEST ACROSS SEEDS)")
    print(f"Processed root: {PROCESSED_ROOT.resolve()}")
    create_splits_and_summary()
    print("\nHOÀN TẤT.")


if __name__ == "__main__":
    main()