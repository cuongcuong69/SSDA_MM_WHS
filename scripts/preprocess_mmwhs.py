# scripts/preprocess_mmwhs.py
# -*- coding: utf-8 -*-
"""
TIỀN XỬ LÝ DATASET MM-WHS 2017 (CHỈ *_train vì có label)

Mục tiêu:
- Re-orientation: đưa CT/MRI + label về RAS
- Intensity normalization:
    + CT: cắt HU [-200, 800] rồi chuẩn hóa [0,1]
    + MRI: chuẩn hóa [0,1] (và có thể bật/tắt khử nhiễu & bias field)
- (TÙY CHỌN) Khử nhiễu & artifact cho MRI:
    + N4 bias correction (SimpleITK)
    + Gaussian smoothing nhẹ (sigma=0.5)
  -> Nếu tắt, bỏ qua toàn bộ bước N4 + Gaussian.
- Cắt lát 2D:
    + Với mỗi case: tính bbox ROI tim hình vuông bao phủ toàn bộ GT của 7 cấu trúc trên toàn volume
    + FIX quan trọng: lọc "đốm nhãn" bằng cách GIỮ THÀNH PHẦN LIÊN THÔNG LỚN NHẤT (LCC)
      trước khi tính bbox, tránh trường hợp như MRI 1002 crop quá thừa.
    + Mở rộng bbox thêm margin 10 pixel (4 hướng)
    + Crop tất cả lát theo bbox, resize 256x256, lưu PNG
- Label preprocessing:
    + Chỉ giữ 4 cấu trúc để so sánh paper:
        1 = AA  (Ascending Aorta - 820)
        2 = LAC (Left Atrium Cavity - 420)
        3 = LVC (Left Ventricle Cavity - 500)
        4 = MYO (LV Myocardium - 205)
      0 = background
    + Lưu:
        - label: PNG chứa giá trị 0..4
        - colorized_label: overlay màu lên ảnh xám

Input:
D:\\MM-WHS 2017 Dataset\\{ct_train, mr_train}\\*_image.nii.gz, *_label.nii.gz

Output:
data\\processed\\{CT, MRI}\\HEART-xxxx\\{img,label,colorized_label}\\000.png ...

Lỗi thường gặp & cách đã xử lý:
- Pillow warning mode deprecated -> không truyền mode= khi Image.fromarray
- Overlay lỗi boolean index mismatch -> overlay dùng mask 2D đúng shape
- N4 không hỗ trợ int16 3D -> cast MRI sang Float32 trước khi N4
- Không dùng SetShrinkFactor (vì nhiều bản SimpleITK không có)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
import SimpleITK as sitk

try:
    from PIL import Image
except Exception as e:
    raise ImportError("Bạn cần cài Pillow để lưu PNG: pip install pillow") from e


# ============================================================
# CẤU HÌNH (CHỈ CẦN SỬA 2 DÒNG NÀY)
# ============================================================
RAW_ROOT = Path(r"D:\MM-WHS 2017 Dataset")
OUT_ROOT = Path(r"..\data\processed")

OUT_SIZE = 256          # kích thước lát output
BBOX_MARGIN = 10        # margin bbox (pixel) mỗi hướng
TARGET_ORIENT = "RAS"   # đưa về RAS

# ---- TÙY CHỌN KHỬ NHIỄU/ARTIFACT CHO MRI ----
MRI_DENOISE_AND_BIAS_CORRECT = True  # True: N4 + Gaussian, False: bỏ qua

# MRI params (chỉ có tác dụng khi MRI_DENOISE_AND_BIAS_CORRECT=True)
MRI_GAUSS_SIGMA = 0.5
N4_SHRINK_FACTOR = 2    # shrink ảnh trước N4 (>=1)

# Bật/tắt lọc "đốm nhãn" trước khi tính bbox
USE_LARGEST_CC_FOR_BBOX = True

# Overlay
OVERLAY_ALPHA = 0.35


# ============================================================
# LABEL VALUES (gốc)
# ============================================================
LABEL_VALUES_7 = [500, 600, 420, 550, 205, 820, 850]

REMAP_4: Dict[int, int] = {
    820: 1,  # AA
    420: 2,  # LAC
    500: 3,  # LVC
    205: 4,  # MYO
}

COLOR_MAP: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (255, 0, 0),      # AA
    2: (0, 255, 0),      # LAC
    3: (0, 128, 255),    # LVC
    4: (255, 255, 0),    # MYO
}


# ============================================================
# TIỆN ÍCH CHUNG
# ============================================================
def _read_nii(path: Path) -> sitk.Image:
    return sitk.ReadImage(str(path))


def _to_ras(img: sitk.Image) -> sitk.Image:
    f = sitk.DICOMOrientImageFilter()
    f.SetDesiredCoordinateOrientation(TARGET_ORIENT)
    return f.Execute(img)


def _minmax_norm(vol: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    vmin = float(np.min(vol))
    vmax = float(np.max(vol))
    if vmax - vmin < eps:
        return np.zeros_like(vol, dtype=np.float32)
    return ((vol - vmin) / (vmax - vmin)).astype(np.float32)


def _ct_norm(vol: np.ndarray) -> np.ndarray:
    vol = np.clip(vol, -200.0, 800.0)
    return _minmax_norm(vol)


def _save_png_gray_u8(path: Path, img_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_u8).save(str(path))


def _save_png_label_u8(path: Path, lab_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(lab_u8).save(str(path))


def _save_png_rgb(path: Path, rgb_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_u8).save(str(path))


def _resize_nn_u8(img_u8: np.ndarray, out_size: int) -> np.ndarray:
    pil = Image.fromarray(img_u8)
    pil = pil.resize((out_size, out_size), resample=Image.NEAREST)
    return np.asarray(pil, dtype=np.uint8)


def _resize_bilinear_u8(img_u8: np.ndarray, out_size: int) -> np.ndarray:
    pil = Image.fromarray(img_u8)
    pil = pil.resize((out_size, out_size), resample=Image.BILINEAR)
    return np.asarray(pil, dtype=np.uint8)


def _overlay_label_on_gray(gray_u8: np.ndarray, lab_u8: np.ndarray, alpha: float) -> np.ndarray:
    h, w = gray_u8.shape
    base = np.stack([gray_u8, gray_u8, gray_u8], axis=-1).astype(np.float32)

    color = np.zeros((h, w, 3), dtype=np.float32)
    for k, (r, g, b) in COLOR_MAP.items():
        if k == 0:
            continue
        m = (lab_u8 == k)
        if np.any(m):
            color[m, 0] = r
            color[m, 1] = g
            color[m, 2] = b

    mfg = (lab_u8 > 0)
    out = base.copy()
    out[mfg] = (1.0 - alpha) * base[mfg] + alpha * color[mfg]
    return np.clip(out, 0, 255).astype(np.uint8)


# ============================================================
# LABEL + BBOX
# ============================================================
def _remap_label_to_4classes(label_3d: np.ndarray) -> np.ndarray:
    out = np.zeros_like(label_3d, dtype=np.uint8)
    for src_val, dst_val in REMAP_4.items():
        out[label_3d == src_val] = np.uint8(dst_val)
    return out


def _largest_connected_component_3d(mask_3d_bool: np.ndarray) -> np.ndarray:
    """
    Giữ thành phần liên thông lớn nhất trong mask 3D (Z,Y,X).
    Mục đích: loại bỏ "đốm nhãn" (outlier) có thể kéo bbox bị thừa.
    """
    if not np.any(mask_3d_bool):
        return mask_3d_bool

    cc_img = sitk.GetImageFromArray(mask_3d_bool.astype(np.uint8))
    cc = sitk.ConnectedComponent(cc_img)  # nhãn 1..N

    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(cc)

    labels = list(stats.GetLabels())
    if len(labels) <= 1:
        return mask_3d_bool

    largest = max(labels, key=lambda l: stats.GetNumberOfPixels(l))
    keep = sitk.GetArrayFromImage(cc == largest).astype(bool)
    return keep


def _compute_square_bbox_from_7struct(label_3d: np.ndarray, margin: int) -> Tuple[int, int, int, int]:
    """
    Tính bbox hình vuông theo XY (trên toàn volume) bao phủ GT của 7 cấu trúc.

    FIX: nếu USE_LARGEST_CC_FOR_BBOX=True thì giữ LCC trước khi tính bbox.
    """
    fg = np.zeros_like(label_3d, dtype=bool)
    for v in LABEL_VALUES_7:
        fg |= (label_3d == v)

    if not np.any(fg):
        raise ValueError("Không tìm thấy foreground của 7 cấu trúc để tính bbox.")

    if USE_LARGEST_CC_FOR_BBOX:
        fg = _largest_connected_component_3d(fg)

    coords = np.argwhere(fg)  # [z,y,x]
    ys = coords[:, 1]
    xs = coords[:, 2]

    y0 = int(ys.min())
    y1 = int(ys.max()) + 1
    x0 = int(xs.min())
    x1 = int(xs.max()) + 1

    h = y1 - y0
    w = x1 - x0
    side = max(h, w)

    cy = (y0 + y1) / 2.0
    cx = (x0 + x1) / 2.0

    y0 = int(round(cy - side / 2.0))
    x0 = int(round(cx - side / 2.0))
    y1 = y0 + side
    x1 = x0 + side

    y0 -= margin
    y1 += margin
    x0 -= margin
    x1 += margin

    _, H, W = label_3d.shape
    y0 = max(0, y0)
    x0 = max(0, x0)
    y1 = min(H, y1)
    x1 = min(W, x1)

    return x0, y0, x1, y1


# ============================================================
# MRI: N4 + GAUSS + NORM (TÙY CHỌN)
# ============================================================
def _n4_bias_correct_sitk(mri_img: sitk.Image) -> sitk.Image:
    """
    N4 bias correction cho MRI.

    - Cast MRI sang Float32 (bắt buộc, tránh lỗi N4 không hỗ trợ int16 3D)
    - Mask Otsu
    - Shrink trước khi chạy N4 (để nhanh)
    - Resample bias field về kích thước gốc
    """
    img = sitk.Cast(mri_img, sitk.sitkFloat32)

    mask = sitk.OtsuThreshold(img, 0, 1, 200)
    mask = sitk.Cast(mask, sitk.sitkUInt8)

    sf = int(max(1, N4_SHRINK_FACTOR))
    if sf > 1:
        img_small = sitk.Shrink(img, [sf, sf, sf])
        mask_small = sitk.Shrink(mask, [sf, sf, sf])
    else:
        img_small = img
        mask_small = mask

    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50, 50, 30, 20])

    _ = corrector.Execute(img_small, mask_small)

    log_field_small = corrector.GetLogBiasFieldAsImage(img_small)

    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(img)
    resampler.SetInterpolator(sitk.sitkBSpline)
    log_field = resampler.Execute(log_field_small)

    corrected = img / sitk.Exp(log_field)
    return corrected


def _mri_preprocess_to_numpy(img_sitk: sitk.Image) -> np.ndarray:
    """
    MRI:
    - Nếu MRI_DENOISE_AND_BIAS_CORRECT=True:
        N4 + Gaussian
      else:
        chỉ cast float32 (ổn định) và bỏ qua N4/Gaussian
    - Sau đó chuẩn hóa [0,1]
    """
    if MRI_DENOISE_AND_BIAS_CORRECT:
        img_corr = _n4_bias_correct_sitk(img_sitk)
        img_smooth = sitk.DiscreteGaussian(img_corr, variance=float(MRI_GAUSS_SIGMA ** 2))
        vol = sitk.GetArrayFromImage(img_smooth).astype(np.float32)
    else:
        img_f = sitk.Cast(img_sitk, sitk.sitkFloat32)
        vol = sitk.GetArrayFromImage(img_f).astype(np.float32)

    vol = _minmax_norm(vol)
    return vol


# ============================================================
# THU THẬP CASE TRAIN
# ============================================================
def _collect_train_cases(train_dir: Path, prefix: str) -> List[Tuple[str, Path, Path]]:
    items: List[Tuple[str, Path, Path]] = []
    imgs = sorted(train_dir.glob(f"{prefix}_*_image.nii.gz"))

    for ip in imgs:
        case_id = ip.name.replace(f"{prefix}_", "").replace("_image.nii.gz", "")
        lp = train_dir / f"{prefix}_{case_id}_label.nii.gz"
        if not lp.exists():
            print(f"[CẢNH BÁO] Thiếu label cho case {case_id}: {lp}")
            continue
        items.append((case_id, ip, lp))

    return items


# ============================================================
# XỬ LÝ 1 CASE
# ============================================================
def _process_one_case(modality_name: str, case_id: str, img_path: Path, lab_path: Path, out_root: Path) -> None:
    print(f"\n[{modality_name}] Đang xử lý case {case_id}")
    print(f"  - Image: {img_path.name}")
    print(f"  - Label: {lab_path.name}")

    img = _read_nii(img_path)
    lab = _read_nii(lab_path)

    img = _to_ras(img)
    lab = _to_ras(lab)

    lab_np = sitk.GetArrayFromImage(lab).astype(np.int32)  # (Z,Y,X)

    try:
        x0, y0, x1, y1 = _compute_square_bbox_from_7struct(lab_np, margin=BBOX_MARGIN)
        print(f"  - BBox (x0,y0,x1,y1): ({x0},{y0},{x1},{y1}) | LCC={USE_LARGEST_CC_FOR_BBOX}")
    except Exception as e:
        print(f"[{modality_name}][LỖI] Case {case_id}: không tính được bbox từ GT. Lý do: {e}")
        return

    # preprocess intensity
    if modality_name.upper() == "CT":
        img_np = sitk.GetArrayFromImage(img).astype(np.float32)
        img_np = _ct_norm(img_np)
    else:
        try:
            img_np = _mri_preprocess_to_numpy(img)
        except Exception as e:
            print(f"[MRI][LỖI] Case {case_id}: lỗi khi tiền xử lý MRI. Lý do: {e}")
            return

    # remap label 4 lớp
    lab4_np = _remap_label_to_4classes(lab_np)

    # folder output
    out_case = out_root / f"HEART-{case_id}"
    out_img_dir = out_case / "img"
    out_lab_dir = out_case / "label"
    out_col_dir = out_case / "colorized_label"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lab_dir.mkdir(parents=True, exist_ok=True)
    out_col_dir.mkdir(parents=True, exist_ok=True)

    Z = int(img_np.shape[0])
    print(f"  - Số lát: {Z}")

    for z in range(Z):
        img2d = img_np[z]   # (Y,X) float [0,1]
        lab2d = lab4_np[z]  # (Y,X) uint8

        img_crop = img2d[y0:y1, x0:x1]
        lab_crop = lab2d[y0:y1, x0:x1]

        img_u8 = np.clip(img_crop * 255.0, 0, 255).astype(np.uint8)
        lab_u8 = lab_crop.astype(np.uint8)

        img_rs = _resize_bilinear_u8(img_u8, OUT_SIZE)
        lab_rs = _resize_nn_u8(lab_u8, OUT_SIZE)

        col = _overlay_label_on_gray(img_rs, lab_rs, alpha=OVERLAY_ALPHA)

        fname = f"{z:03d}.png"
        _save_png_gray_u8(out_img_dir / fname, img_rs)
        _save_png_label_u8(out_lab_dir / fname, lab_rs)
        _save_png_rgb(out_col_dir / fname, col)

    print(f"  -> XONG: {out_case}")


# ============================================================
# MAIN
# ============================================================
def main() -> None:
    print("========== TIỀN XỬ LÝ MM-WHS (CHỈ *_train) ==========")
    print(f"RAW_ROOT: {RAW_ROOT}")
    print(f"OUT_ROOT: {OUT_ROOT.resolve()}")
    print(f"Re-orient: {TARGET_ORIENT}")
    print(f"Output slice: {OUT_SIZE}x{OUT_SIZE}")
    print(f"Margin bbox: {BBOX_MARGIN} px")
    print(f"MRI khử nhiễu & bias correction: {MRI_DENOISE_AND_BIAS_CORRECT}")
    if MRI_DENOISE_AND_BIAS_CORRECT:
        print(f"  - N4 shrink: {N4_SHRINK_FACTOR}")
        print(f"  - Gaussian sigma: {MRI_GAUSS_SIGMA}")
    print(f"Lọc LCC trước khi tính bbox: {USE_LARGEST_CC_FOR_BBOX}")
    print("----------------------------------------------------")

    ct_train_dir = RAW_ROOT / "ct_train"
    mr_train_dir = RAW_ROOT / "mr_train"

    if not ct_train_dir.exists():
        raise FileNotFoundError(f"Không thấy thư mục: {ct_train_dir}")
    if not mr_train_dir.exists():
        raise FileNotFoundError(f"Không thấy thư mục: {mr_train_dir}")

    out_ct = OUT_ROOT / "CT"
    out_mr = OUT_ROOT / "MRI"
    out_ct.mkdir(parents=True, exist_ok=True)
    out_mr.mkdir(parents=True, exist_ok=True)

    ct_cases = _collect_train_cases(ct_train_dir, prefix="ct_train")
    print(f"[CT] Tìm thấy {len(ct_cases)} case train có label.")
    for case_id, ip, lp in ct_cases:
        _process_one_case("CT", case_id, ip, lp, out_ct)

    mr_cases = _collect_train_cases(mr_train_dir, prefix="mr_train")
    print(f"\n[MRI] Tìm thấy {len(mr_cases)} case train có label.")
    for case_id, ip, lp in mr_cases:
        _process_one_case("MRI", case_id, ip, lp, out_mr)

    print("\n========== HOÀN TẤT ==========")
    print(f"Kết quả nằm trong: {OUT_ROOT.resolve()}")


if __name__ == "__main__":
    main()