# scripts/preprocess_mmwhs.py
# -*- coding: utf-8 -*-
"""
TIỀN XỬ LÝ DATASET MM-WHS 2017 (CHỈ *_train vì có label)

Mục tiêu (BẢN MỚI):
- Re-orientation: đưa CT/MRI + label về RAS
- (TÙY CHỌN) MRI: N4 bias correction + Gaussian smoothing
- Resample 3D ảnh + label về spacing 1x1x1 (mm)
    + Image: Linear
    + Label: Nearest
- Tính bbox bao phủ toàn bộ 7 cấu trúc trên LABEL SAU RESAMPLE 1x1x1
- Chuyển bbox -> HÌNH VUÔNG (lấy tâm bbox rồi mở rộng)
- Bbox có thể vượt biên -> padding 0 khi crop từng lát
- Crop theo bbox (trên ảnh resample), resize 256x256, lưu PNG
- Remap label 7 cấu trúc về 1..7
- Lưu overlay màu
- In và lưu metadata.csv: shape/spacing ban đầu, shape/spacing sau resample, bbox trên ảnh resample, padding, ...

Input:
D:\\MM-WHS 2017 Dataset\\{ct_train, mr_train}\\*_image.nii.gz, *_label.nii.gz

Output:
data\\processed\\{CT, MRI}\\HEART-xxxx\\{img,label,colorized_label}\\000.png ...
và data\\processed\\metadata.csv
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, List
import csv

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
OUT_ROOT = Path(r"D:\SSDA_MM_WHS\data\processed2")

OUT_SIZE = 256
BBOX_MARGIN = 10  # margin theo pixel trên ảnh resample (vì spacing=1mm -> pixel ~ mm)
TARGET_ORIENT = "RAS"

# Resample target spacing (mm)
RESAMPLE_SPACING_XYZ = (1.0, 1.0, 1.0)  # (sx, sy, sz)

# ---- TÙY CHỌN KHỬ NHIỄU/ARTIFACT CHO MRI ----
MRI_DENOISE_AND_BIAS_CORRECT = True
MRI_GAUSS_SIGMA = 0.5
N4_SHRINK_FACTOR = 2

# Bật/tắt lọc "đốm nhãn" trước khi tính bbox
USE_LARGEST_CC_FOR_BBOX = True

# Overlay
OVERLAY_ALPHA = 0.25

# Xoay 180 độ sau resize (img + label)
ROTATE_180_CLOCKWISE = True

# metadata.csv (append)
METADATA_CSV = OUT_ROOT / "metadata.csv"


# ============================================================
# LABEL VALUES (gốc)
# ============================================================
LABEL_VALUES_7 = [500, 600, 420, 550, 205, 820, 850]

REMAP_7: Dict[int, int] = {
    500: 1,  # LV cavity
    600: 2,  # RV cavity
    420: 3,  # LA cavity
    550: 4,  # RA cavity
    205: 5,  # LV myocardium
    820: 6,  # Ascending aorta
    850: 7,  # Pulmonary artery
}

COLOR_MAP: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (255, 255, 0),
    2: (0, 128, 255),
    3: (0, 255, 0),
    4: (255, 0, 255),
    5: (255, 128, 0),
    6: (255, 0, 0),
    7: (0, 255, 255),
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


def _rotate_180_u8(arr2d_u8: np.ndarray) -> np.ndarray:
    return np.rot90(arr2d_u8, k=2).copy()


def _append_metadata_row(row: Dict[str, object]) -> None:
    METADATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    file_exists = METADATA_CSV.exists()

    fieldnames = list(row.keys())
    with open(METADATA_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ============================================================
# RESAMPLE 3D -> 1x1x1
# ============================================================
def _resample_to_spacing(
    img: sitk.Image,
    out_spacing_xyz: Tuple[float, float, float],
    is_label: bool,
) -> sitk.Image:
    """
    Resample ảnh 3D về out_spacing_xyz (sx,sy,sz).
    - Image: Linear
    - Label: Nearest
    """
    in_spacing = img.GetSpacing()     # (sx,sy,sz)
    in_size = img.GetSize()           # (W,H,D) theo SITK: (x,y,z)

    out_spacing = out_spacing_xyz
    out_size = [
        int(np.round(in_size[0] * (in_spacing[0] / out_spacing[0]))),
        int(np.round(in_size[1] * (in_spacing[1] / out_spacing[1]))),
        int(np.round(in_size[2] * (in_spacing[2] / out_spacing[2]))),
    ]
    out_size = [max(1, s) for s in out_size]

    res = sitk.ResampleImageFilter()
    res.SetOutputSpacing(out_spacing)
    res.SetSize(out_size)
    res.SetOutputDirection(img.GetDirection())
    res.SetOutputOrigin(img.GetOrigin())
    res.SetTransform(sitk.Transform())
    if is_label:
        res.SetInterpolator(sitk.sitkNearestNeighbor)
        res.SetDefaultPixelValue(0)
    else:
        res.SetInterpolator(sitk.sitkLinear)
        res.SetDefaultPixelValue(0)

    return res.Execute(img)


# ============================================================
# MRI: N4 + GAUSS
# ============================================================
def _n4_bias_correct_sitk(mri_img: sitk.Image) -> sitk.Image:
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


def _mri_preprocess_sitk(img_sitk: sitk.Image) -> sitk.Image:
    """
    Trả về ảnh MRI sitkFloat32 đã (tùy chọn) N4+Gaussian.
    """
    img_f = sitk.Cast(img_sitk, sitk.sitkFloat32)
    if MRI_DENOISE_AND_BIAS_CORRECT:
        img_f = _n4_bias_correct_sitk(img_f)
        img_f = sitk.DiscreteGaussian(img_f, variance=float(MRI_GAUSS_SIGMA ** 2))
    return img_f


# ============================================================
# LABEL + BBOX
# ============================================================
def _remap_label_to_7classes(label_3d: np.ndarray) -> np.ndarray:
    out = np.zeros_like(label_3d, dtype=np.uint8)
    for src_val, dst_val in REMAP_7.items():
        out[label_3d == src_val] = np.uint8(dst_val)
    return out


def _largest_connected_component_3d(mask_3d_bool: np.ndarray) -> np.ndarray:
    if not np.any(mask_3d_bool):
        return mask_3d_bool

    cc_img = sitk.GetImageFromArray(mask_3d_bool.astype(np.uint8))
    cc = sitk.ConnectedComponent(cc_img)

    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(cc)

    labels = list(stats.GetLabels())
    if len(labels) <= 1:
        return mask_3d_bool

    largest = max(labels, key=lambda l: stats.GetNumberOfPixels(l))
    keep = sitk.GetArrayFromImage(cc == largest).astype(bool)
    return keep


def _compute_square_bbox_unclamped_from_7struct(
    label_3d: np.ndarray,
    margin: int,
) -> Tuple[int, int, int, int, int]:
    """
    label_3d: numpy (Z,Y,X) của LABEL SAU RESAMPLE
    bbox tính theo XY, sau đó chuyển thành hình vuông + margin.
    bbox có thể vượt biên -> crop sẽ padding.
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

    y0_t = int(ys.min())
    y1_t = int(ys.max()) + 1
    x0_t = int(xs.min())
    x1_t = int(xs.max()) + 1

    h = y1_t - y0_t
    w = x1_t - x0_t
    side = int(max(h, w))

    cy = (y0_t + y1_t) / 2.0
    cx = (x0_t + x1_t) / 2.0

    y0 = int(round(cy - side / 2.0))
    x0 = int(round(cx - side / 2.0))
    y1 = y0 + side
    x1 = x0 + side

    y0 -= margin
    x0 -= margin
    y1 += margin
    x1 += margin

    side_with_margin = int(y1 - y0)
    return x0, y0, x1, y1, side_with_margin


def _crop_with_padding_2d_u8(
    img2d_u8: np.ndarray,
    x0: int, y0: int, x1: int, y1: int,
    pad_value: int = 0,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Crop 2D theo bbox có thể vượt biên -> padding.
    """
    H, W = img2d_u8.shape
    out_h = int(y1 - y0)
    out_w = int(x1 - x0)
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"BBox không hợp lệ: ({x0},{y0},{x1},{y1})")

    sx0 = max(0, x0)
    sy0 = max(0, y0)
    sx1 = min(W, x1)
    sy1 = min(H, y1)

    pad_left = int(max(0, 0 - x0))
    pad_top = int(max(0, 0 - y0))
    pad_right = int(max(0, x1 - W))
    pad_bottom = int(max(0, y1 - H))

    patch = np.full((out_h, out_w), pad_value, dtype=np.uint8)

    dy0 = pad_top
    dx0 = pad_left
    dy1 = dy0 + (sy1 - sy0)
    dx1 = dx0 + (sx1 - sx0)

    if (sy1 > sy0) and (sx1 > sx0):
        patch[dy0:dy1, dx0:dx1] = img2d_u8[sy0:sy1, sx0:sx1]

    return patch, (pad_top, pad_bottom, pad_left, pad_right)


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

    # 1) RAS
    img = _to_ras(img)
    lab = _to_ras(lab)

    # Metadata gốc
    # SITK size: (x,y,z) ; numpy: (z,y,x)
    orig_size_xyz = img.GetSize()
    orig_spacing_xyz = img.GetSpacing()
    orig_np = sitk.GetArrayFromImage(img)
    orig_D, orig_H, orig_W = orig_np.shape
    orig_spacing_dhw = (float(orig_spacing_xyz[2]), float(orig_spacing_xyz[1]), float(orig_spacing_xyz[0]))

    # 2) MRI optional preprocess (trước resample)
    if modality_name.upper() == "MRI":
        try:
            img = _mri_preprocess_sitk(img)
        except Exception as e:
            print(f"[MRI][LỖI] Case {case_id}: lỗi N4/Gaussian. Lý do: {e}")
            return

    # 3) Resample 3D -> 1x1x1
    img_r = _resample_to_spacing(img, RESAMPLE_SPACING_XYZ, is_label=False)
    lab_r = _resample_to_spacing(lab, RESAMPLE_SPACING_XYZ, is_label=True)

    res_size_xyz = img_r.GetSize()
    res_spacing_xyz = img_r.GetSpacing()
    img_r_np = sitk.GetArrayFromImage(img_r)  # (Z,Y,X)
    lab_r_np = sitk.GetArrayFromImage(lab_r).astype(np.int32)

    res_D, res_H, res_W = img_r_np.shape
    res_spacing_dhw = (float(res_spacing_xyz[2]), float(res_spacing_xyz[1]), float(res_spacing_xyz[0]))

    # 4) bbox trên label resample
    try:
        x0, y0, x1, y1, crop_side = _compute_square_bbox_unclamped_from_7struct(lab_r_np, margin=BBOX_MARGIN)
        print(f"  - Shape gốc (D,H,W) = ({orig_D},{orig_H},{orig_W}), spacing gốc (D,H,W) = ({orig_spacing_dhw[0]:.4f},{orig_spacing_dhw[1]:.4f},{orig_spacing_dhw[2]:.4f})")
        print(f"  - Shape resample (D,H,W) = ({res_D},{res_H},{res_W}), spacing resample (D,H,W) = ({res_spacing_dhw[0]:.4f},{res_spacing_dhw[1]:.4f},{res_spacing_dhw[2]:.4f})")
        print(f"  - BBox trên RESAMPLE (UNCLAMPED): (x0,y0,x1,y1)=({x0},{y0},{x1},{y1}) | crop_side={crop_side} | margin={BBOX_MARGIN} | LCC={USE_LARGEST_CC_FOR_BBOX}")
    except Exception as e:
        print(f"[{modality_name}][LỖI] Case {case_id}: không tính được bbox trên label resample. Lý do: {e}")
        return

    # 5) intensity normalize (làm trên numpy resample)
    if modality_name.upper() == "CT":
        img_f = img_r_np.astype(np.float32)
        img_f = _ct_norm(img_f)
    else:
        # MRI: img_r đã float32 nếu bạn bật preprocess; nếu tắt thì có thể là kiểu khác -> cast
        img_f = img_r_np.astype(np.float32)
        img_f = _minmax_norm(img_f)

    # 6) remap label 7 lớp (trên label resample)
    lab7 = _remap_label_to_7classes(lab_r_np)

    # 7) new spacing sau crop+resize (D giữ 1mm; H/W = 1mm * crop_side/256)
    new_spacing_d = float(res_spacing_dhw[0])  # gần như 1.0
    new_spacing_h = float(res_spacing_dhw[1]) * (crop_side / float(OUT_SIZE))
    new_spacing_w = float(res_spacing_dhw[2]) * (crop_side / float(OUT_SIZE))
    print(f"  - new_spacing sau crop+resize (D,H,W) = ({new_spacing_d:.4f},{new_spacing_h:.4f},{new_spacing_w:.4f})")

    # output folders
    out_case = out_root / f"HEART-{case_id}"
    out_img_dir = out_case / "img"
    out_lab_dir = out_case / "label"
    out_col_dir = out_case / "colorized_label"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lab_dir.mkdir(parents=True, exist_ok=True)
    out_col_dir.mkdir(parents=True, exist_ok=True)

    Z = int(img_f.shape[0])
    print(f"  - Số lát sau resample: {Z}")

    pad_top = pad_bottom = pad_left = pad_right = 0

    for z in range(Z):
        img2d = img_f[z]          # float [0,1]
        lab2d = lab7[z].astype(np.uint8)

        img_u8_full = np.clip(img2d * 255.0, 0, 255).astype(np.uint8)

        img_patch, pads = _crop_with_padding_2d_u8(img_u8_full, x0, y0, x1, y1, pad_value=0)
        lab_patch, _ = _crop_with_padding_2d_u8(lab2d, x0, y0, x1, y1, pad_value=0)

        if z == 0:
            pad_top, pad_bottom, pad_left, pad_right = pads
            if any(p > 0 for p in pads):
                print(f"  - Padding do bbox vượt biên (trên RESAMPLE): top={pad_top}, bottom={pad_bottom}, left={pad_left}, right={pad_right}")

        img_rs = _resize_bilinear_u8(img_patch, OUT_SIZE)
        lab_rs = _resize_nn_u8(lab_patch, OUT_SIZE)

        if ROTATE_180_CLOCKWISE:
            img_rs = _rotate_180_u8(img_rs)
            lab_rs = _rotate_180_u8(lab_rs)

        col = _overlay_label_on_gray(img_rs, lab_rs, alpha=OVERLAY_ALPHA)

        fname = f"{z:03d}.png"
        _save_png_gray_u8(out_img_dir / fname, img_rs)
        _save_png_label_u8(out_lab_dir / fname, lab_rs)
        _save_png_rgb(out_col_dir / fname, col)

    # CSV
    _append_metadata_row({
        "modality": modality_name,
        "case_id": case_id,

        # gốc
        "orig_shape_D": orig_D,
        "orig_shape_H": orig_H,
        "orig_shape_W": orig_W,
        "orig_spacing_D": orig_spacing_dhw[0],
        "orig_spacing_H": orig_spacing_dhw[1],
        "orig_spacing_W": orig_spacing_dhw[2],

        # resample
        "res_shape_D": res_D,
        "res_shape_H": res_H,
        "res_shape_W": res_W,
        "res_spacing_D": res_spacing_dhw[0],
        "res_spacing_H": res_spacing_dhw[1],
        "res_spacing_W": res_spacing_dhw[2],
        "resample_to": "1x1x1",

        # bbox trên resample (unclamped)
        "bbox_x0": x0,
        "bbox_y0": y0,
        "bbox_x1": x1,
        "bbox_y1": y1,
        "bbox_side": crop_side,
        "bbox_margin": int(BBOX_MARGIN),
        "use_lcc_for_bbox": int(bool(USE_LARGEST_CC_FOR_BBOX)),

        # padding do vượt biên
        "pad_top": int(pad_top),
        "pad_bottom": int(pad_bottom),
        "pad_left": int(pad_left),
        "pad_right": int(pad_right),

        # output
        "out_size": OUT_SIZE,
        "new_spacing_D": float(new_spacing_d),
        "new_spacing_H": float(new_spacing_h),
        "new_spacing_W": float(new_spacing_w),
        "num_slices": Z,

        # flags
        "rotate_180": int(bool(ROTATE_180_CLOCKWISE)),
        "target_orient": TARGET_ORIENT,
        "mri_n4_gauss": int(bool(MRI_DENOISE_AND_BIAS_CORRECT)),
        "n4_shrink": int(N4_SHRINK_FACTOR),
        "mri_gauss_sigma": float(MRI_GAUSS_SIGMA),
    })

    print(f"  -> XONG: {out_case}")


# ============================================================
# MAIN
# ============================================================
def main() -> None:
    print("========== TIỀN XỬ LÝ MM-WHS (RESAMPLE 1x1x1 + BBOX TRÊN RESAMPLE) ==========")
    print(f"RAW_ROOT: {RAW_ROOT}")
    print(f"OUT_ROOT: {OUT_ROOT.resolve()}")
    print(f"Re-orient: {TARGET_ORIENT}")
    print(f"Resample spacing xyz: {RESAMPLE_SPACING_XYZ}")
    print(f"Output slice: {OUT_SIZE}x{OUT_SIZE}")
    print(f"Margin bbox (px trên ảnh resample): {BBOX_MARGIN} px")
    print(f"MRI khử nhiễu & bias correction: {MRI_DENOISE_AND_BIAS_CORRECT}")
    if MRI_DENOISE_AND_BIAS_CORRECT:
        print(f"  - N4 shrink: {N4_SHRINK_FACTOR}")
        print(f"  - Gaussian sigma: {MRI_GAUSS_SIGMA}")
    print(f"Lọc LCC trước khi tính bbox: {USE_LARGEST_CC_FOR_BBOX}")
    print(f"Xoay 180 độ sau resize: {ROTATE_180_CLOCKWISE}")
    print(f"Metadata CSV (append): {METADATA_CSV.resolve()}")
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
    print(f"Metadata: {METADATA_CSV.resolve()}")


if __name__ == "__main__":
    main()