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
    + XỬ LÝ ĐẦY ĐỦ 7 CẤU TRÚC:
        1 = LV cavity        (500)
        2 = RV cavity        (600)
        3 = LA cavity        (420)
        4 = RA cavity        (550)
        5 = LV myocardium    (205)
        6 = Ascending aorta  (820)
        7 = Pulmonary artery (850)
      0 = background
    + Lưu:
        - label: PNG chứa giá trị 0..7
        - colorized_label: overlay màu lên ảnh xám
- BỔ SUNG:
    + Xoay ảnh đã xử lý thêm 180 độ (theo chiều kim đồng hồ) để giống Slicer 3D
    + Print metadata: Shape (D,H,W), spacing (D,H,W), bbox, bbox size, new_spacing
    + Lưu metadata append vào metadata.csv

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
OUT_ROOT = Path(r"D:\SSDA_MM_WHS\data\processed")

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

# BỔ SUNG: xoay 180 độ sau resize (img + label)
ROTATE_180_CLOCKWISE = True

# BỔ SUNG: metadata.csv (append)
METADATA_CSV = OUT_ROOT / "metadata.csv"


# ============================================================
# LABEL VALUES (gốc)
# ============================================================
LABEL_VALUES_7 = [500, 600, 420, 550, 205, 820, 850]

# BỔ SUNG: remap đầy đủ 7 cấu trúc -> 1..7
REMAP_7: Dict[int, int] = {
    500: 1,  # LV cavity
    600: 2,  # RV cavity
    420: 3,  # LA cavity
    550: 4,  # RA cavity
    205: 5,  # LV myocardium
    820: 6,  # Ascending aorta
    850: 7,  # Pulmonary artery
}

# BỔ SUNG: color map cho 7 lớp (bạn có thể đổi nếu muốn)
COLOR_MAP: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (255, 255, 0),    # LV cavity
    2: (0, 128, 255),    # RV cavity
    3: (0, 255, 0),      # LA cavity
    4: (255, 0, 255),    # RA cavity
    5: (255, 128, 0),    # MYO
    6: (255, 0, 0),      # AA
    7: (0, 255, 255),    # PA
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
# BỔ SUNG: XOAY 180 ĐỘ (clockwise) CHO ẢNH 2D
# ============================================================
def _rotate_180_u8(arr2d_u8: np.ndarray) -> np.ndarray:
    # 180 độ quay chiều nào cũng như nhau
    return np.rot90(arr2d_u8, k=2).copy()


# ============================================================
# LABEL + BBOX
# ============================================================
def _remap_label_to_7classes(label_3d: np.ndarray) -> np.ndarray:
    out = np.zeros_like(label_3d, dtype=np.uint8)
    for src_val, dst_val in REMAP_7.items():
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
# BỔ SUNG: GHI METADATA CSV (append)
# ============================================================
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

    # Shape (D,H,W)
    img_np_for_shape = sitk.GetArrayFromImage(img)
    D, H, W = img_np_for_shape.shape  # (Z,Y,X)

    # Spacing SITK: (sx,sy,sz) -> (D,H,W) = (sz,sy,sx)
    sx, sy, sz = img.GetSpacing()
    spacing_dhw = (float(sz), float(sy), float(sx))

    lab_np = sitk.GetArrayFromImage(lab).astype(np.int32)  # (Z,Y,X)

    try:
        x0, y0, x1, y1 = _compute_square_bbox_from_7struct(lab_np, margin=BBOX_MARGIN)
        bbox_w = int(x1 - x0)
        bbox_h = int(y1 - y0)
        print(f"  - Shape (D,H,W) = ({D},{H},{W}), spacing (D,H,W) = ({spacing_dhw[0]:.6f},{spacing_dhw[1]:.6f},{spacing_dhw[2]:.6f})")
        print(f"  - BBox (x0,y0,x1,y1) = ({x0},{y0},{x1},{y1}) | bbox size (H,W)=({bbox_h},{bbox_w}) | LCC={USE_LARGEST_CC_FOR_BBOX}")
    except Exception as e:
        print(f"[{modality_name}][LỖI] Case {case_id}: không tính được bbox từ GT. Lý do: {e}")
        return

    # New spacing sau crop+resize về OUT_SIZE
    # D spacing giữ nguyên (sz); H,W spacing scale theo tỉ lệ (crop_size / OUT_SIZE)
    new_spacing_d = spacing_dhw[0]
    new_spacing_h = spacing_dhw[1] * (bbox_h / float(OUT_SIZE))
    new_spacing_w = spacing_dhw[2] * (bbox_w / float(OUT_SIZE))
    print(f"  - new_spacing (D,H,W) = ({new_spacing_d:.6f},{new_spacing_h:.6f},{new_spacing_w:.6f})")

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

    # remap label 7 lớp
    lab7_np = _remap_label_to_7classes(lab_np)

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
        img2d = img_np[z]    # (Y,X) float [0,1]
        lab2d = lab7_np[z]   # (Y,X) uint8

        img_crop = img2d[y0:y1, x0:x1]
        lab_crop = lab2d[y0:y1, x0:x1]

        img_u8 = np.clip(img_crop * 255.0, 0, 255).astype(np.uint8)
        lab_u8 = lab_crop.astype(np.uint8)

        img_rs = _resize_bilinear_u8(img_u8, OUT_SIZE)
        lab_rs = _resize_nn_u8(lab_u8, OUT_SIZE)

        # BỔ SUNG: xoay 180 độ để khớp hiển thị Slicer
        if ROTATE_180_CLOCKWISE:
            img_rs = _rotate_180_u8(img_rs)
            lab_rs = _rotate_180_u8(lab_rs)

        col = _overlay_label_on_gray(img_rs, lab_rs, alpha=OVERLAY_ALPHA)

        fname = f"{z:03d}.png"
        _save_png_gray_u8(out_img_dir / fname, img_rs)
        _save_png_label_u8(out_lab_dir / fname, lab_rs)
        _save_png_rgb(out_col_dir / fname, col)

    # BỔ SUNG: ghi metadata.csv (append)
    _append_metadata_row({
        "modality": modality_name,
        "case_id": case_id,
        "shape_D": D,
        "shape_H": H,
        "shape_W": W,
        "spacing_D": spacing_dhw[0],
        "spacing_H": spacing_dhw[1],
        "spacing_W": spacing_dhw[2],
        "bbox_x0": x0,
        "bbox_y0": y0,
        "bbox_x1": x1,
        "bbox_y1": y1,
        "bbox_H": bbox_h,
        "bbox_W": bbox_w,
        "out_size": OUT_SIZE,
        "new_spacing_D": new_spacing_d,
        "new_spacing_H": new_spacing_h,
        "new_spacing_W": new_spacing_w,
        "num_slices": Z,
        "rotate_180": int(bool(ROTATE_180_CLOCKWISE)),
        "use_lcc_for_bbox": int(bool(USE_LARGEST_CC_FOR_BBOX)),
        "bbox_margin": int(BBOX_MARGIN),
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