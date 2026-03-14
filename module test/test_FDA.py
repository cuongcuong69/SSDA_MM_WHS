from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

# =====================
# CFG D:\SSDA_MM_WHS\data\processed\CT\HEART-1005\img\071.png
# =====================
CFG = {
    "source_img": r"D:\SSDA_MM_WHS\data\processed\MRI\HEART-1006\img\163.png",
    "target_img": r"D:\SSDA_MM_WHS\data\processed\CT\HEART-1005\img\071.png",
    "beta": 0.35,  # low-frequency ratio (0, 1]
    "out_path": None,  # set None to skip saving
    "show": True,
}


def _read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def _to_3ch(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return np.repeat(img[:, :, None], 3, axis=2)
    return img


def _fda_source_to_target(src: np.ndarray, trg: np.ndarray, beta: float = 0.01) -> np.ndarray:
    """Apply FDA: replace low-frequency amplitude of src by trg.

    src, trg: RGB uint8 or float in [0, 255] or [0, 1]
    beta: ratio of low-frequency region size
    """
    if not (0.0 < beta <= 1.0):
        raise ValueError("beta must be in (0, 1]")

    src = _to_3ch(src).astype(np.float32)
    trg = _to_3ch(trg).astype(np.float32)

    if src.max() > 1.5:
        src = src / 255.0
    if trg.max() > 1.5:
        trg = trg / 255.0

    # FFT per channel
    src_fft = np.fft.fft2(src, axes=(0, 1))
    trg_fft = np.fft.fft2(trg, axes=(0, 1))

    src_amp = np.abs(src_fft)
    src_phase = np.angle(src_fft)
    trg_amp = np.abs(trg_fft)

    # shift to center low-freq
    src_amp_shift = np.fft.fftshift(src_amp, axes=(0, 1))
    trg_amp_shift = np.fft.fftshift(trg_amp, axes=(0, 1))

    h, w = src.shape[:2]
    cy, cx = h // 2, w // 2
    bh = int(np.floor(beta * h))
    bw = int(np.floor(beta * w))
    bh = max(1, bh)
    bw = max(1, bw)

    y1, y2 = cy - bh, cy + bh
    x1, x2 = cx - bw, cx + bw

    src_amp_shift[y1:y2, x1:x2, :] = trg_amp_shift[y1:y2, x1:x2, :]

    # inverse shift
    src_amp = np.fft.ifftshift(src_amp_shift, axes=(0, 1))

    # reconstruct
    src_fft_fda = src_amp * np.exp(1j * src_phase)
    src_fda = np.fft.ifft2(src_fft_fda, axes=(0, 1)).real

    src_fda = np.clip(src_fda, 0.0, 1.0)
    return (src_fda * 255.0).astype(np.uint8)


def run_fda(source_img: str, target_img: str, beta: float = 0.01, out_path: str | None = None, show: bool = True):
    src = _read_rgb(Path(source_img))
    trg = _read_rgb(Path(target_img))

    if src.shape[:2] != trg.shape[:2]:
        # resize target to source size for FFT compatibility
        trg = cv2.resize(trg, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_LINEAR)

    fda = _fda_source_to_target(src, trg, beta=beta)

    if out_path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), cv2.cvtColor(fda, cv2.COLOR_RGB2BGR))

    if show:
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        plt.imshow(src)
        plt.title("Source")
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.imshow(trg)
        plt.title("Target")
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.imshow(fda)
        plt.title(f"FDA (beta={beta})")
        plt.axis("off")

        plt.tight_layout()
        plt.show()

    return fda


if __name__ == "__main__":
    run_fda(
        CFG["source_img"],
        CFG["target_img"],
        beta=CFG["beta"],
        out_path=CFG["out_path"],
        show=CFG["show"],
    )
