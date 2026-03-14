# baseline_target_oracle/train_baseline_target_oracle.py
# -*- coding: utf-8 -*-

"""
Baseline TARGET-ORACLE (Upper Bound) cho SSDA MM-WHS (CT -> MRI)

Mục tiêu (UB - ceiling):
- TRAIN_MODE="train": train oracle trên MRI (labeled)
- TRAIN_MODE="finetune": fine-tune từ checkpoint (thường là source-only)

Quan trọng về "oracle":
- Nếu ORACLE_ASSUME_UNLABELED_HAS_LABEL=True:
    + Train dataset = MRI fully labeled = (mri_labeled + mri_unlabeled) nhưng with_label=True
    + Yêu cầu: các case nằm trong mri_unlabeled cũng PHẢI có label thật trong processed_root/MRI/<case>/label
- Nếu ORACLE_ASSUME_UNLABELED_HAS_LABEL=False:
    + Train dataset chỉ = mri_labeled (an toàn theo split hiện tại)

Val/Test:
- Val:  mri_test (early stopping theo dice_val_fg)
- Test: mri_test (chạy nếu EVAL_TEST=True)

(ĐÃ FIX theo bản source_only)
1) Dice metrics "filtered":
   - Chỉ xét slice nếu (Pred có FG) hoặc (GT có FG)
   - Với từng class trên slice: denom=|Pred_c|+|GT_c| == 0 => BỎ QUA
   - dice_fg: mean các class 1..C-1 có count>0
   - dice_all: mean các class 0..C-1 có count>0 (tính cả background)

2) Fix device mismatch trong DiceMeterFiltered
3) Fix warning autocast + GradScaler:
   - torch.amp.autocast
   - torch.amp.GradScaler("cuda", ...)

4) Resume linh hoạt (khi TRAIN_MODE="train"):
   - RESUME_PATH (ưu tiên) hoặc AUTO_RESUME -> exp_dir/last.pt
   - LOAD_WEIGHTS_ONLY:
       + True: chỉ load weight model, không resume optimizer/scheduler/scaler/epoch
       + False: resume đầy đủ

5) Fine-tune:
   - LR_BASE_FINETUNE=1e-4
   - FINETUNE_CKPT: path checkpoint
   - FINETUNE_LOAD:
       + "weights": chỉ load model weights (khuyến nghị)
       + "full": resume full state nếu checkpoint cùng format

BỔ SUNG (chỉ thêm vào, không bỏ phần cũ):
6) (Tùy chọn) Train thêm cả SOURCE CT (ct_train) song song với MRI oracle:
   - USE_CT_SOURCE=True để bật
   - CT_LOSS_WEIGHT và MRI_LOSS_WEIGHT để cân bằng loss hai domain
   - CT dùng augment riêng (is_mri=False)
   - Vẫn giữ Val/Test = mri_test như cũ (đúng “target oracle”)
   - Log thêm train_ct/* và train_mri/* (step + epoch) bên cạnh train/* (tổng)
"""

from __future__ import annotations

import sys
import time
import math
import random
import json
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import wandb
_HAS_WANDB = True

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from models.unet import Unet
from models.unet_v2 import UnetV2
from data.dataloader_2D import (
    MMWHS2DDataset,
    build_train_aug,
    build_val_aug,
)

# ============================================================
# CONFIG
# ============================================================
CFG: Dict[str, Any] = {
    "EXP_NAME": "baseline_target_oracle_include_sourceCT_4_11_12_18",
    "SEED": 0,

    "SPLIT_JSON": str(ROOT / "splits_seed0.json"),
    "PROCESSED_ROOT": str(ROOT / "data" / "processed"),

    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "AMP": True,

    "N_CHANNELS": 1,
    "N_CLASSES": 8,  # 0..7 (7 cấu trúc + background)

    "BATCH_SIZE": 8,
    "NUM_WORKERS": 0,
    "PIN_MEMORY": True,

    "EPOCHS": 50,
    "WARMUP_EPOCHS": 5,
    "LR_MIN": 1e-6,
    "WEIGHT_DECAY": 1e-4,

    # -------- Train vs Fine-tune --------
    "TRAIN_MODE": "train",  # "train" hoặc "finetune"

    "LR_BASE_TRAIN": 3e-4,
    "LR_BASE_FINETUNE": 1e-4,

    # Fine-tune
    "FINETUNE_CKPT": r"",
    "FINETUNE_LOAD": "weights",  # "weights" hoặc "full"

    # Oracle setting:
    # True  = coi như MRI unlabeled cũng có label (oracle đúng nghĩa)
    # False = chỉ train trên mri_labeled (an toàn theo split)
    "ORACLE_ASSUME_UNLABELED_HAS_LABEL": True,

    "EARLYSTOP_PATIENCE": 10,

    "EVAL_TEST": False,
    "USE_MRI_BIAS_AUG": True,

    # Loss weights
    "W_CE": 1.0,
    "W_DICE": 1.0,
    "DICE_EXCLUDE_BG": True,   # cho LOSS Dice (khuyến nghị True)

    # wandb
    "W_USE": True,
    "W_PROJECT": "SSDA_MM_WHS_7C",

    # overlay config
    "LOG_VAL_OVERLAYS": True,
    "LOG_TEST_OVERLAYS": True,
    "W_LOG_OVERLAY_MAX": 108,
    "OVERLAY_ONLY_FOREGROUND": True,

    # checkpoint/resume (chỉ áp cho TRAIN_MODE="train")
    "SAVE_DIR": str(ROOT / "experiments" / "baseline_target_oracle"),
    "AUTO_RESUME": False,
    "RESUME_PATH": "",

    # True: chỉ load weight model (không resume optimizer/scheduler/scaler)
    "LOAD_WEIGHTS_ONLY": False,

    # ===========================
    # (BỔ SUNG) TRAIN KÈM SOURCE CT
    # ===========================
    # Bật để train thêm ct_train song song với MRI oracle.
    "USE_CT_SOURCE": True,

    # Trọng số tổng loss khi trộn 2 domain:
    # loss_total = MRI_LOSS_WEIGHT * loss_mri + CT_LOSS_WEIGHT * loss_ct
    "MRI_LOSS_WEIGHT": 1.0,
    "CT_LOSS_WEIGHT": 1.0,

    # Nếu muốn batch CT khác batch MRI (tuỳ bạn). Mặc định = BATCH_SIZE
    "CT_BATCH_SIZE": 8,

    # Nếu True: trong 1 epoch, số bước = max(len(mri_loader), len(ct_loader))
    # và dùng infinite iterator cho loader ngắn hơn.
    # Nếu False: số bước = min(len(...)) (zip bình thường).
    "MIX_TRAIN_USE_MAX_STEPS": True,
}

# ============================================================
# UTILS
# ============================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, v: float, n: int = 1) -> None:
        self.sum += float(v) * n
        self.count += int(n)

    @property
    def avg(self) -> float:
        return self.sum / max(1, self.count)


def _load_json(p: Path) -> Dict[str, Any]:
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# (BỔ SUNG) INFINITE LOADER
# ============================================================
def infinite_loader(loader: DataLoader) -> Iterator[Dict[str, Any]]:
    """
    Lặp vô hạn qua DataLoader. Hữu ích khi muốn số bước/epoch = max(len(a), len(b)).
    """
    while True:
        for b in loader:
            yield b


# ============================================================
# LOSS: CE + SOFT DICE
# ============================================================
def soft_dice_loss_multiclass(
    logits: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    exclude_bg: bool = True,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    probs = torch.softmax(logits, dim=1)
    t1h = F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()

    dims = (0, 2, 3)
    inter = torch.sum(probs * t1h, dim=dims)
    denom = torch.sum(probs + t1h, dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)  # (C,)

    if exclude_bg and num_classes > 1:
        dice_used = dice[1:]
    else:
        dice_used = dice

    dice_loss = 1.0 - dice_used.mean()
    return dice_loss, dice


class DiceCELoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        w_ce: float = 1.0,
        w_dice: float = 1.0,
        dice_exclude_bg: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.ce = nn.CrossEntropyLoss()
        self.w_ce = float(w_ce)
        self.w_dice = float(w_dice)
        self.dice_exclude_bg = bool(dice_exclude_bg)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        ce = self.ce(logits, target)
        dice_loss, dice_pc_soft = soft_dice_loss_multiclass(
            logits, target, self.num_classes, exclude_bg=self.dice_exclude_bg
        )
        total = self.w_ce * ce + self.w_dice * dice_loss
        return {"total": total, "ce": ce, "dice": dice_loss, "dice_pc_soft": dice_pc_soft.detach()}


# ============================================================
# METRICS: DICE "FILTERED"
# ============================================================
class DiceMeterFiltered:
    """
    - Chỉ xét slice nếu (Pred có FG) hoặc (GT có FG)
    - Với từng class c trên slice: denom=|Pred_c|+|GT_c|
      nếu denom==0 => bỏ qua slice đó cho class c
    - dice_fg: mean class 1..C-1 có count>0
    - dice_all: mean class 0..C-1 có count>0
    """

    def __init__(self, num_classes: int) -> None:
        self.num_classes = int(num_classes)

        self.device: Optional[torch.device] = None
        self.inter: Optional[torch.Tensor] = None
        self.denom: Optional[torch.Tensor] = None
        self.count: Optional[torch.Tensor] = None

        self.slices_used = 0
        self.slices_total = 0

    def _ensure_device(self, device: torch.device) -> None:
        if self.device is None:
            self.device = device
            self.inter = torch.zeros(self.num_classes, dtype=torch.float64, device=device)
            self.denom = torch.zeros(self.num_classes, dtype=torch.float64, device=device)
            self.count = torch.zeros(self.num_classes, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        self._ensure_device(logits.device)
        assert self.inter is not None and self.denom is not None and self.count is not None

        pred = torch.argmax(logits, dim=1)  # (B,H,W)
        B = pred.shape[0]

        gt_has_fg = (target > 0).view(B, -1).any(dim=1)
        pr_has_fg = (pred > 0).view(B, -1).any(dim=1)
        use_slice = gt_has_fg | pr_has_fg

        self.slices_total += int(B)
        if not bool(use_slice.any().item()):
            return

        pred = pred[use_slice]
        target = target[use_slice]
        b2 = int(pred.shape[0])
        self.slices_used += b2

        for c in range(self.num_classes):
            p = (pred == c).reshape(b2, -1)
            t = (target == c).reshape(b2, -1)

            p_sum = p.sum(dim=1).to(torch.float64)
            t_sum = t.sum(dim=1).to(torch.float64)
            denom = p_sum + t_sum

            valid = denom > 0
            if not bool(valid.any().item()):
                continue

            inter = (p & t).sum(dim=1).to(torch.float64)

            self.inter[c] += inter[valid].sum()
            self.denom[c] += denom[valid].sum()
            self.count[c] += valid.to(torch.float64).sum()

    def compute(self) -> Dict[str, Any]:
        if self.device is None:
            dice_pc = torch.zeros(self.num_classes, dtype=torch.float32)
            return {
                "dice_pc": dice_pc,
                "dice_all": 0.0,
                "dice_fg": 0.0,
                "count_pc": torch.zeros(self.num_classes, dtype=torch.float32),
                "slices_used": int(self.slices_used),
                "slices_total": int(self.slices_total),
            }

        assert self.inter is not None and self.denom is not None and self.count is not None

        dice_pc64 = torch.zeros(self.num_classes, dtype=torch.float64, device=self.device)
        valid_cls = self.count > 0
        dice_pc64[valid_cls] = (2.0 * self.inter[valid_cls]) / (self.denom[valid_cls] + 1e-12)

        dice_all = float(dice_pc64[valid_cls].mean().item()) if bool(valid_cls.any().item()) else 0.0

        if self.num_classes > 1:
            fg_valid = valid_cls.clone()
            fg_valid[0] = False
            dice_fg = float(dice_pc64[fg_valid].mean().item()) if bool(fg_valid.any().item()) else 0.0
        else:
            dice_fg = 0.0

        return {
            "dice_pc": dice_pc64.detach().to("cpu", dtype=torch.float32),
            "dice_all": dice_all,
            "dice_fg": dice_fg,
            "count_pc": self.count.detach().to("cpu", dtype=torch.float32),
            "slices_used": int(self.slices_used),
            "slices_total": int(self.slices_total),
        }


@torch.no_grad()
def dice_batch_filtered(logits: torch.Tensor, target: torch.Tensor, num_classes: int) -> Dict[str, Any]:
    meter = DiceMeterFiltered(num_classes)
    meter.update(logits, target)
    return meter.compute()


# ============================================================
# LR SCHEDULER: WARMUP + COSINE (THEO EPOCH)
# ============================================================
def build_warmup_cosine_lambda(total_epochs: int, warmup_epochs: int, lr_base: float, lr_min: float):
    total_epochs = max(1, int(total_epochs))
    warmup_epochs = max(0, int(warmup_epochs))
    lr_base = float(lr_base)
    lr_min = float(lr_min)

    def f(epoch_idx: int) -> float:
        e = int(epoch_idx)

        if warmup_epochs > 0 and e < warmup_epochs:
            lr = lr_min + (e + 1) / warmup_epochs * (lr_base - lr_min)
            return lr / lr_base

        if warmup_epochs >= total_epochs:
            return lr_min / lr_base

        t = (e - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
        cos = 0.5 * (1.0 + math.cos(math.pi * t))
        lr = lr_min + (lr_base - lr_min) * cos
        return lr / lr_base

    return f


# ============================================================
# OVERLAY (WANDB)
# ============================================================
COLOR_MAP = {
    0: (0, 0, 0),
    1: (255, 255, 0),    # LV cavity
    2: (0, 128, 255),    # RV cavity
    3: (0, 255, 0),      # LA cavity
    4: (255, 0, 255),    # RA cavity
    5: (255, 128, 0),    # LV myocardium
    6: (255, 0, 0),      # Ascending aorta
    7: (0, 255, 255),    # Pulmonary artery
}


def _has_foreground(mask_hw: np.ndarray) -> bool:
    return bool(np.any(mask_hw > 0))


def _colorize_mask(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for k, rgb in COLOR_MAP.items():
        m = (mask == k)
        if np.any(m):
            out[m] = np.array(rgb, dtype=np.uint8)
    return out


def _overlay(gray01: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    g = np.clip(gray01 * 255.0, 0, 255).astype(np.uint8)
    base = np.stack([g, g, g], axis=-1).astype(np.float32)
    col = _colorize_mask(mask).astype(np.float32)
    mfg = (mask > 0)
    out = base.copy()
    out[mfg] = (1.0 - alpha) * base[mfg] + alpha * col[mfg]
    return np.clip(out, 0, 255).astype(np.uint8)


# ============================================================
# CHECKPOINT (SAVE/LOAD) + RESUME PATH
# ============================================================
def save_ckpt(
    path: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler._LRScheduler,
    scaler: Optional[torch.amp.GradScaler],
    epoch: int,
    best_val_fg: float,
    bad_count: int,
    global_step: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_val_fg": best_val_fg,
            "bad_count": bad_count,
            "global_step": global_step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
        },
        str(path),
    )


def load_ckpt(
    path: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler._LRScheduler,
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device,
    weights_only: bool = False,
) -> Dict[str, Any]:
    """
    Hỗ trợ 2 dạng:
    A) checkpoint dict: {"epoch","best_val_fg",...,"model": state_dict, ...}
    B) weights-only: state_dict thuần
    """
    obj = torch.load(str(path), map_location=device, weights_only=False)

    is_ckpt_dict = isinstance(obj, dict) and ("model" in obj) and isinstance(obj["model"], dict)

    if weights_only:
        state = obj["model"] if is_ckpt_dict else obj
        model.load_state_dict(state, strict=True)
        return {"epoch": 0, "best_val_fg": -1.0, "bad_count": 0, "global_step": 0}

    if not is_ckpt_dict:
        raise RuntimeError(
            f"File {path} có vẻ là weights-only. Không thể resume FULL. "
            f"Hãy dùng weights_only=True hoặc dùng đúng last.pt/best.pt dạng checkpoint dict."
        )

    ckpt = obj
    model.load_state_dict(ckpt["model"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler", None) is not None:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt


def pick_resume_checkpoint(exp_dir: Path) -> Optional[Path]:
    resume_str = str(CFG.get("RESUME_PATH", "")).strip()
    if resume_str != "":
        p = Path(resume_str)
        if p.exists() and p.is_file():
            return p
        print(f"[CẢNH BÁO] RESUME_PATH không tồn tại: {p}. Bỏ qua resume.")

    if bool(CFG.get("AUTO_RESUME", False)):
        p2 = exp_dir / "last.pt"
        if p2.exists() and p2.is_file():
            return p2

    return None


# ============================================================
# WANDB LOG HELPERS
# ============================================================
def wandb_log_step(prefix: str, losses: Dict[str, torch.Tensor], dice_info: Dict[str, Any], lr_value: float, step: int, num_classes: int) -> None:
    dpc = dice_info["dice_pc"]
    log: Dict[str, Any] = {
        f"{prefix}/total_loss_step": float(losses["total"].item()),
        f"{prefix}/ce_loss_step": float(losses["ce"].item()),
        f"{prefix}/dice_loss_step": float(losses["dice"].item()),
        f"{prefix}/dice_all_step": float(dice_info["dice_all"]),
        f"{prefix}/dice_fg_step": float(dice_info["dice_fg"]),
        f"{prefix}/slices_used_step": int(dice_info["slices_used"]),
        f"{prefix}/slices_total_step": int(dice_info["slices_total"]),
        "lr": float(lr_value),
    }
    for c in range(num_classes):
        log[f"{prefix}/dice_c{c}_step"] = float(dpc[c].item())
    wandb.log(log, step=step)


def wandb_log_epoch(prefix: str, out: Dict[str, Any], step: int, num_classes: int) -> None:
    log: Dict[str, Any] = {
        f"{prefix}/total_loss_epoch": float(out["total_loss"]),
        f"{prefix}/ce_loss_epoch": float(out["ce_loss"]),
        f"{prefix}/dice_loss_epoch": float(out["dice_loss"]),
        f"{prefix}/dice_all_epoch": float(out["dice_all"]),
        f"{prefix}/dice_fg_epoch": float(out["dice_fg"]),
        f"{prefix}/slices_used_epoch": int(out.get("slices_used", 0)),
        f"{prefix}/slices_total_epoch": int(out.get("slices_total", 0)),
    }
    for c in range(num_classes):
        log[f"{prefix}/dice_c{c}_epoch"] = float(out[f"dice_c{c}"])
    wandb.log(log, step=step)


# ============================================================
# TRAIN / EVAL
# ============================================================
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    criterion: DiceCELoss,
    device: torch.device,
    num_classes: int,
    epoch: int,
    global_step: int,
    use_wandb: bool,
) -> Tuple[Dict[str, float], int]:
    model.train()

    m_total = AverageMeter()
    m_ce = AverageMeter()
    m_dice = AverageMeter()

    meter = DiceMeterFiltered(num_classes)

    pbar = tqdm(loader, desc=f"[Train] Epoch {epoch}", leave=False)
    t0 = time.time()

    for batch in pbar:
        # Bắt buộc phải có mask trong oracle training
        if "mask" not in batch:
            raise KeyError(
                "Batch không có key 'mask'. "
                "Bạn đang dùng dataset unlabeled (with_label=False). "
                "Oracle supervised yêu cầu with_label=True."
            )

        img = batch["image"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True).long()

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", enabled=(scaler is not None)):
            logits = model(img)
            losses = criterion(logits, mask)
            loss_total = losses["total"]

        if scaler is None:
            loss_total.backward()
            optimizer.step()
        else:
            scaler.scale(loss_total).backward()
            scaler.step(optimizer)
            scaler.update()

        bs = img.size(0)
        m_total.update(float(losses["total"].item()), bs)
        m_ce.update(float(losses["ce"].item()), bs)
        m_dice.update(float(losses["dice"].item()), bs)

        meter.update(logits.detach(), mask)

        lr_now = float(optimizer.param_groups[0]["lr"])
        dice_info_step = dice_batch_filtered(logits.detach(), mask, num_classes)
        if use_wandb:
            wandb_log_step("train", losses, dice_info_step, lr_now, global_step, num_classes)

        df = float(dice_info_step["dice_fg"])
        global_step += 1

        pbar.set_postfix({"loss": f"{m_total.avg:.3f}", "dice_fg": f"{df:.3f}", "lr": f"{lr_now:.2e}"})

    m = meter.compute()
    dpc = m["dice_pc"]

    out: Dict[str, float] = {
        "total_loss": m_total.avg,
        "ce_loss": m_ce.avg,
        "dice_loss": m_dice.avg,
        "dice_all": float(m["dice_all"]),
        "dice_fg": float(m["dice_fg"]),
        "slices_used": float(m["slices_used"]),
        "slices_total": float(m["slices_total"]),
        "time_sec": time.time() - t0,
    }
    for c in range(num_classes):
        out[f"dice_c{c}"] = float(dpc[c].item())
    return out, global_step


# ============================================================
# (BỔ SUNG) TRAIN MIXED: MRI ORACLE + CT SOURCE
# ============================================================
def train_one_epoch_mixed_ct_mri(
    model: nn.Module,
    mri_loader: DataLoader,
    ct_loader: DataLoader,
    optimizer: optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    criterion: DiceCELoss,
    device: torch.device,
    num_classes: int,
    epoch: int,
    global_step: int,
    use_wandb: bool,
    w_mri: float = 1.0,
    w_ct: float = 1.0,
    use_max_steps: bool = True,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], int]:
    """
    Train 1 epoch với 2 loader (MRI + CT).
    - Vẫn supervised (cả hai đều with_label=True).
    - loss_total = w_mri*loss_mri + w_ct*loss_ct
    - Log:
        + train_mri/*: theo batch MRI
        + train_ct/* : theo batch CT
        + train/*    : tổng (weighted)
    Trả về: (out_total, out_mri, out_ct, global_step)
    """
    model.train()

    # meters tổng
    m_total = AverageMeter()
    m_total_ce = AverageMeter()
    m_total_dice = AverageMeter()
    meter_total = DiceMeterFiltered(num_classes)

    # meters MRI
    m_mri = AverageMeter()
    m_mri_ce = AverageMeter()
    m_mri_dice = AverageMeter()
    meter_mri = DiceMeterFiltered(num_classes)

    # meters CT
    m_ct = AverageMeter()
    m_ct_ce = AverageMeter()
    m_ct_dice = AverageMeter()
    meter_ct = DiceMeterFiltered(num_classes)

    t0 = time.time()

    # iterator
    if use_max_steps:
        steps = max(len(mri_loader), len(ct_loader))
        it_mri = infinite_loader(mri_loader)
        it_ct = infinite_loader(ct_loader)
    else:
        steps = min(len(mri_loader), len(ct_loader))
        it_mri = iter(mri_loader)
        it_ct = iter(ct_loader)

    pbar = tqdm(range(steps), desc=f"[Train MIX] Epoch {epoch}", leave=False)

    for _ in pbar:
        b_mri = next(it_mri)
        b_ct = next(it_ct)

        # --- MRI batch ---
        if "mask" not in b_mri:
            raise KeyError("MRI batch không có 'mask' (with_label=True).")
        img_mri = b_mri["image"].to(device, non_blocking=True)
        mask_mri = b_mri["mask"].to(device, non_blocking=True).long()

        # --- CT batch ---
        if "mask" not in b_ct:
            raise KeyError("CT batch không có 'mask' (with_label=True).")
        img_ct = b_ct["image"].to(device, non_blocking=True)
        mask_ct = b_ct["mask"].to(device, non_blocking=True).long()

        optimizer.zero_grad(set_to_none=True)

        # forward 2 domain trong cùng 1 step
        with torch.amp.autocast(device_type="cuda", enabled=(scaler is not None)):
            logits_mri = model(img_mri)
            losses_mri = criterion(logits_mri, mask_mri)

            logits_ct = model(img_ct)
            losses_ct = criterion(logits_ct, mask_ct)

            loss_total = (w_mri * losses_mri["total"]) + (w_ct * losses_ct["total"])

        if scaler is None:
            loss_total.backward()
            optimizer.step()
        else:
            scaler.scale(loss_total).backward()
            scaler.step(optimizer)
            scaler.update()

        lr_now = float(optimizer.param_groups[0]["lr"])

        # ===== meters MRI =====
        bs_mri = int(img_mri.size(0))
        m_mri.update(float(losses_mri["total"].item()), bs_mri)
        m_mri_ce.update(float(losses_mri["ce"].item()), bs_mri)
        m_mri_dice.update(float(losses_mri["dice"].item()), bs_mri)
        meter_mri.update(logits_mri.detach(), mask_mri)

        # ===== meters CT =====
        bs_ct = int(img_ct.size(0))
        m_ct.update(float(losses_ct["total"].item()), bs_ct)
        m_ct_ce.update(float(losses_ct["ce"].item()), bs_ct)
        m_ct_dice.update(float(losses_ct["dice"].item()), bs_ct)
        meter_ct.update(logits_ct.detach(), mask_ct)

        # ===== meters TOTAL (weighted loss, metrics tính gộp theo slice) =====
        # Loss tổng: dùng loss_total (đã weighted) để ghi nhận “tối ưu đang học cái gì”
        m_total.update(float(loss_total.item()), 1)
        # CE/Dice tổng: để dễ nhìn, ta log theo weighted trung bình của 2 loss thành phần
        m_total_ce.update(float((w_mri * losses_mri["ce"] + w_ct * losses_ct["ce"]).item()), 1)
        m_total_dice.update(float((w_mri * losses_mri["dice"] + w_ct * losses_ct["dice"]).item()), 1)
        meter_total.update(logits_mri.detach(), mask_mri)
        meter_total.update(logits_ct.detach(), mask_ct)

        # ===== step logs =====
        if use_wandb:
            # log từng domain
            dice_mri_step = dice_batch_filtered(logits_mri.detach(), mask_mri, num_classes)
            wandb_log_step("train_mri", losses_mri, dice_mri_step, lr_now, global_step, num_classes)

            dice_ct_step = dice_batch_filtered(logits_ct.detach(), mask_ct, num_classes)
            wandb_log_step("train_ct", losses_ct, dice_ct_step, lr_now, global_step, num_classes)

            # log tổng: “loss_total” (weighted) + metrics tổng (gộp 2 batch)
            # tạo pseudo-loss dict cho helper
            losses_total_dict = {
                "total": loss_total.detach(),
                "ce": (w_mri * losses_mri["ce"] + w_ct * losses_ct["ce"]).detach(),
                "dice": (w_mri * losses_mri["dice"] + w_ct * losses_ct["dice"]).detach(),
                "dice_pc_soft": losses_mri["dice_pc_soft"],  # không dùng trong log helper
            }
            # metrics tổng: gộp theo meter_total dạng batch là không tiện,
            # ta dùng “dice_batch_filtered” trên concat là tốn bộ nhớ,
            # nên ở step ta xấp xỉ: trung bình dice_fg/dice_all của 2 batch.
            # (epoch vẫn compute chuẩn bằng meter_total)
            dice_total_step = {
                "dice_pc": (dice_mri_step["dice_pc"] + dice_ct_step["dice_pc"]) / 2.0,
                "dice_all": float((dice_mri_step["dice_all"] + dice_ct_step["dice_all"]) / 2.0),
                "dice_fg": float((dice_mri_step["dice_fg"] + dice_ct_step["dice_fg"]) / 2.0),
                "count_pc": (dice_mri_step["count_pc"] + dice_ct_step["count_pc"]) / 2.0,
                "slices_used": int(dice_mri_step["slices_used"]) + int(dice_ct_step["slices_used"]),
                "slices_total": int(dice_mri_step["slices_total"]) + int(dice_ct_step["slices_total"]),
            }
            wandb_log_step("train", losses_total_dict, dice_total_step, lr_now, global_step, num_classes)

        # progress
        df_mri = float(dice_batch_filtered(logits_mri.detach(), mask_mri, num_classes)["dice_fg"])
        df_ct = float(dice_batch_filtered(logits_ct.detach(), mask_ct, num_classes)["dice_fg"])
        pbar.set_postfix({
            "loss": f"{m_total.avg:.3f}",
            "mri_df": f"{df_mri:.3f}",
            "ct_df": f"{df_ct:.3f}",
            "lr": f"{lr_now:.2e}",
        })

        global_step += 1

    # ===== epoch compute =====
    mT = meter_total.compute()
    dpcT = mT["dice_pc"]
    out_total: Dict[str, float] = {
        "total_loss": m_total.avg,
        "ce_loss": m_total_ce.avg,
        "dice_loss": m_total_dice.avg,
        "dice_all": float(mT["dice_all"]),
        "dice_fg": float(mT["dice_fg"]),
        "slices_used": float(mT["slices_used"]),
        "slices_total": float(mT["slices_total"]),
        "time_sec": time.time() - t0,
    }
    for c in range(num_classes):
        out_total[f"dice_c{c}"] = float(dpcT[c].item())

    mM = meter_mri.compute()
    dpcM = mM["dice_pc"]
    out_mri: Dict[str, float] = {
        "total_loss": m_mri.avg,
        "ce_loss": m_mri_ce.avg,
        "dice_loss": m_mri_dice.avg,
        "dice_all": float(mM["dice_all"]),
        "dice_fg": float(mM["dice_fg"]),
        "slices_used": float(mM["slices_used"]),
        "slices_total": float(mM["slices_total"]),
        "time_sec": time.time() - t0,
    }
    for c in range(num_classes):
        out_mri[f"dice_c{c}"] = float(dpcM[c].item())

    mC = meter_ct.compute()
    dpcC = mC["dice_pc"]
    out_ct: Dict[str, float] = {
        "total_loss": m_ct.avg,
        "ce_loss": m_ct_ce.avg,
        "dice_loss": m_ct_dice.avg,
        "dice_all": float(mC["dice_all"]),
        "dice_fg": float(mC["dice_fg"]),
        "slices_used": float(mC["slices_used"]),
        "slices_total": float(mC["slices_total"]),
        "time_sec": time.time() - t0,
    }
    for c in range(num_classes):
        out_ct[f"dice_c{c}"] = float(dpcC[c].item())

    return out_total, out_mri, out_ct, global_step


@torch.no_grad()
def eval_one_epoch_with_step_logging(
    model: nn.Module,
    loader: DataLoader,
    criterion: DiceCELoss,
    device: torch.device,
    num_classes: int,
    epoch: int,
    global_step: int,
    use_wandb: bool,
    prefix: str,
    lr_value: float,
    log_overlay: bool = False,
    overlay_max: int = 100,
    overlay_only_foreground: bool = True,
) -> Dict[str, Any]:
    model.eval()

    m_total = AverageMeter()
    m_ce = AverageMeter()
    m_dice = AverageMeter()

    meter = DiceMeterFiltered(num_classes)

    overlays: List[Any] = []
    collected = 0

    pbar = tqdm(loader, desc=f"[{prefix.upper()}] Epoch {epoch}", leave=False)

    for batch in pbar:
        if "mask" not in batch:
            raise KeyError(f"Loader '{prefix}' không có 'mask'. Hãy kiểm tra dataset với_label=True.")

        img = batch["image"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True).long()

        logits = model(img)
        losses = criterion(logits, mask)

        bs = img.size(0)
        m_total.update(float(losses["total"].item()), bs)
        m_ce.update(float(losses["ce"].item()), bs)
        m_dice.update(float(losses["dice"].item()), bs)

        meter.update(logits, mask)

        dice_info_step = dice_batch_filtered(logits, mask, num_classes)
        if use_wandb:
            wandb_log_step(prefix, losses, dice_info_step, lr_value, global_step, num_classes)

        # overlay
        if use_wandb and log_overlay and collected < overlay_max:
            pred = torch.argmax(logits, dim=1)

            img_np = img.detach().cpu().numpy()[:, 0]
            gt_np = mask.detach().cpu().numpy()
            pr_np = pred.detach().cpu().numpy()

            vol_ids = batch.get("vol_id", ["?"] * bs)
            slices = batch.get("slice", ["?"] * bs)

            for i in range(bs):
                if collected >= overlay_max:
                    break

                if overlay_only_foreground:
                    if (not _has_foreground(gt_np[i])) and (not _has_foreground(pr_np[i])):
                        continue

                ov_gt = _overlay(img_np[i], gt_np[i], alpha=0.45)
                ov_pr = _overlay(img_np[i], pr_np[i], alpha=0.45)
                cat = np.concatenate([ov_gt, ov_pr], axis=1)

                cap = f"{prefix} epoch={epoch} | {vol_ids[i]} | {slices[i]}"
                overlays.append(wandb.Image(cat, caption=cap))
                collected += 1

        df = float(dice_info_step["dice_fg"])
        pbar.set_postfix({"loss": f"{m_total.avg:.3f}", "dice_fg": f"{df:.3f}"})

        global_step += 1

    m = meter.compute()
    dpc = m["dice_pc"]

    out: Dict[str, Any] = {
        "total_loss": m_total.avg,
        "ce_loss": m_ce.avg,
        "dice_loss": m_dice.avg,
        "dice_all": float(m["dice_all"]),
        "dice_fg": float(m["dice_fg"]),
        "slices_used": int(m["slices_used"]),
        "slices_total": int(m["slices_total"]),
        "overlays": overlays,
        "global_step_out": global_step,
        "overlay_count": len(overlays),
    }
    for c in range(num_classes):
        out[f"dice_c{c}"] = float(dpc[c].item())
    return out


# ============================================================
# MAIN
# ============================================================
def main() -> None:
    set_seed(int(CFG["SEED"]))
    device = torch.device(CFG["DEVICE"])

    exp_dir = Path(CFG["SAVE_DIR"]) / CFG["EXP_NAME"]
    exp_dir.mkdir(parents=True, exist_ok=True)

    train_mode = str(CFG["TRAIN_MODE"]).strip().lower()
    if train_mode not in ["train", "finetune"]:
        raise ValueError("CFG['TRAIN_MODE'] chỉ được phép là 'train' hoặc 'finetune'.")

    lr_base = float(CFG["LR_BASE_TRAIN"]) if train_mode == "train" else float(CFG["LR_BASE_FINETUNE"])

    print("========== BASELINE TARGET ORACLE ==========")
    print(f"Chế độ: {train_mode.upper()} | LR base = {lr_base}")
    print(f"Thiết bị: {device}")
    print(f"Split JSON: {CFG['SPLIT_JSON']}")
    print(f"Processed root: {CFG['PROCESSED_ROOT']}")
    print(f"Lưu vào: {exp_dir.resolve()}")
    print(f"Oracle assume unlabeled has label: {bool(CFG['ORACLE_ASSUME_UNLABELED_HAS_LABEL'])}")
    if train_mode == "train" and str(CFG.get("RESUME_PATH", "")).strip() != "":
        print(f"RESUME_PATH: {CFG['RESUME_PATH']}")
    if train_mode == "finetune":
        print(f"Checkpoint fine-tune: {CFG['FINETUNE_CKPT']}")
        print(f"Kiểu load: {CFG['FINETUNE_LOAD']} (weights hoặc full)")
    # (BỔ SUNG) thông tin train kèm CT
    print(f"USE_CT_SOURCE: {bool(CFG['USE_CT_SOURCE'])}")
    if bool(CFG["USE_CT_SOURCE"]):
        print(f"  MRI_LOSS_WEIGHT={float(CFG['MRI_LOSS_WEIGHT'])} | CT_LOSS_WEIGHT={float(CFG['CT_LOSS_WEIGHT'])}")
        print(f"  CT_BATCH_SIZE={int(CFG['CT_BATCH_SIZE'])} | MIX_TRAIN_USE_MAX_STEPS={bool(CFG['MIX_TRAIN_USE_MAX_STEPS'])}")
    print("------------------------------------------")

    # ============================
    # Đọc split và tạo dataset MRI (+ CT nếu bật)
    # ============================
    split = _load_json(Path(CFG["SPLIT_JSON"]))
    mri_labeled_ids = list(split["MRI"]["labeled"])
    mri_unlabeled_ids = list(split["MRI"]["unlabeled"])
    mri_test_ids = list(split["MRI"]["test"])

    # (BỔ SUNG) CT ids
    ct_train_ids = list(split["CT"]["train"]) if "CT" in split and "train" in split["CT"] else []
    ct_val_ids = list(split["CT"]["val"]) if "CT" in split and "val" in split["CT"] else []

    processed_root = Path(CFG["PROCESSED_ROOT"])
    mri_train_aug = build_train_aug(is_mri=True, use_mri_bias_aug=bool(CFG["USE_MRI_BIAS_AUG"]))
    ct_train_aug = build_train_aug(is_mri=False, use_mri_bias_aug=False)  # CT không dùng bias aug
    eval_aug = build_val_aug()

    # Train dataset MRI
    if bool(CFG["ORACLE_ASSUME_UNLABELED_HAS_LABEL"]):
        mri_train_ids = mri_labeled_ids + mri_unlabeled_ids
        print(f"[DATA] Train MRI oracle = labeled({len(mri_labeled_ids)}) + unlabeled({len(mri_unlabeled_ids)}) = {len(mri_train_ids)} cases (with_label=True)")
    else:
        mri_train_ids = mri_labeled_ids
        print(f"[DATA] Train MRI = chỉ mri_labeled ({len(mri_train_ids)} cases) (with_label=True)")

    # Dataset with_label=True để đảm bảo có mask
    ds_train = MMWHS2DDataset(processed_root, "MRI", mri_train_ids, with_label=True, augment=mri_train_aug)
    train_loader = DataLoader(
        ds_train,
        batch_size=int(CFG["BATCH_SIZE"]),
        shuffle=True,
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        drop_last=True,
    )

    # (BỔ SUNG) CT train loader nếu bật
    ct_train_loader: Optional[DataLoader] = None
    if bool(CFG["USE_CT_SOURCE"]):
        if len(ct_train_ids) == 0:
            raise RuntimeError("CFG['USE_CT_SOURCE']=True nhưng split không có CT/train hoặc rỗng.")
        print(f"[DATA] Train CT source = {len(ct_train_ids)} cases (with_label=True)")
        if len(ct_val_ids) > 0:
            print(f"[DATA] CT val (không dùng để early stop ở đây): {len(ct_val_ids)} cases")

        ds_ct_train = MMWHS2DDataset(processed_root, "CT", ct_train_ids, with_label=True, augment=ct_train_aug)
        ct_train_loader = DataLoader(
            ds_ct_train,
            batch_size=int(CFG.get("CT_BATCH_SIZE", CFG["BATCH_SIZE"])),
            shuffle=True,
            num_workers=int(CFG["NUM_WORKERS"]),
            pin_memory=bool(CFG["PIN_MEMORY"]),
            drop_last=True,
        )

    # Val/Test: mri_test (có label)
    ds_test = MMWHS2DDataset(processed_root, "MRI", mri_test_ids, with_label=True, augment=eval_aug)
    val_loader = DataLoader(
        ds_test,
        batch_size=int(CFG["BATCH_SIZE"]),
        shuffle=False,
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        drop_last=False,
    )
    test_loader = val_loader

    # ============================
    # Model / Optim / Sched / Loss
    # ============================
    model = UnetV2(n_channels=int(CFG["N_CHANNELS"]), n_classes=int(CFG["N_CLASSES"])).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr_base,
        weight_decay=float(CFG["WEIGHT_DECAY"]),
    )

    lr_lambda = build_warmup_cosine_lambda(
        total_epochs=int(CFG["EPOCHS"]),
        warmup_epochs=int(CFG["WARMUP_EPOCHS"]),
        lr_base=lr_base,
        lr_min=float(CFG["LR_MIN"]),
    )
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    criterion = DiceCELoss(
        num_classes=int(CFG["N_CLASSES"]),
        w_ce=float(CFG["W_CE"]),
        w_dice=float(CFG["W_DICE"]),
        dice_exclude_bg=bool(CFG["DICE_EXCLUDE_BG"]),
    )

    use_amp = bool(CFG["AMP"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    # ============================
    # wandb
    # ============================
    use_wandb = bool(CFG["W_USE"]) and _HAS_WANDB
    if use_wandb:
        wandb.init(project=str(CFG["W_PROJECT"]), name=str(CFG["EXP_NAME"]), config=CFG)

    # ============================
    # RESUME / FINETUNE
    # ============================
    start_epoch = 1
    best_val_fg = -1.0
    bad_count = 0
    global_step = 0

    if train_mode == "finetune":
        ckpt_str = str(CFG.get("FINETUNE_CKPT", "")).strip()
        if ckpt_str != "":
            ckpt_path = Path(ckpt_str)
            if ckpt_path.exists() and ckpt_path.is_file():
                print(f"[FINETUNE] Load checkpoint: {ckpt_path}")
                load_kind = str(CFG["FINETUNE_LOAD"]).strip().lower()
                if load_kind not in ["weights", "full"]:
                    raise ValueError("CFG['FINETUNE_LOAD'] chỉ được phép là 'weights' hoặc 'full'.")

                if load_kind == "weights":
                    _ = load_ckpt(ckpt_path, model, optimizer, scheduler, scaler, device, weights_only=True)
                    print("[FINETUNE] Đã load weight model. Optimizer/scheduler bắt đầu mới (đúng cho finetune).")
                else:
                    ckpt = load_ckpt(ckpt_path, model, optimizer, scheduler, scaler, device, weights_only=False)
                    start_epoch = int(ckpt.get("epoch", 0)) + 1
                    best_val_fg = float(ckpt.get("best_val_fg", -1.0))
                    bad_count = int(ckpt.get("bad_count", 0))
                    global_step = int(ckpt.get("global_step", 0))
                    print(f"[FINETUNE] Resume full state: epoch={start_epoch} | best_val_fg={best_val_fg:.4f} | step={global_step}")
            else:
                print(f"[CẢNH BÁO] Không tìm thấy checkpoint fine-tune: {ckpt_path} => fine-tune từ random.")
        else:
            print("[CẢNH BÁO] FINETUNE_CKPT rỗng => fine-tune từ random.")

    else:
        resume_ckpt = pick_resume_checkpoint(exp_dir)
        if resume_ckpt is not None:
            print(f"[RESUME] Sử dụng checkpoint: {resume_ckpt}")
            if bool(CFG["LOAD_WEIGHTS_ONLY"]):
                _ = load_ckpt(resume_ckpt, model, optimizer, scheduler, scaler, device, weights_only=True)
                print("[RESUME] LOAD_WEIGHTS_ONLY=True => chỉ load weight model, train lại từ epoch=1.")
            else:
                ckpt = load_ckpt(resume_ckpt, model, optimizer, scheduler, scaler, device, weights_only=False)
                start_epoch = int(ckpt.get("epoch", 0)) + 1
                best_val_fg = float(ckpt.get("best_val_fg", -1.0))
                bad_count = int(ckpt.get("bad_count", 0))
                global_step = int(ckpt.get("global_step", 0))
                print(f"[RESUME] epoch={start_epoch} | best_val_fg={best_val_fg:.4f} | bad_count={bad_count} | step={global_step}")
        else:
            print("[RESUME] Không resume, train từ đầu.")

    # ============================
    # TRAIN LOOP
    # ============================
    patience = int(CFG["EARLYSTOP_PATIENCE"])
    best_epoch = -1

    for epoch in range(start_epoch, int(CFG["EPOCHS"]) + 1):
        print(f"\n===== Epoch {epoch}/{CFG['EPOCHS']} =====")
        print(f"LR hiện tại: {optimizer.param_groups[0]['lr']:.6g}")

        # ============================
        # TRAIN
        # ============================
        if bool(CFG["USE_CT_SOURCE"]):
            assert ct_train_loader is not None
            train_out, train_mri_out, train_ct_out, global_step = train_one_epoch_mixed_ct_mri(
                model=model,
                mri_loader=train_loader,
                ct_loader=ct_train_loader,
                optimizer=optimizer,
                scaler=scaler,
                criterion=criterion,
                device=device,
                num_classes=int(CFG["N_CLASSES"]),
                epoch=epoch,
                global_step=global_step,
                use_wandb=use_wandb,
                w_mri=float(CFG["MRI_LOSS_WEIGHT"]),
                w_ct=float(CFG["CT_LOSS_WEIGHT"]),
                use_max_steps=bool(CFG["MIX_TRAIN_USE_MAX_STEPS"]),
            )
            if use_wandb:
                # giữ log baseline train/*
                wandb_log_epoch("train", train_out, global_step, int(CFG["N_CLASSES"]))
                # (BỔ SUNG) log thêm theo domain
                wandb_log_epoch("train_mri", train_mri_out, global_step, int(CFG["N_CLASSES"]))
                wandb_log_epoch("train_ct", train_ct_out, global_step, int(CFG["N_CLASSES"]))
        else:
            train_out, global_step = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                criterion=criterion,
                device=device,
                num_classes=int(CFG["N_CLASSES"]),
                epoch=epoch,
                global_step=global_step,
                use_wandb=use_wandb,
            )
            if use_wandb:
                wandb_log_epoch("train", train_out, global_step, int(CFG["N_CLASSES"]))

        # ============================
        # VAL (mri_test)
        # ============================
        lr_now = float(optimizer.param_groups[0]["lr"])
        val_out = eval_one_epoch_with_step_logging(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=int(CFG["N_CLASSES"]),
            epoch=epoch,
            global_step=global_step,
            use_wandb=use_wandb,
            prefix="val",
            lr_value=lr_now,
            log_overlay=bool(CFG["LOG_VAL_OVERLAYS"]),
            overlay_max=int(CFG["W_LOG_OVERLAY_MAX"]),
            overlay_only_foreground=bool(CFG["OVERLAY_ONLY_FOREGROUND"]),
        )
        global_step = int(val_out.pop("global_step_out"))
        if use_wandb:
            wandb_log_epoch("val", val_out, global_step, int(CFG["N_CLASSES"]))
            if len(val_out["overlays"]) > 0:
                wandb.log({"val/overlays": val_out["overlays"]}, step=global_step)
            wandb.log({"val/overlay_count_epoch": int(val_out.get("overlay_count", 0))}, step=global_step)

        # ============================
        # TEST (mri_test) nếu bật
        # ============================
        test_out: Optional[Dict[str, Any]] = None
        if bool(CFG["EVAL_TEST"]):
            test_out = eval_one_epoch_with_step_logging(
                model=model,
                loader=test_loader,
                criterion=criterion,
                device=device,
                num_classes=int(CFG["N_CLASSES"]),
                epoch=epoch,
                global_step=global_step,
                use_wandb=use_wandb,
                prefix="test",
                lr_value=lr_now,
                log_overlay=bool(CFG["LOG_TEST_OVERLAYS"]),
                overlay_max=int(CFG["W_LOG_OVERLAY_MAX"]),
                overlay_only_foreground=bool(CFG["OVERLAY_ONLY_FOREGROUND"]),
            )
            global_step = int(test_out.pop("global_step_out"))
            if use_wandb:
                wandb_log_epoch("test", test_out, global_step, int(CFG["N_CLASSES"]))
                if len(test_out["overlays"]) > 0:
                    wandb.log({"test/overlays": test_out["overlays"]}, step=global_step)
                wandb.log({"test/overlay_count_epoch": int(test_out.get("overlay_count", 0))}, step=global_step)

        scheduler.step()

        # ============================
        # PRINT
        # ============================
        if bool(CFG["USE_CT_SOURCE"]):
            # train_out là tổng; vẫn in như baseline + in thêm domain
            print(
                f"[Train(Total)] loss={train_out['total_loss']:.4f} | dice_fg={train_out['dice_fg']:.4f} | dice_all={train_out['dice_all']:.4f} "
                f"| slices_used={int(train_out['slices_used'])}/{int(train_out['slices_total'])}"
            )
            print(
                f"[Train(MRI)]   loss={train_mri_out['total_loss']:.4f} | dice_fg={train_mri_out['dice_fg']:.4f} | dice_all={train_mri_out['dice_all']:.4f} "
                f"| slices_used={int(train_mri_out['slices_used'])}/{int(train_mri_out['slices_total'])}"
            )
            print(
                f"[Train(CT)]    loss={train_ct_out['total_loss']:.4f} | dice_fg={train_ct_out['dice_fg']:.4f} | dice_all={train_ct_out['dice_all']:.4f} "
                f"| slices_used={int(train_ct_out['slices_used'])}/{int(train_ct_out['slices_total'])}"
            )
        else:
            print(
                f"[Train] loss={train_out['total_loss']:.4f} | dice_fg={train_out['dice_fg']:.4f} | dice_all={train_out['dice_all']:.4f} "
                f"| slices_used={int(train_out['slices_used'])}/{int(train_out['slices_total'])}"
            )

        print(
            f"[Val]   loss={val_out['total_loss']:.4f} | dice_fg={val_out['dice_fg']:.4f} | dice_all={val_out['dice_all']:.4f} "
            f"| slices_used={int(val_out['slices_used'])}/{int(val_out['slices_total'])}"
        )
        if test_out is not None:
            print(
                f"[Test]  loss={test_out['total_loss']:.4f} | dice_fg={test_out['dice_fg']:.4f} | dice_all={test_out['dice_all']:.4f} "
                f"| slices_used={int(test_out['slices_used'])}/{int(test_out['slices_total'])}"
            )

        # ============================
        # SAVE LAST
        # ============================
        save_ckpt(
            path=exp_dir / "last.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            best_val_fg=best_val_fg,
            bad_count=bad_count,
            global_step=global_step,
        )

        # ============================
        # BEST + EARLY STOP (theo val dice_fg như cũ)
        # ============================
        score = float(val_out["dice_fg"])
        if score > best_val_fg + 1e-6:
            best_val_fg = score
            best_epoch = epoch
            bad_count = 0
            save_ckpt(
                path=exp_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_val_fg=best_val_fg,
                bad_count=bad_count,
                global_step=global_step,
            )
            print(f"[BEST] best dice_val_fg={best_val_fg:.4f} tại epoch {best_epoch}")
        else:
            bad_count += 1
            print(f"[EarlyStop] không cải thiện ({bad_count}/{patience}) | best={best_val_fg:.4f} @ epoch {best_epoch}")

        if bad_count >= patience:
            print(f"\n[DỪNG SỚM] Không cải thiện dice_val_fg trong {patience} epochs. Dừng tại epoch {epoch}.")
            break

    print("\n========== HOÀN TẤT ==========")
    print(f"Best dice_val_fg = {best_val_fg:.4f} tại epoch {best_epoch}")
    print(f"Best checkpoint: {exp_dir.resolve() / 'best.pt'}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()