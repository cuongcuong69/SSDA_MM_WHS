# ssda_mean_teacher/train_ssda_mean_teacher.py
# -*- coding: utf-8 -*-

"""
SSDA Mean Teacher cho MM-WHS (CT -> MRI)

Kiến trúc:
- Student U-Net: cập nhật bằng gradient
- Teacher U-Net: EMA weights từ student

Loss:
- L_sup_source  (CT labeled, CrossEntropy + Dice)
- L_sup_target  (MRI labeled, CrossEntropy + Dice)
- L_unsup       (MRI unlabeled, pseudo-label với confidence filter, hoặc MSE consistency)

Schedule:
- warm-up WARMUP_EPOCHS epoch: chỉ supervised (lambda_unsup = 0)
- ramp-up lambda_unsup sau warm-up (sigmoid ramp)

Pseudo-label confidence filter:
- threshold tau (mặc định 0.80), log "%pixel được dùng", entropy, confidence
- AUTO_ADJUST_TAU: tự giảm tau nếu pixel_used_ratio < TAU_FLOOR

Resume / finetune linh hoạt (giống hệt code cũ).
Chạy: python ssda_mean_teacher/train_ssda_mean_teacher.py
"""

from __future__ import annotations

import sys
import time
import math
import random
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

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
from data.dataloader_2D import make_mmwhs_loaders_from_split_json


# ============================================================
# CONFIG
# ============================================================
CFG: Dict[str, Any] = {
    "EXP_NAME": "ssda_mean_teacher",
    "SEED": 0,

    "SPLIT_JSON": str(ROOT / "splits_seed0.json"),
    "PROCESSED_ROOT": str(ROOT / "data" / "processed"),

    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "AMP": True,

    "N_CHANNELS": 1,
    "N_CLASSES": 5,  # 0..4

    "BATCH_SIZE": 8,
    "NUM_WORKERS": 0,
    "PIN_MEMORY": True,

    "EPOCHS": 50,
    "WARMUP_EPOCHS": 5,          # chỉ supervised trong warm-up
    "LR_BASE": 3e-4,
    "LR_MIN": 1e-6,
    "WEIGHT_DECAY": 1e-4,

    # Loss weights
    "W_CE": 1.0,
    "W_DICE": 1.0,
    "DICE_EXCLUDE_BG": True,

    # Mean Teacher EMA
    "EMA_DECAY": 0.99,             # alpha ban đầu
    "EMA_DECAY_MAX": 0.999,        # tăng dần theo epoch
    "EMA_RAMPUP_EPOCHS": 15,       # số epoch để EMA_DECAY -> EMA_DECAY_MAX

    # Unsupervised loss
    "LAMBDA_UNSUP_MAX": 1.0,       # max weight cho L_unsup
    "UNSUP_RAMPUP_EPOCHS": 15,     # số epoch ramp-up sau warmup
    "UNSUP_LOSS_TYPE": "pseudo",   # "pseudo" hoặc "mse"

    # Pseudo-label confidence filter
    "TAU": 0.80,
    "TAU_MIN": 0.70,
    "AUTO_ADJUST_TAU": False,
    "TAU_FLOOR": 0.10,

    "EARLYSTOP_PATIENCE": 10,

    "EVAL_TEST": False,
    "USE_MRI_BIAS_AUG": True,

    # wandb
    "W_USE": True,
    "W_PROJECT": "SSDA_MM_WHS",

    # overlay
    "LOG_VAL_OVERLAYS": True,
    "LOG_TEST_OVERLAYS": True,
    "W_LOG_OVERLAY_MAX": 100,
    "OVERLAY_ONLY_FOREGROUND": True,

    # checkpoint/resume
    "SAVE_DIR": str(ROOT / "experiments" / "ssda_mean_teacher"),
    "AUTO_RESUME": True,
    "RESUME_PATH": "",
    "LOAD_WEIGHTS_ONLY": False,

    # Init student từ source-only checkpoint
    "INIT_FROM_SOURCE": True,
    "SOURCE_CKPT": str(ROOT / "experiments" / "baseline_source_only" / "baseline_source_only" / "best.pt"),
}


# ============================================================
# UTILS
# ============================================================
def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class AverageMeter:
    def __init__(self) -> None: self.reset()
    def reset(self) -> None: self.sum = 0.0; self.count = 0
    def update(self, v: float, n: int = 1) -> None:
        self.sum += float(v) * n; self.count += int(n)
    @property
    def avg(self) -> float: return self.sum / max(1, self.count)


# ============================================================
# EMA Teacher update
# ============================================================
def update_ema_model(student: nn.Module, teacher: nn.Module, alpha: float) -> None:
    with torch.no_grad():
        for t_p, s_p in zip(teacher.parameters(), student.parameters()):
            t_p.data.mul_(alpha).add_(s_p.data * (1.0 - alpha))
        for t_b, s_b in zip(teacher.buffers(), student.buffers()):
            t_b.data.copy_(s_b.data)


def get_ema_decay(epoch: int, cfg: Dict[str, Any]) -> float:
    d0, d1 = float(cfg["EMA_DECAY"]), float(cfg["EMA_DECAY_MAX"])
    t = min(1.0, epoch / max(1, int(cfg["EMA_RAMPUP_EPOCHS"])))
    return d0 + (d1 - d0) * t


def get_lambda_unsup(epoch: int, cfg: Dict[str, Any]) -> float:
    w, r = int(cfg["WARMUP_EPOCHS"]), int(cfg["UNSUP_RAMPUP_EPOCHS"])
    lmax = float(cfg["LAMBDA_UNSUP_MAX"])
    if epoch <= w:
        return 0.0
    t = min(1.0, (epoch - w) / max(1, r))
    return lmax * math.exp(-5.0 * (1.0 - t))


# ============================================================
# LOSS: CE + SOFT DICE
# ============================================================
def soft_dice_loss_multiclass(
    logits: torch.Tensor, target: torch.Tensor, num_classes: int,
    exclude_bg: bool = True, eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    probs = torch.softmax(logits, dim=1)
    t1h = F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = torch.sum(probs * t1h, dim=dims)
    denom = torch.sum(probs + t1h, dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    dice_used = dice[1:] if (exclude_bg and num_classes > 1) else dice
    return 1.0 - dice_used.mean(), dice


class DiceCELoss(nn.Module):
    def __init__(self, num_classes: int, w_ce: float = 1.0, w_dice: float = 1.0, dice_exclude_bg: bool = True) -> None:
        super().__init__()
        self.num_classes = num_classes; self.ce = nn.CrossEntropyLoss()
        self.w_ce = float(w_ce); self.w_dice = float(w_dice); self.dice_exclude_bg = bool(dice_exclude_bg)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        ce = self.ce(logits, target)
        dice_loss, dice_pc_soft = soft_dice_loss_multiclass(logits, target, self.num_classes, self.dice_exclude_bg)
        return {"total": self.w_ce * ce + self.w_dice * dice_loss, "ce": ce,
                "dice": dice_loss, "dice_pc_soft": dice_pc_soft.detach()}


# ============================================================
# UNSUP LOSS
# ============================================================
def pseudo_label_loss(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor,
    num_classes: int, tau: float, exclude_bg: bool = True, eps: float = 1e-6,
) -> Dict[str, Any]:
    with torch.no_grad():
        t_probs = torch.softmax(teacher_logits, dim=1)
        max_prob, pseudo_lbl = t_probs.max(dim=1)
        mask = (max_prob >= tau).float()
        px_used = float(mask.sum().item())
        px_total = float(mask.numel())
        pixel_used_ratio = px_used / max(1.0, px_total)
        mean_conf = float((max_prob * mask).sum().item() / max(1.0, px_used)) if px_used > 0 else 0.0
        t_ent = -(t_probs * (t_probs + 1e-8).log()).sum(dim=1)
        mean_entropy = float(t_ent.mean().item())

    if px_used < 1:
        zero = student_logits.new_zeros(())
        return {"total": zero, "ce": zero, "dice": zero, "pixel_used_ratio": pixel_used_ratio,
                "mean_confidence": mean_conf, "mean_entropy": mean_entropy, "valid": False}

    pseudo_masked = pseudo_lbl.long().clone()
    pseudo_masked[mask == 0] = -1
    ce_loss = nn.CrossEntropyLoss(ignore_index=-1)(student_logits, pseudo_masked)

    probs = torch.softmax(student_logits, dim=1)
    t1h = F.one_hot(pseudo_lbl.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()
    mask_bc = mask.unsqueeze(1).expand_as(probs)
    dims = (0, 2, 3)
    inter = torch.sum(probs * mask_bc * t1h * mask_bc, dim=dims)
    denom = torch.sum((probs + t1h) * mask_bc, dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    dice_used = dice[1:] if (exclude_bg and num_classes > 1) else dice
    dice_loss = 1.0 - dice_used.mean()

    return {"total": ce_loss + dice_loss, "ce": ce_loss, "dice": dice_loss,
            "pixel_used_ratio": pixel_used_ratio, "mean_confidence": mean_conf,
            "mean_entropy": mean_entropy, "valid": True}


def mse_consistency_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> Dict[str, Any]:
    s_probs = torch.softmax(student_logits, dim=1)
    with torch.no_grad():
        t_probs = torch.softmax(teacher_logits, dim=1).detach()
    mse = F.mse_loss(s_probs, t_probs)
    max_prob_t, _ = t_probs.max(dim=1)
    t_ent = -(t_probs * (t_probs + 1e-8).log()).sum(dim=1)
    return {"total": mse, "ce": mse, "dice": mse.new_zeros(()),
            "pixel_used_ratio": 1.0, "mean_confidence": float(max_prob_t.mean().item()),
            "mean_entropy": float(t_ent.mean().item()), "valid": True}


# ============================================================
# METRICS: DICE "FILTERED"
# ============================================================
class DiceMeterFiltered:
    def __init__(self, num_classes: int) -> None:
        self.num_classes = int(num_classes)
        self.device: Optional[torch.device] = None
        self.inter = self.denom = self.count = None
        self.slices_used = self.slices_total = 0

    def _ensure_device(self, device: torch.device) -> None:
        if self.device is None:
            self.device = device
            self.inter = torch.zeros(self.num_classes, dtype=torch.float64, device=device)
            self.denom = torch.zeros(self.num_classes, dtype=torch.float64, device=device)
            self.count = torch.zeros(self.num_classes, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        self._ensure_device(logits.device)
        pred = torch.argmax(logits, dim=1)
        B = pred.shape[0]
        gt_has_fg = (target > 0).view(B, -1).any(dim=1)
        pr_has_fg = (pred > 0).view(B, -1).any(dim=1)
        use_slice = gt_has_fg | pr_has_fg
        self.slices_total += int(B)
        if not bool(use_slice.any().item()):
            return
        pred = pred[use_slice]; target = target[use_slice]
        b2 = int(pred.shape[0]); self.slices_used += b2
        for c in range(self.num_classes):
            p = (pred == c).reshape(b2, -1); t = (target == c).reshape(b2, -1)
            denom = p.sum(dim=1).to(torch.float64) + t.sum(dim=1).to(torch.float64)
            valid = denom > 0
            if not bool(valid.any().item()): continue
            self.inter[c] += (p & t).sum(dim=1).to(torch.float64)[valid].sum()
            self.denom[c] += denom[valid].sum()
            self.count[c] += valid.to(torch.float64).sum()

    def compute(self) -> Dict[str, Any]:
        if self.device is None:
            return {"dice_pc": torch.zeros(self.num_classes, dtype=torch.float32), "dice_all": 0.0, "dice_fg": 0.0,
                    "count_pc": torch.zeros(self.num_classes, dtype=torch.float32),
                    "slices_used": 0, "slices_total": 0}
        dice_pc64 = torch.zeros(self.num_classes, dtype=torch.float64, device=self.device)
        valid_cls = self.count > 0
        dice_pc64[valid_cls] = (2.0 * self.inter[valid_cls]) / (self.denom[valid_cls] + 1e-12)
        dice_all = float(dice_pc64[valid_cls].mean().item()) if bool(valid_cls.any().item()) else 0.0
        fg_valid = valid_cls.clone(); fg_valid[0] = False
        dice_fg = float(dice_pc64[fg_valid].mean().item()) if (self.num_classes > 1 and bool(fg_valid.any().item())) else 0.0
        return {"dice_pc": dice_pc64.detach().to("cpu", dtype=torch.float32), "dice_all": dice_all, "dice_fg": dice_fg,
                "count_pc": self.count.detach().to("cpu", dtype=torch.float32),
                "slices_used": int(self.slices_used), "slices_total": int(self.slices_total)}


@torch.no_grad()
def dice_batch_filtered(logits: torch.Tensor, target: torch.Tensor, num_classes: int) -> Dict[str, Any]:
    m = DiceMeterFiltered(num_classes); m.update(logits, target); return m.compute()


# ============================================================
# LR SCHEDULER
# ============================================================
def build_warmup_cosine_lambda(total_epochs: int, warmup_epochs: int, lr_base: float, lr_min: float):
    total_epochs = max(1, int(total_epochs)); warmup_epochs = max(0, int(warmup_epochs))
    lr_base = float(lr_base); lr_min = float(lr_min)
    def f(e: int) -> float:
        if warmup_epochs > 0 and e < warmup_epochs:
            return (lr_min + (e + 1) / warmup_epochs * (lr_base - lr_min)) / lr_base
        if warmup_epochs >= total_epochs: return lr_min / lr_base
        t = (e - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return (lr_min + (lr_base - lr_min) * 0.5 * (1.0 + math.cos(math.pi * t))) / lr_base
    return f


# ============================================================
# OVERLAY (WANDB)
# ============================================================
COLOR_MAP = {0: (0,0,0), 1: (255,0,0), 2: (0,255,0), 3: (0,128,255), 4: (255,255,0)}

def _has_foreground(mask_hw: np.ndarray) -> bool: return bool(np.any(mask_hw > 0))

def _colorize_mask(mask: np.ndarray) -> np.ndarray:
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for k, rgb in COLOR_MAP.items():
        m = (mask == k)
        if np.any(m): out[m] = np.array(rgb, dtype=np.uint8)
    return out

def _overlay(gray01: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    g = np.clip(gray01 * 255.0, 0, 255).astype(np.uint8)
    base = np.stack([g, g, g], axis=-1).astype(np.float32)
    col = _colorize_mask(mask).astype(np.float32)
    out = base.copy(); mfg = (mask > 0)
    out[mfg] = (1.0 - alpha) * base[mfg] + alpha * col[mfg]
    return np.clip(out, 0, 255).astype(np.uint8)


# ============================================================
# CHECKPOINT
# ============================================================
def save_ckpt(path: Path, student: nn.Module, teacher: nn.Module,
              optimizer, scheduler, scaler, epoch: int, best_val_fg: float,
              bad_count: int, global_step: int, tau: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch, "best_val_fg": best_val_fg, "bad_count": bad_count,
        "global_step": global_step, "tau": tau,
        "model": student.state_dict(), "teacher": teacher.state_dict(),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
    }, str(path))


def load_ckpt(path: Path, student: nn.Module, teacher: nn.Module,
              optimizer, scheduler, scaler, device: torch.device,
              weights_only: bool = False) -> Dict[str, Any]:
    obj = torch.load(str(path), map_location=device, weights_only=False)
    is_ckpt = isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict)

    if weights_only:
        state = obj["model"] if is_ckpt else obj
        student.load_state_dict(state, strict=True)
        teacher.load_state_dict(state, strict=True)
        return {"epoch": 0, "best_val_fg": -1.0, "bad_count": 0, "global_step": 0, "tau": float(CFG["TAU"])}

    if not is_ckpt:
        raise RuntimeError(f"File {path} là weights-only. Hãy dùng weights_only=True.")

    student.load_state_dict(obj["model"], strict=True)
    teacher.load_state_dict(obj.get("teacher", obj["model"]), strict=True)
    optimizer.load_state_dict(obj["optimizer"])
    scheduler.load_state_dict(obj["scheduler"])
    if scaler is not None and obj.get("scaler") is not None:
        scaler.load_state_dict(obj["scaler"])
    return obj


def pick_resume_checkpoint(exp_dir: Path) -> Optional[Path]:
    resume_str = str(CFG.get("RESUME_PATH", "")).strip()
    if resume_str:
        p = Path(resume_str)
        if p.exists() and p.is_file(): return p
        print(f"[CẢNH BÁO] RESUME_PATH không tồn tại: {p}. Sẽ bỏ qua.")
    if bool(CFG.get("AUTO_RESUME", False)):
        p2 = exp_dir / "last.pt"
        if p2.exists() and p2.is_file(): return p2
    return None


# ============================================================
# WANDB LOG HELPERS
# ============================================================
def wandb_log_step_train(losses_src, losses_tgt, lu_dict, dice_src, dice_tgt,
                          lr, lambda_unsup, ema_decay, tau, step, C) -> None:
    lu_total = float(lu_dict["total"].item()) if isinstance(lu_dict["total"], torch.Tensor) else float(lu_dict["total"])
    log = {
        "train/src_total_loss_step": float(losses_src["total"].item()),
        "train/src_ce_loss_step": float(losses_src["ce"].item()),
        "train/src_dice_loss_step": float(losses_src["dice"].item()),
        "train/src_dice_fg_step": float(dice_src["dice_fg"]),
        "train/src_dice_all_step": float(dice_src["dice_all"]),
        "train/src_slices_used_step": int(dice_src["slices_used"]),
        "train/src_slices_total_step": int(dice_src["slices_total"]),
        "train/tgt_total_loss_step": float(losses_tgt["total"].item()),
        "train/tgt_ce_loss_step": float(losses_tgt["ce"].item()),
        "train/tgt_dice_loss_step": float(losses_tgt["dice"].item()),
        "train/tgt_dice_fg_step": float(dice_tgt["dice_fg"]),
        "train/tgt_dice_all_step": float(dice_tgt["dice_all"]),
        "train/tgt_slices_used_step": int(dice_tgt["slices_used"]),
        "train/tgt_slices_total_step": int(dice_tgt["slices_total"]),
        "train/unsup_total_loss_step": lu_total,
        "train/unsup_pixel_used_ratio_step": float(lu_dict["pixel_used_ratio"]),
        "train/unsup_mean_confidence_step": float(lu_dict["mean_confidence"]),
        "train/unsup_mean_entropy_step": float(lu_dict["mean_entropy"]),
        "train/lambda_unsup_step": float(lambda_unsup),
        "train/ema_decay_step": float(ema_decay),
        "train/tau_step": float(tau),
        "lr": float(lr),
    }
    for c in range(C):
        log[f"train/src_dice_c{c}_step"] = float(dice_src["dice_pc"][c].item())
        log[f"train/tgt_dice_c{c}_step"] = float(dice_tgt["dice_pc"][c].item())
    wandb.log(log, step=step)


def wandb_log_step_eval(prefix, losses, dice_info, lr, step, C) -> None:
    log = {
        f"{prefix}/total_loss_step": float(losses["total"].item()),
        f"{prefix}/ce_loss_step": float(losses["ce"].item()),
        f"{prefix}/dice_loss_step": float(losses["dice"].item()),
        f"{prefix}/dice_all_step": float(dice_info["dice_all"]),
        f"{prefix}/dice_fg_step": float(dice_info["dice_fg"]),
        f"{prefix}/slices_used_step": int(dice_info["slices_used"]),
        f"{prefix}/slices_total_step": int(dice_info["slices_total"]),
        "lr": float(lr),
    }
    for c in range(C):
        log[f"{prefix}/dice_c{c}_step"] = float(dice_info["dice_pc"][c].item())
    wandb.log(log, step=step)


def wandb_log_epoch_train(out, epoch_stats, step, C) -> None:
    log = {
        "train/src_total_loss_epoch": float(out["src_total_loss"]),
        "train/src_ce_loss_epoch": float(out["src_ce_loss"]),
        "train/src_dice_loss_epoch": float(out["src_dice_loss"]),
        "train/src_dice_fg_epoch": float(out["src_dice_fg"]),
        "train/src_dice_all_epoch": float(out["src_dice_all"]),
        "train/src_slices_used_epoch": int(out["src_slices_used"]),
        "train/src_slices_total_epoch": int(out["src_slices_total"]),
        "train/tgt_total_loss_epoch": float(out["tgt_total_loss"]),
        "train/tgt_ce_loss_epoch": float(out["tgt_ce_loss"]),
        "train/tgt_dice_loss_epoch": float(out["tgt_dice_loss"]),
        "train/tgt_dice_fg_epoch": float(out["tgt_dice_fg"]),
        "train/tgt_dice_all_epoch": float(out["tgt_dice_all"]),
        "train/tgt_slices_used_epoch": int(out["tgt_slices_used"]),
        "train/tgt_slices_total_epoch": int(out["tgt_slices_total"]),
        "train/unsup_loss_epoch": float(out["unsup_loss"]),
        "train/unsup_pixel_used_ratio_epoch": float(out["pixel_used_ratio"]),
        "train/unsup_mean_confidence_epoch": float(out["mean_confidence"]),
        "train/unsup_mean_entropy_epoch": float(out["mean_entropy"]),
        "train/unsup_valid_batches_epoch": int(out["unsup_valid_batches"]),
        "train/total_loss_epoch": float(out["total_loss"]),
        "train/lambda_unsup_epoch": float(epoch_stats.get("lambda_unsup", 0.0)),
        "train/ema_decay_epoch": float(epoch_stats.get("ema_decay", 0.0)),
        "train/tau_epoch": float(epoch_stats.get("tau", 0.80)),
    }
    for c in range(C):
        log[f"train/src_dice_c{c}_epoch"] = float(out.get(f"src_dice_c{c}", 0.0))
        log[f"train/tgt_dice_c{c}_epoch"] = float(out.get(f"tgt_dice_c{c}", 0.0))
    wandb.log(log, step=step)


def wandb_log_epoch(prefix, out, step, C) -> None:
    log = {
        f"{prefix}/total_loss_epoch": float(out["total_loss"]),
        f"{prefix}/ce_loss_epoch": float(out["ce_loss"]),
        f"{prefix}/dice_loss_epoch": float(out["dice_loss"]),
        f"{prefix}/dice_all_epoch": float(out["dice_all"]),
        f"{prefix}/dice_fg_epoch": float(out["dice_fg"]),
        f"{prefix}/slices_used_epoch": int(out.get("slices_used", 0)),
        f"{prefix}/slices_total_epoch": int(out.get("slices_total", 0)),
    }
    for c in range(C):
        log[f"{prefix}/dice_c{c}_epoch"] = float(out[f"dice_c{c}"])
    wandb.log(log, step=step)


# ============================================================
# TRAIN ONE EPOCH (Mean Teacher)
# ============================================================
def train_one_epoch(
    student: nn.Module, teacher: nn.Module,
    loader_ct: DataLoader, loader_mri_labeled: DataLoader, loader_mri_unlabeled: DataLoader,
    optimizer, scaler, criterion: DiceCELoss, device: torch.device,
    num_classes: int, epoch: int, global_step: int, use_wandb: bool,
    lambda_unsup: float, ema_decay: float, tau: float, cfg: Dict[str, Any],
) -> Tuple[Dict[str, Any], int, float]:
    student.train(); teacher.train()

    m_src_total = AverageMeter(); m_src_ce = AverageMeter(); m_src_dice = AverageMeter()
    meter_src = DiceMeterFiltered(num_classes)
    m_tgt_total = AverageMeter(); m_tgt_ce = AverageMeter(); m_tgt_dice = AverageMeter()
    meter_tgt = DiceMeterFiltered(num_classes)
    m_unsup = AverageMeter(); m_pixel_ratio = AverageMeter()
    m_confidence = AverageMeter(); m_entropy = AverageMeter()
    unsup_valid_batches = 0
    m_total = AverageMeter()

    iter_ct = iter(loader_ct)
    iter_tgt = iter(loader_mri_labeled)
    iter_unl = iter(loader_mri_unlabeled)
    n_steps = len(loader_ct)
    t0 = time.time()

    pbar = tqdm(range(n_steps), desc=f"[Train MT] Epoch {epoch}", leave=False)

    for _ in pbar:
        try: batch_ct = next(iter_ct)
        except StopIteration: iter_ct = iter(loader_ct); batch_ct = next(iter_ct)
        try: batch_tgt = next(iter_tgt)
        except StopIteration: iter_tgt = iter(loader_mri_labeled); batch_tgt = next(iter_tgt)
        try: batch_unl = next(iter_unl)
        except StopIteration: iter_unl = iter(loader_mri_unlabeled); batch_unl = next(iter_unl)

        img_ct   = batch_ct["image"].to(device, non_blocking=True)
        mask_ct  = batch_ct["mask"].to(device, non_blocking=True).long()
        img_tgt  = batch_tgt["image"].to(device, non_blocking=True)
        mask_tgt = batch_tgt["mask"].to(device, non_blocking=True).long()
        img_unl  = batch_unl["image"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", enabled=(scaler is not None)):
            logits_ct    = student(img_ct)
            logits_tgt   = student(img_tgt)
            logits_unl_s = student(img_unl)
            with torch.no_grad():
                logits_unl_t = teacher(img_unl)

            losses_src     = criterion(logits_ct, mask_ct)
            losses_tgt_sup = criterion(logits_tgt, mask_tgt)
            l_sup = losses_src["total"] + losses_tgt_sup["total"]

            if lambda_unsup > 0:
                if str(cfg.get("UNSUP_LOSS_TYPE", "pseudo")).lower() == "mse":
                    lu_dict = mse_consistency_loss(logits_unl_s, logits_unl_t)
                else:
                    lu_dict = pseudo_label_loss(
                        logits_unl_s, logits_unl_t, num_classes, tau,
                        exclude_bg=bool(cfg["DICE_EXCLUDE_BG"]),
                    )
                lu_val = lu_dict["total"] if lu_dict["valid"] else logits_unl_s.new_zeros(())
                if lu_dict["valid"]: unsup_valid_batches += 1
            else:
                lu_dict = {"total": logits_unl_s.new_zeros(()), "pixel_used_ratio": 0.0,
                           "mean_confidence": 0.0, "mean_entropy": 0.0, "valid": False}
                lu_val = lu_dict["total"]

            loss_total = l_sup + lambda_unsup * lu_val

        if scaler is None:
            loss_total.backward(); optimizer.step()
        else:
            scaler.scale(loss_total).backward(); scaler.step(optimizer); scaler.update()

        update_ema_model(student, teacher, ema_decay)

        bs_ct = img_ct.size(0); bs_tgt = img_tgt.size(0); bs_unl = img_unl.size(0)

        m_src_total.update(float(losses_src["total"].item()), bs_ct)
        m_src_ce.update(float(losses_src["ce"].item()), bs_ct)
        m_src_dice.update(float(losses_src["dice"].item()), bs_ct)
        meter_src.update(logits_ct.detach(), mask_ct)

        m_tgt_total.update(float(losses_tgt_sup["total"].item()), bs_tgt)
        m_tgt_ce.update(float(losses_tgt_sup["ce"].item()), bs_tgt)
        m_tgt_dice.update(float(losses_tgt_sup["dice"].item()), bs_tgt)
        meter_tgt.update(logits_tgt.detach(), mask_tgt)

        lu_v = float(lu_dict["total"].item()) if isinstance(lu_dict["total"], torch.Tensor) else float(lu_dict["total"])
        m_unsup.update(lu_v, bs_unl)
        m_pixel_ratio.update(float(lu_dict["pixel_used_ratio"]), bs_unl)
        m_confidence.update(float(lu_dict["mean_confidence"]), bs_unl)
        m_entropy.update(float(lu_dict["mean_entropy"]), bs_unl)
        m_total.update(float(loss_total.item()), bs_ct)

        if use_wandb:
            lr_now = float(optimizer.param_groups[0]["lr"])
            dice_src_step = dice_batch_filtered(logits_ct.detach(), mask_ct, num_classes)
            dice_tgt_step = dice_batch_filtered(logits_tgt.detach(), mask_tgt, num_classes)
            wandb_log_step_train(losses_src, losses_tgt_sup, lu_dict, dice_src_step, dice_tgt_step,
                                 lr_now, lambda_unsup, ema_decay, tau, global_step, num_classes)
            df_tgt = float(dice_tgt_step["dice_fg"])
        else:
            df_tgt = float(dice_batch_filtered(logits_tgt.detach(), mask_tgt, num_classes)["dice_fg"])

        global_step += 1
        pbar.set_postfix({"loss": f"{m_total.avg:.3f}", "tgt_fg": f"{df_tgt:.3f}",
                          "px": f"{m_pixel_ratio.avg:.2f}", "λu": f"{lambda_unsup:.3f}",
                          "lr": f"{optimizer.param_groups[0]['lr']:.2e}"})

    # Auto-adjust tau
    tau_updated = tau
    if bool(cfg.get("AUTO_ADJUST_TAU", False)):
        floor = float(cfg.get("TAU_FLOOR", 0.10)); tau_min = float(cfg.get("TAU_MIN", 0.70))
        if m_pixel_ratio.avg < floor and tau_updated > tau_min + 1e-4:
            tau_updated = max(tau_min, tau_updated - 0.02)
            print(f"[Auto τ] pixel_used_ratio={m_pixel_ratio.avg:.3f} < {floor} → τ: {tau:.3f} → {tau_updated:.3f}")

    m_src = meter_src.compute(); m_tgt = meter_tgt.compute()
    dpc_src = m_src["dice_pc"]; dpc_tgt = m_tgt["dice_pc"]

    out: Dict[str, Any] = {
        "src_total_loss": m_src_total.avg, "src_ce_loss": m_src_ce.avg,
        "src_dice_loss": m_src_dice.avg, "src_dice_fg": float(m_src["dice_fg"]),
        "src_dice_all": float(m_src["dice_all"]), "src_slices_used": int(m_src["slices_used"]),
        "src_slices_total": int(m_src["slices_total"]),
        "tgt_total_loss": m_tgt_total.avg, "tgt_ce_loss": m_tgt_ce.avg,
        "tgt_dice_loss": m_tgt_dice.avg, "tgt_dice_fg": float(m_tgt["dice_fg"]),
        "tgt_dice_all": float(m_tgt["dice_all"]), "tgt_slices_used": int(m_tgt["slices_used"]),
        "tgt_slices_total": int(m_tgt["slices_total"]),
        "unsup_loss": m_unsup.avg, "pixel_used_ratio": m_pixel_ratio.avg,
        "mean_confidence": m_confidence.avg, "mean_entropy": m_entropy.avg,
        "unsup_valid_batches": unsup_valid_batches, "total_loss": m_total.avg,
        "time_sec": time.time() - t0,
    }
    for c in range(num_classes):
        out[f"src_dice_c{c}"] = float(dpc_src[c].item())
        out[f"tgt_dice_c{c}"] = float(dpc_tgt[c].item())

    return out, global_step, tau_updated


# ============================================================
# EVAL ONE EPOCH (giống hệt code cũ)
# ============================================================
@torch.no_grad()
def eval_one_epoch_with_step_logging(
    model: nn.Module, loader: DataLoader, criterion: DiceCELoss,
    device: torch.device, num_classes: int, epoch: int, global_step: int,
    use_wandb: bool, prefix: str, lr_value: float,
    log_overlay: bool = False, overlay_max: int = 100, overlay_only_foreground: bool = True,
) -> Dict[str, Any]:
    model.eval()
    m_total = AverageMeter(); m_ce = AverageMeter(); m_dice = AverageMeter()
    meter = DiceMeterFiltered(num_classes)
    overlays: List[Any] = []; collected = 0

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

        if use_wandb:
            dice_info_step = dice_batch_filtered(logits, mask, num_classes)
            wandb_log_step_eval(prefix, losses, dice_info_step, lr_value, global_step, num_classes)
            df = float(dice_info_step["dice_fg"])
        else:
            df = float(dice_batch_filtered(logits, mask, num_classes)["dice_fg"])

        if use_wandb and log_overlay and collected < overlay_max:
            pred = torch.argmax(logits, dim=1)
            img_np = img.detach().cpu().numpy()[:, 0]
            gt_np = mask.detach().cpu().numpy(); pr_np = pred.detach().cpu().numpy()
            vol_ids = batch.get("vol_id", ["?"] * bs); slices = batch.get("slice", ["?"] * bs)
            for i in range(bs):
                if collected >= overlay_max: break
                if overlay_only_foreground and (not _has_foreground(gt_np[i])) and (not _has_foreground(pr_np[i])): continue
                ov_gt = _overlay(img_np[i], gt_np[i], alpha=0.45)
                ov_pr = _overlay(img_np[i], pr_np[i], alpha=0.45)
                overlays.append(wandb.Image(np.concatenate([ov_gt, ov_pr], axis=1),
                                             caption=f"{prefix} epoch={epoch} | {vol_ids[i]} | {slices[i]}"))
                collected += 1

        pbar.set_postfix({"loss": f"{m_total.avg:.3f}", "dice_fg": f"{df:.3f}"})
        global_step += 1

    m = meter.compute(); dpc = m["dice_pc"]
    out: Dict[str, Any] = {
        "total_loss": m_total.avg, "ce_loss": m_ce.avg, "dice_loss": m_dice.avg,
        "dice_all": float(m["dice_all"]), "dice_fg": float(m["dice_fg"]),
        "slices_used": int(m["slices_used"]), "slices_total": int(m["slices_total"]),
        "overlays": overlays, "global_step_out": global_step, "overlay_count": len(overlays),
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

    print("========== SSDA MEAN TEACHER ==========")
    print(f"Thiết bị: {device}")
    print(f"Split JSON: {CFG['SPLIT_JSON']}")
    print(f"Processed root: {CFG['PROCESSED_ROOT']}")
    print(f"Lưu vào: {exp_dir.resolve()}")
    print(f"Unsup loss type: {CFG['UNSUP_LOSS_TYPE']}  | tau={CFG['TAU']}")
    print(f"Warm-up epochs: {CFG['WARMUP_EPOCHS']}  | lambda_unsup_max={CFG['LAMBDA_UNSUP_MAX']}")
    print(f"EMA decay: {CFG['EMA_DECAY']} -> {CFG['EMA_DECAY_MAX']} (ramp {CFG['EMA_RAMPUP_EPOCHS']} ep)")
    if str(CFG.get("RESUME_PATH", "")).strip():
        print(f"RESUME_PATH: {CFG['RESUME_PATH']}")
    print("------------------------------------------")

    loaders = make_mmwhs_loaders_from_split_json(
        split_json_path=Path(CFG["SPLIT_JSON"]), processed_root=Path(CFG["PROCESSED_ROOT"]),
        seed=int(CFG["SEED"]), batch_size=int(CFG["BATCH_SIZE"]),
        num_workers=int(CFG["NUM_WORKERS"]), pin_memory=bool(CFG["PIN_MEMORY"]),
        use_mri_bias_aug=bool(CFG["USE_MRI_BIAS_AUG"]),
    )
    loader_ct_train      = loaders["ct_train"]
    loader_mri_labeled   = loaders["mri_labeled"]
    loader_mri_unlabeled = loaders["mri_unlabeled"]
    loader_mri_test      = loaders["mri_test"]

    student = Unet(n_channels=int(CFG["N_CHANNELS"]), n_classes=int(CFG["N_CLASSES"])).to(device)
    teacher = Unet(n_channels=int(CFG["N_CHANNELS"]), n_classes=int(CFG["N_CLASSES"])).to(device)
    for param in teacher.parameters():
        param.requires_grad = False

    optimizer = optim.AdamW(student.parameters(), lr=float(CFG["LR_BASE"]), weight_decay=float(CFG["WEIGHT_DECAY"]))
    lr_lambda = build_warmup_cosine_lambda(int(CFG["EPOCHS"]), int(CFG["WARMUP_EPOCHS"]), float(CFG["LR_BASE"]), float(CFG["LR_MIN"]))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    criterion = DiceCELoss(int(CFG["N_CLASSES"]), float(CFG["W_CE"]), float(CFG["W_DICE"]), bool(CFG["DICE_EXCLUDE_BG"]))

    use_amp = bool(CFG["AMP"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    use_wandb = bool(CFG["W_USE"]) and _HAS_WANDB
    if use_wandb:
        wandb.init(project=str(CFG["W_PROJECT"]), name=str(CFG["EXP_NAME"]), config=CFG)

    start_epoch = 1; best_val_fg = -1.0; bad_count = 0; global_step = 0
    tau = float(CFG["TAU"])

    resume_ckpt = pick_resume_checkpoint(exp_dir)
    if resume_ckpt is not None:
        print(f"[RESUME] Sử dụng checkpoint: {resume_ckpt}")
        if bool(CFG["LOAD_WEIGHTS_ONLY"]):
            _ = load_ckpt(resume_ckpt, student, teacher, optimizer, scheduler, scaler, device, weights_only=True)
            print("[RESUME] LOAD_WEIGHTS_ONLY=True => chỉ load weight model, train lại từ epoch=1.")
        else:
            ckpt = load_ckpt(resume_ckpt, student, teacher, optimizer, scheduler, scaler, device)
            start_epoch  = int(ckpt.get("epoch", 0)) + 1
            best_val_fg  = float(ckpt.get("best_val_fg", -1.0))
            bad_count    = int(ckpt.get("bad_count", 0))
            global_step  = int(ckpt.get("global_step", 0))
            tau          = float(ckpt.get("tau", float(CFG["TAU"])))
            print(f"[RESUME] epoch={start_epoch} | best_val_fg={best_val_fg:.4f} | bad_count={bad_count} | step={global_step} | tau={tau:.3f}")
    elif bool(CFG.get("INIT_FROM_SOURCE", False)):
        src_str = str(CFG.get("SOURCE_CKPT", "")).strip()
        if src_str:
            src_p = Path(src_str)
            if src_p.exists():
                print(f"[INIT] Khởi tạo student + teacher từ source checkpoint: {src_p}")
                _ = load_ckpt(src_p, student, teacher, optimizer, scheduler, scaler, device, weights_only=True)
                print("[INIT] Đã copy weights source-only vào student và teacher.")
            else:
                print(f"[INIT] SOURCE_CKPT không tồn tại: {src_p} => init random.")
        else:
            print("[INIT] SOURCE_CKPT rỗng => init random.")
    else:
        print("[RESUME] Không resume, train từ đầu.")

    # Sync teacher = student
    with torch.no_grad():
        for t_p, s_p in zip(teacher.parameters(), student.parameters()): t_p.data.copy_(s_p.data)
        for t_b, s_b in zip(teacher.buffers(), student.buffers()): t_b.data.copy_(s_b.data)

    patience = int(CFG["EARLYSTOP_PATIENCE"]); best_epoch = -1

    for epoch in range(start_epoch, int(CFG["EPOCHS"]) + 1):
        lambda_unsup = get_lambda_unsup(epoch, CFG)
        ema_decay    = get_ema_decay(epoch, CFG)

        print(f"\n===== Epoch {epoch}/{CFG['EPOCHS']} =====")
        print(f"LR: {optimizer.param_groups[0]['lr']:.6g} | λ_unsup={lambda_unsup:.4f} | EMA_α={ema_decay:.5f} | τ={tau:.3f}")

        train_out, global_step, tau = train_one_epoch(
            student=student, teacher=teacher,
            loader_ct=loader_ct_train, loader_mri_labeled=loader_mri_labeled,
            loader_mri_unlabeled=loader_mri_unlabeled,
            optimizer=optimizer, scaler=scaler, criterion=criterion, device=device,
            num_classes=int(CFG["N_CLASSES"]), epoch=epoch, global_step=global_step,
            use_wandb=use_wandb, lambda_unsup=lambda_unsup, ema_decay=ema_decay, tau=tau, cfg=CFG,
        )
        if use_wandb:
            wandb_log_epoch_train(train_out, {"lambda_unsup": lambda_unsup, "ema_decay": ema_decay, "tau": tau},
                                  global_step, int(CFG["N_CLASSES"]))

        lr_now = float(optimizer.param_groups[0]["lr"])
        val_out = eval_one_epoch_with_step_logging(
            model=teacher, loader=loader_mri_test, criterion=criterion, device=device,
            num_classes=int(CFG["N_CLASSES"]), epoch=epoch, global_step=global_step,
            use_wandb=use_wandb, prefix="val", lr_value=lr_now,
            log_overlay=bool(CFG["LOG_VAL_OVERLAYS"]), overlay_max=int(CFG["W_LOG_OVERLAY_MAX"]),
            overlay_only_foreground=bool(CFG["OVERLAY_ONLY_FOREGROUND"]),
        )
        global_step = int(val_out.pop("global_step_out"))
        if use_wandb:
            wandb_log_epoch("val", val_out, global_step, int(CFG["N_CLASSES"]))
            if len(val_out["overlays"]) > 0:
                wandb.log({"val/overlays": val_out["overlays"]}, step=global_step)
            wandb.log({"val/overlay_count_epoch": int(val_out.get("overlay_count", 0))}, step=global_step)

        test_out: Optional[Dict[str, Any]] = None
        if bool(CFG["EVAL_TEST"]):
            test_out = eval_one_epoch_with_step_logging(
                model=teacher, loader=loader_mri_test, criterion=criterion, device=device,
                num_classes=int(CFG["N_CLASSES"]), epoch=epoch, global_step=global_step,
                use_wandb=use_wandb, prefix="test", lr_value=lr_now,
                log_overlay=bool(CFG["LOG_TEST_OVERLAYS"]), overlay_max=int(CFG["W_LOG_OVERLAY_MAX"]),
                overlay_only_foreground=bool(CFG["OVERLAY_ONLY_FOREGROUND"]),
            )
            global_step = int(test_out.pop("global_step_out"))
            if use_wandb:
                wandb_log_epoch("test", test_out, global_step, int(CFG["N_CLASSES"]))
                if len(test_out["overlays"]) > 0:
                    wandb.log({"test/overlays": test_out["overlays"]}, step=global_step)
                wandb.log({"test/overlay_count_epoch": int(test_out.get("overlay_count", 0))}, step=global_step)

        scheduler.step()

        print(
            f"[Train] total={train_out['total_loss']:.4f} | "
            f"src_fg={train_out['src_dice_fg']:.4f} | tgt_fg={train_out['tgt_dice_fg']:.4f} | "
            f"unsup={train_out['unsup_loss']:.4f} | px_used={train_out['pixel_used_ratio']:.3f} | "
            f"conf={train_out['mean_confidence']:.3f} | ent={train_out['mean_entropy']:.3f}"
        )
        print(
            f"[Val/Teacher] loss={val_out['total_loss']:.4f} | dice_fg={val_out['dice_fg']:.4f} | "
            f"dice_all={val_out['dice_all']:.4f} | slices_used={int(val_out['slices_used'])}/{int(val_out['slices_total'])}"
        )
        if test_out is not None:
            print(
                f"[Test] loss={test_out['total_loss']:.4f} | dice_fg={test_out['dice_fg']:.4f} | "
                f"dice_all={test_out['dice_all']:.4f} | slices_used={int(test_out['slices_used'])}/{int(test_out['slices_total'])}"
            )

        if train_out["pixel_used_ratio"] < 0.05 and lambda_unsup > 0.1:
            print(f"[CẢNH BÁO] pixel_used_ratio={train_out['pixel_used_ratio']:.3f} rất thấp. "
                  f"Xem xét giảm tau hoặc bật AUTO_ADJUST_TAU.")

        save_ckpt(path=exp_dir / "last.pt", student=student, teacher=teacher,
                  optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                  epoch=epoch, best_val_fg=best_val_fg, bad_count=bad_count,
                  global_step=global_step, tau=tau)

        score = float(val_out["dice_fg"])
        if score > best_val_fg + 1e-6:
            best_val_fg = score; best_epoch = epoch; bad_count = 0
            save_ckpt(path=exp_dir / "best.pt", student=student, teacher=teacher,
                      optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                      epoch=epoch, best_val_fg=best_val_fg, bad_count=bad_count,
                      global_step=global_step, tau=tau)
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