# -*- coding: utf-8 -*-
# train_da_unimatch_v2_hard765.py
from __future__ import annotations

import sys
import time
import math
import random
import copy
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import wandb

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
if str(THIS_DIR) not in sys.path:
    sys.path.append(str(THIS_DIR))

from data.dataloader_2D import _load_json, MMWHS2DDataset, build_train_aug, build_val_aug
from ssl_methods.UniMatch.losses import DiceCELoss, masked_ce_loss
from ssl_methods.UniMatch.metrics import DiceMeterFiltered
from ssl_methods.UniMatch.utils import (
    set_seed,
    AverageMeter,
    infinite_loader,
    sigmoid_rampup,
    softmax_confidence,
)

from augmentations import (
    build_weak_aug,
    build_strong_intensity_aug,
    build_style_only_aug,
)
from datasets import MMWHSSliceIndex, UniMatchUnlabeledDatasetStyle
from model import UnetSplitMulti, UnetSplitMultiV2


# =========================================================
# CONFIG
# =========================================================
CFG: Dict[str, Any] = {
    "EXP_NAME": "da_unimatch_hard765_4_11_12_18",
    "SEED": 0,

    "SPLIT_JSON": str(ROOT / "splits_seed0.json"),
    "PROCESSED_ROOT": str(ROOT / "data" / "processed"),

    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "AMP": True,

    "N_CHANNELS": 1,
    "N_CLASSES": 8,
    "PROJ_DIM": 128,

    # batch
    "BATCH_CT": 4,
    "BATCH_MRI_L": 4,
    "BATCH_MRI_U": 4,
    "NUM_WORKERS": 0,
    "PIN_MEMORY": True,

    # train
    "EPOCHS": 70,
    "LR": 3e-4,
    "WEIGHT_DECAY": 1e-4,
    "LR_MIN": 1e-6,
    "WARMUP_EPOCHS": 5,

    # rampup
    "RAMPUP_EPOCHS": 6,

    # staged curriculum
    "START_UNSUP_EPOCH": 7,
    "START_STYLE_EPOCH": 7,
    "START_MIX_EPOCH": 9,
    "START_PROTO_EPOCH": 13,

    # losses
    "LAMBDA_T": 1.0,
    "LAMBDA_U_MAX": 0.6,
    "LAMBDA_SA_MAX": 1.0,
    "LAMBDA_IA_MAX": 1.0,
    "LAMBDA_M_MAX": 0.6,

    # weighted consistency branches
    "UNSUP_W_S1": 0.35,
    "UNSUP_W_S2": 0.35,
    "UNSUP_W_FP": 0.3,

    # soft consistency
    "USE_SOFT_CONSISTENCY": True,
    "SOFT_CONSISTENCY_WEIGHT": 0.3,
    "SOFT_CONSISTENCY_TEMP": 1.0,

    # class-balanced pseudo CE
    "USE_CLASS_BALANCED_PSEUDO": True,
    "CB_PSEUDO_WEIGHT_CLAMP_MIN": 0.25,
    "CB_PSEUDO_WEIGHT_CLAMP_MAX": 4.0,

    # hard classes ưu tiên: 7 > 6 > 5
    "HARD_CLASSES": [7, 6, 5],

    # thresholds
    "CONF_THRESH": 0.95,
    # [bg, LV, RV, LA, RA, LV-myo, Ao, PA]
    # class 7 thấp nhất nên mở threshold nhất, sau đó class 6, rồi class 5
    "CONF_THRESH_PER_CLASS": [],
    "CONF_THRESH_PROTO": 0.96,
    "CONF_THRESH_PROTO_PER_CLASS": [],

    # bỏ background khỏi pseudo unsup / proto
    "UNSUP_EXCLUDE_BG": False,
    "PROTO_UNSUP_EXCLUDE_BG": False,

    # hard-class pseudo agreement
    "USE_HARD_CLASS_AGREEMENT": True,
    "HARD_CLASS_AGREEMENT_WITH_FP": True, # 

    # extra pseudo class weight: 7 > 6 > 5
    "PSEUDO_CLASS_EXTRA_WEIGHT": {
        5: 1.4,
        6: 2.0,
        7: 2.2,
    },

    # feature perturbation
    "DROP_P": 0.5,

    # EMA teacher
    "USE_EMA_TEACHER": True,
    "EMA_DECAY": 0.995,
    "EMA_WARMUP_STEPS": 1000,

    # style alignment
    "STYLE_SCALE_WEIGHTS": [0.05, 0.10, 0.20, 0.25, 0.40], # ưu tiên alignment ở các layer sâu hơn
    "STYLE_STOP_GRAD": True,

    # proto settings
    "MIN_PIXELS_PER_CLASS": 16,
    "ALPHA_S": 0.4, # proto loss weight on student
    "ALPHA_M": 0.3, # proto loss weight on momentum teacher
    "ALPHA_T": 0.3, # proto loss weight on EMA teacher
    "BETA_T": 0.6, # 
    "BETA_U": 0.4,
    "PROTO_MOMENTUM": 0.9,
    "ALIGN_BG": True,

    # prototype weighting: 7 > 6 > 5
    "PROTO_CLASS_WEIGHTS": [1.0, 1.0, 1.0, 1.0, 1.0, 1.4, 2.0, 2.2],

    # mix
    "CUTMIX_LAM": 0.5,
    "CUTMIX_ALPHA": 0.5,
    "USE_HARD_CLASS_CUTMIX": True,
    "HARD_CLASS_CUTMIX_TRY_ALL": True,

    # supervised loss
    "W_CE": 1.0,
    "W_DICE": 1.0,
    "DICE_EXCLUDE_BG": True,

    # extra supervised hard-class loss: 7 > 6 > 5
    "LAMBDA_HARD_SUP": 0.40,
    "HARD_SUP_CLASS_WEIGHTS": {
        5: 1.3,
        6: 1.9,
        7: 2.3,
    },

    # wandb
    "W_USE": True,
    "W_PROJECT": "SSDA_MM_WHS_7C",

    # overlay
    "LOG_VAL_OVERLAYS": True,
    "LOG_TEST_OVERLAYS": True,
    "W_LOG_OVERLAY_MAX": 108,
    "OVERLAY_ONLY_FOREGROUND": True,

    # checkpoint/resume
    "SAVE_DIR": str(ROOT / "experiments" / "da_unimatch_ssda"),
    "AUTO_RESUME": False,
    "RESUME_PATH": "",
    "LOAD_WEIGHTS_ONLY": False,
    "EARLYSTOP_PATIENCE": 20,
    "EVAL_TEST": False,
}


# =========================================================
# OVERLAY
# =========================================================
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


# =========================================================
# LR scheduler
# =========================================================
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


# =========================================================
# CHECKPOINT
# =========================================================
def save_ckpt(
    path: Path,
    model: nn.Module,
    ema_model: Optional[nn.Module],
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler._LRScheduler,
    scaler: Optional[torch.amp.GradScaler],
    epoch: int,
    best_val_fg: float,
    bad_count: int,
    global_step: int,
    mem_src: Optional[torch.Tensor] = None,
    mem_tgt: Optional[torch.Tensor] = None,
    mem_src_valid: Optional[torch.Tensor] = None,
    mem_tgt_valid: Optional[torch.Tensor] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt: Dict[str, Any] = {
        "epoch": epoch,
        "best_val_fg": best_val_fg,
        "bad_count": bad_count,
        "global_step": global_step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
    }
    if ema_model is not None:
        ckpt["ema_model"] = ema_model.state_dict()
    if mem_src is not None:
        ckpt["mem_src"] = mem_src.detach().cpu()
    if mem_tgt is not None:
        ckpt["mem_tgt"] = mem_tgt.detach().cpu()
    if mem_src_valid is not None:
        ckpt["mem_src_valid"] = mem_src_valid.detach().cpu()
    if mem_tgt_valid is not None:
        ckpt["mem_tgt_valid"] = mem_tgt_valid.detach().cpu()

    torch.save(ckpt, str(path))


def load_ckpt(
    path: Path,
    model: nn.Module,
    ema_model: Optional[nn.Module],
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler._LRScheduler,
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device,
    weights_only: bool = False,
) -> Dict[str, Any]:
    obj = torch.load(str(path), map_location=device, weights_only=False)
    is_ckpt = isinstance(obj, dict) and ("model" in obj) and isinstance(obj["model"], dict)

    if weights_only:
        state = obj["model"] if is_ckpt else obj
        model.load_state_dict(state, strict=True)
        if is_ckpt and (ema_model is not None) and ("ema_model" in obj):
            ema_model.load_state_dict(obj["ema_model"], strict=True)
        return {"epoch": 0, "best_val_fg": -1.0, "bad_count": 0, "global_step": 0}

    if not is_ckpt:
        raise RuntimeError("Checkpoint looks like weights-only; cannot resume full state.")

    ckpt = obj
    model.load_state_dict(ckpt["model"], strict=True)
    if (ema_model is not None) and ("ema_model" in ckpt):
        ema_model.load_state_dict(ckpt["ema_model"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler", None) is not None:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt


def pick_resume_checkpoint(exp_dir: Path) -> Optional[Path]:
    rp = str(CFG.get("RESUME_PATH", "")).strip()
    if rp:
        p = Path(rp)
        if p.exists() and p.is_file():
            return p
        print(f"[WARN] RESUME_PATH not found: {p}")

    if bool(CFG.get("AUTO_RESUME", False)):
        p2 = exp_dir / "last.pt"
        if p2.exists() and p2.is_file():
            return p2

    return None


# =========================================================
# UTILS
# =========================================================
def _build_classwise_tau(num_classes: int, tau_list: List[float], default: float, device: torch.device) -> torch.Tensor:
    if isinstance(tau_list, (list, tuple)) and len(tau_list) == num_classes:
        tau = torch.tensor(tau_list, dtype=torch.float32, device=device)
    else:
        tau = torch.full((num_classes,), float(default), dtype=torch.float32, device=device)
    return tau


def _classwise_mask(conf: torch.Tensor, pseudo: torch.Tensor, tau_vec: torch.Tensor) -> torch.Tensor:
    tau_map = tau_vec[pseudo]
    return conf >= tau_map


def _masked_class_balanced_ce_loss(
    logits: torch.Tensor,
    pseudo: torch.Tensor,
    mask: torch.Tensor,
    num_classes: int,
    clamp_min: float = 0.25,
    clamp_max: float = 4.0,
    eps: float = 1e-6,
    extra_class_weight: Optional[Dict[int, float]] = None,
) -> torch.Tensor:
    loss_map = F.cross_entropy(logits, pseudo, reduction="none")
    valid = mask.bool()
    if not bool(valid.any().item()):
        return torch.tensor(0.0, device=logits.device)

    pseudo_valid = pseudo[valid]
    counts = torch.bincount(pseudo_valid, minlength=int(num_classes)).float()
    cls_valid = counts > 0
    if not bool(cls_valid.any().item()):
        return torch.tensor(0.0, device=logits.device)

    inv = torch.zeros_like(counts)
    inv[cls_valid] = 1.0 / counts[cls_valid].clamp_min(1.0)
    mean_inv = inv[cls_valid].mean().clamp_min(eps)
    cls_w = inv / mean_inv

    if extra_class_weight is not None:
        for k, v in extra_class_weight.items():
            if 0 <= int(k) < int(num_classes):
                cls_w[int(k)] = cls_w[int(k)] * float(v)

    cls_w = torch.clamp(cls_w, min=float(clamp_min), max=float(clamp_max))

    pix_w = cls_w[pseudo] * valid.float()
    denom = pix_w.sum().clamp_min(eps)
    return (loss_map * pix_w).sum() / denom


def _masked_kl_loss(
    logits_student: torch.Tensor,
    logits_teacher: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    t = float(max(1e-6, temperature))
    logp_s = F.log_softmax(logits_student / t, dim=1)
    p_t = F.softmax(logits_teacher / t, dim=1).detach()
    kl_map = F.kl_div(logp_s, p_t, reduction="none").sum(dim=1) * (t * t)
    valid = mask.float()
    denom = valid.sum().clamp_min(eps)
    return (kl_map * valid).sum() / denom


def _binary_dice_loss_from_logits(
    logit_fg: torch.Tensor,
    target_fg: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    prob = torch.sigmoid(logit_fg)
    target = target_fg.float()

    dims = tuple(range(1, prob.ndim))
    inter = (prob * target).sum(dim=dims)
    denom = prob.sum(dim=dims) + target.sum(dim=dims)

    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def _hard_class_supervised_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: Dict[int, float],
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Extra supervised loss chỉ tập trung cho các class khó.
    Dùng one-vs-rest BCE + Dice cho từng class.
    """
    total = torch.tensor(0.0, device=logits.device)
    count = 0

    for cls_idx, cls_w in class_weights.items():
        logit_c = logits[:, int(cls_idx), :, :]
        target_c = (target == int(cls_idx)).float()

        bce = F.binary_cross_entropy_with_logits(logit_c, target_c)
        dice = _binary_dice_loss_from_logits(logit_c, target_c, eps=eps)

        total = total + float(cls_w) * (bce + dice)
        count += 1

    if count == 0:
        return torch.tensor(0.0, device=logits.device)
    return total / float(count)


def _apply_hard_class_agreement_mask(
    base_mask: torch.Tensor,
    pseudo_w: torch.Tensor,
    logits_s1: torch.Tensor,
    logits_s2: torch.Tensor,
    logits_fp: Optional[torch.Tensor],
    hard_classes: List[int],
    use_fp: bool = False,
) -> torch.Tensor:
    """
    Với các class khó, chỉ giữ pseudo nếu các branch đồng thuận.
    """
    if len(hard_classes) == 0:
        return base_mask

    pred_s1 = torch.argmax(logits_s1.detach(), dim=1)
    pred_s2 = torch.argmax(logits_s2.detach(), dim=1)

    agree = (pred_s1 == pseudo_w) & (pred_s2 == pseudo_w)

    if use_fp and (logits_fp is not None):
        pred_fp = torch.argmax(logits_fp.detach(), dim=1)
        agree = agree & (pred_fp == pseudo_w)

    hard_mask = torch.zeros_like(base_mask, dtype=torch.bool)
    for c in hard_classes:
        hard_mask = hard_mask | (pseudo_w == int(c))

    out = base_mask.clone()
    out[hard_mask] = out[hard_mask] & agree[hard_mask]
    return out


def _ema_decay_from_step(base_decay: float, step: int, warmup_steps: int) -> float:
    step_i = max(1, int(step))
    warmup = max(0, int(warmup_steps))
    target = float(base_decay)
    decay = min(target, 1.0 - 1.0 / float(step_i + 1))
    if warmup > 0 and step_i < warmup:
        warm = float(step_i) / float(warmup)
        decay *= warm
    return max(0.0, min(target, decay))


@torch.no_grad()
def _update_ema_model(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    d = float(decay)
    one_minus_d = 1.0 - d
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(d).add_(p.detach(), alpha=one_minus_d)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        if b_ema.dtype.is_floating_point:
            b_ema.mul_(d).add_(b.detach(), alpha=one_minus_d)
        else:
            b_ema.copy_(b.detach())


def _stage_enabled(epoch: int, cfg_key: str) -> bool:
    return int(epoch) >= int(CFG.get(cfg_key, 1))


def _rand_bbox(h: int, w: int, lam: float) -> Tuple[int, int, int, int]:
    cut_rat = (1.0 - lam) ** 0.5
    cut_w = int(w * cut_rat)
    cut_h = int(h * cut_rat)
    cx = random.randint(0, max(0, w - 1))
    cy = random.randint(0, max(0, h - 1))
    x1 = max(cx - cut_w // 2, 0)
    y1 = max(cy - cut_h // 2, 0)
    x2 = min(cx + cut_w // 2, w)
    y2 = min(cy + cut_h // 2, h)
    return x1, y1, x2, y2


def _rand_cutmix(
    xs: torch.Tensor,
    ys: torch.Tensor,
    xt: torch.Tensor,
    yt: torch.Tensor,
    lam: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Random CutMix: paste random patch from source into target.
    """
    b, _, h, w = xs.shape
    device = xs.device
    mask_mix = torch.zeros((b, h, w), dtype=torch.bool, device=device)

    for i in range(b):
        x1, y1, x2, y2 = _rand_bbox(h, w, lam)
        if x2 > x1 and y2 > y1:
            mask_mix[i, y1:y2, x1:x2] = True

    xmix = torch.where(mask_mix.unsqueeze(1), xs, xt)
    ymix = torch.where(mask_mix, ys, yt)
    return xmix, ymix


def _bbox_from_binary_mask(mask_hw: torch.Tensor) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = torch.where(mask_hw > 0)
    if ys.numel() == 0:
        return None
    y1 = int(ys.min().item())
    y2 = int(ys.max().item()) + 1
    x1 = int(xs.min().item())
    x2 = int(xs.max().item()) + 1
    return x1, y1, x2, y2


def _hard_class_cutmix(
    xs: torch.Tensor,
    ys: torch.Tensor,
    xt: torch.Tensor,
    yt: torch.Tensor,
    lam: float,
    hard_classes: List[int],
    fallback_to_random: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Ưu tiên chọn patch từ source chứa class khó theo thứ tự hard_classes.
    Với cấu hình hiện tại: 7 -> 6 -> 5.
    Nếu không có thì fallback random CutMix.
    """
    b, _, h, w = xs.shape
    xmix = xt.clone()
    ymix = yt.clone()

    for i in range(b):
        chosen_bbox = None

        for c in hard_classes:
            mask_c = (ys[i] == int(c))
            bbox = _bbox_from_binary_mask(mask_c)
            if bbox is not None:
                chosen_bbox = bbox
                break

        if chosen_bbox is None:
            if fallback_to_random:
                x1, y1, x2, y2 = _rand_bbox(h, w, lam)
            else:
                continue
        else:
            x1, y1, x2, y2 = chosen_bbox

        if x2 > x1 and y2 > y1:
            xmix[i, :, y1:y2, x1:x2] = xs[i, :, y1:y2, x1:x2]
            ymix[i, y1:y2, x1:x2] = ys[i, y1:y2, x1:x2]

    return xmix, ymix


def _compute_batch_prototypes(
    feats: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    mask: Optional[torch.Tensor] = None,
    min_pixels: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    b, c, h, w = feats.shape
    feats_flat = feats.permute(0, 2, 3, 1).reshape(-1, c)
    labels_flat = labels.reshape(-1)
    if mask is None:
        mask_flat = torch.ones_like(labels_flat, dtype=torch.bool)
    else:
        mask_flat = mask.reshape(-1).bool()

    protos = torch.zeros(num_classes, c, device=feats.device, dtype=feats.dtype)
    counts = torch.zeros(num_classes, device=feats.device, dtype=torch.long)
    for k in range(num_classes):
        idx = (labels_flat == k) & mask_flat
        if bool(idx.any().item()):
            feats_k = feats_flat[idx]
            if int(feats_k.shape[0]) >= int(min_pixels):
                protos[k] = feats_k.mean(dim=0)
                counts[k] = int(feats_k.shape[0])
    valid = counts > 0
    if bool(valid.any().item()):
        protos[valid] = F.normalize(protos[valid], dim=1)
    return protos, counts


def _combine_protos(
    protos_a: torch.Tensor,
    count_a: torch.Tensor,
    protos_b: torch.Tensor,
    count_b: torch.Tensor,
    protos_c: torch.Tensor,
    count_c: torch.Tensor,
    wa: float,
    wb: float,
    wc: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    k, c = protos_a.shape
    out = torch.zeros_like(protos_a)
    valid = torch.zeros(k, dtype=torch.bool, device=protos_a.device)
    for i in range(k):
        num = torch.zeros(c, device=protos_a.device, dtype=protos_a.dtype)
        denom = 0.0
        if int(count_a[i].item()) > 0:
            num += float(wa) * protos_a[i]
            denom += float(wa)
        if int(count_b[i].item()) > 0:
            num += float(wb) * protos_b[i]
            denom += float(wb)
        if int(count_c[i].item()) > 0:
            num += float(wc) * protos_c[i]
            denom += float(wc)
        if denom > 0:
            out[i] = num / float(denom)
            valid[i] = True
    if bool(valid.any().item()):
        out[valid] = F.normalize(out[valid], dim=1)
    return out, valid


def _combine_protos_2(
    protos_a: torch.Tensor,
    count_a: torch.Tensor,
    protos_b: torch.Tensor,
    count_b: torch.Tensor,
    wa: float,
    wb: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    k, c = protos_a.shape
    out = torch.zeros_like(protos_a)
    valid = torch.zeros(k, dtype=torch.bool, device=protos_a.device)
    for i in range(k):
        num = torch.zeros(c, device=protos_a.device, dtype=protos_a.dtype)
        denom = 0.0
        if int(count_a[i].item()) > 0:
            num += float(wa) * protos_a[i]
            denom += float(wa)
        if int(count_b[i].item()) > 0:
            num += float(wb) * protos_b[i]
            denom += float(wb)
        if denom > 0:
            out[i] = num / float(denom)
            valid[i] = True
    if bool(valid.any().item()):
        out[valid] = F.normalize(out[valid], dim=1)
    return out, valid


def _momentum_update(
    mem: torch.Tensor,
    mem_valid: torch.Tensor,
    proto: torch.Tensor,
    proto_valid: torch.Tensor,
    m: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    for i in range(mem.shape[0]):
        if bool(proto_valid[i].item()):
            if bool(mem_valid[i].item()):
                mem[i] = m * mem[i] + (1.0 - m) * proto[i]
            else:
                mem[i] = proto[i]
                mem_valid[i] = True
    if bool(mem_valid.any().item()):
        mem[mem_valid] = F.normalize(mem[mem_valid], dim=1)
    return mem, mem_valid


def _cosine_proto_loss(
    a: torch.Tensor,
    b: torch.Tensor,
    valid: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    if not bool(valid.any().item()):
        return torch.tensor(0.0, device=a.device)

    a_n = F.normalize(a[valid], dim=1)
    b_n = F.normalize(b[valid], dim=1)
    cos = (a_n * b_n).sum(dim=1)
    loss_vec = 1.0 - cos

    if class_weights is None:
        return loss_vec.mean()

    idx = torch.where(valid)[0]
    w = class_weights[idx].to(a.device).float()
    w = w / w.sum().clamp_min(eps)
    return (loss_vec * w).sum()


def _ramp_weight(epoch: int, warmup: int, ramp: int, max_val: float) -> float:
    if epoch <= warmup:
        return 0.0
    e = epoch - warmup
    return float(max_val) * float(sigmoid_rampup(e, ramp))


# =========================================================
# WANDB HELPERS
# =========================================================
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

    for k in [
        "sup_s_loss_epoch",
        "sup_t_loss_epoch",
        "hard_sup_loss_epoch",
        "unsup_loss_epoch",
        "unsup_hard_loss_epoch",
        "unsup_soft_loss_epoch",
        "style_loss_epoch",
        "inter_loss_epoch",
        "mix_loss_epoch",
        "mask_ratio_epoch",
        "conf_mean_epoch",
        "lambda_u_epoch",
        "lambda_sa_epoch",
        "lambda_ia_epoch",
        "lambda_m_epoch",
        "stage_unsup_epoch",
        "stage_style_epoch",
        "stage_mix_epoch",
        "stage_proto_epoch",
    ]:
        if k in out:
            log[f"ssda/{prefix}_{k}"] = float(out[k])

    if "dice_all_ct" in out:
        log["train_ct/dice_all_epoch"] = float(out["dice_all_ct"])
        log["train_ct/dice_fg_epoch"] = float(out["dice_fg_ct"])

    wandb.log(log, step=step)


# =========================================================
# TRAIN
# =========================================================
def train_one_epoch_da_unimatch(
    model: UnetSplitMulti,
    ema_model: Optional[UnetSplitMulti],
    loader_ct: DataLoader,
    loader_tl: DataLoader,
    loader_u: DataLoader,
    optimizer: optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    criterion_sup: DiceCELoss,
    device: torch.device,
    num_classes: int,
    epoch: int,
    global_step: int,
    use_wandb: bool,
    mem_src: torch.Tensor,
    mem_tgt: torch.Tensor,
    mem_src_valid: torch.Tensor,
    mem_tgt_valid: torch.Tensor,
) -> Tuple[Dict[str, float], int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    model.train()
    if ema_model is not None:
        ema_model.eval()

    m_total = AverageMeter()
    m_sup_s = AverageMeter()
    m_sup_t = AverageMeter()
    m_hard_sup = AverageMeter()
    m_unsup = AverageMeter()
    m_unsup_hard = AverageMeter()
    m_unsup_soft = AverageMeter()
    m_style = AverageMeter()
    m_inter = AverageMeter()
    m_mix = AverageMeter()
    m_mask = AverageMeter()
    m_conf = AverageMeter()

    meter_ct = DiceMeterFiltered(num_classes)
    meter_tl = DiceMeterFiltered(num_classes)

    it_ct = infinite_loader(loader_ct)
    it_tl = infinite_loader(loader_tl)
    it_u = infinite_loader(loader_u)

    steps_per_epoch = min(len(loader_ct), len(loader_tl), len(loader_u))
    pbar = tqdm(range(steps_per_epoch), desc=f"[Train-SSDA] Epoch {epoch}", leave=False)
    t0 = time.time()

    drop = nn.Dropout2d(p=float(CFG["DROP_P"]))

    stage_unsup = _stage_enabled(epoch, "START_UNSUP_EPOCH")
    stage_style = stage_unsup and _stage_enabled(epoch, "START_STYLE_EPOCH")
    stage_mix = stage_unsup and _stage_enabled(epoch, "START_MIX_EPOCH")
    stage_proto = stage_unsup and _stage_enabled(epoch, "START_PROTO_EPOCH")

    lam_u = (
        _ramp_weight(epoch, int(CFG.get("START_UNSUP_EPOCH", 1)) - 1, int(CFG["RAMPUP_EPOCHS"]), float(CFG["LAMBDA_U_MAX"]))
        if stage_unsup
        else 0.0
    )
    lam_sa = (
        _ramp_weight(epoch, int(CFG.get("START_STYLE_EPOCH", 1)) - 1, int(CFG["RAMPUP_EPOCHS"]), float(CFG["LAMBDA_SA_MAX"]))
        if stage_style
        else 0.0
    )
    lam_ia = (
        _ramp_weight(epoch, int(CFG.get("START_PROTO_EPOCH", 1)) - 1, int(CFG["RAMPUP_EPOCHS"]), float(CFG["LAMBDA_IA_MAX"]))
        if stage_proto
        else 0.0
    )
    lam_m = (
        _ramp_weight(epoch, int(CFG.get("START_MIX_EPOCH", 1)) - 1, int(CFG["RAMPUP_EPOCHS"]), float(CFG["LAMBDA_M_MAX"]))
        if stage_mix
        else 0.0
    )

    tau_vec = _build_classwise_tau(
        num_classes,
        list(CFG.get("CONF_THRESH_PER_CLASS", [])),
        float(CFG["CONF_THRESH"]),
        device,
    )
    tau_proto_vec = _build_classwise_tau(
        num_classes,
        list(CFG.get("CONF_THRESH_PROTO_PER_CLASS", [])),
        float(CFG["CONF_THRESH_PROTO"]),
        device,
    )

    proto_class_weights_cfg = list(CFG.get("PROTO_CLASS_WEIGHTS", [1.0] * num_classes))
    if len(proto_class_weights_cfg) != num_classes:
        proto_class_weights_cfg = [1.0] * num_classes
    proto_class_weights = torch.tensor(proto_class_weights_cfg, dtype=torch.float32, device=device)

    hard_sup_cfg = dict(CFG.get("HARD_SUP_CLASS_WEIGHTS", {}))
    extra_pseudo_weight = dict(CFG.get("PSEUDO_CLASS_EXTRA_WEIGHT", {}))

    for _ in pbar:
        b_ct = next(it_ct)
        b_tl = next(it_tl)
        b_u = next(it_u)

        img_ct = b_ct["image"].to(device, non_blocking=True)
        mask_ct = b_ct["mask"].to(device, non_blocking=True).long()

        img_tl = b_tl["image"].to(device, non_blocking=True)
        mask_tl = b_tl["mask"].to(device, non_blocking=True).long()

        x_u = b_u["x"].to(device, non_blocking=True)
        x_w = b_u["x_w"].to(device, non_blocking=True)
        x_s1 = b_u["x_s1"].to(device, non_blocking=True)
        x_s2 = b_u["x_s2"].to(device, non_blocking=True)
        x_sa = b_u["x_sa"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", enabled=(scaler is not None)):
            # supervised source + target labeled
            logits_ct, feat_ct = model(img_ct, return_proto=True)
            logits_tl, feat_tl = model(img_tl, return_proto=True)

            sup_ct = criterion_sup(logits_ct, mask_ct)
            sup_tl = criterion_sup(logits_tl, mask_tl)

            loss_hard_sup_ct = _hard_class_supervised_loss(logits_ct, mask_ct, hard_sup_cfg)
            loss_hard_sup_tl = _hard_class_supervised_loss(logits_tl, mask_tl, hard_sup_cfg)

            lambda_hard_sup = float(CFG.get("LAMBDA_HARD_SUP", 0.0))

            loss_sup_s = sup_ct["total"] + lambda_hard_sup * loss_hard_sup_ct
            loss_sup_t = sup_tl["total"] + lambda_hard_sup * loss_hard_sup_tl
            hard_sup_scalar = 0.5 * (loss_hard_sup_ct + loss_hard_sup_tl)

            # default values
            loss_uni = torch.tensor(0.0, device=device)
            loss_uni_hard = torch.tensor(0.0, device=device)
            loss_uni_soft = torch.tensor(0.0, device=device)
            loss_style = torch.tensor(0.0, device=device)
            loss_inter = torch.tensor(0.0, device=device)
            loss_mix = torch.tensor(0.0, device=device)
            mask_ratio = 0.0
            conf_mean = 0.0

            if stage_unsup:
                x5, skips = model.forward_encoder(x_w)
                logits_w_student, _, feat_w = model.forward_decoder(
                    x5,
                    skips,
                    return_multi_scale=True,
                    return_proto=True,
                )
                logits_fp, _, _ = model.forward_decoder(
                    drop(x5),
                    skips,
                    return_multi_scale=False,
                    return_proto=False,
                )

                with torch.no_grad():
                    use_ema = bool(CFG.get("USE_EMA_TEACHER", False)) and (ema_model is not None)
                    logits_ref = ema_model(x_w) if use_ema else logits_w_student.detach()
                    conf_w = softmax_confidence(logits_ref)
                    pseudo_w = torch.argmax(logits_ref, dim=1)

                    mask_u = _classwise_mask(conf_w, pseudo_w, tau_vec)
                    if bool(CFG.get("UNSUP_EXCLUDE_BG", True)):
                        mask_u = mask_u & (pseudo_w > 0)

                    mask_proto = _classwise_mask(conf_w, pseudo_w, tau_proto_vec)
                    if bool(CFG.get("PROTO_UNSUP_EXCLUDE_BG", True)):
                        mask_proto = mask_proto & (pseudo_w > 0)

                logits_s1 = model(x_s1)
                logits_s2 = model(x_s2)

                if bool(CFG.get("USE_HARD_CLASS_AGREEMENT", False)):
                    hard_classes = list(CFG.get("HARD_CLASSES", []))
                    use_fp_agree = bool(CFG.get("HARD_CLASS_AGREEMENT_WITH_FP", False))

                    mask_u = _apply_hard_class_agreement_mask(
                        base_mask=mask_u,
                        pseudo_w=pseudo_w,
                        logits_s1=logits_s1,
                        logits_s2=logits_s2,
                        logits_fp=logits_fp,
                        hard_classes=hard_classes,
                        use_fp=use_fp_agree,
                    )

                    mask_proto = _apply_hard_class_agreement_mask(
                        base_mask=mask_proto,
                        pseudo_w=pseudo_w,
                        logits_s1=logits_s1,
                        logits_s2=logits_s2,
                        logits_fp=logits_fp,
                        hard_classes=hard_classes,
                        use_fp=use_fp_agree,
                    )

                use_cb = bool(CFG.get("USE_CLASS_BALANCED_PSEUDO", False))
                if use_cb:
                    cb_min = float(CFG.get("CB_PSEUDO_WEIGHT_CLAMP_MIN", 0.25))
                    cb_max = float(CFG.get("CB_PSEUDO_WEIGHT_CLAMP_MAX", 4.0))
                    loss_u_s1 = _masked_class_balanced_ce_loss(
                        logits_s1,
                        pseudo_w,
                        mask_u,
                        num_classes=num_classes,
                        clamp_min=cb_min,
                        clamp_max=cb_max,
                        extra_class_weight=extra_pseudo_weight,
                    )
                    loss_u_s2 = _masked_class_balanced_ce_loss(
                        logits_s2,
                        pseudo_w,
                        mask_u,
                        num_classes=num_classes,
                        clamp_min=cb_min,
                        clamp_max=cb_max,
                        extra_class_weight=extra_pseudo_weight,
                    )
                    loss_u_fp = _masked_class_balanced_ce_loss(
                        logits_fp,
                        pseudo_w,
                        mask_u,
                        num_classes=num_classes,
                        clamp_min=cb_min,
                        clamp_max=cb_max,
                        extra_class_weight=extra_pseudo_weight,
                    )
                else:
                    loss_u_s1 = masked_ce_loss(logits_s1, pseudo_w, mask_u)
                    loss_u_s2 = masked_ce_loss(logits_s2, pseudo_w, mask_u)
                    loss_u_fp = masked_ce_loss(logits_fp, pseudo_w, mask_u)

                w_s1 = float(CFG.get("UNSUP_W_S1", 0.4))
                w_s2 = float(CFG.get("UNSUP_W_S2", 0.4))
                w_fp = float(CFG.get("UNSUP_W_FP", 0.2))
                w_sum = w_s1 + w_s2 + w_fp
                if w_sum <= 0:
                    w_s1, w_s2, w_fp = 0.4, 0.4, 0.2
                    w_sum = 1.0
                loss_uni_hard = (w_s1 * loss_u_s1 + w_s2 * loss_u_s2 + w_fp * loss_u_fp) / w_sum

                if bool(CFG.get("USE_SOFT_CONSISTENCY", False)):
                    temp = float(CFG.get("SOFT_CONSISTENCY_TEMP", 1.0))
                    loss_kl_s1 = _masked_kl_loss(logits_s1, logits_ref, mask_u, temperature=temp)
                    loss_kl_s2 = _masked_kl_loss(logits_s2, logits_ref, mask_u, temperature=temp)
                    loss_uni_soft = 0.5 * (loss_kl_s1 + loss_kl_s2)
                    w_soft = float(CFG.get("SOFT_CONSISTENCY_WEIGHT", 0.3))
                    w_soft = max(0.0, min(1.0, w_soft))
                    loss_uni = (1.0 - w_soft) * loss_uni_hard + w_soft * loss_uni_soft
                else:
                    loss_uni = loss_uni_hard

                if stage_style:
                    _, feats_u_multi = model(x_u, return_multi_scale=True)
                    _, feats_sa_multi = model(x_sa, return_multi_scale=True)

                    loss_style_val = []
                    ws = list(CFG["STYLE_SCALE_WEIGHTS"])
                    if len(ws) != len(feats_u_multi):
                        ws = [1.0 for _ in range(len(feats_u_multi))]
                    for fw, fsa, w in zip(feats_u_multi, feats_sa_multi, ws):
                        if bool(CFG["STYLE_STOP_GRAD"]):
                            fw = fw.detach()
                        loss_style_val.append(float(w) * ((fw - fsa) ** 2).mean())
                    loss_style = (
                        torch.stack(loss_style_val).sum() if len(loss_style_val) > 0 else torch.tensor(0.0, device=device)
                    )

                ymix: Optional[torch.Tensor] = None
                feat_mix: Optional[torch.Tensor] = None
                if stage_mix:
                    alpha = float(CFG.get("CUTMIX_ALPHA", 0.0))
                    if alpha > 0:
                        lam = float(np.random.beta(alpha, alpha))
                    else:
                        lam = float(CFG.get("CUTMIX_LAM", 0.5))

                    if bool(CFG.get("USE_HARD_CLASS_CUTMIX", False)):
                        xmix, ymix = _hard_class_cutmix(
                            img_ct,
                            mask_ct,
                            img_tl,
                            mask_tl,
                            lam=lam,
                            hard_classes=list(CFG.get("HARD_CLASSES", [])),
                            fallback_to_random=bool(CFG.get("HARD_CLASS_CUTMIX_TRY_ALL", True)),
                        )
                    else:
                        xmix, ymix = _rand_cutmix(
                            img_ct,
                            mask_ct,
                            img_tl,
                            mask_tl,
                            lam=lam,
                        )

                    logits_mix, feat_mix = model(xmix, return_proto=True)
                    loss_mix_base = criterion_sup(logits_mix, ymix)["total"]
                    loss_mix_hard = _hard_class_supervised_loss(
                        logits_mix,
                        ymix,
                        hard_sup_cfg,
                    )
                    loss_mix = loss_mix_base + lambda_hard_sup * loss_mix_hard

                if stage_proto:
                    proto_ct, count_ct = _compute_batch_prototypes(
                        feat_ct,
                        mask_ct,
                        num_classes,
                        mask=None,
                        min_pixels=int(CFG["MIN_PIXELS_PER_CLASS"]),
                    )
                    proto_tl, count_tl = _compute_batch_prototypes(
                        feat_tl,
                        mask_tl,
                        num_classes,
                        mask=None,
                        min_pixels=int(CFG["MIN_PIXELS_PER_CLASS"]),
                    )

                    if (feat_mix is not None) and (ymix is not None):
                        proto_mix, count_mix = _compute_batch_prototypes(
                            feat_mix,
                            ymix,
                            num_classes,
                            mask=None,
                            min_pixels=int(CFG["MIN_PIXELS_PER_CLASS"]),
                        )
                    else:
                        proto_mix = torch.zeros_like(proto_ct)
                        count_mix = torch.zeros_like(count_ct)

                    proto_u, count_u = _compute_batch_prototypes(
                        feat_w,
                        pseudo_w,
                        num_classes,
                        mask=mask_proto,
                        min_pixels=int(CFG["MIN_PIXELS_PER_CLASS"]),
                    )

                    proto_src_side, valid_src = _combine_protos(
                        proto_ct,
                        count_ct,
                        proto_mix,
                        count_mix,
                        proto_tl,
                        count_tl,
                        wa=float(CFG["ALPHA_S"]),
                        wb=float(CFG["ALPHA_M"]),
                        wc=float(CFG["ALPHA_T"]),
                    )
                    proto_tgt_side, valid_tgt = _combine_protos_2(
                        proto_tl,
                        count_tl,
                        proto_u,
                        count_u,
                        wa=float(CFG["BETA_T"]),
                        wb=float(CFG["BETA_U"]),
                    )

                    mem_src, mem_src_valid = _momentum_update(
                        mem_src,
                        mem_src_valid,
                        proto_src_side.detach(),
                        valid_src,
                        m=float(CFG["PROTO_MOMENTUM"]),
                    )
                    mem_tgt, mem_tgt_valid = _momentum_update(
                        mem_tgt,
                        mem_tgt_valid,
                        proto_tgt_side.detach(),
                        valid_tgt,
                        m=float(CFG["PROTO_MOMENTUM"]),
                    )

                    valid_src_align = valid_src.clone()
                    valid_tgt_align = valid_tgt.clone()
                    mem_src_valid_align = mem_src_valid.clone()
                    mem_tgt_valid_align = mem_tgt_valid.clone()
                    if not bool(CFG.get("ALIGN_BG", False)):
                        if valid_src_align.numel() > 0:
                            valid_src_align[0] = False
                        if valid_tgt_align.numel() > 0:
                            valid_tgt_align[0] = False
                        if mem_src_valid_align.numel() > 0:
                            mem_src_valid_align[0] = False
                        if mem_tgt_valid_align.numel() > 0:
                            mem_tgt_valid_align[0] = False

                    loss_inter_1 = _cosine_proto_loss(
                        proto_src_side,
                        mem_tgt,
                        valid_src_align & mem_tgt_valid_align,
                        class_weights=proto_class_weights,
                    )
                    loss_inter_2 = _cosine_proto_loss(
                        mem_src,
                        proto_tgt_side,
                        mem_src_valid_align & valid_tgt_align,
                        class_weights=proto_class_weights,
                    )
                    loss_inter = 0.5 * (loss_inter_1 + loss_inter_2)

                denom = float(mask_u.numel())
                used = float(mask_u.float().sum().item())
                mask_ratio = used / max(1.0, denom)
                conf_mean = float(conf_w.mean().item())

            loss = (
                loss_sup_s
                + float(CFG["LAMBDA_T"]) * loss_sup_t
                + lam_u * loss_uni
                + lam_sa * loss_style
                + lam_ia * loss_inter
                + lam_m * loss_mix
            )

        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        if bool(CFG.get("USE_EMA_TEACHER", False)) and (ema_model is not None):
            ema_decay = _ema_decay_from_step(
                float(CFG.get("EMA_DECAY", 0.995)),
                step=global_step + 1,
                warmup_steps=int(CFG.get("EMA_WARMUP_STEPS", 0)),
            )
            _update_ema_model(ema_model, model, decay=ema_decay)

        bs_ct = img_ct.size(0)
        bs_tl = img_tl.size(0)
        m_total.update(float(loss.item()), bs_ct)
        m_sup_s.update(float(loss_sup_s.item()), bs_ct)
        m_sup_t.update(float(loss_sup_t.item()), bs_tl)
        m_hard_sup.update(float(hard_sup_scalar.item()), bs_tl)
        m_unsup.update(float(loss_uni.item()), bs_tl)
        m_unsup_hard.update(float(loss_uni_hard.item()), bs_tl)
        m_unsup_soft.update(float(loss_uni_soft.item()), bs_tl)
        m_style.update(float(loss_style.item()), bs_tl)
        m_inter.update(float(loss_inter.item()), bs_tl)
        m_mix.update(float(loss_mix.item()), bs_tl)
        m_mask.update(float(mask_ratio), 1)
        m_conf.update(float(conf_mean), 1)

        meter_ct.update(logits_ct.detach(), mask_ct)
        meter_tl.update(logits_tl.detach(), mask_tl)

        if use_wandb:
            lr_now = float(optimizer.param_groups[0]["lr"])
            dice_step_meter = DiceMeterFiltered(num_classes)
            dice_step_meter.update(logits_tl.detach(), mask_tl)
            d = dice_step_meter.compute()
            dpc = d["dice_pc"]

            log: Dict[str, Any] = {
                "lr": lr_now,
                "train/total_loss_step": float(loss.item()),
                "train/sup_s_loss_step": float(loss_sup_s.item()),
                "train/sup_t_loss_step": float(loss_sup_t.item()),
                "ssda/hard_sup_loss_step": float(hard_sup_scalar.item()),
                "ssda/unsup_loss_step": float(loss_uni.item()),
                "ssda/unsup_hard_loss_step": float(loss_uni_hard.item()),
                "ssda/unsup_soft_loss_step": float(loss_uni_soft.item()),
                "ssda/style_loss_step": float(loss_style.item()),
                "ssda/inter_loss_step": float(loss_inter.item()),
                "ssda/mix_loss_step": float(loss_mix.item()),
                "ssda/lambda_u_step": float(lam_u),
                "ssda/lambda_sa_step": float(lam_sa),
                "ssda/lambda_ia_step": float(lam_ia),
                "ssda/lambda_m_step": float(lam_m),
                "ssda/mask_ratio_step": float(mask_ratio),
                "ssda/conf_mean_step": float(conf_mean),
                "ssda/stage_unsup_step": float(1.0 if stage_unsup else 0.0),
                "ssda/stage_style_step": float(1.0 if stage_style else 0.0),
                "ssda/stage_mix_step": float(1.0 if stage_mix else 0.0),
                "ssda/stage_proto_step": float(1.0 if stage_proto else 0.0),
                "train/dice_all_step": float(d["dice_all"]),
                "train/dice_fg_step": float(d["dice_fg"]),
                "train/slices_used_step": int(d["slices_used"]),
                "train/slices_total_step": int(d["slices_total"]),
            }
            for c in range(num_classes):
                log[f"train/dice_c{c}_step"] = float(dpc[c].item())
            wandb.log(log, step=global_step)

        global_step += 1
        pbar.set_postfix(
            {
                "loss": f"{m_total.avg:.3f}",
                "sup": f"{m_sup_s.avg:.3f}",
                "unsup": f"{m_unsup.avg:.3f}",
                "mask": f"{m_mask.avg:.3f}",
                "lam_u": f"{lam_u:.2f}",
            }
        )

    m_ct = meter_ct.compute()
    m_tl = meter_tl.compute()
    dpc_tl = m_tl["dice_pc"]

    out: Dict[str, float] = {
        "total_loss": m_total.avg,
        "ce_loss": float("nan"),
        "dice_loss": float("nan"),
        "dice_all": float(m_tl["dice_all"]),
        "dice_fg": float(m_tl["dice_fg"]),
        "slices_used": float(m_tl["slices_used"]),
        "slices_total": float(m_tl["slices_total"]),
        "time_sec": time.time() - t0,

        "sup_s_loss_epoch": m_sup_s.avg,
        "sup_t_loss_epoch": m_sup_t.avg,
        "hard_sup_loss_epoch": m_hard_sup.avg,
        "unsup_loss_epoch": m_unsup.avg,
        "unsup_hard_loss_epoch": m_unsup_hard.avg,
        "unsup_soft_loss_epoch": m_unsup_soft.avg,
        "style_loss_epoch": m_style.avg,
        "inter_loss_epoch": m_inter.avg,
        "mix_loss_epoch": m_mix.avg,
        "mask_ratio_epoch": m_mask.avg,
        "conf_mean_epoch": m_conf.avg,
        "lambda_u_epoch": lam_u,
        "lambda_sa_epoch": lam_sa,
        "lambda_ia_epoch": lam_ia,
        "lambda_m_epoch": lam_m,
        "stage_unsup_epoch": float(1.0 if stage_unsup else 0.0),
        "stage_style_epoch": float(1.0 if stage_style else 0.0),
        "stage_mix_epoch": float(1.0 if stage_mix else 0.0),
        "stage_proto_epoch": float(1.0 if stage_proto else 0.0),

        "dice_all_ct": float(m_ct["dice_all"]),
        "dice_fg_ct": float(m_ct["dice_fg"]),
    }
    for c in range(num_classes):
        out[f"dice_c{c}"] = float(dpc_tl[c].item())

    return out, global_step, mem_src, mem_tgt, mem_src_valid, mem_tgt_valid


@torch.no_grad()
def eval_one_epoch(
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
    overlay_max: int = 120,
    overlay_only_foreground: bool = True,
) -> Tuple[Dict[str, Any], int]:
    model.eval()

    m_total = AverageMeter()
    m_ce = AverageMeter()
    m_dice = AverageMeter()
    meter = DiceMeterFiltered(num_classes)

    overlays: List[Any] = []
    collected = 0

    pbar = tqdm(loader, desc=f"[{prefix.upper()}] Epoch {epoch}", leave=False)
    for batch in pbar:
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
            dice_step_meter = DiceMeterFiltered(num_classes)
            dice_step_meter.update(logits, mask)
            d = dice_step_meter.compute()
            dpc = d["dice_pc"]

            log: Dict[str, Any] = {
                f"{prefix}/total_loss_step": float(losses["total"].item()),
                f"{prefix}/ce_loss_step": float(losses["ce"].item()),
                f"{prefix}/dice_loss_step": float(losses["dice"].item()),
                f"{prefix}/dice_all_step": float(d["dice_all"]),
                f"{prefix}/dice_fg_step": float(d["dice_fg"]),
                f"{prefix}/slices_used_step": int(d["slices_used"]),
                f"{prefix}/slices_total_step": int(d["slices_total"]),
                "lr": float(lr_value),
            }
            for c in range(num_classes):
                log[f"{prefix}/dice_c{c}_step"] = float(dpc[c].item())
            wandb.log(log, step=global_step)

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

        global_step += 1
        pbar.set_postfix({"loss": f"{m_total.avg:.3f}"})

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
        "overlay_count": len(overlays),
    }
    for c in range(num_classes):
        out[f"dice_c{c}"] = float(dpc[c].item())

    return out, global_step


# =========================================================
# MAIN
# =========================================================
def main() -> None:
    set_seed(int(CFG["SEED"]))
    device = torch.device(CFG["DEVICE"])

    exp_dir = Path(CFG["SAVE_DIR"]) / str(CFG["EXP_NAME"])
    exp_dir.mkdir(parents=True, exist_ok=True)

    print("========== DA-UniMatch (SSDA CT->MRI) - hard class 7/6/5 ==========")
    print(f"Device: {device}")
    print(f"Split JSON: {CFG['SPLIT_JSON']}")
    print(f"Processed root: {CFG['PROCESSED_ROOT']}")
    print(f"Save dir: {exp_dir.resolve()}")
    print("-------------------------------------------------")

    split = _load_json(Path(CFG["SPLIT_JSON"]))
    ct_train_ids = split["CT"]["train"]
    mri_labeled_ids = split["MRI"]["labeled"]
    mri_unlabeled_ids = split["MRI"]["unlabeled"]
    mri_test_ids = split["MRI"]["test"]

    # augmentations
    ct_aug = build_train_aug(is_mri=False, use_mri_bias_aug=False)
    mri_aug = build_train_aug(is_mri=True, use_mri_bias_aug=True)
    eval_aug = build_val_aug()

    # datasets
    ds_ct = MMWHS2DDataset(Path(CFG["PROCESSED_ROOT"]), "CT", ct_train_ids, True, ct_aug)
    ds_mri_l = MMWHS2DDataset(Path(CFG["PROCESSED_ROOT"]), "MRI", mri_labeled_ids, True, mri_aug)
    ds_mri_test = MMWHS2DDataset(Path(CFG["PROCESSED_ROOT"]), "MRI", mri_test_ids, True, eval_aug)

    idx_u = MMWHSSliceIndex(Path(CFG["PROCESSED_ROOT"]), "MRI", mri_unlabeled_ids, with_label=False)
    aug_w = build_weak_aug()
    aug_s = build_strong_intensity_aug(use_mri_bias_aug=True)
    aug_sa = build_style_only_aug(use_mri_bias_aug=True)
    ds_mri_u = UniMatchUnlabeledDatasetStyle(idx_u, weak_aug=aug_w, strong_aug=aug_s, style_aug=aug_sa)

    loader_ct = DataLoader(
        ds_ct,
        batch_size=int(CFG["BATCH_CT"]),
        shuffle=True,
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        drop_last=True,
    )
    loader_mri_l = DataLoader(
        ds_mri_l,
        batch_size=int(CFG["BATCH_MRI_L"]),
        shuffle=True,
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        drop_last=True,
    )
    loader_mri_u = DataLoader(
        ds_mri_u,
        batch_size=int(CFG["BATCH_MRI_U"]),
        shuffle=True,
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        drop_last=True,
    )
    loader_val = DataLoader(
        ds_mri_test,
        batch_size=int(CFG["BATCH_MRI_L"]),
        shuffle=False,
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        drop_last=False,
    )
    loader_test = loader_val

    # model
    model = UnetSplitMultiV2(
        n_channels=int(CFG["N_CHANNELS"]),
        n_classes=int(CFG["N_CLASSES"]),
        proj_dim=int(CFG["PROJ_DIM"]),
        base_ch=32,
    ).to(device)

    ema_model: Optional[UnetSplitMulti] = None
    if bool(CFG.get("USE_EMA_TEACHER", False)):
        ema_model = copy.deepcopy(model).to(device)
        ema_model.eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(CFG["LR"]),
        weight_decay=float(CFG["WEIGHT_DECAY"]),
    )
    lr_lambda = build_warmup_cosine_lambda(
        int(CFG["EPOCHS"]),
        int(CFG["WARMUP_EPOCHS"]),
        float(CFG["LR"]),
        float(CFG["LR_MIN"]),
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

    for key in ["CONF_THRESH_PER_CLASS", "CONF_THRESH_PROTO_PER_CLASS", "PROTO_CLASS_WEIGHTS"]:
        vals = list(CFG.get(key, []))
        if len(vals) not in (0, int(CFG["N_CLASSES"])):
            raise ValueError(f"{key} must be empty or len == N_CLASSES ({CFG['N_CLASSES']}); got {len(vals)}")

    use_wandb = bool(CFG["W_USE"])
    if use_wandb:
        wandb.init(project=str(CFG["W_PROJECT"]), name=str(CFG["EXP_NAME"]), config=CFG)

    # prototype memory
    mem_src = torch.zeros((int(CFG["N_CLASSES"]), int(CFG["PROJ_DIM"])), device=device)
    mem_tgt = torch.zeros((int(CFG["N_CLASSES"]), int(CFG["PROJ_DIM"])), device=device)
    mem_src_valid = torch.zeros((int(CFG["N_CLASSES"]),), dtype=torch.bool, device=device)
    mem_tgt_valid = torch.zeros((int(CFG["N_CLASSES"]),), dtype=torch.bool, device=device)

    # resume
    start_epoch = 1
    best_val_fg = -1.0
    bad_count = 0
    global_step = 0

    resume = pick_resume_checkpoint(exp_dir)
    if resume is not None:
        print(f"[RESUME] {resume}")
        if bool(CFG["LOAD_WEIGHTS_ONLY"]):
            _ = load_ckpt(resume, model, ema_model, optimizer, scheduler, scaler, device, weights_only=True)
            print("[RESUME] LOAD_WEIGHTS_ONLY=True => weights only, restart from epoch=1.")
        else:
            ckpt = load_ckpt(resume, model, ema_model, optimizer, scheduler, scaler, device, weights_only=False)
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_val_fg = float(ckpt.get("best_val_fg", -1.0))
            bad_count = int(ckpt.get("bad_count", 0))
            global_step = int(ckpt.get("global_step", 0))
            if "mem_src" in ckpt:
                mem_src = ckpt["mem_src"].to(device)
            if "mem_tgt" in ckpt:
                mem_tgt = ckpt["mem_tgt"].to(device)
            if "mem_src_valid" in ckpt:
                mem_src_valid = ckpt["mem_src_valid"].to(device).bool()
            if "mem_tgt_valid" in ckpt:
                mem_tgt_valid = ckpt["mem_tgt_valid"].to(device).bool()
            print(f"[RESUME] epoch={start_epoch} best={best_val_fg:.4f} bad={bad_count} step={global_step}")

    patience = int(CFG["EARLYSTOP_PATIENCE"])
    best_epoch = -1

    for epoch in range(start_epoch, int(CFG["EPOCHS"]) + 1):
        print(f"\n===== Epoch {epoch}/{CFG['EPOCHS']} =====")
        print(f"LR now: {optimizer.param_groups[0]['lr']:.6g}")
        ep_unsup = _stage_enabled(epoch, "START_UNSUP_EPOCH")
        ep_style = ep_unsup and _stage_enabled(epoch, "START_STYLE_EPOCH")
        ep_mix = ep_unsup and _stage_enabled(epoch, "START_MIX_EPOCH")
        ep_proto = ep_unsup and _stage_enabled(epoch, "START_PROTO_EPOCH")
        print(
            f"Stage: unsup={int(ep_unsup)} "
            f"style={int(ep_style)} "
            f"mix={int(ep_mix)} "
            f"proto={int(ep_proto)}"
        )

        train_out, global_step, mem_src, mem_tgt, mem_src_valid, mem_tgt_valid = train_one_epoch_da_unimatch(
            model=model,
            ema_model=ema_model,
            loader_ct=loader_ct,
            loader_tl=loader_mri_l,
            loader_u=loader_mri_u,
            optimizer=optimizer,
            scaler=scaler,
            criterion_sup=criterion,
            device=device,
            num_classes=int(CFG["N_CLASSES"]),
            epoch=epoch,
            global_step=global_step,
            use_wandb=use_wandb,
            mem_src=mem_src,
            mem_tgt=mem_tgt,
            mem_src_valid=mem_src_valid,
            mem_tgt_valid=mem_tgt_valid,
        )
        if use_wandb:
            wandb_log_epoch("train", train_out, global_step, int(CFG["N_CLASSES"]))

        lr_now = float(optimizer.param_groups[0]["lr"])
        eval_model = ema_model if ema_model is not None else model
        val_out, global_step = eval_one_epoch(
            model=eval_model,
            loader=loader_val,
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
        if use_wandb:
            wandb_log_epoch("val", val_out, global_step, int(CFG["N_CLASSES"]))
            if len(val_out["overlays"]) > 0:
                wandb.log({"val/overlays": val_out["overlays"]}, step=global_step)
            wandb.log({"val/overlay_count_epoch": int(val_out.get("overlay_count", 0))}, step=global_step)

        test_out = None
        if bool(CFG["EVAL_TEST"]):
            test_out, global_step = eval_one_epoch(
                model=eval_model,
                loader=loader_test,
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
            if use_wandb and test_out is not None:
                wandb_log_epoch("test", test_out, global_step, int(CFG["N_CLASSES"]))
                if len(test_out["overlays"]) > 0:
                    wandb.log({"test/overlays": test_out["overlays"]}, step=global_step)
                wandb.log({"test/overlay_count_epoch": int(test_out.get("overlay_count", 0))}, step=global_step)

        scheduler.step()

        print(
            f"[Train] loss={train_out['total_loss']:.4f} | dice_fg_tl={train_out['dice_fg']:.4f} "
            f"| mask={train_out['mask_ratio_epoch']:.3f} | lam_u={train_out['lambda_u_epoch']:.2f}"
        )
        print(
            f"[Val]   loss={val_out['total_loss']:.4f} | dice_fg={val_out['dice_fg']:.4f} | dice_all={val_out['dice_all']:.4f}"
        )
        print(
            f"[Val]   dice_c7={val_out['dice_c7']:.4f} | dice_c6={val_out['dice_c6']:.4f} | dice_c5={val_out['dice_c5']:.4f}"
        )

        save_ckpt(
            exp_dir / "last.pt",
            model,
            ema_model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_val_fg,
            bad_count,
            global_step,
            mem_src=mem_src,
            mem_tgt=mem_tgt,
            mem_src_valid=mem_src_valid,
            mem_tgt_valid=mem_tgt_valid,
        )

        score = float(val_out["dice_fg"])
        if score > best_val_fg + 1e-6:
            best_val_fg = score
            best_epoch = epoch
            bad_count = 0
            save_ckpt(
                exp_dir / "best.pt",
                model,
                ema_model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_val_fg,
                bad_count,
                global_step,
                mem_src=mem_src,
                mem_tgt=mem_tgt,
                mem_src_valid=mem_src_valid,
                mem_tgt_valid=mem_tgt_valid,
            )
            print(f"[BEST] best dice_val_fg={best_val_fg:.4f} at epoch {best_epoch}")
        else:
            bad_count += 1
            print(f"[EarlyStop] no improvement ({bad_count}/{patience}) | best={best_val_fg:.4f} @ epoch {best_epoch}")

        if bad_count >= patience:
            print(f"\n[EARLY STOP] No improvement for {patience} epochs. Stop at epoch {epoch}.")
            break

    print("\n========== DONE ==========")
    print(f"Best dice_val_fg = {best_val_fg:.4f} at epoch {best_epoch}")
    print(f"Best checkpoint: {exp_dir.resolve() / 'best.pt'}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()