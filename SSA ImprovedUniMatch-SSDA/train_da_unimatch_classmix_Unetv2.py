# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
import time
import math
import random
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
from ssl_methods.UniMatch.utils import set_seed, AverageMeter, infinite_loader, sigmoid_rampup, softmax_confidence

from augmentations import (
    build_weak_aug,
    build_strong_intensity_aug,
    build_style_only_aug,
)
from datasets import MMWHSSliceIndex, UniMatchUnlabeledDatasetStyle
from model import UnetSplitMultiV2


# =========================================================
# CONFIG
# =========================================================
CFG: Dict[str, Any] = {
    "EXP_NAME": "da_unimatch_classmix_fda_unetsplitv2",
    "SEED": 0,

    "SPLIT_JSON": str(ROOT / "splits_seed0.json"),
    "PROCESSED_ROOT": str(ROOT / "data" / "processed"),

    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "AMP": True,

    "N_CHANNELS": 1,
    "N_CLASSES": 8,

    "BASE_CH": 32,
    "PROJ_DIM": 128,

    # batch
    "BATCH_CT": 4,
    "BATCH_MRI_L": 4,
    "BATCH_MRI_U": 4,
    "NUM_WORKERS": 0,
    "PIN_MEMORY": True,

    # train
    "EPOCHS": 100,
    "LR": 3e-4,
    "WEIGHT_DECAY": 1e-4,
    "LR_MIN": 1e-6,
    "WARMUP_EPOCHS": 5,

    # warmup and rampup for SSDA
    "WARMUP_SSDA_EPOCHS": 5,
    "RAMPUP_EPOCHS": 10,

    # losses
    "LAMBDA_T": 1.0, # supervised target loss
    "LAMBDA_U_MAX": 0.5, # unsupervised loss (consistency) max weight
    "LAMBDA_SA_MAX": 1.0, # style alignment max weight
    "LAMBDA_IA_MAX": 1.0, # inter-domain alignment max weight
    "LAMBDA_M_MAX": 0.5, # mix loss max weight

    # thresholds
    "CONF_THRESH": 0.9,
    "CONF_THRESH_PER_CLASS": [],
    "CONF_THRESH_PROTO": 0.95,
    "CONF_THRESH_PROTO_PER_CLASS": [],

    # bỏ background khỏi unsupervised / prototype pseudo mask
    "UNSUP_EXCLUDE_BG": False,
    "PROTO_UNSUP_EXCLUDE_BG": False,

    # feature perturbation
    "DROP_P": 0.5,

    # style alignment
    "STYLE_SCALE_WEIGHTS": [0.1, 0.2, 0.3, 0.2, 0.2],
    "STYLE_STOP_GRAD": True,

    # proto settings
    "MIN_PIXELS_PER_CLASS": 32,
    "ALPHA_S": 0.4,
    "ALPHA_M": 0.4,
    "ALPHA_T": 0.2,
    "BETA_T": 0.5,
    "BETA_U": 0.5,
    "PROTO_MOMENTUM": 0.9,
    "ALIGN_BG": True,

    # -------------------------------------------------
    # ablation: mix strategy
    # -------------------------------------------------
    "USE_MIX_LOSS": True,
    "MIX_MODE": "classmix",   # "none" / "cutmix" / "classmix"
    "MIX_START_EPOCH": 6,

    # -------------------------------------------------
    # CutMix (giữ để ablation)
    # -------------------------------------------------
    "CUTMIX_LAM": 0.5,
    "CUTMIX_ALPHA": 1.0,

    # -------------------------------------------------
    # ClassMix
    # -------------------------------------------------
    "CLASSMIX_FOREGROUND_ONLY": True,
    "CLASSMIX_MIN_CLASSES": 1,
    "CLASSMIX_MAX_CLASSES": 3,
    "CLASSMIX_MIN_PIXELS": 64,
    "CLASSMIX_USE_TARGET_LABELED": True,
    "CLASSMIX_USE_TARGET_UNLABELED": False,
    "CLASSMIX_CONF_THRESH": 0.9,

    # -------------------------------------------------
    # FDA nhẹ
    # -------------------------------------------------
    "USE_FDA": True,
    "FDA_APPLY_IN_MIX_ONLY": False, #
    "FDA_P": 0.2,
    "FDA_BETA_MIN": 0.01,
    "FDA_BETA_MAX": 0.02,

    # supervised loss
    "W_CE": 1.0,
    "W_DICE": 1.0,
    "DICE_EXCLUDE_BG": True,

    # wandb
    "W_USE": True,
    "W_PROJECT": "SSDA_MM_WHS_7C",

    # overlay
    "LOG_VAL_OVERLAYS": True,
    "LOG_TEST_OVERLAYS": True,
    "W_LOG_OVERLAY_MAX": 108,
    "OVERLAY_ONLY_FOREGROUND": True,

    # checkpoint/resume
    "SAVE_DIR": str(ROOT / "experiments" / "da_unimatch_ssda_tmp"),
    "AUTO_RESUME": False,
    "RESUME_PATH": "",
    "LOAD_WEIGHTS_ONLY": False,
    "EARLYSTOP_PATIENCE": 15,
    "EVAL_TEST": False,
}


# =========================================================
# OVERLAY
# =========================================================
COLOR_MAP = {
    0: (0, 0, 0),
    1: (255, 255, 0),
    2: (0, 128, 255),
    3: (0, 255, 0),
    4: (255, 0, 255),
    5: (255, 128, 0),
    6: (255, 0, 0),
    7: (0, 255, 255),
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
        return {"epoch": 0, "best_val_fg": -1.0, "bad_count": 0, "global_step": 0}

    if not is_ckpt:
        raise RuntimeError("Checkpoint looks like weights-only; cannot resume full state.")

    ckpt = obj
    model.load_state_dict(ckpt["model"], strict=True)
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


# =========================================================
# FDA
# =========================================================
def _fft_amplitude_mutate_torch(
    amp_src: torch.Tensor,
    amp_trg: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    _, _, h, w = amp_src.shape
    b = int(np.floor(min(h, w) * float(beta)))
    if b < 1:
        return amp_src

    amp_src = amp_src.clone()
    amp_src[:, :, :b, :b] = amp_trg[:, :, :b, :b]
    amp_src[:, :, h - b:h, :b] = amp_trg[:, :, h - b:h, :b]
    return amp_src


def _fda_source_to_target_torch(
    src: torch.Tensor,
    trg: torch.Tensor,
    beta_min: float = 0.01,
    beta_max: float = 0.05,
) -> torch.Tensor:
    assert src.ndim == 4 and trg.ndim == 4
    assert src.shape == trg.shape

    beta = random.uniform(float(beta_min), float(beta_max))

    fft_src = torch.fft.rfft2(src, dim=(-2, -1))
    fft_trg = torch.fft.rfft2(trg, dim=(-2, -1))

    amp_src = torch.abs(fft_src)
    pha_src = torch.angle(fft_src)
    amp_trg = torch.abs(fft_trg)

    amp_src_mut = _fft_amplitude_mutate_torch(amp_src, amp_trg, beta=beta)
    fft_src_mut = amp_src_mut * torch.exp(1j * pha_src)
    src_in_trg = torch.fft.irfft2(fft_src_mut, s=src.shape[-2:], dim=(-2, -1))

    return src_in_trg


def _maybe_apply_fda(
    xs: torch.Tensor,
    xt: torch.Tensor,
    p: float,
    beta_min: float,
    beta_max: float,
) -> Tuple[torch.Tensor, bool]:
    if random.random() > float(p):
        return xs, False

    b = xs.shape[0]
    if xt.shape[0] != b:
        if xt.shape[0] > b:
            xt_ref = xt[:b]
        else:
            rep = int(np.ceil(b / max(1, xt.shape[0])))
            xt_ref = xt.repeat(rep, 1, 1, 1)[:b]
    else:
        xt_ref = xt

    perm = torch.randperm(b, device=xs.device)
    xt_ref = xt_ref[perm]

    xs_fda = _fda_source_to_target_torch(
        xs,
        xt_ref,
        beta_min=float(beta_min),
        beta_max=float(beta_max),
    )
    return xs_fda, True


# =========================================================
# CLASSMIX
# =========================================================
def _build_classmix_mask(
    donor_label: torch.Tensor,
    num_classes: int,
    foreground_only: bool = True,
    min_classes: int = 1,
    max_classes: int = 3,
    min_pixels: int = 64,
) -> torch.Tensor:
    b, h, w = donor_label.shape
    device = donor_label.device
    out = torch.zeros((b, h, w), dtype=torch.bool, device=device)

    for i in range(b):
        cls_present = torch.unique(donor_label[i]).tolist()
        cls_present = [int(c) for c in cls_present if 0 <= int(c) < num_classes]

        if foreground_only:
            cls_present = [c for c in cls_present if c > 0]

        if len(cls_present) == 0:
            continue

        k_min = max(1, int(min_classes))
        k_max = max(k_min, int(max_classes))
        k_sel = random.randint(k_min, min(k_max, len(cls_present)))

        chosen = random.sample(cls_present, k_sel)
        mask_i = torch.zeros((h, w), dtype=torch.bool, device=device)
        for c in chosen:
            mask_i |= (donor_label[i] == c)

        if int(mask_i.sum().item()) < int(min_pixels):
            if foreground_only:
                mask_i = donor_label[i] > 0
            else:
                x1, y1, x2, y2 = _rand_bbox(h, w, lam=0.5)
                if x2 > x1 and y2 > y1:
                    mask_i[y1:y2, x1:x2] = True

        out[i] = mask_i

    return out


def _classmix(
    donor_x: torch.Tensor,
    donor_y: torch.Tensor,
    base_x: torch.Tensor,
    base_y: torch.Tensor,
    num_classes: int,
    foreground_only: bool = True,
    min_classes: int = 1,
    max_classes: int = 3,
    min_pixels: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mask_mix = _build_classmix_mask(
        donor_label=donor_y,
        num_classes=num_classes,
        foreground_only=foreground_only,
        min_classes=min_classes,
        max_classes=max_classes,
        min_pixels=min_pixels,
    )
    xmix = torch.where(mask_mix.unsqueeze(1), donor_x, base_x)
    ymix = torch.where(mask_mix, donor_y, base_y)
    return xmix, ymix, mask_mix


def _make_pseudo_label_for_mix(
    logits: torch.Tensor,
    tau: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    conf = softmax_confidence(logits)
    pseudo = torch.argmax(logits, dim=1)
    valid = conf >= float(tau)
    return pseudo, valid


# =========================================================
# PROTOTYPES
# =========================================================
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


def _cosine_proto_loss(a: torch.Tensor, b: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if not bool(valid.any().item()):
        return torch.tensor(0.0, device=a.device)
    a_n = F.normalize(a[valid], dim=1)
    b_n = F.normalize(b[valid], dim=1)
    cos = (a_n * b_n).sum(dim=1)
    return (1.0 - cos).mean()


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
        "unsup_loss_epoch",
        "style_loss_epoch",
        "inter_loss_epoch",
        "mix_loss_epoch",
        "mask_ratio_epoch",
        "mask_ratio_fg_epoch",
        "pseudo_fg_ratio_epoch",
        "conf_mean_epoch",
        "lambda_u_epoch",
        "lambda_sa_epoch",
        "lambda_ia_epoch",
        "lambda_m_epoch",
        "mix_ratio_epoch",
        "fda_applied_ratio_epoch",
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
    model: UnetSplitMultiV2,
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

    m_total = AverageMeter()
    m_sup_s = AverageMeter()
    m_sup_t = AverageMeter()
    m_unsup = AverageMeter()
    m_style = AverageMeter()
    m_inter = AverageMeter()
    m_mix = AverageMeter()
    m_mask = AverageMeter()
    m_mask_fg = AverageMeter()
    m_pseudo_fg = AverageMeter()
    m_conf = AverageMeter()
    m_mix_ratio = AverageMeter()
    m_fda_ratio = AverageMeter()

    meter_ct = DiceMeterFiltered(num_classes)
    meter_tl = DiceMeterFiltered(num_classes)

    it_ct = infinite_loader(loader_ct)
    it_tl = infinite_loader(loader_tl)
    it_u = infinite_loader(loader_u)

    steps_per_epoch = min(len(loader_ct), len(loader_tl), len(loader_u))
    pbar = tqdm(range(steps_per_epoch), desc=f"[Train-SSDA] Epoch {epoch}", leave=False)
    t0 = time.time()

    drop = nn.Dropout2d(p=float(CFG["DROP_P"]))

    lam_u = _ramp_weight(epoch, int(CFG["WARMUP_SSDA_EPOCHS"]), int(CFG["RAMPUP_EPOCHS"]), float(CFG["LAMBDA_U_MAX"]))
    lam_sa = _ramp_weight(epoch, int(CFG["WARMUP_SSDA_EPOCHS"]), int(CFG["RAMPUP_EPOCHS"]), float(CFG["LAMBDA_SA_MAX"]))
    lam_ia = _ramp_weight(epoch, int(CFG["WARMUP_SSDA_EPOCHS"]), int(CFG["RAMPUP_EPOCHS"]), float(CFG["LAMBDA_IA_MAX"]))
    lam_m = _ramp_weight(epoch, int(CFG["WARMUP_SSDA_EPOCHS"]), int(CFG["RAMPUP_EPOCHS"]), float(CFG["LAMBDA_M_MAX"]))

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

        img_ct_sup = img_ct
        fda_applied = 0.0
        if bool(CFG.get("USE_FDA", False)) and (not bool(CFG.get("FDA_APPLY_IN_MIX_ONLY", True))):
            img_ct_sup, applied = _maybe_apply_fda(
                img_ct,
                img_tl,
                p=float(CFG.get("FDA_P", 0.8)),
                beta_min=float(CFG.get("FDA_BETA_MIN", 0.01)),
                beta_max=float(CFG.get("FDA_BETA_MAX", 0.05)),
            )
            fda_applied = 1.0 if applied else 0.0

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", enabled=(scaler is not None)):
            logits_ct, feat_ct = model(img_ct_sup, return_proto=True)
            logits_tl, feat_tl = model(img_tl, return_proto=True)
            sup_ct = criterion_sup(logits_ct, mask_ct)
            sup_tl = criterion_sup(logits_tl, mask_tl)
            loss_sup_s = sup_ct["total"]
            loss_sup_t = sup_tl["total"]

            loss_uni = torch.tensor(0.0, device=device)
            loss_style = torch.tensor(0.0, device=device)
            loss_inter = torch.tensor(0.0, device=device)
            loss_mix = torch.tensor(0.0, device=device)

            mask_ratio = 0.0
            mask_ratio_fg = 0.0
            pseudo_fg_ratio = 0.0
            conf_mean = 0.0
            mix_ratio = 0.0

            if epoch > int(CFG["WARMUP_SSDA_EPOCHS"]):
                x5, skips = model.forward_encoder(x_w)
                logits_w, feats_w_multi, feat_w = model.forward_decoder(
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
                    conf_w = softmax_confidence(logits_w)
                    pseudo_w = torch.argmax(logits_w, dim=1)

                    mask_u = _classwise_mask(conf_w, pseudo_w, tau_vec)
                    if bool(CFG.get("UNSUP_EXCLUDE_BG", True)):
                        mask_u = mask_u & (pseudo_w > 0)

                    mask_proto = _classwise_mask(conf_w, pseudo_w, tau_proto_vec)
                    if bool(CFG.get("PROTO_UNSUP_EXCLUDE_BG", True)):
                        mask_proto = mask_proto & (pseudo_w > 0)

                logits_s1 = model(x_s1)
                logits_s2 = model(x_s2)

                loss_u_s1 = masked_ce_loss(logits_s1, pseudo_w, mask_u)
                loss_u_s2 = masked_ce_loss(logits_s2, pseudo_w, mask_u)
                loss_u_fp = masked_ce_loss(logits_fp, pseudo_w, mask_u)
                loss_uni = (loss_u_s1 + loss_u_s2 + loss_u_fp) / 3.0

                logits_u, feats_u_multi = model(x_u, return_multi_scale=True)
                logits_sa, feats_sa_multi = model(x_sa, return_multi_scale=True)

                loss_style_val = []
                ws = list(CFG["STYLE_SCALE_WEIGHTS"])
                if len(ws) != len(feats_u_multi):
                    ws = [1.0 for _ in range(len(feats_u_multi))]
                for fw, fsa, w in zip(feats_u_multi, feats_sa_multi, ws):
                    if bool(CFG["STYLE_STOP_GRAD"]):
                        fw = fw.detach()
                    loss_style_val.append(float(w) * ((fw - fsa) ** 2).mean())
                loss_style = torch.stack(loss_style_val).sum() if len(loss_style_val) > 0 else torch.tensor(0.0, device=device)

                do_mix = bool(CFG.get("USE_MIX_LOSS", True)) and (epoch >= int(CFG.get("MIX_START_EPOCH", 1)))
                xmix = None
                ymix = None
                feat_mix = None

                if do_mix:
                    mix_mode = str(CFG.get("MIX_MODE", "classmix")).lower().strip()

                    x_donor = img_ct_sup
                    y_donor = mask_ct
                    x_base = img_tl
                    y_base = mask_tl

                    use_target_unlabeled = bool(CFG.get("CLASSMIX_USE_TARGET_UNLABELED", False))
                    use_target_labeled = bool(CFG.get("CLASSMIX_USE_TARGET_LABELED", True))

                    if use_target_unlabeled:
                        with torch.no_grad():
                            logits_u_for_mix = model(x_w)
                            pseudo_u_mix, valid_u_mix = _make_pseudo_label_for_mix(
                                logits_u_for_mix,
                                tau=float(CFG.get("CLASSMIX_CONF_THRESH", CFG["CONF_THRESH"])),
                            )
                            pseudo_u_mix = torch.where(valid_u_mix, pseudo_u_mix, torch.zeros_like(pseudo_u_mix))
                        x_base = x_w
                        y_base = pseudo_u_mix
                    elif use_target_labeled:
                        x_base = img_tl
                        y_base = mask_tl

                    if bool(CFG.get("USE_FDA", False)) and bool(CFG.get("FDA_APPLY_IN_MIX_ONLY", True)):
                        x_donor, applied = _maybe_apply_fda(
                            x_donor,
                            x_base,
                            p=float(CFG.get("FDA_P", 0.8)),
                            beta_min=float(CFG.get("FDA_BETA_MIN", 0.01)),
                            beta_max=float(CFG.get("FDA_BETA_MAX", 0.05)),
                        )
                        fda_applied = 1.0 if applied else 0.0

                    if mix_mode == "none":
                        loss_mix = torch.tensor(0.0, device=device)

                    elif mix_mode == "cutmix":
                        alpha = float(CFG.get("CUTMIX_ALPHA", 0.0))
                        if alpha > 0:
                            lam = float(np.random.beta(alpha, alpha))
                        else:
                            lam = float(CFG.get("CUTMIX_LAM", 0.5))

                        xmix, ymix = _rand_cutmix(
                            x_donor,
                            y_donor,
                            x_base,
                            y_base,
                            lam=lam,
                        )
                        mix_ratio = float((ymix != y_base).float().mean().item())
                        logits_mix, feat_mix = model(xmix, return_proto=True)
                        loss_mix = criterion_sup(logits_mix, ymix)["total"]

                    elif mix_mode == "classmix":
                        xmix, ymix, mask_cm = _classmix(
                            donor_x=x_donor,
                            donor_y=y_donor,
                            base_x=x_base,
                            base_y=y_base,
                            num_classes=num_classes,
                            foreground_only=bool(CFG.get("CLASSMIX_FOREGROUND_ONLY", True)),
                            min_classes=int(CFG.get("CLASSMIX_MIN_CLASSES", 1)),
                            max_classes=int(CFG.get("CLASSMIX_MAX_CLASSES", 3)),
                            min_pixels=int(CFG.get("CLASSMIX_MIN_PIXELS", 64)),
                        )
                        mix_ratio = float(mask_cm.float().mean().item())
                        logits_mix, feat_mix = model(xmix, return_proto=True)
                        loss_mix = criterion_sup(logits_mix, ymix)["total"]

                    else:
                        raise ValueError(f"Unsupported MIX_MODE={mix_mode}")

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
                if feat_mix is not None and ymix is not None:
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

                loss_inter_1 = _cosine_proto_loss(proto_src_side, mem_tgt, valid_src_align & mem_tgt_valid_align)
                loss_inter_2 = _cosine_proto_loss(mem_src, proto_tgt_side, mem_src_valid_align & valid_tgt_align)
                loss_inter = 0.5 * (loss_inter_1 + loss_inter_2)

                denom_all = float(mask_u.numel())
                used_all = float(mask_u.float().sum().item())
                mask_ratio = used_all / max(1.0, denom_all)

                pred_fg = (pseudo_w > 0)
                pred_fg_num = float(pred_fg.float().sum().item())
                used_fg = float((mask_u & pred_fg).float().sum().item())
                mask_ratio_fg = used_fg / max(1.0, pred_fg_num)
                pseudo_fg_ratio = pred_fg_num / max(1.0, denom_all)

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

        bs_ct = img_ct.size(0)
        bs_tl = img_tl.size(0)
        m_total.update(float(loss.item()), bs_ct)
        m_sup_s.update(float(loss_sup_s.item()), bs_ct)
        m_sup_t.update(float(loss_sup_t.item()), bs_tl)
        m_unsup.update(float(loss_uni.item()), bs_tl)
        m_style.update(float(loss_style.item()), bs_tl)
        m_inter.update(float(loss_inter.item()), bs_tl)
        m_mix.update(float(loss_mix.item()), bs_tl)
        m_mask.update(float(mask_ratio), 1)
        m_mask_fg.update(float(mask_ratio_fg), 1)
        m_pseudo_fg.update(float(pseudo_fg_ratio), 1)
        m_conf.update(float(conf_mean), 1)
        m_mix_ratio.update(float(mix_ratio), 1)
        m_fda_ratio.update(float(fda_applied), 1)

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
                "ssda/unsup_loss_step": float(loss_uni.item()),
                "ssda/style_loss_step": float(loss_style.item()),
                "ssda/inter_loss_step": float(loss_inter.item()),
                "ssda/mix_loss_step": float(loss_mix.item()),
                "ssda/lambda_u_step": float(lam_u),
                "ssda/lambda_sa_step": float(lam_sa),
                "ssda/lambda_ia_step": float(lam_ia),
                "ssda/lambda_m_step": float(lam_m),
                "ssda/mask_ratio_step": float(mask_ratio),
                "ssda/mask_ratio_fg_step": float(mask_ratio_fg),
                "ssda/pseudo_fg_ratio_step": float(pseudo_fg_ratio),
                "ssda/conf_mean_step": float(conf_mean),
                "ssda/mix_ratio_step": float(mix_ratio),
                "ssda/fda_applied_step": float(fda_applied),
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
                "mask_all": f"{m_mask.avg:.3f}",
                "mask_fg": f"{m_mask_fg.avg:.3f}",
                "mix": f"{m_mix_ratio.avg:.3f}",
                "fda": f"{m_fda_ratio.avg:.2f}",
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
        "unsup_loss_epoch": m_unsup.avg,
        "style_loss_epoch": m_style.avg,
        "inter_loss_epoch": m_inter.avg,
        "mix_loss_epoch": m_mix.avg,
        "mask_ratio_epoch": m_mask.avg,
        "mask_ratio_fg_epoch": m_mask_fg.avg,
        "pseudo_fg_ratio_epoch": m_pseudo_fg.avg,
        "conf_mean_epoch": m_conf.avg,
        "mix_ratio_epoch": m_mix_ratio.avg,
        "fda_applied_ratio_epoch": m_fda_ratio.avg,
        "lambda_u_epoch": lam_u,
        "lambda_sa_epoch": lam_sa,
        "lambda_ia_epoch": lam_ia,
        "lambda_m_epoch": lam_m,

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

    print("========== DA-UniMatch (SSDA CT->MRI) ==========")
    print(f"Device: {device}")
    print(f"Split JSON: {CFG['SPLIT_JSON']}")
    print(f"Processed root: {CFG['PROCESSED_ROOT']}")
    print(f"Save dir: {exp_dir.resolve()}")
    print("-------------------------------------------------")

    split = _load_json(Path(CFG["SPLIT_JSON"]))
    ct_train_ids = split["CT"]["train"]
    _ = split["CT"]["val"]
    mri_labeled_ids = split["MRI"]["labeled"]
    mri_unlabeled_ids = split["MRI"]["unlabeled"]
    mri_test_ids = split["MRI"]["test"]

    ct_aug = build_train_aug(is_mri=False, use_mri_bias_aug=False)
    mri_aug = build_train_aug(is_mri=True, use_mri_bias_aug=True)
    eval_aug = build_val_aug()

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

    model = UnetSplitMultiV2(
        n_channels=int(CFG["N_CHANNELS"]),
        n_classes=int(CFG["N_CLASSES"]),
        proj_dim=int(CFG["PROJ_DIM"]),
    base_ch=int(CFG["BASE_CH"]),
    ).to(device)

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

    use_wandb = bool(CFG["W_USE"])
    if use_wandb:
        wandb.init(project=str(CFG["W_PROJECT"]), name=str(CFG["EXP_NAME"]), config=CFG)

    mem_src = torch.zeros((int(CFG["N_CLASSES"]), int(CFG["PROJ_DIM"])), device=device)
    mem_tgt = torch.zeros((int(CFG["N_CLASSES"]), int(CFG["PROJ_DIM"])), device=device)
    mem_src_valid = torch.zeros((int(CFG["N_CLASSES"]),), dtype=torch.bool, device=device)
    mem_tgt_valid = torch.zeros((int(CFG["N_CLASSES"]),), dtype=torch.bool, device=device)

    start_epoch = 1
    best_val_fg = -1.0
    bad_count = 0
    global_step = 0

    resume = pick_resume_checkpoint(exp_dir)
    if resume is not None:
        print(f"[RESUME] {resume}")
        if bool(CFG["LOAD_WEIGHTS_ONLY"]):
            _ = load_ckpt(resume, model, optimizer, scheduler, scaler, device, weights_only=True)
            print("[RESUME] LOAD_WEIGHTS_ONLY=True => weights only, restart from epoch=1.")
        else:
            ckpt = load_ckpt(resume, model, optimizer, scheduler, scaler, device, weights_only=False)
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

        train_out, global_step, mem_src, mem_tgt, mem_src_valid, mem_tgt_valid = train_one_epoch_da_unimatch(
            model=model,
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
        val_out, global_step = eval_one_epoch(
            model=model,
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
                model=model,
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
            f"| mask_all={train_out['mask_ratio_epoch']:.3f} | mask_fg={train_out['mask_ratio_fg_epoch']:.3f} "
            f"| pseudo_fg={train_out['pseudo_fg_ratio_epoch']:.3f} | mix={train_out['mix_ratio_epoch']:.3f} "
            f"| fda={train_out['fda_applied_ratio_epoch']:.2f} | lam_u={train_out['lambda_u_epoch']:.2f}"
        )
        print(
            f"[Val]   loss={val_out['total_loss']:.4f} | dice_fg={val_out['dice_fg']:.4f} | dice_all={val_out['dice_all']:.4f}"
        )

        save_ckpt(
            exp_dir / "last.pt",
            model,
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
