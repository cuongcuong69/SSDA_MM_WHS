# ssl_methods/UniMatch/train_unimatch_mmwhs_2d.py
# -*- coding: utf-8 -*-

from __future__ import annotations

import sys
import time
import math
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


import wandb

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# Dùng lại util đọc split json từ data/dataloader_2D.py
from data.dataloader_2D import _load_json

from ssl_methods.UniMatch.augmentations import (
    build_weak_aug,
    build_strong_intensity_aug,
    build_eval_aug,
)
from ssl_methods.UniMatch.datasets import (
    MMWHSSliceIndex,
    UniMatchLabeledDataset,
    UniMatchUnlabeledDataset,
)
from ssl_methods.UniMatch.model_split import UnetSplit
from ssl_methods.UniMatch.losses import DiceCELoss, masked_ce_loss
from ssl_methods.UniMatch.metrics import DiceMeterFiltered
from ssl_methods.UniMatch.cutmix import apply_cutmix_u
from ssl_methods.UniMatch.utils import (
    set_seed,
    AverageMeter,
    infinite_loader,
    sigmoid_rampup,
    softmax_confidence,
)

# =========================================================
# OVERLAY (giữ giống baseline)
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
# CONFIG (ĐÃ FIX SẠCH KÝ TỰ LẠ)
# =========================================================
CFG: Dict[str, Any] = {
    "EXP_NAME": "unimatch_2cases",
    "SEED": 0,

    "SPLIT_JSON": str(ROOT / "splits_seed0.json"),
    "PROCESSED_ROOT": str(ROOT / "data" / "processed"),

    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "AMP": True,

    "N_CHANNELS": 1,
    "N_CLASSES": 8,

    # batch
    "BATCH_L": 4,
    "BATCH_U": 4,
    "NUM_WORKERS": 0,
    "PIN_MEMORY": True,

    # train
    "EPOCHS": 70,
    "LR": 3e-4,
    "WEIGHT_DECAY": 1e-4,
    "LR_MIN": 1e-6,
    "WARMUP_EPOCHS": 5,

    # UniMatch
    "CONF_THRESH": 0.9,        # tau
    "LAMBDA_U_MAX": 1.0,        # weight unsup (sau ramp-up)
    "RAMPUP_EPOCHS": 10,        # ramp-up cho lambda_u

    "USE_CUTMIX": True,
    "CUTMIX_LAM": 0.5,

    "DROP_P": 0.5,              # Dropout2d(0.5) cho feature perturbation

    # supervised loss (giữ baseline)
    "W_CE": 1.0,
    "W_DICE": 1.0,
    "DICE_EXCLUDE_BG": True,

    # wandb
    "W_USE": True,
    "W_PROJECT": "SSL_MM_WHS_7C",

    # overlay
    "LOG_VAL_OVERLAYS": True,
    "LOG_TEST_OVERLAYS": True,
    "W_LOG_OVERLAY_MAX": 108,
    "OVERLAY_ONLY_FOREGROUND": True,

    # checkpoint/resume
    "SAVE_DIR": str(ROOT / "experiments" / "ssl_unimatch"),
    "AUTO_RESUME": False,
    "RESUME_PATH": "",
    "LOAD_WEIGHTS_ONLY": False,

    "EARLYSTOP_PATIENCE": 10,
    "EVAL_TEST": False,
}


# =========================================================
# LR scheduler warmup + cosine (epoch-based)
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
    obj = torch.load(str(path), map_location=device, weights_only=False)
    is_ckpt = isinstance(obj, dict) and ("model" in obj) and isinstance(obj["model"], dict)

    if weights_only:
        state = obj["model"] if is_ckpt else obj
        model.load_state_dict(state, strict=True)
        return {"epoch": 0, "best_val_fg": -1.0, "bad_count": 0, "global_step": 0}

    if not is_ckpt:
        raise RuntimeError("File có vẻ là weights-only (state_dict thuần) nên không resume full được.")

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
        print(f"[CẢNH BÁO] RESUME_PATH không tồn tại: {p}")

    if bool(CFG.get("AUTO_RESUME", False)):
        p2 = exp_dir / "last.pt"
        if p2.exists() and p2.is_file():
            return p2

    return None


# =========================================================
# WANDB HELPERS (giữ baseline + thêm ssl)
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

    # ssl epoch (nếu có)
    for k in ["sup_loss_epoch", "unsup_loss_epoch", "mask_ratio_epoch", "conf_mean_epoch", "lambda_u_epoch"]:
        if k in out:
            log[f"ssl/{prefix}_{k}"] = float(out[k])

    wandb.log(log, step=step)


# =========================================================
# TRAIN / EVAL
# =========================================================
def train_one_epoch_unimatch(
    model: UnetSplit,
    loader_l: DataLoader,
    loader_u: DataLoader,
    optimizer: optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    criterion_sup: DiceCELoss,
    device: torch.device,
    num_classes: int,
    epoch: int,
    global_step: int,
    use_wandb: bool,
) -> Tuple[Dict[str, float], int]:
    model.train()

    m_total = AverageMeter()
    m_sup = AverageMeter()
    m_unsup = AverageMeter()
    m_mask = AverageMeter()
    m_conf = AverageMeter()

    meter_sup = DiceMeterFiltered(num_classes)

    it_l = infinite_loader(loader_l)
    it_u = infinite_loader(loader_u)

    steps_per_epoch = min(len(loader_l), len(loader_u))
    pbar = tqdm(range(steps_per_epoch), desc=f"[Train-SSL] Epoch {epoch}", leave=False)
    t0 = time.time()

    drop = nn.Dropout2d(p=float(CFG["DROP_P"]))

    # ramp-up lambda_u theo epoch
    lam_u = float(CFG["LAMBDA_U_MAX"]) * sigmoid_rampup(epoch, int(CFG["RAMPUP_EPOCHS"]))

    for _ in pbar:
        b_l = next(it_l)
        b_u = next(it_u)

        img_l = b_l["image"].to(device, non_blocking=True)
        mask_l = b_l["mask"].to(device, non_blocking=True).long()

        x_w = b_u["x_w"].to(device, non_blocking=True)
        x_s1 = b_u["x_s1"].to(device, non_blocking=True)
        x_s2 = b_u["x_s2"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", enabled=(scaler is not None)):
            # ---------------- supervised ----------------
            logits_l = model(img_l)
            sup = criterion_sup(logits_l, mask_l)
            loss_sup = sup["total"]

            # ---------------- unlabeled: weak + feature perturb ----------------
            x5, skips = model.forward_encoder(x_w)
            logits_w = model.forward_decoder(x5, skips)            # weak prediction
            logits_fp = model.forward_decoder(drop(x5), skips)     # feature-perturb prediction

            with torch.no_grad():
                conf_w = softmax_confidence(logits_w)              # (B,H,W)
                pseudo_w = torch.argmax(logits_w, dim=1)           # (B,H,W)
                mask_conf = conf_w >= float(CFG["CONF_THRESH"])    # bool

            # ---------------- strong streams ----------------
            if bool(CFG["USE_CUTMIX"]):
                x_s1, pseudo_s1, conf_s1 = apply_cutmix_u(
                    x_s1, pseudo_w, conf_w, lam=float(CFG["CUTMIX_LAM"])
                )
                x_s2, pseudo_s2, conf_s2 = apply_cutmix_u(
                    x_s2, pseudo_w, conf_w, lam=float(CFG["CUTMIX_LAM"])
                )
                mask_s1 = conf_s1 >= float(CFG["CONF_THRESH"])
                mask_s2 = conf_s2 >= float(CFG["CONF_THRESH"])
            else:
                pseudo_s1, pseudo_s2 = pseudo_w, pseudo_w
                mask_s1, mask_s2 = mask_conf, mask_conf

            logits_s1 = model(x_s1)
            logits_s2 = model(x_s2)

            loss_u_s1 = masked_ce_loss(logits_s1, pseudo_s1, mask_s1)
            loss_u_s2 = masked_ce_loss(logits_s2, pseudo_s2, mask_s2)
            loss_u_fp = masked_ce_loss(logits_fp, pseudo_w, mask_conf)

            # weighting theo kiểu repo: s1 0.25 + s2 0.25 + fp 0.5
            loss_unsup = (0.25 * loss_u_s1 + 0.25 * loss_u_s2 + 0.5 * loss_u_fp)

            # tổng loss (chia 2 để cân với baseline style)
            loss = (loss_sup + lam_u * loss_unsup) / 2.0

        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        # meters
        bs_l = img_l.size(0)
        bs_u = x_w.size(0)

        m_total.update(float(loss.item()), bs_l)
        m_sup.update(float(loss_sup.item()), bs_l)
        m_unsup.update(float(loss_unsup.item()), bs_u)

        # mask/conf stats
        denom = float(mask_conf.numel())
        used = float(mask_conf.float().sum().item())
        mask_ratio = used / max(1.0, denom)
        conf_mean = float(conf_w.mean().item())
        m_mask.update(mask_ratio, 1)
        m_conf.update(conf_mean, 1)

        meter_sup.update(logits_l.detach(), mask_l)

        # step log
        if use_wandb:
            lr_now = float(optimizer.param_groups[0]["lr"])
            dice_step_meter = DiceMeterFiltered(num_classes)
            dice_step_meter.update(logits_l.detach(), mask_l)
            d = dice_step_meter.compute()
            dpc = d["dice_pc"]

            log: Dict[str, Any] = {
                "lr": lr_now,
                "train/total_loss_step": float(loss.item()),
                "train/sup_loss_step": float(loss_sup.item()),
                "ssl/unsup_loss_step": float(loss_unsup.item()),
                "ssl/lambda_u_step": float(lam_u),
                "ssl/mask_ratio_step": float(mask_ratio),
                "ssl/conf_mean_step": float(conf_mean),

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
                "sup": f"{m_sup.avg:.3f}",
                "unsup": f"{m_unsup.avg:.3f}",
                "mask": f"{m_mask.avg:.3f}",
                "lam_u": f"{lam_u:.2f}",
            }
        )

    # epoch summary (dice trên labeled stream)
    m = meter_sup.compute()
    dpc = m["dice_pc"]

    out: Dict[str, float] = {
        "total_loss": m_total.avg,
        "ce_loss": float("nan"),
        "dice_loss": float("nan"),
        "dice_all": float(m["dice_all"]),
        "dice_fg": float(m["dice_fg"]),
        "slices_used": float(m["slices_used"]),
        "slices_total": float(m["slices_total"]),
        "time_sec": time.time() - t0,

        # ssl epoch
        "sup_loss_epoch": m_sup.avg,
        "unsup_loss_epoch": m_unsup.avg,
        "mask_ratio_epoch": m_mask.avg,
        "conf_mean_epoch": m_conf.avg,
        "lambda_u_epoch": lam_u,
    }
    for c in range(num_classes):
        out[f"dice_c{c}"] = float(dpc[c].item())

    return out, global_step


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

        # step eval log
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

    print("========== UNIMATCH (MM-WHS 2D) ==========")
    print(f"Thiết bị: {device}")
    print(f"Split JSON: {CFG['SPLIT_JSON']}")
    print(f"Processed root: {CFG['PROCESSED_ROOT']}")
    print(f"Lưu vào: {exp_dir.resolve()}")
    print("-----------------------------------------")

    split = _load_json(Path(CFG["SPLIT_JSON"]))
    mri_labeled_ids = split["MRI"]["labeled"]
    mri_unlabeled_ids = split["MRI"]["unlabeled"]
    mri_test_ids = split["MRI"]["test"]

    # augmentations
    aug_w = build_weak_aug()
    aug_s = build_strong_intensity_aug(use_mri_bias_aug=True)
    aug_eval = build_eval_aug()

    # datasets/index
    idx_l = MMWHSSliceIndex(Path(CFG["PROCESSED_ROOT"]), "MRI", mri_labeled_ids, with_label=True)
    idx_u = MMWHSSliceIndex(Path(CFG["PROCESSED_ROOT"]), "MRI", mri_unlabeled_ids, with_label=False)
    idx_test = MMWHSSliceIndex(Path(CFG["PROCESSED_ROOT"]), "MRI", mri_test_ids, with_label=True)

    ds_l = UniMatchLabeledDataset(idx_l, weak_aug=aug_w)
    ds_u = UniMatchUnlabeledDataset(idx_u, weak_aug=aug_w, strong_aug=aug_s)
    ds_val = UniMatchLabeledDataset(idx_test, weak_aug=aug_eval)  # eval: không aug
    ds_test = ds_val

    loader_l = DataLoader(
        ds_l,
        batch_size=int(CFG["BATCH_L"]),
        shuffle=True,
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        drop_last=True,
    )
    loader_u = DataLoader(
        ds_u,
        batch_size=int(CFG["BATCH_U"]),
        shuffle=True,
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        drop_last=True,
    )
    loader_val = DataLoader(
        ds_val,
        batch_size=int(CFG["BATCH_L"]),
        shuffle=False,
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        drop_last=False,
    )
    loader_test = DataLoader(
        ds_test,
        batch_size=int(CFG["BATCH_L"]),
        shuffle=False,
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        drop_last=False,
    )

    # model
    model = UnetSplit(n_channels=int(CFG["N_CHANNELS"]), n_classes=int(CFG["N_CLASSES"])).to(device)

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

    # amp
    use_amp = bool(CFG["AMP"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    # wandb
    use_wandb = bool(CFG["W_USE"])
    if use_wandb:
        wandb.init(project=str(CFG["W_PROJECT"]), name=str(CFG["EXP_NAME"]), config=CFG)

    # resume
    start_epoch = 1
    best_val_fg = -1.0
    bad_count = 0
    global_step = 0

    resume = pick_resume_checkpoint(exp_dir)
    if resume is not None:
        print(f"[RESUME] {resume}")
        if bool(CFG["LOAD_WEIGHTS_ONLY"]):
            _ = load_ckpt(resume, model, optimizer, scheduler, scaler, device, weights_only=True)
            print("[RESUME] LOAD_WEIGHTS_ONLY=True => chỉ load weight model, train lại từ epoch=1.")
        else:
            ckpt = load_ckpt(resume, model, optimizer, scheduler, scaler, device, weights_only=False)
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_val_fg = float(ckpt.get("best_val_fg", -1.0))
            bad_count = int(ckpt.get("bad_count", 0))
            global_step = int(ckpt.get("global_step", 0))
            print(f"[RESUME] epoch={start_epoch} best={best_val_fg:.4f} bad={bad_count} step={global_step}")

    patience = int(CFG["EARLYSTOP_PATIENCE"])
    best_epoch = -1

    # loop
    for epoch in range(start_epoch, int(CFG["EPOCHS"]) + 1):
        print(f"\n===== Epoch {epoch}/{CFG['EPOCHS']} =====")
        print(f"LR hiện tại: {optimizer.param_groups[0]['lr']:.6g}")

        train_out, global_step = train_one_epoch_unimatch(
            model=model,
            loader_l=loader_l,
            loader_u=loader_u,
            optimizer=optimizer,
            scaler=scaler,
            criterion_sup=criterion,
            device=device,
            num_classes=int(CFG["N_CLASSES"]),
            epoch=epoch,
            global_step=global_step,
            use_wandb=use_wandb,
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
            f"[Train] loss={train_out['total_loss']:.4f} | dice_fg={train_out['dice_fg']:.4f} "
            f"| mask={train_out['mask_ratio_epoch']:.3f} | lam_u={train_out['lambda_u_epoch']:.2f}"
        )
        print(
            f"[Val]   loss={val_out['total_loss']:.4f} | dice_fg={val_out['dice_fg']:.4f} | dice_all={val_out['dice_all']:.4f}"
        )

        # save last
        save_ckpt(exp_dir / "last.pt", model, optimizer, scheduler, scaler, epoch, best_val_fg, bad_count, global_step)

        # early stop by val dice_fg
        score = float(val_out["dice_fg"])
        if score > best_val_fg + 1e-6:
            best_val_fg = score
            best_epoch = epoch
            bad_count = 0
            save_ckpt(exp_dir / "best.pt", model, optimizer, scheduler, scaler, epoch, best_val_fg, bad_count, global_step)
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
