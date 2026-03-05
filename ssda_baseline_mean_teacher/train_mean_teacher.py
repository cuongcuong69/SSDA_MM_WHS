# ssda baseline mean teacher/train_mean_teacher.py
# -*- coding: utf-8 -*-

"""
SSDA BASELINE: MEAN TEACHER (CT -> MRI) cho MM-WHS 2D

FIX quan trọng so với bản bạn gửi:
1) FIX BUG unlabeled weak/strong KHÁC ẢNH:
   - Chỉ dùng 1 loader unlabeled (key: "mri_unlabeled") trả về 2 view CÙNG 1 sample:
       batch["image_w"]  (weak -> teacher)
       batch["image_s"]  (strong -> student)
   - Không còn dùng 2 iterator it_mri_unw / it_mri_uns.

2) Thêm LOG để check bug + debug:
   - Log "debug/unlab_id0" (vol_id/slice của sample đầu) trong vài step đầu mỗi epoch
   - Log thời gian data/iter để biết nghẽn I/O/augment (time/data_sec_step, time/iter_sec_step)
   - Log %pixel pseudo dùng: mask_used_ratio, conf_mean, conf_used_mean
   - Cảnh báo collapse: mask_used_ratio < 1% sau warm-up một vài epoch

3) Giữ style code + log giống baseline của bạn, chỉ thêm log mới.

Chạy:
python "ssda baseline mean teacher/train_mean_teacher.py"
"""

from __future__ import annotations

import sys
import time
import math
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

# wandb (optional) - giữ giống baseline của bạn
import wandb
_HAS_WANDB = True

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from models.unet import Unet

from ssda_baseline_mean_teacher.utils import (
    set_seed, AverageMeter, infinite_loader, sigmoid_rampup, get_lr
)
from ssda_baseline_mean_teacher.ema import ema_update
from ssda_baseline_mean_teacher.losses import (
    DiceCELoss, masked_ce_with_logits, pseudo_from_teacher
)
from ssda_baseline_mean_teacher.loaders_mean_teacher import (
    make_mean_teacher_loaders_from_split_json
)


# ============================================================
# CONFIG
# ============================================================
CFG: Dict[str, Any] = {
    "EXP_NAME": "mean_teacher_ssda_v1_fixed",
    "SEED": 0,

    "SPLIT_JSON": str(ROOT / "splits_seed0.json"),
    "PROCESSED_ROOT": str(ROOT / "data" / "processed"),

    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "AMP": True,

    "N_CHANNELS": 1,
    "N_CLASSES": 5,

    "BATCH_SIZE": 4,
    "NUM_WORKERS": 0,          # bạn có thể tăng 2-4 để nhanh hơn
    "PIN_MEMORY": True,

    "EPOCHS": 50,
    "WARMUP_EPOCHS": 5,          # 10–20% epoch
    "UNSUP_RAMP_EPOCHS": 15,      # ramp-up lambda_unsup sau warmup
    "LAMBDA_UNSUP_MAX": 1.0,

    "LR_BASE": 3e-4,
    "LR_MIN": 1e-6,
    "WEIGHT_DECAY": 1e-4,
    "WARMUP_LR_EPOCHS": 3,        # warmup LR cho cosine

    # Mean teacher
    "EMA_DECAY": 0.99,            # 0.99 / 0.995 / 0.999
    "TAU": 0.7,                  # 0.7–0.9

    # Loss weights supervised (giống baseline)
    "W_CE": 1.0,
    "W_DICE": 1.0,
    "DICE_EXCLUDE_BG": True,

    # Data aug
    "USE_MRI_BIAS_AUG": True,

    # Val/Test
    "EVAL_TEST": False,

    # wandb
    "W_USE": True,
    "W_PROJECT": "SSDA_MM_WHS",

    # overlays
    "LOG_VAL_OVERLAYS": True,
    "LOG_TEST_OVERLAYS": True,
    "W_LOG_OVERLAY_MAX": 100,
    "OVERLAY_ONLY_FOREGROUND": True,

    # checkpoint
    "SAVE_DIR": str(ROOT / "experiments" / "mean_teacher_ssda"),
    "AUTO_RESUME": False,
    "RESUME_PATH": "../experiments/mean_teacher_ssda/mean_teacher_ssda_v1_fixed/best.pt",
    "LOAD_WEIGHTS_ONLY": False,

    "EARLYSTOP_PATIENCE": 10,

    # debug/log
    "DEBUG_STEPS": 3,              # log vài step đầu mỗi epoch để check ID unlabeled
    "LOG_TIME_BREAKDOWN": True,    # log time/data + time/iter
}


# ============================================================
# METRICS: DICE FILTERED (GIỐNG baseline bạn)
# ============================================================
class DiceMeterFiltered:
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

        pred = torch.argmax(logits, dim=1)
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
    m = DiceMeterFiltered(num_classes)
    m.update(logits, target)
    return m.compute()


# ============================================================
# LR SCHEDULER: WARMUP + COSINE (epoch-based)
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
# OVERLAY (WANDB) - giữ giống baseline của bạn
# ============================================================
COLOR_MAP = {
    0: (0, 0, 0),
    1: (255, 0, 0),
    2: (0, 255, 0),
    3: (0, 128, 255),
    4: (255, 255, 0),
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
# CHECKPOINT
# ============================================================
def save_ckpt(
    path: Path,
    student: nn.Module,
    teacher: nn.Module,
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
            "student": student.state_dict(),
            "teacher": teacher.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
        },
        str(path),
    )


def load_ckpt(
    path: Path,
    student: nn.Module,
    teacher: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler._LRScheduler,
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device,
    weights_only: bool = False,
) -> Dict[str, Any]:
    obj = torch.load(str(path), map_location=device, weights_only=False)

    is_checkpoint_dict = isinstance(obj, dict) and ("student" in obj) and ("teacher" in obj)

    if weights_only:
        if is_checkpoint_dict:
            student.load_state_dict(obj["student"], strict=True)
            teacher.load_state_dict(obj["teacher"], strict=True)
        else:
            student.load_state_dict(obj, strict=True)
            teacher.load_state_dict(obj, strict=True)
        return {"epoch": 0, "best_val_fg": -1.0, "bad_count": 0, "global_step": 0}

    if not is_checkpoint_dict:
        raise RuntimeError(
            f"File {path} có vẻ là weights-only, không thể resume FULL. "
            f"Hãy đặt weights_only=True hoặc dùng last.pt/best.pt đúng format."
        )

    ckpt = obj
    student.load_state_dict(ckpt["student"], strict=True)
    teacher.load_state_dict(ckpt["teacher"], strict=True)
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
        print(f"[CẢNH BÁO] RESUME_PATH không tồn tại: {p}. Sẽ bỏ qua và train từ đầu (hoặc AUTO_RESUME nếu bật).")

    if bool(CFG.get("AUTO_RESUME", False)):
        p2 = exp_dir / "last.pt"
        if p2.exists() and p2.is_file():
            return p2

    return None


# ============================================================
# WANDB LOG HELPERS (GIỐNG baseline + thêm log unsup)
# ============================================================
def wandb_log_step_train(log_dict: Dict[str, Any], step: int) -> None:
    wandb.log(log_dict, step=step)


def wandb_log_epoch(prefix: str, out: Dict[str, Any], step: int, num_classes: int) -> None:
    log: Dict[str, Any] = {
        f"{prefix}/total_loss_epoch": float(out["total_loss"]),
        f"{prefix}/sup_ct_loss_epoch": float(out["sup_ct_loss"]),
        f"{prefix}/sup_mri_loss_epoch": float(out["sup_mri_loss"]),
        f"{prefix}/unsup_loss_epoch": float(out["unsup_loss"]),
        f"{prefix}/lambda_unsup_epoch": float(out["lambda_unsup"]),
        f"{prefix}/mask_used_ratio_epoch": float(out["mask_used_ratio"]),
        f"{prefix}/conf_mean_epoch": float(out["conf_mean"]),
        f"{prefix}/conf_used_mean_epoch": float(out["conf_used_mean"]),
        f"{prefix}/dice_all_epoch": float(out["dice_all"]),
        f"{prefix}/dice_fg_epoch": float(out["dice_fg"]),
        f"{prefix}/slices_used_epoch": int(out.get("slices_used", 0)),
        f"{prefix}/slices_total_epoch": int(out.get("slices_total", 0)),
    }
    # time breakdown (optional)
    if "time_data_sec" in out:
        log[f"{prefix}/time_data_sec_epoch"] = float(out["time_data_sec"])
    if "time_iter_sec" in out:
        log[f"{prefix}/time_iter_sec_epoch"] = float(out["time_iter_sec"])

    for c in range(num_classes):
        log[f"{prefix}/dice_c{c}_epoch"] = float(out[f"dice_c{c}"])

    wandb.log(log, step=step)


# ============================================================
# TRAIN / EVAL
# ============================================================
def compute_lambda_unsup(epoch: int, warmup_epochs: int, ramp_epochs: int, lam_max: float) -> float:
    """
    Warm-up: 0
    Sau warm-up: sigmoid ramp-up về lam_max
    """
    if epoch <= warmup_epochs:
        return 0.0
    t = epoch - warmup_epochs
    r = sigmoid_rampup(t, ramp_epochs)
    return float(lam_max * r)


def train_one_epoch(
    student: nn.Module,
    teacher: nn.Module,
    it_ct: Any,
    it_mri_lab: Any,
    it_mri_un: Any,                 # <-- FIX: chỉ 1 iterator unlabeled (two-view)
    optimizer: optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    criterion_sup: DiceCELoss,
    device: torch.device,
    num_classes: int,
    epoch: int,
    steps_per_epoch: int,
    use_wandb: bool,
    global_step: int,
    ema_decay: float,
    tau: float,
    lambda_unsup: float,
    debug_steps: int = 0,
) -> Tuple[Dict[str, Any], int]:
    student.train()
    teacher.eval()

    m_total = AverageMeter()
    m_sup_ct = AverageMeter()
    m_sup_mri = AverageMeter()
    m_unsup = AverageMeter()

    m_mask_used = AverageMeter()
    m_conf_mean = AverageMeter()
    m_conf_used = AverageMeter()

    m_time_data = AverageMeter()
    m_time_iter = AverageMeter()

    # theo dõi dice trên MRI labeled (để nhìn trend)
    meter_mri_lab = DiceMeterFiltered(num_classes)

    pbar = tqdm(range(steps_per_epoch), desc=f"[Train] Epoch {epoch}", leave=False)
    t0 = time.time()

    for step_idx in pbar:
        t_iter0 = time.perf_counter()

        # ==================== LOAD DATA (đo time) ====================
        t_data0 = time.perf_counter()
        b_ct = next(it_ct)
        b_mlab = next(it_mri_lab)
        b_un = next(it_mri_un)     # {"image_w","image_s","vol_id","slice"}
        t_data1 = time.perf_counter()

        if bool(CFG.get("LOG_TIME_BREAKDOWN", True)):
            m_time_data.update(float(t_data1 - t_data0), 1)

        img_ct = b_ct["image"].to(device, non_blocking=True)
        msk_ct = b_ct["mask"].to(device, non_blocking=True).long()

        img_mlab = b_mlab["image"].to(device, non_blocking=True)
        msk_mlab = b_mlab["mask"].to(device, non_blocking=True).long()

        # FIX: weak + strong CÙNG 1 sample
        img_un_w = b_un["image_w"].to(device, non_blocking=True)   # weak -> teacher
        img_un_s = b_un["image_s"].to(device, non_blocking=True)   # strong -> student

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", enabled=(scaler is not None)):
            # supervised CT
            log_ct = student(img_ct)
            loss_ct = criterion_sup(log_ct, msk_ct)["total"]

            # supervised MRI labeled
            log_mlab = student(img_mlab)
            loss_mri = criterion_sup(log_mlab, msk_mlab)["total"]

            # unsupervised (pseudo-label từ teacher trên weak)
            if lambda_unsup > 0.0:
                with torch.no_grad():
                    tlog = teacher(img_un_w)
                    pseudo_pack = pseudo_from_teacher(tlog, tau=tau)
                    pseudo = pseudo_pack["pseudo"]
                    mask_valid = pseudo_pack["mask_valid"]

                slog = student(img_un_s)
                loss_uns = masked_ce_with_logits(slog, pseudo, mask_valid)
            else:
                pseudo_pack = {"used_ratio": 0.0, "conf_mean": 0.0, "conf_used_mean": 0.0}
                loss_uns = torch.zeros((), device=device)

            loss_total = loss_ct + loss_mri + float(lambda_unsup) * loss_uns

        if scaler is None:
            loss_total.backward()
            optimizer.step()
        else:
            scaler.scale(loss_total).backward()
            scaler.step(optimizer)
            scaler.update()

        # EMA update sau khi student step
        ema_update(teacher, student, ema_decay=ema_decay)

        # meters
        bs = int(img_ct.size(0))
        m_total.update(float(loss_total.item()), bs)
        m_sup_ct.update(float(loss_ct.item()), bs)
        m_sup_mri.update(float(loss_mri.item()), bs)
        m_unsup.update(float(loss_uns.item()), bs)

        m_mask_used.update(float(pseudo_pack["used_ratio"]), 1)
        m_conf_mean.update(float(pseudo_pack["conf_mean"]), 1)
        m_conf_used.update(float(pseudo_pack["conf_used_mean"]), 1)

        meter_mri_lab.update(log_mlab.detach(), msk_mlab)

        # ==================== WANDB STEP LOG ====================
        if use_wandb:
            lr_now = get_lr(optimizer)
            dice_info = dice_batch_filtered(log_mlab.detach(), msk_mlab, num_classes)

            log_step: Dict[str, Any] = {
                "train/total_loss_step": float(loss_total.item()),
                "train/sup_ct_loss_step": float(loss_ct.item()),
                "train/sup_mri_loss_step": float(loss_mri.item()),
                "train/unsup_loss_step": float(loss_uns.item()),
                "train/lambda_unsup_step": float(lambda_unsup),
                "train/mask_used_ratio_step": float(pseudo_pack["used_ratio"]),
                "train/conf_mean_step": float(pseudo_pack["conf_mean"]),
                "train/conf_used_mean_step": float(pseudo_pack["conf_used_mean"]),
                "train/dice_fg_step": float(dice_info["dice_fg"]),
                "train/dice_all_step": float(dice_info["dice_all"]),
                "lr": float(lr_now),
            }

            # DEBUG: log ID của unlabeled trong vài step đầu mỗi epoch
            if step_idx < int(debug_steps):
                try:
                    vid0 = b_un["vol_id"][0]
                    sl0 = b_un["slice"][0]
                except Exception:
                    vid0 = str(b_un.get("vol_id", "?"))
                    sl0 = str(b_un.get("slice", "?"))
                log_step["debug/unlab_id0"] = f"{vid0}/{sl0}"
                log_step["debug/unlab_has_two_view"] = 1.0  # chỉ để xác nhận batch có 2 view

            # time breakdown
            if bool(CFG.get("LOG_TIME_BREAKDOWN", True)):
                log_step["time/data_sec_step"] = float(t_data1 - t_data0)

            wandb_log_step_train(log_step, step=global_step)

        global_step += 1

        t_iter1 = time.perf_counter()
        if bool(CFG.get("LOG_TIME_BREAKDOWN", True)):
            m_time_iter.update(float(t_iter1 - t_iter0), 1)

        pbar.set_postfix({
            "loss": f"{m_total.avg:.3f}",
            "uns_w": f"{lambda_unsup:.2f}",
            "mask%": f"{m_mask_used.avg*100:.1f}",
            "lr": f"{get_lr(optimizer):.2e}",
        })

    dice_epoch = meter_mri_lab.compute()
    dpc = dice_epoch["dice_pc"]

    out: Dict[str, Any] = {
        "total_loss": m_total.avg,
        "sup_ct_loss": m_sup_ct.avg,
        "sup_mri_loss": m_sup_mri.avg,
        "unsup_loss": m_unsup.avg,
        "lambda_unsup": float(lambda_unsup),
        "mask_used_ratio": float(m_mask_used.avg),
        "conf_mean": float(m_conf_mean.avg),
        "conf_used_mean": float(m_conf_used.avg),
        "dice_all": float(dice_epoch["dice_all"]),
        "dice_fg": float(dice_epoch["dice_fg"]),
        "slices_used": int(dice_epoch["slices_used"]),
        "slices_total": int(dice_epoch["slices_total"]),
        "time_sec": time.time() - t0,
    }
    if bool(CFG.get("LOG_TIME_BREAKDOWN", True)):
        out["time_data_sec"] = float(m_time_data.avg)
        out["time_iter_sec"] = float(m_time_iter.avg)

    for c in range(num_classes):
        out[f"dice_c{c}"] = float(dpc[c].item())

    return out, global_step


@torch.no_grad()
def eval_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion_sup: DiceCELoss,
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
    m_sup = AverageMeter()

    meter = DiceMeterFiltered(num_classes)

    overlays: List[Any] = []
    collected = 0

    pbar = tqdm(loader, desc=f"[{prefix.upper()}] Epoch {epoch}", leave=False)

    for batch in pbar:
        img = batch["image"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True).long()

        logits = model(img)
        losses = criterion_sup(logits, mask)
        loss_total = losses["total"]

        bs = int(img.size(0))
        m_total.update(float(loss_total.item()), bs)
        m_sup.update(float(loss_total.item()), bs)

        meter.update(logits, mask)

        if use_wandb:
            dice_info = dice_batch_filtered(logits, mask, num_classes)
            log_step: Dict[str, Any] = {
                f"{prefix}/total_loss_step": float(loss_total.item()),
                f"{prefix}/dice_fg_step": float(dice_info["dice_fg"]),
                f"{prefix}/dice_all_step": float(dice_info["dice_all"]),
                "lr": float(lr_value),
            }
            wandb_log_step_train(log_step, step=global_step)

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

    m = meter.compute()
    dpc = m["dice_pc"]

    out: Dict[str, Any] = {
        "total_loss": m_total.avg,
        "sup_ct_loss": 0.0,
        "sup_mri_loss": m_sup.avg,
        "unsup_loss": 0.0,
        "lambda_unsup": 0.0,
        "mask_used_ratio": 0.0,
        "conf_mean": 0.0,
        "conf_used_mean": 0.0,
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

    exp_dir = Path(CFG["SAVE_DIR"]) / str(CFG["EXP_NAME"])
    exp_dir.mkdir(parents=True, exist_ok=True)

    print("========== SSDA MEAN TEACHER (FIXED) ==========")
    print(f"Thiết bị: {device}")
    print(f"Split JSON: {CFG['SPLIT_JSON']}")
    print(f"Processed root: {CFG['PROCESSED_ROOT']}")
    print(f"Lưu vào: {exp_dir.resolve()}")
    print("-----------------------------------------------")

    # loaders:
    # ct_train, mri_labeled, mri_unlabeled (two-view), mri_test
    loaders = make_mean_teacher_loaders_from_split_json(
        split_json_path=Path(CFG["SPLIT_JSON"]),
        processed_root=Path(CFG["PROCESSED_ROOT"]),
        seed=int(CFG["SEED"]),
        batch_size=int(CFG["BATCH_SIZE"]),
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        use_mri_bias_aug=bool(CFG["USE_MRI_BIAS_AUG"]),
    )

    ct_loader = loaders["ct_train"] # Ban đầu là "ct_train"
    mri_lab_loader = loaders["mri_labeled"]
    mri_un_loader = loaders["mri_unlabeled"]     # <-- FIX
    val_loader = loaders["mri_test"]
    test_loader = loaders["mri_test"]

    # iterator vô hạn
    it_ct = infinite_loader(ct_loader)
    it_mri_lab = infinite_loader(mri_lab_loader)
    it_mri_un = infinite_loader(mri_un_loader)

    # steps/epoch (giữ giống style bạn: max len)
    steps_per_epoch = max(len(ct_loader), len(mri_lab_loader), len(mri_un_loader))
    print(f"Steps mỗi epoch (max len loaders): {steps_per_epoch}")

    # models
    student = Unet(n_channels=int(CFG["N_CHANNELS"]), n_classes=int(CFG["N_CLASSES"])).to(device)
    teacher = Unet(n_channels=int(CFG["N_CHANNELS"]), n_classes=int(CFG["N_CLASSES"])).to(device)

    teacher.load_state_dict(student.state_dict(), strict=True)
    for p in teacher.parameters():
        p.requires_grad = False

    # optimizer
    optimizer = optim.AdamW(
        student.parameters(),
        lr=float(CFG["LR_BASE"]),
        weight_decay=float(CFG["WEIGHT_DECAY"]),
    )

    # scheduler
    lr_lambda = build_warmup_cosine_lambda(
        total_epochs=int(CFG["EPOCHS"]),
        warmup_epochs=int(CFG["WARMUP_LR_EPOCHS"]),
        lr_base=float(CFG["LR_BASE"]),
        lr_min=float(CFG["LR_MIN"]),
    )
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # loss supervised
    criterion_sup = DiceCELoss(
        num_classes=int(CFG["N_CLASSES"]),
        w_ce=float(CFG["W_CE"]),
        w_dice=float(CFG["W_DICE"]),
        dice_exclude_bg=bool(CFG["DICE_EXCLUDE_BG"]),
    )

    # amp
    use_amp = bool(CFG["AMP"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    # wandb
    use_wandb = bool(CFG["W_USE"]) and _HAS_WANDB
    if use_wandb:
        wandb.init(project=str(CFG["W_PROJECT"]), name=str(CFG["EXP_NAME"]), config=CFG)

    # resume
    start_epoch = 1
    best_val_fg = -1.0
    bad_count = 0
    global_step = 0

    resume_ckpt = pick_resume_checkpoint(exp_dir)
    if resume_ckpt is not None:
        print(f"[RESUME] Sử dụng checkpoint: {resume_ckpt}")
        if bool(CFG["LOAD_WEIGHTS_ONLY"]):
            _ = load_ckpt(resume_ckpt, student, teacher, optimizer, scheduler, scaler, device, weights_only=True)
            print("[RESUME] LOAD_WEIGHTS_ONLY=True => chỉ load weights, train lại từ epoch=1.")
        else:
            ckpt = load_ckpt(resume_ckpt, student, teacher, optimizer, scheduler, scaler, device, weights_only=False)
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_val_fg = float(ckpt.get("best_val_fg", -1.0))
            bad_count = int(ckpt.get("bad_count", 0))
            global_step = int(ckpt.get("global_step", 0))
            print(f"[RESUME] epoch={start_epoch} | best_val_fg={best_val_fg:.4f} | bad_count={bad_count} | step={global_step}")
    else:
        print("[RESUME] Không resume, train từ đầu.")

    patience = int(CFG["EARLYSTOP_PATIENCE"])
    best_epoch = -1

    # train loop
    for epoch in range(start_epoch, int(CFG["EPOCHS"]) + 1):
        lambda_unsup = compute_lambda_unsup(
            epoch=epoch,
            warmup_epochs=int(CFG["WARMUP_EPOCHS"]),
            ramp_epochs=int(CFG["UNSUP_RAMP_EPOCHS"]),
            lam_max=float(CFG["LAMBDA_UNSUP_MAX"]),
        )

        print(f"\n===== Epoch {epoch}/{CFG['EPOCHS']} =====")
        print(f"LR hiện tại: {get_lr(optimizer):.6g} | lambda_unsup={lambda_unsup:.4f} | tau={float(CFG['TAU']):.2f}")

        train_out, global_step = train_one_epoch(
            student=student,
            teacher=teacher,
            it_ct=it_ct,
            it_mri_lab=it_mri_lab,
            it_mri_un=it_mri_un,   # <-- FIX
            optimizer=optimizer,
            scaler=scaler,
            criterion_sup=criterion_sup,
            device=device,
            num_classes=int(CFG["N_CLASSES"]),
            epoch=epoch,
            steps_per_epoch=steps_per_epoch,
            use_wandb=use_wandb,
            global_step=global_step,
            ema_decay=float(CFG["EMA_DECAY"]),
            tau=float(CFG["TAU"]),
            lambda_unsup=float(lambda_unsup),
            debug_steps=int(CFG.get("DEBUG_STEPS", 0)),
        )
        if use_wandb:
            wandb_log_epoch("train", train_out, global_step, int(CFG["N_CLASSES"]))

        lr_now = get_lr(optimizer)

        # val dùng STUDENT
        val_out = eval_one_epoch(
            model=student,
            loader=val_loader,
            criterion_sup=criterion_sup,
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

        test_out: Optional[Dict[str, Any]] = None
        if bool(CFG["EVAL_TEST"]):
            test_out = eval_one_epoch(
                model=student,
                loader=test_loader,
                criterion_sup=criterion_sup,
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

        # console
        extra_time = ""
        if bool(CFG.get("LOG_TIME_BREAKDOWN", True)) and ("time_data_sec" in train_out):
            extra_time = f" | data={train_out['time_data_sec']:.2f}s/it | it={train_out['time_iter_sec']:.2f}s/it"

        print(
            f"[Train] total={train_out['total_loss']:.4f} | supCT={train_out['sup_ct_loss']:.4f} | supMRI={train_out['sup_mri_loss']:.4f} "
            f"| unsup={train_out['unsup_loss']:.4f} (w={train_out['lambda_unsup']:.3f}) "
            f"| mask_used={train_out['mask_used_ratio']*100:.1f}% | conf_used={train_out['conf_used_mean']:.3f} "
            f"| dice_fg(mri_lab)={train_out['dice_fg']:.4f}{extra_time}"
        )
        print(
            f"[Val]   loss={val_out['total_loss']:.4f} | dice_fg={val_out['dice_fg']:.4f} | dice_all={val_out['dice_all']:.4f} "
            f"| slices_used={int(val_out['slices_used'])}/{int(val_out['slices_total'])}"
        )
        if test_out is not None:
            print(
                f"[Test]  loss={test_out['total_loss']:.4f} | dice_fg={test_out['dice_fg']:.4f} | dice_all={test_out['dice_all']:.4f}"
            )

        # save last
        save_ckpt(
            path=exp_dir / "last.pt",
            student=student,
            teacher=teacher,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            best_val_fg=best_val_fg,
            bad_count=bad_count,
            global_step=global_step,
        )

        # early stopping theo val dice_fg
        score = float(val_out["dice_fg"])
        if score > best_val_fg + 1e-6:
            best_val_fg = score
            best_epoch = epoch
            bad_count = 0
            save_ckpt(
                path=exp_dir / "best.pt",
                student=student,
                teacher=teacher,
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

        # CHECK collapse
        if epoch > int(CFG["WARMUP_EPOCHS"]) + 2:
            if train_out["mask_used_ratio"] < 0.01:
                print("[CẢNH BÁO] mask_used_ratio < 1% sau warm-up => nguy cơ collapse. "
                      "Hãy thử giảm TAU (vd 0.80/0.75) hoặc ramp-up chậm hơn (tăng UNSUP_RAMP_EPOCHS).")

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