# ssl_methods/dual_uncertainty_v3/train_dual_uncertainty_ssl_v3.py
# -*- coding: utf-8 -*-

"""
Dual Uncertainty Self-Training (MM-WHS 2D, MRI labeled + MRI unlabeled)
BẢN HOÀN CHỈNH (FIX WANDB STEP + LOG ĐÚNG FRAME + RESUME TEACHER/SNAPSHOT)

Mục tiêu:
- Phase 1: Train Teacher từ đầu (hoặc resume teacher_last.pt) trên mri_labeled, val mri_test
          + log step + log epoch (THÊM teacher/train epoch)
          + log overlay ảnh val (giống baseline)
          + save snapshots (hoặc reuse snapshots đã có)
- Phase 2: Rank unlabeled bằng uncertainty từ ensemble snapshots
          + tuỳ chọn FG-only rank
- Phase 3: Init student=teacher cuối Phase 1, EMA teacher để sinh pseudo
- Phase 4: Self-train Stage-1 (Dl + Du1)
- Phase 5: Self-train Stage-2 (Dl + Du all)
- Pseudo: confidence threshold tau=0.8 + log mask_ratio, conf_mean, conf_used_mean
- Giữ log baseline: dice_fg/dice_all + dice từng class + overlay val
- Chỉ thêm log SSL, không bỏ log cũ.

FIX WANDB:
- Dùng 1 global_step CHUNG cho toàn bộ phases, KHÔNG reset.
- Step monotonically increasing => hết warning.
- FIX define_metric: KHÔNG dùng glob kiểu "teacher/*_epoch" (wandb chỉ cho phép suffix glob),
  define tường minh các key epoch.

CHẠY:
python ssl_methods/dual_uncertainty_v3/train_dual_uncertainty_ssl_v3.py
"""

from __future__ import annotations

import sys
import time
import math
import copy
import random
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

# wandb (optional)
try:
    import wandb  # type: ignore
    _HAS_WANDB = True
except Exception:
    wandb = None
    _HAS_WANDB = False

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from models.unet import Unet
from data.dataloader_2D import make_mmwhs_loaders_from_split_json


# ============================================================
# CONFIG
# ============================================================
CFG: Dict[str, Any] = {
    "EXP_NAME": "ssl_dual_uncertainty",
    "SEED": 0,

    "SPLIT_JSON": str(ROOT / "splits_seed0.json"),
    "PROCESSED_ROOT": str(ROOT / "data" / "processed"),

    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "AMP": True,

    "N_CHANNELS": 1,
    "N_CLASSES": 5,  # 0..4

    # loaders
    "BATCH_L": 8,
    "BATCH_U": 8,
    "NUM_WORKERS": 0,
    "PIN_MEMORY": True,
    "USE_MRI_BIAS_AUG": True,

    # teacher pretrain
    "T_EPOCHS": 35,
    "T_WARMUP_EPOCHS": 5,
    "T_LR_BASE": 1e-3,
    "T_LR_MIN": 1e-6,
    "T_WEIGHT_DECAY": 1e-4,
    "SNAPSHOT_EPOCHS": [i for i in range(18, 36, 2)],  # epochs để lưu snapshot (càng nhiều càng tốt, nhưng tốn thời gian rank)
    "TEACHER_AUTO_RESUME": False,  # resume từ exp_dir/teacher_last.pt nếu có

    # ranking
    "FG_ONLY_RANK": True,          # chỉ rank slice teacher pred có FG
    "DU1_RATIO": 0.5,
    "RANK_MAX_SLICES": 0,          # 0=all, test nhanh thì set 800/1000

    # self-train
    "S1_EPOCHS": 30,
    "S2_EPOCHS": 30,
    "EARLYSTOP_PATIENCE": 5,

    "S_WARMUP_EPOCHS": 3,
    "S_LR_BASE": 5e-4,
    "S_LR_MIN": 1e-6,
    "S_WEIGHT_DECAY": 1e-4,

    # EMA teacher (pseudo)
    "EMA_DECAY": 0.99,

    # pseudo threshold
    "TAU": 0.80,
    "LAMBDA_U": 1.0,

    # supervised loss weights
    "W_CE": 1.0,
    "W_DICE": 1.0,
    "DICE_EXCLUDE_BG": True,

    # wandb
    "W_USE": True,
    "W_PROJECT": "SSDA_MM_WHS",

    # overlay
    "LOG_VAL_OVERLAYS": True,
    "W_LOG_OVERLAY_MAX": 108,
    "OVERLAY_ONLY_FOREGROUND": True,

    # save
    "SAVE_DIR": str(ROOT / "experiments" / "ssl_dual_uncertainty"),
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


def infinite_loader(loader: DataLoader):
    while True:
        for b in loader:
            yield b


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
# LOSS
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
    dice = (2.0 * inter + eps) / (denom + eps)
    dice_used = dice[1:] if (exclude_bg and num_classes > 1) else dice
    return 1.0 - dice_used.mean(), dice


class DiceCELoss(nn.Module):
    def __init__(self, num_classes: int, w_ce: float, w_dice: float, dice_exclude_bg: bool) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.ce = nn.CrossEntropyLoss()
        self.w_ce = float(w_ce)
        self.w_dice = float(w_dice)
        self.dice_exclude_bg = bool(dice_exclude_bg)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        ce = self.ce(logits, target)
        dl, dice_pc = soft_dice_loss_multiclass(
            logits, target, self.num_classes, exclude_bg=self.dice_exclude_bg
        )
        total = self.w_ce * ce + self.w_dice * dl
        return {"total": total, "ce": ce, "dice": dl, "dice_pc_soft": dice_pc.detach()}


def masked_ce_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = F.cross_entropy(logits, target, reduction="none")  # (B,H,W)
    m = mask.float()
    denom = m.sum().clamp_min(1.0)
    return (loss * m).sum() / denom


def masked_soft_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    num_classes: int,
    exclude_bg: bool,
    eps: float = 1e-6,
) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    t1h = F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()
    m = mask.float().unsqueeze(1)
    probs = probs * m
    t1h = t1h * m
    dims = (0, 2, 3)
    inter = torch.sum(probs * t1h, dim=dims)
    denom = torch.sum(probs + t1h, dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    dice_used = dice[1:] if (exclude_bg and num_classes > 1) else dice
    return 1.0 - dice_used.mean()


# ============================================================
# METRICS (giống baseline)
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
            return {
                "dice_pc": torch.zeros(self.num_classes, dtype=torch.float32),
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
# OVERLAY (giống baseline)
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
    mfg = mask > 0
    out = base.copy()
    out[mfg] = (1.0 - alpha) * base[mfg] + alpha * col[mfg]
    return np.clip(out, 0, 255).astype(np.uint8)


# ============================================================
# CKPT
# ============================================================
def save_ckpt(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(path))


def load_ckpt(path: Path, device: torch.device) -> Dict[str, Any]:
    return torch.load(str(path), map_location=device, weights_only=False)


def load_weights_only_into(model: nn.Module, obj: Any) -> None:
    if isinstance(obj, dict) and ("model" in obj) and isinstance(obj["model"], dict):
        state = obj["model"]
    elif isinstance(obj, dict) and ("student" in obj) and isinstance(obj["student"], dict):
        state = obj["student"]
    else:
        state = obj
    model.load_state_dict(state, strict=True)


# ============================================================
# EMA
# ============================================================
@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, decay: float) -> None:
    d = float(decay)
    t_params = dict(teacher.named_parameters())
    for n, p_s in student.named_parameters():
        if n in t_params:
            t_params[n].data.mul_(d).add_(p_s.data, alpha=(1.0 - d))


def freeze_(m: nn.Module) -> None:
    for p in m.parameters():
        p.requires_grad_(False)


# ============================================================
# WANDB HELPERS (fix frame + epoch)
# ============================================================
def wandb_setup_metrics() -> None:
    """
    Định nghĩa metric để plot đẹp:
    - Các metric *_epoch dùng 'epoch' làm trục X (step_metric="epoch")
    - Các metric *_step mặc định theo global_step (wandb step)
    FIX: tránh glob kiểu "teacher/*_epoch" vì wandb chỉ cho phép suffix glob.
    """
    if wandb is None:
        return

    num_classes = int(CFG["N_CLASSES"])
    wandb.define_metric("epoch")

    def _keys_for(prefix: str) -> List[str]:
        keys = [
            f"{prefix}/total_loss_epoch",
            f"{prefix}/ce_loss_epoch",
            f"{prefix}/dice_loss_epoch",
            f"{prefix}/dice_all_epoch",
            f"{prefix}/dice_fg_epoch",
            f"{prefix}/slices_used_epoch",
            f"{prefix}/slices_total_epoch",
        ]
        keys += [f"{prefix}/dice_c{c}_epoch" for c in range(num_classes)]
        return keys

    keys: List[str] = []
    # teacher
    keys += _keys_for("teacher/train")
    keys += _keys_for("teacher/val")
    keys += ["teacher/val_overlay_count_epoch"]

    # S1
    keys += _keys_for("S1/train")
    keys += _keys_for("S1/val")
    keys += ["S1/val_overlay_count_epoch"]

    # S2
    keys += _keys_for("S2/train")
    keys += _keys_for("S2/val")
    keys += ["S2/val_overlay_count_epoch"]

    for k in keys:
        wandb.define_metric(k, step_metric="epoch")


def wandb_log_epoch(prefix: str, out: Dict[str, Any], global_step: int, epoch: int, num_classes: int) -> None:
    """
    Log epoch metric, nhưng vẫn attach step=global_step để wandb không lộn thứ tự.
    Đồng thời có field 'epoch' để chart theo epoch.
    """
    if wandb is None:
        return
    log: Dict[str, Any] = {
        "epoch": int(epoch),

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
    wandb.log(log, step=int(global_step))


# ============================================================
# EVAL WITH OVERLAY (giữ log step baseline)
# ============================================================
@torch.no_grad()
def eval_one_epoch_with_overlay(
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
    log_overlay: bool,
    overlay_max: int,
    overlay_only_foreground: bool,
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
        di = dice_batch_filtered(logits, mask, num_classes)

        # log STEP (baseline style)
        if use_wandb:
            dpc = di["dice_pc"]
            log: Dict[str, Any] = {
                f"{prefix}/total_loss_step": float(losses["total"].item()),
                f"{prefix}/ce_loss_step": float(losses["ce"].item()),
                f"{prefix}/dice_loss_step": float(losses["dice"].item()),
                f"{prefix}/dice_all_step": float(di["dice_all"]),
                f"{prefix}/dice_fg_step": float(di["dice_fg"]),
                f"{prefix}/slices_used_step": int(di["slices_used"]),
                f"{prefix}/slices_total_step": int(di["slices_total"]),
                "lr": float(lr_value),
                "epoch": int(epoch),
            }
            for c in range(num_classes):
                log[f"{prefix}/dice_c{c}_step"] = float(dpc[c].item())
            wandb.log(log, step=int(global_step))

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
                if overlay_only_foreground and (not _has_foreground(gt_np[i])) and (not _has_foreground(pr_np[i])):
                    continue
                ov_gt = _overlay(img_np[i], gt_np[i])
                ov_pr = _overlay(img_np[i], pr_np[i])
                cat = np.concatenate([ov_gt, ov_pr], axis=1)
                cap = f"{prefix} epoch={epoch} | {vol_ids[i]} | {slices[i]}"
                overlays.append(wandb.Image(cat, caption=cap))
                collected += 1

        pbar.set_postfix({"loss": f"{m_total.avg:.3f}", "dice_fg": f"{float(di['dice_fg']):.3f}"})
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
        "overlay_count": len(overlays),
    }
    for c in range(num_classes):
        out[f"dice_c{c}"] = float(dpc[c].item())
    return out, global_step


# ============================================================
# PHASE 1: PRETRAIN TEACHER (resume + snapshots reuse)
# ============================================================
def pretrain_teacher_and_snapshots(
    teacher: nn.Module,
    dl_l: DataLoader,
    dl_val: DataLoader,
    device: torch.device,
    exp_dir: Path,
    use_wandb: bool,
    global_step: int,
) -> Tuple[List[Path], int]:
    print("\n[PHASE 1] PRE-TRAIN TEACHER trên MRI labeled + lưu snapshots + overlay val.")

    num_classes = int(CFG["N_CLASSES"])
    criterion = DiceCELoss(num_classes, CFG["W_CE"], CFG["W_DICE"], CFG["DICE_EXCLUDE_BG"])

    optimizer = optim.AdamW(
        teacher.parameters(),
        lr=float(CFG["T_LR_BASE"]),
        weight_decay=float(CFG["T_WEIGHT_DECAY"]),
    )
    lr_lambda = build_warmup_cosine_lambda(
        total_epochs=int(CFG["T_EPOCHS"]),
        warmup_epochs=int(CFG["T_WARMUP_EPOCHS"]),
        lr_base=float(CFG["T_LR_BASE"]),
        lr_min=float(CFG["T_LR_MIN"]),
    )
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    use_amp = bool(CFG["AMP"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    teacher_last = exp_dir / "teacher_last.pt"
    teacher_best = exp_dir / "teacher_best.pt"
    snap_dir = exp_dir / "teacher_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    best_val_fg = -1.0
    bad_count = 0

    # ---- resume teacher (nếu có) ----
    if bool(CFG["TEACHER_AUTO_RESUME"]) and teacher_last.exists():
        print(f"[RESUME TEACHER] Tìm thấy: {teacher_last}")
        ck = load_ckpt(teacher_last, device=device)
        load_weights_only_into(teacher, ck.get("teacher", ck.get("model", ck)))
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        if "scheduler" in ck:
            scheduler.load_state_dict(ck["scheduler"])
        if scaler is not None and ck.get("scaler", None) is not None:
            scaler.load_state_dict(ck["scaler"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        best_val_fg = float(ck.get("best_val_fg", -1.0))
        bad_count = int(ck.get("bad_count", 0))
        global_step = int(ck.get("global_step", global_step))
        print(f"[RESUME TEACHER] start_epoch={start_epoch} | best_val_fg={best_val_fg:.4f} | global_step={global_step}")

    snapshot_paths: List[Path] = []

    for epoch in range(start_epoch, int(CFG["T_EPOCHS"]) + 1):
        teacher.train()
        m_total = AverageMeter()
        m_ce = AverageMeter()
        m_dice = AverageMeter()
        meter = DiceMeterFiltered(num_classes)

        pbar = tqdm(dl_l, desc=f"[TEACHER TRAIN] Epoch {epoch}", leave=False)
        for batch in pbar:
            img = batch["image"].to(device, non_blocking=True)
            gt = batch["mask"].to(device, non_blocking=True).long()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=(scaler is not None)):
                logits = teacher(img)
                losses = criterion(logits, gt)
                loss = losses["total"]

            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            bs = img.size(0)
            m_total.update(float(losses["total"].item()), bs)
            m_ce.update(float(losses["ce"].item()), bs)
            m_dice.update(float(losses["dice"].item()), bs)
            meter.update(logits.detach(), gt)

            # log STEP (baseline-style)
            if use_wandb:
                di = dice_batch_filtered(logits.detach(), gt, num_classes)
                dpc = di["dice_pc"]
                log: Dict[str, Any] = {
                    "teacher/train_total_loss_step": float(losses["total"].item()),
                    "teacher/train_ce_loss_step": float(losses["ce"].item()),
                    "teacher/train_dice_loss_step": float(losses["dice"].item()),
                    "teacher/train_dice_all_step": float(di["dice_all"]),
                    "teacher/train_dice_fg_step": float(di["dice_fg"]),
                    "teacher/train_slices_used_step": int(di["slices_used"]),
                    "teacher/train_slices_total_step": int(di["slices_total"]),
                    "teacher/lr": float(optimizer.param_groups[0]["lr"]),
                    "epoch": int(epoch),
                }
                for c in range(num_classes):
                    log[f"teacher/train_dice_c{c}_step"] = float(dpc[c].item())
                wandb.log(log, step=int(global_step))

            global_step += 1
            pbar.set_postfix({"loss": f"{m_total.avg:.3f}", "dice_fg": f"{meter.compute()['dice_fg']:.3f}"})

        # ====== THÊM: TRAIN EPOCH SUMMARY (teacher/train/*_epoch) ======
        tr = meter.compute()
        dpc_tr = tr["dice_pc"]
        train_out: Dict[str, Any] = {
            "total_loss": m_total.avg,
            "ce_loss": m_ce.avg,
            "dice_loss": m_dice.avg,
            "dice_all": float(tr["dice_all"]),
            "dice_fg": float(tr["dice_fg"]),
            "slices_used": int(tr["slices_used"]),
            "slices_total": int(tr["slices_total"]),
        }
        for c in range(num_classes):
            train_out[f"dice_c{c}"] = float(dpc_tr[c].item())
        if use_wandb:
            wandb_log_epoch("teacher/train", train_out, global_step, epoch, num_classes)

        # val teacher
        lr_now = float(optimizer.param_groups[0]["lr"])
        val_out, global_step = eval_one_epoch_with_overlay(
            model=teacher,
            loader=dl_val,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            epoch=epoch,
            global_step=global_step,
            use_wandb=use_wandb,
            prefix="teacher/val",
            lr_value=lr_now,
            log_overlay=bool(CFG["LOG_VAL_OVERLAYS"]),
            overlay_max=int(CFG["W_LOG_OVERLAY_MAX"]),
            overlay_only_foreground=bool(CFG["OVERLAY_ONLY_FOREGROUND"]),
        )

        print(f"[TEACHER VAL] epoch={epoch} | dice_fg={val_out['dice_fg']:.4f} | dice_all={val_out['dice_all']:.4f}")

        if use_wandb:
            wandb_log_epoch("teacher/val", val_out, global_step, epoch, num_classes)
            if len(val_out["overlays"]) > 0:
                wandb.log({"teacher/val_overlays": val_out["overlays"]}, step=int(global_step))
            wandb.log({"teacher/val_overlay_count_epoch": int(val_out["overlay_count"]), "epoch": int(epoch)}, step=int(global_step))

        # snapshot: reuse nếu đã tồn tại
        if epoch in list(CFG["SNAPSHOT_EPOCHS"]):
            sp = snap_dir / f"teacher_epoch{epoch}.pt"
            if not sp.exists():
                save_ckpt(sp, {"model": teacher.state_dict(), "epoch": epoch})
                print(f"[SNAPSHOT] Đã lưu snapshot tại epoch {epoch}: {sp}")
            else:
                print(f"[SNAPSHOT] Đã có snapshot epoch {epoch}, dùng lại: {sp}")
            snapshot_paths.append(sp)

        # save teacher_last
        save_ckpt(teacher_last, {
            "epoch": epoch,
            "global_step": global_step,
            "teacher": teacher.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_val_fg": best_val_fg,
            "bad_count": bad_count,
        })

        # teacher_best theo val dice_fg
        score = float(val_out["dice_fg"])
        if score > best_val_fg + 1e-6:
            best_val_fg = score
            bad_count = 0
            save_ckpt(teacher_best, {
                "epoch": epoch,
                "global_step": global_step,
                "teacher": teacher.state_dict(),
                "best_val_fg": best_val_fg,
            })
            print(f"[TEACHER BEST] best_val_fg={best_val_fg:.4f} tại epoch {epoch}")
        else:
            bad_count += 1

        scheduler.step()

    return snapshot_paths, global_step


# ============================================================
# PHASE 2: RANK (giữ như trước, log theo wandb step hiện tại)
# ============================================================
@torch.no_grad()
def compute_uncertainty_ensemble(models: List[nn.Module], img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    probs_list = []
    for m in models:
        logits = m(img)
        probs_list.append(torch.softmax(logits, dim=1))
    mean_probs = torch.stack(probs_list, dim=0).mean(dim=0)
    pred = torch.argmax(mean_probs, dim=1)
    ent = -(mean_probs * (mean_probs.clamp_min(1e-8).log())).sum(dim=1)
    return pred, ent


def load_snapshot_models(snapshot_paths: List[Path], device: torch.device) -> List[nn.Module]:
    models: List[nn.Module] = []
    for sp in snapshot_paths:
        obj = torch.load(str(sp), map_location=device, weights_only=False)
        m = Unet(n_channels=int(CFG["N_CHANNELS"]), n_classes=int(CFG["N_CLASSES"])).to(device)
        load_weights_only_into(m, obj)
        m.eval()
        freeze_(m)
        models.append(m)
    return models


def rank_unlabeled(
    ds_u,
    snapshot_models: List[nn.Module],
    device: torch.device,
    exp_dir: Path,
    use_wandb: bool,
    global_step: int,
) -> Tuple[List[int], List[int]]:
    print("\n[PHASE 2] Tính sample-uncertainty + sort unlabeled + chia Du1/Du2.")
    n_total = len(ds_u)
    max_rank = int(CFG["RANK_MAX_SLICES"])
    n_proc = min(n_total, max_rank) if max_rank > 0 else n_total

    fg_only = bool(CFG["FG_ONLY_RANK"])
    uncertainties = np.full((n_proc,), np.inf, dtype=np.float64)
    fg_mask = np.zeros((n_proc,), dtype=np.bool_)

    pbar = tqdm(range(n_proc), desc="[RANK] Unlabeled", leave=False)
    for idx in pbar:
        s = ds_u[idx]
        img = s["image"].unsqueeze(0).to(device)

        pred, ent = compute_uncertainty_ensemble(snapshot_models, img)
        pred_np = pred.detach().cpu().numpy()[0]
        has_fg = bool(np.any(pred_np > 0))
        fg_mask[idx] = has_fg

        if fg_only and (not has_fg):
            continue

        uncertainties[idx] = float(ent.mean().item())
        pbar.set_postfix({"ent": f"{uncertainties[idx]:.4f}", "fg": int(has_fg)})

    order = np.argsort(uncertainties)
    ranked = order[np.isfinite(uncertainties[order])]

    k = int(round(len(ranked) * float(CFG["DU1_RATIO"])))
    du1 = ranked[:k].tolist()
    du2 = ranked[k:].tolist()

    not_ranked = np.where(~np.isfinite(uncertainties))[0].tolist()
    du2 = du2 + not_ranked

    fg_count = int(fg_mask.sum())
    print(f"Tổng unlabeled slices: {n_proc}/{n_total}")
    print(f"FG slices (teacher pred): {fg_count} | BG-only: {n_proc - fg_count}")
    print(f"Ranked slices: {len(ranked)} | Du1={len(du1)} | Du2={len(du2)}")

    save_ckpt(exp_dir / "rank_du_splits.pt", {
        "n_total": n_total,
        "n_rank_processed": n_proc,
        "fg_only_rank": fg_only,
        "du1_indices": du1,
        "du2_indices": du2,
    })

    if use_wandb:
        wandb.log({
            "rank/n_total_unlabeled": int(n_total),
            "rank/n_processed": int(n_proc),
            "rank/fg_slices": int(fg_count),
            "rank/bg_only_slices": int(n_proc - fg_count),
            "rank/ranked_slices": int(len(ranked)),
            "rank/du1": int(len(du1)),
            "rank/du2": int(len(du2)),
        }, step=int(global_step))

    return du1, du2


# ============================================================
# SELF-TRAIN STAGE (EMA pseudo + tau + mask_ratio) - FIX step
# ============================================================
@torch.no_grad()
def make_pseudo(ema_teacher: nn.Module, img_u: torch.Tensor, tau: float) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    logits_t = ema_teacher(img_u)
    probs_t = torch.softmax(logits_t, dim=1)
    conf, pseudo = torch.max(probs_t, dim=1)
    mask = (conf >= tau).float()

    conf_mean = float(conf.mean().item())
    used = mask > 0.5
    conf_used_mean = float(conf[used].mean().item()) if bool(used.any().item()) else 0.0
    mask_ratio = float(mask.mean().item())
    return pseudo.detach(), mask.detach(), {
        "conf_mean": conf_mean,
        "conf_used_mean": conf_used_mean,
        "mask_ratio": mask_ratio,
    }


def train_stage(
    stage: str,
    student: nn.Module,
    ema_teacher_model: nn.Module,
    dl_l: DataLoader,
    dl_u: DataLoader,
    dl_val: DataLoader,
    device: torch.device,
    exp_dir: Path,
    use_wandb: bool,
    global_step: int,
    max_epochs: int,
) -> Tuple[Path, int]:
    num_classes = int(CFG["N_CLASSES"])
    tau = float(CFG["TAU"])
    lam_u = float(CFG["LAMBDA_U"])

    criterion = DiceCELoss(num_classes, CFG["W_CE"], CFG["W_DICE"], CFG["DICE_EXCLUDE_BG"])

    optimizer = optim.AdamW(
        student.parameters(),
        lr=float(CFG["S_LR_BASE"]),
        weight_decay=float(CFG["S_WEIGHT_DECAY"]),
    )
    lr_lambda = build_warmup_cosine_lambda(
        total_epochs=int(max_epochs),
        warmup_epochs=int(CFG["S_WARMUP_EPOCHS"]),
        lr_base=float(CFG["S_LR_BASE"]),
        lr_min=float(CFG["S_LR_MIN"]),
    )
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    use_amp = bool(CFG["AMP"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_fg = -1.0
    bad = 0
    patience = int(CFG["EARLYSTOP_PATIENCE"])

    best_path = exp_dir / f"{stage}_best.pt"
    last_path = exp_dir / f"{stage}_last.pt"

    it_l = infinite_loader(dl_l)
    it_u = infinite_loader(dl_u)

    print(f"\n[PHASE {stage}] SELF-TRAIN: tau={tau} | lambda_u={lam_u} | unlabeled_slices={len(dl_u.dataset)}")

    for epoch in range(1, int(max_epochs) + 1):
        student.train()

        # giữ meter cũ
        m_sup = AverageMeter()
        m_uns = AverageMeter()
        meter_l = DiceMeterFiltered(num_classes)

        # THÊM: tách CE/Dice của supervised để log epoch (không xoá log cũ)
        m_sup_ce = AverageMeter()
        m_sup_dice = AverageMeter()

        # THÊM: meter SSL epoch
        m_mask = AverageMeter()
        m_conf = AverageMeter()
        m_conf_used = AverageMeter()

        n_steps = max(len(dl_l), len(dl_u))
        pbar = tqdm(range(n_steps), desc=f"[{stage} TRAIN] Epoch {epoch}", leave=False)

        for _ in pbar:
            b_l = next(it_l)
            b_u = next(it_u)

            img_l = b_l["image"].to(device, non_blocking=True)
            gt_l = b_l["mask"].to(device, non_blocking=True).long()
            img_u = b_u["image"].to(device, non_blocking=True)

            with torch.no_grad():
                pseudo_u, mask_u, pst = make_pseudo(ema_teacher_model, img_u, tau=tau)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", enabled=(scaler is not None)):
                logits_l = student(img_l)
                losses_l = criterion(logits_l, gt_l)
                sup = losses_l["total"]

                logits_u = student(img_u)
                u_ce = masked_ce_loss(logits_u, pseudo_u, mask_u)
                u_dice = masked_soft_dice_loss(
                    logits_u, pseudo_u, mask_u,
                    num_classes=num_classes,
                    exclude_bg=bool(CFG["DICE_EXCLUDE_BG"]),
                )
                uns = 0.5 * u_ce + 0.5 * u_dice

                loss = sup + lam_u * uns

            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            # EMA update
            ema_update(ema_teacher_model, student, decay=float(CFG["EMA_DECAY"]))

            # update meters
            m_sup.update(float(sup.item()), img_l.size(0))
            m_sup_ce.update(float(losses_l["ce"].item()), img_l.size(0))
            m_sup_dice.update(float(losses_l["dice"].item()), img_l.size(0))

            m_uns.update(float(uns.item()), img_u.size(0))
            meter_l.update(logits_l.detach(), gt_l)

            m_mask.update(float(pst["mask_ratio"]), img_u.size(0))
            m_conf.update(float(pst["conf_mean"]), img_u.size(0))
            m_conf_used.update(float(pst["conf_used_mean"]), img_u.size(0))

            # log step (baseline + thêm SSL) -- GIỮ NGUYÊN
            if use_wandb:
                di = dice_batch_filtered(logits_l.detach(), gt_l, num_classes)
                dpc = di["dice_pc"]
                log: Dict[str, Any] = {
                    f"{stage}/loss_sup_step": float(sup.item()),
                    f"{stage}/loss_uns_step": float(uns.item()),
                    f"{stage}/loss_total_step": float(loss.item()),
                    f"{stage}/dice_all_labeled_step": float(di["dice_all"]),
                    f"{stage}/dice_fg_labeled_step": float(di["dice_fg"]),
                    f"{stage}/slices_used_step": int(di["slices_used"]),
                    f"{stage}/slices_total_step": int(di["slices_total"]),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "epoch": int(epoch),

                    # SSL logs mới
                    f"{stage}/mask_ratio_step": float(pst["mask_ratio"]),
                    f"{stage}/conf_mean_step": float(pst["conf_mean"]),
                    f"{stage}/conf_used_mean_step": float(pst["conf_used_mean"]),
                }
                for c in range(num_classes):
                    log[f"{stage}/dice_c{c}_labeled_step"] = float(dpc[c].item())
                wandb.log(log, step=int(global_step))

            global_step += 1
            pbar.set_postfix({
                "Lsup": f"{m_sup.avg:.3f}",
                "Luns": f"{m_uns.avg:.3f}",
                "mask": f"{pst['mask_ratio']:.3f}",
                "dice_fg(l)": f"{meter_l.compute()['dice_fg']:.3f}",
            })

        # ====== THÊM: TRAIN EPOCH SUMMARY (stage/train/*_epoch) ======
        tr = meter_l.compute()
        dpc_tr = tr["dice_pc"]

        # epoch summary theo format wandb_log_epoch (baseline-style)
        train_out: Dict[str, Any] = {
            "total_loss": float(m_sup.avg + lam_u * m_uns.avg),
            "ce_loss": float(m_sup_ce.avg),
            "dice_loss": float(m_sup_dice.avg),
            "dice_all": float(tr["dice_all"]),
            "dice_fg": float(tr["dice_fg"]),
            "slices_used": int(tr["slices_used"]),
            "slices_total": int(tr["slices_total"]),
        }
        for c in range(num_classes):
            train_out[f"dice_c{c}"] = float(dpc_tr[c].item())

        if use_wandb:
            wandb_log_epoch(f"{stage}/train", train_out, global_step, epoch, num_classes)

            # THÊM: SSL epoch extras (không xoá log nào)
            wandb.log({
                "epoch": int(epoch),
                f"{stage}/loss_sup_epoch": float(m_sup.avg),
                f"{stage}/loss_uns_epoch": float(m_uns.avg),
                f"{stage}/loss_total_epoch": float(m_sup.avg + lam_u * m_uns.avg),
                f"{stage}/mask_ratio_epoch": float(m_mask.avg),
                f"{stage}/conf_mean_epoch": float(m_conf.avg),
                f"{stage}/conf_used_mean_epoch": float(m_conf_used.avg),
            }, step=int(global_step))

        # val (student) + overlay, log step + epoch
        lr_now = float(optimizer.param_groups[0]["lr"])
        val_out, global_step = eval_one_epoch_with_overlay(
            model=student,
            loader=dl_val,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            epoch=epoch,
            global_step=global_step,
            use_wandb=use_wandb,
            prefix=f"{stage}/val",
            lr_value=lr_now,
            log_overlay=bool(CFG["LOG_VAL_OVERLAYS"]),
            overlay_max=int(CFG["W_LOG_OVERLAY_MAX"]),
            overlay_only_foreground=bool(CFG["OVERLAY_ONLY_FOREGROUND"]),
        )

        print(f"[{stage} VAL] epoch={epoch} | dice_fg={val_out['dice_fg']:.4f} | dice_all={val_out['dice_all']:.4f}")

        if use_wandb:
            wandb_log_epoch(f"{stage}/val", val_out, global_step, epoch, num_classes)
            if len(val_out["overlays"]) > 0:
                wandb.log({f"{stage}/val_overlays": val_out["overlays"]}, step=int(global_step))
            wandb.log({f"{stage}/val_overlay_count_epoch": int(val_out["overlay_count"]), "epoch": int(epoch)}, step=int(global_step))

        # save last
        save_ckpt(last_path, {
            "epoch": epoch,
            "global_step": global_step,
            "student": student.state_dict(),
            "ema_teacher": ema_teacher_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_val_fg": best_fg,
            "bad_count": bad,
        })

        # best
        score = float(val_out["dice_fg"])
        if score > best_fg + 1e-6:
            best_fg = score
            bad = 0
            save_ckpt(best_path, {
                "epoch": epoch,
                "global_step": global_step,
                "student": student.state_dict(),
                "ema_teacher": ema_teacher_model.state_dict(),
                "best_val_fg": best_fg,
            })
            print(f"[{stage} BEST] best dice_fg={best_fg:.4f} tại epoch {epoch}")
        else:
            bad += 1
            print(f"[{stage} EarlyStop] không cải thiện ({bad}/{patience}) | best={best_fg:.4f}")

        scheduler.step()

        if bad >= patience:
            print(f"[{stage}] DỪNG SỚM.")
            break

    return best_path, global_step


# ============================================================
# MAIN
# ============================================================
def main() -> None:
    set_seed(int(CFG["SEED"]))
    device = torch.device(CFG["DEVICE"])

    exp_dir = Path(CFG["SAVE_DIR"]) / CFG["EXP_NAME"]
    exp_dir.mkdir(parents=True, exist_ok=True)

    print("========== SSL DUAL UNCERTAINTY V3 (FIX WANDB + RESUME) ==========")
    print(f"Thiết bị: {device}")
    print(f"Lưu vào: {exp_dir.resolve()}")
    print("---------------------------------------------------------------")

    # loaders base
    loaders = make_mmwhs_loaders_from_split_json(
        split_json_path=Path(CFG["SPLIT_JSON"]),
        processed_root=Path(CFG["PROCESSED_ROOT"]),
        seed=int(CFG["SEED"]),
        batch_size=int(CFG["BATCH_L"]),
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        use_mri_bias_aug=bool(CFG["USE_MRI_BIAS_AUG"]),
    )

    ds_l = loaders["mri_labeled"].dataset
    ds_u = loaders["mri_unlabeled"].dataset
    ds_val = loaders["mri_test"].dataset

    dl_l = DataLoader(
        ds_l,
        batch_size=int(CFG["BATCH_L"]),
        shuffle=True,
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        drop_last=True
    )
    dl_val = DataLoader(
        ds_val,
        batch_size=int(CFG["BATCH_L"]),
        shuffle=False,
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        drop_last=False
    )

    # wandb
    use_wandb = bool(CFG["W_USE"]) and _HAS_WANDB
    if use_wandb:
        wandb.init(project=str(CFG["W_PROJECT"]), name=str(CFG["EXP_NAME"]), config=CFG)
        wandb_setup_metrics()

    # global_step CHUNG cho toàn bộ run (KHÔNG reset)
    global_step = 0

    # =======================
    # Phase 1: Teacher
    # =======================
    teacher = Unet(n_channels=int(CFG["N_CHANNELS"]), n_classes=int(CFG["N_CLASSES"])).to(device)
    snapshot_paths, global_step = pretrain_teacher_and_snapshots(
        teacher=teacher,
        dl_l=dl_l,
        dl_val=dl_val,
        device=device,
        exp_dir=exp_dir,
        use_wandb=use_wandb,
        global_step=global_step,
    )

    # =======================
    # Phase 2: Rank
    # =======================
    snapshot_models = load_snapshot_models(snapshot_paths, device=device)
    print(f"[PHASE 2] Số snapshots dùng để rank: {len(snapshot_models)}")
    du1_idx, du2_idx = rank_unlabeled(
        ds_u=ds_u,
        snapshot_models=snapshot_models,
        device=device,
        exp_dir=exp_dir,
        use_wandb=use_wandb,
        global_step=global_step,
    )

    ds_du1 = Subset(ds_u, du1_idx)
    dl_du1 = DataLoader(
        ds_du1,
        batch_size=int(CFG["BATCH_U"]),
        shuffle=True,
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        drop_last=True
    )
    dl_du_all = DataLoader(
        ds_u,
        batch_size=int(CFG["BATCH_U"]),
        shuffle=True,
        num_workers=int(CFG["NUM_WORKERS"]),
        pin_memory=bool(CFG["PIN_MEMORY"]),
        drop_last=True
    )

    # =======================
    # Phase 3: Init student + EMA teacher
    # =======================
    print("\n[PHASE 3] Khởi tạo Student từ Teacher + EMA teacher để sinh pseudo.")
    student = Unet(n_channels=int(CFG["N_CHANNELS"]), n_classes=int(CFG["N_CLASSES"])).to(device)
    student.load_state_dict(teacher.state_dict(), strict=True)

    ema_teacher_model = Unet(n_channels=int(CFG["N_CHANNELS"]), n_classes=int(CFG["N_CLASSES"])).to(device)
    ema_teacher_model.load_state_dict(teacher.state_dict(), strict=True)
    freeze_(ema_teacher_model)
    ema_teacher_model.eval()

    # Log “frame marker” nhưng dùng step hiện tại (không reset)
    if use_wandb:
        wandb.log({"phase/enter": 3, "epoch": 0}, step=int(global_step))

    # =======================
    # Phase 4: Stage-1
    # =======================
    best_s1, global_step = train_stage(
        stage="S1",
        student=student,
        ema_teacher_model=ema_teacher_model,
        dl_l=dl_l,
        dl_u=dl_du1,
        dl_val=dl_val,
        device=device,
        exp_dir=exp_dir,
        use_wandb=use_wandb,
        global_step=global_step,
        max_epochs=int(CFG["S1_EPOCHS"]),
    )

    # load best S1 để chạy S2 ổn định
    ck_s1 = torch.load(str(best_s1), map_location=device, weights_only=False)
    student.load_state_dict(ck_s1["student"], strict=True)
    ema_teacher_model.load_state_dict(ck_s1["ema_teacher"], strict=True)
    freeze_(ema_teacher_model)
    ema_teacher_model.eval()

    if use_wandb:
        wandb.log({"phase/enter": 5, "epoch": 0}, step=int(global_step))

    # =======================
    # Phase 5: Stage-2
    # =======================
    _best_s2, global_step = train_stage(
        stage="S2",
        student=student,
        ema_teacher_model=ema_teacher_model,
        dl_l=dl_l,
        dl_u=dl_du_all,
        dl_val=dl_val,
        device=device,
        exp_dir=exp_dir,
        use_wandb=use_wandb,
        global_step=global_step,
        max_epochs=int(CFG["S2_EPOCHS"]),
    )

    print("\n========== HOÀN TẤT ==========")
    print(f"Exp dir: {exp_dir.resolve()}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()