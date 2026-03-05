# ssl_methods/dual_uncertainty/train_dual_uncertainty_ssl.py
# -*- coding: utf-8 -*-

"""
Dual Uncertainty Self-Training (Paper implement) - MM-WHS 2D (MRI labeled + MRI unlabeled)

FIX/UPDATE:
- Resume thủ công TEACHER checkpoint (teacher_best.pt/teacher_last.pt) bằng đường dẫn tuyệt đối.
- Resume thủ công SNAPSHOTS bằng đường dẫn folder -> tự scan *.pt và load.
- Nếu resume teacher khiến Phase 1 skip (start_epoch > T_EPOCHS), vẫn Phase 2 chạy được nhờ snapshot folder.
- Guard: snapshot_models rỗng -> báo lỗi rõ ràng.

Giữ log baseline:
- step logs: loss, dice_all, dice_fg, dice từng class
- epoch logs: train/val epoch
- overlay val (GT | Pred) đúng frame
FIX WANDB:
- global_step dùng chung toàn run, không reset
- define_metric không dùng glob pattern gây lỗi
"""

from __future__ import annotations

import sys
import re
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

# wandb optional
try:
    import wandb  # type: ignore
    _HAS_WANDB = True
except Exception:
    wandb = None
    _HAS_WANDB = False

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from data.dataloader_2D import make_mmwhs_loaders_from_split_json
from ssl_methods.dual_uncertainty.models_dual_decoder_unet import DualDecoderUNet
from ssl_methods.dual_uncertainty.losses_dual_uncertainty import (
    SupDiceCELoss,
    rectified_ce_unsup_loss,
    make_pseudo_from_two_decoders,
)
from ssl_methods.dual_uncertainty.utils_dual_uncertainty import (
    set_seed,
    AverageMeter,
    DiceMeterFiltered,
    dice_batch_filtered,
    build_warmup_cosine_lambda,
    infinite_loader,
    save_ckpt,
    load_ckpt,
    freeze_,
    overlay,
    has_foreground,
)

# ============================================================
# CONFIG
# ============================================================
CFG: Dict[str, Any] = {
    "EXP_NAME": "dual_uncertainty_paper",
    "SEED": 0,

    "SPLIT_JSON": str(ROOT / "splits_seed0.json"),
    "PROCESSED_ROOT": str(ROOT / "data" / "processed"),

    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "AMP": True,

    "N_CHANNELS": 1,
    "N_CLASSES": 5,

    # loaders
    "BATCH_L": 8,
    "BATCH_U": 8,
    "NUM_WORKERS": 0,
    "PIN_MEMORY": True,
    "USE_MRI_BIAS_AUG": True,

    # teacher pretrain
    "T_EPOCHS": 70,
    "T_WARMUP_EPOCHS": 5,
    "T_LR_BASE": 1e-3,
    "T_LR_MIN": 1e-6,
    "T_WEIGHT_DECAY": 1e-4,

    # snapshots dùng để Eq.(1) nếu TRAIN từ đầu (không dùng khi resume snapshot folder)
    "SNAPSHOT_EPOCHS": [i for i in range(20, 70, 2)],

    # ====== RESUME THỦ CÔNG ======
    # Nếu bạn muốn resume teacher: dán path .pt vào đây (teacher_best.pt hoặc teacher_last.pt)
    # Nếu để "" thì Phase 1 train từ đầu / hoặc auto-resume teacher_last trong exp_dir nếu bật TEACHER_AUTO_RESUME.
    "TEACHER_RESUME_PATH": r"D:\SSDA_MM_WHS\experiments\dual_uncertainty\dual_uncertainty_paper\teacher_best.pt",

    # Nếu bạn muốn dùng snapshots có sẵn: dán path folder snapshots vào đây
    # ví dụ: r"D:\SSDA_MM_WHS\experiments\dual_uncertainty\dual_uncertainty_paper\teacher_snapshots"
    # Nếu để "" thì snapshots lấy theo quá trình train Phase 1 (SNAPSHOT_EPOCHS).
    "SNAPSHOT_DIR_PATH": r"D:\SSDA_MM_WHS\experiments\dual_uncertainty\dual_uncertainty_paper\teacher_snapshots",

    # auto resume teacher_last trong exp_dir (chỉ dùng khi TEACHER_RESUME_PATH="")
    "TEACHER_AUTO_RESUME": False,

    # ranking
    "FG_ONLY_RANK": True,
    "DU1_RATIO": 0.5,
    "RANK_MAX_SLICES": 0,  # 0=all

    # self-train
    "S1_EPOCHS": 30,
    "S2_EPOCHS": 30,
    "EARLYSTOP_PATIENCE": 5,

    "S_WARMUP_EPOCHS": 3,
    "S_LR_BASE": 5e-4,
    "S_LR_MIN": 1e-6,
    "S_WEIGHT_DECAY": 1e-4,

    # paper loss weights
    "LAMBDA_U": 1.0,
    "DICE_EXCLUDE_BG": True,

    # wandb
    "W_USE": True,
    "W_PROJECT": "SSDA_MM_WHS",

    # overlay
    "LOG_VAL_OVERLAYS": True,
    "W_LOG_OVERLAY_MAX": 108,
    "OVERLAY_ONLY_FOREGROUND": True,

    # save
    "SAVE_DIR": str(ROOT / "experiments" / "dual_uncertainty"),
}

# ============================================================
# WANDB HELPERS
# ============================================================
def wandb_setup_metrics() -> None:
    if wandb is None:
        return
    num_classes = int(CFG["N_CLASSES"])
    wandb.define_metric("epoch")

    def _keys(prefix: str) -> List[str]:
        ks = [
            f"{prefix}/total_loss_epoch",
            f"{prefix}/ce_loss_epoch",
            f"{prefix}/dice_loss_epoch",
            f"{prefix}/dice_all_epoch",
            f"{prefix}/dice_fg_epoch",
            f"{prefix}/slices_used_epoch",
            f"{prefix}/slices_total_epoch",
        ]
        ks += [f"{prefix}/dice_c{c}_epoch" for c in range(num_classes)]
        return ks

    keys: List[str] = []
    for p in ["teacher/train", "teacher/val", "S1/train", "S1/val", "S2/train", "S2/val"]:
        keys += _keys(p)
    keys += ["teacher/val_overlay_count_epoch", "S1/val_overlay_count_epoch", "S2/val_overlay_count_epoch"]

    for k in keys:
        wandb.define_metric(k, step_metric="epoch")


def wandb_log_epoch(prefix: str, out: Dict[str, Any], global_step: int, epoch: int, num_classes: int) -> None:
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
# EVAL WITH OVERLAY (log step baseline)
# ============================================================
@torch.no_grad()
def eval_one_epoch_with_overlay(
    model: nn.Module,
    loader: DataLoader,
    sup_crit: SupDiceCELoss,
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
        gt = batch["mask"].to(device, non_blocking=True).long()

        logits_m, _logits_a = model(img)
        sup = sup_crit(logits_m, gt)

        bs = img.size(0)
        m_total.update(float(sup["sup"].item()), bs)
        m_ce.update(float(sup["ce"].item()), bs)
        m_dice.update(float(sup["dice"].item()), bs)

        meter.update(logits_m, gt)
        di = dice_batch_filtered(logits_m, gt, num_classes)

        if use_wandb:
            dpc = di["dice_pc"]
            log: Dict[str, Any] = {
                f"{prefix}/total_loss_step": float(sup["sup"].item()),
                f"{prefix}/ce_loss_step": float(sup["ce"].item()),
                f"{prefix}/dice_loss_step": float(sup["dice"].item()),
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

        if use_wandb and log_overlay and collected < overlay_max:
            pred = torch.argmax(logits_m, dim=1)
            img_np = img.detach().cpu().numpy()[:, 0]
            gt_np = gt.detach().cpu().numpy()
            pr_np = pred.detach().cpu().numpy()

            vol_ids = batch.get("vol_id", ["?"] * bs)
            slices = batch.get("slice", ["?"] * bs)

            for i in range(bs):
                if collected >= overlay_max:
                    break
                if overlay_only_foreground and (not has_foreground(gt_np[i])) and (not has_foreground(pr_np[i])):
                    continue
                ov_gt = overlay(img_np[i], gt_np[i])
                ov_pr = overlay(img_np[i], pr_np[i])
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
# SNAPSHOT HELPERS (resume folder)
# ============================================================
def _parse_epoch_from_name(p: Path) -> int:
    m = re.search(r"epoch(\d+)", p.stem)
    return int(m.group(1)) if m else -1


def collect_snapshot_paths(exp_dir: Path) -> List[Path]:
    """
    Ưu tiên:
    1) CFG["SNAPSHOT_DIR_PATH"] nếu có
    2) exp_dir/teacher_snapshots nếu tồn tại
    Trả về list snapshot *.pt, sort theo epoch tăng dần (nếu parse được), fallback sort theo tên.
    """
    snap_dir_cfg = str(CFG.get("SNAPSHOT_DIR_PATH", "")).strip()
    if snap_dir_cfg:
        snap_dir = Path(snap_dir_cfg)
    else:
        snap_dir = exp_dir / "teacher_snapshots"

    if not snap_dir.exists():
        print(f"[SNAPSHOT] Không thấy thư mục snapshots: {snap_dir}")
        return []

    snaps = sorted(list(snap_dir.glob("*.pt")))
    if len(snaps) == 0:
        print(f"[SNAPSHOT] Thư mục snapshots rỗng: {snap_dir}")
        return []

    # sort ổn định theo epoch nếu có
    epochs = [_parse_epoch_from_name(p) for p in snaps]
    if all(e >= 0 for e in epochs):
        snaps = sorted(snaps, key=lambda x: _parse_epoch_from_name(x))
    else:
        snaps = sorted(snaps, key=lambda x: x.name)

    print(f"[SNAPSHOT] Dùng thư mục: {snap_dir}")
    print(f"[SNAPSHOT] Tổng snapshot: {len(snaps)} | first={snaps[0].name} | last={snaps[-1].name}")
    return snaps

# ============================================================
# PHASE 1: PRETRAIN TEACHER + SNAPSHOTS (có resume thủ công)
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
    print("\n[PHASE 1] Pre-train TEACHER (DualDecoderUNet) trên MRI labeled + snapshots.")

    num_classes = int(CFG["N_CLASSES"])
    sup_crit = SupDiceCELoss(num_classes=num_classes, dice_exclude_bg=bool(CFG["DICE_EXCLUDE_BG"]))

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

    # -------- RESUME thủ công teacher --------
    manual_resume = str(CFG.get("TEACHER_RESUME_PATH", "")).strip()
    if manual_resume:
        p = Path(manual_resume)
        if not p.exists():
            raise FileNotFoundError(f"TEACHER_RESUME_PATH không tồn tại: {p}")
        print(f"[RESUME TEACHER MANUAL] {p}")
        ck = load_ckpt(p, device=device)
        # hỗ trợ teacher_best (weights-only) hoặc teacher_last (full)
        if "teacher" in ck and isinstance(ck["teacher"], dict):
            teacher.load_state_dict(ck["teacher"], strict=True)
        elif "model" in ck and isinstance(ck["model"], dict):
            teacher.load_state_dict(ck["model"], strict=True)
        else:
            # fallback: assume weights dict
            teacher.load_state_dict(ck, strict=True)

        # nếu có optimizer/scheduler trong ck thì resume luôn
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
        print(f"[RESUME TEACHER MANUAL] start_epoch={start_epoch} | best_val_fg={best_val_fg:.4f} | global_step={global_step}")

    # -------- AUTO RESUME teacher_last trong exp_dir --------
    elif bool(CFG["TEACHER_AUTO_RESUME"]) and teacher_last.exists():
        print(f"[RESUME TEACHER AUTO] {teacher_last}")
        ck = load_ckpt(teacher_last, device=device)
        teacher.load_state_dict(ck["teacher"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if scaler is not None and ck.get("scaler", None) is not None:
            scaler.load_state_dict(ck["scaler"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        best_val_fg = float(ck.get("best_val_fg", -1.0))
        bad_count = int(ck.get("bad_count", 0))
        global_step = int(ck.get("global_step", global_step))
        print(f"[RESUME TEACHER AUTO] start_epoch={start_epoch} | best_val_fg={best_val_fg:.4f} | global_step={global_step}")

    snapshot_paths: List[Path] = []

    # Nếu đã vượt T_EPOCHS thì skip train, nhưng vẫn trả snapshot_paths từ folder (nếu có)
    if start_epoch > int(CFG["T_EPOCHS"]):
        print(f"[PHASE 1] start_epoch={start_epoch} > T_EPOCHS={CFG['T_EPOCHS']} => SKIP teacher training.")
        snapshot_paths = collect_snapshot_paths(exp_dir)
        return snapshot_paths, global_step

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
                logits_m, logits_a = teacher(img)
                sup_m = sup_crit(logits_m, gt)
                sup_a = sup_crit(logits_a, gt)
                sup_loss = 0.5 * (sup_m["sup"] + sup_a["sup"])

            if scaler is None:
                sup_loss.backward()
                optimizer.step()
            else:
                scaler.scale(sup_loss).backward()
                scaler.step(optimizer)
                scaler.update()

            bs = img.size(0)
            m_total.update(float(sup_m["sup"].item()), bs)
            m_ce.update(float(sup_m["ce"].item()), bs)
            m_dice.update(float(sup_m["dice"].item()), bs)
            meter.update(logits_m.detach(), gt)

            if use_wandb:
                di = dice_batch_filtered(logits_m.detach(), gt, num_classes)
                dpc = di["dice_pc"]
                log: Dict[str, Any] = {
                    "teacher/train_total_loss_step": float(sup_m["sup"].item()),
                    "teacher/train_ce_loss_step": float(sup_m["ce"].item()),
                    "teacher/train_dice_loss_step": float(sup_m["dice"].item()),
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

        # train epoch log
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

        # val
        lr_now = float(optimizer.param_groups[0]["lr"])
        val_out, global_step = eval_one_epoch_with_overlay(
            model=teacher,
            loader=dl_val,
            sup_crit=sup_crit,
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

        # snapshots
        if epoch in list(CFG["SNAPSHOT_EPOCHS"]):
            sp = snap_dir / f"teacher_epoch{epoch}.pt"
            if not sp.exists():
                save_ckpt(sp, {"model": teacher.state_dict(), "epoch": epoch})
                print(f"[SNAPSHOT] lưu epoch {epoch}: {sp}")
            else:
                print(f"[SNAPSHOT] đã có epoch {epoch}, dùng lại: {sp}")
            snapshot_paths.append(sp)

        # last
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

        # best theo dice_fg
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

    # Sau khi train xong, nếu user có snapshot folder, ưu tiên load lại từ folder để chắc chắn không rỗng
    snapshot_paths = collect_snapshot_paths(exp_dir) if (str(CFG.get("SNAPSHOT_DIR_PATH", "")).strip() or (exp_dir / "teacher_snapshots").exists()) else snapshot_paths
    return snapshot_paths, global_step


# ============================================================
# PHASE 2: LOAD SNAPSHOTS + RANK
# ============================================================
@torch.no_grad()
def load_snapshot_models(snapshot_paths: List[Path], device: torch.device) -> List[nn.Module]:
    models: List[nn.Module] = []
    for sp in snapshot_paths:
        obj = torch.load(str(sp), map_location=device, weights_only=False)
        m = DualDecoderUNet(n_channels=int(CFG["N_CHANNELS"]), n_classes=int(CFG["N_CLASSES"])).to(device)
        state = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
        m.load_state_dict(state, strict=True)
        m.eval()
        freeze_(m)
        models.append(m)
    return models


@torch.no_grad()
def sample_uncertainty_eq1(snapshot_models: List[nn.Module], img: torch.Tensor) -> Tuple[np.ndarray, float]:
    probs: List[torch.Tensor] = []
    for m in snapshot_models:
        lm, _la = m(img)
        probs.append(torch.softmax(lm, dim=1))

    if len(probs) == 0:
        raise RuntimeError("snapshot_models rỗng -> không thể tính Eq.(1). Hãy set SNAPSHOT_DIR_PATH đúng hoặc train Phase 1 tạo snapshot.")

    p_ref = probs[-1]
    if len(probs) == 1:
        u = torch.zeros((), device=p_ref.device)
    else:
        diffs = [(p - p_ref) ** 2 for p in probs[:-1]]
        u = torch.stack(diffs, dim=0).mean()

    pred_ref = torch.argmax(p_ref, dim=1)[0].detach().cpu().numpy()
    return pred_ref, float(u.item())


def rank_unlabeled(
    ds_u,
    snapshot_models: List[nn.Module],
    device: torch.device,
    exp_dir: Path,
    use_wandb: bool,
    global_step: int,
) -> Tuple[List[int], List[int]]:
    print("\n[PHASE 2] Rank unlabeled theo sample-level uncertainty (Eq.1) => Du1/Du2.")

    if len(snapshot_models) == 0:
        raise RuntimeError(
            "Không có snapshot_models để rank.\n"
            "- Hãy set CFG['SNAPSHOT_DIR_PATH'] trỏ tới thư mục teacher_snapshots\n"
            "- Hoặc chạy Phase 1 để tạo snapshots theo SNAPSHOT_EPOCHS."
        )

    n_total = len(ds_u)
    max_rank = int(CFG["RANK_MAX_SLICES"])
    n_proc = min(n_total, max_rank) if max_rank > 0 else n_total

    fg_only = bool(CFG["FG_ONLY_RANK"])
    unc = np.full((n_proc,), np.inf, dtype=np.float64)
    fg_mask = np.zeros((n_proc,), dtype=np.bool_)

    pbar = tqdm(range(n_proc), desc="[RANK] Unlabeled", leave=False)
    for idx in pbar:
        s = ds_u[idx]
        img = s["image"].unsqueeze(0).to(device)

        pred_ref, u = sample_uncertainty_eq1(snapshot_models, img)
        has_fg = bool(np.any(pred_ref > 0))
        fg_mask[idx] = has_fg

        if fg_only and (not has_fg):
            continue

        unc[idx] = float(u)
        pbar.set_postfix({"U": f"{unc[idx]:.6f}", "fg": int(has_fg)})

    order = np.argsort(unc)
    ranked = order[np.isfinite(unc[order])]
    k = int(round(len(ranked) * float(CFG["DU1_RATIO"])))
    du1 = ranked[:k].tolist()
    du2 = ranked[k:].tolist()

    not_ranked = np.where(~np.isfinite(unc))[0].tolist()
    du2 = du2 + not_ranked

    fg_count = int(fg_mask.sum())
    print(f"Tổng unlabeled slices: {n_proc}/{n_total}")
    print(f"FG slices (pred snapshot cuối): {fg_count} | BG-only: {n_proc - fg_count}")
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
# SELF-TRAIN STAGE (paper Eq.4)
# ============================================================
def train_stage(
    stage: str,
    student: nn.Module,
    teacher: nn.Module,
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
    lam_u = float(CFG["LAMBDA_U"])

    sup_crit = SupDiceCELoss(num_classes=num_classes, dice_exclude_bg=bool(CFG["DICE_EXCLUDE_BG"]))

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

    print(f"\n[{stage}] Self-train paper: Dl + Du | lambda_u={lam_u} | unlabeled_slices={len(dl_u.dataset)}")

    teacher.eval()
    freeze_(teacher)

    for epoch in range(1, int(max_epochs) + 1):
        student.train()

        m_sup = AverageMeter()
        m_sup_ce = AverageMeter()
        m_sup_dice = AverageMeter()

        m_uns = AverageMeter()
        m_uns_ce = AverageMeter()
        m_uns_dkl = AverageMeter()

        meter_l = DiceMeterFiltered(num_classes)

        n_steps = max(len(dl_l), len(dl_u))
        pbar = tqdm(range(n_steps), desc=f"[{stage} TRAIN] Epoch {epoch}", leave=False)

        for _ in pbar:
            b_l = next(it_l)
            b_u = next(it_u)

            img_l = b_l["image"].to(device, non_blocking=True)
            gt_l = b_l["mask"].to(device, non_blocking=True).long()
            img_u = b_u["image"].to(device, non_blocking=True)

            # pseudo từ TEACHER (2 decoder)
            with torch.no_grad():
                t_m, t_a = teacher(img_u)
                pseudo_u = make_pseudo_from_two_decoders(t_m, t_a)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", enabled=(scaler is not None)):
                # supervised labeled (supervise cả main+aux)
                s_m_l, s_a_l = student(img_l)
                sup_m = sup_crit(s_m_l, gt_l)
                sup_a = sup_crit(s_a_l, gt_l)
                sup = 0.5 * (sup_m["sup"] + sup_a["sup"])

                # unsup Eq.4: Dkl(student main||aux)
                s_m_u, s_a_u = student(img_u)
                uns_dict = rectified_ce_unsup_loss(s_m_u, s_a_u, pseudo_u)
                uns = uns_dict["unsup"]

                loss = sup + lam_u * uns

            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            m_sup.update(float(sup_m["sup"].item()), img_l.size(0))
            m_sup_ce.update(float(sup_m["ce"].item()), img_l.size(0))
            m_sup_dice.update(float(sup_m["dice"].item()), img_l.size(0))

            m_uns.update(float(uns.item()), img_u.size(0))
            m_uns_ce.update(float(uns_dict["unsup_ce"].item()), img_u.size(0))
            m_uns_dkl.update(float(uns_dict["unsup_dkl"].item()), img_u.size(0))

            meter_l.update(s_m_l.detach(), gt_l)

            if use_wandb:
                di = dice_batch_filtered(s_m_l.detach(), gt_l, num_classes)
                dpc = di["dice_pc"]
                log: Dict[str, Any] = {
                    f"{stage}/loss_sup_step": float(sup_m["sup"].item()),
                    f"{stage}/loss_uns_step": float(uns.item()),
                    f"{stage}/loss_total_step": float(loss.item()),
                    f"{stage}/dice_all_labeled_step": float(di["dice_all"]),
                    f"{stage}/dice_fg_labeled_step": float(di["dice_fg"]),
                    f"{stage}/slices_used_step": int(di["slices_used"]),
                    f"{stage}/slices_total_step": int(di["slices_total"]),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "epoch": int(epoch),
                    f"{stage}/unsup_ce_step": float(uns_dict["unsup_ce"].item()),
                    f"{stage}/unsup_dkl_step": float(uns_dict["unsup_dkl"].item()),
                }
                for c in range(num_classes):
                    log[f"{stage}/dice_c{c}_labeled_step"] = float(dpc[c].item())
                wandb.log(log, step=int(global_step))

            global_step += 1
            pbar.set_postfix({
                "Lsup": f"{m_sup.avg:.3f}",
                "Luns": f"{m_uns.avg:.3f}",
                "Dkl": f"{m_uns_dkl.avg:.3f}",
                "dice_fg(l)": f"{meter_l.compute()['dice_fg']:.3f}",
            })

        # train epoch log
        tr = meter_l.compute()
        dpc_tr = tr["dice_pc"]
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
            wandb.log({
                "epoch": int(epoch),
                f"{stage}/loss_sup_epoch": float(m_sup.avg),
                f"{stage}/loss_uns_epoch": float(m_uns.avg),
                f"{stage}/loss_total_epoch": float(m_sup.avg + lam_u * m_uns.avg),
                f"{stage}/unsup_ce_epoch": float(m_uns_ce.avg),
                f"{stage}/unsup_dkl_epoch": float(m_uns_dkl.avg),
            }, step=int(global_step))

        # val + overlay
        lr_now = float(optimizer.param_groups[0]["lr"])
        val_out, global_step = eval_one_epoch_with_overlay(
            model=student,
            loader=dl_val,
            sup_crit=sup_crit,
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

        save_ckpt(last_path, {
            "epoch": epoch,
            "global_step": global_step,
            "student": student.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_val_fg": best_fg,
            "bad_count": bad,
        })

        score = float(val_out["dice_fg"])
        if score > best_fg + 1e-6:
            best_fg = score
            bad = 0
            save_ckpt(best_path, {
                "epoch": epoch,
                "global_step": global_step,
                "student": student.state_dict(),
                "best_val_fg": best_fg,
            })
            print(f"[{stage} BEST] best dice_fg={best_fg:.4f} tại epoch {epoch}")
        else:
            bad += 1
            print(f"[{stage}] không cải thiện ({bad}/{patience}) | best={best_fg:.4f}")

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

    exp_dir = Path(CFG["SAVE_DIR"]) / str(CFG["EXP_NAME"])
    exp_dir.mkdir(parents=True, exist_ok=True)

    print("========== DUAL UNCERTAINTY (PAPER) | MM-WHS 2D ==========")
    print(f"Thiết bị: {device}")
    print(f"Lưu vào: {exp_dir.resolve()}")
    print("----------------------------------------------------------")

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

    dl_l = DataLoader(ds_l, batch_size=int(CFG["BATCH_L"]), shuffle=True,
                      num_workers=int(CFG["NUM_WORKERS"]), pin_memory=bool(CFG["PIN_MEMORY"]), drop_last=True)
    dl_val = DataLoader(ds_val, batch_size=int(CFG["BATCH_L"]), shuffle=False,
                        num_workers=int(CFG["NUM_WORKERS"]), pin_memory=bool(CFG["PIN_MEMORY"]), drop_last=False)

    use_wandb = bool(CFG["W_USE"]) and _HAS_WANDB
    if use_wandb:
        wandb.init(project=str(CFG["W_PROJECT"]), name=str(CFG["EXP_NAME"]), config=CFG)
        wandb_setup_metrics()

    global_step = 0

    # ---------------- Phase 1: Teacher ----------------
    teacher = DualDecoderUNet(n_channels=int(CFG["N_CHANNELS"]), n_classes=int(CFG["N_CLASSES"])).to(device)
    snapshot_paths, global_step = pretrain_teacher_and_snapshots(
        teacher=teacher,
        dl_l=dl_l,
        dl_val=dl_val,
        device=device,
        exp_dir=exp_dir,
        use_wandb=use_wandb,
        global_step=global_step,
    )

    # Nếu snapshot_paths rỗng mà bạn có snapshots trên disk -> set CFG["SNAPSHOT_DIR_PATH"]!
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
    dl_du1 = DataLoader(ds_du1, batch_size=int(CFG["BATCH_U"]), shuffle=True,
                        num_workers=int(CFG["NUM_WORKERS"]), pin_memory=bool(CFG["PIN_MEMORY"]), drop_last=True)
    dl_du_all = DataLoader(ds_u, batch_size=int(CFG["BATCH_U"]), shuffle=True,
                           num_workers=int(CFG["NUM_WORKERS"]), pin_memory=bool(CFG["PIN_MEMORY"]), drop_last=True)

    # ---------------- Phase 3: Init Student from Teacher ----------------
    print("\n[PHASE 3] Khởi tạo STUDENT từ TEACHER (state_dict).")
    student = DualDecoderUNet(n_channels=int(CFG["N_CHANNELS"]), n_classes=int(CFG["N_CLASSES"])).to(device)
    student.load_state_dict(teacher.state_dict(), strict=True)

    if use_wandb:
        wandb.log({"phase/enter": 3, "epoch": 0}, step=int(global_step))

    # ---------------- Phase 4: Stage-1 ----------------
    best_s1, global_step = train_stage(
        stage="S1",
        student=student,
        teacher=teacher,
        dl_l=dl_l,
        dl_u=dl_du1,
        dl_val=dl_val,
        device=device,
        exp_dir=exp_dir,
        use_wandb=use_wandb,
        global_step=global_step,
        max_epochs=int(CFG["S1_EPOCHS"]),
    )

    # load best S1 trước khi sang S2
    ck_s1 = torch.load(str(best_s1), map_location=device, weights_only=False)
    student.load_state_dict(ck_s1["student"], strict=True)

    if use_wandb:
        wandb.log({"phase/enter": 5, "epoch": 0}, step=int(global_step))

    # ---------------- Phase 5: Stage-2 ----------------
    _best_s2, global_step = train_stage(
        stage="S2",
        student=student,
        teacher=teacher,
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