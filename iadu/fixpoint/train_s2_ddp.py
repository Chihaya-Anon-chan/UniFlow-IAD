#!/usr/bin/env python3
"""S2 Bidirectional FIXPOINT Multi-GPU DDP Trainer for SenseNova-U1.5-8B-MoT.

Trains ONLY the generation MoT expert (`_mot_gen`) via PEFT LoRA + the lightweight
strictly-monotone `MonotoneFieldCalibrator`, leaving the understanding expert (`_und`)
100% frozen (guaranteed 0% VLM catastrophic forgetting).

Pure FIXPOINT bidirectional training (ZERO external teacher in training loss):
  (a) Repair & CGF localization episodes:
      - L_field:      Focal + pos_weight BCE + Dice on `MonotoneFieldCalibrator(||D_adapted||_2)`
      - L_margin:     Top-1% hard-negative contrastive margin directly on raw CGF `||D_adapted||_2`
      - L_idem:       Fixed-point background (M=0) and normal-image pixel MSE `R(x) = x`
      - L_dir_anchor: Cosine direction anchor `mean_{M=1}[1 - cos(D_adapted, D_pre.detach())]`
                      preserving pretrained causal repair direction (+D) while allowing amplitude sharpening
  (b) Controllable defect injection episodes (`x_n + mask + inject_prompt -> x_a`):
      - L_inj_vel:    Pixel-space rectified-flow velocity MSE strictly inside `M=1`
      - L_inj_idem:   Exact fixed-point idempotence MSE strictly outside `M=0` (`x0_pred == x_n`)

Zero-leakage multi-source dataset mixture:
  - `Real-IAD` (`RealIADZipDataset`, zero unpacking)
  - Optional `Real-IAD_Variety` zip directory (zero unpacking)
  - Optional `Counterfactual-IAD` JSONL (defect-specific `repair_prompt` / `inject_prompt`)
  - On-the-fly procedural structural (`iadu/synth/procedural.py`) + logical anomaly episodes
    (`missing_region`, `duplicate_part`, `misplaced_swap`) for MVTec LOCO generalization

Supports `torchrun` multi-GPU DDP (coalesced per-dtype gradient all-reduce, deadlock-free under
mixed repair/injection episodes and `disable_adapter()`), linear warmup + cosine LR schedule,
atomic preemption-safe resumable checkpoints (`--resume auto|must|never` saving `lora_adapter/`,
`calibrator.pt`, `trainer_state.pt`), and rank-0 periodic zero-shot dev evaluation on
`reinad_dev_mvtec`.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any, Mapping, Sequence
import zipfile

import cv2
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from iadu.data.lineage import is_heldout
from iadu.data.realiad import RealIADItem, RealIADZipDataset, extract_camera_view
from iadu.data.sources import load_mvtec_style
from iadu.eval.bucket_eval import defect_short_axis_px, evaluate_by_defect_width
from iadu.eval.seg_eval import load_mask
from iadu.eval.seg_metrics import category_metrics
from iadu.fixpoint.cgf import MonotoneFieldCalibrator, field_supervision_loss
from iadu.fixpoint.fast_cgf import (
    DEFAULT_PROMPT_NORM,
    compute_cgf_batched,
    cosine_direction_anchor,
    topk_image_score,
)
from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter, _pil_to_norm_tensor
from iadu.synth import procedural as synth_procedural


MOT_GEN_LORA_TARGET_REGEX = (
    r".*(q_proj_mot_gen|k_proj_mot_gen|v_proj_mot_gen|o_proj_mot_gen"
    r"|mlp_mot_gen\.(gate_proj|up_proj|down_proj))$"
)

DEFAULT_INJECT_PROMPT_TPL = (
    "Using Image-1 as the binary target mask (white region), synthesize a realistic {defect_desc} "
    "defect onto the {category} in Image-2 strictly inside the masked region while keeping all "
    "unmasked pixels identical."
)

DEFAULT_PROMPT_NORM_ZERO_SHOT = (
    "Inspect this industrial part and remove any surface defect, scratch, crack, stain, "
    "contamination, deformation, or missing/misplaced anomaly, restoring it to normal "
    "defect-free condition while preserving all normal regions identically."
)

REAL_IAD_CLASS_NAMES: dict[str, str] = {
    "AK": "pit or dent",
    "BX": "deformation or bend",
    "CH": "surface abrasion or scuff",
    "HS": "surface scratch",
    "PS": "crack or breakage",
    "QS": "missing part",
    "YW": "foreign object contamination",
    "ZW": "stain or discoloration",
    "OK": "normal surface",
}


# ---------------------------------------------------------------------------
# Distributed helpers & _mot_gen-only LoRA guard
# ---------------------------------------------------------------------------


def init_distributed(timeout_minutes: int = 60) -> tuple[int, int, int, str]:
    """Initialize PyTorch DDP from `torchrun` env vars, or return single-process CPU/GPU defaults."""
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        backend = "nccl"
    else:
        device = "cpu"
        backend = "gloo"

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend=backend,
            timeout=timedelta(minutes=timeout_minutes),
        )
    return rank, local_rank, world_size, device


def barrier_if_distributed() -> None:
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.barrier()


def broadcast_trainable_params(params: Sequence[nn.Parameter], src: int = 0) -> None:
    """Broadcast trainable parameters from rank `src` so all DDP ranks start identical."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return
    with torch.no_grad():
        for p in params:
            dist.broadcast(p.data, src=src)


def sync_gradients_ddp(params: Sequence[nn.Parameter]) -> None:
    """Coalesced per-dtype gradient all-reduce across DDP ranks.

    Zero-fills any `p.grad is None` before reduction (critical when some ranks execute defect
    injection episodes where `MonotoneFieldCalibrator` is unused while other ranks execute
    repair episodes), guaranteeing zero DDP deadlocks and full compatibility with
    `disable_adapter()` and `_it2i_prefix_forward()`.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return
    world_size = dist.get_world_size()
    if world_size <= 1 or not params:
        return

    by_key: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = defaultdict(list)
    for p in params:
        if not p.requires_grad:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
        by_key[(p.grad.device, p.grad.dtype)].append(p.grad)

    inv_ws = 1.0 / float(world_size)
    for grads in by_key.values():
        if len(grads) == 1:
            dist.all_reduce(grads[0], op=dist.ReduceOp.SUM)
            grads[0].mul_(inv_ws)
            continue
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.mul_(inv_ws)
        for g, synced in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
            g.copy_(synced)


def attach_mot_gen_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
) -> nn.Module:
    """Attach LoRA EXCLUSIVELY to SenseNova-U1.5 `_mot_gen` generation-expert projections."""
    from peft import LoraConfig, get_peft_model

    for p in model.parameters():
        p.requires_grad_(False)

    cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=MOT_GEN_LORA_TARGET_REGEX,
    )
    peft_model = get_peft_model(model, cfg)
    assert_mot_gen_only_trainable(peft_model)
    return peft_model


def assert_mot_gen_only_trainable(model: nn.Module) -> int:
    """Verify programmatically that EVERY trainable parameter belongs exclusively to `_mot_gen`."""
    bad_names: list[str] = []
    n_trainable = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n_trainable += p.numel()
        if "_mot_gen" not in name or "lora_" not in name:
            bad_names.append(name)
    if bad_names:
        raise RuntimeError(
            f"Non-_mot_gen trainable parameters detected (violates 0% VLM forgetting): {bad_names[:8]}"
        )
    return n_trainable


# ---------------------------------------------------------------------------
# Pure FIXPOINT bidirectional loss functions
# ---------------------------------------------------------------------------


def compute_margin_loss(
    amp: torch.Tensor,
    mask_hw: torch.Tensor,
    margin: float = 0.20,
    beta: float = 8.0,
    hard_neg_frac: float = 0.01,
    normal_topk: int = 256,
) -> torch.Tensor:
    """Direct top-q% hard-negative contrastive margin on raw CGF amplitude `||D||_2`.

    - On anomalous images (`mask` has foreground & background): enforces
      `mean_{M=1}(||D||) - mean_{top-q% of M=0}(||D||) >= margin` via smooth softplus hinge.
    - On normal images (`M=0`): suppresses the top-K highest false-positive spikes.
    """
    amp_f = amp.float()
    m = mask_hw.to(device=amp_f.device, dtype=torch.float32)
    if m.ndim == 2:
        m = m[None, None]
    elif m.ndim == 3:
        m = m[:, None]
    if amp_f.ndim == 2:
        amp_f = amp_f[None]
    elif amp_f.ndim == 4 and amp_f.shape[1] == 1:
        amp_f = amp_f[:, 0]

    if m.shape[-2:] != amp_f.shape[-2:]:
        m = F.interpolate(m, size=amp_f.shape[-2:], mode="nearest")

    bsz = amp_f.shape[0]
    losses: list[torch.Tensor] = []
    for i in range(bsz):
        a_flat = amp_f[i].reshape(-1)
        m_bool = m[i, 0].reshape(-1) > 0.5
        if m_bool.any() and (~m_bool).any():
            pos_mean = a_flat[m_bool].mean()
            bg_vals = a_flat[~m_bool]
            k_hard = min(bg_vals.numel(), max(64, int(math.ceil(float(hard_neg_frac) * bg_vals.numel()))))
            hard_bg = bg_vals.topk(k_hard).values.mean()
            losses.append(F.softplus(float(beta) * (float(margin) - (pos_mean - hard_bg))) / float(beta))
        else:
            k_top = min(int(normal_topk), a_flat.numel())
            losses.append(a_flat.topk(k_top).values.mean())
    return torch.stack(losses).mean()


def compute_repair_losses(
    x0_cond: torch.Tensor,
    x0_null: torch.Tensor,
    x_src: torch.Tensor,
    mask_hw: torch.Tensor,
    calibrator: MonotoneFieldCalibrator,
    d_pretrained: torch.Tensor | None = None,
    x_clean: torch.Tensor | None = None,
    *,
    lambda_field: float = 1.0,
    lambda_margin: float = 1.0,
    lambda_idem: float = 2.0,
    lambda_dir_anchor: float = 0.5,
    lambda_repair_clean: float = 10.0,
    lambda_range: float = 0.5,
    pos_weight: float = 4.0,
    focal_gamma: float = 2.0,
    margin_target: float = 0.20,
) -> dict[str, torch.Tensor]:
    """Compute Pure FIXPOINT repair & CGF localization losses (NO external teacher).

    Args:
        x0_cond:      `[B, 3, H, W]` adapted repair prediction (with gradients into `_mot_gen` LoRA).
        x0_null:      `[B, 3, H, W]` frozen null-text anchor prediction.
        x_src:        `[B, 3, H, W]` normalized source query image in `[-1, 1]`.
        mask_hw:      `[B, 1, H, W]` binary anomaly mask (`1` defect, `0` normal/background).
        calibrator:   `MonotoneFieldCalibrator` mapping CGF amplitude -> pixel logits.
        d_pretrained: optional `[B, 3, H, W]` frozen pretrained displacement `x0_pre - x0_null`.
        x_clean:      optional `[B, 3, H, W]` known clean pre-defect ground-truth image in `[-1, 1]`
                      (available on procedural structural/logical episodes) for `L_repair_clean`
                      pixel-space restoration supervision inside `M=1`.
    """
    x0_c = x0_cond.float()
    x0_n = x0_null.detach().float()
    x_s = x_src.detach().float()
    m = mask_hw.to(device=x0_c.device, dtype=torch.float32)
    if m.ndim == 3:
        m = m[:, None]
    if m.shape[-2:] != x0_c.shape[-2:]:
        m = (F.interpolate(m, size=x0_c.shape[-2:], mode="nearest") > 0.5).float()

    d_adapted = x0_c - x0_n
    amp = d_adapted.pow(2).sum(dim=1).add(1e-8).sqrt()  # [B, H, W]

    logits = calibrator(amp)
    l_field = field_supervision_loss(
        logits,
        m[:, 0],
        dice_weight=1.0,
        pos_weight=pos_weight,
        focal_gamma=focal_gamma,
    )

    if lambda_margin > 0.0:
        l_margin = compute_margin_loss(amp, m, margin=margin_target)
    else:
        l_margin = x0_c.sum() * 0.0

    bg = 1.0 - m
    l_idem = ((x0_c - x_s).pow(2) * bg).sum() / bg.sum().clamp_min(1.0) / float(x0_c.shape[1])

    if lambda_dir_anchor > 0.0 and d_pretrained is not None:
        l_dir = cosine_direction_anchor(d_adapted, d_pretrained, m)
    else:
        l_dir = x0_c.sum() * 0.0

    if lambda_repair_clean > 0.0 and x_clean is not None and (m > 0.5).any():
        x_cl = x_clean.detach().float()
        if x_cl.shape[-2:] != x0_c.shape[-2:]:
            x_cl = F.interpolate(x_cl, size=x0_c.shape[-2:], mode="bilinear", align_corners=False)
        l_repair_clean = ((x0_c - x_cl).pow(2) * m).sum() / m.sum().clamp_min(1.0) / float(x0_c.shape[1])
    else:
        l_repair_clean = x0_c.sum() * 0.0

    l_range = (x0_c.abs() - 1.0).clamp_min(0.0).pow(2).mean()

    total = (
        float(lambda_field) * l_field
        + float(lambda_margin) * l_margin
        + float(lambda_idem) * l_idem
        + float(lambda_dir_anchor) * l_dir
        + float(lambda_repair_clean) * l_repair_clean
        + float(lambda_range) * l_range
    )
    return {
        "total": total,
        "field": l_field,
        "margin": l_margin,
        "idem": l_idem,
        "dir_anchor": l_dir,
        "repair_clean": l_repair_clean,
        "range": l_range,
    }


def multiscale_sobel_detail_loss(
    x0_pred: torch.Tensor,
    x_target: torch.Tensor,
    mask_hw: torch.Tensor,
    scales: tuple[int, ...] = (1, 2, 4),
    l1_weight: float = 0.5,
    sobel_weight: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """High-frequency detail loss inside `M=1`: masked pixel L1 + multi-scale Sobel edge gradient L1.

    Uses boundary-preserving replacement `x0_masked = m * x0_pred + (1 - m) * x_target.detach()`
    before applying Sobel filters so:
      1. Defect boundary sharpness against the surrounding real surface is explicitly supervised.
      2. Pixels strictly outside `M=0` receive zero gradient from this term (cleanly decoupled
         from outside-mask fixed-point idempotence `l_inj_idem`).
      3. Returns `(total_detail, l1_loss, sobel_loss)`.
    """
    x0_p = x0_pred.float()
    xa = x_target.detach().float()
    m = mask_hw.to(device=x0_p.device, dtype=torch.float32)
    if m.ndim == 3:
        m = m[:, None]
    if m.shape[-2:] != x0_p.shape[-2:]:
        m = (F.interpolate(m, size=x0_p.shape[-2:], mode="nearest") > 0.5).float()

    if not (m > 0.5).any():
        z = x0_p.sum() * 0.0
        return z, z, z

    ch = int(x0_p.shape[1])
    l_l1 = ((x0_p - xa).abs() * m).sum() / m.sum().clamp_min(1.0) / float(ch)

    # Depthwise 3x3 Sobel kernels normalized by 4.0 so gradient magnitude matches pixel scale
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=x0_p.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3) / 4.0
    ky = kx.transpose(-1, -2).contiguous()
    kx_g = kx.expand(ch, 1, 3, 3)
    ky_g = ky.expand(ch, 1, 3, 3)

    x0_masked = m * x0_p + (1.0 - m) * xa
    sobel_terms: list[torch.Tensor] = []
    for s in scales:
        s_int = int(s)
        if s_int == 1:
            p_s, t_s, m_s = x0_masked, xa, m
        else:
            if x0_masked.shape[-2] // s_int < 4 or x0_masked.shape[-1] // s_int < 4:
                continue
            p_s = F.avg_pool2d(x0_masked, kernel_size=s_int, stride=s_int)
            t_s = F.avg_pool2d(xa, kernel_size=s_int, stride=s_int)
            m_s = F.max_pool2d(m, kernel_size=s_int, stride=s_int)
        if not (m_s > 0.5).any():
            continue
        p_pad = F.pad(p_s, (1, 1, 1, 1), mode="replicate")
        t_pad = F.pad(t_s, (1, 1, 1, 1), mode="replicate")
        gx_p = F.conv2d(p_pad, kx_g, groups=ch)
        gy_p = F.conv2d(p_pad, ky_g, groups=ch)
        gx_t = F.conv2d(t_pad, kx_g, groups=ch)
        gy_t = F.conv2d(t_pad, ky_g, groups=ch)
        diff = (gx_p - gx_t).abs() + (gy_p - gy_t).abs()
        sobel_terms.append((diff * m_s).sum() / m_s.sum().clamp_min(1.0) / float(ch))

    l_sobel = torch.stack(sobel_terms).mean() if sobel_terms else (x0_p.sum() * 0.0)
    l_detail = float(l1_weight) * l_l1 + float(sobel_weight) * l_sobel
    return l_detail, l_l1, l_sobel


def compute_injection_losses(
    v_pred_img: torch.Tensor,
    x0_pred: torch.Tensor,
    x_n: torch.Tensor,
    x_a: torch.Tensor,
    img_t: torch.Tensor,
    one_minus_t: float | torch.Tensor,
    mask_hw: torch.Tensor,
    *,
    lambda_inj_vel: float = 1.0,
    lambda_inj_idem: float = 2.0,
    lambda_inj_detail: float = 0.0,
    lambda_range: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Compute controllable defect-injection losses (`x_n + mask + inject_prompt -> x_a`).

    - Inside `M=1`: pixel-space rectified-flow velocity MSE `||(v_pred - v_target)||^2`
      where `v_target = (x_a - img_t) / max(1 - t, t_eps)` (SenseNova `t=0` noise -> `t=1` clean),
      plus optional high-frequency micro-detail loss `L_inj_detail` (pixel L1 + multi-scale Sobel
      edge gradient L1 on `x0_pred` vs `x_a`, controlled by `lambda_inj_detail`, CLI default `1.5`).
    - Outside `M=0`: exact fixed-point idempotence MSE `||x0_pred - x_n||^2`.
    - Global physical range guard keeping `x0_pred` in `[-1, 1]`.
    """
    vp = v_pred_img.float()
    x0_p = x0_pred.float()
    xn = x_n.detach().float()
    xa = x_a.detach().float()
    zt = img_t.detach().float()

    m = mask_hw.to(device=vp.device, dtype=torch.float32)
    if m.ndim == 3:
        m = m[:, None]
    if m.shape[-2:] != vp.shape[-2:]:
        m = (F.interpolate(m, size=vp.shape[-2:], mode="nearest") > 0.5).float()

    if isinstance(one_minus_t, torch.Tensor):
        denom = one_minus_t.to(device=vp.device, dtype=torch.float32)
        while denom.ndim < vp.ndim:
            denom = denom.unsqueeze(-1)
    else:
        denom = float(one_minus_t)

    v_target = (xa - zt) / denom
    ch = float(vp.shape[1])

    if (m > 0.5).any():
        l_inj_vel = ((vp - v_target).pow(2) * m).sum() / m.sum().clamp_min(1.0) / ch
    else:
        l_inj_vel = vp.sum() * 0.0

    bg = 1.0 - m
    if (bg > 0.5).any():
        l_inj_idem = ((x0_p - xn).pow(2) * bg).sum() / bg.sum().clamp_min(1.0) / ch
    else:
        l_inj_idem = x0_p.sum() * 0.0

    if float(lambda_inj_detail) > 0.0 and (m > 0.5).any():
        l_inj_detail, l_inj_l1, l_inj_sobel = multiscale_sobel_detail_loss(x0_p, xa, m)
    else:
        l_inj_detail = l_inj_l1 = l_inj_sobel = x0_p.sum() * 0.0

    l_range = (x0_p.abs() - 1.0).clamp_min(0.0).pow(2).mean()

    total = (
        float(lambda_inj_vel) * l_inj_vel
        + float(lambda_inj_idem) * l_inj_idem
        + float(lambda_inj_detail) * l_inj_detail
        + float(lambda_range) * l_range
    )
    return {
        "total": total,
        "inj_vel": l_inj_vel,
        "inj_idem": l_inj_idem,
        "inj_detail": l_inj_detail,
        "inj_l1": l_inj_l1,
        "inj_sobel": l_inj_sobel,
        "range": l_range,
    }


# ---------------------------------------------------------------------------
# LR scheduler & atomic resumable checkpoints
# ---------------------------------------------------------------------------


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int = 40,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup from 0 -> 1 over `warmup_steps`, then cosine decay to `min_lr_ratio`."""
    total = max(1, int(total_steps))
    warmup = max(0, min(int(warmup_steps), total))
    min_ratio = float(min_lr_ratio)

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        progress = min(1.0, max(0.0, float(step - warmup) / float(max(1, total - warmup))))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".part")
    with tmp.open("wb") as handle:
        torch.save(obj, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _fsync_dir_safe(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def save_s2_checkpoint(
    out_dir: str | Path,
    step: int,
    peft_model: nn.Module | None,
    calibrator: MonotoneFieldCalibrator,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    args_dict: dict[str, Any] | None = None,
    extra_state: dict[str, Any] | None = None,
    keep_last: int = 3,
) -> Path:
    """Atomically save `lora_adapter/`, `calibrator.pt`, and `trainer_state.pt`.

    Writes into `ckpt_step_<step:06d>.tmp/`, creates a `COMPLETE` marker, atomically replaces
    `ckpt_step_<step:06d>/`, and atomically updates `<out_dir>/latest`.
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    final_dir = root / f"ckpt_step_{step:06d}"
    tmp_dir = root / f"ckpt_step_{step:06d}.tmp"

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. LoRA adapter weights (`lora_adapter/`)
    lora_dir = tmp_dir / "lora_adapter"
    if peft_model is not None:
        if hasattr(peft_model, "save_pretrained"):
            peft_model.save_pretrained(lora_dir)
        else:
            lora_dir.mkdir(parents=True, exist_ok=True)
            trainable_sd = {
                k: v.detach().cpu()
                for k, v in peft_model.state_dict().items()
                if any(k == n and p.requires_grad for n, p in peft_model.named_parameters())
            }
            _atomic_torch_save(trainable_sd, lora_dir / "lora_weights.pt")

    # 2. Calibrator weights (`calibrator.pt`, compatible with eval_s1_fixpoint.py)
    _atomic_torch_save(
        {
            "step": int(step),
            "calibrator": calibrator.state_dict(),
            "args": args_dict or {},
        },
        tmp_dir / "calibrator.pt",
    )

    # 3. Full trainer state (`trainer_state.pt`: optimizer, scheduler, step, RNG)
    trainer_payload: dict[str, Any] = {
        "step": int(step),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "extra": extra_state or {},
        "args": args_dict or {},
    }
    if torch.cuda.is_available():
        trainer_payload["rng_cuda"] = torch.cuda.get_rng_state()
    _atomic_torch_save(trainer_payload, tmp_dir / "trainer_state.pt")

    (tmp_dir / "COMPLETE").write_text(f"{step}\n")
    _fsync_dir_safe(tmp_dir)

    if final_dir.exists():
        shutil.rmtree(final_dir)
    os.replace(tmp_dir, final_dir)

    pointer_tmp = root / "latest.part"
    pointer_tmp.write_text(final_dir.name + "\n")
    os.replace(pointer_tmp, root / "latest")
    _fsync_dir_safe(root)

    if keep_last > 0:
        complete = sorted(
            p for p in root.glob("ckpt_step_*")
            if p.is_dir() and not p.name.endswith(".tmp") and (p / "COMPLETE").exists()
        )
        for old in complete[:-keep_last]:
            shutil.rmtree(old, ignore_errors=True)

    return final_dir


def find_latest_s2_checkpoint(out_dir: str | Path) -> Path | None:
    """Return the latest complete S2 checkpoint directory under `out_dir`, ignoring `.tmp` dirs."""
    root = Path(out_dir)
    if not root.exists():
        return None
    pointer = root / "latest"
    if pointer.exists():
        name = pointer.read_text().strip()
        cand = root / name
        if cand.is_dir() and (cand / "COMPLETE").exists():
            return cand
    complete = sorted(
        p for p in root.glob("ckpt_step_*")
        if p.is_dir() and not p.name.endswith(".tmp") and (p / "COMPLETE").exists()
    )
    return complete[-1] if complete else None


def load_s2_checkpoint(
    ckpt_dir: str | Path,
    peft_model: nn.Module | None,
    calibrator: MonotoneFieldCalibrator,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Restore LoRA adapter, calibrator, optimizer, scheduler, RNG, and step in-place."""
    cdir = Path(ckpt_dir)
    if not (cdir / "COMPLETE").exists():
        raise FileNotFoundError(f"Incomplete S2 checkpoint (missing COMPLETE marker): {cdir}")

    # 1. Restore LoRA weights in-place so existing optimizer param pointers remain valid
    lora_dir = cdir / "lora_adapter"
    if peft_model is not None and lora_dir.exists():
        if (lora_dir / "adapter_config.json").exists():
            from peft import load_peft_weights, set_peft_model_state_dict

            weights = load_peft_weights(str(lora_dir), device=str(map_location))
            set_peft_model_state_dict(peft_model, weights)
        elif (lora_dir / "lora_weights.pt").exists():
            sd = torch.load(lora_dir / "lora_weights.pt", map_location=map_location, weights_only=False)
            peft_model.load_state_dict(sd, strict=False)

    # 2. Restore calibrator
    cal_path = cdir / "calibrator.pt"
    if cal_path.exists():
        cal_state = torch.load(cal_path, map_location=map_location, weights_only=False)
        calibrator.load_state_dict(cal_state["calibrator"])

    # 3. Restore trainer_state (optimizer, scheduler, step, RNG)
    state_path = cdir / "trainer_state.pt"
    if not state_path.exists():
        raise FileNotFoundError(f"Missing trainer_state.pt in {cdir}")
    state = torch.load(state_path, map_location=map_location, weights_only=False)

    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and "scheduler" in state:
        scheduler.load_state_dict(state["scheduler"])
    if restore_rng:
        if "rng_python" in state:
            random.setstate(state["rng_python"])
        if "rng_numpy" in state:
            np.random.set_state(state["rng_numpy"])
        if "rng_torch" in state:
            t_rng = state["rng_torch"]
            if isinstance(t_rng, torch.Tensor):
                torch.set_rng_state(t_rng.cpu())
        if "rng_cuda" in state and torch.cuda.is_available():
            c_rng = state["rng_cuda"]
            if isinstance(c_rng, torch.Tensor):
                torch.cuda.set_rng_state(c_rng.cpu())
    return state


# ---------------------------------------------------------------------------
# Multi-source zero-leakage datasets & procedural logical/structural episodes
# ---------------------------------------------------------------------------


def rasterize_binary_mask_hw(
    mask: np.ndarray | torch.Tensor,
    h: int,
    w: int,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Single-source-of-truth binary mask rasterization to `[1, 1, H, W]` float32."""
    if isinstance(mask, torch.Tensor):
        m_t = mask.to(device=device, dtype=torch.float32)
    else:
        m_t = torch.from_numpy(np.asarray(mask, dtype=np.float32)).to(device=device)
    if m_t.ndim == 2:
        m_t = m_t[None, None]
    elif m_t.ndim == 3:
        m_t = m_t[:, None]
    if m_t.shape[-2:] != (h, w):
        m_t = F.interpolate(m_t, size=(h, w), mode="nearest")
    return (m_t > 0.5).float()


def make_mask_condition_pil(mask: np.ndarray | torch.Tensor, size_wh: tuple[int, int] | None = None) -> Image.Image:
    """Render binary mask as crisp white-on-black RGB conditioning image for SenseNova-U1.5.

    When `mask` already matches `(size_wh[1], size_wh[0])` (e.g. from `rasterize_binary_mask_hw`),
    skips any secondary PIL resize to prevent 1px nearest-neighbor misalignment.
    """
    arr = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    if arr.ndim == 4:
        arr = arr[0, 0]
    elif arr.ndim == 3:
        arr = arr[0]
    m_u8 = ((arr > 0.5).astype(np.uint8) * 255)
    rgb = np.stack([m_u8, m_u8, m_u8], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")
    if size_wh is not None and img.size != (int(size_wh[0]), int(size_wh[1])):
        img = img.resize((int(size_wh[0]), int(size_wh[1])), Image.NEAREST)
    return img


def make_inpainted_normal_pil(q_img: Image.Image, mask: np.ndarray) -> Image.Image:
    """Erase defect inside `mask` via Telea inpainting while keeping `M=0` 100% pixel-identical."""
    arr = np.array(q_img.convert("RGB"), dtype=np.uint8)
    m = (np.asarray(mask) > 0.5).astype(np.uint8)
    if m.shape[:2] != arr.shape[:2]:
        m = cv2.resize(m, (arr.shape[1], arr.shape[0]), interpolation=cv2.INTER_NEAREST)
    if not m.any():
        return q_img.convert("RGB")
    m_dil = cv2.dilate(m * 255, np.ones((5, 5), np.uint8), iterations=1)
    inpainted = cv2.inpaint(arr, m_dil, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    # Keep M=0 identically equal to q_img so outside-mask idempotence target is exact
    out = np.where(m[..., None] > 0, inpainted, arr)
    return Image.fromarray(out, mode="RGB")


def _estimate_foreground_mask(img_rgb: np.ndarray) -> np.ndarray:
    """Fast heuristic foreground mask so procedural defects land on the industrial object."""
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_med = float(np.median(border))
    diff = np.abs(gray.astype(np.float32) - bg_med)
    fg = diff > max(12.0, float(np.percentile(diff, 35)))
    # Fall back to central 80% region if image is texture-filled (e.g. uniform surface)
    if fg.mean() < 0.08:
        fg = np.zeros((h, w), dtype=bool)
        mh, mw = max(1, h // 10), max(1, w // 10)
        fg[mh:h - mh, mw:w - mw] = True
    return fg


def synthesize_logical_anomaly(
    img_rgb: np.ndarray,
    fg: np.ndarray,
    rng: np.random.Generator,
    kind: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Synthesize MVTec-LOCO-style logical anomaly (missing/duplicate/misplaced component)."""
    h, w = img_rgb.shape[:2]
    logical_kinds = ("missing_region", "duplicate_part", "misplaced_swap")
    kind = kind or str(rng.choice(logical_kinds))

    ys, xs = np.nonzero(fg)
    if len(ys) < 64:
        fg = np.ones((h, w), dtype=bool)
        ys, xs = np.nonzero(fg)

    min_side = min(h, w)
    ph = int(rng.integers(max(16, min_side // 12), max(24, min_side // 5)))
    pw = int(rng.integers(max(16, min_side // 12), max(24, min_side // 5)))
    ph = min(ph, max(16, h // 3))
    pw = min(pw, max(16, w // 3))

    def _pick_box() -> tuple[int, int]:
        idx = int(rng.integers(len(ys)))
        cy = int(np.clip(ys[idx], ph // 2 + 2, h - ph // 2 - 2))
        cx = int(np.clip(xs[idx], pw // 2 + 2, w - pw // 2 - 2))
        return cy - ph // 2, cx - pw // 2

    y1, x1 = _pick_box()
    mask = np.zeros((h, w), dtype=bool)

    if kind == "missing_region":
        # Elliptical or rounded patch erased via inpainting -> simulates missing component/feature
        m_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            m_u8,
            (x1 + pw // 2, y1 + ph // 2),
            (max(4, pw // 2), max(4, ph // 2)),
            float(rng.uniform(0.0, 180.0)),
            0,
            360,
            255,
            -1,
        )
        out = cv2.inpaint(img_rgb, m_u8, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        mask = m_u8 > 0
        out = np.where(mask[..., None], out, img_rgb)
        return out, mask, {"kind": "missing_region", "logical": True}

    if kind == "duplicate_part":
        # Copy a foreground patch to a different valid location -> simulates extra component
        y2, x2 = _pick_box()
        for _ in range(8):
            if abs(y2 - y1) + abs(x2 - x1) >= (ph + pw) // 2:
                break
            y2, x2 = _pick_box()
        patch = img_rgb[y1:y1 + ph, x1:x1 + pw].copy()
        if rng.random() < 0.5:
            patch = np.flip(patch, axis=1).copy()
        alpha_box = np.zeros((ph, pw), dtype=np.float32)
        cv2.ellipse(alpha_box, (pw // 2, ph // 2), (max(3, pw // 2 - 2), max(3, ph // 2 - 2)), 0, 0, 360, 1.0, -1)
        alpha_box = cv2.GaussianBlur(alpha_box, (7, 7), 0)
        out = img_rgb.copy()
        dst = out[y2:y2 + ph, x2:x2 + pw].astype(np.float32)
        blended = (dst * (1.0 - alpha_box[..., None]) + patch.astype(np.float32) * alpha_box[..., None]).clip(0, 255).astype(np.uint8)
        out[y2:y2 + ph, x2:x2 + pw] = blended
        mask[y2:y2 + ph, x2:x2 + pw] = alpha_box > 0.05
        out = np.where(mask[..., None], out, img_rgb)
        return out, mask, {"kind": "duplicate_part", "logical": True}

    # misplaced_swap: swap two non-overlapping foreground patches -> spatial/structural logic violation
    y2, x2 = _pick_box()
    for _ in range(10):
        if abs(y2 - y1) >= ph or abs(x2 - x1) >= pw:
            break
        y2, x2 = _pick_box()
    out = img_rgb.copy()
    p1 = img_rgb[y1:y1 + ph, x1:x1 + pw].copy()
    p2 = img_rgb[y2:y2 + ph, x2:x2 + pw].copy()
    alpha_box = np.zeros((ph, pw), dtype=np.float32)
    cv2.ellipse(alpha_box, (pw // 2, ph // 2), (max(3, pw // 2 - 2), max(3, ph // 2 - 2)), 0, 0, 360, 1.0, -1)
    alpha_box = cv2.GaussianBlur(alpha_box, (7, 7), 0)
    a3 = alpha_box[..., None]
    out[y1:y1 + ph, x1:x1 + pw] = (p1 * (1.0 - a3) + p2 * a3).clip(0, 255).astype(np.uint8)
    out[y2:y2 + ph, x2:x2 + pw] = (p2 * (1.0 - a3) + p1 * a3).clip(0, 255).astype(np.uint8)
    mask[y1:y1 + ph, x1:x1 + pw] |= alpha_box > 0.05
    mask[y2:y2 + ph, x2:x2 + pw] |= alpha_box > 0.05
    out = np.where(mask[..., None], out, img_rgb)
    return out, mask, {"kind": "misplaced_swap", "logical": True}


class RealIADVarietyZipDataset:
    """Zero-unpacking loader for `Real-IAD_Variety` (`realiadvariety_jsons.zip` + `*.zip`)."""

    def __init__(
        self,
        root: str | Path,
        k_shot: int = 1,
        anomaly_ratio: float = 0.65,
        seed: int = 0,
        exclude_categories: set[str] | list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.root = Path(root)
        self.k_shot = k_shot
        self.anomaly_ratio = anomaly_ratio
        self.rng = random.Random(seed)
        self._zips: dict[str, zipfile.ZipFile] = {}
        excl = {str(c).strip().lower() for c in (exclude_categories or ())}

        # Locate zip dir (`realiadvariety_raw/` or directly under `root`)
        raw_dir = self.root / "realiadvariety_raw"
        zip_dir = raw_dir if raw_dir.is_dir() else self.root
        available_zips = {
            p.stem: p
            for p in sorted(zip_dir.glob("*.zip"))
            if not p.name.endswith("_jsons.zip") and p.stem.strip().lower() not in excl
        }

        jsons_zip = self.root / "realiadvariety_jsons.zip"
        if not jsons_zip.exists() or not available_zips:
            self.categories: list[str] = []
            self.normals: list[RealIADItem] = []
            self.anomalies: list[RealIADItem] = []
            self.ref_pool: dict[tuple[str, str], list[RealIADItem]] = {}
            self.cat_ref_pool: dict[str, list[RealIADItem]] = {}
            return

        self.categories = []
        self.normals = []
        self.anomalies = []
        self.ref_pool = {}
        self.cat_ref_pool = {}

        with zipfile.ZipFile(jsons_zip) as jzf:
            json_map = {
                Path(name).stem: name
                for name in jzf.namelist()
                if name.endswith(".json") and not name.endswith("/")
            }
            for cat, zpath in sorted(available_zips.items()):
                if is_heldout([cat]) or cat not in json_map:
                    continue
                try:
                    with zipfile.ZipFile(zpath) as czf:
                        members = set(czf.namelist())
                except zipfile.BadZipFile:
                    continue

                meta = json.loads(jzf.read(json_map[cat]))
                added_cat = False
                for split_key in ("train", "test"):
                    for rec in meta.get(split_key, []):
                        raw_img = str(rec.get("image_path", ""))
                        img_rel = raw_img if raw_img in members else f"{cat}/{raw_img}"
                        if img_rel not in members:
                            continue
                        raw_msk = rec.get("mask_path")
                        mask_rel = None
                        if raw_msk:
                            cand = str(raw_msk)
                            mask_rel = cand if cand in members else (f"{cat}/{cand}" if f"{cat}/{cand}" in members else None)
                        anom_cls = str(rec.get("anomaly_class", "OK"))
                        is_true_ok = (anom_cls == "OK") and (img_rel.startswith("OK/") or "/OK/" in img_rel) and (mask_rel is None)
                        is_anom = (anom_cls != "OK") and (mask_rel is not None)
                        if not (is_true_ok or is_anom):
                            continue
                        view = extract_camera_view(img_rel)
                        item = RealIADItem(
                            category=cat,
                            zip_path=str(zpath),
                            image_member=img_rel,
                            mask_member=mask_rel,
                            is_anomaly=is_anom,
                            anomaly_class=anom_cls,
                            camera_view=view,
                        )
                        added_cat = True
                        if is_anom:
                            self.anomalies.append(item)
                        else:
                            self.normals.append(item)
                            self.ref_pool.setdefault((cat, view), []).append(item)
                            self.cat_ref_pool.setdefault(cat, []).append(item)
                if added_cat:
                    self.categories.append(cat)

        self.normals = [x for x in self.normals if len(self.cat_ref_pool.get(x.category, [])) > k_shot]
        self.anomalies = [x for x in self.anomalies if len(self.cat_ref_pool.get(x.category, [])) >= k_shot]

    def __len__(self) -> int:
        return len(self.normals) + len(self.anomalies)

    def _get_zip(self, zip_path: str) -> zipfile.ZipFile:
        zf = self._zips.get(zip_path)
        if zf is None:
            zf = zipfile.ZipFile(zip_path)
            self._zips[zip_path] = zf
        return zf

    def _read_pil(self, zip_path: str, member: str, mode: str = "RGB") -> Image.Image:
        data = self._get_zip(zip_path).read(member)
        with Image.open(io.BytesIO(data)) as im:
            return im.convert(mode)

    def sample_episode(self, rng: random.Random | None = None) -> dict[str, Any]:
        r = rng or self.rng
        pick_anom = bool(self.anomalies) and (not self.normals or r.random() < self.anomaly_ratio)
        item = r.choice(self.anomalies if pick_anom else self.normals)
        same_view = self.ref_pool.get((item.category, item.camera_view), [])
        candidates = [c for c in same_view if c.image_member != item.image_member]
        if len(candidates) < self.k_shot:
            candidates = [c for c in self.cat_ref_pool[item.category] if c.image_member != item.image_member]
        refs = r.sample(candidates, self.k_shot)

        q_img = self._read_pil(item.zip_path, item.image_member, "RGB")
        ref_imgs = [self._read_pil(c.zip_path, c.image_member, "RGB") for c in refs]
        if item.mask_member is not None:
            m_pil = self._read_pil(item.zip_path, item.mask_member, "L")
            mask = (np.asarray(m_pil) > 0).astype(np.float32)
        else:
            mask = np.zeros((q_img.height, q_img.width), dtype=np.float32)

        return {
            "query_img": q_img,
            "ref_imgs": ref_imgs,
            "mask": mask,
            "is_anomaly": item.is_anomaly,
            "category": item.category,
            "anomaly_class": item.anomaly_class,
            "image_member": item.image_member,
            "source": "variety",
        }

    def close(self) -> None:
        for zf in self._zips.values():
            zf.close()
        self._zips.clear()


@dataclass(frozen=True)
class CounterfactualPromptRecord:
    category: str
    image_member: str
    ref_member: str | None
    mask_member: str | None
    is_anomaly: bool
    defect_type: str
    repair_prompt: str
    inject_prompt: str


class CounterfactualIADIndex:
    """Indexes Counterfactual-IAD JSONL for defect-specific `repair_prompt` / `inject_prompt`."""

    def __init__(
        self,
        jsonl_path: str | Path,
        exclude_categories: set[str] | list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.path = Path(jsonl_path)
        self.by_key: dict[tuple[str, str], CounterfactualPromptRecord] = {}
        self.records: list[CounterfactualPromptRecord] = []
        self.anom_records: list[CounterfactualPromptRecord] = []
        excl = {str(c).strip().lower() for c in (exclude_categories or ())}

        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                cat_s = str(obj.get("category", "")).strip()
                lineage = [str(obj.get("source", "")), cat_s]
                if is_heldout(lineage) or (cat_s.lower() in excl):
                    continue
                rec = CounterfactualPromptRecord(
                    category=str(obj.get("category", "")),
                    image_member=str(obj.get("image_member", "")),
                    ref_member=obj.get("ref_member"),
                    mask_member=obj.get("mask_member"),
                    is_anomaly=bool(obj.get("is_anomaly", False)),
                    defect_type=str(obj.get("defect_type", "")).strip(),
                    repair_prompt=str(obj.get("repair_prompt", "")).strip(),
                    inject_prompt=str(obj.get("inject_prompt", "")).strip(),
                )
                if rec.category and rec.image_member:
                    self.by_key[(rec.category, rec.image_member)] = rec
                    self.records.append(rec)
                    if rec.is_anomaly:
                        self.anom_records.append(rec)

    def lookup(self, category: str, image_member: str | None) -> CounterfactualPromptRecord | None:
        if not image_member:
            return None
        return self.by_key.get((category, image_member))


class MultiSourceEpisodeSampler:
    """Zero-leakage multi-source bidirectional episode sampler.

    Combines:
      - `Real-IAD` (`RealIADZipDataset`)
      - Optional `Real-IAD_Variety` (`RealIADVarietyZipDataset`)
      - Optional `Counterfactual-IAD` JSONL (`CounterfactualIADIndex`)
      - On-the-fly procedural structural (`iadu/synth/procedural.py`) + logical anomalies
        (for MVTec LOCO generalization and pixel-aligned bidirectional defect injection)
    """

    SOURCE_KEYS: tuple[str, ...] = ("real_iad", "variety", "cf", "proc_struct", "proc_logic")

    def __init__(
        self,
        realiad: RealIADZipDataset,
        variety: RealIADVarietyZipDataset | None = None,
        cf_index: CounterfactualIADIndex | None = None,
        *,
        variety_prob: float = 0.20,
        cf_prob: float = 0.15,
        procedural_prob: float = 0.20,
        logical_in_proc_prob: float = 0.40,
        inject_prob: float = 0.25,
        zero_shot_prob: float = 0.0,
    ) -> None:
        self.realiad = realiad
        self.variety = variety if (variety is not None and len(variety) > 0 and float(variety_prob) > 0.0) else None
        # Strict ablation isolation: when cf_prob == 0.0, disable ALL CF prompt lookups & episodes!
        self.cf_index = (
            cf_index
            if (cf_index is not None and len(cf_index.records) > 0 and float(cf_prob) > 0.0)
            else None
        )
        self.variety_prob = float(variety_prob) if self.variety is not None else 0.0
        self.cf_prob = float(cf_prob) if self.cf_index is not None else 0.0
        self.procedural_prob = float(procedural_prob)
        self.logical_in_proc_prob = float(logical_in_proc_prob)
        self.inject_prob = float(inject_prob)
        self.zero_shot_prob = min(1.0, max(0.0, float(zero_shot_prob)))
        self.source_counts: dict[str, int] = {k: 0 for k in self.SOURCE_KEYS}
        self.zero_shot_count: int = 0

        # Fast index from category -> (dataset, zip_path) for Counterfactual-IAD lookup across Real-IAD + Variety
        self._realiad_zip_by_cat: dict[str, str] = {}
        for item in realiad.normals + realiad.anomalies:
            self._realiad_zip_by_cat.setdefault(item.category, item.zip_path)
        self._variety_zip_by_cat: dict[str, str] = {}
        if self.variety is not None:
            for item in self.variety.normals + self.variety.anomalies:
                self._variety_zip_by_cat.setdefault(item.category, item.zip_path)

    def _default_prompts(self, category: str, anomaly_class: str, defect_desc: str | None = None) -> tuple[str, str]:
        cat_txt = category.replace("_", " ")
        desc = defect_desc or REAL_IAD_CLASS_NAMES.get(anomaly_class, anomaly_class.replace("_", " "))
        repair = (
            f"Remove any {desc} defect on the {cat_txt} in the last image and restore it to normal "
            f"condition matching the reference images, preserving everything else identically."
            if anomaly_class != "OK"
            else DEFAULT_PROMPT_NORM
        )
        inject = DEFAULT_INJECT_PROMPT_TPL.format(defect_desc=desc, category=cat_txt)
        return repair, inject

    def _sample_normal_base(self, rng: random.Random) -> tuple[Image.Image, list[Image.Image], str]:
        use_var = self.variety is not None and bool(self.variety.normals) and rng.random() < 0.3
        ds = self.variety if use_var else self.realiad
        item = rng.choice(ds.normals)
        same_view = ds.ref_pool.get((item.category, item.camera_view), [])
        cands = [c for c in same_view if c.image_member != item.image_member]
        if len(cands) < ds.k_shot:
            cands = [c for c in ds.cat_ref_pool[item.category] if c.image_member != item.image_member]
        refs = rng.sample(cands, ds.k_shot)
        q_img = ds._read_pil(item.zip_path, item.image_member, "RGB")
        ref_imgs = [ds._read_pil(c.zip_path, c.image_member, "RGB") for c in refs]
        return q_img, ref_imgs, item.category

    def sample_procedural_episode(
        self,
        rng: random.Random,
        np_rng: np.random.Generator,
        episode_type: str = "repair",
    ) -> dict[str, Any]:
        """Generate an on-the-fly structural or logical anomaly episode on a real normal part."""
        normal_pil, ref_imgs, category = self._sample_normal_base(rng)
        img_np = np.array(normal_pil, dtype=np.uint8)
        fg = _estimate_foreground_mask(img_np)

        if rng.random() < self.logical_in_proc_prob:
            edited_np, mask_bool, spec = synthesize_logical_anomaly(img_np, fg, np_rng)
        else:
            res = synth_procedural.generate(img_np, fg, np_rng)
            edited_np, mask_bool, spec = res.image, res.mask, res.spec

        kind = str(spec.get("kind", "surface_defect"))
        cat_txt = category.replace("_", " ")
        kind_desc = kind.replace("_", " ")
        repair_prompt = (
            f"Remove the {kind_desc} anomaly on the {cat_txt} in the last image and restore it "
            f"to normal condition matching the reference images, preserving everything else identically."
        )
        inject_prompt = DEFAULT_INJECT_PROMPT_TPL.format(defect_desc=kind_desc, category=cat_txt)

        return {
            "episode_type": episode_type,
            "query_img": Image.fromarray(edited_np, mode="RGB"),
            "normal_img": normal_pil,
            "ref_imgs": ref_imgs,
            "mask": mask_bool.astype(np.float32),
            "is_anomaly": bool(mask_bool.any()),
            "category": category,
            "anomaly_class": kind,
            "repair_prompt": repair_prompt,
            "inject_prompt": inject_prompt,
            "source": "proc_logic" if spec.get("logical") else "proc_struct",
        }

    def _sample_cf_episode(self, rng: random.Random, want_anomaly: bool) -> dict[str, Any] | None:
        if self.cf_index is None or self.cf_prob <= 0.0:
            return None
        pool = self.cf_index.anom_records if (want_anomaly and self.cf_index.anom_records) else self.cf_index.records
        for _ in range(8):
            rec = rng.choice(pool)
            ds: Any = self.realiad
            zpath = self._realiad_zip_by_cat.get(rec.category)
            if not zpath and self.variety is not None:
                zpath = self._variety_zip_by_cat.get(rec.category)
                ds = self.variety
            if not zpath:
                continue
            try:
                q_img = ds._read_pil(zpath, rec.image_member, "RGB")
                if rec.ref_member:
                    ref_imgs = [ds._read_pil(zpath, rec.ref_member, "RGB")]
                else:
                    ref_item = rng.choice(ds.cat_ref_pool[rec.category])
                    ref_imgs = [ds._read_pil(ref_item.zip_path, ref_item.image_member, "RGB")]
                if rec.mask_member:
                    mask = (np.asarray(ds._read_pil(zpath, rec.mask_member, "L")) > 0).astype(np.float32)
                else:
                    mask = np.zeros((q_img.height, q_img.width), dtype=np.float32)
            except KeyError:
                continue
            def_rep, def_inj = self._default_prompts(rec.category, rec.defect_type or "defect")
            return {
                "query_img": q_img,
                "ref_imgs": ref_imgs,
                "mask": mask,
                "is_anomaly": rec.is_anomaly and bool(mask.any()),
                "category": rec.category,
                "anomaly_class": rec.defect_type or "defect",
                "image_member": rec.image_member,
                "repair_prompt": rec.repair_prompt or def_rep,
                "inject_prompt": rec.inject_prompt or def_inj,
                "source": "cf",
            }
        return None

    def _apply_zero_shot_if_needed(self, ep: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        """With probability `zero_shot_prob`, drop reference images and switch to reference-free prompt."""
        if self.zero_shot_prob > 0.0 and rng.random() < self.zero_shot_prob:
            ep["ref_imgs"] = []
            ep["is_zero_shot"] = True
            if rng.random() < 0.85:
                ep["repair_prompt"] = DEFAULT_PROMPT_NORM_ZERO_SHOT
            else:
                cat_txt = str(ep.get("category", "part")).replace("_", " ")
                anom_cls = str(ep.get("anomaly_class", "OK"))
                desc = REAL_IAD_CLASS_NAMES.get(anom_cls, anom_cls.replace("_", " "))
                ep["repair_prompt"] = (
                    f"Inspect this {cat_txt} and remove any {desc} defect, restoring it to normal "
                    f"defect-free condition while preserving all normal regions identically."
                    if anom_cls != "OK"
                    else DEFAULT_PROMPT_NORM_ZERO_SHOT
                )
            self.zero_shot_count += 1
        else:
            ep["is_zero_shot"] = False
        return ep

    def _record_source(self, ep: dict[str, Any]) -> dict[str, Any]:
        src = str(ep.get("source", "real_iad"))
        self.source_counts[src] = self.source_counts.get(src, 0) + 1
        return ep

    def sample_episode(self, rng: random.Random, np_rng: np.random.Generator) -> dict[str, Any]:
        """Sample either a `repair` or `inject` bidirectional episode across all active sources."""
        allow_cf = self.cf_index is not None and self.cf_prob > 0.0
        is_inject = rng.random() < self.inject_prob
        if is_inject:
            # Respect configured 4-source probabilities across procedural / cf / variety / real_iad
            p_proc = max(0.0, self.procedural_prob)
            p_cf = self.cf_prob if allow_cf else 0.0
            has_var = self.variety is not None and bool(self.variety.anomalies)
            p_var = self.variety_prob if has_var else 0.0
            total_explicit = p_proc + p_cf + p_var
            if total_explicit > 1.0:
                p_proc, p_cf, p_var = p_proc / total_explicit, p_cf / total_explicit, p_var / total_explicit
            u_inj = rng.random()
            if u_inj < p_proc:
                ep = self.sample_procedural_episode(rng, np_rng, episode_type="inject")
                if ep["is_anomaly"]:
                    ep["is_zero_shot"] = False
                    return self._record_source(ep)
            ep = None
            if p_proc <= u_inj < p_proc + p_cf:
                ep = self._sample_cf_episode(rng, want_anomaly=True)
            if ep is None or not ep["is_anomaly"]:
                use_var = has_var and (u_inj < p_proc + p_cf + p_var)
                ds = self.variety if use_var else self.realiad
                old_ratio = ds.anomaly_ratio
                ds.anomaly_ratio = 1.0
                try:
                    ep = ds.sample_episode(rng)
                finally:
                    ds.anomaly_ratio = old_ratio
                ep["source"] = "variety" if use_var else "real_iad"
                rep_p, inj_p = self._default_prompts(ep["category"], ep["anomaly_class"])
                cf_hit = self.cf_index.lookup(ep["category"], ep.get("image_member")) if allow_cf else None
                ep["repair_prompt"] = (cf_hit.repair_prompt if cf_hit and cf_hit.repair_prompt else rep_p)
                ep["inject_prompt"] = (cf_hit.inject_prompt if cf_hit and cf_hit.inject_prompt else inj_p)
            ep["episode_type"] = "inject"
            ep["is_zero_shot"] = False
            if "normal_img" not in ep:
                ep["normal_img"] = make_inpainted_normal_pil(ep["query_img"], ep["mask"])
            return self._record_source(ep)

        # Repair & CGF localization episode
        u = rng.random()
        if u < self.procedural_prob:
            ep = self.sample_procedural_episode(rng, np_rng, episode_type="repair")
            if rng.random() < 0.85:
                ep["repair_prompt"] = DEFAULT_PROMPT_NORM
            return self._record_source(self._apply_zero_shot_if_needed(ep, rng))
        if u < self.procedural_prob + self.cf_prob and allow_cf:
            cf_ep = self._sample_cf_episode(rng, want_anomaly=False)
            if cf_ep is not None:
                cf_ep["episode_type"] = "repair"
                if rng.random() < 0.85:
                    cf_ep["repair_prompt"] = DEFAULT_PROMPT_NORM
                return self._record_source(self._apply_zero_shot_if_needed(cf_ep, rng))
        if u < self.procedural_prob + self.cf_prob + self.variety_prob and self.variety is not None:
            ep = self.variety.sample_episode(rng)
            ep["source"] = "variety"
        else:
            ep = self.realiad.sample_episode(rng)
            ep.setdefault("source", "real_iad")

        cf_hit = self.cf_index.lookup(ep["category"], ep.get("image_member")) if allow_cf else None
        rep_p, inj_p = self._default_prompts(ep["category"], ep["anomaly_class"])
        ep["episode_type"] = "repair"
        ep["repair_prompt"] = (
            DEFAULT_PROMPT_NORM
            if rng.random() < 0.85
            else (cf_hit.repair_prompt if (cf_hit is not None and cf_hit.repair_prompt) else rep_p)
        )
        ep["inject_prompt"] = cf_hit.inject_prompt if (cf_hit is not None and cf_hit.inject_prompt) else inj_p
        return self._record_source(self._apply_zero_shot_if_needed(ep, rng))


# ---------------------------------------------------------------------------
# Rank-0 periodic zero-shot dev evaluation (using batched CGF + topk_image_score)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_zero_shot_dev_s2(
    adapter: SenseNovaFixpointAdapter,
    calibrator: MonotoneFieldCalibrator,
    dev_root: Path,
    dev_name: str = "reinad_dev_mvtec",
    *,
    k_shot: int = 1,
    max_test_per_cat: int = 24,
    t_grid_sn: tuple[float, ...] = (0.25, 0.45, 0.65),
    num_noise: int = 1,
    target_pixels: int = 512 * 512,
    eval_size: int = 256,
    topk_frac: float = 0.005,
    seed: int = 0,
) -> dict[str, Any]:
    """Fast batched zero-shot dev evaluation with stabilized top-q% image scoring."""
    if is_heldout([dev_name]):
        raise RuntimeError(f"REFUSED: {dev_name} is in HELDOUT_DATASETS!")

    adapter.model.eval()
    calibrator.eval()
    samples = load_mvtec_style(dev_root, dev_name)
    by_cat = defaultdict(list)
    for s in samples:
        by_cat[s.category].append(s)

    per_cat_raw: dict[str, dict[str, float]] = {}
    per_cat_cal: dict[str, dict[str, float]] = {}
    all_masks, all_raw, all_cal, all_widths = [], [], [], []
    norm_mses, bg_mses = [], []
    batched_hits, total_imgs = 0, 0

    t0 = time.time()
    for cat, items in sorted(by_cat.items()):
        train = [s for s in items if s.split == "train" and s.label == 0]
        test = [s for s in items if s.split == "test"]
        if not test or len(train) < k_shot:
            continue
        rng = random.Random(f"{cat}-{seed}")
        ref_samples = rng.sample(train, k_shot)
        ref_pils = [Image.open(s.image).convert("RGB") for s in ref_samples]

        if len(test) > max_test_per_cat:
            pos = [s for s in test if s.label == 1]
            neg = [s for s in test if s.label == 0]
            half = max_test_per_cat // 2
            test = rng.sample(pos, min(len(pos), half)) + rng.sample(
                neg, min(len(neg), max_test_per_cat - min(len(pos), half))
            )

        raw_maps, cal_maps = [], []
        raw_scores, cal_scores = [], []
        for idx, s in enumerate(test):
            with Image.open(s.image) as im:
                q_pil = im.convert("RGB")
            stats: dict[str, Any] = {}
            cgf = compute_cgf_batched(
                adapter,
                q_pil,
                ref_pils,
                prompt_norm=DEFAULT_PROMPT_NORM,
                t_grid_sn=t_grid_sn,
                num_noise=num_noise,
                init_mode="interpolated",
                target_pixels=target_pixels,
                seed=seed * 10000 + idx,
                topk_frac=topk_frac,
                disable_adapter_for_null=True,
                out_stats=stats,
            )
            total_imgs += 1
            if stats.get("used_batched"):
                batched_hits += 1

            amp = cgf.anomaly_map
            cal_prob = calibrator(amp).sigmoid()
            H, W = amp.shape[-2], amp.shape[-1]
            x_src = _pil_to_norm_tensor(q_pil, (W, H), adapter.device, torch.float32)
            y0_mean = cgf.y0_norm_mean.clamp(-1.0, 1.0)
            err_sq = ((y0_mean * 0.5 + 0.5) - (x_src * 0.5 + 0.5)).pow(2).mean(dim=1)[0]
            if s.label == 0:
                norm_mses.append(float(err_sq.mean().item()))
            else:
                gt_hw = torch.from_numpy(load_mask(s.mask, H)).to(adapter.device)
                if gt_hw.shape != err_sq.shape:
                    gt_hw = F.interpolate(gt_hw[None, None].float(), size=(H, W), mode="nearest")[0, 0] > 0.5
                bg = ~gt_hw
                if bg.any():
                    bg_mses.append(float(err_sq[bg].mean().item()))

            raw_up = F.interpolate(amp[:, None], size=(eval_size, eval_size), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            cal_up = F.interpolate(cal_prob[:, None], size=(eval_size, eval_size), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            raw_maps.append(raw_up)
            cal_maps.append(cal_up)
            raw_scores.append(float(topk_image_score(raw_up, frac=topk_frac)))
            cal_scores.append(float(topk_image_score(cal_up, frac=topk_frac)))

        labels = np.array([s.label for s in test], dtype=np.uint8)
        masks_arr = np.stack([load_mask(s.mask, eval_size) for s in test], axis=0)
        raw_arr = np.stack(raw_maps, axis=0)
        cal_arr = np.stack(cal_maps, axis=0)
        widths = [defect_short_axis_px(np.asarray(Image.open(s.mask).convert("L")) > 0) if s.mask else 0.0 for s in test]

        per_cat_raw[cat] = category_metrics(labels, masks_arr, raw_arr, image_scores=np.asarray(raw_scores, dtype=np.float32))
        per_cat_cal[cat] = category_metrics(labels, masks_arr, cal_arr, image_scores=np.asarray(cal_scores, dtype=np.float32))
        all_masks.append(masks_arr)
        all_raw.append(raw_arr)
        all_cal.append(cal_arr)
        all_widths.extend(widths)

    def _macro(pc: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
        keys = sorted({mk for v in pc.values() for mk in v})
        return {k: float(np.nanmean([v[k] for v in pc.values() if k in v])) for k in keys}

    mean_norm_mse = float(np.mean(norm_mses)) if norm_mses else float("nan")
    mean_bg_mse = float(np.mean(bg_mses)) if bg_mses else float("nan")
    norm_psnr = float(-10.0 * math.log10(max(mean_norm_mse, 1e-10))) if math.isfinite(mean_norm_mse) else float("nan")
    bg_psnr = float(-10.0 * math.log10(max(mean_bg_mse, 1e-10))) if math.isfinite(mean_bg_mse) else float("nan")

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "batched_hit_rate": round(batched_hits / max(total_imgs, 1), 4),
        "raw_cgf_summary": _macro(per_cat_raw),
        "cal_cgf_summary": _macro(per_cat_cal),
        "idempotence": {
            "normal_mse": mean_norm_mse,
            "normal_psnr_db": round(norm_psnr, 2),
            "anom_bg_mse": mean_bg_mse,
            "anom_bg_psnr_db": round(bg_psnr, 2),
        },
        "raw_buckets": evaluate_by_defect_width(np.concatenate(all_masks, axis=0), np.concatenate(all_raw, axis=0), all_widths) if all_masks else {},
        "cal_buckets": evaluate_by_defect_width(np.concatenate(all_masks, axis=0), np.concatenate(all_cal, axis=0), all_widths) if all_masks else {},
        "per_category_raw": per_cat_raw,
        "per_category_cal": per_cat_cal,
    }


def _mse_to_psnr(mse: float) -> float:
    return float(-10.0 * math.log10(max(float(mse), 1e-10))) if math.isfinite(mse) else float("nan")


@torch.no_grad()
def evaluate_true_idempotence_and_procedural_repair(
    adapter: Any,
    calibrator: MonotoneFieldCalibrator,
    episodes: Sequence[Mapping[str, Any]],
    *,
    num_ode_steps: int = 20,
    cfg_scale: float = 3.0,
    t_grid_sn: tuple[float, ...] = (0.25, 0.45, 0.65),
    num_noise: int = 1,
    target_pixels: int = 512 * 512,
    support_threshold: float = 0.5,
    dilate_kernel: int = 15,
    ring_px: int = 8,
    use_gt_mask_for_repair_oracle: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate true second-application ODE idempotence `||R_ZD(R_ZD(x)) - R_ZD(x)||`
    plus ground-truth procedural defect-interior repair fidelity and outside-mask/ring drift.

    Each item in `episodes` should contain:
      - `query_img`: PIL.Image.Image (anomalous or normal input `x`)
      - `ref_imgs`: Sequence[PIL.Image.Image]
      - `mask`: np.ndarray ([H, W] binary ground-truth defect mask `M`)
      - optional `normal_img`: PIL.Image.Image (true pre-defect clean image `x_clean` for procedural repair PSNR)
      - optional `repair_prompt`: str
      - optional `source` / `category` / `anomaly_class`: metadata strings
    """
    if not episodes:
        raise ValueError("evaluate_true_idempotence_and_procedural_repair requires at least one episode")

    adapter.model.eval()
    calibrator.eval()
    t0 = time.time()

    idem_mses: list[float] = []
    idem_l1s: list[float] = []
    pass2_supp_fracs: list[float] = []
    defect_before_mses: list[float] = []
    defect_after_mses: list[float] = []
    defect_psnr_gains: list[float] = []
    outside_mses: list[float] = []
    outside_max_diffs: list[float] = []
    ring_mses: list[float] = []
    ring_max_diffs: list[float] = []
    outside_supp_max_diffs: list[float] = []
    per_sample: list[dict[str, Any]] = []

    def _predict_support(
        img_pil: Image.Image,
        ref_pils: Sequence[Image.Image],
        prompt: str,
        size_wh: tuple[int, int],
        run_seed: int,
    ) -> torch.Tensor:
        cgf = compute_cgf_batched(
            adapter,
            img_pil,
            ref_pils,
            prompt_norm=prompt,
            t_grid_sn=t_grid_sn,
            num_noise=num_noise,
            init_mode="interpolated",
            target_pixels=target_pixels,
            seed=run_seed,
            disable_adapter_for_null=True,
        )
        cal_prob = calibrator(cgf.anomaly_map).sigmoid()  # [1, H, W]
        supp = (cal_prob[:, None] > float(support_threshold)).float()
        if int(dilate_kernel) > 1:
            k = int(dilate_kernel)
            if k % 2 == 0:
                k += 1
            supp = F.max_pool2d(supp, kernel_size=k, stride=1, padding=k // 2)
        h_t, w_t = size_wh[1], size_wh[0]
        if supp.shape[-2:] != (h_t, w_t):
            supp = (F.interpolate(supp, size=(h_t, w_t), mode="nearest") > 0.5).float()
        return supp

    for idx, ep in enumerate(episodes):
        q_pil = ep["query_img"].convert("RGB")
        ref_pils = [r.convert("RGB") for r in ep["ref_imgs"]]
        prompt = str(ep.get("repair_prompt", DEFAULT_PROMPT_NORM))
        size_wh = adapter._resolve_size(q_pil, target_pixels=target_pixels)
        W, H = size_wh[0], size_wh[1]

        gt_hw = rasterize_binary_mask_hw(ep["mask"], H, W, device=adapter.device)
        gt_bool = gt_hw[0, 0].detach().cpu().numpy() > 0.5

        # Pass 1: R_ZD(x)
        if use_gt_mask_for_repair_oracle:
            supp_1 = gt_hw
        else:
            supp_1 = _predict_support(q_pil, ref_pils, prompt, size_wh, seed * 10000 + idx)

        rep1_pil = adapter.sample_zero_drift_pil(
            q_pil,
            ref_pils,
            supp_1,
            prompt,
            num_steps=num_ode_steps,
            cfg_scale=cfg_scale,
            target_pixels=target_pixels,
            seed=seed * 10000 + idx,
        )

        # Pass 2: R_ZD(R_ZD(x)) -> true second-application idempotence
        if use_gt_mask_for_repair_oracle:
            supp_2 = supp_1
        else:
            supp_2 = _predict_support(rep1_pil, ref_pils, prompt, size_wh, seed * 10000 + 100000 + idx)

        rep2_pil = adapter.sample_zero_drift_pil(
            rep1_pil,
            ref_pils,
            supp_2,
            prompt,
            num_steps=num_ode_steps,
            cfg_scale=cfg_scale,
            target_pixels=target_pixels,
            seed=seed * 10000 + 100000 + idx,
        )

        q_arr = np.array(q_pil.resize((W, H), Image.LANCZOS), dtype=np.float32) / 255.0
        r1_arr = np.array(rep1_pil.resize((W, H), Image.LANCZOS), dtype=np.float32) / 255.0
        r2_arr = np.array(rep2_pil.resize((W, H), Image.LANCZOS), dtype=np.float32) / 255.0

        diff_idem = r2_arr - r1_arr
        idem_mse = float(np.mean(diff_idem ** 2))
        idem_l1 = float(np.mean(np.abs(diff_idem)))
        pass2_frac = float((supp_2 > 0.5).float().mean().item())
        idem_mses.append(idem_mse)
        idem_l1s.append(idem_l1)
        pass2_supp_fracs.append(pass2_frac)

        rec: dict[str, Any] = {
            "index": idx,
            "source": str(ep.get("source", "unknown")),
            "category": str(ep.get("category", "unknown")),
            "anomaly_class": str(ep.get("anomaly_class", "unknown")),
            "true_idempotence_mse": idem_mse,
            "true_idempotence_psnr_db": round(_mse_to_psnr(idem_mse), 2),
            "true_idempotence_l1": idem_l1,
            "second_pass_support_area_frac": round(pass2_frac, 5),
        }

        # Outside predicted support S_1 drift (verifies Zero-Drift ODE projection)
        supp1_bool = supp_1[0, 0].detach().cpu().numpy() > 0.5
        if (~supp1_bool).any():
            out_supp_max = float(np.abs(r1_arr[~supp1_bool] - q_arr[~supp1_bool]).max())
            outside_supp_max_diffs.append(out_supp_max)
            rec["outside_support_max_abs_diff"] = out_supp_max

        # Ground-truth outside-mask (M=0) and boundary-ring drift
        bg_bool = ~gt_bool
        if bg_bool.any():
            bg_diff = r1_arr[bg_bool] - q_arr[bg_bool]
            bg_mse = float(np.mean(bg_diff ** 2))
            bg_max = float(np.abs(bg_diff).max())
            outside_mses.append(bg_mse)
            outside_max_diffs.append(bg_max)
            rec["outside_mask_mse"] = bg_mse
            rec["outside_mask_psnr_db"] = round(_mse_to_psnr(bg_mse), 2)
            rec["outside_mask_max_abs_diff"] = bg_max

        if gt_bool.any() and int(ring_px) > 0:
            k_ring = max(3, 2 * int(ring_px) + 1)
            dil = cv2.dilate(gt_bool.astype(np.uint8), np.ones((k_ring, k_ring), np.uint8), iterations=1) > 0
            ring_bool = dil & bg_bool
            if ring_bool.any():
                ring_diff = r1_arr[ring_bool] - q_arr[ring_bool]
                r_mse = float(np.mean(ring_diff ** 2))
                r_max = float(np.abs(ring_diff).max())
                ring_mses.append(r_mse)
                ring_max_diffs.append(r_max)
                rec["boundary_ring_mse"] = r_mse
                rec["boundary_ring_psnr_db"] = round(_mse_to_psnr(r_mse), 2)
                rec["boundary_ring_max_abs_diff"] = r_max

        # Ground-truth procedural defect-interior repair fidelity against true `normal_img`
        if ep.get("normal_img") is not None and gt_bool.any():
            clean_arr = np.array(ep["normal_img"].convert("RGB").resize((W, H), Image.LANCZOS), dtype=np.float32) / 255.0
            d_before = float(np.mean((q_arr[gt_bool] - clean_arr[gt_bool]) ** 2))
            d_after = float(np.mean((r1_arr[gt_bool] - clean_arr[gt_bool]) ** 2))
            psnr_before = _mse_to_psnr(d_before)
            psnr_after = _mse_to_psnr(d_after)
            gain = psnr_after - psnr_before
            defect_before_mses.append(d_before)
            defect_after_mses.append(d_after)
            defect_psnr_gains.append(gain)
            rec["defect_mse_before"] = d_before
            rec["defect_mse_after"] = d_after
            rec["defect_psnr_before_db"] = round(psnr_before, 2)
            rec["defect_psnr_after_db"] = round(psnr_after, 2)
            rec["defect_psnr_gain_db"] = round(gain, 2)

        per_sample.append(rec)

    mean_idem_mse = float(np.mean(idem_mses))
    mean_bg_mse = float(np.mean(outside_mses)) if outside_mses else float("nan")
    mean_ring_mse = float(np.mean(ring_mses)) if ring_mses else float("nan")
    mean_def_before = float(np.mean(defect_before_mses)) if defect_before_mses else float("nan")
    mean_def_after = float(np.mean(defect_after_mses)) if defect_after_mses else float("nan")

    return {
        "num_episodes": len(episodes),
        "elapsed_s": round(time.time() - t0, 2),
        "true_idempotence": {
            "mse": mean_idem_mse,
            "psnr_db": round(_mse_to_psnr(mean_idem_mse), 2),
            "l1": float(np.mean(idem_l1s)),
            "second_pass_support_area_frac": round(float(np.mean(pass2_supp_fracs)), 5),
        },
        "procedural_defect_repair": {
            "num_with_clean_gt": len(defect_after_mses),
            "defect_mse_before": mean_def_before,
            "defect_mse_after": mean_def_after,
            "defect_psnr_before_db": round(_mse_to_psnr(mean_def_before), 2) if math.isfinite(mean_def_before) else float("nan"),
            "defect_psnr_after_db": round(_mse_to_psnr(mean_def_after), 2) if math.isfinite(mean_def_after) else float("nan"),
            "mean_defect_psnr_gain_db": round(float(np.mean(defect_psnr_gains)), 2) if defect_psnr_gains else float("nan"),
        },
        "outside_and_ring_drift": {
            "outside_mask_mse": mean_bg_mse,
            "outside_mask_psnr_db": round(_mse_to_psnr(mean_bg_mse), 2) if math.isfinite(mean_bg_mse) else float("nan"),
            "outside_mask_max_abs_diff": float(np.max(outside_max_diffs)) if outside_max_diffs else float("nan"),
            "boundary_ring_mse": mean_ring_mse,
            "boundary_ring_psnr_db": round(_mse_to_psnr(mean_ring_mse), 2) if math.isfinite(mean_ring_mse) else float("nan"),
            "boundary_ring_max_abs_diff": float(np.max(ring_max_diffs)) if ring_max_diffs else float("nan"),
            "outside_support_max_abs_diff": float(np.max(outside_supp_max_diffs)) if outside_supp_max_diffs else float("nan"),
        },
        "per_sample": per_sample,
    }


# ---------------------------------------------------------------------------
# Single micro-step forward/backward for Repair & Injection episodes
# ---------------------------------------------------------------------------


def _run_repair_microstep(
    adapter: SenseNovaFixpointAdapter,
    calibrator: MonotoneFieldCalibrator,
    ep: Mapping[str, Any],
    *,
    train_rng: random.Random,
    gen: torch.Generator,
    args: argparse.Namespace,
    has_peft: bool,
    grad_scale: float,
) -> dict[str, float]:
    q_pil = ep["query_img"]
    ref_pils = ep["ref_imgs"]
    prompt = str(ep.get("repair_prompt", DEFAULT_PROMPT_NORM))
    size_wh = adapter._resolve_size(q_pil, target_pixels=args.target_pixels)
    H, W = size_wh[1], size_wh[0]

    meta = adapter._build_pair_prefix(q_pil, ref_pils, prompt, size_wh)
    noise_scale = adapter._compute_noise_scale(meta["grid_h"], meta["grid_w"], meta["merge_size"])
    x_src = _pil_to_norm_tensor(q_pil, size_wh, adapter.device, adapter.dtype)
    n_tok = meta["token_h"] * meta["token_w"]
    ps_full = adapter.model.patch_size * meta["merge_size"]
    attn_mask = {"full_attention": None}

    t_val = train_rng.uniform(args.t_min, args.t_max)
    t_scalar = torch.tensor(t_val, device=adapter.device, dtype=adapter.dtype)
    one_minus_t = max(1.0 - t_val, float(adapter.model.config.t_eps))

    eps_img = noise_scale * torch.randn((1, 3, H, W), device=adapter.device, dtype=adapter.dtype, generator=gen)
    img_t = t_val * x_src + (1.0 - t_val) * eps_img
    img_embeds, z, ts_emb = adapter._step_inputs(img_t, t_scalar, noise_scale, meta)

    mask_hw = rasterize_binary_mask_hw(ep["mask"], H, W, device=adapter.device)
    x_clean = (
        _pil_to_norm_tensor(ep["normal_img"], size_wh, adapter.device, adapter.dtype)
        if ep.get("normal_img") is not None
        else None
    )
    need_dir_anchor = args.lambda_dir_anchor > 0.0 and bool((mask_hw > 0.5).any().item())

    # Frozen pretrained null-text anchor (+ pretrained repair direction when anchoring on M=1)
    d_pre: torch.Tensor | None = None
    disable_ctx = adapter.model.language_model.model.disable_adapter() if has_peft else nullcontext()
    with torch.no_grad():
        with disable_ctx:
            v_null = adapter.model._t2i_predict_v(
                img_embeds,
                meta["idx_img_null"],
                attn_mask,
                meta["kv_null"],
                t_scalar,
                z,
                image_token_num=n_tok,
                timestep_embeddings=ts_emb,
                image_size=size_wh,
            )
            x0_null = adapter.model.unpatchify((z + one_minus_t * v_null).float(), ps_full, H, W)
            if need_dir_anchor:
                v_pre = adapter.model._t2i_predict_v(
                    img_embeds,
                    meta["idx_img_cond"],
                    attn_mask,
                    meta["kv_cond"],
                    t_scalar,
                    z,
                    image_token_num=n_tok,
                    timestep_embeddings=ts_emb,
                    image_size=size_wh,
                )
                x0_pre = adapter.model.unpatchify((z + one_minus_t * v_pre).float(), ps_full, H, W)
                d_pre = x0_pre - x0_null

    with torch.enable_grad():
        v_cond = adapter.model._t2i_predict_v(
            img_embeds,
            meta["idx_img_cond"],
            attn_mask,
            meta["kv_cond"],
            t_scalar,
            z,
            image_token_num=n_tok,
            timestep_embeddings=ts_emb,
            image_size=size_wh,
        )
        x0_cond = adapter.model.unpatchify((z + one_minus_t * v_cond).float(), ps_full, H, W)
        losses = compute_repair_losses(
            x0_cond,
            x0_null,
            x_src,
            mask_hw,
            calibrator,
            d_pretrained=d_pre,
            x_clean=x_clean,
            lambda_field=args.lambda_field,
            lambda_margin=args.lambda_margin,
            lambda_idem=args.lambda_idem,
            lambda_dir_anchor=args.lambda_dir_anchor,
            lambda_repair_clean=args.lambda_repair_clean,
            lambda_range=args.lambda_range,
            pos_weight=args.pos_weight,
            focal_gamma=args.focal_gamma,
            margin_target=args.margin_target,
        )
        (losses["total"] * grad_scale).backward()

    return {k: float(v.item()) * grad_scale for k, v in losses.items()}


def _run_inject_microstep(
    adapter: SenseNovaFixpointAdapter,
    ep: Mapping[str, Any],
    *,
    train_rng: random.Random,
    gen: torch.Generator,
    args: argparse.Namespace,
    grad_scale: float,
) -> dict[str, float]:
    """Controllable defect injection micro-step: `x_n + mask + inject_prompt -> x_a`."""
    x_a_pil = ep["query_img"]
    x_n_pil = ep["normal_img"]
    prompt = str(ep.get("inject_prompt", DEFAULT_INJECT_PROMPT_TPL.format(defect_desc="surface", category="part")))
    size_wh = adapter._resolve_size(x_n_pil, target_pixels=args.target_pixels)
    H, W = size_wh[1], size_wh[0]

    # Single-rasterization mask alignment: rasterize mask_hw ONCE at (H, W), then derive mask_pil directly from it!
    mask_hw = rasterize_binary_mask_hw(ep["mask"], H, W, device=adapter.device)
    mask_pil = make_mask_condition_pil(mask_hw[0, 0].detach().cpu().numpy(), size_wh)
    # Context: Image-1 = binary target mask, Image-2 = normal image x_n
    meta = adapter._build_pair_prefix(x_n_pil, [mask_pil], prompt, size_wh)
    noise_scale = adapter._compute_noise_scale(meta["grid_h"], meta["grid_w"], meta["merge_size"])
    x_n = _pil_to_norm_tensor(x_n_pil, size_wh, adapter.device, adapter.dtype)
    x_a = _pil_to_norm_tensor(x_a_pil, size_wh, adapter.device, adapter.dtype)
    n_tok = meta["token_h"] * meta["token_w"]
    ps_full = adapter.model.patch_size * meta["merge_size"]
    attn_mask = {"full_attention": None}

    t_val = train_rng.uniform(args.t_min, args.t_max)
    t_scalar = torch.tensor(t_val, device=adapter.device, dtype=adapter.dtype)
    one_minus_t = max(1.0 - t_val, float(adapter.model.config.t_eps))

    eps_img = noise_scale * torch.randn((1, 3, H, W), device=adapter.device, dtype=adapter.dtype, generator=gen)
    # Rectified-flow state interpolating noise -> target defective image x_a
    img_t = t_val * x_a + (1.0 - t_val) * eps_img
    img_embeds, z, ts_emb = adapter._step_inputs(img_t, t_scalar, noise_scale, meta)

    with torch.enable_grad():
        v_pred = adapter.model._t2i_predict_v(
            img_embeds,
            meta["idx_img_cond"],
            attn_mask,
            meta["kv_cond"],
            t_scalar,
            z,
            image_token_num=n_tok,
            timestep_embeddings=ts_emb,
            image_size=size_wh,
        )
        v_pred_img = adapter.model.unpatchify(v_pred.float(), ps_full, H, W)
        x0_pred = adapter.model.unpatchify((z + one_minus_t * v_pred).float(), ps_full, H, W)
        losses = compute_injection_losses(
            v_pred_img,
            x0_pred,
            x_n,
            x_a,
            img_t,
            one_minus_t,
            mask_hw,
            lambda_inj_vel=args.lambda_inj_vel,
            lambda_inj_idem=args.lambda_inj_idem,
            lambda_inj_detail=args.lambda_inj_detail,
            lambda_range=args.lambda_range,
        )
        (losses["total"] * grad_scale).backward()

    return {k: float(v.item()) * grad_scale for k, v in losses.items()}


# ---------------------------------------------------------------------------
# Main DDP training entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--sensenova-repo", type=Path, required=True)
    parser.add_argument("--realiad-root", type=Path, required=True)
    parser.add_argument("--variety-root", type=Path, default=None, help="Optional Real-IAD_Variety zip directory")
    parser.add_argument("--cf-jsonl", type=Path, default=None, help="Optional Counterfactual-IAD JSONL path")
    parser.add_argument("--dev-root", type=Path, required=True)
    parser.add_argument("--dev-name", type=str, default="reinad_dev_mvtec")
    parser.add_argument("--out-dir", type=Path, required=True)

    # Optimization & schedule
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-lora", type=float, default=1e-4)
    parser.add_argument("--lr-cal", type=float, default=2e-3)
    parser.add_argument("--warmup-steps", type=int, default=60)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)

    # Bidirectional FIXPOINT losses
    parser.add_argument("--lambda-field", type=float, default=1.0)
    parser.add_argument("--lambda-margin", type=float, default=1.0)
    parser.add_argument("--lambda-idem", type=float, default=2.0)
    parser.add_argument("--lambda-dir-anchor", type=float, default=0.5)
    parser.add_argument("--lambda-repair-clean", type=float, default=10.0, help="Known clean-endpoint MSE inside M=1 when episode has pre-defect normal_img")
    parser.add_argument("--lambda-inj-vel", type=float, default=1.0)
    parser.add_argument("--lambda-inj-idem", type=float, default=2.0)
    parser.add_argument("--lambda-inj-detail", type=float, default=1.5, help="High-frequency M=1 pixel L1 + multi-scale Sobel edge gradient weight for defect injection")
    parser.add_argument("--lambda-range", type=float, default=0.5)
    parser.add_argument("--pos-weight", type=float, default=4.0)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--margin-target", type=float, default=0.20)

    # Multi-source & episode mixture
    parser.add_argument("--inject-prob", type=float, default=0.25)
    parser.add_argument("--zero-shot-prob", type=float, default=0.0, help="Probability of dropping ref_imgs in repair episodes for native 0-shot CGF training")
    parser.add_argument("--variety-prob", type=float, default=0.20)
    parser.add_argument("--cf-prob", type=float, default=0.15)
    parser.add_argument("--procedural-prob", type=float, default=0.20)
    parser.add_argument("--logical-in-proc-prob", type=float, default=0.40)

    # Resolution, noise schedule, eval & checkpointing
    parser.add_argument("--target-pixels", type=int, default=512 * 512)
    parser.add_argument("--t-min", type=float, default=0.20)
    parser.add_argument("--t-max", type=float, default=0.70)
    parser.add_argument("--topk-frac", type=float, default=0.005)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--keep-last-ckpts", type=int, default=3)
    parser.add_argument("--max-eval-per-cat", type=int, default=24)
    parser.add_argument("--resume", type=str, choices=("auto", "must", "never"), default="auto")
    parser.add_argument("--skip-step0-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if is_heldout([args.dev_name]):
        raise SystemExit(f"REFUSED: {args.dev_name} is in HELDOUT_DATASETS.")
    if not args.dev_root.is_dir():
        raise SystemExit(f"ERROR: --dev-root does not exist or is not readable: {args.dev_root}")

    rank, local_rank, world_size, device = init_distributed()
    is_main = rank == 0

    # Per-rank deterministic seeding for diverse data sampling across GPUs
    rank_seed = args.seed + rank * 1009
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rank_seed)

    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[S2-DDP] Starting world_size={world_size} (rank={rank}, local_rank={local_rank}, device={device})",
            flush=True,
        )
    barrier_if_distributed()

    adapter = SenseNovaFixpointAdapter(
        args.model_dir,
        args.sensenova_repo,
        device=device,
        dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
    )
    for p in adapter.model.parameters():
        p.requires_grad_(False)

    adapter.model.language_model.model = attach_mot_gen_lora(
        adapter.model.language_model.model,
        rank=args.lora_rank,
        alpha=args.lora_rank * 2,
        dropout=args.lora_dropout,
    )
    n_train = assert_mot_gen_only_trainable(adapter.model)
    n_total = sum(p.numel() for p in adapter.model.parameters())

    calibrator = MonotoneFieldCalibrator(in_channels=2, hidden=32).to(device)
    lora_params = [p for p in adapter.model.parameters() if p.requires_grad]
    cal_params = list(calibrator.parameters())
    all_trainable = cal_params + lora_params

    if is_main:
        print(
            f"[S2-DDP] _mot_gen-only LoRA verified: {n_train:,} / {n_total:,} params trainable "
            f"({100.0 * n_train / max(n_total, 1):.3f}%), 0 _und params trainable",
            flush=True,
        )

    optimizer = torch.optim.AdamW(
        [
            {"params": cal_params, "lr": args.lr_cal, "weight_decay": 0.0},
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": args.weight_decay},
        ],
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_steps=args.steps,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
    )

    # Atomic resume handling
    start_step = 0
    if args.resume != "never":
        latest_ckpt = find_latest_s2_checkpoint(args.out_dir)
        if latest_ckpt is not None:
            state = load_s2_checkpoint(
                latest_ckpt,
                adapter.model.language_model.model,
                calibrator,
                optimizer=optimizer,
                scheduler=scheduler,
                map_location=device,
                restore_rng=is_main,
            )
            start_step = int(state.get("step", 0))
            if is_main:
                print(f"[S2-DDP] Resumed from {latest_ckpt} at step={start_step}", flush=True)
        elif args.resume == "must":
            raise SystemExit(f"REFUSED: --resume=must specified but no complete checkpoint in {args.out_dir}")

    # Synchronize initial/resumed weights across all DDP ranks
    broadcast_trainable_params(all_trainable, src=0)
    barrier_if_distributed()

    # Multi-source zero-leakage datasets
    realiad_ds = RealIADZipDataset(args.realiad_root, k_shot=1, anomaly_ratio=0.65, seed=rank_seed)
    variety_ds = (
        RealIADVarietyZipDataset(args.variety_root, k_shot=1, anomaly_ratio=0.65, seed=rank_seed)
        if args.variety_root is not None
        else None
    )
    cf_idx = CounterfactualIADIndex(args.cf_jsonl) if (args.cf_jsonl is not None and args.cf_prob > 0.0) else None
    sampler = MultiSourceEpisodeSampler(
        realiad_ds,
        variety=variety_ds,
        cf_index=cf_idx,
        variety_prob=args.variety_prob,
        cf_prob=args.cf_prob,
        procedural_prob=args.procedural_prob,
        logical_in_proc_prob=args.logical_in_proc_prob,
        inject_prob=args.inject_prob,
        zero_shot_prob=args.zero_shot_prob,
    )

    if is_main:
        print(
            f"[S2-DDP] Data ready: Real-IAD ({len(realiad_ds.categories)} cats, "
            f"{len(realiad_ds.normals)} ok / {len(realiad_ds.anomalies)} ng), "
            f"Variety ({len(variety_ds.categories) if variety_ds else 0} cats), "
            f"CF-IAD ({len(cf_idx.records) if cf_idx else 0} records), "
            f"procedural_prob={args.procedural_prob}, inject_prob={args.inject_prob}, "
            f"zero_shot_prob={args.zero_shot_prob}",
            flush=True,
        )

    metrics_path = args.out_dir / "metrics.jsonl"

    def _run_rank0_eval(step: int) -> None:
        barrier_if_distributed()
        if is_main:
            ev = evaluate_zero_shot_dev_s2(
                adapter,
                calibrator,
                args.dev_root,
                args.dev_name,
                k_shot=1,
                max_test_per_cat=args.max_eval_per_cat,
                target_pixels=args.target_pixels,
                topk_frac=args.topk_frac,
                seed=0,
            )
            rec = {"step": step, **ev}
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            rs = ev["raw_cgf_summary"]
            cs = ev["cal_cgf_summary"]
            idp = ev["idempotence"]
            print(
                f"[EVAL step={step:5d} ({ev['elapsed_s']}s, batch_hit={ev['batched_hit_rate']:.2f})] "
                f"RAW: I={rs.get('image_auroc', float('nan')):.3f} P={rs.get('pixel_auroc', float('nan')):.3f} "
                f"AP={rs.get('pixel_ap', float('nan')):.3f} PRO={rs.get('aupro30', float('nan')):.3f} | "
                f"CAL: I={cs.get('image_auroc', float('nan')):.3f} AP={cs.get('pixel_ap', float('nan')):.3f} "
                f"PRO={cs.get('aupro30', float('nan')):.3f} | "
                f"IDEM: normPSNR={idp['normal_psnr_db']:.1f}dB bgPSNR={idp['anom_bg_psnr_db']:.1f}dB",
                flush=True,
            )
        barrier_if_distributed()

    if start_step == 0 and not args.skip_step0_eval:
        _run_rank0_eval(0)

    train_rng = random.Random(rank_seed + 1337 + start_step)
    np_rng = np.random.default_rng(rank_seed + 4242 + start_step)
    gen = torch.Generator(device=device).manual_seed(rank_seed + 99 + start_step)
    has_peft = hasattr(adapter.model.language_model.model, "disable_adapter")
    grad_scale = 1.0 / float(args.grad_accum)

    running: dict[str, float] = defaultdict(float)
    ep_counts: dict[str, int] = defaultdict(int)
    optimizer.zero_grad(set_to_none=True)
    t_start = time.time()

    args_serializable = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}

    for step in range(start_step + 1, args.steps + 1):
        adapter.model.train()
        calibrator.train()
        step_losses: dict[str, float] = defaultdict(float)

        for _ in range(args.grad_accum):
            ep = sampler.sample_episode(train_rng, np_rng)
            ep_type = ep["episode_type"]
            ep_counts[ep_type] += 1
            if ep_type == "inject":
                out_l = _run_inject_microstep(
                    adapter, ep, train_rng=train_rng, gen=gen, args=args, grad_scale=grad_scale
                )
            else:
                out_l = _run_repair_microstep(
                    adapter, calibrator, ep, train_rng=train_rng, gen=gen, args=args,
                    has_peft=has_peft, grad_scale=grad_scale,
                )
            for k, v in out_l.items():
                step_losses[k] += v

        sync_gradients_ddp(all_trainable)
        torch.nn.utils.clip_grad_norm_(cal_params, max_norm=args.grad_clip)
        torch.nn.utils.clip_grad_norm_(lora_params, max_norm=args.grad_clip)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        for k, v in step_losses.items():
            running[k] += v

        if is_main and (step % 20 == 0 or step == start_step + 1):
            denom = 1 if step == start_step + 1 else 20
            lr_now = scheduler.get_last_lr()[-1]
            sc = sampler.source_counts
            print(
                f"[step {step:5d}/{args.steps}] ({time.time() - t_start:6.1f}s) lr={lr_now:.2e} "
                f"loss={running['total']/denom:.4f} field={running['field']/denom:.4f} "
                f"margin={running['margin']/denom:.4f} idem={running['idem']/denom:.4f} "
                f"dir={running['dir_anchor']/denom:.4f} rep_clean={running['repair_clean']/denom:.4f} "
                f"inj_vel={running['inj_vel']/denom:.4f} inj_idem={running['inj_idem']/denom:.4f} "
                f"inj_det={running['inj_detail']/denom:.4f} "
                f"eps(rep={ep_counts['repair']},inj={ep_counts['inject']},zs={sampler.zero_shot_count}) "
                f"src(real_iad={sc['real_iad']},variety={sc['variety']},cf={sc['cf']},"
                f"proc_struct={sc['proc_struct']},proc_logic={sc['proc_logic']})",
                flush=True,
            )
            running.clear()

        if step % args.eval_every == 0 or step == args.steps:
            _run_rank0_eval(step)

        if step % args.save_every == 0 or step == args.steps:
            barrier_if_distributed()
            if is_main:
                saved = save_s2_checkpoint(
                    args.out_dir,
                    step,
                    adapter.model.language_model.model,
                    calibrator,
                    optimizer,
                    scheduler,
                    args_dict=args_serializable,
                    keep_last=args.keep_last_ckpts,
                )
                print(f"[S2-DDP] Saved atomic checkpoint -> {saved}", flush=True)
            barrier_if_distributed()

    realiad_ds.close()
    if variety_ds is not None:
        variety_ds.close()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    if is_main:
        print(f"[S2-DDP] Finished in {time.time() - t_start:.1f}s. Artifacts at {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
