#!/usr/bin/env python3
"""ICML Killshot Experiment #1 (Zero-Retrain): Signed Direction (`+D` vs `-D` / `D_rand` / `D_shuf` / `w_pos=0`)
+ Optional 2x2 Instruction×Reference Decomposition, 2-Step Idempotence & Blind Cycle Recovery.

Reuses the locked single-weight checkpoint, `compute_cgf_batched`, and frozen DINOv2-L ruler from
`tools/eval_heldout_suite.py` on held-out benchmarks (`MVTec-AD`, `VisA`, `MVTec-LOCO`).

Five strictly norm-matched paired arms on identical `(x_q, ref_pils, eta, support)`:
  1. `pos_D`       : `x + eta * D`       (predicted signed repair direction)
  2. `neg_D`       : `x - eta * D`       (exact negated direction)
  3. `rand_D`      : `x + eta * D_rand`  (per-image exact L2-norm-matched Gaussian direction)
  4. `shuf_D`      : `x + eta * D_shuf`  (per-image exact L2-norm-matched spatial block-shuffled direction)
  5. `global_fuse` : `w_pos = 0`         (amplitude + ruler NN without directional intervention)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from iadu.fixpoint.fast_cgf import DEFAULT_PROMPT_KEEP, DEFAULT_PROMPT_NORM, compute_cgf_batched, topk_image_score
from iadu.eval.seg_metrics import category_metrics
from tools.eval_heldout_suite import (
    DEFAULT_MMAD_DIR,
    HELD_OUT_ZIPS,
    ZipImageStore,
    _apply_gaussian_smooth,
    _compute_sensenova_cgf,
    _pil_to_unit_tensor,
    _ruler_self_patch_compare,
    _upsample_2d,
    assert_heldout_final_allowed,
    load_heldout_zip,
    load_peft_or_s1_checkpoint,
)

DEFAULT_MODEL_DIR = Path("models/sensenova/SenseNova-U1.5-8B-MoT")
DEFAULT_SENSENOVA_REPO = Path("models/ref_code/SenseNova-U1")
DEFAULT_DINOV2_PATH = Path("models/facebook/dinov2-large")
DEFAULT_MVTEC_ZIP = DEFAULT_MMAD_DIR / HELD_OUT_ZIPS["mvtec_ad"]
DEFAULT_VISA_ZIP = DEFAULT_MMAD_DIR / HELD_OUT_ZIPS["visa"]
DEFAULT_LOCO_ZIP = DEFAULT_MMAD_DIR / HELD_OUT_ZIPS["mvtec_loco"]

ARM_NAMES: tuple[str, ...] = ("pos_D", "neg_D", "rand_D", "shuf_D", "global_fuse")


# ---------------------------------------------------------------------------
# Pure Tensor Primitives (CPU/GPU Unit-Testable)
# ---------------------------------------------------------------------------


def make_matched_norm_random_direction(d_pix: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Create a deterministic random direction tensor with exact per-image L2 norm matching `d_pix`."""
    if d_pix.ndim != 4:
        raise ValueError(f"Expected 4D [B, C, H, W] tensor, got shape {tuple(d_pix.shape)}")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFFFFFF)
    noise = torch.randn(d_pix.shape, generator=gen, dtype=torch.float32).to(device=d_pix.device)
    d_f = d_pix.detach().float()
    d_norm = d_f.flatten(1).norm(p=2, dim=1, keepdim=True)  # [B, 1]
    n_norm = noise.flatten(1).norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
    scale = (d_norm / n_norm).view(-1, 1, 1, 1)
    out = torch.where(d_norm.view(-1, 1, 1, 1) > 0.0, noise * scale, torch.zeros_like(noise))
    return out.to(dtype=d_pix.dtype)


def make_block_shuffled_direction(
    d_pix: torch.Tensor,
    block_size: int = 32,
    seed: int = 0,
) -> torch.Tensor:
    """Spatially permute non-overlapping `block_size x block_size` tiles of `d_pix`.

    Preserves exact per-image L2 norm (`||D_shuf||_2 == ||D||_2`) and local value distribution
    while breaking spatial alignment between the displacement field and defect coordinates.
    """
    if d_pix.ndim != 4:
        raise ValueError(f"Expected 4D [B, C, H, W] tensor, got shape {tuple(d_pix.shape)}")
    bsz, ch, h, w = d_pix.shape
    bh = max(1, min(int(block_size), h))
    bw = max(1, min(int(block_size), w))
    gh = max(1, h // bh)
    gw = max(1, w // bw)
    n_tiles = gh * gw
    if n_tiles <= 1:
        # Degenerate tiny spatial map: roll by half-height/width so alignment breaks while norm stays exact
        return torch.roll(d_pix, shifts=(h // 2, w // 2), dims=(-2, -1)).clone()

    h_crop = gh * bh
    w_crop = gw * bw
    out = d_pix.clone()
    core = d_pix[:, :, :h_crop, :w_crop].reshape(bsz, ch, gh, bh, gw, bw).permute(0, 2, 4, 1, 3, 5).reshape(
        bsz, n_tiles, ch, bh, bw
    )
    gen = torch.Generator(device="cpu")
    gen.manual_seed((int(seed) * 1000003 + 17) & 0x7FFFFFFF)
    perm = torch.randperm(n_tiles, generator=gen)
    # Guarantee a non-identity permutation
    if torch.equal(perm, torch.arange(n_tiles)):
        perm = torch.roll(perm, shifts=1, dims=0)
    shuf = core[:, perm.to(device=d_pix.device), :, :, :].reshape(bsz, gh, gw, ch, bh, bw).permute(
        0, 3, 1, 4, 2, 5
    ).reshape(bsz, ch, h_crop, w_crop)
    out[:, :, :h_crop, :w_crop] = shuf
    # Preserve exact full-image L2 norm (including any un-tiled border strip, which is untouched -> exact!)
    return out


def compute_paired_stats(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired mean delta, 95% bootstrap CI, win rate, and Wilcoxon signed-rank p-value."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        return {"n": 0, "mean_delta": float("nan"), "ci95": [float("nan"), float("nan")], "wilcoxon_p": None}
    diff = a - b
    mean_d = float(np.mean(diff))
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, diff.size, size=(int(n_boot), diff.size))
    boot_means = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    p_val: float | None = None
    if np.any(np.abs(diff) > 1e-12):
        try:
            from scipy.stats import wilcoxon

            p_val = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
        except Exception:
            # Deterministic sign-flip permutation p-value fallback when scipy is unavailable
            signs = rng.choice([-1.0, 1.0], size=(int(n_boot), diff.size))
            perm_means = np.abs(np.mean(signs * diff[None, :], axis=1))
            p_val = float((np.sum(perm_means >= abs(mean_d)) + 1) / (int(n_boot) + 1))
    else:
        p_val = 1.0
    return {
        "n": int(diff.size),
        "mean_a": round(float(np.mean(a)), 6),
        "mean_b": round(float(np.mean(b)), 6),
        "mean_delta": round(mean_d, 6),
        "median_delta": round(float(np.median(diff)), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "win_rate_a_gt_b": round(float(np.mean(diff > 0.0)), 4),
        "wilcoxon_p": round(p_val, 6) if p_val is not None else None,
    }


@torch.no_grad()
def compute_signed_direction_arm_maps(
    x_q: torch.Tensor,
    d_pix: torch.Tensor,
    ruler: Any,
    cat_state: Any,
    cal_prob: torch.Tensor,
    *,
    eta: float = 0.50,
    w_cal: float = 0.50,
    w_nn: float = 0.40,
    w_pos: float = 0.50,
    eval_size: int = 256,
    smooth_sigma: float = 0.0,
    block_size: int = 32,
    seed: int = 0,
    gt_mask_hw: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate all 5 norm-matched arms (`+D`, `-D`, `D_rand`, `D_shuf`, `global_fuse`) on one query image.

    `x_q`: `[1, 3, S, S]` in `[0, 1]`.
    `d_pix`: `[1, 3, S, S]` scaled displacement field (same `0.5 * interp(disp)` convention as `FixpointCoupledScorer`).
    """
    if cat_state is not None:
        r0 = ruler.compare_with_bank(x_q, cat_state)
    else:
        r0 = _ruler_self_patch_compare(ruler, x_q)
    fixed_ref = r0.matched_ref
    e0 = (r0.query_feat - fixed_ref).pow(2).sum(dim=1)  # [1, gh, gw]

    d_pos = d_pix
    d_neg = -d_pix
    d_rand = make_matched_norm_random_direction(d_pix, seed=seed)
    d_shuf = make_block_shuffled_direction(d_pix, block_size=block_size, seed=seed)

    def _dir_energy_drop(d_vec: torch.Tensor) -> torch.Tensor:
        x_pert = (x_q + float(eta) * d_vec).clamp(0.0, 1.0)
        q_pert = ruler.extract_patch_grid(x_pert)[-1]
        return e0 - (q_pert - fixed_ref).pow(2).sum(dim=1)

    s_pos = _dir_energy_drop(d_pos)
    s_neg = _dir_energy_drop(d_neg)
    s_rand = _dir_energy_drop(d_rand)
    s_shuf = _dir_energy_drop(d_shuf)

    m_cal = _apply_gaussian_smooth(_upsample_2d(cal_prob, eval_size), smooth_sigma)
    m_nn = _apply_gaussian_smooth(_upsample_2d(r0.anomaly_map, eval_size), smooth_sigma)
    base_fuse = float(w_cal) * m_cal + float(w_nn) * (m_nn / 0.5)

    raw_s_maps: dict[str, np.ndarray] = {
        "pos_D": _apply_gaussian_smooth(_upsample_2d(s_pos, eval_size), smooth_sigma),
        "neg_D": _apply_gaussian_smooth(_upsample_2d(s_neg, eval_size), smooth_sigma),
        "rand_D": _apply_gaussian_smooth(_upsample_2d(s_rand, eval_size), smooth_sigma),
        "shuf_D": _apply_gaussian_smooth(_upsample_2d(s_shuf, eval_size), smooth_sigma),
    }

    arm_maps: dict[str, np.ndarray] = {
        "global_fuse": base_fuse.astype(np.float32),
        "pos_D": (base_fuse + float(w_pos) * np.maximum(raw_s_maps["pos_D"], 0.0)).astype(np.float32),
        "neg_D": (base_fuse + float(w_pos) * np.maximum(raw_s_maps["neg_D"], 0.0)).astype(np.float32),
        "rand_D": (base_fuse + float(w_pos) * np.maximum(raw_s_maps["rand_D"], 0.0)).astype(np.float32),
        "shuf_D": (base_fuse + float(w_pos) * np.maximum(raw_s_maps["shuf_D"], 0.0)).astype(np.float32),
    }

    # Diagnostic energy drop inside GT defect mask (if anomalous & mask provided) and globally
    energy_drops: dict[str, dict[str, float]] = {}
    mask_bool: np.ndarray | None = None
    if gt_mask_hw is not None:
        m_arr = np.asarray(gt_mask_hw)
        if m_arr.shape != (eval_size, eval_size):
            m_t = torch.from_numpy(m_arr.astype(np.float32))[None, None]
            m_arr = F.interpolate(m_t, size=(eval_size, eval_size), mode="nearest")[0, 0].numpy()
        mask_bool = m_arr > 0.5
        if not bool(mask_bool.any()):
            mask_bool = None

    for k, sm in raw_s_maps.items():
        d_info: dict[str, float] = {
            "global_mean_drop": float(np.mean(sm)),
            "global_pos_mean": float(np.mean(np.maximum(sm, 0.0))),
        }
        if mask_bool is not None:
            d_info["defect_interior_mean_drop"] = float(np.mean(sm[mask_bool]))
            d_info["exterior_mean_drop"] = float(np.mean(sm[~mask_bool])) if bool((~mask_bool).any()) else 0.0
        energy_drops[k] = d_info

    norms = {
        "pos_D": float(d_pos.detach().float().norm(p=2).item()),
        "neg_D": float(d_neg.detach().float().norm(p=2).item()),
        "rand_D": float(d_rand.detach().float().norm(p=2).item()),
        "shuf_D": float(d_shuf.detach().float().norm(p=2).item()),
    }
    return {
        "arm_maps": arm_maps,
        "raw_energy_drop_maps": raw_s_maps,
        "energy_drops": energy_drops,
        "direction_l2_norms": norms,
    }


def _pil_l1_and_l2(im_a: Image.Image, im_b: Image.Image) -> tuple[float, float]:
    a = np.asarray(im_a.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(im_b.convert("RGB").resize(im_a.size, Image.BICUBIC), dtype=np.float32) / 255.0
    diff = a - b
    return float(np.mean(np.abs(diff))), float(np.sqrt(np.mean(diff ** 2)))


# ---------------------------------------------------------------------------
# Held-Out Runner & Optional 2x2 Decomposition / Stability / Cycle Recovery
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_2x2_decomp_and_stability(
    *,
    adapter: Any,
    ruler: Any,
    store: ZipImageStore,
    by_cat: Mapping[str, list[Any]],
    k_shot: int,
    seed: int,
    ruler_size: int,
    target_pixels: int,
    ode_steps: int,
    same_weight_keep: bool,
    max_per_cat: int,
) -> dict[str, Any]:
    """Run 2x2 (REPAIR/KEEP x With/No Ref) decomposition, 2-step stability, and blind cycle recovery."""
    rng = np.random.default_rng(int(seed) + 77)
    decomp_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    stab_ratios: list[float] = []
    stab_step1_l1: list[float] = []
    stab_step2_l1: list[float] = []
    cycle_before_l1: list[float] = []
    cycle_after_l1: list[float] = []
    cycle_gain_pct: list[float] = []

    for cat in sorted(by_cat.keys()):
        samples = by_cat[cat]
        train_good = [s for s in samples if s.split == "train" and s.label == 0]
        test_norm = [s for s in samples if s.split == "test" and s.label == 0]
        test_anom = [s for s in samples if s.split == "test" and s.label == 1]
        if not train_good or not test_anom:
            continue
        ref_idx = rng.choice(len(train_good), size=min(max(1, k_shot), len(train_good)), replace=False)
        ref_pils = [store.read_pil(train_good[i].zip_path, train_good[i].image_member) for i in ref_idx]
        ref_t = torch.stack([_pil_to_unit_tensor(im, ruler_size, ruler.device) for im in ref_pils])
        cat_state = ruler.encode_reference_bank(ref_t)

        chosen_anom = test_anom[:max(1, max_per_cat)]
        chosen_norm = test_norm[:max(1, max_per_cat)]

        # 1) 2x2 REPAIR/KEEP x With/No Ref decomposition (1-step fast_cgf displacement & DINOv2 drop)
        for q_i, s in enumerate(chosen_anom):
            q_pil = store.read_pil(s.zip_path, s.image_member)
            x_q = _pil_to_unit_tensor(q_pil, ruler_size, ruler.device).unsqueeze(0)
            r0 = ruler.compare_with_bank(x_q, cat_state)
            e0 = float(r0.anomaly_map.mean().item())
            for cond_name, prm, r_list in (
                ("repair_with_ref", DEFAULT_PROMPT_NORM, ref_pils),
                ("repair_no_ref", DEFAULT_PROMPT_NORM, []),
                ("keep_with_ref", DEFAULT_PROMPT_KEEP, ref_pils),
                ("keep_no_ref", DEFAULT_PROMPT_KEEP, []),
            ):
                cgf = compute_cgf_batched(
                    adapter=adapter,
                    query_img=q_pil,
                    ref_imgs=r_list,
                    prompt_norm=prm,
                    t_grid_sn=(0.45,),
                    num_noise=1,
                    target_pixels=target_pixels,
                    seed=seed * 1000 + q_i,
                    disable_adapter_for_null=(not same_weight_keep),
                    same_weight_keep=same_weight_keep,
                    null_drop_refs=same_weight_keep,
                )
                y0_t = getattr(cgf, "y0_norm_mean", None)
                if isinstance(y0_t, torch.Tensor):
                    y0_01 = ((y0_t.detach().float() + 1.0) * 0.5).clamp(0.0, 1.0)
                    y0_r = F.interpolate(y0_01, size=(ruler_size, ruler_size), mode="bilinear", align_corners=False).to(device=ruler.device)
                    diff_t = y0_r - x_q.float()
                    l1_d = float(diff_t.abs().mean().item())
                    l2_d = float(diff_t.pow(2).mean().sqrt().item())
                    e1 = float(ruler.compare_with_bank(y0_r, cat_state).anomaly_map.mean().item())
                else:
                    l1_d = float(cgf.displacement.abs().mean().item())
                    l2_d = float(cgf.displacement.pow(2).mean().sqrt().item())
                    e1 = e0
                decomp_rows[cond_name].append({"l1_disp": l1_d, "l2_disp": l2_d, "ruler_drop": e0 - e1})

        # 2) 2-step iterative stability: ||R(R(x)) - R(x)|| vs ||R(x) - x||
        for q_i, s in enumerate(chosen_anom[: min(3, len(chosen_anom))]):
            q_pil = store.read_pil(s.zip_path, s.image_member)
            ones = torch.ones((1, 1, 64, 64), dtype=torch.float32)
            r1 = adapter.sample_zero_drift_pil(
                query_img=q_pil,
                ref_imgs=ref_pils,
                support_mask=ones,
                prompt=DEFAULT_PROMPT_NORM,
                num_steps=ode_steps,
                cfg_scale=3.5,
                target_pixels=target_pixels,
                seed=seed + q_i,
                disable_adapter_for_null=(not same_weight_keep),
                unclamped=True,
                same_weight_keep=same_weight_keep,
                null_drop_refs=same_weight_keep,
            )
            r2 = adapter.sample_zero_drift_pil(
                query_img=r1,
                ref_imgs=ref_pils,
                support_mask=ones,
                prompt=DEFAULT_PROMPT_NORM,
                num_steps=ode_steps,
                cfg_scale=3.5,
                target_pixels=target_pixels,
                seed=seed + q_i + 100,
                disable_adapter_for_null=(not same_weight_keep),
                unclamped=True,
                same_weight_keep=same_weight_keep,
                null_drop_refs=same_weight_keep,
            )
            d1_l1, _ = _pil_l1_and_l2(r1, q_pil)
            d2_l1, _ = _pil_l1_and_l2(r2, r1)
            stab_step1_l1.append(d1_l1)
            stab_step2_l1.append(d2_l1)
            stab_ratios.append(d2_l1 / max(d1_l1, 1e-6))

        # 3) Blind cycle recovery: inject synthetic defect G(x_n) on clean normal x_n, then blindly R(G(x_n))
        for q_i, s in enumerate(chosen_norm[: min(3, len(chosen_norm))]):
            xn_pil = store.read_pil(s.zip_path, s.image_member)
            w, h = xn_pil.size
            inj_mask = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
            inj_mask[:, :, 22:42, 22:42] = 1.0
            g_xn = adapter.sample_zero_drift_pil(
                query_img=xn_pil,
                ref_imgs=ref_pils,
                support_mask=inj_mask,
                prompt="Inject a realistic localized surface scratch and dark discoloration defect inside the masked region while preserving exact exterior geometry.",
                num_steps=ode_steps,
                cfg_scale=3.5,
                target_pixels=target_pixels,
                seed=seed + 500 + q_i,
                disable_adapter_for_null=(not same_weight_keep),
                unclamped=False,
                feather_px=4,
                same_weight_keep=same_weight_keep,
                null_drop_refs=same_weight_keep,
            )
            ones = torch.ones((1, 1, 64, 64), dtype=torch.float32)
            rg_xn = adapter.sample_zero_drift_pil(
                query_img=g_xn,
                ref_imgs=ref_pils,
                support_mask=ones,
                prompt=DEFAULT_PROMPT_NORM,
                num_steps=ode_steps,
                cfg_scale=3.5,
                target_pixels=target_pixels,
                seed=seed + 900 + q_i,
                disable_adapter_for_null=(not same_weight_keep),
                unclamped=True,
                same_weight_keep=same_weight_keep,
                null_drop_refs=same_weight_keep,
            )
            d_before, _ = _pil_l1_and_l2(g_xn, xn_pil)
            d_after, _ = _pil_l1_and_l2(rg_xn, xn_pil)
            cycle_before_l1.append(d_before)
            cycle_after_l1.append(d_after)
            cycle_gain_pct.append(100.0 * (d_before - d_after) / max(d_before, 1e-6))

    decomp_summary = {
        k: {
            "n": len(rows),
            "mean_l1_disp": round(float(np.mean([r["l1_disp"] for r in rows])), 6) if rows else None,
            "mean_l2_disp": round(float(np.mean([r["l2_disp"] for r in rows])), 6) if rows else None,
            "mean_ruler_drop": round(float(np.mean([r["ruler_drop"] for r in rows])), 6) if rows else None,
        }
        for k, rows in sorted(decomp_rows.items())
    }
    return {
        "decomp_2x2": decomp_summary,
        "iterative_stability": {
            "n": len(stab_ratios),
            "mean_step1_l1": round(float(np.mean(stab_step1_l1)), 6) if stab_step1_l1 else None,
            "mean_step2_l1": round(float(np.mean(stab_step2_l1)), 6) if stab_step2_l1 else None,
            "mean_contraction_ratio": round(float(np.mean(stab_ratios)), 4) if stab_ratios else None,
        },
        "blind_cycle_recovery": {
            "n": len(cycle_gain_pct),
            "mean_l1_G_vs_xn": round(float(np.mean(cycle_before_l1)), 6) if cycle_before_l1 else None,
            "mean_l1_RG_vs_xn": round(float(np.mean(cycle_after_l1)), 6) if cycle_after_l1 else None,
            "mean_recovery_gain_pct": round(float(np.mean(cycle_gain_pct)), 2) if cycle_gain_pct else None,
        },
        "_raw": {
            "decomp_rows": dict(decomp_rows),
            "stab_step1_l1": stab_step1_l1,
            "stab_step2_l1": stab_step2_l1,
            "stab_ratios": stab_ratios,
            "cycle_before_l1": cycle_before_l1,
            "cycle_after_l1": cycle_after_l1,
            "cycle_gain_pct": cycle_gain_pct,
        },
    }


def _aggregate_signed_direction_result(
    *,
    dataset_name: str,
    k_shot: int,
    seed: int,
    eta: float,
    max_norm_rel_err: float,
    per_cat_metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
    defect_drops: Mapping[str, Sequence[float]],
    aux_2x2: Mapping[str, Any] | None,
    include_raw: bool = True,
) -> dict[str, Any]:
    macro_by_arm: dict[str, dict[str, float]] = {}
    for arm in ARM_NAMES:
        cats_m = per_cat_metrics[arm]
        keys = sorted({mk for m in cats_m.values() for mk in m})
        macro_by_arm[arm] = {
            k: round(float(np.mean([m[k] for m in cats_m.values() if k in m and np.isfinite(m[k])])), 4)
            for k in keys
        }

    paired_tests: dict[str, Any] = {}
    for other in ("neg_D", "rand_D", "shuf_D", "global_fuse"):
        cats_common = sorted(set(per_cat_metrics["pos_D"].keys()) & set(per_cat_metrics[other].keys()))
        paired_tests[f"pos_D_vs_{other}"] = {
            metric_k: compute_paired_stats(
                [per_cat_metrics["pos_D"][c][metric_k] for c in cats_common if metric_k in per_cat_metrics["pos_D"][c]],
                [per_cat_metrics[other][c][metric_k] for c in cats_common if metric_k in per_cat_metrics[other][c]],
            )
            for metric_k in ("image_auroc", "pixel_auroc", "pixel_ap", "pro30")
        }
    paired_energy_tests = {
        f"pos_D_vs_{other}": compute_paired_stats(defect_drops["pos_D"], defect_drops[other])
        for other in ("neg_D", "rand_D", "shuf_D")
        if defect_drops.get("pos_D") and defect_drops.get(other)
    }

    out = {
        "dataset": dataset_name,
        "k_shot": k_shot,
        "seed": seed,
        "eta": eta,
        "num_categories": len(per_cat_metrics["pos_D"]),
        "categories": sorted(per_cat_metrics["pos_D"].keys()),
        "max_direction_norm_rel_err": round(float(max_norm_rel_err), 8),
        "macro_by_arm": macro_by_arm,
        "per_category_by_arm": {arm: dict(per_cat_metrics[arm]) for arm in ARM_NAMES},
        "paired_metric_tests": paired_tests,
        "paired_defect_energy_drop_tests": paired_energy_tests,
        "decomp_2x2_and_stability": aux_2x2,
    }
    if include_raw:
        out["_raw_defect_drops"] = {k: list(v) for k, v in defect_drops.items()}
    return out


def merge_signed_direction_shards(shard_paths: Sequence[Path]) -> dict[str, Any]:
    """Merge per-category shard JSONs into a single full-dataset report with exact pooled stats."""
    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    checkpoint_meta: Any = None
    elapsed_sum = 0.0
    for sp in shard_paths:
        payload = json.loads(Path(sp).read_text(encoding="utf-8"))
        if checkpoint_meta is None:
            checkpoint_meta = payload.get("checkpoint")
        elapsed_sum = max(elapsed_sum, float(payload.get("elapsed_sec", 0.0)))
        for ds_name, ds_res in (payload.get("results") or {}).items():
            by_ds[ds_name].append(ds_res)

    merged_results: dict[str, Any] = {}
    for ds_name, shards in sorted(by_ds.items()):
        per_cat: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in ARM_NAMES}
        drops: dict[str, list[float]] = {arm: [] for arm in ("pos_D", "neg_D", "rand_D", "shuf_D")}
        max_err = 0.0
        decomp_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
        s1_l1: list[float] = []
        s2_l1: list[float] = []
        s_rat: list[float] = []
        c_bef: list[float] = []
        c_aft: list[float] = []
        c_gain: list[float] = []
        has_2x2 = False

        for sh in shards:
            max_err = max(max_err, float(sh.get("max_direction_norm_rel_err", 0.0)))
            for arm in ARM_NAMES:
                for cat, m in (sh.get("per_category_by_arm", {}).get(arm) or {}).items():
                    per_cat[arm][cat] = dict(m)
            for ak in ("pos_D", "neg_D", "rand_D", "shuf_D"):
                drops[ak].extend(float(v) for v in (sh.get("_raw_defect_drops") or {}).get(ak, []))
            d2 = sh.get("decomp_2x2_and_stability")
            if isinstance(d2, Mapping) and isinstance(d2.get("_raw"), Mapping):
                has_2x2 = True
                raw = d2["_raw"]
                for k, rlist in (raw.get("decomp_rows") or {}).items():
                    decomp_rows[k].extend(rlist)
                s1_l1.extend(raw.get("stab_step1_l1") or [])
                s2_l1.extend(raw.get("stab_step2_l1") or [])
                s_rat.extend(raw.get("stab_ratios") or [])
                c_bef.extend(raw.get("cycle_before_l1") or [])
                c_aft.extend(raw.get("cycle_after_l1") or [])
                c_gain.extend(raw.get("cycle_gain_pct") or [])

        aux_merged = None
        if has_2x2:
            aux_merged = {
                "decomp_2x2": {
                    k: {
                        "n": len(rows),
                        "mean_l1_disp": round(float(np.mean([r["l1_disp"] for r in rows])), 6) if rows else None,
                        "mean_l2_disp": round(float(np.mean([r["l2_disp"] for r in rows])), 6) if rows else None,
                        "mean_ruler_drop": round(float(np.mean([r["ruler_drop"] for r in rows])), 6) if rows else None,
                    }
                    for k, rows in sorted(decomp_rows.items())
                },
                "iterative_stability": {
                    "n": len(s_rat),
                    "mean_step1_l1": round(float(np.mean(s1_l1)), 6) if s1_l1 else None,
                    "mean_step2_l1": round(float(np.mean(s2_l1)), 6) if s2_l1 else None,
                    "mean_contraction_ratio": round(float(np.mean(s_rat)), 4) if s_rat else None,
                },
                "blind_cycle_recovery": {
                    "n": len(c_gain),
                    "mean_l1_G_vs_xn": round(float(np.mean(c_bef)), 6) if c_bef else None,
                    "mean_l1_RG_vs_xn": round(float(np.mean(c_aft)), 6) if c_aft else None,
                    "mean_recovery_gain_pct": round(float(np.mean(c_gain)), 2) if c_gain else None,
                },
            }

        ref_sh = shards[0]
        merged_results[ds_name] = _aggregate_signed_direction_result(
            dataset_name=ds_name,
            k_shot=int(ref_sh.get("k_shot", 1)),
            seed=int(ref_sh.get("seed", 0)),
            eta=float(ref_sh.get("eta", 0.5)),
            max_norm_rel_err=max_err,
            per_cat_metrics=per_cat,
            defect_drops=drops,
            aux_2x2=aux_merged,
            include_raw=False,
        )

    return {
        "schema_version": "icml_signed_direction_ablation_v1",
        "merged_shards": len(shard_paths),
        "max_shard_elapsed_sec": round(elapsed_sum, 2),
        "checkpoint": checkpoint_meta,
        "results": merged_results,
    }


def evaluate_signed_direction_dataset(
    *,
    dataset_name: str,
    zip_path: Path,
    adapter: Any,
    calibrator: Any,
    ruler: Any,
    k_shot: int = 1,
    seed: int = 0,
    eval_size: int = 256,
    ruler_size: int = 518,
    target_pixels: int = 512 * 512,
    t_grid_sn: tuple[float, ...] = (0.25, 0.45, 0.65),
    num_noise: int = 2,
    eta: float = 0.50,
    w_cal: float = 0.50,
    w_nn: float = 0.40,
    w_pos: float = 0.50,
    smooth_sigma: float = 0.0,
    block_size: int = 32,
    topk_frac: float = 0.005,
    same_weight_keep: bool = True,
    max_per_cat: int = 0,
    categories: Sequence[str] | None = None,
    include_2x2_decomp: bool = False,
    decomp_per_cat: int = 4,
    ode_steps: int = 12,
) -> dict[str, Any]:
    """Run the 5-arm norm-matched signed-direction ablation on one held-out benchmark zip."""
    samples = load_heldout_zip(zip_path, dataset_name)
    by_cat: dict[str, list[Any]] = defaultdict(list)
    cat_filter = {str(c).strip() for c in categories} if categories else None
    for s in samples:
        if cat_filter is not None and s.category not in cat_filter:
            continue
        by_cat[s.category].append(s)

    rng = np.random.default_rng(int(seed))
    per_cat_metrics: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in ARM_NAMES}
    defect_drops: dict[str, list[float]] = {arm: [] for arm in ("pos_D", "neg_D", "rand_D", "shuf_D")}
    max_norm_rel_err = 0.0

    with ZipImageStore() as store:
        for cat in sorted(by_cat.keys()):
            cat_samples = by_cat[cat]
            train_good = [s for s in cat_samples if s.split == "train" and s.label == 0]
            test_norm = [s for s in cat_samples if s.split == "test" and s.label == 0]
            test_anom = [s for s in cat_samples if s.split == "test" and s.label == 1]
            if not test_norm or not test_anom:
                continue

            if k_shot > 0 and train_good:
                ref_idx = rng.choice(len(train_good), size=min(k_shot, len(train_good)), replace=False)
                ref_pils = [store.read_pil(train_good[i].zip_path, train_good[i].image_member) for i in ref_idx]
                ref_t = torch.stack([_pil_to_unit_tensor(im, ruler_size, ruler.device) for im in ref_pils])
                cat_state = ruler.encode_reference_bank(ref_t)
            else:
                ref_pils = []
                cat_state = None

            if max_per_cat > 0:
                eval_list = test_norm[:max_per_cat] + test_anom[:max_per_cat]
            else:
                eval_list = test_norm + test_anom

            labels: list[int] = []
            masks: list[np.ndarray] = []
            arm_map_lists: dict[str, list[np.ndarray]] = {arm: [] for arm in ARM_NAMES}

            for q_i, s in enumerate(eval_list):
                q_pil = store.read_pil(s.zip_path, s.image_member)
                mask_np, _ = store.read_mask_and_width(s.zip_path, s.mask_members, eval_size)
                amp, disp, cal_prob = _compute_sensenova_cgf(
                    adapter,
                    calibrator,
                    q_pil,
                    ref_pils,
                    DEFAULT_PROMPT_NORM,
                    t_grid_sn,
                    num_noise,
                    target_pixels,
                    seed_val=seed * 100000 + q_i,
                    same_weight_keep=same_weight_keep,
                )
                x_q = _pil_to_unit_tensor(q_pil, ruler_size, ruler.device).unsqueeze(0)
                d_pix = 0.5 * F.interpolate(disp, size=(ruler_size, ruler_size), mode="bilinear", align_corners=False)

                res = compute_signed_direction_arm_maps(
                    x_q=x_q,
                    d_pix=d_pix,
                    ruler=ruler,
                    cat_state=cat_state,
                    cal_prob=cal_prob,
                    eta=eta,
                    w_cal=w_cal,
                    w_nn=w_nn,
                    w_pos=w_pos,
                    eval_size=eval_size,
                    smooth_sigma=smooth_sigma,
                    block_size=block_size,
                    seed=seed * 100000 + q_i,
                    gt_mask_hw=mask_np if s.label == 1 else None,
                )
                norms = res["direction_l2_norms"]
                ref_n = max(norms["pos_D"], 1e-12)
                for ak in ("neg_D", "rand_D", "shuf_D"):
                    max_norm_rel_err = max(max_norm_rel_err, abs(norms[ak] - norms["pos_D"]) / ref_n)

                labels.append(int(s.label))
                masks.append(mask_np)
                for arm in ARM_NAMES:
                    arm_map_lists[arm].append(res["arm_maps"][arm])
                if s.label == 1:
                    for ak in ("pos_D", "neg_D", "rand_D", "shuf_D"):
                        if "defect_interior_mean_drop" in res["energy_drops"][ak]:
                            defect_drops[ak].append(res["energy_drops"][ak]["defect_interior_mean_drop"])

            labels_arr = np.asarray(labels, dtype=np.int32)
            masks_arr = np.stack(masks, axis=0)
            for arm in ARM_NAMES:
                maps_arr = np.stack(arm_map_lists[arm], axis=0)
                topk_sc = np.asarray(topk_image_score(maps_arr, frac=topk_frac), dtype=np.float32)
                per_cat_metrics[arm][cat] = category_metrics(labels_arr, masks_arr, maps_arr, image_scores=topk_sc)
            print(
                f"[signed_dir:{dataset_name}] cat={cat} (n={len(eval_list)}) "
                f"pos_D I={per_cat_metrics['pos_D'][cat].get('image_auroc', 0):.4f}/P={per_cat_metrics['pos_D'][cat].get('pixel_auroc', 0):.4f} "
                f"vs neg_D I={per_cat_metrics['neg_D'][cat].get('image_auroc', 0):.4f}/P={per_cat_metrics['neg_D'][cat].get('pixel_auroc', 0):.4f}",
                flush=True,
            )

        aux_2x2 = None
        if include_2x2_decomp:
            aux_2x2 = run_2x2_decomp_and_stability(
                adapter=adapter,
                ruler=ruler,
                store=store,
                by_cat=by_cat,
                k_shot=k_shot,
                seed=seed,
                ruler_size=ruler_size,
                target_pixels=target_pixels,
                ode_steps=ode_steps,
                same_weight_keep=same_weight_keep,
                max_per_cat=decomp_per_cat,
            )

    return _aggregate_signed_direction_result(
        dataset_name=dataset_name,
        k_shot=k_shot,
        seed=seed,
        eta=eta,
        max_norm_rel_err=max_norm_rel_err,
        per_cat_metrics=per_cat_metrics,
        defect_drops=defect_drops,
        aux_2x2=aux_2x2,
        include_raw=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--allow-heldout-final", action="store_true", help="Explicit authorization for final locked-checkpoint held-out eval")
    p.add_argument("--merge-shards", nargs="+", type=Path, default=None, help="Merge per-category shard JSONs into one final report")
    p.add_argument("--datasets", nargs="+", default=["mvtec_ad", "visa"], choices=["mvtec_ad", "visa", "mvtec_loco"])
    p.add_argument("--categories", nargs="*", default=None, help="Optional subset of categories for multi-GPU sharding")
    p.add_argument("--mvtec-zip", type=Path, default=DEFAULT_MVTEC_ZIP)
    p.add_argument("--visa-zip", type=Path, default=DEFAULT_VISA_ZIP)
    p.add_argument("--loco-zip", type=Path, default=DEFAULT_LOCO_ZIP)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--sensenova-repo", type=Path, default=DEFAULT_SENSENOVA_REPO)
    p.add_argument("--dinov2-path", type=Path, default=DEFAULT_DINOV2_PATH)
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--peft-adapter", type=Path, default=None)
    p.add_argument("--merge-peft", action="store_true")
    p.add_argument("--same-weight-keep", action="store_true", default=True)
    p.add_argument("--allow-untrained-base", action="store_true")
    p.add_argument("--k-shot", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eta", type=float, default=0.50)
    p.add_argument("--w-cal", type=float, default=0.50)
    p.add_argument("--w-nn", type=float, default=0.40)
    p.add_argument("--w-pos", type=float, default=0.50)
    p.add_argument("--block-size", type=int, default=32)
    p.add_argument("--eval-size", type=int, default=256)
    p.add_argument("--ruler-size", type=int, default=518)
    p.add_argument("--target-pixels", type=int, default=512 * 512)
    p.add_argument("--max-per-cat", type=int, default=0, help="0 = full benchmark; >0 = cap normal & anom per category")
    p.add_argument("--include-2x2-decomp", action="store_true", help="Also run 2x2 REPAIR/KEEP x Ref/NoRef + 2-step stability + blind cycle recovery")
    p.add_argument("--decomp-per-cat", type=int, default=4)
    p.add_argument("--ode-steps", type=int, default=12)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.merge_shards:
        payload = merge_signed_direction_shards(args.merge_shards)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_name(f".{args.out.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, args.out)
        print(f"[eval_signed_direction_ablation] Merged {len(args.merge_shards)} shards -> {args.out}", flush=True)
        return 0
    assert_heldout_final_allowed(bool(args.allow_heldout_final))

    from iadu.fixpoint.radio_comparator import FrozenGeometricRuler
    from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    adapter = SenseNovaFixpointAdapter(
        model_dir=args.model_dir,
        sensenova_repo=args.sensenova_repo,
        device=device,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    )
    calibrator, load_meta = load_peft_or_s1_checkpoint(
        adapter=adapter,
        ckpt_dir=args.ckpt_dir,
        device=device,
        peft_adapter=args.peft_adapter,
        merge_peft=bool(args.merge_peft),
        allow_untrained_base=bool(args.allow_untrained_base),
    )
    ruler = FrozenGeometricRuler("dinov2", args.dinov2_path, device=device, dtype=torch.bfloat16 if device == "cuda" else torch.float32)

    zip_map = {
        "mvtec_ad": args.mvtec_zip,
        "visa": args.visa_zip,
        "mvtec_loco": args.loco_zip,
    }
    results: dict[str, Any] = {}
    for ds_name in args.datasets:
        results[ds_name] = evaluate_signed_direction_dataset(
            dataset_name=ds_name,
            zip_path=zip_map[ds_name],
            adapter=adapter,
            calibrator=calibrator,
            ruler=ruler,
            k_shot=args.k_shot,
            seed=args.seed,
            eval_size=args.eval_size,
            ruler_size=args.ruler_size,
            target_pixels=args.target_pixels,
            eta=args.eta,
            w_cal=args.w_cal,
            w_nn=args.w_nn,
            w_pos=args.w_pos,
            block_size=args.block_size,
            same_weight_keep=bool(args.same_weight_keep),
            max_per_cat=args.max_per_cat,
            categories=args.categories,
            include_2x2_decomp=bool(args.include_2x2_decomp),
            decomp_per_cat=args.decomp_per_cat,
            ode_steps=args.ode_steps,
        )

    payload = {
        "schema_version": "icml_signed_direction_ablation_v1",
        "elapsed_sec": round(time.time() - t0, 2),
        "checkpoint": load_meta,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f".{args.out.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, args.out)
    print(f"[eval_signed_direction_ablation] Saved -> {args.out} ({payload['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
