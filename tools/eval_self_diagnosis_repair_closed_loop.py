#!/usr/bin/env python3
"""ICML Killshot Experiment #2 (Zero-Retrain): Self-Diagnosis -> Native Repair Closed-Loop
Causal Verification on Real Multi-Defect Industrial Images (`MVTec-AD` / `VisA`).

Strict 3-step causal protocol (ZERO self-scoring, ZERO GT mask leakage at diagnosis):
  1. Self-Diagnosis: Locked single-weight model sees ONLY `(1-shot normal ref, query)` and emits
     predicted defect BBox(es); select primary target box `B_target`, match to GT connected defect
     component `C_target`, and isolate all remaining untouched GT defect components `C_other`.
  2. Native Self-Repair vs Equal-Area Disjoint Placebo:
     - Same single-weight model executes 20-step zero-drift `REPAIR` strictly on `B_target` -> `x_repaired`.
     - Paired equal-area shifted normal-region / disjoint box placebo edit -> `x_placebo`.
     - Optional `--compare-base` runs the identical loop on untrained Base SenseNova-U1.5.
  3. Independent Frozen Third-Party Detector Re-Inspection (`DINOv2-L` k-NN patch distance):
     - Target Anomaly Suppression Δ% inside `C_target` (higher = better removal)
     - Non-Target Defect Retention % inside `C_other` (closer to 100% = zero collateral erasure)
     - Exterior Pixel Fidelity PSNR (dB) outside the edited box
     - Paired Wilcoxon signed-rank + 95% bootstrap CI (`Self-Diag Repair` vs `Shifted-Box Placebo`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from iadu.eval.open_bench import extract_bboxes, strip_think_tags
from iadu.fixpoint.fast_cgf import DEFAULT_PROMPT_NORM
from iadu.fixpoint.train_und_lora import UND_SYSTEM_PROMPT
from tools.eval_heldout_suite import (
    ZipImageStore,
    _pil_to_unit_tensor,
    assert_heldout_final_allowed,
    load_heldout_zip,
    load_peft_or_s1_checkpoint,
)
from tools.eval_signed_direction_ablation import (
    DEFAULT_DINOV2_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_MVTEC_ZIP,
    DEFAULT_SENSENOVA_REPO,
    DEFAULT_VISA_ZIP,
    compute_paired_stats,
)


# ---------------------------------------------------------------------------
# Pure Geometry, Connected Components, Placebo & Independent Ruler Metrics
# ---------------------------------------------------------------------------


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-12 else 0.0


def extract_connected_defect_components(
    mask_hw: np.ndarray,
    *,
    min_area_px: int = 16,
) -> list[dict[str, Any]]:
    """Extract 8-connected foreground components from binary mask `mask_hw` (sorted largest-first)."""
    m = np.asarray(mask_hw) > 0.5
    if m.ndim != 2 or not bool(m.any()):
        return []
    h, w = m.shape
    visited = np.zeros_like(m, dtype=bool)
    comps: list[dict[str, Any]] = []

    try:
        from scipy.ndimage import label as _nd_label

        struct = np.ones((3, 3), dtype=np.int32)
        lbl, n_cc = _nd_label(m, structure=struct)
        for cid in range(1, int(n_cc) + 1):
            cm = lbl == cid
            area = int(cm.sum())
            if area < int(min_area_px):
                continue
            ys, xs = np.where(cm)
            box = [
                round(float(xs.min()) / float(w), 6),
                round(float(ys.min()) / float(h), 6),
                round(float(xs.max() + 1) / float(w), 6),
                round(float(ys.max() + 1) / float(h), 6),
            ]
            comps.append({"mask": cm, "area_px": area, "bbox_norm": box})
    except Exception:
        ys_all, xs_all = np.where(m)
        for y0, x0 in zip(ys_all.tolist(), xs_all.tolist()):
            if visited[y0, x0]:
                continue
            q = deque([(y0, x0)])
            visited[y0, x0] = True
            pts: list[tuple[int, int]] = []
            while q:
                cy, cx = q.popleft()
                pts.append((cy, cx))
                for dy in (-1, 0, 1):
                    ny = cy + dy
                    if ny < 0 or ny >= h:
                        continue
                    for dx in (-1, 0, 1):
                        nx = cx + dx
                        if 0 <= nx < w and m[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
            if len(pts) < int(min_area_px):
                continue
            cm = np.zeros_like(m, dtype=bool)
            ys = [p[0] for p in pts]
            xs = [p[1] for p in pts]
            cm[ys, xs] = True
            box = [
                round(float(min(xs)) / float(w), 6),
                round(float(min(ys)) / float(h), 6),
                round(float(max(xs) + 1) / float(w), 6),
                round(float(max(ys) + 1) / float(h), 6),
            ]
            comps.append({"mask": cm, "area_px": len(pts), "bbox_norm": box})

    comps.sort(key=lambda c: c["area_px"], reverse=True)
    return comps


def _box_center(b: Sequence[float]) -> tuple[float, float]:
    return (0.5 * (float(b[0]) + float(b[2])), 0.5 * (float(b[1]) + float(b[3])))


def select_target_box_and_component(
    pred_boxes: Sequence[Sequence[float]],
    components: Sequence[Mapping[str, Any]],
    *,
    selection_mode: str = "first_pred",
) -> dict[str, Any]:
    """Select primary model-predicted box `B_target` and post-hoc match to GT component `C_target`.

    - `selection_mode == "first_pred"` (default, strictly GT-free autonomous selection):
      ALWAYS locks `B_auto = pred_boxes[0]` WITHOUT consulting GT! GT components are used
      STRICTLY post-hoc for evaluation (`argmax IoU`, or nearest component center when all IoU=0).
    - `selection_mode == "oracle_max_iou"` (legacy diagnostic only): picks highest-IoU pred box.
    """
    if not pred_boxes:
        return {
            "has_prediction": False,
            "diagnosis_hit": False,
            "diagnosis_hit_iou0": False,
            "diagnosis_hit_iou50": False,
            "target_box": None,
            "target_comp_idx": None,
            "target_box_iou": 0.0,
            "selection_mode": selection_mode,
        }
    if not components:
        return {
            "has_prediction": True,
            "diagnosis_hit": False,
            "diagnosis_hit_iou0": False,
            "diagnosis_hit_iou50": False,
            "target_box": [float(v) for v in pred_boxes[0]],
            "target_comp_idx": None,
            "target_box_iou": 0.0,
            "selection_mode": selection_mode,
        }

    if selection_mode == "first_pred":
        b_auto = [float(v) for v in pred_boxes[0]]
        ious = [_box_iou(b_auto, comp["bbox_norm"]) for comp in components]
        best_iou = max(ious)
        if best_iou > 0.0:
            best_c_idx = int(max(range(len(ious)), key=lambda i: ious[i]))
        else:
            bcx, bcy = _box_center(b_auto)
            best_c_idx = int(
                min(
                    range(len(components)),
                    key=lambda i: math.hypot(
                        _box_center(components[i]["bbox_norm"])[0] - bcx,
                        _box_center(components[i]["bbox_norm"])[1] - bcy,
                    ),
                )
            )
        return {
            "has_prediction": True,
            "diagnosis_hit": bool(best_iou > 0.0),
            "diagnosis_hit_iou0": bool(best_iou > 0.0),
            "diagnosis_hit_iou50": bool(best_iou >= 0.50),
            "target_box": b_auto,
            "target_comp_idx": best_c_idx,
            "target_box_iou": round(float(max(0.0, best_iou)), 6),
            "selection_mode": selection_mode,
        }

    if selection_mode == "oracle_max_iou":
        best_iou = -1.0
        best_p_idx = 0
        best_c_idx = 0
        for pi, pb in enumerate(pred_boxes):
            for ci, comp in enumerate(components):
                iou = _box_iou(pb, comp["bbox_norm"])
                if iou > best_iou:
                    best_iou = iou
                    best_p_idx = pi
                    best_c_idx = ci
        return {
            "has_prediction": True,
            "diagnosis_hit": bool(best_iou > 0.0),
            "diagnosis_hit_iou0": bool(best_iou > 0.0),
            "diagnosis_hit_iou50": bool(best_iou >= 0.50),
            "target_box": [float(v) for v in pred_boxes[best_p_idx]],
            "target_comp_idx": int(best_c_idx),
            "target_box_iou": round(float(max(0.0, best_iou)), 6),
            "selection_mode": selection_mode,
        }

    raise ValueError(f"Unknown selection_mode={selection_mode!r}; expected 'first_pred' or 'oracle_max_iou'")


def find_exact_pixel_placebo_support(
    target_box_norm: Sequence[float],
    forbidden_boxes_norm: Sequence[Sequence[float]] = (),
    *,
    grid_size: int = 64,
    seed: int = 0,
) -> dict[str, Any]:
    """Build a 64x64 shifted placebo support mask with GUARANTEED exact pixel area equality.

    Rasterizes `target_box_norm` to integer pixel bounds `(ix1, iy1, ix2, iy2)` with shape `(pw, ph)`
    and pixel count `N_px = pw * ph`, then searches all valid integer translations `(px1, py1)` on the
    `grid_size x grid_size` grid so `placebo_mask.sum() == target_mask.sum() == N_px` 100% of the time!
    """
    g = int(grid_size)
    x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in target_box_norm]
    ix1 = max(0, min(g - 1, int(math.floor(x1 * g))))
    iy1 = max(0, min(g - 1, int(math.floor(y1 * g))))
    ix2 = max(ix1 + 1, min(g, int(math.ceil(x2 * g))))
    iy2 = max(iy1 + 1, min(g, int(math.ceil(y2 * g))))
    pw = ix2 - ix1
    ph = iy2 - iy1

    tgt_np = np.zeros((g, g), dtype=np.int32)
    tgt_np[iy1:iy2, ix1:ix2] = 1

    forb_np = np.zeros((g, g), dtype=np.int32)
    for fb in forbidden_boxes_norm:
        fx1, fy1, fx2, fy2 = [max(0.0, min(1.0, float(v))) for v in fb]
        fix1 = max(0, min(g - 1, int(math.floor(fx1 * g))))
        fiy1 = max(0, min(g - 1, int(math.floor(fy1 * g))))
        fix2 = max(fix1 + 1, min(g, int(math.ceil(fx2 * g))))
        fiy2 = max(fiy1 + 1, min(g, int(math.ceil(fy2 * g))))
        forb_np[fiy1:fiy2, fix1:fix2] = 1

    # 2D prefix sums for O(1) overlap query at every integer translation on the 64x64 grid
    ps_tgt = np.pad(tgt_np, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    ps_forb = np.pad(forb_np, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)

    def _rect_sum(ps: np.ndarray, rx1: int, ry1: int, rx2: int, ry2: int) -> int:
        return int(ps[ry2, rx2] - ps[ry1, rx2] - ps[ry2, rx1] + ps[ry1, rx1])

    tcx = 0.5 * (ix1 + ix2)
    tcy = 0.5 * (iy1 + iy2)
    rng = np.random.default_rng(int(seed))

    best_coords = (max(0, g - ix2), max(0, g - iy2))
    best_key: tuple[int, int, float, float] | None = None
    for py1 in range(0, g - ph + 1):
        py2 = py1 + ph
        cy = 0.5 * (py1 + py2)
        for px1 in range(0, g - pw + 1):
            px2 = px1 + pw
            ov_t = _rect_sum(ps_tgt, px1, py1, px2, py2)
            ov_f = _rect_sum(ps_forb, px1, py1, px2, py2)
            dist_sq = (0.5 * (px1 + px2) - tcx) ** 2 + (cy - tcy) ** 2
            key = (ov_t, ov_f, -dist_sq, float(rng.random() * 1e-6))
            if best_key is None or key < best_key:
                best_key = key
                best_coords = (px1, py1)

    px1, py1 = best_coords
    px2, py2 = px1 + pw, py1 + ph
    pla_np = np.zeros((g, g), dtype=np.int32)
    pla_np[py1:py2, px1:px2] = 1

    tgt_mask = torch.from_numpy(tgt_np.astype(np.float32))[None, None]
    pla_mask = torch.from_numpy(pla_np.astype(np.float32))[None, None]
    tgt_px = int(tgt_np.sum())
    pla_px = int(pla_np.sum())
    ov_tgt = int((tgt_np & pla_np).sum())
    pla_box_norm = [round(px1 / float(g), 6), round(py1 / float(g), 6), round(px2 / float(g), 6), round(py2 / float(g), 6)]
    tgt_box_snapped = [round(ix1 / float(g), 6), round(iy1 / float(g), 6), round(ix2 / float(g), 6), round(iy2 / float(g), 6)]
    return {
        "target_mask_64": tgt_mask,
        "placebo_mask_64": pla_mask,
        "target_box_snapped": tgt_box_snapped,
        "placebo_box_norm": pla_box_norm,
        "target_px": tgt_px,
        "placebo_px": pla_px,
        "exact_pixel_area_match": bool(tgt_px == pla_px),
        "strictly_disjoint": bool(ov_tgt == 0),
        "overlap_px": ov_tgt,
    }


def _feather_support_for_image(support_mask_64: torch.Tensor, h: int, w: int, feather_px: int = 4) -> np.ndarray:
    """Resize `[1, 1, 64, 64]` support to `(h, w)` and apply exact `feather_mask_cosine` alpha in `[0, 1]`."""
    from iadu.fixpoint.sensenova_adapter import feather_mask_cosine

    up = F.interpolate(support_mask_64.float(), size=(int(h), int(w)), mode="nearest")
    feathered = feather_mask_cosine(up, feather_px=int(feather_px))
    return feathered[0, 0].detach().cpu().numpy().astype(np.float32)


def apply_feathered_local_editor(
    query_pil: Image.Image,
    ref_pil: Image.Image,
    support_mask_64: torch.Tensor,
    mode: str,
    *,
    feather_px: int = 4,
    inpaint_radius: int = 5,
) -> Image.Image:
    """Apply a non-generative local editor strictly on the EXACT same feathered support as 20-step ODE.

    Supported `mode`:
      - `"telea"`    : OpenCV `cv2.inpaint(..., cv2.INPAINT_TELEA)` blended with exact feathered alpha.
      - `"blur"`     : Exterior-ring mean fill + heavy Gaussian blur blended with exact feathered alpha.
      - `"ref_copy"` : Direct coordinate paste from normal `ref_pil` blended with exact feathered alpha.
    """
    q_rgb = np.asarray(query_pil.convert("RGB"), dtype=np.uint8)
    h, w, _ = q_rgb.shape
    core = F.interpolate(support_mask_64.float(), size=(h, w), mode="nearest")[0, 0].numpy() > 0.5
    alpha = _feather_support_for_image(support_mask_64, h, w, feather_px=feather_px)[..., None]

    if mode == "telea":
        import cv2

        mask_u8 = (core.astype(np.uint8)) * 255
        bgr = cv2.cvtColor(q_rgb, cv2.COLOR_RGB2BGR)
        inp_bgr = cv2.inpaint(bgr, mask_u8, inpaintRadius=float(inpaint_radius), flags=cv2.INPAINT_TELEA)
        edited_f = cv2.cvtColor(inp_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    elif mode == "blur":
        ring = (alpha[..., 0] > 0.01) & (~core)
        if not bool(ring.any()):
            ring = ~core
        fill_color = q_rgb[ring].mean(axis=0).astype(np.float32) if bool(ring.any()) else q_rgb.mean(axis=(0, 1)).astype(np.float32)
        filled = q_rgb.astype(np.float32).copy()
        filled[core] = fill_color
        try:
            import cv2

            edited_f = cv2.GaussianBlur(filled, (31, 31), sigmaX=11.0, sigmaY=11.0)
        except Exception:
            t_in = torch.from_numpy(filled).permute(2, 0, 1)[None]
            edited_f = F.avg_pool2d(t_in, kernel_size=15, stride=1, padding=7)[0].permute(1, 2, 0).numpy()
    elif mode == "ref_copy":
        ref_rgb = np.asarray(ref_pil.convert("RGB").resize((w, h), Image.BICUBIC), dtype=np.float32)
        edited_f = ref_rgb
    else:
        raise ValueError(f"Unknown local editor mode={mode!r}; expected 'telea', 'blur', or 'ref_copy'")

    blended = np.clip(alpha * edited_f + (1.0 - alpha) * q_rgb.astype(np.float32), 0.0, 255.0).round().astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def compute_paired_stats_exact(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired delta, 95% bootstrap CI, win rate, and FULL-PRECISION two-sided Wilcoxon p-value (never rounded to 0.0!)."""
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
    if np.any(np.abs(diff) > 1e-12):
        try:
            from scipy.stats import wilcoxon

            p_val = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
        except Exception:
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
        "wilcoxon_p": p_val,
    }


def compute_adapter_sha256(peft_adapter: Path | None) -> str | None:
    """Compute exact runtime SHA-256 of `adapter_model.safetensors` inside `peft_adapter`."""
    if peft_adapter is None:
        return None
    p = Path(peft_adapter)
    sf = p if p.is_file() else (p / "adapter_model.safetensors")
    if not sf.is_file():
        for sub in ("standard_peft_export", "und_lora_adapter", "unified_lora"):
            cand = p / sub / "adapter_model.safetensors"
            if cand.is_file():
                sf = cand
                break
    if not sf.is_file():
        return None
    h = hashlib.sha256()
    with sf.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def score_single_edit_with_frozen_ruler(
    *,
    orig_01: torch.Tensor,
    edited_01: torch.Tensor,
    ruler: Any,
    cat_state: Any,
    target_mask_hw: np.ndarray,
    other_mask_hw: np.ndarray | None,
    edit_box_norm: Sequence[float],
    amap_orig_cache: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score one edited image strictly via frozen external `DINOv2-L` k-NN distance + exterior PSNR."""
    h_t, w_t = target_mask_hw.shape

    def _to_mask_res(am: torch.Tensor) -> np.ndarray:
        if am.ndim == 2:
            am = am.unsqueeze(0).unsqueeze(0)
        elif am.ndim == 3:
            am = am.unsqueeze(1)
        return F.interpolate(am.float(), size=(h_t, w_t), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()

    m_orig = amap_orig_cache if amap_orig_cache is not None else _to_mask_res(ruler.compare_with_bank(orig_01, cat_state).anomaly_map)
    m_edit = _to_mask_res(ruler.compare_with_bank(edited_01, cat_state).anomaly_map)

    tgt_b = np.asarray(target_mask_hw) > 0.5
    s0_tgt = float(np.mean(m_orig[tgt_b])) if bool(tgt_b.any()) else 0.0
    s1_tgt = float(np.mean(m_edit[tgt_b])) if bool(tgt_b.any()) else 0.0
    supp_pct = 100.0 * (s0_tgt - s1_tgt) / max(s0_tgt, 1e-6)

    has_other = other_mask_hw is not None and bool((np.asarray(other_mask_hw) > 0.5).any())
    ret_pct: float | None = None
    if has_other:
        oth_b = np.asarray(other_mask_hw) > 0.5
        s0_oth = float(np.mean(m_orig[oth_b]))
        s1_oth = float(np.mean(m_edit[oth_b]))
        ret_pct = 100.0 * s1_oth / max(s0_oth, 1e-6)

    ext_psnr = compute_exterior_psnr_db(orig_01, edited_01, edit_box_norm)
    return {
        "orig_target_score": round(s0_tgt, 6),
        "edited_target_score": round(s1_tgt, 6),
        "target_suppression_pct": round(supp_pct, 4),
        "has_non_target_defects": has_other,
        "non_target_retention_pct": round(ret_pct, 4) if ret_pct is not None else None,
        "exterior_psnr_db": round(ext_psnr, 4),
        "_m_orig": m_orig,
    }


def find_equal_area_placebo_box(
    target_box_norm: Sequence[float],
    forbidden_boxes_norm: Sequence[Sequence[float]] = (),
    *,
    grid_steps: int = 13,
    seed: int = 0,
) -> tuple[list[float], bool]:
    """Find a shifted placebo box of EXACT identical `(width, height)` (exact same area)
    that avoids `target_box_norm` and all `forbidden_boxes_norm`.

    Returns `(placebo_box_norm, strictly_disjoint_from_target)`.
    """
    x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in target_box_norm]
    bw = max(1e-3, x2 - x1)
    bh = max(1e-3, y2 - y1)
    max_x1 = max(0.0, 1.0 - bw)
    max_y1 = max(0.0, 1.0 - bh)

    tcx = 0.5 * (x1 + x2)
    tcy = 0.5 * (y1 + y2)

    xs = np.linspace(0.0, max_x1, max(3, int(grid_steps)))
    ys = np.linspace(0.0, max_y1, max(3, int(grid_steps)))
    # Also include exact opposite-corner candidate
    cand_coords: list[tuple[float, float]] = [(max_x1 - x1, max_y1 - y1)]
    for cx1 in xs:
        for cy1 in ys:
            cand_coords.append((float(cx1), float(cy1)))

    rng = np.random.default_rng(int(seed))
    best_box = [max(0.0, max_x1 - x1), max(0.0, max_y1 - y1), min(1.0, max(0.0, max_x1 - x1) + bw), min(1.0, max(0.0, max_y1 - y1) + bh)]
    best_key: tuple[float, float, float, float] | None = None

    for cx1, cy1 in cand_coords:
        cx1 = max(0.0, min(max_x1, cx1))
        cy1 = max(0.0, min(max_y1, cy1))
        cand = [cx1, cy1, cx1 + bw, cy1 + bh]
        iou_target = _box_iou(cand, [x1, y1, x2, y2])
        iou_forb = sum(_box_iou(cand, fb) for fb in forbidden_boxes_norm)
        dist = math.hypot((cx1 + 0.5 * bw) - tcx, (cy1 + 0.5 * bh) - tcy)
        # Prioritize: 1) zero overlap with target, 2) zero overlap with other GT defects, 3) farther center
        key = (iou_target, iou_forb, -dist, float(rng.random() * 1e-6))
        if best_key is None or key < best_key:
            best_key = key
            best_box = cand

    strictly_disjoint = bool(_box_iou(best_box, [x1, y1, x2, y2]) <= 1e-9)
    return [round(float(v), 6) for v in best_box], strictly_disjoint


def box_norm_to_support_mask(box_norm: Sequence[float], h: int, w: int) -> torch.Tensor:
    """Rasterize normalized `[x1, y1, x2, y2]` to `[1, 1, H, W]` float32 mask."""
    x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in box_norm]
    ix1 = max(0, min(w - 1, int(math.floor(x1 * w))))
    iy1 = max(0, min(h - 1, int(math.floor(y1 * h))))
    ix2 = max(ix1 + 1, min(w, int(math.ceil(x2 * w))))
    iy2 = max(iy1 + 1, min(h, int(math.ceil(y2 * h))))
    m = torch.zeros((1, 1, h, w), dtype=torch.float32)
    m[:, :, iy1:iy2, ix1:ix2] = 1.0
    return m


def compute_exterior_psnr_db(
    orig_01: torch.Tensor,
    edited_01: torch.Tensor,
    edit_box_norm: Sequence[float],
) -> float:
    """Compute PSNR (dB) strictly outside `edit_box_norm` on `[1, 3, H, W]` unit-range tensors."""
    if orig_01.shape != edited_01.shape or orig_01.ndim != 4:
        raise ValueError(f"Expected matching [1, 3, H, W] tensors, got {orig_01.shape} vs {edited_01.shape}")
    _, _, h, w = orig_01.shape
    in_mask = box_norm_to_support_mask(edit_box_norm, h, w).to(device=orig_01.device, dtype=torch.float32)
    ext_mask = (1.0 - in_mask).expand_as(orig_01)
    denom = float(ext_mask.sum().item())
    if denom <= 0.0:
        return 100.0
    mse = float((((edited_01.float() - orig_01.float()) ** 2) * ext_mask).sum().item() / denom)
    if mse <= 1e-10:
        return 100.0
    return float(min(100.0, 10.0 * math.log10(1.0 / mse)))


@torch.no_grad()
def score_closed_loop_with_frozen_ruler(
    *,
    orig_01: torch.Tensor,
    repaired_01: torch.Tensor,
    placebo_01: torch.Tensor,
    ruler: Any,
    cat_state: Any,
    target_mask_hw: np.ndarray,
    other_mask_hw: np.ndarray | None,
    target_box_norm: Sequence[float],
    placebo_box_norm: Sequence[float],
) -> dict[str, Any]:
    """Evaluate `orig`, `repaired`, and `placebo` strictly using an independent frozen `ruler` (DINOv2-L)."""
    amap_orig = ruler.compare_with_bank(orig_01, cat_state).anomaly_map
    amap_rep = ruler.compare_with_bank(repaired_01, cat_state).anomaly_map
    amap_pla = ruler.compare_with_bank(placebo_01, cat_state).anomaly_map

    h_t, w_t = target_mask_hw.shape

    def _to_mask_res(am: torch.Tensor) -> np.ndarray:
        if am.ndim == 2:
            am = am.unsqueeze(0).unsqueeze(0)
        elif am.ndim == 3:
            am = am.unsqueeze(1)
        up = F.interpolate(am.float(), size=(h_t, w_t), mode="bilinear", align_corners=False)
        return up[0, 0].detach().cpu().numpy()

    m_orig = _to_mask_res(amap_orig)
    m_rep = _to_mask_res(amap_rep)
    m_pla = _to_mask_res(amap_pla)

    tgt_b = np.asarray(target_mask_hw) > 0.5
    s0_tgt = float(np.mean(m_orig[tgt_b])) if bool(tgt_b.any()) else 0.0
    s_rep_tgt = float(np.mean(m_rep[tgt_b])) if bool(tgt_b.any()) else 0.0
    s_pla_tgt = float(np.mean(m_pla[tgt_b])) if bool(tgt_b.any()) else 0.0

    rep_suppression_pct = 100.0 * (s0_tgt - s_rep_tgt) / max(s0_tgt, 1e-6)
    pla_suppression_pct = 100.0 * (s0_tgt - s_pla_tgt) / max(s0_tgt, 1e-6)

    has_other = other_mask_hw is not None and bool((np.asarray(other_mask_hw) > 0.5).any())
    rep_other_retention_pct: float | None = None
    pla_other_retention_pct: float | None = None
    if has_other:
        oth_b = np.asarray(other_mask_hw) > 0.5
        s0_oth = float(np.mean(m_orig[oth_b]))
        s_rep_oth = float(np.mean(m_rep[oth_b]))
        s_pla_oth = float(np.mean(m_pla[oth_b]))
        rep_other_retention_pct = 100.0 * s_rep_oth / max(s0_oth, 1e-6)
        pla_other_retention_pct = 100.0 * s_pla_oth / max(s0_oth, 1e-6)

    rep_ext_psnr = compute_exterior_psnr_db(orig_01, repaired_01, target_box_norm)
    pla_ext_psnr = compute_exterior_psnr_db(orig_01, placebo_01, placebo_box_norm)

    return {
        "orig_target_score": round(s0_tgt, 6),
        "repaired_target_score": round(s_rep_tgt, 6),
        "placebo_target_score": round(s_pla_tgt, 6),
        "repair_target_suppression_pct": round(rep_suppression_pct, 4),
        "placebo_target_suppression_pct": round(pla_suppression_pct, 4),
        "suppression_gain_vs_placebo_pp": round(rep_suppression_pct - pla_suppression_pct, 4),
        "has_non_target_defects": has_other,
        "repair_non_target_retention_pct": round(rep_other_retention_pct, 4) if rep_other_retention_pct is not None else None,
        "placebo_non_target_retention_pct": round(pla_other_retention_pct, 4) if pla_other_retention_pct is not None else None,
        "repair_exterior_psnr_db": round(rep_ext_psnr, 4),
        "placebo_exterior_psnr_db": round(pla_ext_psnr, 4),
        "_maps": (m_orig, m_rep, m_pla),
    }


def _save_closed_loop_vis_panel(
    out_path: Path,
    *,
    query_pil: Image.Image,
    rep_pil: Image.Image,
    pla_pil: Image.Image,
    m_orig: np.ndarray,
    m_rep: np.ndarray,
    b_target: Sequence[float],
    b_placebo: Sequence[float],
    other_boxes: Sequence[Sequence[float]],
    title_text: str,
    panel_size: int = 384,
) -> None:
    """Save a crisp 5-panel high-res comparison grid for multi-defect local self-repair."""
    from PIL import ImageDraw

    def _draw_box(draw: ImageDraw.ImageDraw, box: Sequence[float], color: tuple[int, int, int], width: int = 3) -> None:
        x1, y1, x2, y2 = [float(v) * panel_size for v in box]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)

    def _heatmap_pil(arr: np.ndarray, vmax: float) -> Image.Image:
        norm = np.clip(arr.astype(np.float32) / max(vmax, 1e-6), 0.0, 1.0)
        # Perceptually clear inferno-like RGB ramp (dark navy -> orange -> bright yellow)
        r = np.clip(norm * 1.8, 0.0, 1.0)
        g = np.clip((norm - 0.25) * 1.4, 0.0, 1.0)
        b = np.clip(0.35 * (1.0 - norm) + np.maximum(0.0, norm - 0.75) * 2.5, 0.0, 1.0)
        rgb = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
        return Image.fromarray(rgb, mode="RGB").resize((panel_size, panel_size), Image.BICUBIC)

    q_im = query_pil.convert("RGB").resize((panel_size, panel_size), Image.BICUBIC)
    q_annot = q_im.copy()
    dq = ImageDraw.Draw(q_annot)
    for ob in other_boxes:
        _draw_box(dq, ob, (0, 220, 255), width=3)
    _draw_box(dq, b_placebo, (255, 220, 0), width=3)
    _draw_box(dq, b_target, (255, 45, 45), width=4)

    r_im = rep_pil.convert("RGB").resize((panel_size, panel_size), Image.BICUBIC)
    p_im = pla_pil.convert("RGB").resize((panel_size, panel_size), Image.BICUBIC)
    vmax = float(max(np.percentile(m_orig, 99.5), np.percentile(m_rep, 99.5), 1e-4))
    h_orig = _heatmap_pil(m_orig, vmax)
    h_rep = _heatmap_pil(m_rep, vmax)

    header_h = 44
    gap = 6
    panels = [
        ("1. Query (Red=SelfDiag, Cyan=Other, Yel=Placebo)", q_annot),
        ("2. Native Self-Repair (20-step)", r_im),
        ("3. Shifted-Box Placebo (20-step)", p_im),
        ("4. Frozen DINOv2-L Before", h_orig),
        ("5. Frozen DINOv2-L After", h_rep),
    ]
    total_w = len(panels) * panel_size + (len(panels) + 1) * gap
    total_h = header_h + panel_size + 28
    canvas = Image.new("RGB", (total_w, total_h), (18, 18, 22))
    dc = ImageDraw.Draw(canvas)
    dc.text((10, 8), title_text, fill=(245, 245, 245))
    for i, (lbl, im) in enumerate(panels):
        x0 = gap + i * (panel_size + gap)
        canvas.paste(im, (x0, header_h))
        dc.text((x0 + 4, header_h + panel_size + 6), lbl[:52], fill=(215, 215, 225))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


# ---------------------------------------------------------------------------
# GPU Closed-Loop Runner (Self-Diagnosis -> 20-Step Native Repair -> DINOv2)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _diagnose_query_boxes(
    adapter: Any,
    ref_pil: Image.Image,
    query_pil: Image.Image,
    *,
    category: str,
    disable_thinking: bool = True,
    max_new_tokens: int = 256,
) -> tuple[str, list[list[float]]]:
    """Run locked single-weight `_und` diagnosis on `(ref_pil, query_pil)` with zero GT leakage."""
    from sensenova_u1.models.neo_unify.conversation import get_conv_template
    from sensenova_u1.models.neo_unify.modeling_neo_chat import load_image_native

    m = adapter.model
    tok = adapter.tokenizer
    cat_h = category.replace("_", " ")
    user_turn = (
        "Image-1 (Normal Reference): <image>\n"
        "Image-2 (Query Sample): <image>\n"
        f"Inspect the query {cat_h} (Image-2) against the defect-free reference (Image-1). "
        "Report Verdict (normal or defective) and normalized bounding boxes [x1, y1, x2, y2] in [0, 1] "
        "for all distinct defect instances ('BBox: none' if defect-free)."
    )

    pvs, ghws = [], []
    for im in (ref_pil, query_pil):
        pv, ghw = load_image_native(
            im.convert("RGB"),
            m.patch_size,
            m.downsample_ratio,
            min_pixels=384 * 384,
            max_pixels=768 * 768,
            upscale=False,
        )
        pvs.append(pv.to(device=adapter.device, dtype=adapter.dtype))
        ghws.append(ghw.to(device=adapter.device))
    pixel_values = torch.cat(pvs, dim=0)
    grid_hw = torch.cat(ghws, dim=0)

    template = get_conv_template(m.template)
    template.system_message = UND_SYSTEM_PROMPT
    template.append_message(template.roles[0], user_turn)
    template.append_message(template.roles[1], None)
    query_str = template.get_prompt()
    if disable_thinking:
        query_str += "<think>\n\n</think>\n\n"

    img_start = "<img>"
    img_ctx = "<IMG_CONTEXT>"
    img_end = "</img>"
    m.img_context_token_id = tok.convert_tokens_to_ids(img_ctx)
    m.img_start_token_id = tok.convert_tokens_to_ids(img_start)
    for i in range(grid_hw.shape[0]):
        n_tok = int(grid_hw[i, 0] * grid_hw[i, 1] * (m.downsample_ratio ** 2))
        query_str = query_str.replace("<image>", img_start + img_ctx * n_tok + img_end, 1)

    input_ids = tok(query_str, return_tensors="pt")["input_ids"].to(adapter.device)
    eos_id = int(tok.convert_tokens_to_ids(template.sep.strip()))
    forbid = [int(m.img_context_token_id)] if m.img_context_token_id is not None and int(m.img_context_token_id) >= 0 else None
    gen_ids = adapter.generate_und_ids(
        input_ids=input_ids,
        pixel_values=pixel_values,
        grid_hw=grid_hw,
        eos_token_id=eos_id,
        max_new_tokens=int(max_new_tokens),
        do_sample=False,
        num_return_sequences=1,
        forbid_token_ids=forbid,
    )[0]
    text = tok.decode(gen_ids, skip_special_tokens=True).strip()
    boxes = extract_bboxes(strip_think_tags(text))
    return text, boxes


def _aggregate_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    rep_sup = [float(r["repair_target_suppression_pct"]) for r in rows]
    pla_sup = [float(r["placebo_target_suppression_pct"]) for r in rows]
    rep_psnr = [float(r["repair_exterior_psnr_db"]) for r in rows]
    pla_psnr = [float(r["placebo_exterior_psnr_db"]) for r in rows]
    oth_rows = [r for r in rows if r.get("has_non_target_defects") and r.get("repair_non_target_retention_pct") is not None]
    out: dict[str, Any] = {
        "n": len(rows),
        "diagnosis_hit_rate": round(float(np.mean([1.0 if r.get("diagnosis_hit") else 0.0 for r in rows])), 4),
        "mean_target_box_iou": round(float(np.mean([float(r.get("target_box_iou", 0.0)) for r in rows])), 4),
        "mean_repair_target_suppression_pct": round(float(np.mean(rep_sup)), 4),
        "mean_placebo_target_suppression_pct": round(float(np.mean(pla_sup)), 4),
        "paired_suppression_repair_vs_placebo": compute_paired_stats(rep_sup, pla_sup),
        "mean_repair_exterior_psnr_db": round(float(np.mean(rep_psnr)), 4),
        "mean_placebo_exterior_psnr_db": round(float(np.mean(pla_psnr)), 4),
        "n_multi_defect_with_other": len(oth_rows),
    }
    if oth_rows:
        rep_ret = [float(r["repair_non_target_retention_pct"]) for r in oth_rows]
        pla_ret = [float(r["placebo_non_target_retention_pct"]) for r in oth_rows]
        out["mean_repair_non_target_retention_pct"] = round(float(np.mean(rep_ret)), 4)
        out["mean_placebo_non_target_retention_pct"] = round(float(np.mean(pla_ret)), 4)
        out["paired_retention_repair_vs_placebo"] = compute_paired_stats(rep_ret, pla_ret)
    return out


def evaluate_closed_loop_dataset(
    *,
    dataset_name: str,
    zip_path: Path,
    adapter: Any,
    ruler: Any,
    seed: int = 0,
    eval_size: int = 256,
    ruler_size: int = 518,
    target_pixels: int = 512 * 512,
    ode_steps: int = 20,
    cfg_scale: float = 3.5,
    feather_px: int = 4,
    min_comp_area_px: int = 16,
    multi_defect_only: bool = False,
    max_samples: int = 60,
    same_weight_keep: bool = True,
    disable_thinking: bool = True,
    save_vis_dir: Path | None = None,
    save_vis_count: int = 6,
) -> dict[str, Any]:
    """Run the 3-step self-diagnosis -> native 20-step repair -> frozen DINOv2-L verification."""
    samples = load_heldout_zip(zip_path, dataset_name)
    by_cat: dict[str, list[Any]] = defaultdict(list)
    for s in samples:
        by_cat[s.category].append(s)

    rng = np.random.default_rng(int(seed))
    rows: list[dict[str, Any]] = []
    vis_saved: list[str] = []

    with ZipImageStore() as store:
        # Discover candidate multi-defect (and optionally single-defect) test anomalies
        candidates: list[tuple[str, Any, list[dict[str, Any]], list[Any]]] = []
        for cat in sorted(by_cat.keys()):
            cat_samples = by_cat[cat]
            train_good = [s for s in cat_samples if s.split == "train" and s.label == 0]
            test_anom = [s for s in cat_samples if s.split == "test" and s.label == 1]
            if not train_good or not test_anom:
                continue
            for s in test_anom:
                mask_np, _ = store.read_mask_and_width(s.zip_path, s.mask_members, eval_size)
                comps = extract_connected_defect_components(mask_np, min_area_px=min_comp_area_px)
                if not comps:
                    continue
                if multi_defect_only and len(comps) < 2:
                    continue
                candidates.append((cat, s, comps, train_good))

        # Category-stratified round-robin: multi-defect (>=2 components) first across ALL categories,
        # then single-defect fallback across categories so no single object class dominates!
        multi_by_cat: dict[str, list[tuple[str, Any, list[dict[str, Any]], list[Any]]]] = defaultdict(list)
        single_by_cat: dict[str, list[tuple[str, Any, list[dict[str, Any]], list[Any]]]] = defaultdict(list)
        for item in candidates:
            (multi_by_cat if len(item[2]) >= 2 else single_by_cat)[item[0]].append(item)

        def _round_robin(grouped: Mapping[str, list[Any]]) -> list[Any]:
            queues = [
                sorted(grouped[c], key=lambda x: (-len(x[2]), x[1].image_member))
                for c in sorted(grouped.keys())
            ]
            out_rr: list[Any] = []
            pos = 0
            while True:
                added = False
                for q in queues:
                    if pos < len(q):
                        out_rr.append(q[pos])
                        added = True
                if not added:
                    break
                pos += 1
            return out_rr

        candidates = _round_robin(multi_by_cat) + ([] if multi_defect_only else _round_robin(single_by_cat))
        if max_samples > 0:
            candidates = candidates[: int(max_samples)]

        cat_state_cache: dict[str, tuple[Image.Image, Any]] = {}
        for idx, (cat, s, comps, train_good) in enumerate(candidates):
            if cat not in cat_state_cache:
                ref_idx = int(rng.integers(0, len(train_good)))
                ref_pil = store.read_pil(train_good[ref_idx].zip_path, train_good[ref_idx].image_member)
                # Build 4-ref frozen DINOv2 bank (independent external detector!) while model sees 1-shot ref
                bank_n = min(4, len(train_good))
                bank_idx = rng.choice(len(train_good), size=bank_n, replace=False)
                bank_pils = [store.read_pil(train_good[i].zip_path, train_good[i].image_member) for i in bank_idx]
                bank_t = torch.stack([_pil_to_unit_tensor(im, ruler_size, ruler.device) for im in bank_pils])
                cat_state_cache[cat] = (ref_pil, ruler.encode_reference_bank(bank_t))
            ref_pil, cat_state = cat_state_cache[cat]
            query_pil = store.read_pil(s.zip_path, s.image_member)

            # Step 1: Self-diagnosis (strictly blind to GT mask!)
            diag_text, pred_boxes = _diagnose_query_boxes(
                adapter,
                ref_pil,
                query_pil,
                category=cat,
                disable_thinking=disable_thinking,
            )
            sel = select_target_box_and_component(pred_boxes, comps)
            if not sel["has_prediction"]:
                # Model missed defect completely (0 predicted boxes -> 0% suppression, 100% retention, inf PSNR)
                rows.append({
                    "id": f"{dataset_name}::{cat}::{s.image_member}",
                    "category": cat,
                    "num_gt_components": len(comps),
                    "has_prediction": False,
                    "diagnosis_hit": False,
                    "target_box_iou": 0.0,
                    "repair_target_suppression_pct": 0.0,
                    "placebo_target_suppression_pct": 0.0,
                    "suppression_gain_vs_placebo_pp": 0.0,
                    "has_non_target_defects": len(comps) >= 2,
                    "repair_non_target_retention_pct": 100.0 if len(comps) >= 2 else None,
                    "placebo_non_target_retention_pct": 100.0 if len(comps) >= 2 else None,
                    "repair_exterior_psnr_db": 100.0,
                    "placebo_exterior_psnr_db": 100.0,
                })
                continue

            b_target = sel["target_box"]
            c_idx = int(sel["target_comp_idx"]) if sel["target_comp_idx"] is not None else 0
            c_target_mask = comps[c_idx]["mask"]
            other_comps = [c for ci, c in enumerate(comps) if ci != c_idx]
            other_mask = np.logical_or.reduce([c["mask"] for c in other_comps]) if other_comps else None
            other_boxes = [c["bbox_norm"] for c in other_comps]

            b_placebo, pla_disjoint = find_equal_area_placebo_box(
                b_target, forbidden_boxes_norm=other_boxes, seed=seed + idx
            )

            # Step 2: 20-step Native Zero-Drift Repair on B_target vs Equal-Area Shifted Placebo Box
            sup_target = box_norm_to_support_mask(b_target, 64, 64)
            sup_placebo = box_norm_to_support_mask(b_placebo, 64, 64)

            rep_pil = adapter.sample_zero_drift_pil(
                query_img=query_pil,
                ref_imgs=[ref_pil],
                support_mask=sup_target,
                prompt=DEFAULT_PROMPT_NORM,
                num_steps=ode_steps,
                cfg_scale=cfg_scale,
                target_pixels=target_pixels,
                seed=seed + idx * 13,
                disable_adapter_for_null=(not same_weight_keep),
                unclamped=False,
                feather_px=feather_px,
                same_weight_keep=same_weight_keep,
                null_drop_refs=same_weight_keep,
            )
            pla_pil = adapter.sample_zero_drift_pil(
                query_img=query_pil,
                ref_imgs=[ref_pil],
                support_mask=sup_placebo,
                prompt=DEFAULT_PROMPT_NORM,
                num_steps=ode_steps,
                cfg_scale=cfg_scale,
                target_pixels=target_pixels,
                seed=seed + idx * 13,
                disable_adapter_for_null=(not same_weight_keep),
                unclamped=False,
                feather_px=feather_px,
                same_weight_keep=same_weight_keep,
                null_drop_refs=same_weight_keep,
            )

            # Step 3: Independent Frozen External Detector (DINOv2-L) Re-Inspection
            orig_t = _pil_to_unit_tensor(query_pil, ruler_size, ruler.device).unsqueeze(0)
            rep_t = _pil_to_unit_tensor(rep_pil, ruler_size, ruler.device).unsqueeze(0)
            pla_t = _pil_to_unit_tensor(pla_pil, ruler_size, ruler.device).unsqueeze(0)
            metrics = score_closed_loop_with_frozen_ruler(
                orig_01=orig_t,
                repaired_01=rep_t,
                placebo_01=pla_t,
                ruler=ruler,
                cat_state=cat_state,
                target_mask_hw=c_target_mask,
                other_mask_hw=other_mask,
                target_box_norm=b_target,
                placebo_box_norm=b_placebo,
            )
            m_orig, m_rep, _ = metrics.pop("_maps")
            if (
                save_vis_dir is not None
                and len(vis_saved) < int(save_vis_count)
                and sel["diagnosis_hit"]
                and len(comps) >= 2
                and float(metrics["repair_target_suppression_pct"]) > 0.0
            ):
                vis_p = Path(save_vis_dir) / f"{dataset_name}_{len(vis_saved):02d}_{cat}_{idx:03d}.png"
                ret_str = (
                    f"{metrics['repair_non_target_retention_pct']:.1f}%"
                    if metrics["repair_non_target_retention_pct"] is not None
                    else "n/a"
                )
                title = (
                    f"{dataset_name}/{cat} (K={len(comps)} defects, IoU={sel['target_box_iou']:.2f}) | "
                    f"Target Supp: {metrics['repair_target_suppression_pct']:+.1f}% vs Placebo {metrics['placebo_target_suppression_pct']:+.1f}% | "
                    f"Other Ret: {ret_str} | Ext PSNR: {metrics['repair_exterior_psnr_db']:.1f} dB"
                )
                _save_closed_loop_vis_panel(
                    vis_p,
                    query_pil=query_pil,
                    rep_pil=rep_pil,
                    pla_pil=pla_pil,
                    m_orig=m_orig,
                    m_rep=m_rep,
                    b_target=b_target,
                    b_placebo=b_placebo,
                    other_boxes=other_boxes,
                    title_text=title,
                )
                vis_saved.append(str(vis_p))
            rows.append({
                "id": f"{dataset_name}::{cat}::{s.image_member}",
                "category": cat,
                "num_gt_components": len(comps),
                "has_prediction": True,
                "diagnosis_hit": sel["diagnosis_hit"],
                "target_box": b_target,
                "placebo_box": b_placebo,
                "placebo_strictly_disjoint": pla_disjoint,
                "target_box_iou": sel["target_box_iou"],
                "diag_excerpt": diag_text[:200],
                **metrics,
            })
            if (idx + 1) % 10 == 0 or (idx + 1) == len(candidates):
                print(
                    f"[closed_loop:{dataset_name}] {idx + 1}/{len(candidates)} cat={cat} K={len(comps)} "
                    f"hit={sel['diagnosis_hit']} supp={metrics['repair_target_suppression_pct']:+.1f}% vs pla={metrics['placebo_target_suppression_pct']:+.1f}%",
                    flush=True,
                )

    multi_rows = [r for r in rows if int(r["num_gt_components"]) >= 2]
    single_rows = [r for r in rows if int(r["num_gt_components"]) == 1]
    return {
        "dataset": dataset_name,
        "overall": _aggregate_rows(rows),
        "multi_defect_subset": _aggregate_rows(multi_rows),
        "single_defect_subset": _aggregate_rows(single_rows),
        "saved_visualizations": vis_saved,
        "per_sample_rows": rows,
    }


def _select_stratified_candidates(
    *,
    dataset_name: str,
    zip_path: Path,
    store: ZipImageStore,
    eval_size: int,
    min_comp_area_px: int = 16,
    multi_defect_only: bool = False,
    max_samples: int = 60,
    allowed_ids: Sequence[str] | None = None,
) -> tuple[list[tuple[str, Any, list[dict[str, Any]], list[Any]]], dict[str, list[Any]]]:
    """Deterministically select category-stratified multi-defect candidates (matching existing 120 IDs)."""
    samples = load_heldout_zip(zip_path, dataset_name)
    by_cat: dict[str, list[Any]] = defaultdict(list)
    for s in samples:
        by_cat[s.category].append(s)

    candidates: list[tuple[str, Any, list[dict[str, Any]], list[Any]]] = []
    allowed_set = set(allowed_ids) if allowed_ids else None
    for cat in sorted(by_cat.keys()):
        cat_samples = by_cat[cat]
        train_good = [s for s in cat_samples if s.split == "train" and s.label == 0]
        test_anom = [s for s in cat_samples if s.split == "test" and s.label == 1]
        if not train_good or not test_anom:
            continue
        for s in test_anom:
            sid = f"{dataset_name}::{cat}::{s.image_member}"
            if allowed_set is not None and sid not in allowed_set:
                continue
            mask_np, _ = store.read_mask_and_width(s.zip_path, s.mask_members, eval_size)
            comps = extract_connected_defect_components(mask_np, min_area_px=min_comp_area_px)
            if not comps:
                continue
            if multi_defect_only and len(comps) < 2:
                continue
            candidates.append((cat, s, comps, train_good))

    if allowed_ids:
        order_map = {sid: i for i, sid in enumerate(allowed_ids)}
        candidates.sort(key=lambda x: order_map.get(f"{dataset_name}::{x[0]}::{x[1].image_member}", 10**9))
        return candidates, by_cat

    multi_by_cat: dict[str, list[tuple[str, Any, list[dict[str, Any]], list[Any]]]] = defaultdict(list)
    single_by_cat: dict[str, list[tuple[str, Any, list[dict[str, Any]], list[Any]]]] = defaultdict(list)
    for item in candidates:
        (multi_by_cat if len(item[2]) >= 2 else single_by_cat)[item[0]].append(item)

    def _round_robin(grouped: Mapping[str, list[Any]]) -> list[Any]:
        queues = [
            sorted(grouped[c], key=lambda x: (-len(x[2]), x[1].image_member))
            for c in sorted(grouped.keys())
        ]
        out_rr: list[Any] = []
        pos = 0
        while True:
            added = False
            for q in queues:
                if pos < len(q):
                    out_rr.append(q[pos])
                    added = True
            if not added:
                break
            pos += 1
        return out_rr

    selected = _round_robin(multi_by_cat) + ([] if multi_defect_only else _round_robin(single_by_cat))
    if max_samples > 0:
        selected = selected[: int(max_samples)]
    return selected, by_cat


def _summarize_autonomous_arm(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute both all-sample N metrics and valid-box-only (`has_box=True`) PSNR/suppression metrics."""
    if not rows:
        return {"n": 0}
    n_tot = len(rows)
    valid = [r for r in rows if bool(r.get("has_box", r.get("has_prediction", False)))]
    n_valid = len(valid)
    n_zero = n_tot - n_valid

    all_supp = [float(r["target_suppression_pct"]) for r in rows]
    all_ret = [float(r["non_target_retention_pct"]) for r in rows if r.get("non_target_retention_pct") is not None]
    out: dict[str, Any] = {
        "n": n_tot,
        "has_box_count": n_valid,
        "zero_box_count": n_zero,
        "has_box_rate": round(n_valid / float(n_tot), 4),
        "mean_target_suppression_pct": round(float(np.mean(all_supp)), 4),
        "median_target_suppression_pct": round(float(np.median(all_supp)), 4),
        "mean_non_target_retention_pct": round(float(np.mean(all_ret)), 4) if all_ret else None,
        "median_non_target_retention_pct": round(float(np.median(all_ret)), 4) if all_ret else None,
    }
    if any("diagnosis_hit_iou0" in r for r in rows):
        out["diagnosis_hit_iou0_rate"] = round(
            float(np.mean([1.0 if r.get("diagnosis_hit_iou0") else 0.0 for r in rows])), 4
        )
        out["diagnosis_hit_iou50_rate"] = round(
            float(np.mean([1.0 if r.get("diagnosis_hit_iou50") else 0.0 for r in rows])), 4
        )
        out["mean_target_box_iou"] = round(float(np.mean([float(r.get("target_box_iou", 0.0)) for r in rows])), 4)
    if any("exact_pixel_area_match" in r for r in valid):
        out["exact_pixel_area_match_count"] = int(sum(1 for r in valid if r.get("exact_pixel_area_match")))
        out["strictly_disjoint_count"] = int(sum(1 for r in valid if r.get("strictly_disjoint")))

    # Valid-box-only (`has_box=True`) metrics: eliminates 100 dB 0-box padding distortion!
    if valid:
        v_supp = [float(r["target_suppression_pct"]) for r in valid]
        v_ret = [float(r["non_target_retention_pct"]) for r in valid if r.get("non_target_retention_pct") is not None]
        v_psnr = [float(r["exterior_psnr_db"]) for r in valid if r.get("exterior_psnr_db") is not None]
        out["valid_box_only"] = {
            "n_valid_box": n_valid,
            "mean_target_suppression_pct": round(float(np.mean(v_supp)), 4),
            "median_target_suppression_pct": round(float(np.median(v_supp)), 4),
            "mean_non_target_retention_pct": round(float(np.mean(v_ret)), 4) if v_ret else None,
            "median_non_target_retention_pct": round(float(np.median(v_ret)), 4) if v_ret else None,
            "mean_exterior_psnr_db": round(float(np.mean(v_psnr)), 4) if v_psnr else None,
            "median_exterior_psnr_db": round(float(np.median(v_psnr)), 4) if v_psnr else None,
        }
    else:
        out["valid_box_only"] = {"n_valid_box": 0}
    return out


@torch.no_grad()
def evaluate_autonomous_stage1_champion_and_simple(
    *,
    dataset_name: str,
    zip_path: Path,
    adapter: Any,
    ruler: Any,
    selection_mode: str = "first_pred",
    seed: int = 0,
    eval_size: int = 256,
    ruler_size: int = 518,
    target_pixels: int = 512 * 512,
    ode_steps: int = 20,
    cfg_scale: float = 3.5,
    feather_px: int = 4,
    min_comp_area_px: int = 16,
    max_samples: int = 60,
    same_weight_keep: bool = True,
    disable_thinking: bool = True,
    allowed_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run strictly GT-free Champion (`champion_auto`) + exact-pixel `champion_placebo` +
    3 non-generative same-box baselines (`telea_same_box`, `blur_same_box`, `ref_copy_same_box`).
    """
    rng = np.random.default_rng(int(seed))
    arm_rows: dict[str, list[dict[str, Any]]] = {
        "champion_auto": [],
        "champion_placebo": [],
        "telea_same_box": [],
        "blur_same_box": [],
        "ref_copy_same_box": [],
    }
    cat_ref_manifest: dict[str, dict[str, Any]] = {}
    sample_manifest: list[dict[str, Any]] = []

    with ZipImageStore() as store:
        candidates, _ = _select_stratified_candidates(
            dataset_name=dataset_name,
            zip_path=zip_path,
            store=store,
            eval_size=eval_size,
            min_comp_area_px=min_comp_area_px,
            max_samples=max_samples,
            allowed_ids=allowed_ids,
        )
        cat_state_cache: dict[str, tuple[Image.Image, Any]] = {}
        for idx, (cat, s, comps, train_good) in enumerate(candidates):
            if cat not in cat_state_cache:
                ref_idx = int(rng.integers(0, len(train_good)))
                ref_s = train_good[ref_idx]
                ref_pil = store.read_pil(ref_s.zip_path, ref_s.image_member)
                bank_n = min(4, len(train_good))
                bank_idx = rng.choice(len(train_good), size=bank_n, replace=False)
                bank_members = [train_good[int(i)].image_member for i in bank_idx]
                bank_pils = [store.read_pil(train_good[int(i)].zip_path, train_good[int(i)].image_member) for i in bank_idx]
                bank_t = torch.stack([_pil_to_unit_tensor(im, ruler_size, ruler.device) for im in bank_pils])
                cat_state_cache[cat] = (ref_pil, ruler.encode_reference_bank(bank_t))
                cat_ref_manifest[cat] = {"ref_member": ref_s.image_member, "bank_members": bank_members}

            ref_pil, cat_state = cat_state_cache[cat]
            query_pil = store.read_pil(s.zip_path, s.image_member)
            sid = f"{dataset_name}::{cat}::{s.image_member}"

            # Step 1: Strictly GT-free autonomous self-diagnosis (`B_auto = pred_boxes[0]`)
            diag_text, pred_boxes = _diagnose_query_boxes(
                adapter, ref_pil, query_pil, category=cat, disable_thinking=disable_thinking
            )
            sel = select_target_box_and_component(pred_boxes, comps, selection_mode=selection_mode)
            has_box = bool(sel["has_prediction"])
            ode_seed = int(seed + idx * 13)

            if not has_box:
                sample_manifest.append({
                    "id": sid,
                    "category": cat,
                    "image_member": s.image_member,
                    "num_gt_components": len(comps),
                    "has_box": False,
                    "target_box": None,
                    "target_box_snapped": None,
                    "target_comp_idx": None,
                    "ode_seed": ode_seed,
                })
                for ak in arm_rows:
                    arm_rows[ak].append({
                        "id": sid,
                        "category": cat,
                        "num_gt_components": len(comps),
                        "has_box": False,
                        "diagnosis_hit_iou0": False,
                        "diagnosis_hit_iou50": False,
                        "target_box_iou": 0.0,
                        "target_suppression_pct": 0.0,
                        "non_target_retention_pct": 100.0 if len(comps) >= 2 else None,
                        "exterior_psnr_db": None,
                    })
                continue

            b_auto = sel["target_box"]
            c_idx = int(sel["target_comp_idx"]) if sel["target_comp_idx"] is not None else 0
            c_target_mask = comps[c_idx]["mask"]
            other_comps = [c for ci, c in enumerate(comps) if ci != c_idx]
            other_mask = np.logical_or.reduce([c["mask"] for c in other_comps]) if other_comps else None
            other_boxes = [c["bbox_norm"] for c in other_comps]

            pla_info = find_exact_pixel_placebo_support(
                b_auto, forbidden_boxes_norm=other_boxes, grid_size=64, seed=seed + idx
            )
            sup_target = pla_info["target_mask_64"]
            sup_placebo = pla_info["placebo_mask_64"]
            b_target_snap = pla_info["target_box_snapped"]
            b_placebo = pla_info["placebo_box_norm"]

            sample_manifest.append({
                "id": sid,
                "category": cat,
                "image_member": s.image_member,
                "num_gt_components": len(comps),
                "has_box": True,
                "target_box": b_auto,
                "target_box_snapped": b_target_snap,
                "target_comp_idx": c_idx,
                "target_px_64": pla_info["target_px"],
                "placebo_box_norm": b_placebo,
                "placebo_px_64": pla_info["placebo_px"],
                "exact_pixel_area_match": pla_info["exact_pixel_area_match"],
                "ode_seed": ode_seed,
            })

            # Champion 20-step ODE on B_auto and exact-pixel-area shifted placebo
            rep_pil = adapter.sample_zero_drift_pil(
                query_img=query_pil,
                ref_imgs=[ref_pil],
                support_mask=sup_target,
                prompt=DEFAULT_PROMPT_NORM,
                num_steps=ode_steps,
                cfg_scale=cfg_scale,
                target_pixels=target_pixels,
                seed=ode_seed,
                disable_adapter_for_null=(not same_weight_keep),
                unclamped=False,
                feather_px=feather_px,
                same_weight_keep=same_weight_keep,
                null_drop_refs=same_weight_keep,
            )
            pla_pil = adapter.sample_zero_drift_pil(
                query_img=query_pil,
                ref_imgs=[ref_pil],
                support_mask=sup_placebo,
                prompt=DEFAULT_PROMPT_NORM,
                num_steps=ode_steps,
                cfg_scale=cfg_scale,
                target_pixels=target_pixels,
                seed=ode_seed,
                disable_adapter_for_null=(not same_weight_keep),
                unclamped=False,
                feather_px=feather_px,
                same_weight_keep=same_weight_keep,
                null_drop_refs=same_weight_keep,
            )

            # 3 Simple Non-Generative Local Editors on the EXACT same feathered support
            telea_pil = apply_feathered_local_editor(query_pil, ref_pil, sup_target, "telea", feather_px=feather_px)
            blur_pil = apply_feathered_local_editor(query_pil, ref_pil, sup_target, "blur", feather_px=feather_px)
            ref_copy_pil = apply_feathered_local_editor(query_pil, ref_pil, sup_target, "ref_copy", feather_px=feather_px)

            orig_t = _pil_to_unit_tensor(query_pil, ruler_size, ruler.device).unsqueeze(0)
            m_orig_cache: np.ndarray | None = None
            for ak, ed_pil, ed_box in (
                ("champion_auto", rep_pil, b_target_snap),
                ("champion_placebo", pla_pil, b_placebo),
                ("telea_same_box", telea_pil, b_target_snap),
                ("blur_same_box", blur_pil, b_target_snap),
                ("ref_copy_same_box", ref_copy_pil, b_target_snap),
            ):
                ed_t = _pil_to_unit_tensor(ed_pil, ruler_size, ruler.device).unsqueeze(0)
                sc = score_single_edit_with_frozen_ruler(
                    orig_01=orig_t,
                    edited_01=ed_t,
                    ruler=ruler,
                    cat_state=cat_state,
                    target_mask_hw=c_target_mask,
                    other_mask_hw=other_mask,
                    edit_box_norm=ed_box,
                    amap_orig_cache=m_orig_cache,
                )
                if m_orig_cache is None:
                    m_orig_cache = sc["_m_orig"]
                sc.pop("_m_orig", None)
                row: dict[str, Any] = {
                    "id": sid,
                    "category": cat,
                    "num_gt_components": len(comps),
                    "has_box": True,
                    **sc,
                }
                if ak == "champion_auto":
                    row.update({
                        "diagnosis_hit_iou0": sel["diagnosis_hit_iou0"],
                        "diagnosis_hit_iou50": sel["diagnosis_hit_iou50"],
                        "target_box_iou": sel["target_box_iou"],
                        "target_box": b_auto,
                        "target_box_snapped": b_target_snap,
                        "target_px_64": pla_info["target_px"],
                        "diag_excerpt": diag_text[:200],
                    })
                elif ak == "champion_placebo":
                    row.update({
                        "placebo_box_norm": b_placebo,
                        "placebo_px_64": pla_info["placebo_px"],
                        "target_px_64": pla_info["target_px"],
                        "exact_pixel_area_match": pla_info["exact_pixel_area_match"],
                        "strictly_disjoint": pla_info["strictly_disjoint"],
                    })
                arm_rows[ak].append(row)

            if (idx + 1) % 10 == 0 or (idx + 1) == len(candidates):
                r_c = arm_rows["champion_auto"][-1]
                r_p = arm_rows["champion_placebo"][-1]
                r_t = arm_rows["telea_same_box"][-1]
                print(
                    f"[auto_s1:{dataset_name}] {idx + 1}/{len(candidates)} cat={cat} "
                    f"iou={r_c['target_box_iou']:.2f} champ={r_c['target_suppression_pct']:+.1f}% "
                    f"pla={r_p['target_suppression_pct']:+.1f}% telea={r_t['target_suppression_pct']:+.1f}%",
                    flush=True,
                )

    return {
        "dataset": dataset_name,
        "selection_mode": selection_mode,
        "cat_ref_manifest": cat_ref_manifest,
        "sample_manifest": sample_manifest,
        "arms": arm_rows,
    }


@torch.no_grad()
def evaluate_autonomous_stage2_model_arms(
    *,
    dataset_name: str,
    zip_path: Path,
    adapter: Any,
    ruler: Any,
    stage1_payload: Mapping[str, Any],
    arm_prefix: str,
    selection_mode: str = "first_pred",
    eval_size: int = 256,
    ruler_size: int = 518,
    target_pixels: int = 512 * 512,
    ode_steps: int = 20,
    cfg_scale: float = 3.5,
    feather_px: int = 4,
    min_comp_area_px: int = 16,
    same_weight_keep: bool = True,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    """Run `{arm_prefix}_auto` (own GT-free `pred_boxes[0]`) AND `{arm_prefix}_same_box`
    (Champion's exact `B_auto` + `target_mask_64` + seed) on the exact same 60 samples & DINOv2 bank!
    """
    cat_ref_manifest = stage1_payload["cat_ref_manifest"]
    sample_manifest = stage1_payload["sample_manifest"]
    ordered_ids = [m["id"] for m in sample_manifest]
    man_by_id = {m["id"]: m for m in sample_manifest}

    auto_key = f"{arm_prefix}_auto"
    same_key = f"{arm_prefix}_same_box"
    arm_rows: dict[str, list[dict[str, Any]]] = {auto_key: [], same_key: []}

    with ZipImageStore() as store:
        candidates, _ = _select_stratified_candidates(
            dataset_name=dataset_name,
            zip_path=zip_path,
            store=store,
            eval_size=eval_size,
            min_comp_area_px=min_comp_area_px,
            allowed_ids=ordered_ids,
        )
        cat_state_cache: dict[str, tuple[Image.Image, Any]] = {}
        for idx, (cat, s, comps, _) in enumerate(candidates):
            if cat not in cat_state_cache:
                ref_m = cat_ref_manifest[cat]["ref_member"]
                bank_ms = cat_ref_manifest[cat]["bank_members"]
                ref_pil = store.read_pil(s.zip_path, ref_m)
                bank_pils = [store.read_pil(s.zip_path, bm) for bm in bank_ms]
                bank_t = torch.stack([_pil_to_unit_tensor(im, ruler_size, ruler.device) for im in bank_pils])
                cat_state_cache[cat] = (ref_pil, ruler.encode_reference_bank(bank_t))

            ref_pil, cat_state = cat_state_cache[cat]
            query_pil = store.read_pil(s.zip_path, s.image_member)
            sid = f"{dataset_name}::{cat}::{s.image_member}"
            sman = man_by_id[sid]
            ode_seed = int(sman["ode_seed"])
            orig_t = _pil_to_unit_tensor(query_pil, ruler_size, ruler.device).unsqueeze(0)
            m_orig_cache: np.ndarray | None = None

            # --- Arm A: `{arm_prefix}_auto` (model's own GT-free `pred_boxes[0]`) ---
            diag_text, pred_boxes = _diagnose_query_boxes(
                adapter, ref_pil, query_pil, category=cat, disable_thinking=disable_thinking
            )
            sel = select_target_box_and_component(pred_boxes, comps, selection_mode=selection_mode)
            if not sel["has_prediction"]:
                arm_rows[auto_key].append({
                    "id": sid,
                    "category": cat,
                    "num_gt_components": len(comps),
                    "has_box": False,
                    "diagnosis_hit_iou0": False,
                    "diagnosis_hit_iou50": False,
                    "target_box_iou": 0.0,
                    "target_suppression_pct": 0.0,
                    "non_target_retention_pct": 100.0 if len(comps) >= 2 else None,
                    "exterior_psnr_db": None,
                })
            else:
                b_own = sel["target_box"]
                c_idx = int(sel["target_comp_idx"]) if sel["target_comp_idx"] is not None else 0
                c_target_mask = comps[c_idx]["mask"]
                other_comps = [c for ci, c in enumerate(comps) if ci != c_idx]
                other_mask = np.logical_or.reduce([c["mask"] for c in other_comps]) if other_comps else None
                sup_own = box_norm_to_support_mask(b_own, 64, 64)
                rep_own = adapter.sample_zero_drift_pil(
                    query_img=query_pil,
                    ref_imgs=[ref_pil],
                    support_mask=sup_own,
                    prompt=DEFAULT_PROMPT_NORM,
                    num_steps=ode_steps,
                    cfg_scale=cfg_scale,
                    target_pixels=target_pixels,
                    seed=ode_seed,
                    disable_adapter_for_null=(not same_weight_keep),
                    unclamped=False,
                    feather_px=feather_px,
                    same_weight_keep=same_weight_keep,
                    null_drop_refs=same_weight_keep,
                )
                sc_own = score_single_edit_with_frozen_ruler(
                    orig_01=orig_t,
                    edited_01=_pil_to_unit_tensor(rep_own, ruler_size, ruler.device).unsqueeze(0),
                    ruler=ruler,
                    cat_state=cat_state,
                    target_mask_hw=c_target_mask,
                    other_mask_hw=other_mask,
                    edit_box_norm=b_own,
                    amap_orig_cache=m_orig_cache,
                )
                m_orig_cache = sc_own.pop("_m_orig", None)
                arm_rows[auto_key].append({
                    "id": sid,
                    "category": cat,
                    "num_gt_components": len(comps),
                    "has_box": True,
                    "diagnosis_hit_iou0": sel["diagnosis_hit_iou0"],
                    "diagnosis_hit_iou50": sel["diagnosis_hit_iou50"],
                    "target_box_iou": sel["target_box_iou"],
                    "target_box": b_own,
                    "diag_excerpt": diag_text[:200],
                    **sc_own,
                })

            # --- Arm B: `{arm_prefix}_same_box` (EXACT Champion `B_auto` + 64x64 support + seed!) ---
            if not sman["has_box"]:
                arm_rows[same_key].append({
                    "id": sid,
                    "category": cat,
                    "num_gt_components": len(comps),
                    "has_box": False,
                    "target_suppression_pct": 0.0,
                    "non_target_retention_pct": 100.0 if len(comps) >= 2 else None,
                    "exterior_psnr_db": None,
                })
            else:
                b_ch_snap = sman["target_box_snapped"]
                c_idx_ch = int(sman["target_comp_idx"])
                c_tgt_ch = comps[c_idx_ch]["mask"]
                oth_ch = [c for ci, c in enumerate(comps) if ci != c_idx_ch]
                oth_mask_ch = np.logical_or.reduce([c["mask"] for c in oth_ch]) if oth_ch else None
                sup_ch = box_norm_to_support_mask(b_ch_snap, 64, 64)
                rep_same = adapter.sample_zero_drift_pil(
                    query_img=query_pil,
                    ref_imgs=[ref_pil],
                    support_mask=sup_ch,
                    prompt=DEFAULT_PROMPT_NORM,
                    num_steps=ode_steps,
                    cfg_scale=cfg_scale,
                    target_pixels=target_pixels,
                    seed=ode_seed,
                    disable_adapter_for_null=(not same_weight_keep),
                    unclamped=False,
                    feather_px=feather_px,
                    same_weight_keep=same_weight_keep,
                    null_drop_refs=same_weight_keep,
                )
                sc_same = score_single_edit_with_frozen_ruler(
                    orig_01=orig_t,
                    edited_01=_pil_to_unit_tensor(rep_same, ruler_size, ruler.device).unsqueeze(0),
                    ruler=ruler,
                    cat_state=cat_state,
                    target_mask_hw=c_tgt_ch,
                    other_mask_hw=oth_mask_ch,
                    edit_box_norm=b_ch_snap,
                    amap_orig_cache=m_orig_cache,
                )
                sc_same.pop("_m_orig", None)
                arm_rows[same_key].append({
                    "id": sid,
                    "category": cat,
                    "num_gt_components": len(comps),
                    "has_box": True,
                    "target_box_snapped": b_ch_snap,
                    **sc_same,
                })

            if (idx + 1) % 15 == 0 or (idx + 1) == len(candidates):
                print(
                    f"[auto_s2:{arm_prefix}:{dataset_name}] {idx + 1}/{len(candidates)} cat={cat} "
                    f"auto={arm_rows[auto_key][-1]['target_suppression_pct']:+.1f}% "
                    f"same_box={arm_rows[same_key][-1]['target_suppression_pct']:+.1f}%",
                    flush=True,
                )

    return {"dataset": dataset_name, "arm_prefix": arm_prefix, "arms": arm_rows}


def merge_autonomous_suite_results(
    stage1_file: Path,
    extra_files: Sequence[Path],
) -> dict[str, Any]:
    """Merge Stage-1 (champion + placebo + telea/blur/ref_copy) + Stage-2 (stage1/base auto & same_box)
    into the final ICML autonomous closed-loop attribution JSON with ALL exact full-precision paired tests.
    """
    s1 = json.loads(Path(stage1_file).read_text(encoding="utf-8"))
    ds_name = str(s1["dataset"])
    all_arms: dict[str, list[dict[str, Any]]] = {k: list(v) for k, v in s1["arms"].items()}
    checkpoints: dict[str, Any] = {"champion": s1.get("checkpoint")}

    for ef in extra_files:
        ed = json.loads(Path(ef).read_text(encoding="utf-8"))
        if str(ed.get("dataset")) != ds_name:
            raise ValueError(f"Dataset mismatch: {stage1_file} ({ds_name}) vs {ef} ({ed.get('dataset')})")
        checkpoints[str(ed.get("arm_prefix") or ef.stem)] = ed.get("checkpoint")
        for k, rows in (ed.get("arms") or {}).items():
            all_arms[k] = list(rows)

    arm_summaries = {k: _summarize_autonomous_arm(rows) for k, rows in all_arms.items()}

    # Build aligned per-ID paired comparisons (all N=60 AND champion_valid_box subset)
    champ_rows = all_arms["champion_auto"]
    champ_ids = [r["id"] for r in champ_rows]
    valid_ids = [r["id"] for r in champ_rows if r.get("has_box")]
    row_maps = {ak: {r["id"]: r for r in rows} for ak, rows in all_arms.items()}

    pair_targets = [
        "champion_placebo",
        "telea_same_box",
        "blur_same_box",
        "ref_copy_same_box",
        "base_same_box",
        "stage1_same_box",
        "base_auto",
        "stage1_auto",
    ]
    paired_all: dict[str, Any] = {}
    paired_valid: dict[str, Any] = {}
    for other in pair_targets:
        if other not in row_maps:
            continue
        for bucket, id_list in ((paired_all, champ_ids), (paired_valid, valid_ids)):
            a_sup = [float(row_maps["champion_auto"][sid]["target_suppression_pct"]) for sid in id_list]
            b_sup = [float(row_maps[other][sid]["target_suppression_pct"]) for sid in id_list]
            ret_ids = [
                sid
                for sid in id_list
                if row_maps["champion_auto"][sid].get("non_target_retention_pct") is not None
                and row_maps[other][sid].get("non_target_retention_pct") is not None
            ]
            a_ret = [float(row_maps["champion_auto"][sid]["non_target_retention_pct"]) for sid in ret_ids]
            b_ret = [float(row_maps[other][sid]["non_target_retention_pct"]) for sid in ret_ids]
            bucket[f"champion_auto_minus_{other}"] = {
                "target_suppression_pct": compute_paired_stats_exact(a_sup, b_sup),
                "non_target_retention_pct": compute_paired_stats_exact(a_ret, b_ret) if ret_ids else None,
            }

    return {
        "schema_version": "icml_autonomous_closed_loop_v2",
        "dataset": ds_name,
        "selection_mode": s1.get("selection_mode", "first_pred"),
        "num_samples": len(champ_ids),
        "sample_ids": champ_ids,
        "checkpoints": checkpoints,
        "arm_summaries": arm_summaries,
        "paired_comparisons_all_samples": paired_all,
        "paired_comparisons_champion_valid_box": paired_valid,
        "per_arm_rows": all_arms,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--allow-heldout-final", action="store_true", help="Explicit authorization for final locked-checkpoint held-out eval")
    p.add_argument("--datasets", nargs="+", default=["mvtec_ad", "visa"], choices=["mvtec_ad", "visa"])
    p.add_argument("--mvtec-zip", type=Path, default=DEFAULT_MVTEC_ZIP)
    p.add_argument("--visa-zip", type=Path, default=DEFAULT_VISA_ZIP)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--sensenova-repo", type=Path, default=DEFAULT_SENSENOVA_REPO)
    p.add_argument("--dinov2-path", type=Path, default=DEFAULT_DINOV2_PATH)
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--peft-adapter", type=Path, default=None)
    p.add_argument("--merge-peft", action="store_true")
    p.add_argument("--same-weight-keep", action="store_true", default=True)
    p.add_argument("--allow-untrained-base", action="store_true")
    p.add_argument("--compare-base", action="store_true", help="Also run untrained Base SenseNova-U1.5 for side-by-side comparison")
    p.add_argument("--selection-mode", choices=("first_pred", "oracle_max_iou"), default="first_pred")
    p.add_argument(
        "--autonomous-stage",
        choices=("legacy", "champion_plus_simple", "model_auto_and_same_box", "merge_autonomous"),
        default="legacy",
        help="Run the full 8-arm GT-free autonomous closed-loop & attribution suite in parallel GPU stages",
    )
    p.add_argument("--champion-stage-json", type=Path, default=None, help="Stage-1 JSON (for model_auto_and_same_box or merge_autonomous)")
    p.add_argument("--arm-prefix", type=str, default="base", help="Arm prefix for model_auto_and_same_box (e.g. stage1 or base)")
    p.add_argument("--merge-extra-jsons", nargs="+", type=Path, default=None, help="Stage-2 JSONs to merge with --champion-stage-json")
    p.add_argument("--reference-ids-json", type=Path, default=None, help="Optional legacy closed_loop_*.json to pin exact 60 sample IDs")
    p.add_argument("--multi-defect-only", action="store_true")
    p.add_argument("--max-samples", type=int, default=60)
    p.add_argument("--ode-steps", type=int, default=20)
    p.add_argument("--cfg-scale", type=float, default=3.5)
    p.add_argument("--feather-px", type=int, default=4)
    p.add_argument("--eval-size", type=int, default=256)
    p.add_argument("--ruler-size", type=int, default=518)
    p.add_argument("--target-pixels", type=int, default=512 * 512)
    p.add_argument("--disable-thinking", action="store_true", default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-vis-dir", type=Path, default=None, help="Optional dir to save multi-defect local self-repair 5-panel PNGs")
    p.add_argument("--save-vis-count", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.autonomous_stage == "merge_autonomous":
        if args.champion_stage_json is None or not args.merge_extra_jsons:
            raise SystemExit("--champion-stage-json and --merge-extra-jsons are required for merge_autonomous")
        payload = merge_autonomous_suite_results(args.champion_stage_json, args.merge_extra_jsons)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_name(f".{args.out.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, args.out)
        print(f"[eval_self_diagnosis_repair_closed_loop] Merged autonomous suite -> {args.out}", flush=True)
        return 0

    assert_heldout_final_allowed(bool(args.allow_heldout_final))

    from iadu.fixpoint.radio_comparator import FrozenGeometricRuler
    from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    t0 = time.time()
    ruler = FrozenGeometricRuler("dinov2", args.dinov2_path, device=device, dtype=dtype)
    zip_map = {"mvtec_ad": args.mvtec_zip, "visa": args.visa_zip}

    if args.autonomous_stage in ("champion_plus_simple", "model_auto_and_same_box"):
        ds_name = args.datasets[0]
        allow_base = bool(args.allow_untrained_base) or (args.peft_adapter is None and args.ckpt_dir is None)
        adapter = SenseNovaFixpointAdapter(
            model_dir=args.model_dir,
            sensenova_repo=args.sensenova_repo,
            device=device,
            dtype=dtype,
        )
        _, load_meta = load_peft_or_s1_checkpoint(
            adapter=adapter,
            ckpt_dir=None if allow_base else args.ckpt_dir,
            device=device,
            peft_adapter=None if allow_base else args.peft_adapter,
            merge_peft=False if allow_base else bool(args.merge_peft),
            allow_untrained_base=allow_base,
        )
        load_meta = dict(load_meta)
        load_meta["adapter_sha256"] = None if allow_base else compute_adapter_sha256(args.peft_adapter or args.ckpt_dir)

        if args.autonomous_stage == "champion_plus_simple":
            allowed_ids = None
            if args.reference_ids_json is not None and args.reference_ids_json.is_file():
                ref_d = json.loads(args.reference_ids_json.read_text(encoding="utf-8"))
                ref_rows = ref_d["uniflow_iad"]["datasets"][ds_name]["per_sample_rows"]
                allowed_ids = [r["id"] for r in ref_rows]
            payload = evaluate_autonomous_stage1_champion_and_simple(
                dataset_name=ds_name,
                zip_path=zip_map[ds_name],
                adapter=adapter,
                ruler=ruler,
                selection_mode=args.selection_mode,
                seed=args.seed,
                eval_size=args.eval_size,
                ruler_size=args.ruler_size,
                target_pixels=args.target_pixels,
                ode_steps=args.ode_steps,
                cfg_scale=args.cfg_scale,
                feather_px=args.feather_px,
                max_samples=args.max_samples,
                same_weight_keep=bool(args.same_weight_keep),
                disable_thinking=bool(args.disable_thinking),
                allowed_ids=allowed_ids,
            )
        else:
            if args.champion_stage_json is None:
                raise SystemExit("--champion-stage-json is required for model_auto_and_same_box")
            s1_data = json.loads(args.champion_stage_json.read_text(encoding="utf-8"))
            payload = evaluate_autonomous_stage2_model_arms(
                dataset_name=ds_name,
                zip_path=zip_map[ds_name],
                adapter=adapter,
                ruler=ruler,
                stage1_payload=s1_data,
                arm_prefix=args.arm_prefix,
                selection_mode=args.selection_mode,
                eval_size=args.eval_size,
                ruler_size=args.ruler_size,
                target_pixels=args.target_pixels,
                ode_steps=args.ode_steps,
                cfg_scale=args.cfg_scale,
                feather_px=args.feather_px,
                same_weight_keep=bool(args.same_weight_keep),
                disable_thinking=bool(args.disable_thinking),
            )
        payload["checkpoint"] = load_meta
        payload["elapsed_sec"] = round(time.time() - t0, 2)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_name(f".{args.out.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, args.out)
        print(f"[eval_self_diagnosis_repair_closed_loop] Saved ({args.autonomous_stage}) -> {args.out} ({payload['elapsed_sec']}s)", flush=True)
        return 0

    def _run_arm(allow_base: bool) -> dict[str, Any]:
        adapter = SenseNovaFixpointAdapter(
            model_dir=args.model_dir,
            sensenova_repo=args.sensenova_repo,
            device=device,
            dtype=dtype,
        )
        _, load_meta = load_peft_or_s1_checkpoint(
            adapter=adapter,
            ckpt_dir=None if allow_base else args.ckpt_dir,
            device=device,
            peft_adapter=None if allow_base else args.peft_adapter,
            merge_peft=False if allow_base else bool(args.merge_peft),
            allow_untrained_base=allow_base,
        )
        ds_res = {
            ds: evaluate_closed_loop_dataset(
                dataset_name=ds,
                zip_path=zip_map[ds],
                adapter=adapter,
                ruler=ruler,
                seed=args.seed,
                eval_size=args.eval_size,
                ruler_size=args.ruler_size,
                target_pixels=args.target_pixels,
                ode_steps=args.ode_steps,
                cfg_scale=args.cfg_scale,
                feather_px=args.feather_px,
                multi_defect_only=bool(args.multi_defect_only),
                max_samples=args.max_samples,
                same_weight_keep=bool(args.same_weight_keep),
                disable_thinking=bool(args.disable_thinking),
                save_vis_dir=(None if allow_base else args.save_vis_dir),
                save_vis_count=int(args.save_vis_count),
            )
            for ds in args.datasets
        }
        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"checkpoint": load_meta, "datasets": ds_res}

    payload: dict[str, Any] = {
        "schema_version": "icml_self_diag_repair_closed_loop_v1",
        "uniflow_iad": _run_arm(allow_base=False),
    }
    if args.compare_base:
        payload["base_sensenova"] = _run_arm(allow_base=True)
    payload["elapsed_sec"] = round(time.time() - t0, 2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f".{args.out.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, args.out)
    print(f"[eval_self_diagnosis_repair_closed_loop] Saved -> {args.out} ({payload['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
