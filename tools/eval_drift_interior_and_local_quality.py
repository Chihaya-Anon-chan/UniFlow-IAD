#!/usr/bin/env python3
"""Shared-KV Unclamped ODE Interior Drift Audit (130 imgs) + 120-Img Local Seam & Perceptual Quality.

Two paired audit tracks persisted to `rebuttal_hardening/drift_and_quality/`:

  Part A — Shared-KV 130-Image Unclamped ODE Interior Drift Audit (MVTec U-13):
    * Reuses exact 13 cats x (5 synth + 5 repair) = 130 samples, masks, refs, prompts, and
      seeds from `tools/eval_functional_non_interference.py`.
    * Runs Stage-1 (`armB_s300`) and Stage-2 (`champion`, SHA-256 `0a2b20e3...f26aad`) with
      unclamped 20-step ODE (`--merge-peft`, `same_weight_keep=True`) across 8 GPUs and
      persists all 130 512x512 pairs to `ode_130_imgs/`.
    * Computes per-image: `full_psnr`, `outside_psnr`, `inside_psnr`, `inside_l1`,
      `inside_ssim` (tight bbox+16px ROI SSIM + masked interior SSIM), `roi_lpips_alex`,
      `roi_lpips_vgg`, `full_lpips_alex`, `full_lpips_vgg`, and `dinov2_roi_patch_cosine`
      (plus inside/outside DINOv2-L patch cosine).
    * Highlights `tile::synth_02`, Worst-5 PSNR, and Worst-5 Interior-L1 samples, rendering a
      high-resolution diagnostic panel `worst_drift_diagnostic.png`
      (`[Input | Mask | Stage-1 | Stage-2 | 5x|S2-S1|]`).

  Part B — 120-Image Repair 8-Arm Persistent Generation + Objective Local Continuity Metrics:
    * Reuses exact Pass A/B box-locked 120-image (60 MVTec-AD + 60 VisA) generation from
      `tools/eval_p0_repair_hardening.py` across ALL 8 arms:
      `champion_auto`, `champion_placebo`, `uniflow_on_base_box`, `base_auto`,
      `base_same_box`, `ref_copy_same_box`, `telea_same_box`, `blur_same_box`.
    * Persists all 512x512 PNGs to `repair_120_imgs/{dataset}/{idx:03d}/`.
    * Computes 100% objective local visual / seam continuity metrics with paired 4000-bootstrap
      95% CIs and full-precision two-sided Wilcoxon p-values:
        1. Seam Gradient Discontinuity (`seam_grad_ratio`, `seam_grad_ratio_outer`,
           `delta_seam_grad`, `abs_log_seam_ratio_outer`): normal Sobel gradient in +/-3px
           edit-box boundary band vs +/-4..10px adjacent/outer rings.
        2. ROI LPIPS (VGG & Alex, vs original query AND vs outer-ring-aligned same-category
           normal reference) + Exterior PSNR & Exterior LPIPS.
        3. Edit-Interior High-Frequency Texture Preservation (`lap_var_ratio`,
           `abs_log_lap_var_ratio`, `tenengrad_ratio`): Laplacian variance inside edit box vs
           surrounding untouched outer ring.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from iadu.fixpoint.fast_cgf import DEFAULT_PROMPT_NORM  # noqa: E402
from iadu.fixpoint.radio_comparator import FrozenGeometricRuler  # noqa: E402
from iadu.fixpoint.train_s2_ddp import DEFAULT_INJECT_PROMPT_TPL  # noqa: E402
from tools.eval_functional_non_interference import (  # noqa: E402
    DEFAULT_S1_ADAPTER,
    DEFAULT_S2_ADAPTER,
    MVTEC_U13_CATEGORIES,
    _build_merged_adapter,
    _extract_defect_label_from_member,
    _select_evenly_spaced,
    evaluate_repair_quality,
    resolve_adapter_safetensors,
    sha256_file,
)
from tools.eval_generation_suite import (  # noqa: E402
    _mse_to_psnr,
    compute_masked_ssim,
    evaluate_g1_mask_fidelity,
)
from tools.eval_heldout_suite import (  # noqa: E402
    ZipImageStore,
    _pil_to_unit_tensor,
    assert_heldout_final_allowed,
    load_heldout_zip,
    load_peft_or_s1_checkpoint,
    sample_nested_references,
)
from tools.eval_p0_repair_hardening import (  # noqa: E402
    DEFAULT_CHAMPION_ADAPTER,
    DEFAULT_CLOSED_LOOP_DIR,
    _load_locked_boxes_by_id,
    precompute_cat_ref_manifest,
    snap_box_to_grid,
)
from tools.eval_self_diagnosis_repair_closed_loop import (  # noqa: E402
    _select_stratified_candidates,
    apply_feathered_local_editor,
    box_norm_to_support_mask,
    compute_adapter_sha256,
    compute_paired_stats_exact,
    find_exact_pixel_placebo_support,
    select_target_box_and_component,
)
from tools.eval_signed_direction_ablation import (  # noqa: E402
    DEFAULT_DINOV2_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_MVTEC_ZIP,
    DEFAULT_SENSENOVA_REPO,
    DEFAULT_VISA_ZIP,
)

# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

_DATA_ROOT = Path("data")
DEFAULT_MMAD_DIR = _DATA_ROOT / "datasets" / "MMAD"
DEFAULT_TORCHVISION_DIR = _DATA_ROOT / "models" / "torchvision"
DEFAULT_WORK_ROOT = (
    _DATA_ROOT
    / "work"
    / "final_paper_results"
    / "uniflow_iad_v3_champion"
    / "rebuttal_hardening"
    / "drift_and_quality"
)

EXPECTED_S1_SHA256 = "0ff56663a18d899b6f3f478077cc25f7dbff58726b73cba7a276cc32c02957f2"
EXPECTED_CHAMPION_SHA256 = "0a2b20e3001bd16138d5da7deb52de765341c9f4dc939339c74702de62f26aad"

ALL_8_REPAIR_ARMS: tuple[str, ...] = (
    "champion_auto",
    "champion_placebo",
    "uniflow_on_base_box",
    "base_auto",
    "base_same_box",
    "ref_copy_same_box",
    "telea_same_box",
    "blur_same_box",
)

PART_B_METRICS: tuple[str, ...] = (
    "seam_grad_normal",
    "seam_grad_ratio",
    "seam_grad_ratio_outer",
    "delta_seam_grad",
    "delta_seam_grad_ratio",
    "abs_log_seam_ratio_outer",
    "roi_lpips_vgg_vs_query",
    "roi_lpips_alex_vs_query",
    "roi_lpips_vgg_vs_aligned_ref",
    "roi_lpips_alex_vs_aligned_ref",
    "roi_lpips_vgg_vs_raw_ref",
    "roi_lpips_alex_vs_raw_ref",
    "aligned_ref_outer_psnr_db",
    "exterior_psnr_db",
    "exterior_lpips_vgg",
    "exterior_lpips_alex",
    "lap_var_ratio",
    "abs_log_lap_var_ratio",
    "tenengrad_ratio",
)

PART_B_PAIRED_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("champion_auto", "ref_copy_same_box"),
    ("champion_auto", "telea_same_box"),
    ("champion_auto", "blur_same_box"),
    ("champion_auto", "base_same_box"),
    ("champion_auto", "champion_placebo"),
    ("champion_auto", "base_auto"),
    ("champion_auto", "uniflow_on_base_box"),
    ("uniflow_on_base_box", "base_auto"),
    ("base_same_box", "base_auto"),
    ("ref_copy_same_box", "telea_same_box"),
    ("telea_same_box", "blur_same_box"),
)


# ---------------------------------------------------------------------------
# Atomic IO Helpers
# ---------------------------------------------------------------------------


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_save_png(im: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}.png")
    im.save(tmp, format="PNG")
    os.replace(tmp, path)


def atomic_save_512_rgb(im: Image.Image, path: Path) -> None:
    resized = im.convert("RGB")
    if resized.size != (512, 512):
        resized = resized.resize((512, 512), Image.Resampling.BICUBIC)
    atomic_save_png(resized, path)


def atomic_save_npy(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def is_valid_png(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# LPIPS Offline Loader & Image Tensor Utilities
# ---------------------------------------------------------------------------


class OfflineLPIPSBundle:
    """Offline Alex + VGG LPIPS evaluator using pre-cached `TORCH_HOME` weights."""

    def __init__(self, torchvision_dir: Path, device: str = "cuda") -> None:
        os.environ["TORCH_HOME"] = str(torchvision_dir)
        import lpips

        self.device = str(device)
        self.alex = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()
        self.vgg = lpips.LPIPS(net="vgg", verbose=False).to(self.device).eval()
        for p in self.alex.parameters():
            p.requires_grad_(False)
        for p in self.vgg.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _np01_to_lpips_tensor(arr01: np.ndarray, device: str) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr01, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0)
        return (t * 2.0 - 1.0).to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def score_pair(self, arr_a01: np.ndarray, arr_b01: np.ndarray) -> tuple[float, float]:
        """Return `(lpips_alex, lpips_vgg)` for two `[H, W, 3]` float32 arrays in `[0, 1]`."""
        ta = self._np01_to_lpips_tensor(arr_a01, self.device)
        tb = self._np01_to_lpips_tensor(arr_b01, self.device)
        # Ensure min spatial dim >= 64 for AlexNet pooling stack
        h, w = ta.shape[-2], ta.shape[-1]
        if h < 64 or w < 64:
            nh, nw = max(64, h), max(64, w)
            ta = F.interpolate(ta, size=(nh, nw), mode="bilinear", align_corners=False)
            tb = F.interpolate(tb, size=(nh, nw), mode="bilinear", align_corners=False)
        val_alex = float(self.alex(ta, tb).item())
        val_vgg = float(self.vgg(ta, tb).item())
        return val_alex, val_vgg


def compute_padded_bbox(
    mask_bool: np.ndarray,
    pad: int = 16,
    min_side: int = 16,
) -> tuple[int, int, int, int]:
    """Compute tight bbox of `mask_bool` padded by `pad` pixels on all sides, clamped to `[0, W/H]`."""
    h, w = mask_bool.shape
    ys, xs = np.nonzero(mask_bool)
    if ys.size == 0:
        cx, cy = w // 2, h // 2
        half = max(min_side // 2, pad)
        return max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half)
    x1 = max(0, int(xs.min()) - int(pad))
    y1 = max(0, int(ys.min()) - int(pad))
    x2 = min(w, int(xs.max()) + 1 + int(pad))
    y2 = min(h, int(ys.max()) + 1 + int(pad))

    if (x2 - x1) < min_side:
        need = min_side - (x2 - x1)
        x1 = max(0, x1 - need // 2)
        x2 = min(w, x1 + min_side)
        x1 = max(0, x2 - min_side)
    if (y2 - y1) < min_side:
        need = min_side - (y2 - y1)
        y1 = max(0, y1 - need // 2)
        y2 = min(h, y1 + min_side)
        y1 = max(0, y2 - min_side)
    return int(x1), int(y1), int(x2), int(y2)


def box_norm_to_pixel_xyxy(box_norm: Sequence[float], size: int = 512) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in box_norm]
    px1 = max(0, min(size - 1, int(round(x1 * size))))
    py1 = max(0, min(size - 1, int(round(y1 * size))))
    px2 = max(px1 + 1, min(size, int(round(x2 * size))))
    py2 = max(py1 + 1, min(size, int(round(y2 * size))))
    return px1, py1, px2, py2


# ---------------------------------------------------------------------------
# Part A Pure Metric Computation (Interior Drift + LPIPS + DINOv2-L ROI Cosine)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_dinov2_patch_cosines(
    img_s1: Image.Image,
    img_s2: Image.Image,
    mask_512: np.ndarray,
    roi_xyxy: tuple[int, int, int, int],
    ruler: FrozenGeometricRuler,
    *,
    ruler_size: int = 518,
) -> dict[str, float]:
    """Compute multi-layer DINOv2-L patch cosine similarity inside mask, inside ROI, outside mask, and full."""
    dev = getattr(ruler, "device", "cpu")
    t1 = _pil_to_unit_tensor(img_s1, ruler_size, dev).unsqueeze(0)
    t2 = _pil_to_unit_tensor(img_s2, ruler_size, dev).unsqueeze(0)
    g1_list = ruler.extract_patch_grid(t1)  # list of [1, D, Hp, Wp] L2-normalized
    g2_list = ruler.extract_patch_grid(t2)

    # Average cosine map across selected layers (6, 12, 18, 24)
    cos_maps = [(g1 * g2).sum(dim=1)[0].float() for g1, g2 in zip(g1_list, g2_list)]
    cos_map = torch.stack(cos_maps, dim=0).mean(dim=0)  # [Hp, Wp]
    hp, wp = int(cos_map.shape[0]), int(cos_map.shape[1])

    m_t = torch.from_numpy(mask_512.astype(np.float32))[None, None]
    m_patch_f = F.interpolate(m_t, size=(hp, wp), mode="area")[0, 0]
    m_patch = (m_patch_f > 0.0).to(cos_map.device)
    if not bool(m_patch.any()):
        # Fallback to single patch with maximum mask coverage
        flat_idx = int(torch.argmax(m_patch_f).item())
        m_patch = torch.zeros((hp, wp), dtype=torch.bool, device=cos_map.device)
        m_patch.view(-1)[flat_idx] = True

    roi_mask = np.zeros_like(mask_512, dtype=np.float32)
    rx1, ry1, rx2, ry2 = roi_xyxy
    roi_mask[ry1:ry2, rx1:rx2] = 1.0
    r_patch_f = F.interpolate(torch.from_numpy(roi_mask)[None, None], size=(hp, wp), mode="area")[0, 0]
    r_patch = (r_patch_f > 0.0).to(cos_map.device)
    if not bool(r_patch.any()):
        r_patch = m_patch

    out_patch = ~m_patch
    return {
        "dinov2_roi_patch_cosine": round(float(cos_map[r_patch].mean().item()), 6),
        "dinov2_inside_patch_cosine": round(float(cos_map[m_patch].mean().item()), 6),
        "dinov2_outside_patch_cosine": (
            round(float(cos_map[out_patch].mean().item()), 6) if bool(out_patch.any()) else float("nan")
        ),
        "dinov2_full_patch_cosine": round(float(cos_map.mean().item()), 6),
    }


def compute_part_a_sample_drift(
    img_s1: Image.Image,
    img_s2: Image.Image,
    mask_512: np.ndarray,
    lpips_bundle: OfflineLPIPSBundle,
    ruler: FrozenGeometricRuler,
    *,
    eval_size: int = 512,
    roi_pad: int = 16,
    ruler_size: int = 518,
) -> dict[str, Any]:
    """Full interior + exterior + perceptual + DINOv2-L drift audit between Stage-1 and Stage-2 512^2 PNGs."""
    a = np.asarray(img_s1.convert("RGB").resize((eval_size, eval_size), Image.LANCZOS), dtype=np.float32) / 255.0
    b = np.asarray(img_s2.convert("RGB").resize((eval_size, eval_size), Image.LANCZOS), dtype=np.float32) / 255.0
    m = np.asarray(mask_512) > 0.5
    if m.shape != (eval_size, eval_size):
        m = cv2.resize(m.astype(np.uint8), (eval_size, eval_size), interpolation=cv2.INTER_NEAREST) > 0
    bg = ~m

    diff = b - a
    full_mse = float(np.mean(diff ** 2))
    full_l1 = float(np.mean(np.abs(diff)))
    full_psnr = _mse_to_psnr(full_mse)

    if bg.any():
        out_mse = float(np.mean(diff[bg] ** 2))
        out_l1 = float(np.mean(np.abs(diff[bg])))
        out_psnr = _mse_to_psnr(out_mse)
    else:
        out_l1 = float("nan")
        out_psnr = float("nan")

    if m.any():
        in_mse = float(np.mean(diff[m] ** 2))
        in_l1 = float(np.mean(np.abs(diff[m])))
        in_psnr = _mse_to_psnr(in_mse)
    else:
        in_l1 = float("nan")
        in_psnr = float("nan")

    # Tight mask bbox +16px ROI (for SSIM & DINOv2) and min-64px ROI (for LPIPS)
    rx1, ry1, rx2, ry2 = compute_padded_bbox(m, pad=roi_pad, min_side=16)
    roi_a = a[ry1:ry2, rx1:rx2]
    roi_b = b[ry1:ry2, rx1:rx2]
    inside_ssim = compute_masked_ssim(roi_a, roi_b, mask=None, window_size=11)
    inside_masked_ssim = compute_masked_ssim(a, b, mask=m, window_size=11) if m.any() else float("nan")

    lx1, ly1, lx2, ly2 = compute_padded_bbox(m, pad=roi_pad, min_side=64)
    roi_lpips_alex, roi_lpips_vgg = lpips_bundle.score_pair(a[ly1:ly2, lx1:lx2], b[ly1:ly2, lx1:lx2])
    full_lpips_alex, full_lpips_vgg = lpips_bundle.score_pair(a, b)

    dino_cos = compute_dinov2_patch_cosines(
        img_s1,
        img_s2,
        m,
        (rx1, ry1, rx2, ry2),
        ruler,
        ruler_size=ruler_size,
    )

    return {
        "mask_area_frac": round(float(m.mean()), 6),
        "roi_bbox_xyxy": [rx1, ry1, rx2, ry2],
        "lpips_roi_bbox_xyxy": [lx1, ly1, lx2, ly2],
        "full_psnr": round(full_psnr, 4),
        "full_l1": round(full_l1, 6),
        "outside_psnr": round(out_psnr, 4) if math.isfinite(out_psnr) else float("nan"),
        "outside_l1": round(out_l1, 6) if math.isfinite(out_l1) else float("nan"),
        "inside_psnr": round(in_psnr, 4) if math.isfinite(in_psnr) else float("nan"),
        "inside_l1": round(in_l1, 6) if math.isfinite(in_l1) else float("nan"),
        "inside_ssim": round(float(inside_ssim), 6),
        "inside_masked_ssim": round(float(inside_masked_ssim), 6) if math.isfinite(inside_masked_ssim) else float("nan"),
        "roi_lpips_alex": round(float(roi_lpips_alex), 6),
        "roi_lpips_vgg": round(float(roi_lpips_vgg), 6),
        "full_lpips_alex": round(float(full_lpips_alex), 6),
        "full_lpips_vgg": round(float(full_lpips_vgg), 6),
        **dino_cos,
    }


# ---------------------------------------------------------------------------
# Part B Pure Metric Computation (Seam Gradient, Aligned-Ref LPIPS, Laplacian Texture)
# ---------------------------------------------------------------------------


def align_normal_roi_via_outer_ring(
    query_01: np.ndarray,
    ref_bank_01: Sequence[np.ndarray],
    box_mask: np.ndarray,
    roi_xyxy: tuple[int, int, int, int],
) -> tuple[np.ndarray, float, int]:
    """Find best translation-aligned normal ROI matching the query's untouched outer ring.

    Uses masked `cv2.matchTemplate(TM_SQDIFF)` over the category's normal reference images
    so that ROI LPIPS evaluates perceptual agreement against a properly background-aligned
    normal patch rather than rewarding unaligned coordinate paste (`RefCopy`).
    """
    rx1, ry1, rx2, ry2 = roi_xyxy
    q_roi = np.ascontiguousarray(query_01[ry1:ry2, rx1:rx2], dtype=np.float32)
    outer_ring = (~box_mask)[ry1:ry2, rx1:rx2]
    h_r, w_r = q_roi.shape[:2]

    if not bool(outer_ring.any()):
        # Degenerate case where box fills full image: fallback to same-coord ref 0
        best_patch = np.ascontiguousarray(ref_bank_01[0][ry1:ry2, rx1:rx2], dtype=np.float32)
        return best_patch, float("nan"), 0

    mask_f = np.repeat(outer_ring.astype(np.float32)[..., None], 3, axis=2)
    n_outer = float(outer_ring.sum()) * 3.0

    best_mse = float("inf")
    best_patch = np.ascontiguousarray(ref_bank_01[0][ry1:ry2, rx1:rx2], dtype=np.float32)
    best_ref_idx = 0

    for r_idx, ref_01 in enumerate(ref_bank_01):
        ref_f = np.ascontiguousarray(ref_01, dtype=np.float32)
        if ref_f.shape[0] < h_r or ref_f.shape[1] < w_r:
            continue
        res = cv2.matchTemplate(ref_f, q_roi, cv2.TM_SQDIFF, mask=mask_f)
        min_val, _, min_loc, _ = cv2.minMaxLoc(res)
        mse = float(max(0.0, min_val)) / max(n_outer, 1.0)
        if mse < best_mse:
            best_mse = mse
            tx, ty = int(min_loc[0]), int(min_loc[1])
            best_patch = np.ascontiguousarray(ref_f[ty : ty + h_r, tx : tx + w_r], dtype=np.float32)
            best_ref_idx = r_idx

    outer_psnr = _mse_to_psnr(best_mse)
    return best_patch, float(outer_psnr), best_ref_idx


def _rgb01_to_luma(arr01: np.ndarray) -> np.ndarray:
    return (0.299 * arr01[..., 0] + 0.587 * arr01[..., 1] + 0.114 * arr01[..., 2]).astype(np.float32)


def compute_local_seam_and_texture_metrics(
    query_01: np.ndarray,
    edited_01: np.ndarray,
    raw_ref_01: np.ndarray,
    aligned_ref_roi_01: np.ndarray,
    aligned_ref_outer_psnr_db: float,
    box_norm: Sequence[float],
    roi_xyxy: tuple[int, int, int, int],
    lpips_bundle: OfflineLPIPSBundle,
) -> dict[str, float]:
    """Compute all 3 objective local continuity & perceptual quality families for one (sample, arm)."""
    h, w = query_01.shape[:2]
    px1, py1, px2, py2 = box_norm_to_pixel_xyxy(box_norm, size=h)
    box_mask = np.zeros((h, w), dtype=bool)
    box_mask[py1:py2, px1:px2] = True

    # Signed Euclidean distance to edit box boundary
    d_in = cv2.distanceTransform(box_mask.astype(np.uint8), cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform((~box_mask).astype(np.uint8), cv2.DIST_L2, 5)
    phi = d_out - d_in  # negative inside, positive outside

    # Valid interior excluding 1px image border so 3x3 Sobel/Laplacian have no edge padding artifacts
    valid = np.ones((h, w), dtype=bool)
    valid[0, :] = False
    valid[-1, :] = False
    valid[:, 0] = False
    valid[:, -1] = False

    # Unit normal field perpendicular to box boundary
    nx_raw = cv2.Sobel(phi, cv2.CV_32F, 1, 0, ksize=3)
    ny_raw = cv2.Sobel(phi, cv2.CV_32F, 0, 1, ksize=3)
    n_norm = np.sqrt(nx_raw * nx_raw + ny_raw * ny_raw + 1e-8)
    nx = nx_raw / n_norm
    ny = ny_raw / n_norm

    # Bands:
    #   seam_band: +/-3px around edit box boundary
    #   adj_ring : +/-4..10px adjacent inner + outer rings
    #   outer_ring: +4..10px untouched exterior ring
    seam_band = (((d_in > 0.0) & (d_in <= 3.0)) | ((d_out > 0.0) & (d_out <= 3.0))) & valid
    outer_ring_4_10 = (d_out >= 4.0) & (d_out <= 10.0) & valid
    inner_ring_4_10 = (d_in >= 4.0) & (d_in <= 10.0) & valid
    adj_ring = (outer_ring_4_10 | inner_ring_4_10) & valid
    if not bool(outer_ring_4_10.any()):
        outer_ring_4_10 = (~box_mask) & valid
    if not bool(adj_ring.any()):
        adj_ring = outer_ring_4_10

    def _normal_grad(arr01: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = _rgb01_to_luma(arr01)
        gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        g_norm = np.abs(gx * nx + gy * ny)
        return y, g_norm, gx * gx + gy * gy

    y_ed, gn_ed, grad2_ed = _normal_grad(edited_01)
    _y_q, gn_q, _grad2_q = _normal_grad(query_01)

    eps_g = 1e-4
    seam_g_ed = float(np.mean(gn_ed[seam_band])) if bool(seam_band.any()) else 0.0
    seam_g_q = float(np.mean(gn_q[seam_band])) if bool(seam_band.any()) else 0.0
    adj_g_ed = float(np.mean(gn_ed[adj_ring])) if bool(adj_ring.any()) else 0.0
    adj_g_q = float(np.mean(gn_q[adj_ring])) if bool(adj_ring.any()) else 0.0
    out_g_ed = float(np.mean(gn_ed[outer_ring_4_10])) if bool(outer_ring_4_10.any()) else 0.0

    seam_ratio_ed = seam_g_ed / (adj_g_ed + eps_g)
    seam_ratio_q = seam_g_q / (adj_g_q + eps_g)
    seam_ratio_outer_ed = seam_g_ed / (out_g_ed + eps_g)
    delta_seam_grad = seam_g_ed - seam_g_q
    delta_seam_grad_ratio = seam_ratio_ed - seam_ratio_q
    abs_log_seam_ratio_outer = abs(math.log((seam_g_ed + eps_g) / (out_g_ed + eps_g)))

    # 2. ROI LPIPS (vs query, vs aligned ref, vs raw ref) + Exterior PSNR & Exterior LPIPS
    rx1, ry1, rx2, ry2 = roi_xyxy
    q_roi = query_01[ry1:ry2, rx1:rx2]
    ed_roi = edited_01[ry1:ry2, rx1:rx2]
    raw_ref_roi = raw_ref_01[ry1:ry2, rx1:rx2]

    roi_lpips_alex_q, roi_lpips_vgg_q = lpips_bundle.score_pair(ed_roi, q_roi)
    roi_lpips_alex_aref, roi_lpips_vgg_aref = lpips_bundle.score_pair(ed_roi, aligned_ref_roi_01)
    roi_lpips_alex_rref, roi_lpips_vgg_rref = lpips_bundle.score_pair(ed_roi, raw_ref_roi)

    bg = ~box_mask
    ext_mse = float(np.mean((edited_01[bg] - query_01[bg]) ** 2)) if bool(bg.any()) else 0.0
    ext_psnr = _mse_to_psnr(ext_mse)
    # Mask interior to query so exterior LPIPS has zero bleed from interior edits
    ext_only_ed = np.where(box_mask[..., None], query_01, edited_01)
    ext_lpips_alex, ext_lpips_vgg = lpips_bundle.score_pair(ext_only_ed, query_01)

    # 3. Edit-Interior High-Frequency Texture Preservation (Laplacian variance ratio + Tenengrad ratio)
    lap_ed = cv2.Laplacian(y_ed, cv2.CV_32F, ksize=3)
    inside_core = (d_in >= 2.0) & valid
    if int(inside_core.sum()) < 16:
        inside_core = box_mask & valid
    outer_tex_ring = (d_out >= 4.0) & (d_out <= 16.0) & valid
    if int(outer_tex_ring.sum()) < 16:
        outer_tex_ring = (~box_mask) & valid

    eps_v = 1e-8
    lap_var_in = float(np.var(lap_ed[inside_core])) if bool(inside_core.any()) else 0.0
    lap_var_out = float(np.var(lap_ed[outer_tex_ring])) if bool(outer_tex_ring.any()) else 0.0
    lap_var_ratio = lap_var_in / (lap_var_out + eps_v)
    abs_log_lap_var_ratio = abs(math.log((lap_var_in + eps_v) / (lap_var_out + eps_v)))

    ten_in = float(np.mean(grad2_ed[inside_core])) if bool(inside_core.any()) else 0.0
    ten_out = float(np.mean(grad2_ed[outer_tex_ring])) if bool(outer_tex_ring.any()) else 0.0
    tenengrad_ratio = ten_in / (ten_out + eps_v)

    return {
        "seam_grad_normal": round(seam_g_ed, 6),
        "query_seam_grad_normal": round(seam_g_q, 6),
        "seam_grad_ratio": round(seam_ratio_ed, 6),
        "seam_grad_ratio_outer": round(seam_ratio_outer_ed, 6),
        "delta_seam_grad": round(delta_seam_grad, 6),
        "delta_seam_grad_ratio": round(delta_seam_grad_ratio, 6),
        "abs_log_seam_ratio_outer": round(abs_log_seam_ratio_outer, 6),
        "roi_lpips_vgg_vs_query": round(roi_lpips_vgg_q, 6),
        "roi_lpips_alex_vs_query": round(roi_lpips_alex_q, 6),
        "roi_lpips_vgg_vs_aligned_ref": round(roi_lpips_vgg_aref, 6),
        "roi_lpips_alex_vs_aligned_ref": round(roi_lpips_alex_aref, 6),
        "roi_lpips_vgg_vs_raw_ref": round(roi_lpips_vgg_rref, 6),
        "roi_lpips_alex_vs_raw_ref": round(roi_lpips_alex_rref, 6),
        "aligned_ref_outer_psnr_db": (
            round(aligned_ref_outer_psnr_db, 4) if math.isfinite(aligned_ref_outer_psnr_db) else float("nan")
        ),
        "exterior_psnr_db": round(ext_psnr, 4),
        "exterior_lpips_vgg": round(ext_lpips_vgg, 6),
        "exterior_lpips_alex": round(ext_lpips_alex, 6),
        "lap_var_inside": round(lap_var_in, 8),
        "lap_var_outer_ring": round(lap_var_out, 8),
        "lap_var_ratio": round(lap_var_ratio, 6),
        "abs_log_lap_var_ratio": round(abs_log_lap_var_ratio, 6),
        "tenengrad_ratio": round(tenengrad_ratio, 6),
    }


# ---------------------------------------------------------------------------
# Part A Runner (8 GPUs over 13 MVTec U-13 Categories -> 130 Unclamped Pairs)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_part_a_shard(args: argparse.Namespace) -> int:
    assert_heldout_final_allowed(bool(args.allow_heldout_final))
    t0 = time.time()

    s1_sha = sha256_file(resolve_adapter_safetensors(args.s1_adapter))
    s2_sha = sha256_file(resolve_adapter_safetensors(args.s2_adapter))
    if not getattr(args, "allow_custom_adapter", False):
        if s1_sha != EXPECTED_S1_SHA256:
            raise AssertionError(f"Stage-1 s300 SHA-256 mismatch: {s1_sha} != {EXPECTED_S1_SHA256}")
        if s2_sha != EXPECTED_CHAMPION_SHA256:
            raise AssertionError(f"Stage-2 Champion SHA-256 mismatch: {s2_sha} != {EXPECTED_CHAMPION_SHA256}")

    all_cats = (
        [c.strip() for c in args.categories.split(",") if c.strip()]
        if args.categories
        else list(MVTEC_U13_CATEGORIES)
    )
    shard_cats = [c for i, c in enumerate(sorted(all_cats)) if (i % int(args.num_shards)) == int(args.shard_idx)]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    ode_img_root = args.work_root / "ode_130_imgs"
    ode_img_root.mkdir(parents=True, exist_ok=True)

    print(
        f"[PartA s={args.shard_idx}/{args.num_shards}] device={device} cats={shard_cats} "
        f"s1_sha={s1_sha[:12]} s2_sha={s2_sha[:12]}",
        flush=True,
    )

    mvtec_zip = args.mmad_dir / "MVTec-AD.zip"
    if not mvtec_zip.is_file():
        mvtec_zip = DEFAULT_MVTEC_ZIP
    samples = load_heldout_zip(mvtec_zip, "mvtec_ad", categories=shard_cats)
    by_cat: dict[str, list[Any]] = defaultdict(list)
    for s in samples:
        by_cat[s.category].append(s)

    # Materialize exact 130-sample specs matching eval_functional_non_interference.py
    tasks: list[dict[str, Any]] = []
    cat_ref_pils: dict[str, list[Image.Image]] = {}

    with ZipImageStore(pil_cache_maxsize=64) as store:
        for cat in shard_cats:
            cat_s = by_cat[cat]
            train_normals = sorted(
                [x for x in cat_s if x.split == "train" and int(x.label) == 0],
                key=lambda x: x.image_member,
            )
            test_samples = sorted([x for x in cat_s if x.split == "test"], key=lambda x: x.image_member)
            ref_samples = sample_nested_references(
                train_normals, dataset="mvtec_ad", category=cat, seed=0, k_shot=4
            )
            cat_ref_pils[cat] = [store.read_pil(s.zip_path, s.image_member, "RGB", cache=True) for s in ref_samples]

            test_normals = sorted([s for s in test_samples if int(s.label) == 0], key=lambda s: s.image_member)
            test_anoms = sorted(
                [s for s in test_samples if int(s.label) == 1 and bool(s.mask_members)],
                key=lambda s: s.image_member,
            )
            ref_members = {s.image_member for s in ref_samples}
            fallback_normals = [s for s in train_normals if s.image_member not in ref_members]
            normal_pool = (
                test_normals
                if len(test_normals) >= int(args.part2_per_cat)
                else (test_normals + fallback_normals)
            )
            chosen_normals = _select_evenly_spaced(normal_pool, int(args.part2_per_cat))
            chosen_anoms = _select_evenly_spaced(test_anoms, int(args.part2_per_cat))
            cat_seed_base = 7000 + MVTEC_U13_CATEGORIES.index(cat) * 100

            for idx, (n_s, a_s) in enumerate(zip(chosen_normals, chosen_anoms)):
                n_pil = store.read_pil(n_s.zip_path, n_s.image_member, "RGB", cache=False)
                m_bin, _ = store.read_mask_and_width(a_s.zip_path, a_s.mask_members, 512)
                defect_label = (
                    a_s.defect.replace("_", " ").strip()
                    if getattr(a_s, "defect", None) and a_s.defect != "good"
                    else _extract_defect_label_from_member(a_s.image_member)
                )
                prompt = DEFAULT_INJECT_PROMPT_TPL.format(defect_desc=defect_label, category=cat.replace("_", " "))
                sample_id = f"{cat}::synth_{idx:02d}"
                sdir = ode_img_root / "synth" / cat / f"synth_{idx:02d}"
                tasks.append({
                    "task_type": "synth",
                    "sample_id": sample_id,
                    "category": cat,
                    "idx": idx,
                    "input_member": n_s.image_member,
                    "mask_source_member": a_s.image_member,
                    "defect_label": defect_label,
                    "prompt": prompt,
                    "seed": cat_seed_base + idx,
                    "input_pil": n_pil,
                    "mask_bin_512": m_bin.astype(bool),
                    "out_dir": sdir,
                })

            for idx, a_s in enumerate(chosen_anoms):
                q_pil = store.read_pil(a_s.zip_path, a_s.image_member, "RGB", cache=False)
                m_bin, _ = store.read_mask_and_width(a_s.zip_path, a_s.mask_members, 512)
                sample_id = f"{cat}::repair_{idx:02d}"
                sdir = ode_img_root / "repair" / cat / f"repair_{idx:02d}"
                tasks.append({
                    "task_type": "repair",
                    "sample_id": sample_id,
                    "category": cat,
                    "idx": idx,
                    "input_member": a_s.image_member,
                    "mask_source_member": a_s.image_member,
                    "defect_label": _extract_defect_label_from_member(a_s.image_member),
                    "prompt": DEFAULT_PROMPT_NORM,
                    "seed": cat_seed_base + 50 + idx,
                    "input_pil": q_pil,
                    "mask_bin_512": m_bin.astype(bool),
                    "out_dir": sdir,
                })

    # Persist inputs, masks, and metadata atomically
    for t in tasks:
        sdir: Path = t["out_dir"]
        sdir.mkdir(parents=True, exist_ok=True)
        if not is_valid_png(sdir / "input.png"):
            atomic_save_512_rgb(t["input_pil"], sdir / "input.png")
        if not is_valid_png(sdir / "mask.png"):
            m_im = Image.fromarray((t["mask_bin_512"].astype(np.uint8) * 255), mode="L")
            atomic_save_png(m_im, sdir / "mask.png")

    # Pass 1: Stage-1 (armB_s300) unclamped ODE (skip cached valid PNGs)
    need_s1 = [t for t in tasks if not is_valid_png(t["out_dir"] / "stage1_s300.png")]
    meta_s1: dict[str, Any] | None = None
    if need_s1:
        print(f"[PartA s={args.shard_idx}] Loading Stage-1 s300 for {len(need_s1)}/{len(tasks)} pending imgs", flush=True)
        adapter_s1, meta_s1 = _build_merged_adapter(args.model_dir, args.sensenova_repo, args.s1_adapter, device, dtype)
        for k_i, t in enumerate(need_s1, start=1):
            m_bin = t["mask_bin_512"]
            if t["task_type"] == "synth":
                out_pil = adapter_s1.sample_inject_pil(
                    normal_img=t["input_pil"],
                    mask_np=m_bin.astype(np.float32),
                    prompt=t["prompt"],
                    num_steps=int(args.ode_steps),
                    cfg_scale=float(args.cfg_scale),
                    target_pixels=512 * 512,
                    seed=int(t["seed"]),
                    unclamped=True,
                    feather_px=int(args.feather_px),
                    same_weight_keep=True,
                )
            else:
                supp = torch.from_numpy(m_bin.astype(np.float32))[None, None].to(device)
                out_pil = adapter_s1.sample_zero_drift_pil(
                    query_img=t["input_pil"],
                    ref_imgs=cat_ref_pils[t["category"]],
                    support_mask=supp,
                    prompt=DEFAULT_PROMPT_NORM,
                    num_steps=int(args.ode_steps),
                    cfg_scale=float(args.cfg_scale),
                    target_pixels=512 * 512,
                    seed=int(t["seed"]),
                    unclamped=True,
                    feather_px=int(args.feather_px),
                    same_weight_keep=True,
                )
            atomic_save_512_rgb(out_pil, t["out_dir"] / "stage1_s300.png")
            if k_i % 5 == 0 or k_i == len(need_s1):
                print(
                    f"[PartA s={args.shard_idx}] Stage-1: {k_i}/{len(need_s1)} ({t['sample_id']}, {time.time() - t0:.1f}s)",
                    flush=True,
                )
        del adapter_s1
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pass 2: Stage-2 (Champion) unclamped ODE (skip cached valid PNGs)
    need_s2 = [t for t in tasks if not is_valid_png(t["out_dir"] / "stage2_champion.png")]
    meta_s2: dict[str, Any] | None = None
    if need_s2:
        print(f"[PartA s={args.shard_idx}] Loading Stage-2 Champion for {len(need_s2)}/{len(tasks)} pending imgs", flush=True)
        adapter_s2, meta_s2 = _build_merged_adapter(args.model_dir, args.sensenova_repo, args.s2_adapter, device, dtype)
        for k_i, t in enumerate(need_s2, start=1):
            m_bin = t["mask_bin_512"]
            if t["task_type"] == "synth":
                out_pil = adapter_s2.sample_inject_pil(
                    normal_img=t["input_pil"],
                    mask_np=m_bin.astype(np.float32),
                    prompt=t["prompt"],
                    num_steps=int(args.ode_steps),
                    cfg_scale=float(args.cfg_scale),
                    target_pixels=512 * 512,
                    seed=int(t["seed"]),
                    unclamped=True,
                    feather_px=int(args.feather_px),
                    same_weight_keep=True,
                )
            else:
                supp = torch.from_numpy(m_bin.astype(np.float32))[None, None].to(device)
                out_pil = adapter_s2.sample_zero_drift_pil(
                    query_img=t["input_pil"],
                    ref_imgs=cat_ref_pils[t["category"]],
                    support_mask=supp,
                    prompt=DEFAULT_PROMPT_NORM,
                    num_steps=int(args.ode_steps),
                    cfg_scale=float(args.cfg_scale),
                    target_pixels=512 * 512,
                    seed=int(t["seed"]),
                    unclamped=True,
                    feather_px=int(args.feather_px),
                    same_weight_keep=True,
                )
            atomic_save_512_rgb(out_pil, t["out_dir"] / "stage2_champion.png")
            if k_i % 5 == 0 or k_i == len(need_s2):
                print(
                    f"[PartA s={args.shard_idx}] Stage-2: {k_i}/{len(need_s2)} ({t['sample_id']}, {time.time() - t0:.1f}s)",
                    flush=True,
                )
        del adapter_s2
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pass 3: Score all shard samples with DINOv2-L + Alex/VGG LPIPS + Interior/Exterior pixel metrics
    print(f"[PartA s={args.shard_idx}] Scoring {len(tasks)} pairs with DINOv2-L + LPIPS (Alex & VGG)...", flush=True)
    ruler = FrozenGeometricRuler("dinov2", args.dinov2_path, layers=(6, 12, 18, 24), device=device, dtype=dtype)
    lpips_bundle = OfflineLPIPSBundle(args.torchvision_dir, device=device)

    cat_banks: dict[str, Any] = {}
    for cat, refs in cat_ref_pils.items():
        ref_t = torch.stack([_pil_to_unit_tensor(im, int(args.ruler_size), device) for im in refs])
        cat_banks[cat] = ruler.encode_reference_bank(ref_t)

    rows: list[dict[str, Any]] = []
    for t in tasks:
        sdir = t["out_dir"]
        s1_pil = Image.open(sdir / "stage1_s300.png").convert("RGB")
        s2_pil = Image.open(sdir / "stage2_champion.png").convert("RGB")
        m_bin = t["mask_bin_512"]
        cat = t["category"]

        drift = compute_part_a_sample_drift(
            s1_pil,
            s2_pil,
            m_bin,
            lpips_bundle=lpips_bundle,
            ruler=ruler,
            eval_size=512,
            roi_pad=16,
            ruler_size=int(args.ruler_size),
        )
        if t["task_type"] == "synth":
            q1 = evaluate_g1_mask_fidelity(
                [t["input_pil"]], [s1_pil], [m_bin.astype(np.float32)],
                ruler=ruler, ref_bank=cat_banks[cat], ruler_size=int(args.ruler_size), eval_size=256,
            )
            q2 = evaluate_g1_mask_fidelity(
                [t["input_pil"]], [s2_pil], [m_bin.astype(np.float32)],
                ruler=ruler, ref_bank=cat_banks[cat], ruler_size=int(args.ruler_size), eval_size=256,
            )
            keep_keys = ("outside_psnr_db", "inside_visual_l1", "dino_defect_jump", "dino_outside_drift")
            s1_q = {k: round(float(q1[k]), 6) for k in keep_keys if k in q1}
            s2_q = {k: round(float(q2[k]), 6) for k in keep_keys if k in q2}
        else:
            s1_q = evaluate_repair_quality(
                t["input_pil"], s1_pil, m_bin, ruler=ruler, ref_bank=cat_banks[cat],
                ruler_size=int(args.ruler_size), eval_size=256,
            )
            s2_q = evaluate_repair_quality(
                t["input_pil"], s2_pil, m_bin, ruler=ruler, ref_bank=cat_banks[cat],
                ruler_size=int(args.ruler_size), eval_size=256,
            )

        rec = {
            "sample_id": t["sample_id"],
            "task_type": t["task_type"],
            "category": cat,
            "idx": int(t["idx"]),
            "seed": int(t["seed"]),
            "defect_label": t["defect_label"],
            "input_member": t["input_member"],
            "mask_source_member": t["mask_source_member"],
            "img_dir": str(sdir),
            "drift": drift,
            "s1_quality": s1_q,
            "s2_quality": s2_q,
            "delta_quality": {
                k: round(float(s2_q[k]) - float(s1_q[k]), 6)
                for k in s1_q
                if k in s2_q and math.isfinite(float(s1_q[k])) and math.isfinite(float(s2_q[k]))
            },
        }
        atomic_write_json(sdir / "meta.json", rec)
        rows.append(rec)

    shard_out = args.out or (args.work_root / "shards" / f"part_a_s{args.shard_idx}_of_{args.num_shards}.json")
    payload = {
        "schema_version": "part_a_interior_drift_shard_v1",
        "shard_idx": int(args.shard_idx),
        "num_shards": int(args.num_shards),
        "categories": shard_cats,
        "s1_adapter": str(args.s1_adapter),
        "s1_sha256": s1_sha,
        "s1_load_meta": meta_s1,
        "s2_adapter": str(args.s2_adapter),
        "s2_sha256": s2_sha,
        "s2_load_meta": meta_s2,
        "elapsed_s": round(time.time() - t0, 2),
        "samples": rows,
    }
    atomic_write_json(shard_out, payload)
    print(f"[PartA s={args.shard_idx}] DONE {len(rows)} samples in {payload['elapsed_s']:.1f}s -> {shard_out}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Part B Runner (8 GPUs over 120 Real Multi-Defect Images x 8 Arms)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_part_b_shard(args: argparse.Namespace) -> int:
    assert_heldout_final_allowed(bool(args.allow_heldout_final))
    from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter

    t0 = time.time()
    dataset_name = str(args.dataset)
    zip_path = (args.mmad_dir / "MVTec-AD.zip") if dataset_name == "mvtec_ad" else (args.mmad_dir / "VisA.zip")
    if not zip_path.is_file():
        zip_path = DEFAULT_MVTEC_ZIP if dataset_name == "mvtec_ad" else DEFAULT_VISA_ZIP

    locked_json = args.locked_closed_loop_json or (
        DEFAULT_CLOSED_LOOP_DIR / f"autonomous_closed_loop_{dataset_name}.json"
    )
    if not locked_json.is_file():
        raise FileNotFoundError(f"Locked autonomous closed-loop JSON not found: {locked_json}")

    champ_sha = compute_adapter_sha256(args.champion_adapter)
    if (not getattr(args, "allow_custom_adapter", False)) and champ_sha != EXPECTED_CHAMPION_SHA256:
        raise AssertionError(f"Champion SHA-256 mismatch: {champ_sha} != {EXPECTED_CHAMPION_SHA256}")

    sample_ids, locked_by_id = _load_locked_boxes_by_id(locked_json)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen_dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    img_root = args.work_root / "repair_120_imgs"
    img_root.mkdir(parents=True, exist_ok=True)

    shard_items: list[dict[str, Any]] = []
    cat_bank_pils: dict[str, list[Image.Image]] = {}

    with ZipImageStore() as store:
        candidates, _ = _select_stratified_candidates(
            dataset_name=dataset_name,
            zip_path=zip_path,
            store=store,
            eval_size=int(args.eval_size),
            min_comp_area_px=int(args.min_comp_area_px),
            max_samples=len(sample_ids),
            allowed_ids=sample_ids,
        )
        if len(candidates) != len(sample_ids):
            raise RuntimeError(f"Expected {len(sample_ids)} candidates for {dataset_name}, got {len(candidates)}")

        # Precompute full-cohort manifest BEFORE sharding so ref_member & bank_members match Table 8 exactly
        cat_ref_manifest = precompute_cat_ref_manifest(candidates, seed=int(args.seed))
        my_indices = [i for i in range(len(candidates)) if (i % int(args.num_shards)) == int(args.shard_idx)]
        print(
            f"[PartB:{dataset_name}:s{args.shard_idx}/{args.num_shards}] "
            f"Locked {len(candidates)} samples, running {len(my_indices)} shard items on {device}",
            flush=True,
        )

        for idx in my_indices:
            cat, s, comps, _train_good = candidates[idx]
            sid = f"{dataset_name}::{cat}::{s.image_member}"
            lk = locked_by_id[sid]
            ode_seed = int(args.seed) + idx * 13

            ref_member = cat_ref_manifest[cat]["ref_member"]
            ref_pil = store.read_pil(s.zip_path, ref_member).convert("RGB")
            query_pil = store.read_pil(s.zip_path, s.image_member).convert("RGB")
            if cat not in cat_bank_pils:
                cat_bank_pils[cat] = [
                    store.read_pil(s.zip_path, bm).convert("RGB")
                    for bm in cat_ref_manifest[cat]["bank_members"]
                ]

            full_mask_hw = np.logical_or.reduce([c["mask"] for c in comps]).astype(bool)

            champ_info: dict[str, Any] = {"has_box": False}
            if lk["champ_has_box"]:
                b_ch = list(lk["champ_target_box"])
                sel_ch = select_target_box_and_component([b_ch], comps, selection_mode="first_pred")
                c_idx_ch = int(sel_ch["target_comp_idx"]) if sel_ch["target_comp_idx"] is not None else 0
                c_tgt_ch = comps[c_idx_ch]["mask"]
                oth_ch = [c for ci, c in enumerate(comps) if ci != c_idx_ch]
                oth_boxes_ch = [c["bbox_norm"] for c in oth_ch]
                pla_info = find_exact_pixel_placebo_support(
                    b_ch, forbidden_boxes_norm=oth_boxes_ch, grid_size=64, seed=int(args.seed) + idx
                )
                if lk["champ_target_box_snapped"] and pla_info["target_box_snapped"] != lk["champ_target_box_snapped"]:
                    raise RuntimeError(f"Snapped box mismatch for {sid}")
                if lk["placebo_box_norm"] and pla_info["placebo_box_norm"] != lk["placebo_box_norm"]:
                    raise RuntimeError(f"Placebo box mismatch for {sid}")
                champ_info = {
                    "has_box": True,
                    "target_box": b_ch,
                    "target_box_snapped": pla_info["target_box_snapped"],
                    "target_comp_idx": c_idx_ch,
                    "target_mask_hw": c_tgt_ch,
                    "sup_target": pla_info["target_mask_64"],
                    "sup_placebo": pla_info["placebo_mask_64"],
                    "placebo_box_norm": pla_info["placebo_box_norm"],
                }

            base_info: dict[str, Any] = {"has_box": False}
            if lk["base_has_box"]:
                b_ba = list(lk["base_target_box"])
                sel_ba = select_target_box_and_component([b_ba], comps, selection_mode="first_pred")
                c_idx_ba = int(sel_ba["target_comp_idx"]) if sel_ba["target_comp_idx"] is not None else 0
                sup_ba = box_norm_to_support_mask(b_ba, 64, 64)
                b_ba_snap = snap_box_to_grid(b_ba, 64)
                base_info = {
                    "has_box": True,
                    "target_box": b_ba,
                    "target_box_snapped": b_ba_snap,
                    "target_comp_idx": c_idx_ba,
                    "sup_target": sup_ba,
                }

            sdir = img_root / dataset_name / f"{idx:03d}"
            sdir.mkdir(parents=True, exist_ok=True)
            if not is_valid_png(sdir / "query.png"):
                atomic_save_512_rgb(query_pil, sdir / "query.png")
            if not is_valid_png(sdir / "ref.png"):
                atomic_save_512_rgb(ref_pil, sdir / "ref.png")
            if not (sdir / "mask.npy").is_file():
                atomic_save_npy(full_mask_hw, sdir / "mask.npy")
            if champ_info["has_box"] and not (sdir / "target_mask.npy").is_file():
                atomic_save_npy(champ_info["target_mask_hw"].astype(bool), sdir / "target_mask.npy")

            shard_items.append({
                "idx": idx,
                "id": sid,
                "dataset": dataset_name,
                "category": cat,
                "image_member": s.image_member,
                "ref_member": ref_member,
                "ode_seed": ode_seed,
                "comps": comps,
                "query_pil": query_pil,
                "ref_pil": ref_pil,
                "champ": champ_info,
                "base": base_info,
                "out_dir": sdir,
            })

    # Non-generative arms (instant on CPU): ref_copy_same_box, telea_same_box, blur_same_box
    for item in shard_items:
        sdir = item["out_dir"]
        q_pil, r_pil = item["query_pil"], item["ref_pil"]
        for arm_name, mode_name in (
            ("ref_copy_same_box", "ref_copy"),
            ("telea_same_box", "telea"),
            ("blur_same_box", "blur"),
        ):
            out_p = sdir / f"{arm_name}.png"
            if not is_valid_png(out_p):
                if item["champ"]["has_box"]:
                    ed = apply_feathered_local_editor(
                        q_pil, r_pil, item["champ"]["sup_target"], mode_name, feather_px=int(args.feather_px)
                    )
                else:
                    ed = q_pil
                atomic_save_512_rgb(ed, out_p)

    # Pass A — Locked Champion (`champion_auto`, `champion_placebo`, `uniflow_on_base_box`)
    need_pass_a = []
    for item in shard_items:
        sdir = item["out_dir"]
        if (
            not is_valid_png(sdir / "champion_auto.png")
            or not is_valid_png(sdir / "champion_placebo.png")
            or not is_valid_png(sdir / "uniflow_on_base_box.png")
        ):
            need_pass_a.append(item)

    champ_meta: dict[str, Any] | None = None
    if need_pass_a:
        print(
            f"[PartB:{dataset_name}:s{args.shard_idx}] Pass A: Loading Champion for "
            f"{len(need_pass_a)}/{len(shard_items)} pending items",
            flush=True,
        )
        champ_adapter = SenseNovaFixpointAdapter(
            model_dir=args.model_dir,
            sensenova_repo=args.sensenova_repo,
            device=device,
            dtype=gen_dtype,
        )
        _, champ_meta = load_peft_or_s1_checkpoint(
            adapter=champ_adapter,
            ckpt_dir=None,
            device=device,
            peft_adapter=args.champion_adapter,
            merge_peft=True,
            allow_untrained_base=False,
        )
        champ_meta = dict(champ_meta)
        champ_meta["adapter_sha256"] = champ_sha

        for k_i, item in enumerate(need_pass_a, start=1):
            sdir = item["out_dir"]
            q_pil, r_pil = item["query_pil"], item["ref_pil"]
            ode_seed = item["ode_seed"]

            if not is_valid_png(sdir / "champion_auto.png"):
                if item["champ"]["has_box"]:
                    ed = champ_adapter.sample_zero_drift_pil(
                        query_img=q_pil, ref_imgs=[r_pil], support_mask=item["champ"]["sup_target"],
                        prompt=DEFAULT_PROMPT_NORM, num_steps=int(args.ode_steps), cfg_scale=float(args.cfg_scale),
                        target_pixels=512 * 512, seed=ode_seed, disable_adapter_for_null=False,
                        unclamped=False, feather_px=int(args.feather_px), same_weight_keep=True, null_drop_refs=True,
                    )
                else:
                    ed = q_pil
                atomic_save_512_rgb(ed, sdir / "champion_auto.png")

            if not is_valid_png(sdir / "champion_placebo.png"):
                if item["champ"]["has_box"]:
                    ed = champ_adapter.sample_zero_drift_pil(
                        query_img=q_pil, ref_imgs=[r_pil], support_mask=item["champ"]["sup_placebo"],
                        prompt=DEFAULT_PROMPT_NORM, num_steps=int(args.ode_steps), cfg_scale=float(args.cfg_scale),
                        target_pixels=512 * 512, seed=ode_seed, disable_adapter_for_null=False,
                        unclamped=False, feather_px=int(args.feather_px), same_weight_keep=True, null_drop_refs=True,
                    )
                else:
                    ed = q_pil
                atomic_save_512_rgb(ed, sdir / "champion_placebo.png")

            if not is_valid_png(sdir / "uniflow_on_base_box.png"):
                if item["base"]["has_box"]:
                    ed = champ_adapter.sample_zero_drift_pil(
                        query_img=q_pil, ref_imgs=[r_pil], support_mask=item["base"]["sup_target"],
                        prompt=DEFAULT_PROMPT_NORM, num_steps=int(args.ode_steps), cfg_scale=float(args.cfg_scale),
                        target_pixels=512 * 512, seed=ode_seed, disable_adapter_for_null=False,
                        unclamped=False, feather_px=int(args.feather_px), same_weight_keep=True, null_drop_refs=True,
                    )
                else:
                    ed = q_pil
                atomic_save_512_rgb(ed, sdir / "uniflow_on_base_box.png")

            if k_i % 5 == 0 or k_i == len(need_pass_a):
                print(
                    f"[PartB:{dataset_name}:s{args.shard_idx}] Pass A: {k_i}/{len(need_pass_a)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

        del champ_adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pass B — Untrained Base SenseNova-U1.5 (`base_same_box`, `base_auto`)
    need_pass_b = [
        item for item in shard_items
        if (not is_valid_png(item["out_dir"] / "base_same_box.png") or not is_valid_png(item["out_dir"] / "base_auto.png"))
    ]
    base_meta: dict[str, Any] | None = None
    if need_pass_b:
        print(
            f"[PartB:{dataset_name}:s{args.shard_idx}] Pass B: Loading Untrained Base for "
            f"{len(need_pass_b)}/{len(shard_items)} pending items",
            flush=True,
        )
        base_adapter = SenseNovaFixpointAdapter(
            model_dir=args.model_dir,
            sensenova_repo=args.sensenova_repo,
            device=device,
            dtype=gen_dtype,
        )
        _, base_meta = load_peft_or_s1_checkpoint(
            adapter=base_adapter,
            ckpt_dir=None,
            device=device,
            peft_adapter=None,
            merge_peft=False,
            allow_untrained_base=True,
        )

        for k_i, item in enumerate(need_pass_b, start=1):
            sdir = item["out_dir"]
            q_pil, r_pil = item["query_pil"], item["ref_pil"]
            ode_seed = item["ode_seed"]

            if not is_valid_png(sdir / "base_same_box.png"):
                if item["champ"]["has_box"]:
                    ed = base_adapter.sample_zero_drift_pil(
                        query_img=q_pil, ref_imgs=[r_pil], support_mask=item["champ"]["sup_target"],
                        prompt=DEFAULT_PROMPT_NORM, num_steps=int(args.ode_steps), cfg_scale=float(args.cfg_scale),
                        target_pixels=512 * 512, seed=ode_seed, disable_adapter_for_null=False,
                        unclamped=False, feather_px=int(args.feather_px), same_weight_keep=True, null_drop_refs=True,
                    )
                else:
                    ed = q_pil
                atomic_save_512_rgb(ed, sdir / "base_same_box.png")

            if not is_valid_png(sdir / "base_auto.png"):
                if item["base"]["has_box"]:
                    ed = base_adapter.sample_zero_drift_pil(
                        query_img=q_pil, ref_imgs=[r_pil], support_mask=item["base"]["sup_target"],
                        prompt=DEFAULT_PROMPT_NORM, num_steps=int(args.ode_steps), cfg_scale=float(args.cfg_scale),
                        target_pixels=512 * 512, seed=ode_seed, disable_adapter_for_null=False,
                        unclamped=False, feather_px=int(args.feather_px), same_weight_keep=True, null_drop_refs=True,
                    )
                else:
                    ed = q_pil
                atomic_save_512_rgb(ed, sdir / "base_auto.png")

            if k_i % 5 == 0 or k_i == len(need_pass_b):
                print(
                    f"[PartB:{dataset_name}:s{args.shard_idx}] Pass B: {k_i}/{len(need_pass_b)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

        del base_adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pass C — Objective Local Seam, Aligned-Ref LPIPS, and Texture Continuity Scoring
    print(f"[PartB:{dataset_name}:s{args.shard_idx}] Pass C: Scoring 8 arms with Seam/LPIPS/Laplacian metrics", flush=True)
    lpips_bundle = OfflineLPIPSBundle(args.torchvision_dir, device=device)

    # Pre-convert 512x512 reference banks per category for fast outer-ring template alignment
    cat_bank_512: dict[str, list[np.ndarray]] = {}
    for cat, bank_pils in cat_bank_pils.items():
        cat_bank_512[cat] = [
            np.asarray(im.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
            for im in bank_pils
        ]

    arm_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ALL_8_REPAIR_ARMS}

    for item in shard_items:
        sdir = item["out_dir"]
        cat = item["category"]
        q_01 = np.asarray(Image.open(sdir / "query.png").convert("RGB"), dtype=np.float32) / 255.0
        raw_ref_01 = np.asarray(Image.open(sdir / "ref.png").convert("RGB"), dtype=np.float32) / 255.0
        ref_candidates = [raw_ref_01] + cat_bank_512[cat]

        meta_payload = {
            "id": item["id"],
            "dataset": dataset_name,
            "idx": int(item["idx"]),
            "category": cat,
            "image_member": item["image_member"],
            "ref_member": item["ref_member"],
            "ode_seed": int(item["ode_seed"]),
            "num_gt_components": len(item["comps"]),
            "champ_has_box": bool(item["champ"]["has_box"]),
            "champ_target_box_snapped": item["champ"].get("target_box_snapped"),
            "placebo_box_norm": item["champ"].get("placebo_box_norm"),
            "base_has_box": bool(item["base"]["has_box"]),
            "base_target_box_snapped": item["base"].get("target_box_snapped"),
            "arms": list(ALL_8_REPAIR_ARMS),
        }
        atomic_write_json(sdir / "meta.json", meta_payload)

        # Cache outer-ring-aligned normal ROI per unique edit box (champ_box, placebo_box, base_box)
        aligned_cache: dict[tuple[float, ...], tuple[tuple[int, int, int, int], np.ndarray, float]] = {}

        def _get_aligned_for_box(b_norm: Sequence[float]) -> tuple[tuple[int, int, int, int], np.ndarray, float]:
            b_key = tuple(round(float(x), 6) for x in b_norm)
            if b_key not in aligned_cache:
                px1, py1, px2, py2 = box_norm_to_pixel_xyxy(b_norm, size=512)
                b_mask = np.zeros((512, 512), dtype=bool)
                b_mask[py1:py2, px1:px2] = True
                roi_xyxy = compute_padded_bbox(b_mask, pad=16, min_side=64)
                aligned_roi, align_psnr, _ = align_normal_roi_via_outer_ring(
                    q_01, ref_candidates, b_mask, roi_xyxy
                )
                aligned_cache[b_key] = (roi_xyxy, aligned_roi, align_psnr)
            return aligned_cache[b_key]

        for arm in ALL_8_REPAIR_ARMS:
            if arm in ("base_auto", "uniflow_on_base_box"):
                has_box = bool(item["base"]["has_box"])
                ed_box = item["base"].get("target_box_snapped")
            elif arm == "champion_placebo":
                has_box = bool(item["champ"]["has_box"])
                ed_box = item["champ"].get("placebo_box_norm")
            else:
                has_box = bool(item["champ"]["has_box"])
                ed_box = item["champ"].get("target_box_snapped")

            if not has_box or ed_box is None:
                arm_rows[arm].append({
                    "id": item["id"],
                    "dataset": dataset_name,
                    "idx": int(item["idx"]),
                    "category": cat,
                    "has_box": False,
                    "edit_box_norm": None,
                    "metrics": None,
                })
                continue

            ed_01 = np.asarray(Image.open(sdir / f"{arm}.png").convert("RGB"), dtype=np.float32) / 255.0
            roi_xyxy, aligned_roi, align_psnr = _get_aligned_for_box(ed_box)
            metrics = compute_local_seam_and_texture_metrics(
                query_01=q_01,
                edited_01=ed_01,
                raw_ref_01=raw_ref_01,
                aligned_ref_roi_01=aligned_roi,
                aligned_ref_outer_psnr_db=align_psnr,
                box_norm=ed_box,
                roi_xyxy=roi_xyxy,
                lpips_bundle=lpips_bundle,
            )
            arm_rows[arm].append({
                "id": item["id"],
                "dataset": dataset_name,
                "idx": int(item["idx"]),
                "category": cat,
                "has_box": True,
                "edit_box_norm": list(ed_box),
                "roi_xyxy": list(roi_xyxy),
                "metrics": metrics,
            })

    shard_out = args.out or (args.work_root / "shards" / f"part_b_{dataset_name}_s{args.shard_idx}_of_{args.num_shards}.json")
    payload = {
        "schema_version": "part_b_local_quality_shard_v1",
        "dataset": dataset_name,
        "shard_idx": int(args.shard_idx),
        "num_shards": int(args.num_shards),
        "num_items": len(shard_items),
        "img_root": str(img_root),
        "champion_sha256": champ_sha,
        "checkpoints": {"champion": champ_meta, "base": base_meta},
        "arms": list(ALL_8_REPAIR_ARMS),
        "arm_rows": arm_rows,
        "elapsed_s": round(time.time() - t0, 2),
    }
    atomic_write_json(shard_out, payload)
    print(
        f"[PartB:{dataset_name}:s{args.shard_idx}] DONE {len(shard_items)} items in {payload['elapsed_s']:.1f}s -> {shard_out}",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Diagnostic Figure Renderer (Part A Worst-Drift Grid)
# ---------------------------------------------------------------------------


def _load_font(size: int) -> ImageFont.ImageFont:
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ):
        if os.path.isfile(cand):
            try:
                return ImageFont.truetype(cand, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_worst_drift_diagnostic_png(
    selected_rows: Sequence[tuple[str, Mapping[str, Any]]],
    out_path: Path,
    *,
    tile_size: int = 256,
) -> Path:
    """Render `[Input | Mask | Stage-1 | Stage-2 | 5x|S2-S1|]` high-res diagnostic grid."""
    n_rows = len(selected_rows)
    if n_rows == 0:
        raise ValueError("No rows provided for worst_drift_diagnostic.png")

    n_cols = 5
    pad = 10
    header_h = 46
    row_label_h = 34
    col_headers = [
        "Input (Normal / Query)",
        "Edit Mask Overlay",
        "Stage-1 (armB s300)",
        "Stage-2 (Champion)",
        "5x |Stage-2 - Stage-1|",
    ]
    canvas_w = pad + n_cols * (tile_size + pad)
    canvas_h = header_h + pad + n_rows * (row_label_h + tile_size + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font_hdr = _load_font(17)
    font_row = _load_font(14)

    for ci, title in enumerate(col_headers):
        cx = pad + ci * (tile_size + pad) + 4
        draw.text((cx, 12), title, fill=(20, 20, 20), font=font_hdr)

    for ri, (tag, row) in enumerate(selected_rows):
        sdir = Path(row["img_dir"])
        d = row["drift"]
        y_top = header_h + pad + ri * (row_label_h + tile_size + pad)

        label_text = (
            f"{tag}  {row['sample_id']} ({row['defect_label']}) | "
            f"Full={d['full_psnr']:.2f}dB  Out={d['outside_psnr']:.2f}dB  "
            f"In={d['inside_psnr']:.2f}dB  InL1={d['inside_l1']:.4f}  "
            f"InSSIM={d['inside_ssim']:.3f}  VGG-LPIPS={d['roi_lpips_vgg']:.3f}  "
            f"DINO-Cos={d['dinov2_roi_patch_cosine']:.4f}"
        )
        draw.rectangle([pad, y_top, canvas_w - pad, y_top + row_label_h - 4], fill=(242, 245, 250))
        draw.text((pad + 8, y_top + 6), label_text, fill=(15, 23, 42), font=font_row)

        inp_im = Image.open(sdir / "input.png").convert("RGB").resize((tile_size, tile_size), Image.LANCZOS)
        m_im = Image.open(sdir / "mask.png").convert("L").resize((tile_size, tile_size), Image.NEAREST)
        s1_im = Image.open(sdir / "stage1_s300.png").convert("RGB").resize((tile_size, tile_size), Image.LANCZOS)
        s2_im = Image.open(sdir / "stage2_champion.png").convert("RGB").resize((tile_size, tile_size), Image.LANCZOS)

        # Mask overlay panel (red semi-transparent tint + bright yellow contour on input)
        inp_arr = np.asarray(inp_im, dtype=np.float32)
        m_bool = np.asarray(m_im) > 127
        ov_arr = inp_arr.copy()
        ov_arr[m_bool] = 0.55 * ov_arr[m_bool] + 0.45 * np.array([255.0, 40.0, 40.0], dtype=np.float32)
        edge = (cv2.dilate(m_bool.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (~m_bool)
        ov_arr[edge] = np.array([255.0, 230.0, 0.0], dtype=np.float32)
        ov_im = Image.fromarray(np.clip(ov_arr, 0, 255).astype(np.uint8))

        # 5x |S2 - S1| amplified difference panel with subtle mask boundary outline
        s1_arr = np.asarray(s1_im, dtype=np.float32)
        s2_arr = np.asarray(s2_im, dtype=np.float32)
        diff5 = np.clip(np.abs(s2_arr - s1_arr) * 5.0, 0.0, 255.0).astype(np.uint8)
        diff5[edge] = np.array([0, 255, 255], dtype=np.uint8)
        diff_im = Image.fromarray(diff5)

        y_img = y_top + row_label_h
        for ci, panel in enumerate((inp_im, ov_im, s1_im, s2_im, diff_im)):
            x_img = pad + ci * (tile_size + pad)
            canvas.paste(panel, (x_img, y_img))
            draw.rectangle([x_img, y_img, x_img + tile_size - 1, y_img + tile_size - 1], outline=(180, 180, 180), width=1)

    atomic_save_png(canvas, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Merge Phase (Part A + Part B -> drift_and_local_quality_summary.json)
# ---------------------------------------------------------------------------


def _dist_summary(vals: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray([float(v) for v in vals if v is not None and math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "p50": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 6),
        "p05": round(float(np.percentile(arr, 5)), 6),
        "p50": round(float(np.percentile(arr, 50)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def _summarize_part_a_group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    drift_keys = (
        "mask_area_frac",
        "full_psnr",
        "full_l1",
        "outside_psnr",
        "outside_l1",
        "inside_psnr",
        "inside_l1",
        "inside_ssim",
        "inside_masked_ssim",
        "roi_lpips_alex",
        "roi_lpips_vgg",
        "full_lpips_alex",
        "full_lpips_vgg",
        "dinov2_roi_patch_cosine",
        "dinov2_inside_patch_cosine",
        "dinov2_outside_patch_cosine",
        "dinov2_full_patch_cosine",
    )
    return {
        "n": len(rows),
        "metrics": {dk: _dist_summary([r["drift"][dk] for r in rows]) for dk in drift_keys},
    }


def _summarize_part_b_scope(
    arm_rows_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    row_maps = {arm: {r["id"]: r for r in rows} for arm, rows in arm_rows_by_arm.items()}
    all_ids = sorted(row_maps["champion_auto"].keys())

    # Per-arm summaries (over each arm's own valid-box samples)
    arm_summaries: dict[str, Any] = {}
    for arm in ALL_8_REPAIR_ARMS:
        valid_rows = [r for r in arm_rows_by_arm[arm] if r.get("has_box") and r.get("metrics")]
        arm_summaries[arm] = {
            "n_total": len(arm_rows_by_arm[arm]),
            "n_valid_box": len(valid_rows),
            "metrics": {
                mk: _dist_summary([r["metrics"][mk] for r in valid_rows if mk in r["metrics"]])
                for mk in PART_B_METRICS
            },
        }

    # Paired stats across all key arm pairs (intersecting valid-box IDs for both arms in each pair)
    paired_comparisons: dict[str, Any] = {}
    for arm_a, arm_b in PART_B_PAIRED_COMPARISONS:
        shared_ids = [
            sid for sid in all_ids
            if row_maps[arm_a][sid].get("has_box")
            and row_maps[arm_b][sid].get("has_box")
            and row_maps[arm_a][sid].get("metrics")
            and row_maps[arm_b][sid].get("metrics")
        ]
        pair_block: dict[str, Any] = {"n_paired": len(shared_ids), "metrics": {}}
        for mk in PART_B_METRICS:
            va = [float(row_maps[arm_a][sid]["metrics"][mk]) for sid in shared_ids if math.isfinite(float(row_maps[arm_a][sid]["metrics"].get(mk, float("nan")))) and math.isfinite(float(row_maps[arm_b][sid]["metrics"].get(mk, float("nan"))))]
            vb = [float(row_maps[arm_b][sid]["metrics"][mk]) for sid in shared_ids if math.isfinite(float(row_maps[arm_a][sid]["metrics"].get(mk, float("nan")))) and math.isfinite(float(row_maps[arm_b][sid]["metrics"].get(mk, float("nan"))))]
            pair_block["metrics"][mk] = compute_paired_stats_exact(va, vb, n_boot=n_boot, seed=seed)
        paired_comparisons[f"{arm_a}_minus_{arm_b}"] = pair_block

    return {
        "n_images": len(all_ids),
        "n_champ_valid_box": sum(1 for sid in all_ids if row_maps["champion_auto"][sid].get("has_box")),
        "n_base_valid_box": sum(1 for sid in all_ids if row_maps["base_auto"][sid].get("has_box")),
        "n_shared_valid_box": sum(
            1 for sid in all_ids
            if row_maps["champion_auto"][sid].get("has_box") and row_maps["base_auto"][sid].get("has_box")
        ),
        "arm_summaries": arm_summaries,
        "paired_comparisons": paired_comparisons,
    }


def run_merge_all(args: argparse.Namespace) -> int:
    shard_dir = args.work_root / "shards"
    out_path = args.out or (args.work_root / "drift_and_local_quality_summary.json")

    # ---- Merge Part A ----
    part_a_files = sorted(args.part_a_shards) if args.part_a_shards else sorted(shard_dir.glob("part_a_s*.json"))
    if not part_a_files:
        raise FileNotFoundError(f"No Part A shard JSONs found under {shard_dir}")

    part_a_samples: list[dict[str, Any]] = []
    part_a_meta: dict[str, Any] = {}
    for fp in part_a_files:
        d = json.loads(Path(fp).read_text(encoding="utf-8"))
        if not part_a_meta:
            part_a_meta = {
                "s1_adapter": d.get("s1_adapter"),
                "s1_sha256": d.get("s1_sha256"),
                "s2_adapter": d.get("s2_adapter"),
                "s2_sha256": d.get("s2_sha256"),
            }
        part_a_samples.extend(d["samples"])

    part_a_samples.sort(key=lambda r: (r["task_type"], r["sample_id"]))
    synth_rows = [r for r in part_a_samples if r["task_type"] == "synth"]
    repair_rows = [r for r in part_a_samples if r["task_type"] == "repair"]
    if not args.allow_partial_merge:
        if len(synth_rows) != 65 or len(repair_rows) != 65:
            raise AssertionError(f"Expected 65 synth + 65 repair in Part A, got {len(synth_rows)} + {len(repair_rows)}")

    worst5_psnr = sorted(part_a_samples, key=lambda r: float(r["drift"]["full_psnr"]))[:5]
    worst5_in_l1 = sorted(part_a_samples, key=lambda r: float(r["drift"]["inside_l1"]), reverse=True)[:5]
    tile_synth_02 = next((r for r in part_a_samples if r["sample_id"] == "tile::synth_02"), None)

    # Build deduplicated row list for worst_drift_diagnostic.png
    diag_rows: list[tuple[str, Mapping[str, Any]]] = []
    seen_ids: set[str] = set()
    if tile_synth_02 is not None:
        diag_rows.append(("[PINNED]", tile_synth_02))
        seen_ids.add(tile_synth_02["sample_id"])
    for rank, r in enumerate(worst5_psnr, start=1):
        if r["sample_id"] not in seen_ids:
            diag_rows.append((f"[WORST-PSNR #{rank}]", r))
            seen_ids.add(r["sample_id"])
    for rank, r in enumerate(worst5_in_l1, start=1):
        if r["sample_id"] not in seen_ids:
            diag_rows.append((f"[WORST-IN-L1 #{rank}]", r))
            seen_ids.add(r["sample_id"])

    diag_png = args.work_root / "worst_drift_diagnostic.png"
    render_worst_drift_diagnostic_png(diag_rows, diag_png)

    part_a_summary = {
        "meta": part_a_meta,
        "ode_img_root": str(args.work_root / "ode_130_imgs"),
        "diagnostic_figure": str(diag_png),
        "overall_130": _summarize_part_a_group(part_a_samples),
        "synthesis_65": _summarize_part_a_group(synth_rows),
        "repair_65": _summarize_part_a_group(repair_rows),
        "tile_synth_02_audit": tile_synth_02,
        "worst_5_full_psnr": worst5_psnr,
        "worst_5_inside_l1": worst5_in_l1,
        "per_sample": part_a_samples,
    }

    # ---- Merge Part B ----
    part_b_files = sorted(args.part_b_shards) if args.part_b_shards else sorted(shard_dir.glob("part_b_*.json"))
    if not part_b_files:
        raise FileNotFoundError(f"No Part B shard JSONs found under {shard_dir}")

    combined_arm_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ALL_8_REPAIR_ARMS}
    by_ds_arm_rows: dict[str, dict[str, list[dict[str, Any]]]] = {
        "mvtec_ad": {arm: [] for arm in ALL_8_REPAIR_ARMS},
        "visa": {arm: [] for arm in ALL_8_REPAIR_ARMS},
    }
    part_b_champ_sha = None
    for fp in part_b_files:
        d = json.loads(Path(fp).read_text(encoding="utf-8"))
        ds = str(d["dataset"])
        if part_b_champ_sha is None:
            part_b_champ_sha = d.get("champion_sha256")
        for arm in ALL_8_REPAIR_ARMS:
            rows = d["arm_rows"][arm]
            combined_arm_rows[arm].extend(rows)
            if ds in by_ds_arm_rows:
                by_ds_arm_rows[ds][arm].extend(rows)

    for arm in ALL_8_REPAIR_ARMS:
        combined_arm_rows[arm].sort(key=lambda r: (r["dataset"], int(r["idx"])))
        for ds in by_ds_arm_rows:
            by_ds_arm_rows[ds][arm].sort(key=lambda r: int(r["idx"]))

    if not args.allow_partial_merge:
        n_mv = len(by_ds_arm_rows["mvtec_ad"]["champion_auto"])
        n_vi = len(by_ds_arm_rows["visa"]["champion_auto"])
        if n_mv != 60 or n_vi != 60:
            raise AssertionError(f"Expected 60 MVTec-AD + 60 VisA in Part B, got {n_mv} + {n_vi}")

    part_b_summary = {
        "meta": {
            "champion_sha256": part_b_champ_sha,
            "repair_img_root": str(args.work_root / "repair_120_imgs"),
            "arms": list(ALL_8_REPAIR_ARMS),
            "metrics": list(PART_B_METRICS),
        },
        "combined_120": _summarize_part_b_scope(combined_arm_rows, n_boot=4000, seed=42),
        "by_dataset": {
            ds: _summarize_part_b_scope(by_ds_arm_rows[ds], n_boot=4000, seed=42)
            for ds in ("mvtec_ad", "visa")
            if by_ds_arm_rows[ds]["champion_auto"]
        },
        "per_arm_rows": combined_arm_rows,
    }

    report = {
        "schema_version": "drift_and_local_quality_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "part_a_shared_kv_interior_drift": part_a_summary,
        "part_b_repair_local_quality": part_b_summary,
    }
    atomic_write_json(out_path, report)

    print("=== PART A: SHARED-KV 130-IMG UNCLAMPED ODE INTERIOR DRIFT ===", flush=True)
    for grp_k in ("overall_130", "synthesis_65", "repair_65"):
        gm = part_a_summary[grp_k]["metrics"]
        print(
            f"  {grp_k:14s} (n={part_a_summary[grp_k]['n']:3d}) | "
            f"FullPSNR={gm['full_psnr']['mean']:.2f}dB  OutPSNR={gm['outside_psnr']['mean']:.2f}dB  "
            f"InPSNR={gm['inside_psnr']['mean']:.2f}dB  InL1={gm['inside_l1']['mean']:.4f}  "
            f"InSSIM={gm['inside_ssim']['mean']:.4f}  ROI-VGG-LPIPS={gm['roi_lpips_vgg']['mean']:.4f}  "
            f"DINO-ROI-Cos={gm['dinov2_roi_patch_cosine']['mean']:.4f}",
            flush=True,
        )
    if tile_synth_02 is not None:
        td = tile_synth_02["drift"]
        print(
            f"  [tile::synth_02] Full={td['full_psnr']:.2f}dB  Out={td['outside_psnr']:.2f}dB  "
            f"In={td['inside_psnr']:.2f}dB  InL1={td['inside_l1']:.4f}  InSSIM={td['inside_ssim']:.4f}  "
            f"ROI-VGG={td['roi_lpips_vgg']:.4f}  DINO-ROI-Cos={td['dinov2_roi_patch_cosine']:.4f}",
            flush=True,
        )
    print(f"  Diagnostic PNG: {diag_png}", flush=True)

    print("\n=== PART B: 120-IMG REPAIR LOCAL SEAM & TEXTURE CONTINUITY (COMBINED) ===", flush=True)
    c120 = part_b_summary["combined_120"]
    for arm in ALL_8_REPAIR_ARMS:
        am = c120["arm_summaries"][arm]["metrics"]
        nv = c120["arm_summaries"][arm]["n_valid_box"]
        print(
            f"  {arm:22s} (n={nv:3d}) | "
            f"SeamRatio={am['seam_grad_ratio']['mean']:.3f}  SeamOut={am['seam_grad_ratio_outer']['mean']:.3f}  "
            f"dSeam={am['delta_seam_grad']['mean']:+.4f}  "
            f"ROI-VGG(ref)={am['roi_lpips_vgg_vs_aligned_ref']['mean']:.3f}  "
            f"ExtPSNR={am['exterior_psnr_db']['mean']:.2f}dB  "
            f"LapRatio={am['lap_var_ratio']['mean']:.3f}  |logLap|={am['abs_log_lap_var_ratio']['mean']:.3f}",
            flush=True,
        )
    print(f"\nSaved final summary -> {out_path}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=("part_a_shard", "part_b_shard", "merge_all"),
        required=True,
    )
    p.add_argument("--allow-heldout-final", action="store_true")
    p.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    p.add_argument("--mmad-dir", type=Path, default=DEFAULT_MMAD_DIR)
    p.add_argument("--torchvision-dir", type=Path, default=DEFAULT_TORCHVISION_DIR)

    # Shared model paths
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--sensenova-repo", type=Path, default=DEFAULT_SENSENOVA_REPO)
    p.add_argument("--dinov2-path", type=Path, default=DEFAULT_DINOV2_PATH)
    p.add_argument("--s1-adapter", type=Path, default=DEFAULT_S1_ADAPTER)
    p.add_argument("--s2-adapter", type=Path, default=DEFAULT_S2_ADAPTER)
    p.add_argument("--champion-adapter", type=Path, default=DEFAULT_CHAMPION_ADAPTER)
    p.add_argument("--allow-custom-adapter", action="store_true", default=False)
    p.add_argument("--locked-closed-loop-json", type=Path, default=None)

    # Sharding & dataset
    p.add_argument("--dataset", choices=("mvtec_ad", "visa"), default="mvtec_ad")
    p.add_argument("--categories", type=str, default=None, help="Optional subset for Part A smoke test")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=8)

    # Hyperparameters (locked to reference scripts)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-size", type=int, default=256)
    p.add_argument("--ruler-size", type=int, default=518)
    p.add_argument("--min-comp-area-px", type=int, default=24)
    p.add_argument("--ode-steps", type=int, default=20)
    p.add_argument("--cfg-scale", type=float, default=3.5)
    p.add_argument("--feather-px", type=int, default=4)
    p.add_argument("--part2-per-cat", type=int, default=5)

    # Merge args
    p.add_argument("--part-a-shards", type=Path, nargs="+", default=None)
    p.add_argument("--part-b-shards", type=Path, nargs="+", default=None)
    p.add_argument("--allow-partial-merge", action="store_true", default=False)
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "part_a_shard":
        return run_part_a_shard(args)
    if args.mode == "part_b_shard":
        return run_part_b_shard(args)
    if args.mode == "merge_all":
        return run_merge_all(args)
    raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
