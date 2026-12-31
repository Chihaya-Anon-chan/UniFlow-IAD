"""Defect short-axis width bucketing and low-FPR small-instance recall evaluation.

Evaluates industrial anomaly localization specifically across original-resolution defect
short-axis widths (e.g. <4px, 4-10px, 10-24px, >=24px) so micro-defect performance is
never masked by high aggregate AUROC on large defects.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from iadu.eval.seg_metrics import pixel_metrics


DEFAULT_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("micro_<4px", 0.0, 4.0),
    ("small_4_10px", 4.0, 10.0),
    ("medium_10_24px", 10.0, 24.0),
    ("large_>=24px", 24.0, float("inf")),
)


def defect_short_axis_px(mask: np.ndarray) -> float:
    """Estimate the minimum characteristic thickness (short-axis width in pixels) of positive
    8-connected components in a binary mask using the Euclidean distance transform.

    For a thin line of width w, max(distance_transform) ~ w / 2, so 2 * max_dt estimates
    the local thickness accurately even for curved scratches where bbox aspect fails.
    """
    m = mask.astype(bool)
    if not m.any():
        return 0.0
    conn8 = np.ones((3, 3), dtype=int)
    labeled, count = ndimage.label(m, structure=conn8)
    slices = ndimage.find_objects(labeled)
    widths = []
    for r, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        sub = labeled[slc] == r
        # Pad with 1px zero border so EDT treats boundary pixels identically to full-frame mask
        padded = np.pad(sub, pad_width=1, mode="constant", constant_values=False)
        dt = ndimage.distance_transform_edt(padded)
        widths.append(float(2.0 * dt.max()))
    return float(min(widths)) if widths else 0.0


def evaluate_by_defect_width(
    masks: np.ndarray,
    maps: np.ndarray,
    orig_short_axis_px: list[float] | np.ndarray,
    fpr_targets: tuple[float, ...] = (0.01, 0.05),
    buckets: tuple[tuple[str, float, float], ...] = DEFAULT_BUCKETS,
) -> dict[str, dict[str, float]]:
    """Compute pixel AP and fixed-normal-FPR instance recall per defect short-axis width bucket.

    Normal images (`orig_short_axis_px == 0` or empty mask) are shared across every bucket so
    each bucket reflects realistic detection against the full normal background distribution.
    """
    masks = masks.astype(bool)
    maps = maps.astype(np.float32)
    widths = np.asarray(orig_short_axis_px, dtype=np.float64)
    is_normal = ~masks.reshape(len(masks), -1).any(axis=1)
    normal_maps = maps[is_normal]

    # Precompute pixel-level thresholds on normal images for each target FPR
    fpr_thresholds: dict[float, float] = {}
    if normal_maps.size > 0:
        flat_norm = normal_maps.reshape(-1)
        for fpr in fpr_targets:
            fpr_thresholds[fpr] = float(np.quantile(flat_norm, 1.0 - fpr))

    out: dict[str, dict[str, float]] = {}
    for name, lo, hi in buckets:
        pos_idx = np.flatnonzero((~is_normal) & (widths >= lo) & (widths < hi))
        if pos_idx.size == 0:
            continue
        norm_idx = np.flatnonzero(is_normal)
        idx = np.concatenate([norm_idx, pos_idx])
        stats = pixel_metrics(masks[idx], maps[idx], max_pixels=20_000_000)
        stats["num_anomalies"] = int(pos_idx.size)
        # Region-level recall (PRO at fixed normal FPR threshold)
        for fpr, thr in fpr_thresholds.items():
            recalls = []
            for i in pos_idx:
                gt_i = masks[i]
                pred_i = maps[i] >= thr
                recalls.append(float((pred_i & gt_i).sum()) / max(int(gt_i.sum()), 1))
            stats[f"recall_at_fpr{int(round(fpr * 100))}"] = float(np.mean(recalls))
        out[name] = stats
    return out
