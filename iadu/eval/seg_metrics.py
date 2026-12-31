"""Standard anomaly detection / segmentation metrics.

Conventions follow the MVTec AD / VisA literature:
- image-level score = max of the anomaly map unless a separate score is given;
- pixel AUROC / AP are computed over all pixels of all images of one category;
- AUPRO integrates per-region overlap up to FPR 0.3 and is normalized by 0.3;
- F1-max is the best F1 over thresholds.
Category-level numbers are macro-averaged by the caller.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def _f1_max(labels: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, _ = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(f1.max())


def image_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    labels = labels.astype(np.uint8)
    if np.unique(labels).size < 2:
        return {"image_auroc": float("nan"), "image_ap": float("nan"), "image_f1max": float("nan")}
    return {
        "image_auroc": float(roc_auc_score(labels, scores)),
        "image_ap": float(average_precision_score(labels, scores)),
        "image_f1max": _f1_max(labels, scores),
    }


def pixel_metrics(masks: np.ndarray, maps: np.ndarray, max_pixels: int | None = 20_000_000, seed: int = 0) -> dict[str, float]:
    """masks: [N,H,W] binary, maps: [N,H,W] float.

    If `max_pixels` is exceeded, performs prevalence-preserving uniform random subsampling
    so pixel AP / F1-max are not biased by altering the positive/negative ratio.
    """
    gt = masks.reshape(-1).astype(np.uint8)
    sc = maps.reshape(-1).astype(np.float32)
    if not np.isfinite(sc).all():
        raise ValueError("Non-finite values in anomaly maps")
    if max_pixels is not None and gt.size > max_pixels:
        rng = np.random.default_rng(seed)
        idx = rng.choice(gt.size, size=max_pixels, replace=False)
        gt_s, sc_s = gt[idx], sc[idx]
        if gt_s.any() and not gt_s.all():
            gt, sc = gt_s, sc_s
    return {
        "pixel_auroc": float(roc_auc_score(gt, sc)),
        "pixel_ap": float(average_precision_score(gt, sc)),
        "pixel_f1max": _f1_max(gt, sc),
    }


def aupro(masks: np.ndarray, maps: np.ndarray, fpr_limit: float = 0.3, num_thresholds: int = 1000) -> float:
    """Area under the per-region-overlap curve up to `fpr_limit`, normalized to [0,1].

    Uses 8-connectivity (matching MVTec AD official evaluation) and quantile-spaced thresholds
    over background + foreground scores so heavy-tailed logits are well-resolved.
    """
    masks = masks.astype(bool)
    maps = maps.astype(np.float32)
    if not np.isfinite(maps).all():
        raise ValueError("Non-finite values in anomaly maps")
    conn8 = np.ones((3, 3), dtype=int)
    regions = []  # sorted 1D score arrays per connected component
    for i, m in enumerate(masks):
        labeled, count = ndimage.label(m, structure=conn8)
        for r in range(1, count + 1):
            regions.append(np.sort(maps[i][labeled == r]))
    if not regions:
        return float("nan")
    background = ~masks
    bg_total = int(background.sum())
    if bg_total == 0:
        return float("nan")
    bg_scores = np.sort(maps[background])
    # Dense quantile thresholds across the FPR in [0, fpr_limit] regime plus global quantiles
    q_low = np.linspace(1.0, max(0.0, 1.0 - fpr_limit * 1.1), max(64, int(num_thresholds * 0.8)))
    q_all = np.linspace(1.0, 0.0, max(32, int(num_thresholds * 0.2)))
    thresholds = np.unique(np.concatenate([
        np.quantile(bg_scores, q_low),
        np.quantile(maps.reshape(-1), q_all),
    ]))[::-1]

    # Vectorized exact FPR & PRO via binary search on sorted scores (identical to `maps >= t`, ~500x faster)
    fpr_all = (bg_total - np.searchsorted(bg_scores, thresholds, side="left")) / float(bg_total)
    pro_sum = np.zeros(len(thresholds), dtype=np.float64)
    for r_scores in regions:
        n_r = len(r_scores)
        pro_sum += (n_r - np.searchsorted(r_scores, thresholds, side="left")) / float(n_r)
    pro_all = pro_sum / float(len(regions))

    fprs, pros = [0.0], [0.0]
    for fpr, pro in zip(fpr_all.tolist(), pro_all.tolist()):
        if fpr > fprs[-1] or pro > pros[-1]:
            fprs.append(fpr)
            pros.append(pro)
        if fpr >= fpr_limit:
            break
    fprs_arr = np.asarray(fprs, dtype=np.float64)
    pros_arr = np.asarray(pros, dtype=np.float64)
    if fprs_arr[-1] > fpr_limit and len(fprs_arr) > 1:
        f0, f1 = fprs_arr[-2], fprs_arr[-1]
        p0, p1 = pros_arr[-2], pros_arr[-1]
        pros_arr[-1] = p0 + (p1 - p0) * (fpr_limit - f0) / max(f1 - f0, 1e-12)
        fprs_arr[-1] = fpr_limit
    elif fprs_arr[-1] < fpr_limit:
        fprs_arr = np.append(fprs_arr, fpr_limit)
        pros_arr = np.append(pros_arr, pros_arr[-1])
    trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy<2 has only trapz
    return float(trapz(pros_arr, fprs_arr) / fpr_limit)


def category_metrics(
    labels: np.ndarray, masks: np.ndarray, maps: np.ndarray, image_scores: np.ndarray | None = None
) -> dict[str, float]:
    if image_scores is None:
        image_scores = maps.reshape(len(maps), -1).max(axis=1)
    out = image_metrics(labels, image_scores)
    if masks.any():
        out.update(pixel_metrics(masks, maps))
        out["aupro30"] = aupro(masks, maps)
    return out
