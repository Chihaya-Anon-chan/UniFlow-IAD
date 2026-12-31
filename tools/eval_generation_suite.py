#!/usr/bin/env python3
"""ICML-grade Industrial Anomaly Generation Evaluation Suite (G1 / G2 / G3 / G4).

Evaluates controllable industrial defect generation/injection on either:
  - Zero-leakage source-domain dev (e.g. `reinad_dev_mvtec`), OR
  - Locked held-out benchmarks (`MVTec-AD`, `VisA`, `MVTec-LOCO`, `GoodsAD` directly from
    `MMAD/*.zip`, strictly REFUSING to run unless `--allow-heldout-final` is explicitly passed!).

Four international-conference evaluation pillars:
  G1. Zero-Drift Mask Fidelity:
      Outside-mask (`M=0`) PSNR / SSIM / L1 / max-abs-diff, boundary-ring (`ring_px=8`) drift,
      inside-mask (`M=1`) visual L1 change, and frozen DINOv2-L defect intensity jump
      (`dino_after - dino_before`).
  G2. Realism & Diversity (zero external downloads):
      Category-level Fréchet Distance on multi-layer frozen DINOv2-L spatial features
      (`FD-DINOv2`) against real anomalies + Intra-Class pairwise diversity (`IC-Diversity`,
      mean pairwise cosine distance among generated defects of the same category).
  G3. Downstream "Synthetic Train -> Real Test" Segmentation Utility (IAD gold standard):
      Trains an identical deterministic lightweight PyTorch `TinyUNet` on equal numbers of
      synthetic defects generated strictly from normal training images across 4 baselines
      (`cutpaste`, `perlin`, `base_sensenova`, `fixpoint_inject`) plus a strictly leak-free
      disjoint `real_oracle`, evaluating all models on the exact same unseen real test set
      (`P-AUROC / P-AP / F1-max / PRO30 / I-AUROC`).
  G4. High-Resolution Visual Comparison Grids:
      Saves publication-ready `[Normal | Target Mask | CutPaste | Perlin | Base SenseNova | FIXPOINT Inject]`
      labeled strips per category.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import linalg
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from iadu.data.lineage import HELDOUT_DATASETS, HELDOUT_DERIVATIVES, is_heldout  # noqa: E402
from iadu.data.sources import load_mvtec_style  # noqa: E402
from iadu.eval.seg_eval import load_mask  # noqa: E402
from iadu.eval.seg_metrics import category_metrics  # noqa: E402
from iadu.fixpoint.fast_cgf import compute_cgf_batched, topk_image_score  # noqa: E402
from iadu.fixpoint.train_s2_ddp import (  # noqa: E402
    DEFAULT_INJECT_PROMPT_TPL,
    _estimate_foreground_mask,
    make_mask_condition_pil,
    rasterize_binary_mask_hw,
)
from iadu.synth import procedural as synth_procedural  # noqa: E402

DEFAULT_CYCLE_REPAIR_PROMPT = (
    "Inspect this industrial part and remove any surface defect, scratch, crack, stain, "
    "contamination, deformation, or missing/misplaced anomaly, restoring it to normal "
    "defect-free condition while preserving all normal regions identically."
)


HELDOUT_BENCHMARK_TOKENS: frozenset[str] = frozenset({
    "mvtec_ad",
    "mvtec-ad",
    "visa",
    "mvtec_loco",
    "mvtec-loco",
    "mvtec_loco_ad",
    "goodsad",
    "mmad",
})

DEFAULT_MMAD_DIR = Path("data/datasets/MMAD")


# ---------------------------------------------------------------------------
# Held-Out Lock Guard
# ---------------------------------------------------------------------------


def is_heldout_generation_target(name: str, path_hint: str | Path | None = None) -> bool:
    """Return True if `name` or `path_hint` refers to a locked held-out benchmark."""
    low = name.strip().lower()
    if low == "reinad_dev_mvtec" or low.startswith("reinad_dev"):
        return False
    if is_heldout([low]) or low in HELDOUT_BENCHMARK_TOKENS:
        return True
    if path_hint is not None:
        p_str = str(path_hint).replace("\\", "/").lower()
        parts = [seg for seg in p_str.split("/") if seg]
        for seg in parts:
            stem = seg[:-4] if seg.endswith(".zip") else seg
            if stem == "reinad_dev_mvtec" or stem.startswith("reinad_dev"):
                continue
            if stem in HELDOUT_DATASETS or stem in HELDOUT_DERIVATIVES or stem in HELDOUT_BENCHMARK_TOKENS:
                return True
    return False


def assert_generation_target_allowed(
    dataset_name: str,
    allow_heldout_final: bool,
    path_hint: str | Path | None = None,
) -> None:
    """Strictly refuse held-out generation evaluation unless `--allow-heldout-final` is set."""
    if is_heldout_generation_target(dataset_name, path_hint) and not allow_heldout_final:
        raise PermissionError(
            f"REFUSED: Held-out benchmark '{dataset_name}' is LOCKED for generation evaluation. "
            "Pass `--allow-heldout-final` explicitly ONLY for the final locked paper evaluation."
        )


# ---------------------------------------------------------------------------
# Unified Category Data Loader (Dev dir + Zero-Unpacking Held-Out Zips)
# ---------------------------------------------------------------------------


@dataclass
class GenSample:
    category: str
    split: str          # "train" | "test"
    label: int          # 0 normal, 1 anomaly
    defect: str
    image_loader: Callable[[], Image.Image]
    mask_loader: Callable[[int, int], np.ndarray]  # (h, w) -> bool mask [H, W]


def load_dev_category_samples(dev_root: Path, dev_name: str, categories: Sequence[str] | None = None) -> dict[str, list[GenSample]]:
    raw = load_mvtec_style(dev_root, dev_name)
    cat_set = set(categories) if categories else None
    by_cat: dict[str, list[GenSample]] = defaultdict(list)
    for s in raw:
        if cat_set is not None and s.category not in cat_set:
            continue

        def _make_img_loader(p: str) -> Callable[[], Image.Image]:
            def _load() -> Image.Image:
                with Image.open(p) as im:
                    return im.convert("RGB")
            return _load

        def _make_mask_loader(mp: str | None) -> Callable[[int, int], np.ndarray]:
            def _load(h: int, w: int) -> np.ndarray:
                if mp is None:
                    return np.zeros((h, w), dtype=bool)
                m = load_mask(mp, max(h, w))
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                return m.astype(bool)
            return _load

        by_cat[s.category].append(
            GenSample(
                category=s.category,
                split=s.split,
                label=int(s.label),
                defect=str(s.defect),
                image_loader=_make_img_loader(s.image),
                mask_loader=_make_mask_loader(s.mask),
            )
        )
    return dict(by_cat)


def load_heldout_category_samples(
    mmad_dir: Path,
    dataset_name: str,
    allow_heldout_final: bool,
    categories: Sequence[str] | None = None,
) -> tuple[dict[str, list[GenSample]], Any]:
    """Load held-out benchmark directly from `MMAD/*.zip` (zero unpacking, strictly locked)."""
    assert_generation_target_allowed(dataset_name, allow_heldout_final, mmad_dir)
    from tools.eval_heldout_suite import HELD_OUT_ZIPS, ZipImageStore, load_heldout_zip

    key = dataset_name.lower().replace("-", "_")
    if key == "mvtec_loco_ad":
        key = "mvtec_loco"
    if key not in HELD_OUT_ZIPS:
        raise ValueError(f"Unsupported held-out dataset '{dataset_name}'. Expected one of {sorted(HELD_OUT_ZIPS)}")
    zpath = mmad_dir / HELD_OUT_ZIPS[key]
    if not zpath.exists():
        raise FileNotFoundError(f"Held-out zip not found: {zpath}")

    zip_samples = load_heldout_zip(zpath, key, categories=categories)
    store = ZipImageStore()
    by_cat: dict[str, list[GenSample]] = defaultdict(list)
    for zs in zip_samples:
        def _make_img_loader(zp: str, mem: str) -> Callable[[], Image.Image]:
            return lambda: store.read_pil(zp, mem, mode="RGB")

        def _make_mask_loader(zp: str, mems: tuple[str, ...]) -> Callable[[int, int], np.ndarray]:
            def _load(h: int, w: int) -> np.ndarray:
                if not mems:
                    return np.zeros((h, w), dtype=bool)
                union = np.zeros((h, w), dtype=bool)
                for mm in mems:
                    m_pil = store.read_pil(zp, mm, mode="L")
                    arr = np.asarray(m_pil.resize((w, h), Image.NEAREST)) > 0
                    union |= arr
                return union
            return _load

        by_cat[zs.category].append(
            GenSample(
                category=zs.category,
                split=zs.split,
                label=int(zs.label),
                defect=str(zs.defect),
                image_loader=_make_img_loader(zs.zip_path, zs.image_member),
                mask_loader=_make_mask_loader(zs.zip_path, zs.mask_members),
            )
        )
    return dict(by_cat), store


# ---------------------------------------------------------------------------
# Defect Generators (CutPaste, Perlin/DRAEM, Base SenseNova, FIXPOINT Inject)
# ---------------------------------------------------------------------------


def generate_procedural_target_mask(normal_pil: Image.Image, np_rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """Generate a realistic foreground-anchored binary defect mask & defect description on a normal part."""
    img_np = np.array(normal_pil.convert("RGB"), dtype=np.uint8)
    fg = _estimate_foreground_mask(img_np)
    res = synth_procedural.generate(img_np, fg, np_rng)
    mask = res.mask.astype(bool)
    if mask.sum() < 16:
        h, w = img_np.shape[:2]
        mask = np.zeros((h, w), dtype=bool)
        cy, cx = h // 2, w // 2
        r = max(6, min(h, w) // 12)
        mask[cy - r:cy + r, cx - r:cx + r] = True
    kind = str(res.spec.get("kind", "surface_defect")).replace("_", " ")
    return mask, kind


def generate_cutpaste_defect(
    normal_pil: Image.Image,
    mask: np.ndarray,
    rng: random.Random,
) -> Image.Image:
    """CutPaste baseline: crops a rotated, color-jittered donor patch and pastes strictly inside `mask`."""
    arr = np.array(normal_pil.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    m = (np.asarray(mask) > 0.5)
    if m.shape != (h, w):
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    if not m.any():
        return normal_pil.convert("RGB")

    ys, xs = np.nonzero(m)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    bh, bw = max(4, y2 - y1), max(4, x2 - x1)

    # Pick a donor patch from elsewhere in the image
    sy = rng.randint(0, max(0, h - bh))
    sx = rng.randint(0, max(0, w - bw))
    for _ in range(6):
        if abs(sy - y1) + abs(sx - x1) >= max(bh, bw) // 2:
            break
        sy = rng.randint(0, max(0, h - bh))
        sx = rng.randint(0, max(0, w - bw))
    patch = arr[sy:sy + bh, sx:sx + bw].copy()
    if patch.shape[:2] != (bh, bw):
        patch = cv2.resize(patch, (bw, bh), interpolation=cv2.INTER_LINEAR)

    # Apply CutPaste rotation/flip + color jitter
    k_rot = rng.randint(1, 3)
    patch = cv2.resize(np.rot90(patch, k_rot), (bw, bh), interpolation=cv2.INTER_LINEAR)
    gain = rng.uniform(0.55, 1.45)
    shift = np.array([rng.uniform(-45, 45) for _ in range(3)], dtype=np.float32)
    patch_j = np.clip(patch.astype(np.float32) * gain + shift[None, None, :], 0, 255).astype(np.uint8)

    out = arr.copy()
    sub_m = m[y1:y2, x1:x2]
    out[y1:y2, x1:x2] = np.where(sub_m[..., None], patch_j, out[y1:y2, x1:x2])
    return Image.fromarray(out, mode="RGB")


def generate_perlin_defect(
    normal_pil: Image.Image,
    mask: np.ndarray,
    np_rng: np.random.Generator,
) -> Image.Image:
    """DRAEM-style Perlin texture anomaly baseline strictly constrained to `mask` (zero-drift on M=0)."""
    arr = np.array(normal_pil.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    m = (np.asarray(mask) > 0.5)
    if m.shape != (h, w):
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    if not m.any():
        return normal_pil.convert("RGB")

    # Multi-frequency Perlin-like procedural texture (zero external DTD download needed)
    noise_low = synth_procedural._perlin((h, w), max(8, min(h, w) // 8), np_rng)
    noise_hi = synth_procedural._perlin((h, w), max(4, min(h, w) // 24), np_rng)
    p = np.clip(0.6 * noise_low + 0.4 * noise_hi, 0.0, 1.0)

    c1 = np_rng.integers(0, 255, size=3, dtype=np.int32).astype(np.float32)
    c2 = np_rng.integers(0, 255, size=3, dtype=np.int32).astype(np.float32)
    donor_rot = cv2.resize(np.rot90(arr, int(np_rng.integers(1, 4))), (w, h)).astype(np.float32)
    tex = p[..., None] * c1[None, None, :] + (1.0 - p[..., None]) * c2[None, None, :]
    synth = 0.55 * tex + 0.45 * donor_rot

    beta = float(np_rng.uniform(0.5, 0.9))
    blended = np.clip(arr.astype(np.float32) * (1.0 - beta) + synth * beta, 0, 255).astype(np.uint8)
    out = np.where(m[..., None], blended, arr)
    return Image.fromarray(out, mode="RGB")


def resolve_gen_peft_adapter(
    ckpt_dir: Path | None = None,
    peft_adapter: Path | None = None,
) -> tuple[Path, bool]:
    """Resolve PEFT adapter dir for generation eval, supporting Pure K=1 `standard_peft_export` & legacy `lora_adapter/`."""
    from tools.eval_heldout_suite import _probe_peft_adapter_dir, detect_pure_k1_adapter

    if peft_adapter is not None:
        ad = _probe_peft_adapter_dir(peft_adapter)
        if ad is None:
            raise FileNotFoundError(
                f"PEFT adapter directory does not contain `adapter_config.json`: {peft_adapter}"
            )
        is_pure_k1 = detect_pure_k1_adapter(ad) or detect_pure_k1_adapter(peft_adapter)
        return ad, is_pure_k1

    if ckpt_dir is not None:
        ad = _probe_peft_adapter_dir(ckpt_dir)
        if ad is not None:
            is_pure_k1 = detect_pure_k1_adapter(ad) or detect_pure_k1_adapter(ckpt_dir)
            return ad, is_pure_k1

    raise FileNotFoundError(
        f"Missing PEFT adapter (`standard_peft_export/`, `unified_lora/`, or `lora_adapter/`) "
        f"under --peft-adapter={peft_adapter} / --ckpt-dir={ckpt_dir}."
    )


def load_gen_peft_adapter(
    adapter: Any,
    *,
    ckpt_dir: Path | None = None,
    peft_adapter: Path | None = None,
    merge_peft: bool = False,
) -> dict[str, Any]:
    """Load PEFT adapter into `adapter.model.language_model.model`, optionally executing `merge_and_unload()`."""
    adapter_dir, is_pure_k1 = resolve_gen_peft_adapter(ckpt_dir=ckpt_dir, peft_adapter=peft_adapter)
    from peft import PeftModel

    peft_model = PeftModel.from_pretrained(
        adapter.model.language_model.model,
        str(adapter_dir),
        is_trainable=False,
    )
    merged = False
    if merge_peft:
        adapter.model.language_model.model = peft_model.merge_and_unload()
        merged = True
    else:
        adapter.model.language_model.model = peft_model
    adapter.model.eval()
    return {
        "adapter_dir": str(adapter_dir),
        "is_pure_k1": bool(is_pure_k1),
        "merged_peft": bool(merged),
        "recommended_same_weight_keep": bool(merged or is_pure_k1),
    }


@torch.no_grad()
def generate_sensenova_inject(
    adapter: Any,
    normal_pil: Image.Image,
    mask: np.ndarray,
    inject_prompt: str,
    *,
    num_steps: int = 20,
    cfg_scale: float = 3.5,
    target_pixels: int = 512 * 512,
    seed: int = 0,
    disable_adapter: bool = False,
    unclamped: bool = False,
    feather_px: int = 4,
    same_weight_keep: bool = False,
) -> Image.Image:
    """Controllable defect injection using SenseNova-U1.5 (base or `_mot_gen` LoRA / merged Pure K=1).

    Prefers `adapter.sample_inject_pil(..., unclamped=unclamped, feather_px=feather_px, same_weight_keep=...)`
    so Track 1 raised-cosine feathering, unclamped full-image generation, and Pure K=1 same-weight keep CFG
    are tested directly, with automatic fallback to `sample_zero_drift_pil` for minimal mocks.
    """
    ctx = nullcontext()
    if disable_adapter:
        lm = getattr(adapter.model, "language_model", None)
        inner = getattr(lm, "model", None)
        if inner is not None and hasattr(inner, "disable_adapter"):
            ctx = inner.disable_adapter()
        elif hasattr(adapter.model, "disable_adapter"):
            ctx = adapter.model.disable_adapter()

    with ctx:
        if hasattr(adapter, "sample_inject_pil"):
            sig = inspect.signature(adapter.sample_inject_pil)
            extra: dict[str, Any] = {}
            if "unclamped" in sig.parameters:
                extra["unclamped"] = bool(unclamped)
            if "feather_px" in sig.parameters:
                extra["feather_px"] = int(feather_px)
            if "same_weight_keep" in sig.parameters:
                extra["same_weight_keep"] = bool(same_weight_keep)
            out_pil = adapter.sample_inject_pil(
                normal_pil,
                mask,
                inject_prompt,
                num_steps=num_steps,
                cfg_scale=cfg_scale,
                target_pixels=target_pixels,
                seed=seed,
                **extra,
            )
        else:
            size_wh = adapter._resolve_size(normal_pil, target_pixels=target_pixels)
            W, H = size_wh[0], size_wh[1]
            mask_hw = rasterize_binary_mask_hw(mask, H, W, device=adapter.device)
            mask_pil = make_mask_condition_pil(mask_hw[0, 0].detach().cpu().numpy(), size_wh)
            sig = inspect.signature(adapter.sample_zero_drift_pil)
            extra = {}
            if "unclamped" in sig.parameters:
                extra["unclamped"] = bool(unclamped)
            if "feather_px" in sig.parameters:
                extra["feather_px"] = int(feather_px)
            if "same_weight_keep" in sig.parameters:
                extra["same_weight_keep"] = bool(same_weight_keep)
            out_pil = adapter.sample_zero_drift_pil(
                normal_pil,
                [mask_pil],
                mask_hw,
                inject_prompt,
                num_steps=num_steps,
                cfg_scale=cfg_scale,
                target_pixels=target_pixels,
                seed=seed,
                **extra,
            )
    if out_pil.size != normal_pil.size:
        out_pil = out_pil.resize(normal_pil.size, Image.LANCZOS)
    return out_pil


@torch.no_grad()
def score_injection_cycle_reversibility(
    adapter: Any,
    candidate_pil: Image.Image,
    mask: np.ndarray,
    *,
    t_grid_sn: Sequence[float] = (0.45,),
    num_noise: int = 1,
    target_pixels: int = 512 * 512,
    seed: int = 0,
    same_weight_keep: bool = True,
    use_und_logit: bool = False,
    und_prompt: str | None = None,
    energy_scale: float = 0.05,
    min_support_ratio: float = 0.35,
    min_in_mask_energy: float = 0.015,
) -> dict[str, Any]:
    """First-principles injection cycle-reversibility check STRICTLY WITHOUT seeing the original normal image `n`.

    Runs a short-range same-weight 0-shot `REPAIR/KEEP` CGF pass on the candidate `y` alone (`ref_imgs=[]`)
    and scores:
      1. `support_ratio`: fraction of squared repair displacement energy concentrated inside target mask `M`.
      2. `repair_recovery`: inside-vs-outside repair contrast weighted by `tanh(in_mask_mean / energy_scale)`
         so empty/no-op edits cannot game the support ratio.
      3. Optional lightweight `_und` binary confirmation logit (`log P(defective) - log P(normal)`) on `y` alone.
    """
    t_grid = tuple(float(t) for t in t_grid_sn)
    cgf_kwargs: dict[str, Any] = {
        "query_img": candidate_pil,
        "ref_imgs": [],  # Strictly blind to the original normal image `n`!
        "prompt_norm": DEFAULT_CYCLE_REPAIR_PROMPT,
        "t_grid_sn": t_grid,
        "num_noise": max(1, int(num_noise)),
        "init_mode": "interpolated",
        "target_pixels": int(target_pixels),
        "seed": int(seed),
        "disable_adapter_for_null": (False if same_weight_keep else True),
        "same_weight_keep": bool(same_weight_keep),
        "null_drop_refs": False,
    }
    cgf = compute_cgf_batched(adapter, **cgf_kwargs)
    amp_t = cgf.anomaly_map
    if isinstance(amp_t, torch.Tensor):
        amp = amp_t.detach().float().cpu().numpy()
    else:
        amp = np.asarray(amp_t, dtype=np.float32)
    if amp.ndim == 3:
        amp = amp[0]
    amp = np.clip(amp.astype(np.float64), 0.0, None)
    h, w = amp.shape[-2], amp.shape[-1]

    m = np.asarray(mask) > 0.5
    if m.shape != (h, w):
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    bg = ~m

    energy = amp ** 2
    total_energy = float(energy.sum())
    in_energy = float(energy[m].sum()) if m.any() else 0.0
    support_ratio = float(in_energy / (total_energy + 1e-8)) if total_energy > 0.0 else 0.0

    in_mean = float(amp[m].mean()) if m.any() else 0.0
    out_mean = float(amp[bg].mean()) if bg.any() else 0.0
    contrast = float(in_mean / (in_mean + out_mean + 1e-8)) if (in_mean + out_mean) > 0.0 else 0.0
    activation = float(math.tanh(in_mean / max(float(energy_scale), 1e-6)))
    repair_recovery = float(contrast * activation)

    s_und: float | None = None
    und_prob: float | None = None
    if use_und_logit:
        from tools.eval_heldout_suite import DEFAULT_ZERO_SHOT_UND_PROMPT, compute_und_binary_log_odds

        s_und = float(
            compute_und_binary_log_odds(
                adapter,
                candidate_pil,
                prompt=und_prompt or DEFAULT_ZERO_SHOT_UND_PROMPT,
            )
        )
        clipped = max(-60.0, min(60.0, s_und))
        und_prob = float(1.0 / (1.0 + math.exp(-clipped)))
        cycle_score = float(0.4 * support_ratio + 0.4 * repair_recovery + 0.2 * und_prob)
    else:
        cycle_score = float(0.5 * support_ratio + 0.5 * repair_recovery)

    passed = bool(
        support_ratio >= float(min_support_ratio)
        and in_mean >= float(min_in_mask_energy)
    )
    return {
        "cycle_score": cycle_score,
        "support_ratio": support_ratio,
        "repair_recovery": repair_recovery,
        "in_mask_mean": in_mean,
        "out_mask_mean": out_mean,
        "s_und": s_und,
        "und_prob": und_prob,
        "passed": passed,
    }


@torch.no_grad()
def select_cycle_verified_injection(
    adapter: Any,
    normal_pil: Image.Image,
    mask: np.ndarray,
    inject_prompt: str,
    *,
    cycle_verify_k: int = 1,
    num_steps: int = 20,
    cfg_scale: float = 3.5,
    target_pixels: int = 512 * 512,
    base_seed: int = 0,
    disable_adapter: bool = False,
    unclamped: bool = False,
    feather_px: int = 4,
    same_weight_keep: bool = False,
    cycle_t_grid: Sequence[float] = (0.45,),
    cycle_num_noise: int = 1,
    cycle_use_und: bool = False,
    cycle_min_support_ratio: float = 0.35,
    cycle_min_in_mask_energy: float = 0.015,
) -> tuple[Image.Image, dict[str, Any]]:
    """Generate `K` candidates and select the best cycle-reversible edit without EVER dropping a sample.

    When `cycle_verify_k <= 1`: exact zero-overhead pass-through to `generate_sensenova_inject`
    (zero behavior change and zero calls to `compute_cgf_batched`).
    """
    k = max(1, int(cycle_verify_k))
    if k == 1:
        pil = generate_sensenova_inject(
            adapter,
            normal_pil,
            mask,
            inject_prompt,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
            target_pixels=target_pixels,
            seed=base_seed,
            disable_adapter=disable_adapter,
            unclamped=unclamped,
            feather_px=feather_px,
            same_weight_keep=same_weight_keep,
        )
        return pil, {
            "cycle_verify_k": 1,
            "selected_idx": 0,
            "reselected": False,
            "num_candidates": 1,
            "num_passed": 0,
            "any_passed": False,
            "verify_elapsed_s": 0.0,
        }

    candidates: list[Image.Image] = []
    cand_metrics: list[dict[str, Any]] = []
    t_verify_total = 0.0
    for ci in range(k):
        cand_seed = int(base_seed) + ci * 100003
        cand_pil = generate_sensenova_inject(
            adapter,
            normal_pil,
            mask,
            inject_prompt,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
            target_pixels=target_pixels,
            seed=cand_seed,
            disable_adapter=disable_adapter,
            unclamped=unclamped,
            feather_px=feather_px,
            same_weight_keep=same_weight_keep,
        )
        t_v0 = time.perf_counter()
        metrics = score_injection_cycle_reversibility(
            adapter,
            cand_pil,
            mask,
            t_grid_sn=cycle_t_grid,
            num_noise=cycle_num_noise,
            target_pixels=target_pixels,
            seed=cand_seed + 17,
            same_weight_keep=(True if not disable_adapter else False),
            use_und_logit=cycle_use_und,
            min_support_ratio=cycle_min_support_ratio,
            min_in_mask_energy=cycle_min_in_mask_energy,
        )
        t_verify_total += time.perf_counter() - t_v0
        metrics["candidate_idx"] = ci
        metrics["candidate_seed"] = cand_seed
        candidates.append(cand_pil)
        cand_metrics.append(metrics)

    # Always pick argmax(cycle_score) across all K candidates: NEVER drop hard samples!
    best_idx = max(range(k), key=lambda i: (cand_metrics[i]["cycle_score"], -i))
    num_passed = sum(1 for m in cand_metrics if m["passed"])
    best_m = cand_metrics[best_idx]
    return candidates[best_idx], {
        "cycle_verify_k": k,
        "selected_idx": int(best_idx),
        "reselected": bool(best_idx > 0),
        "num_candidates": k,
        "num_passed": int(num_passed),
        "any_passed": bool(num_passed > 0),
        "selected_score": float(best_m["cycle_score"]),
        "selected_support_ratio": float(best_m["support_ratio"]),
        "selected_repair_recovery": float(best_m["repair_recovery"]),
        "verify_elapsed_s": float(t_verify_total),
        "candidates": cand_metrics,
    }


# ---------------------------------------------------------------------------
# G1: Zero-Drift Mask Fidelity + DINOv2 Defect Intensity Jump
# ---------------------------------------------------------------------------


def _mse_to_psnr(mse: float) -> float:
    return float(-10.0 * math.log10(max(float(mse), 1e-10))) if math.isfinite(mse) else float("nan")


def compute_masked_ssim(
    img_a: np.ndarray,
    img_b: np.ndarray,
    mask: np.ndarray | None = None,
    window_size: int = 11,
) -> float:
    """Compute SSIM in `[0, 1]` over `[H, W, 3]` float32 images in `[0, 1]`, optionally restricted to `mask`.

    When `mask` is provided, pixels outside `mask` in `img_b` are anchored to `img_a` before
    windowed Gaussian pooling so intentional edits outside `mask` (e.g. inside `M=1` when
    measuring background fidelity on `M=0`) cannot bleed across the 11x11 SSIM window.
    """
    a_np = np.asarray(img_a, dtype=np.float32)
    b_np = np.asarray(img_b, dtype=np.float32)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.any():
            b_np = np.where(m[..., None], b_np, a_np)
    a = torch.from_numpy(a_np).permute(2, 0, 1).unsqueeze(0)
    b = torch.from_numpy(b_np).permute(2, 0, 1).unsqueeze(0)
    h, w = a.shape[-2], a.shape[-1]
    ws = min(int(window_size), h, w)
    if ws % 2 == 0:
        ws = max(1, ws - 1)
    pad = ws // 2

    coords = torch.arange(ws, dtype=torch.float32) - pad
    g1d = torch.exp(-(coords ** 2) / (2.0 * (1.5 ** 2)))
    g1d = g1d / g1d.sum()
    kernel = (g1d[:, None] * g1d[None, :]).view(1, 1, ws, ws).expand(3, 1, ws, ws).contiguous()

    def _blur(x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), kernel, groups=3)

    mu_a = _blur(a)
    mu_b = _blur(b)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sig_a2 = (_blur(a * a) - mu_a2).clamp_min(0.0)
    sig_b2 = (_blur(b * b) - mu_b2).clamp_min(0.0)
    sig_ab = _blur(a * b) - mu_ab

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)) / (
        (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2) + 1e-12
    )
    ssim_hw = ssim_map.mean(dim=1)[0].numpy()  # [H, W]

    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.any():
            return float(np.clip(ssim_hw[m].mean(), -1.0, 1.0))
    return float(np.clip(ssim_hw.mean(), -1.0, 1.0))


def _pil_to_01_tensor(img: Image.Image, size: int, device: str) -> torch.Tensor:
    arr = np.array(img.convert("RGB").resize((size, size), Image.LANCZOS), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


@torch.no_grad()
def evaluate_g1_mask_fidelity(
    normal_pils: Sequence[Image.Image],
    gen_pils: Sequence[Image.Image],
    masks: Sequence[np.ndarray],
    *,
    ruler: Any | None = None,
    ref_bank: list[torch.Tensor] | None = None,
    ruler_size: int = 518,
    eval_size: int = 256,
    ring_px: int = 8,
) -> dict[str, float]:
    """G1: Zero-drift outside-mask fidelity + boundary-ring drift + inside defect jump."""
    if not (len(normal_pils) == len(gen_pils) == len(masks) and len(normal_pils) > 0):
        raise ValueError("normal_pils, gen_pils, masks must have identical non-zero length")

    out_mses, out_ssims, out_l1s, out_maxs = [], [], [], []
    ring_mses, ring_l1s, ring_maxs = [], [], []
    in_l1s = []
    dino_before, dino_after, dino_out_drift = [], [], []

    for n_pil, g_pil, m_raw in zip(normal_pils, gen_pils, masks):
        n_arr = np.array(n_pil.convert("RGB").resize((eval_size, eval_size), Image.LANCZOS), dtype=np.float32) / 255.0
        g_arr = np.array(g_pil.convert("RGB").resize((eval_size, eval_size), Image.LANCZOS), dtype=np.float32) / 255.0
        m = (np.asarray(m_raw) > 0.5)
        if m.shape != (eval_size, eval_size):
            m = cv2.resize(m.astype(np.uint8), (eval_size, eval_size), interpolation=cv2.INTER_NEAREST) > 0
        bg = ~m

        if bg.any():
            diff_bg = g_arr[bg] - n_arr[bg]
            out_mses.append(float(np.mean(diff_bg ** 2)))
            out_l1s.append(float(np.mean(np.abs(diff_bg))))
            out_maxs.append(float(np.max(np.abs(diff_bg))))
            out_ssims.append(compute_masked_ssim(n_arr, g_arr, mask=bg))

        if m.any():
            in_l1s.append(float(np.mean(np.abs(g_arr[m] - n_arr[m]))))
            if ring_px > 0 and bg.any():
                k_ring = max(3, 2 * int(ring_px) + 1)
                dil = cv2.dilate(m.astype(np.uint8), np.ones((k_ring, k_ring), np.uint8), iterations=1) > 0
                ring = dil & bg
                if ring.any():
                    diff_r = g_arr[ring] - n_arr[ring]
                    ring_mses.append(float(np.mean(diff_r ** 2)))
                    ring_l1s.append(float(np.mean(np.abs(diff_r))))
                    ring_maxs.append(float(np.max(np.abs(diff_r))))

        if ruler is not None and ref_bank is not None:
            dev = getattr(ruler, "device", "cpu")
            tn = _pil_to_01_tensor(n_pil, ruler_size, dev)
            tg = _pil_to_01_tensor(g_pil, ruler_size, dev)
            rn = ruler.compare_with_bank(tn, ref_bank).anomaly_map  # [1, Hp, Wp]
            rg = ruler.compare_with_bank(tg, ref_bank).anomaly_map
            hp, wp = rn.shape[-2], rn.shape[-1]
            m_t = torch.from_numpy(m.astype(np.float32))[None, None]
            m_p = (F.interpolate(m_t, size=(hp, wp), mode="area")[0, 0] > 0.05).to(rn.device)
            if m_p.any():
                dino_before.append(float(rn[0][m_p].mean().item()))
                dino_after.append(float(rg[0][m_p].mean().item()))
            bg_p = ~m_p
            if bg_p.any():
                dino_out_drift.append(float((rg[0][bg_p] - rn[0][bg_p]).abs().mean().item()))

    mean_out_mse = float(np.mean(out_mses)) if out_mses else float("nan")
    mean_ring_mse = float(np.mean(ring_mses)) if ring_mses else float("nan")
    mean_db = float(np.mean(dino_before)) if dino_before else float("nan")
    mean_da = float(np.mean(dino_after)) if dino_after else float("nan")
    return {
        "outside_psnr_db": round(_mse_to_psnr(mean_out_mse), 2) if math.isfinite(mean_out_mse) else float("nan"),
        "outside_ssim": round(float(np.mean(out_ssims)), 5) if out_ssims else float("nan"),
        "outside_l1": float(np.mean(out_l1s)) if out_l1s else float("nan"),
        "outside_max_abs_diff": float(np.max(out_maxs)) if out_maxs else float("nan"),
        "boundary_ring_psnr_db": round(_mse_to_psnr(mean_ring_mse), 2) if math.isfinite(mean_ring_mse) else float("nan"),
        "boundary_ring_l1": float(np.mean(ring_l1s)) if ring_l1s else float("nan"),
        "boundary_ring_max_abs_diff": float(np.max(ring_maxs)) if ring_maxs else float("nan"),
        "inside_visual_l1": float(np.mean(in_l1s)) if in_l1s else float("nan"),
        "dino_before_inside": mean_db,
        "dino_after_inside": mean_da,
        "dino_defect_jump": (mean_da - mean_db) if (math.isfinite(mean_da) and math.isfinite(mean_db)) else float("nan"),
        "dino_outside_drift": float(np.mean(dino_out_drift)) if dino_out_drift else float("nan"),
    }


# ---------------------------------------------------------------------------
# G2: Realism (FD-DINOv2) & Intra-Class Diversity (IC-Diversity)
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_multilayer_defect_features(
    ruler: Any,
    images: Sequence[Image.Image],
    masks: Sequence[np.ndarray] | None = None,
    *,
    ruler_size: int = 518,
    batch_size: int = 8,
) -> np.ndarray:
    """Extract multi-layer frozen DINOv2-L global + defect-ROI pooled features `[N, D]`."""
    dev = getattr(ruler, "device", "cpu")
    feats: list[np.ndarray] = []
    n = len(images)
    for start in range(0, n, max(1, int(batch_size))):
        end = min(n, start + max(1, int(batch_size)))
        batch_t = torch.cat([_pil_to_01_tensor(im, ruler_size, dev) for im in images[start:end]], dim=0)
        grids = ruler.extract_patch_grid(batch_t)  # list of [B, D, Hp, Wp]

        for bi in range(end - start):
            idx = start + bi
            m_arr = masks[idx] if (masks is not None and idx < len(masks)) else None
            layer_vecs: list[torch.Tensor] = []
            for g in grids:
                g_i = g[bi].float()  # [D, Hp, Wp]
                hp, wp = g_i.shape[-2], g_i.shape[-1]
                global_vec = F.normalize(g_i.mean(dim=(1, 2)), dim=0)
                if m_arr is not None and (np.asarray(m_arr) > 0.5).any():
                    m_t = torch.from_numpy((np.asarray(m_arr) > 0.5).astype(np.float32))[None, None]
                    w_p = F.interpolate(m_t, size=(hp, wp), mode="area")[0, 0].to(g_i.device)
                    if w_p.sum() > 1e-4:
                        roi_vec = F.normalize((g_i * w_p[None]).sum(dim=(1, 2)) / w_p.sum(), dim=0)
                    else:
                        roi_vec = global_vec
                    layer_vecs.append(torch.cat([global_vec, roi_vec], dim=0))
                else:
                    layer_vecs.append(torch.cat([global_vec, global_vec], dim=0))
            full_vec = F.normalize(torch.cat(layer_vecs, dim=0), dim=0)
            feats.append(full_vec.cpu().numpy().astype(np.float64))
    return np.stack(feats, axis=0) if feats else np.zeros((0, 0), dtype=np.float64)


def compute_fd_dinov2(
    real_feats: np.ndarray,
    gen_feats: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute Fréchet Distance (`FD-DINOv2`) between real and generated feature distributions.

    Uses the exact Sylvester/SVD identity `Tr((Σ_r Σ_g)^{1/2}) = Σ σ_i(X_r X_g^T)` when
    `max(N_r, N_g) < D`, avoiding `O(D^3)` dense `sqrtm` on high-dimensional multi-layer
    DINOv2 features (e.g. D=8192) with zero regularization distortion.
    """
    _ = eps  # kept in signature for backwards compatibility
    rf = np.asarray(real_feats, dtype=np.float64)
    gf = np.asarray(gen_feats, dtype=np.float64)
    if rf.ndim != 2 or gf.ndim != 2 or rf.shape[0] == 0 or gf.shape[0] == 0:
        return float("nan")
    if rf.shape[1] != gf.shape[1]:
        raise ValueError(f"Feature dim mismatch: real={rf.shape} vs gen={gf.shape}")

    mu_r = rf.mean(axis=0)
    mu_g = gf.mean(axis=0)
    diff = mu_r - mu_g
    mean_sq = float(diff.dot(diff))
    n_r, d = rf.shape
    n_g = gf.shape[0]
    if n_r < 2 or n_g < 2:
        return max(0.0, mean_sq)

    x_r = (rf - mu_r) / math.sqrt(float(n_r - 1))
    x_g = (gf - mu_g) / math.sqrt(float(n_g - 1))
    tr_r = float(np.sum(x_r * x_r))
    tr_g = float(np.sum(x_g * x_g))

    if max(n_r, n_g) < d:
        svals = np.linalg.svd(x_r @ x_g.T, compute_uv=False)
        tr_covmean = float(np.sum(svals))
    else:
        cov_r = x_r.T @ x_r
        cov_g = x_g.T @ x_g
        vals_r, vecs_r = np.linalg.eigh(cov_r)
        sqrt_r = (vecs_r * np.sqrt(np.clip(vals_r, 0.0, None))) @ vecs_r.T
        mid = sqrt_r @ cov_g @ sqrt_r
        mid = 0.5 * (mid + mid.T)
        vals_m = np.linalg.eigvalsh(mid)
        tr_covmean = float(np.sum(np.sqrt(np.clip(vals_m, 0.0, None))))

    fd = mean_sq + tr_r + tr_g - 2.0 * tr_covmean
    return float(max(0.0, fd))


def compute_ic_diversity(gen_feats: np.ndarray) -> float:
    """Intra-Class Pairwise Diversity (`IC-Diversity`): mean pairwise cosine distance `1 - cos(f_i, f_j)`."""
    gf = np.asarray(gen_feats, dtype=np.float64)
    if gf.ndim != 2 or gf.shape[0] < 2:
        return float("nan")
    norms = np.linalg.norm(gf, axis=1, keepdims=True)
    unit = gf / np.clip(norms, 1e-12, None)
    sim = np.clip(unit @ unit.T, -1.0, 1.0)
    n = gf.shape[0]
    triu_i, triu_j = np.triu_indices(n, k=1)
    dists = 1.0 - sim[triu_i, triu_j]
    return float(np.mean(dists))


# ---------------------------------------------------------------------------
# G3: Downstream "Synthetic Train -> Real Test" TinyUNet Segmentation Benchmark
# ---------------------------------------------------------------------------


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        gn = min(8, out_ch)
        while out_ch % gn != 0 and gn > 1:
            gn -= 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyUNet(nn.Module):
    """Lightweight deterministic PyTorch UNet for G3 downstream synthetic->real segmentation utility."""

    def __init__(self, in_ch: int = 3, base_ch: int = 32) -> None:
        super().__init__()
        self.enc1 = _ConvBlock(in_ch, base_ch)
        self.enc2 = _ConvBlock(base_ch, base_ch * 2)
        self.bottleneck = _ConvBlock(base_ch * 2, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = _ConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = _ConvBlock(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        b = self.bottleneck(F.max_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)[:, 0]


def _find_cached_resnet18_weights(explicit_path: str | Path | None = None) -> Path | None:
    """Locate local ResNet18 checkpoint without triggering network downloads."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.is_file():
            raise FileNotFoundError(f"Specified --resnet-weights file not found: {p}")
        return p
    hub_ckpt_dir = Path(torch.hub.get_dir()) / "checkpoints"
    if hub_ckpt_dir.is_dir():
        matches = sorted(hub_ckpt_dir.glob("resnet18-*.pth"))
        if matches:
            return matches[0]
    return None


class ResNet18UNet(nn.Module):
    """Literature-aligned ResNet18-UNet segmentation backbone for G3 downstream evaluation (256x256).

    Loads pretrained ImageNet weights from `--resnet-weights` or local torch hub cache when
    present; gracefully falls back to random init with a clear log notice when offline/uncached.
    """

    def __init__(self, resnet_weights: str | Path | None = None) -> None:
        super().__init__()
        from torchvision.models import resnet18

        enc = resnet18(weights=None)
        self.pretrained_loaded = False
        self.weights_source = "random_init"

        ckpt_path = _find_cached_resnet18_weights(resnet_weights)
        if ckpt_path is not None:
            raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
            enc.load_state_dict(sd, strict=False)
            self.pretrained_loaded = True
            self.weights_source = str(ckpt_path)
        else:
            print(
                "[G3] ResNet18 pretrained weights not found in local cache; using random init "
                "(pass `--resnet-weights <path>` to load local ImageNet weights).",
                file=sys.stderr,
                flush=True,
            )

        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # 64ch, H/2
        self.pool = enc.maxpool                                  # 64ch, H/4
        self.enc1 = enc.layer1                                   # 64ch, H/4
        self.enc2 = enc.layer2                                   # 128ch, H/8
        self.enc3 = enc.layer3                                   # 256ch, H/16
        self.enc4 = enc.layer4                                   # 512ch, H/32

        self.dec4 = _ConvBlock(512 + 256, 256)
        self.dec3 = _ConvBlock(256 + 128, 128)
        self.dec2 = _ConvBlock(128 + 64, 64)
        self.dec1 = _ConvBlock(64 + 64, 64)
        self.out_conv = _ConvBlock(64, 32)
        self.head = nn.Conv2d(32, 1, kernel_size=1)

    def encoder_parameters(self) -> list[nn.Parameter]:
        mods = (self.stem, self.enc1, self.enc2, self.enc3, self.enc4)
        return [p for m in mods for p in m.parameters()]

    def decoder_parameters(self) -> list[nn.Parameter]:
        mods = (self.dec4, self.dec3, self.dec2, self.dec1, self.out_conv, self.head)
        return [p for m in mods for p in m.parameters()]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_hw = (x.shape[-2], x.shape[-1])
        xn = (x - self.im_mean.to(device=x.device, dtype=x.dtype)) / self.im_std.to(device=x.device, dtype=x.dtype)
        s0 = self.stem(xn)           # H/2, 64
        e1 = self.enc1(self.pool(s0))  # H/4, 64
        e2 = self.enc2(e1)           # H/8, 128
        e3 = self.enc3(e2)           # H/16, 256
        e4 = self.enc4(e3)           # H/32, 512

        d4 = self.dec4(torch.cat([F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))
        up = F.interpolate(d1, size=orig_hw, mode="bilinear", align_corners=False)
        return self.head(self.out_conv(up))[:, 0]


def _seg_bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = logits.sigmoid().flatten(1)
    t_flat = target.flatten(1)
    nonempty = t_flat.amax(1) > 0.5
    if nonempty.any():
        p_ne, t_ne = prob[nonempty], t_flat[nonempty]
        dice = 1.0 - (2.0 * (p_ne * t_ne).sum(1) + 1.0) / (p_ne.sum(1) + t_ne.sum(1) + 1.0)
        return bce + dice.mean()
    return bce


def _pack_pil_tensors(images: Sequence[Image.Image], size: int) -> torch.Tensor:
    arrs = [
        np.array(im.convert("RGB").resize((size, size), Image.LANCZOS), dtype=np.float32) / 255.0
        for im in images
    ]
    return torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2)  # [N, 3, S, S]


def _pack_mask_tensors(masks: Sequence[np.ndarray], size: int) -> torch.Tensor:
    arrs = []
    for m in masks:
        arr = (np.asarray(m) > 0.5).astype(np.uint8)
        if arr.shape != (size, size):
            arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_NEAREST)
        arrs.append((arr > 0).astype(np.float32))
    return torch.from_numpy(np.stack(arrs, axis=0))  # [N, S, S]


def train_and_eval_downstream_unet(
    train_images: Sequence[Image.Image],
    train_masks: Sequence[np.ndarray],
    test_images: Sequence[Image.Image],
    test_masks: Sequence[np.ndarray],
    test_labels: Sequence[int],
    *,
    img_size: int = 128,
    base_ch: int = 32,
    epochs: int = 25,
    batch_size: int = 8,
    lr: float = 1e-3,
    topk_frac: float = 0.005,
    backbone: str = "tiny_unet",
    resnet_weights: str | Path | None = None,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, float]:
    """Deterministically train `TinyUNet` or `ResNet18UNet` on `(train_images, train_masks)` and score unseen real test set."""
    if len(train_images) == 0 or len(test_images) == 0:
        raise ValueError("train_images and test_images must be non-empty")

    bb = str(backbone).lower()
    if bb not in ("tiny_unet", "resnet18_unet"):
        raise ValueError(f"Unsupported g3 backbone={backbone!r}; expected 'tiny_unet' or 'resnet18_unet'")

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    x_tr = _pack_pil_tensors(train_images, img_size)
    y_tr = _pack_mask_tensors(train_masks, img_size)
    x_te = _pack_pil_tensors(test_images, img_size)
    y_te_np = (_pack_mask_tensors(test_masks, img_size).numpy() > 0.5)
    lbl_np = np.asarray(test_labels, dtype=np.uint8)

    if bb == "resnet18_unet":
        model: nn.Module = ResNet18UNet(resnet_weights=resnet_weights).to(device)
        enc_lr = lr * 0.25 if model.pretrained_loaded else lr
        opt = torch.optim.AdamW(
            [
                {"params": model.encoder_parameters(), "lr": enc_lr},
                {"params": model.decoder_parameters(), "lr": lr},
            ],
            weight_decay=1e-4,
        )
    else:
        model = TinyUNet(in_ch=3, base_ch=base_ch).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)

    n_tr = x_tr.shape[0]
    bs = min(max(1, int(batch_size)), n_tr)
    model.train()
    if bs == 1:
        # BatchNorm2d (inside ResNet18 encoder) requires >1 spatial/batch element per channel in train mode
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()
    for _ in range(int(epochs)):
        perm = torch.randperm(n_tr, generator=gen)
        for s in range(0, n_tr, bs):
            idx = perm[s:s + bs]
            if idx.numel() == 1 and n_tr > 1:
                continue
            xb = x_tr[idx].to(device)
            yb = y_tr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = _seg_bce_dice_loss(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, x_te.shape[0], max(1, int(batch_size))):
            xb = x_te[s:s + max(1, int(batch_size))].to(device)
            prob = model(xb).sigmoid().cpu().numpy()
            preds.append(prob)
    pred_maps = np.concatenate(preds, axis=0)  # [N_te, S, S]
    img_scores = topk_image_score(pred_maps, frac=topk_frac)
    metrics = category_metrics(lbl_np, y_te_np, pred_maps, image_scores=img_scores)
    return metrics


# ---------------------------------------------------------------------------
# G4: High-Resolution Visual Comparison Strip
# ---------------------------------------------------------------------------


def save_g4_comparison_panel(
    out_path: Path,
    normal_pil: Image.Image,
    mask: np.ndarray,
    method_images: Mapping[str, Image.Image],
    *,
    panel_size: int = 256,
) -> Path:
    """Save labeled comparison strip: `[Normal | Target Mask | CutPaste | Perlin | Base SenseNova | FIXPOINT Inject]`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header_h = 28
    sz = int(panel_size)

    m_u8 = ((np.asarray(mask) > 0.5).astype(np.uint8) * 255)
    mask_rgb = Image.fromarray(np.stack([m_u8, m_u8, m_u8], axis=-1), mode="RGB").resize((sz, sz), Image.NEAREST)

    ordered_labels = [
        ("Normal", normal_pil.convert("RGB").resize((sz, sz), Image.LANCZOS)),
        ("Target Mask", mask_rgb),
    ]
    nice_names = {
        "cutpaste": "CutPaste",
        "perlin": "Perlin (DRAEM)",
        "base_sensenova": "Base SenseNova",
        "fixpoint_inject": "FIXPOINT Inject",
    }
    for key, img in method_images.items():
        ordered_labels.append((nice_names.get(key, key), img.convert("RGB").resize((sz, sz), Image.LANCZOS)))

    canvas = Image.new("RGB", (sz * len(ordered_labels), sz + header_h), color=(24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for idx, (title, tile) in enumerate(ordered_labels):
        x0 = idx * sz
        canvas.paste(tile, (x0, header_h))
        draw.text((x0 + 8, 6), title, fill=(245, 245, 245))
    canvas.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# End-to-End Generation Suite Runner
# ---------------------------------------------------------------------------


def _macro_average(per_cat: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    keys = sorted({k for v in per_cat.values() for k in v})
    out: dict[str, float] = {}
    for k in keys:
        vals = [float(v[k]) for v in per_cat.values() if k in v and math.isfinite(float(v[k]))]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def evaluate_generation_suite(
    by_cat: Mapping[str, Sequence[GenSample]],
    *,
    methods: Sequence[str] = ("cutpaste", "perlin", "base_sensenova", "fixpoint_inject"),
    include_real_oracle: bool = True,
    adapter: Any | None = None,
    ruler: Any | None = None,
    num_gen_per_cat: int = 16,
    max_test_per_cat: int = 40,
    num_ode_steps: int = 20,
    cfg_scale: float = 3.5,
    target_pixels: int = 512 * 512,
    eval_size: int = 256,
    ruler_size: int = 518,
    unet_size: int = 128,
    unet_epochs: int = 25,
    unet_base_ch: int = 32,
    g3_backbone: str = "tiny_unet",
    g3_img_size: int | None = None,
    resnet_weights: str | Path | None = None,
    unclamped: bool = False,
    feather_px: int = 4,
    same_weight_keep: bool = False,
    cycle_verify_k: int = 1,
    cycle_verify_t_grid: Sequence[float] = (0.45,),
    cycle_verify_num_noise: int = 1,
    cycle_verify_use_und: bool = False,
    cycle_min_support_ratio: float = 0.35,
    cycle_min_in_mask_energy: float = 0.015,
    topk_frac: float = 0.005,
    visual_dir: Path | None = None,
    visual_per_cat: int = 3,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Run full G1 + G2 + G3 + G4 generation evaluation across all categories & methods."""
    t0 = time.time()
    active_methods = list(methods)
    if any(m in ("base_sensenova", "fixpoint_inject") for m in active_methods) and adapter is None:
        raise ValueError("SenseNova adapter is required when evaluating 'base_sensenova' or 'fixpoint_inject'")
    if int(cycle_verify_k) < 1:
        raise ValueError(f"cycle_verify_k must be >= 1, got {cycle_verify_k}")

    eff_g3_backbone = str(g3_backbone).lower()
    if eff_g3_backbone not in ("tiny_unet", "resnet18_unet"):
        raise ValueError(f"Unsupported g3_backbone={g3_backbone!r}; expected 'tiny_unet' or 'resnet18_unet'")
    eff_g3_size = int(g3_img_size) if g3_img_size is not None else (256 if eff_g3_backbone == "resnet18_unet" else int(unet_size))
    eff_cycle_k = int(cycle_verify_k)

    g1_per_cat: dict[str, dict[str, dict[str, float]]] = {m: {} for m in active_methods}
    g2_per_cat: dict[str, dict[str, dict[str, float]]] = {m: {} for m in active_methods}
    g3_methods = active_methods + (["real_oracle"] if include_real_oracle else [])
    g3_per_cat: dict[str, dict[str, dict[str, float]]] = {m: {} for m in g3_methods}
    visual_paths: list[str] = []
    cycle_records_by_cat: dict[str, list[dict[str, Any]]] = {}

    for cat, items in sorted(by_cat.items()):
        train_normals = [s for s in items if s.split == "train" and s.label == 0]
        test_normals = [s for s in items if s.split == "test" and s.label == 0]
        test_anoms = [s for s in items if s.split == "test" and s.label == 1]
        if not train_normals or not test_anoms or not test_normals:
            continue

        rng = random.Random(f"gen-{cat}-{seed}")
        np_seed = int.from_bytes(hashlib.blake2b(f"gen-{cat}-{seed}".encode("utf-8"), digest_size=4).digest(), "little")
        np_rng = np.random.default_rng(np_seed)

        # Leak-free disjoint split ALWAYS reserves the same `oracle_anoms` prefix so that
        # `--no-real-oracle` only skips training the oracle UNet and NEVER shifts `eval_anoms`
        # (guaranteeing 100% identical G2/G3 test splits across all methods and external baselines).
        anoms_shuffled = list(test_anoms)
        rng.shuffle(anoms_shuffled)
        if len(anoms_shuffled) >= 4:
            split_k = max(2, min(num_gen_per_cat, len(anoms_shuffled) // 2))
            oracle_anoms = anoms_shuffled[:split_k] if include_real_oracle else []
            eval_anoms = anoms_shuffled[split_k:]
        else:
            oracle_anoms = []
            eval_anoms = anoms_shuffled

        if len(eval_anoms) > max_test_per_cat // 2:
            eval_anoms = eval_anoms[: max_test_per_cat // 2]
        eval_norms = rng.sample(test_normals, min(len(test_normals), max(len(eval_anoms), max_test_per_cat // 2)))
        eval_test = eval_anoms + eval_norms

        # Load unseen real test images/masks ONCE per category
        eval_test_pils = [s.image_loader() for s in eval_test]
        eval_test_masks = [s.mask_loader(eval_size, eval_size) for s in eval_test]
        eval_test_labels = [s.label for s in eval_test]

        # Build DINOv2 reference bank & real anomaly features for G1 + G2
        ref_bank = None
        real_anom_feats = None
        if ruler is not None:
            ref_pick = rng.sample(train_normals, min(len(train_normals), 4))
            ref_tensors = torch.cat([_pil_to_01_tensor(s.image_loader(), ruler_size, getattr(ruler, "device", device)) for s in ref_pick], dim=0)
            ref_bank = ruler.encode_reference_bank(ref_tensors)
            real_anom_pils = [s.image_loader() for s in eval_anoms]
            real_anom_masks = [s.mask_loader(eval_size, eval_size) for s in eval_anoms]
            real_anom_feats = extract_multilayer_defect_features(ruler, real_anom_pils, real_anom_masks, ruler_size=ruler_size)

        # Prepare paired `(normal_pil, mask, inject_prompt)` tasks shared identically by all 4 generators!
        n_gen = max(2, int(num_gen_per_cat))
        base_normals: list[Image.Image] = []
        target_masks: list[np.ndarray] = []
        inject_prompts: list[str] = []
        for gi in range(n_gen):
            n_sample = train_normals[gi % len(train_normals)]
            n_pil = n_sample.image_loader()
            mask_bool, defect_desc = generate_procedural_target_mask(n_pil, np_rng)
            prompt = DEFAULT_INJECT_PROMPT_TPL.format(defect_desc=defect_desc, category=cat.replace("_", " "))
            base_normals.append(n_pil)
            target_masks.append(mask_bool)
            inject_prompts.append(prompt)

        # Generate paired defects across all active methods (100% of n_gen samples ALWAYS retained!)
        generated_by_method: dict[str, list[Image.Image]] = {m: [] for m in active_methods}
        cat_cycle_recs: list[dict[str, Any]] = []
        for gi in range(n_gen):
            n_pil = base_normals[gi]
            m_bool = target_masks[gi]
            prompt = inject_prompts[gi]
            for method in active_methods:
                if method == "cutpaste":
                    gen_pil = generate_cutpaste_defect(n_pil, m_bool, rng)
                elif method == "perlin":
                    gen_pil = generate_perlin_defect(n_pil, m_bool, np_rng)
                elif method == "base_sensenova":
                    gen_pil = generate_sensenova_inject(
                        adapter, n_pil, m_bool, prompt,
                        num_steps=num_ode_steps, cfg_scale=cfg_scale,
                        target_pixels=target_pixels, seed=seed * 1000 + gi,
                        disable_adapter=True,
                        unclamped=unclamped,
                        feather_px=feather_px,
                        same_weight_keep=False,
                    )
                elif method == "fixpoint_inject":
                    gen_pil, cv_stat = select_cycle_verified_injection(
                        adapter,
                        n_pil,
                        m_bool,
                        prompt,
                        cycle_verify_k=eff_cycle_k,
                        num_steps=num_ode_steps,
                        cfg_scale=cfg_scale,
                        target_pixels=target_pixels,
                        base_seed=seed * 1000 + gi,
                        disable_adapter=False,
                        unclamped=unclamped,
                        feather_px=feather_px,
                        same_weight_keep=same_weight_keep,
                        cycle_t_grid=cycle_verify_t_grid,
                        cycle_num_noise=cycle_verify_num_noise,
                        cycle_use_und=cycle_verify_use_und,
                        cycle_min_support_ratio=cycle_min_support_ratio,
                        cycle_min_in_mask_energy=cycle_min_in_mask_energy,
                    )
                    cat_cycle_recs.append(cv_stat)
                else:
                    raise ValueError(f"Unknown generation method: {method}")
                generated_by_method[method].append(gen_pil)

            # G4: Visual comparison strip
            if visual_dir is not None and gi < visual_per_cat:
                panel_imgs = {m: generated_by_method[m][gi] for m in active_methods}
                p_out = save_g4_comparison_panel(
                    visual_dir / f"{cat}_sample_{gi:02d}.png",
                    n_pil,
                    m_bool,
                    panel_imgs,
                    panel_size=eval_size,
                )
                visual_paths.append(str(p_out))

        if cat_cycle_recs:
            cycle_records_by_cat[cat] = cat_cycle_recs

        # G1, G2, G3 evaluation per method (strictly 100% of n_gen samples — zero hard-example dropping!)
        zero_masks_tr = [np.zeros((eval_size, eval_size), dtype=bool) for _ in range(n_gen)]
        for method in active_methods:
            gen_list = generated_by_method[method]
            assert len(gen_list) == n_gen, (
                f"Sample count integrity violated for {method}/{cat}: {len(gen_list)} != {n_gen}"
            )
            g1_per_cat[method][cat] = evaluate_g1_mask_fidelity(
                base_normals,
                gen_list,
                target_masks,
                ruler=ruler,
                ref_bank=ref_bank,
                ruler_size=ruler_size,
                eval_size=eval_size,
            )
            if ruler is not None and real_anom_feats is not None:
                gen_feats = extract_multilayer_defect_features(ruler, gen_list, target_masks, ruler_size=ruler_size)
                g2_per_cat[method][cat] = {
                    "fd_dinov2": compute_fd_dinov2(real_anom_feats, gen_feats),
                    "ic_diversity": compute_ic_diversity(gen_feats),
                }
            else:
                g2_per_cat[method][cat] = {"fd_dinov2": float("nan"), "ic_diversity": float("nan")}

            # G3: Train downstream segmentation model (TinyUNet or ResNet18UNet) on normal + synthetic defects
            tr_imgs = list(base_normals) + list(gen_list)
            tr_masks = zero_masks_tr + [m.astype(bool) for m in target_masks]
            g3_per_cat[method][cat] = train_and_eval_downstream_unet(
                tr_imgs,
                tr_masks,
                eval_test_pils,
                eval_test_masks,
                eval_test_labels,
                img_size=eff_g3_size,
                base_ch=unet_base_ch,
                epochs=unet_epochs,
                topk_frac=topk_frac,
                backbone=eff_g3_backbone,
                resnet_weights=resnet_weights,
                device=device,
                seed=seed,
            )

        # G3 Real-Defect Oracle (disjoint from eval_test!)
        if include_real_oracle and oracle_anoms:
            o_imgs = [s.image_loader() for s in oracle_anoms]
            o_masks = [s.mask_loader(eval_size, eval_size) for s in oracle_anoms]
            o_norms = base_normals[: len(o_imgs)]
            o_zmasks = [np.zeros((eval_size, eval_size), dtype=bool) for _ in range(len(o_norms))]
            g3_per_cat["real_oracle"][cat] = train_and_eval_downstream_unet(
                o_norms + o_imgs,
                o_zmasks + o_masks,
                eval_test_pils,
                eval_test_masks,
                eval_test_labels,
                img_size=eff_g3_size,
                base_ch=unet_base_ch,
                epochs=unet_epochs,
                topk_frac=topk_frac,
                backbone=eff_g3_backbone,
                resnet_weights=resnet_weights,
                device=device,
                seed=seed,
            )

        print(
            f"[gen-suite] cat={cat} elapsed={time.time() - t0:.1f}s "
            + " ".join(
                f"{m}(psnr={g1_per_cat[m][cat]['outside_psnr_db']:.1f},fd={g2_per_cat[m][cat]['fd_dinov2']:.4f},pAP={g3_per_cat[m][cat]['pixel_ap']:.3f})"
                for m in active_methods
            ),
            flush=True,
        )

    # Aggregate honest cycle-verification telemetry (always reported cleanly)
    all_cv = [rec for recs in cycle_records_by_cat.values() for rec in recs]
    total_cv_samples = len(all_cv)
    total_cv_cands = sum(int(r["num_candidates"]) for r in all_cv)
    total_cv_passed = sum(int(r["num_passed"]) for r in all_cv)
    total_cv_any_pass = sum(1 for r in all_cv if r["any_passed"])
    total_cv_resel = sum(1 for r in all_cv if r["reselected"])
    total_cv_time = sum(float(r["verify_elapsed_s"]) for r in all_cv)

    cycle_per_cat_summary: dict[str, dict[str, Any]] = {}
    for cat, recs in sorted(cycle_records_by_cat.items()):
        c_s = len(recs)
        c_c = sum(int(r["num_candidates"]) for r in recs)
        c_p = sum(int(r["num_passed"]) for r in recs)
        c_ap = sum(1 for r in recs if r["any_passed"])
        c_rs = sum(1 for r in recs if r["reselected"])
        c_t = sum(float(r["verify_elapsed_s"]) for r in recs)
        entry_c: dict[str, Any] = {
            "num_samples": c_s,
            "num_candidates": c_c,
            "candidate_pass_rate": (float(c_p) / float(c_c)) if (eff_cycle_k > 1 and c_c > 0) else None,
            "sample_any_pass_rate": (float(c_ap) / float(c_s)) if (eff_cycle_k > 1 and c_s > 0) else None,
            "reselect_rate": (float(c_rs) / float(c_s)) if (eff_cycle_k > 1 and c_s > 0) else 0.0,
            "verify_elapsed_s": round(c_t, 4),
        }
        if eff_cycle_k > 1 and c_s > 0:
            entry_c["mean_selected_score"] = float(np.mean([r["selected_score"] for r in recs]))
            entry_c["mean_selected_support_ratio"] = float(np.mean([r["selected_support_ratio"] for r in recs]))
            entry_c["mean_selected_repair_recovery"] = float(np.mean([r["selected_repair_recovery"] for r in recs]))
        cycle_per_cat_summary[cat] = entry_c

    cycle_verify_report: dict[str, Any] = {
        "cycle_verify_k": eff_cycle_k,
        "enabled": bool(eff_cycle_k > 1),
        "use_und_logit": bool(cycle_verify_use_und),
        "t_grid": [float(t) for t in cycle_verify_t_grid],
        "num_noise": int(cycle_verify_num_noise),
        "min_support_ratio": float(cycle_min_support_ratio),
        "min_in_mask_energy": float(cycle_min_in_mask_energy),
        "total_samples": total_cv_samples,
        "total_candidates": total_cv_cands,
        "dropped_samples": 0,  # Hard invariant: 100% of samples enter G1/G2/G3
        "candidate_pass_rate": (float(total_cv_passed) / float(total_cv_cands)) if (eff_cycle_k > 1 and total_cv_cands > 0) else None,
        "sample_any_pass_rate": (float(total_cv_any_pass) / float(total_cv_samples)) if (eff_cycle_k > 1 and total_cv_samples > 0) else None,
        "reselect_rate": (float(total_cv_resel) / float(total_cv_samples)) if (eff_cycle_k > 1 and total_cv_samples > 0) else 0.0,
        "verify_elapsed_s": round(total_cv_time, 4),
        "per_category": cycle_per_cat_summary,
    }

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "methods": active_methods,
        "include_real_oracle": include_real_oracle,
        "g3_backbone": eff_g3_backbone,
        "g3_img_size": eff_g3_size,
        "unclamped": bool(unclamped),
        "feather_px": int(feather_px),
        "same_weight_keep": bool(same_weight_keep),
        "cycle_verify_k": eff_cycle_k,
        "cycle_verify": cycle_verify_report,
        "g1_summary": {m: _macro_average(g1_per_cat[m]) for m in active_methods},
        "g2_summary": {m: _macro_average(g2_per_cat[m]) for m in active_methods},
        "g3_summary": {m: _macro_average(g3_per_cat[m]) for m in g3_methods},
        "g1_per_category": g1_per_cat,
        "g2_per_category": g2_per_cat,
        "g3_per_category": g3_per_cat,
        "g4_visual_panels": visual_paths,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-root", type=Path, default=None, help="Zero-leakage source-domain dev root (e.g. reinad_dev_mvtec)")
    parser.add_argument("--dev-name", type=str, default="reinad_dev_mvtec")
    parser.add_argument("--mmad-dir", type=Path, default=DEFAULT_MMAD_DIR, help="Held-out MMAD zip dir (locked)")
    parser.add_argument("--heldout-dataset", type=str, default=None, help="Locked held-out dataset (mvtec_ad|visa|mvtec_loco|goodsad)")
    parser.add_argument("--allow-heldout-final", action="store_true", help="Explicitly unlock held-out final evaluation")
    parser.add_argument("--categories", type=str, default=None, help="Comma-separated category subset")

    parser.add_argument("--methods", type=str, default="cutpaste,perlin,base_sensenova,fixpoint_inject")
    parser.add_argument("--no-real-oracle", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--sensenova-repo", type=Path, default=None)
    parser.add_argument("--ckpt-dir", type=Path, default=None, help="Trained S2 `_mot_gen` LoRA or UniFlow checkpoint dir")
    parser.add_argument(
        "--peft-adapter",
        type=Path,
        default=None,
        help="Direct path to Pure K=1 `standard_peft_export/` (or parent checkpoint dir) for `fixpoint_inject`.",
    )
    parser.add_argument(
        "--merge-peft",
        action="store_true",
        default=False,
        help="Execute `PeftModel.from_pretrained(...).merge_and_unload()` into base weights (cannot be combined with `base_sensenova` in the same run).",
    )
    parser.add_argument(
        "--same-weight-keep",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pass `same_weight_keep=True` to SenseNova injection CFG (auto-enabled for Pure K=1 / --merge-peft).",
    )
    parser.add_argument("--dinov2-path", type=Path, default=None)

    parser.add_argument("--num-gen-per-cat", type=int, default=16)
    parser.add_argument("--max-test-per-cat", type=int, default=40)
    parser.add_argument("--num-ode-steps", type=int, default=20)
    parser.add_argument("--cfg-scale", type=float, default=3.5)
    parser.add_argument("--target-pixels", type=int, default=512 * 512)
    parser.add_argument("--eval-size", type=int, default=256)
    parser.add_argument("--ruler-size", type=int, default=518)
    parser.add_argument("--unet-size", type=int, default=128)
    parser.add_argument("--unet-epochs", type=int, default=25)
    parser.add_argument("--unet-base-ch", type=int, default=32)
    parser.add_argument(
        "--g3-backbone",
        type=str,
        choices=["tiny_unet", "resnet18_unet"],
        default="tiny_unet",
        help="Downstream G3 segmentation backbone (`tiny_unet` default; `resnet18_unet` for literature-aligned 256x256 oracle)",
    )
    parser.add_argument(
        "--g3-img-size",
        "--g3-size",
        dest="g3_img_size",
        type=int,
        default=None,
        help="Downstream G3 training/eval image size (defaults to 256 for resnet18_unet, or --unet-size for tiny_unet)",
    )
    parser.add_argument(
        "--resnet-weights",
        type=Path,
        default=None,
        help="Optional local path to pretrained resnet18 .pth weights (avoids network downloads; auto-uses torch hub cache if present)",
    )
    parser.add_argument(
        "--unclamped",
        action="store_true",
        default=False,
        help="Disable outside-mask trajectory clamping during SenseNova injection to measure raw unconstrained drift",
    )
    parser.add_argument(
        "--feather-px",
        type=int,
        default=4,
        help="Raised-cosine soft feathering radius (pixels) passed to sample_inject_pil when projected (default: 4)",
    )
    parser.add_argument(
        "--cycle-verify-k",
        type=int,
        default=1,
        help="First-principles injection cycle-reversibility candidate count K (default: 1 = disabled, zero behavior change; K>1 runs blind short-range REPAIR/KEEP self-check and selects best without dropping any sample).",
    )
    parser.add_argument(
        "--cycle-verify-t-grid",
        type=float,
        nargs="+",
        default=[0.45],
        help="Timestep grid for short-range blind REPAIR/KEEP cycle verification (default: [0.45]).",
    )
    parser.add_argument(
        "--cycle-verify-num-noise",
        type=int,
        default=1,
        help="Number of noise draws per timestep during cycle verification (default: 1).",
    )
    parser.add_argument(
        "--cycle-verify-use-und",
        action="store_true",
        default=False,
        help="Include lightweight same-weight `_und` binary confirmation logit on each candidate during cycle verification.",
    )
    parser.add_argument("--cycle-min-support-ratio", type=float, default=0.35)
    parser.add_argument("--cycle-min-in-mask-energy", type=float, default=0.015)
    parser.add_argument("--topk-frac", type=float, default=0.005)
    parser.add_argument("--visual-dir", type=Path, default=None)
    parser.add_argument("--visual-per-cat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    # Hard held-out guard before loading any weights or data!
    try:
        if args.heldout_dataset is not None:
            assert_generation_target_allowed(args.heldout_dataset, args.allow_heldout_final, args.mmad_dir)
        elif args.dev_root is not None:
            assert_generation_target_allowed(args.dev_name, args.allow_heldout_final, args.dev_root)
        else:
            raise SystemExit("Specify either `--dev-root` or `--heldout-dataset` (with `--allow-heldout-final`).")
    except PermissionError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.merge_peft and "base_sensenova" in methods:
        raise SystemExit(
            "REFUSED: `--merge-peft` permanently merges LoRA into base weights, so `base_sensenova` cannot "
            "run via `disable_adapter()` in the same process. Remove `base_sensenova` from `--methods` (or omit `--merge-peft`)."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    zip_store = None
    if args.heldout_dataset is not None:
        by_cat, zip_store = load_heldout_category_samples(
            args.mmad_dir, args.heldout_dataset, args.allow_heldout_final, categories=cats
        )
        dataset_label = args.heldout_dataset
    else:
        by_cat = load_dev_category_samples(args.dev_root, args.dev_name, categories=cats)
        dataset_label = args.dev_name

    adapter = None
    load_meta: dict[str, Any] | None = None
    eff_same_weight_keep = bool(args.same_weight_keep) if args.same_weight_keep is not None else False
    if any(m in ("base_sensenova", "fixpoint_inject") for m in methods):
        if args.model_dir is None or args.sensenova_repo is None:
            raise SystemExit("--model-dir and --sensenova-repo are required for SenseNova generation methods.")
        from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter

        adapter = SenseNovaFixpointAdapter(
            args.model_dir, args.sensenova_repo,
            device=device, dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
        )
        if "fixpoint_inject" in methods:
            load_meta = load_gen_peft_adapter(
                adapter,
                ckpt_dir=args.ckpt_dir,
                peft_adapter=args.peft_adapter,
                merge_peft=args.merge_peft,
            )
            if args.same_weight_keep is None:
                eff_same_weight_keep = bool(load_meta["recommended_same_weight_keep"])

    ruler = None
    if args.dinov2_path is not None:
        from iadu.fixpoint.radio_comparator import FrozenGeometricRuler

        ruler = FrozenGeometricRuler(
            "dinov2", args.dinov2_path, device=device,
            dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
        )

    try:
        report = evaluate_generation_suite(
            by_cat,
            methods=methods,
            include_real_oracle=not args.no_real_oracle,
            adapter=adapter,
            ruler=ruler,
            num_gen_per_cat=args.num_gen_per_cat,
            max_test_per_cat=args.max_test_per_cat,
            num_ode_steps=args.num_ode_steps,
            cfg_scale=args.cfg_scale,
            target_pixels=args.target_pixels,
            eval_size=args.eval_size,
            ruler_size=args.ruler_size,
            unet_size=args.unet_size,
            unet_epochs=args.unet_epochs,
            unet_base_ch=args.unet_base_ch,
            g3_backbone=args.g3_backbone,
            g3_img_size=args.g3_img_size,
            resnet_weights=args.resnet_weights,
            unclamped=args.unclamped,
            feather_px=args.feather_px,
            same_weight_keep=eff_same_weight_keep,
            cycle_verify_k=args.cycle_verify_k,
            cycle_verify_t_grid=args.cycle_verify_t_grid,
            cycle_verify_num_noise=args.cycle_verify_num_noise,
            cycle_verify_use_und=args.cycle_verify_use_und,
            cycle_min_support_ratio=args.cycle_min_support_ratio,
            cycle_min_in_mask_energy=args.cycle_min_in_mask_energy,
            topk_frac=args.topk_frac,
            visual_dir=args.visual_dir,
            visual_per_cat=args.visual_per_cat,
            device=device,
            seed=args.seed,
        )
    finally:
        if zip_store is not None:
            zip_store.close()

    report["dataset"] = dataset_label
    if load_meta is not None:
        report["peft_load_meta"] = load_meta
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({
        "dataset": dataset_label,
        "elapsed_s": report["elapsed_s"],
        "cycle_verify": {
            "k": report["cycle_verify"]["cycle_verify_k"],
            "candidate_pass_rate": report["cycle_verify"]["candidate_pass_rate"],
            "reselect_rate": report["cycle_verify"]["reselect_rate"],
            "verify_elapsed_s": report["cycle_verify"]["verify_elapsed_s"],
        },
        "g1_summary": report["g1_summary"],
        "g2_summary": report["g2_summary"],
        "g3_summary": report["g3_summary"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
