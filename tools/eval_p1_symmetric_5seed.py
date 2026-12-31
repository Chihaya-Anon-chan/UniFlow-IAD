#!/usr/bin/env python3
"""Symmetric 5-Seed Synthesis Evaluation (UniFlow-IAD vs AnomalyAny, MVTec U-13).

Three-phase resumable pipeline with atomic PNG/JSON caching on the exact locked `178a2eb`
MVTec U-13 split (13 categories including `transistor`, 519 test IDs,
`split_ids_sha256 = 09e653d3beea8418c4345e9ba10892740ddf6601e76ebd16d12b86161a4b2045`):

  Phase 0 (`prepare_manifest`):
    CPU-only deterministic split & procedural mask materialization into
    `synth_cache/shared/<cat>/{normal_XXX.png, mask_XXX.png, meta.json}` and
    `synth_cache/manifest.json` (416 total tasks = 13 cats x 32 imgs).

  Phase 1 (`gen_anomalyany`):
    Image-level uniform sharding across 32 workers (8 GPUs x 4 procs/GPU -> 13 imgs/worker,
    zero category-tail skew). Reuses official offline SD1.5 + OpenAI CLIP AnomalyAny pipeline
    and atomically caches `anomalyany_unclamped` and `anomalyany_feathered_px4` (`feather_px=4`).

  Phase 2 (`gen_uniflow`):
    Category-level sharding across 8 GPUs (8 workers). Verifies locked Champion SHA-256
    (`0a2b20e3...f26aad`) with `--merge-peft` and `same_weight_keep=True`, and atomically caches
    `uniflow_k1_in_ode`, `uniflow_k1_unclamped`, and `uniflow_k1_posthoc_feathered`
    (applying the identical `feather_mask_cosine(feather_px=4)` post-hoc compositing).

  Phase 3 (`eval_g123_5seed`):
    Category-level sharding across 8 GPUs reading cached PNGs for ALL 5 arms x 13 categories x
    5 G3 seeds (`42, 43, 44, 45, 46`) with identical `ResNet18-UNet` (256px, 30 epochs) + G1/G2.

  Phase 4 (`merge`):
    Aggregates all 13 categories -> `p1_symmetric_5seed_summary.json` with 5-seed `mean ± std`,
    per-seed macros, paired 13-category deltas + 4000-bootstrap 95% CIs + two-sided Wilcoxon p
    (full precision) + wins/13, and Table 3 G1 Out-PSNR / seed-42 parity checks.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
import types
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
from scipy import stats as scipy_stats
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from iadu.fixpoint.sensenova_adapter import feather_mask_cosine  # noqa: E402
from iadu.fixpoint.train_s2_ddp import DEFAULT_INJECT_PROMPT_TPL  # noqa: E402
from tools.eval_generation_suite import (  # noqa: E402
    DEFAULT_MMAD_DIR,
    _macro_average,
    _pil_to_01_tensor,
    assert_generation_target_allowed,
    compute_fd_dinov2,
    compute_ic_diversity,
    evaluate_g1_mask_fidelity,
    extract_multilayer_defect_features,
    generate_procedural_target_mask,
    generate_sensenova_inject,
    load_gen_peft_adapter,
    load_heldout_category_samples,
    train_and_eval_downstream_unet,
)
from tools.eval_heldout_suite import HELD_OUT_ZIPS, load_heldout_zip  # noqa: E402
from tools.eval_self_diagnosis_repair_closed_loop import compute_adapter_sha256  # noqa: E402

# ---------------------------------------------------------------------------
# Locked Benchmark Constants & Defaults
# ---------------------------------------------------------------------------

MVTEC_U13: tuple[str, ...] = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "transistor",
    "wood",
)
EXPECTED_MVTEC_U13_TEST_IDS = 519
EXPECTED_MVTEC_U13_SPLIT_SHA256 = "09e653d3beea8418c4345e9ba10892740ddf6601e76ebd16d12b86161a4b2045"
EXPECTED_CHAMPION_SHA256 = "0a2b20e3001bd16138d5da7deb52de765341c9f4dc939339c74702de62f26aad"

ALL_5_ARMS: tuple[str, ...] = (
    "anomalyany_feathered_px4",
    "anomalyany_unclamped",
    "uniflow_k1_in_ode",
    "uniflow_k1_posthoc_feathered",
    "uniflow_k1_unclamped",
)
ANOMALYANY_ARMS: tuple[str, ...] = (
    "anomalyany_feathered_px4",
    "anomalyany_unclamped",
)
UNIFLOW_ARMS: tuple[str, ...] = (
    "uniflow_k1_in_ode",
    "uniflow_k1_posthoc_feathered",
    "uniflow_k1_unclamped",
)
G3_METRICS: tuple[str, ...] = (
    "pixel_auroc",
    "pixel_ap",
    "pixel_f1max",
    "aupro30",
    "image_auroc",
    "image_ap",
    "image_f1max",
)
STAT_METRICS: tuple[str, ...] = (
    "pixel_auroc",
    "pixel_ap",
    "aupro30",
    "image_auroc",
    "pixel_f1max",
    "image_ap",
    "image_f1max",
)

_DATA_ROOT = Path("data")
DEFAULT_MODELS_DIR = _DATA_ROOT / "models"
DEFAULT_MODEL_DIR = DEFAULT_MODELS_DIR / "sensenova" / "SenseNova-U1.5-8B-MoT"
DEFAULT_SENSENOVA_REPO = DEFAULT_MODELS_DIR / "ref_code" / "SenseNova-U1"
DEFAULT_PEFT_ADAPTER = (
    _DATA_ROOT / "work" / "ckpts" / "uniflow_v3_1_dapo_armB_s300" / "step_00000015" / "und_lora_adapter"
)
DEFAULT_DINOV2_PATH = DEFAULT_MODELS_DIR / "facebook" / "dinov2-large"
DEFAULT_RESNET_WEIGHTS = DEFAULT_MODELS_DIR / "torchvision" / "resnet18-f37072fd.pth"
DEFAULT_SD15_DIR = DEFAULT_MODELS_DIR / "external_sota" / "stable-diffusion-v1-5"
DEFAULT_OPENAI_DIR = DEFAULT_MODELS_DIR / "openai"
DEFAULT_CLIP_REPO = DEFAULT_MODELS_DIR / "ref_code" / "CLIP"
DEFAULT_ANOMALYANY_REPO = DEFAULT_MODELS_DIR / "ref_code" / "AnomalyAny"

DEFAULT_WORK_ROOT = (
    _DATA_ROOT
    / "work"
    / "final_paper_results"
    / "uniflow_iad_v3_champion"
    / "rebuttal_hardening"
    / "p1_5seed"
)
DEFAULT_REF_IN_ODE_JSON = (
    _DATA_ROOT
    / "work"
    / "final_paper_results"
    / "uniflow_iad_v3_champion"
    / "pillar2_generation"
    / "mvtec_u13_feathered_px4_k1.json"
)
DEFAULT_REF_UNCLAMPED_JSON = (
    _DATA_ROOT
    / "work"
    / "final_paper_results"
    / "uniflow_iad_v3_champion"
    / "pillar2_generation"
    / "mvtec_u13_unclamped_k1.json"
)
DEFAULT_ANOMALYANY_JSON = (
    _DATA_ROOT
    / "work"
    / "final_paper_results"
    / "external_baselines"
    / "anomalyany_pillar2"
    / "mvtec_u13_anomalyany_aligned178a2eb.json"
)


# ---------------------------------------------------------------------------
# Atomic IO, Feathering & Split Hashing
# ---------------------------------------------------------------------------


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_save_png(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}.png")
    img.save(tmp, format="PNG")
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


def soft_feather_composite(
    normal_pil: Image.Image,
    raw_gen_pil: Image.Image,
    mask_bool: np.ndarray,
    feather_px: int = 4,
) -> Image.Image:
    """Bit-exact post-hoc raised-cosine feather compositing (`feather_mask_cosine`)."""
    w, h = normal_pil.size
    gen_r = raw_gen_pil.convert("RGB").resize((w, h), Image.LANCZOS)
    m_pil = Image.fromarray((mask_bool.astype(np.uint8) * 255)).resize((w, h), Image.NEAREST)
    m_t = torch.from_numpy((np.asarray(m_pil) > 0).astype(np.float32))
    alpha = feather_mask_cosine(m_t, feather_px=feather_px).numpy()[:, :, None]
    n_arr = np.asarray(normal_pil.convert("RGB"), dtype=np.float32)
    g_arr = np.asarray(gen_r, dtype=np.float32)
    comp = np.clip(alpha * g_arr + (1.0 - alpha) * n_arr, 0, 255).round().astype(np.uint8)
    return Image.fromarray(comp)


def compute_split_ids_sha256(split_ids_per_cat: Mapping[str, Mapping[str, Sequence[str]]]) -> str:
    all_ids: list[str] = []
    for cat in sorted(split_ids_per_cat.keys()):
        all_ids.extend(split_ids_per_cat[cat]["eval_anom_ids"])
        all_ids.extend(split_ids_per_cat[cat]["eval_norm_ids"])
    return hashlib.sha256("\n".join(all_ids).encode("utf-8")).hexdigest()


def count_split_test_ids(split_ids_per_cat: Mapping[str, Mapping[str, Sequence[str]]]) -> int:
    return sum(
        len(v["eval_anom_ids"]) + len(v["eval_norm_ids"])
        for v in split_ids_per_cat.values()
    )


def load_heldout_member_ids(
    mmad_dir: Path,
    dataset_name: str,
    categories: Sequence[str] | None = None,
) -> dict[str, list[str]]:
    key = dataset_name.lower().replace("-", "_")
    zpath = mmad_dir / HELD_OUT_ZIPS[key]
    by_cat: dict[str, list[str]] = defaultdict(list)
    for zs in load_heldout_zip(zpath, key, categories=categories):
        by_cat[zs.category].append(zs.image_member)
    return dict(by_cat)


def assign_categories_shard(
    categories: Sequence[str],
    shard_idx: int,
    num_shards: int,
) -> list[str]:
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"shard_idx must be in [0, {num_shards}), got {shard_idx}")
    ordered = sorted(set(categories))
    return [c for i, c in enumerate(ordered) if (i % num_shards) == shard_idx]


# ---------------------------------------------------------------------------
# Statistics Helpers (Full-Precision Wilcoxon + 4000-Bootstrap 95% CI)
# ---------------------------------------------------------------------------


def paired_bootstrap_wilcoxon(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    categories: Sequence[str] | None = None,
    n_bootstrap: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired delta (A - B), 4000-bootstrap 95% CI, wins/n, and full-precision two-sided Wilcoxon p."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = int(len(a))
    if n == 0:
        return {
            "n": 0,
            "mean_a": float("nan"),
            "mean_b": float("nan"),
            "mean_delta": float("nan"),
            "median_delta": float("nan"),
            "ci95": [float("nan"), float("nan")],
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "wins_str": "0/0",
            "win_rate_a_gt_b": float("nan"),
            "wilcoxon_p": None,
        }

    diff = a - b
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = int(n - wins - losses)

    if np.allclose(diff, 0.0, atol=1e-12):
        w_p: float | None = 1.0
    else:
        try:
            res = scipy_stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            w_p = float(res.pvalue) if math.isfinite(float(res.pvalue)) else None
        except Exception:
            w_p = None

    out: dict[str, Any] = {
        "n": n,
        "mean_a": round(float(np.mean(a)), 6),
        "mean_b": round(float(np.mean(b)), 6),
        "mean_delta": round(float(np.mean(diff)), 6),
        "median_delta": round(float(np.median(diff)), 6),
        "ci95": [round(float(ci_lo), 6), round(float(ci_hi), 6)],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "wins_str": f"{wins}/{n}",
        "win_rate_a_gt_b": round(float(wins / n), 4),
        "wilcoxon_p": w_p,
    }
    if categories is not None and len(categories) == len(vals_a):
        per_cat_delta = {}
        for c, va, vb in zip(categories, vals_a, vals_b):
            if math.isfinite(float(va)) and math.isfinite(float(vb)):
                per_cat_delta[str(c)] = round(float(va) - float(vb), 6)
        out["per_category_delta"] = per_cat_delta
    return out


def _mean_std_dict(vals: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(
        [float(v) for v in vals if v is not None and math.isfinite(float(v))],
        dtype=np.float64,
    )
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "std_ddof1": float("nan")}
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr, ddof=0)), 6),
        "std_ddof1": round(float(np.std(arr, ddof=1)), 6) if arr.size > 1 else 0.0,
    }


# ---------------------------------------------------------------------------
# Official Offline AnomalyAny Wrapper (Lazy Import Only in gen_anomalyany)
# ---------------------------------------------------------------------------


def _install_anomalyany_shims(clip_repo: Path, anomalyany_repo: Path) -> None:
    """Install transformers>=5 + IPython shims and offline CLIP/AnomalyAny sys.path entries."""
    import transformers as _tf
    from transformers import CLIPImageProcessor as _CLIPImageProcessor

    setattr(_tf, "CLIPFeatureExtractor", _CLIPImageProcessor)
    _tf.__dict__["CLIPFeatureExtractor"] = _CLIPImageProcessor
    if hasattr(_tf, "__all__") and isinstance(_tf.__all__, list) and "CLIPFeatureExtractor" not in _tf.__all__:
        _tf.__all__.append("CLIPFeatureExtractor")

    if "IPython" not in sys.modules:
        ip_mod = types.ModuleType("IPython")
        disp_mod = types.ModuleType("IPython.display")
        disp_mod.display = lambda *a, **kw: None  # type: ignore[attr-defined]
        ip_mod.display = disp_mod  # type: ignore[attr-defined]
        sys.modules["IPython"] = ip_mod
        sys.modules["IPython.display"] = disp_mod

    for p_add in (clip_repo, anomalyany_repo):
        if str(p_add) not in sys.path:
            sys.path.insert(0, str(p_add))


def _patch_offline_clip(openai_dir: Path) -> None:
    import clip

    orig_load = clip.load
    cache: dict[tuple[str, str], Any] = {}

    def _cached_load(name: str, device: str = "cuda", jit: bool = False, download_root: str | None = None):
        key = (name, str(device))
        if key not in cache:
            cache[key] = orig_load(name, device=device, jit=jit, download_root=str(openai_dir))
        return cache[key]

    clip.load = _cached_load


def _find_defect_token_index(tokenizer: Any, prompt: str, defect_desc: str) -> list[int]:
    ids = tokenizer(prompt)["input_ids"]
    defect_word = defect_desc.strip().split()[0].lower()
    for idx, tid in enumerate(ids):
        if 0 < idx < len(ids) - 1:
            tok = tokenizer.decode([tid]).strip().lower()
            if defect_word in tok or tok in defect_word:
                return [idx]
    return [max(1, len(ids) - 3)]


class LocalAnomalyAnyWrapper:
    """Exact bit-faithful wrapper matching `eval_anomalyany_gen_suite.py`."""

    def __init__(
        self,
        sd15_dir: Path,
        openai_dir: Path,
        clip_repo: Path,
        anomalyany_repo: Path,
        *,
        device: str = "cuda",
        num_steps: int = 200,
        guidance_scale: float = 12.5,
        init_image_guidance_scale: float = 0.3,
        scale_factor: int = 50,
        max_iter_to_alter: int = 25,
    ) -> None:
        _install_anomalyany_shims(clip_repo, anomalyany_repo)
        _patch_offline_clip(openai_dir)
        from clip_pipeline_attend_and_excite import RelationalAttendAndExcitePipeline
        from utils import ptp_utils
        from utils.ptp_utils import AttentionStore

        self.device = device
        self.num_steps = int(num_steps)
        self.guidance_scale = float(guidance_scale)
        self.init_image_guidance_scale = float(init_image_guidance_scale)
        self.scale_factor = int(scale_factor)
        self.max_iter_to_alter = int(max_iter_to_alter)
        self._ptp_utils = ptp_utils
        self._AttentionStore = AttentionStore

        self.pipe = RelationalAttendAndExcitePipeline.from_pretrained(
            str(sd15_dir),
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        ).to(device)
        self.pipe.set_progress_bar_config(disable=True)

    def generate(
        self,
        normal_pil: Image.Image,
        mask_bool: np.ndarray,
        category: str,
        defect_desc: str,
        detailed_prompt: str,
        seed: int = 42,
    ) -> Image.Image:
        obj = category.replace("_", " ")
        prompt = f"a photo of a {obj} with a {defect_desc} on it"
        normal_prompt = f"a photo of a {obj}"
        token_indices = _find_defect_token_index(self.pipe.tokenizer, prompt, defect_desc)

        n512 = normal_pil.convert("RGB").resize((512, 512), Image.LANCZOS)
        m512 = Image.fromarray((mask_bool.astype(np.uint8) * 255)).resize((512, 512), Image.NEAREST).convert("L")

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            mask_path = tf.name
            m512.save(mask_path)

        try:
            controller = self._AttentionStore()
            self._ptp_utils.register_attention_control(self.pipe, controller)
            g = torch.Generator(device=self.device).manual_seed(int(seed))
            outputs, _ = self.pipe(
                prompt=[prompt],
                attention_store=controller,
                indices_to_alter=token_indices,
                attention_res=16,
                guidance_scale=self.guidance_scale,
                init_image=n512,
                init_image_guidance_scale=self.init_image_guidance_scale,
                mask_image=mask_path,
                generator=g,
                num_inference_steps=self.num_steps,
                max_iter_to_alter=self.max_iter_to_alter,
                run_standard_sd=False,
                thresholds={0: 0.05, 10: 0.5, 20: 0.8},
                scale_factor=self.scale_factor,
                scale_range=(1.0, 0.5),
                smooth_attentions=True,
                sigma=0.5,
                kernel_size=3,
                sd_2_1=False,
                normal_prompt=normal_prompt,
                detailed_prompt=detailed_prompt,
            )
            img = outputs[0]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(np.asarray(img, dtype=np.uint8))
        finally:
            if os.path.exists(mask_path):
                os.unlink(mask_path)

        if img.size != normal_pil.size:
            img = img.resize(normal_pil.size, Image.LANCZOS)
        return img


# ---------------------------------------------------------------------------
# Phase 0: Prepare Deterministic Manifest & Shared Normals/Masks Cache
# ---------------------------------------------------------------------------


def run_prepare_manifest(args: argparse.Namespace) -> int:
    t0 = time.time()
    all_cats = sorted(
        [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else list(MVTEC_U13)
    )
    cache_root = args.work_root / "synth_cache"
    shared_root = cache_root / "shared"
    shared_root.mkdir(parents=True, exist_ok=True)

    by_cat, zstore = load_heldout_category_samples(
        args.mmad_dir, "mvtec_ad", allow_heldout_final=True, categories=all_cats
    )
    member_ids_by_cat = load_heldout_member_ids(args.mmad_dir, "mvtec_ad", categories=all_cats)

    split_ids_pc: dict[str, dict[str, list[str]]] = {}
    flat_tasks: list[dict[str, Any]] = []
    global_idx = 0

    try:
        for cat in all_cats:
            items = by_cat[cat]
            m_ids = member_ids_by_cat[cat]
            assert len(items) == len(m_ids), f"ID length mismatch for {cat}: {len(items)} != {len(m_ids)}"
            paired = list(zip(items, m_ids))

            train_normals_p = [(s, mid) for s, mid in paired if s.split == "train" and s.label == 0]
            test_anoms_p = [(s, mid) for s, mid in paired if s.split == "test" and s.label == 1]
            test_normals_p = [(s, mid) for s, mid in paired if s.split == "test" and s.label == 0]

            # Exact 178a2eb split & procedural mask RNG (bit-exact with eval_generation_suite.py)
            rng = random.Random(f"gen-{cat}-{args.split_seed}")
            np_seed = int.from_bytes(
                hashlib.blake2b(f"gen-{cat}-{args.split_seed}".encode("utf-8"), digest_size=4).digest(),
                "little",
            )
            np_rng = np.random.default_rng(np_seed)

            anoms_shuffled = list(test_anoms_p)
            rng.shuffle(anoms_shuffled)
            if len(anoms_shuffled) >= 4:
                split_k = max(2, min(int(args.num_gen_per_cat), len(anoms_shuffled) // 2))
                eval_anoms_p = anoms_shuffled[split_k:]
            else:
                eval_anoms_p = anoms_shuffled
            if len(eval_anoms_p) > args.max_test_per_cat // 2:
                eval_anoms_p = eval_anoms_p[: args.max_test_per_cat // 2]
            eval_norms_p = rng.sample(
                test_normals_p,
                min(len(test_normals_p), max(len(eval_anoms_p), args.max_test_per_cat // 2)),
            )

            split_ids_pc[cat] = {
                "eval_anom_ids": [mid for _, mid in eval_anoms_p],
                "eval_norm_ids": [mid for _, mid in eval_norms_p],
            }

            # Consume rng identically to eval_generation_suite.py:1348 for DINOv2 reference bank
            ref_pick_p = rng.sample(train_normals_p, min(len(train_normals_p), 4))
            ref_member_ids = [mid for _, mid in ref_pick_p]

            cat_dir = shared_root / cat
            cat_dir.mkdir(parents=True, exist_ok=True)
            n_gen = max(2, int(args.num_gen_per_cat))
            cat_items: list[dict[str, Any]] = []

            for gi in range(n_gen):
                n_s, n_mid = train_normals_p[gi % len(train_normals_p)]
                n_pil = n_s.image_loader().convert("RGB")
                m_bool, defect_desc = generate_procedural_target_mask(n_pil, np_rng)
                prompt = DEFAULT_INJECT_PROMPT_TPL.format(
                    defect_desc=defect_desc, category=cat.replace("_", " ")
                )
                ode_seed = int(args.split_seed) * 1000 + gi

                norm_path = cat_dir / f"normal_{gi:03d}.png"
                mask_path = cat_dir / f"mask_{gi:03d}.png"
                if not is_valid_png(norm_path):
                    atomic_save_png(n_pil, norm_path)
                if not is_valid_png(mask_path):
                    m_pil = Image.fromarray((m_bool.astype(np.uint8) * 255), mode="L")
                    atomic_save_png(m_pil, mask_path)

                rec = {
                    "global_idx": global_idx,
                    "category": cat,
                    "gi": gi,
                    "normal_member": n_mid,
                    "defect_desc": defect_desc,
                    "prompt": prompt,
                    "ode_seed": ode_seed,
                    "img_size_wh": [int(n_pil.width), int(n_pil.height)],
                    "mask_area_px": int(m_bool.sum()),
                    "normal_rel": f"shared/{cat}/normal_{gi:03d}.png",
                    "mask_rel": f"shared/{cat}/mask_{gi:03d}.png",
                }
                cat_items.append(rec)
                flat_tasks.append(rec)
                global_idx += 1

            atomic_write_json(
                cat_dir / "meta.json",
                {
                    "category": cat,
                    "split_fix_commit": "178a2eb",
                    "split_seed": int(args.split_seed),
                    "num_gen_per_cat": n_gen,
                    "max_test_per_cat": int(args.max_test_per_cat),
                    "feather_px": int(args.feather_px),
                    "eval_anom_ids": split_ids_pc[cat]["eval_anom_ids"],
                    "eval_norm_ids": split_ids_pc[cat]["eval_norm_ids"],
                    "ref_member_ids": ref_member_ids,
                    "items": cat_items,
                },
            )
    finally:
        zstore.close()

    total_test_ids = count_split_test_ids(split_ids_pc)
    split_sha = compute_split_ids_sha256(split_ids_pc)

    if all_cats == sorted(MVTEC_U13):
        if total_test_ids != EXPECTED_MVTEC_U13_TEST_IDS:
            raise AssertionError(
                f"Expected {EXPECTED_MVTEC_U13_TEST_IDS} MVTec U-13 test IDs, got {total_test_ids}"
            )
        if split_sha != EXPECTED_MVTEC_U13_SPLIT_SHA256:
            raise AssertionError(
                f"Expected split_ids_sha256={EXPECTED_MVTEC_U13_SPLIT_SHA256}, got {split_sha}"
            )
        if args.anomalyany_json.is_file():
            aa = json.loads(args.anomalyany_json.read_text(encoding="utf-8"))
            if aa.get("split_ids_sha256") != split_sha:
                raise AssertionError(
                    f"Split SHA mismatch vs {args.anomalyany_json}: {split_sha} != {aa.get('split_ids_sha256')}"
                )
        if args.ref_in_ode_json.is_file():
            ref = json.loads(args.ref_in_ode_json.read_text(encoding="utf-8"))
            if sorted(ref.get("categories", [])) != all_cats:
                raise AssertionError(f"Category mismatch vs {args.ref_in_ode_json}")

    manifest = {
        "schema_version": "p1_symmetric_5seed_manifest_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "mvtec_ad",
        "subset": "mvtec_u13",
        "split_fix_commit": "178a2eb",
        "split_ids_sha256": split_sha,
        "total_test_ids": total_test_ids,
        "categories": all_cats,
        "num_categories": len(all_cats),
        "num_gen_per_cat": int(args.num_gen_per_cat),
        "max_test_per_cat": int(args.max_test_per_cat),
        "feather_px": int(args.feather_px),
        "split_seed": int(args.split_seed),
        "total_synth_tasks": len(flat_tasks),
        "split_ids_per_category": split_ids_pc,
        "tasks": flat_tasks,
    }
    manifest_path = cache_root / "manifest.json"
    atomic_write_json(manifest_path, manifest)

    print(
        json.dumps(
            {
                "phase": "prepare_manifest",
                "status": "OK",
                "manifest": str(manifest_path),
                "num_categories": len(all_cats),
                "total_test_ids": total_test_ids,
                "total_synth_tasks": len(flat_tasks),
                "split_ids_sha256": split_sha,
                "elapsed_s": round(time.time() - t0, 2),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Phase 1: Image-Level Sharded AnomalyAny Generation (32 workers on 8 GPUs)
# ---------------------------------------------------------------------------


def run_gen_anomalyany(args: argparse.Namespace) -> int:
    t0 = time.time()
    cache_root = args.work_root / "synth_cache"
    manifest_path = cache_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run --phase prepare_manifest first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["split_ids_sha256"] != EXPECTED_MVTEC_U13_SPLIT_SHA256 and not args.categories:
        raise AssertionError(f"Manifest split_ids_sha256 mismatch: {manifest['split_ids_sha256']}")

    tasks = list(manifest["tasks"])
    w_idx = int(args.worker_idx)
    n_workers = int(args.num_workers)
    if not (0 <= w_idx < n_workers):
        raise ValueError(f"worker_idx={w_idx} out of range for num_workers={n_workers}")

    my_tasks = [t for t in tasks if int(t["global_idx"]) % n_workers == w_idx]
    pending: list[dict[str, Any]] = []
    skipped = 0
    for t in my_tasks:
        cat = t["category"]
        gi = int(t["gi"])
        p_uncl = cache_root / "anomalyany_unclamped" / cat / f"gen_{gi:03d}.png"
        p_feat = cache_root / "anomalyany_feathered_px4" / cat / f"gen_{gi:03d}.png"
        if is_valid_png(p_uncl) and is_valid_png(p_feat):
            skipped += 1
        else:
            pending.append(t)

    print(
        f"[gen_anomalyany w={w_idx:02d}/{n_workers:02d}] assigned={len(my_tasks)} "
        f"cached_skip={skipped} pending={len(pending)}",
        flush=True,
    )

    gen_times_s: list[float] = []
    if pending:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        t_load = time.time()
        wrapper = LocalAnomalyAnyWrapper(
            sd15_dir=args.sd15_dir,
            openai_dir=args.openai_dir,
            clip_repo=args.clip_repo,
            anomalyany_repo=args.anomalyany_repo,
            device=device,
            num_steps=int(args.anomalyany_steps),
        )
        print(
            f"[gen_anomalyany w={w_idx:02d}/{n_workers:02d}] Loaded SD1.5+CLIP on {device} "
            f"in {time.time() - t_load:.1f}s",
            flush=True,
        )

        for k_i, t in enumerate(pending, start=1):
            cat = str(t["category"])
            gi = int(t["gi"])
            p_uncl = cache_root / "anomalyany_unclamped" / cat / f"gen_{gi:03d}.png"
            p_feat = cache_root / "anomalyany_feathered_px4" / cat / f"gen_{gi:03d}.png"

            n_pil = Image.open(cache_root / t["normal_rel"]).convert("RGB")
            m_bool = np.asarray(Image.open(cache_root / t["mask_rel"]).convert("L")) > 127

            if device.startswith("cuda"):
                torch.cuda.synchronize()
            tg0 = time.perf_counter()
            raw_pil = wrapper.generate(
                n_pil,
                m_bool,
                cat,
                str(t["defect_desc"]),
                str(t["prompt"]),
                seed=int(t["ode_seed"]),
            )
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            dt = time.perf_counter() - tg0
            gen_times_s.append(round(dt, 4))

            feat_pil = soft_feather_composite(n_pil, raw_pil, m_bool, feather_px=int(args.feather_px))
            atomic_save_png(raw_pil, p_uncl)
            atomic_save_png(feat_pil, p_feat)

            print(
                f"[gen_anomalyany w={w_idx:02d}/{n_workers:02d}] ({k_i}/{len(pending)}) "
                f"{cat}/gen_{gi:03d} done in {dt:.1f}s",
                flush=True,
            )

    timing_path = cache_root / "timings" / f"anomalyany_w{w_idx:02d}_of_{n_workers:02d}.json"
    atomic_write_json(
        timing_path,
        {
            "phase": "gen_anomalyany",
            "worker_idx": w_idx,
            "num_workers": n_workers,
            "assigned": len(my_tasks),
            "cached_skipped": skipped,
            "generated": len(gen_times_s),
            "gen_times_s": gen_times_s,
            "elapsed_s": round(time.time() - t0, 2),
        },
    )
    print(
        f"[gen_anomalyany w={w_idx:02d}/{n_workers:02d}] COMPLETE in {time.time() - t0:.1f}s",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Phase 2: Category-Level Sharded UniFlow Generation (8 workers on 8 GPUs)
# ---------------------------------------------------------------------------


def run_gen_uniflow(args: argparse.Namespace) -> int:
    t0 = time.time()
    cache_root = args.work_root / "synth_cache"
    manifest_path = cache_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run --phase prepare_manifest first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_cats = list(manifest["categories"])
    shard_cats = assign_categories_shard(all_cats, int(args.shard_idx), int(args.num_shards))

    # Verify locked Champion SHA-256 up front (unless --allow-custom-adapter)
    champ_sha = compute_adapter_sha256(args.peft_adapter)
    if (not getattr(args, "allow_custom_adapter", False)) and champ_sha != EXPECTED_CHAMPION_SHA256:
        raise AssertionError(
            f"Champion adapter SHA-256 mismatch: got {champ_sha}, expected {EXPECTED_CHAMPION_SHA256}"
        )

    tasks_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in manifest["tasks"]:
        if t["category"] in shard_cats:
            tasks_by_cat[t["category"]].append(t)

    pending: list[dict[str, Any]] = []
    skipped = 0
    for cat in shard_cats:
        for t in sorted(tasks_by_cat[cat], key=lambda x: int(x["gi"])):
            gi = int(t["gi"])
            paths = [cache_root / arm / cat / f"gen_{gi:03d}.png" for arm in UNIFLOW_ARMS]
            if all(is_valid_png(p) for p in paths):
                skipped += 1
            else:
                pending.append(t)

    print(
        f"[gen_uniflow s={args.shard_idx}/{args.num_shards}] cats={shard_cats} "
        f"cached_skip={skipped} pending={len(pending)} champ_sha={champ_sha[:12]}",
        flush=True,
    )

    gen_times_in_ode: list[float] = []
    gen_times_unclamped: list[float] = []
    peft_load_meta: dict[str, Any] | None = None

    if pending:
        from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        t_load = time.time()
        adapter = SenseNovaFixpointAdapter(args.model_dir, args.sensenova_repo, device=device, dtype=dtype)
        peft_load_meta = load_gen_peft_adapter(adapter, peft_adapter=args.peft_adapter, merge_peft=True)
        assert peft_load_meta["merged_peft"] is True, f"Expected merged_peft=True, got {peft_load_meta}"
        peft_load_meta["adapter_sha256"] = champ_sha
        print(
            f"[gen_uniflow s={args.shard_idx}/{args.num_shards}] Loaded Champion on {device} "
            f"in {time.time() - t_load:.1f}s",
            flush=True,
        )

        for k_i, t in enumerate(pending, start=1):
            cat = str(t["category"])
            gi = int(t["gi"])
            p_in_ode = cache_root / "uniflow_k1_in_ode" / cat / f"gen_{gi:03d}.png"
            p_uncl = cache_root / "uniflow_k1_unclamped" / cat / f"gen_{gi:03d}.png"
            p_post = cache_root / "uniflow_k1_posthoc_feathered" / cat / f"gen_{gi:03d}.png"

            n_pil = Image.open(cache_root / t["normal_rel"]).convert("RGB")
            m_bool = np.asarray(Image.open(cache_root / t["mask_rel"]).convert("L")) > 127
            prompt = str(t["prompt"])
            ode_seed = int(t["ode_seed"])

            if not is_valid_png(p_in_ode):
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                tg0 = time.perf_counter()
                in_ode_pil = generate_sensenova_inject(
                    adapter,
                    n_pil,
                    m_bool,
                    prompt,
                    num_steps=int(args.num_ode_steps),
                    cfg_scale=float(args.cfg_scale),
                    target_pixels=int(args.target_pixels),
                    seed=ode_seed,
                    disable_adapter=False,
                    unclamped=False,
                    feather_px=int(args.feather_px),
                    same_weight_keep=True,
                )
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                gen_times_in_ode.append(round(time.perf_counter() - tg0, 4))
                atomic_save_png(in_ode_pil, p_in_ode)

            if not (is_valid_png(p_uncl) and is_valid_png(p_post)):
                if is_valid_png(p_uncl):
                    uncl_pil = Image.open(p_uncl).convert("RGB")
                else:
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    tg1 = time.perf_counter()
                    uncl_pil = generate_sensenova_inject(
                        adapter,
                        n_pil,
                        m_bool,
                        prompt,
                        num_steps=int(args.num_ode_steps),
                        cfg_scale=float(args.cfg_scale),
                        target_pixels=int(args.target_pixels),
                        seed=ode_seed,
                        disable_adapter=False,
                        unclamped=True,
                        feather_px=int(args.feather_px),
                        same_weight_keep=True,
                    )
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    gen_times_unclamped.append(round(time.perf_counter() - tg1, 4))
                    atomic_save_png(uncl_pil, p_uncl)

                posthoc_pil = soft_feather_composite(n_pil, uncl_pil, m_bool, feather_px=int(args.feather_px))
                atomic_save_png(posthoc_pil, p_post)

            if k_i % 8 == 0 or k_i == len(pending):
                print(
                    f"[gen_uniflow s={args.shard_idx}/{args.num_shards}] "
                    f"({k_i}/{len(pending)}) last={cat}/gen_{gi:03d} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    timing_path = cache_root / "timings" / f"uniflow_s{args.shard_idx:02d}_of_{args.num_shards:02d}.json"
    atomic_write_json(
        timing_path,
        {
            "phase": "gen_uniflow",
            "shard_idx": int(args.shard_idx),
            "num_shards": int(args.num_shards),
            "categories": shard_cats,
            "champion_sha256": champ_sha,
            "peft_load_meta": peft_load_meta,
            "cached_skipped": skipped,
            "generated_in_ode": len(gen_times_in_ode),
            "generated_unclamped": len(gen_times_unclamped),
            "gen_times_in_ode_s": gen_times_in_ode,
            "gen_times_unclamped_s": gen_times_unclamped,
            "elapsed_s": round(time.time() - t0, 2),
        },
    )
    print(
        f"[gen_uniflow s={args.shard_idx}/{args.num_shards}] COMPLETE in {time.time() - t0:.1f}s",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Phase 3: Symmetric 5-Arm x 5-Seed G1/G2/G3 Evaluation (8 GPUs)
# ---------------------------------------------------------------------------


def run_eval_g123_5seed(args: argparse.Namespace) -> int:
    assert_generation_target_allowed("mvtec_ad", args.allow_heldout_final, args.mmad_dir)
    t0 = time.time()

    cache_root = args.work_root / "synth_cache"
    eval_cat_dir = args.work_root / "eval_cats"
    eval_cat_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = cache_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    all_cats = list(manifest["categories"])
    shard_cats = assign_categories_shard(all_cats, int(args.shard_idx), int(args.num_shards))
    g3_seeds = [int(s.strip()) for s in args.g3_seeds.split(",") if s.strip()]
    if not g3_seeds:
        raise ValueError("--g3-seeds must contain at least one seed")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    print(
        f"[eval_g123_5seed s={args.shard_idx}/{args.num_shards}] device={device} "
        f"cats={shard_cats} arms={len(ALL_5_ARMS)} g3_seeds={g3_seeds}",
        flush=True,
    )

    # Check per-category resume cache
    cat_results: dict[str, dict[str, Any]] = {}
    pending_cats: list[str] = []
    for cat in shard_cats:
        cp = eval_cat_dir / f"{cat}.json"
        if cp.is_file():
            try:
                cached = json.loads(cp.read_text(encoding="utf-8"))
                if (
                    cached.get("g3_seeds") == g3_seeds
                    and sorted(cached.get("arms", [])) == sorted(ALL_5_ARMS)
                    and cached.get("split_ids") == manifest["split_ids_per_category"][cat]
                ):
                    cat_results[cat] = cached
                    print(f"[eval_g123_5seed s={args.shard_idx}] Resume hit for {cat} ({cp})", flush=True)
                    continue
            except Exception:
                pass
        pending_cats.append(cat)

    if pending_cats:
        from iadu.fixpoint.radio_comparator import FrozenGeometricRuler

        ruler = FrozenGeometricRuler("dinov2", args.dinov2_path, device=device, dtype=dtype)
        by_cat, zstore = load_heldout_category_samples(
            args.mmad_dir, "mvtec_ad", allow_heldout_final=True, categories=pending_cats
        )
        member_ids_by_cat = load_heldout_member_ids(args.mmad_dir, "mvtec_ad", categories=pending_cats)

        try:
            for cat in sorted(pending_cats):
                tc = time.time()
                cat_meta = json.loads((cache_root / "shared" / cat / "meta.json").read_text(encoding="utf-8"))
                n_gen = int(cat_meta["num_gen_per_cat"])

                # Verify all 5 arms x n_gen PNGs exist before training
                arm_pils: dict[str, list[Image.Image]] = {}
                for arm in ALL_5_ARMS:
                    imgs: list[Image.Image] = []
                    for gi in range(n_gen):
                        p = cache_root / arm / cat / f"gen_{gi:03d}.png"
                        if not is_valid_png(p):
                            raise FileNotFoundError(f"Missing or corrupt cached image: {p}")
                        imgs.append(Image.open(p).convert("RGB"))
                    arm_pils[arm] = imgs

                base_normals = [
                    Image.open(cache_root / "shared" / cat / f"normal_{gi:03d}.png").convert("RGB")
                    for gi in range(n_gen)
                ]
                target_masks = [
                    np.asarray(Image.open(cache_root / "shared" / cat / f"mask_{gi:03d}.png").convert("L")) > 127
                    for gi in range(n_gen)
                ]

                # Reproduce exact 178a2eb test split & reference bank and assert match vs manifest
                items = by_cat[cat]
                m_ids = member_ids_by_cat[cat]
                assert len(items) == len(m_ids)
                paired = list(zip(items, m_ids))
                train_normals = [s for s, _ in paired if s.split == "train" and s.label == 0]
                test_anoms_p = [(s, mid) for s, mid in paired if s.split == "test" and s.label == 1]
                test_normals_p = [(s, mid) for s, mid in paired if s.split == "test" and s.label == 0]

                rng = random.Random(f"gen-{cat}-{args.split_seed}")
                anoms_shuffled = list(test_anoms_p)
                rng.shuffle(anoms_shuffled)
                if len(anoms_shuffled) >= 4:
                    split_k = max(2, min(int(args.num_gen_per_cat), len(anoms_shuffled) // 2))
                    eval_anoms_p = anoms_shuffled[split_k:]
                else:
                    eval_anoms_p = anoms_shuffled
                if len(eval_anoms_p) > args.max_test_per_cat // 2:
                    eval_anoms_p = eval_anoms_p[: args.max_test_per_cat // 2]
                eval_norms_p = rng.sample(
                    test_normals_p,
                    min(len(test_normals_p), max(len(eval_anoms_p), args.max_test_per_cat // 2)),
                )

                split_ids_cat = {
                    "eval_anom_ids": [mid for _, mid in eval_anoms_p],
                    "eval_norm_ids": [mid for _, mid in eval_norms_p],
                }
                assert split_ids_cat == manifest["split_ids_per_category"][cat], (
                    f"Split ID mismatch for {cat} vs manifest!"
                )

                eval_anoms = [s for s, _ in eval_anoms_p]
                eval_norms = [s for s, _ in eval_norms_p]
                eval_test = eval_anoms + eval_norms
                eval_test_pils = [s.image_loader() for s in eval_test]
                eval_test_masks = [s.mask_loader(args.eval_size, args.eval_size) for s in eval_test]
                eval_test_labels = [int(s.label) for s in eval_test]

                ref_pick = rng.sample(train_normals, min(len(train_normals), 4))
                ref_tensors = torch.cat(
                    [_pil_to_01_tensor(s.image_loader(), args.ruler_size, device) for s in ref_pick],
                    dim=0,
                )
                ref_bank = ruler.encode_reference_bank(ref_tensors)

                real_anom_pils = [s.image_loader() for s in eval_anoms]
                real_anom_masks = [s.mask_loader(args.eval_size, args.eval_size) for s in eval_anoms]
                real_anom_feats = extract_multilayer_defect_features(
                    ruler, real_anom_pils, real_anom_masks, ruler_size=args.ruler_size
                )

                zero_masks_tr = [np.zeros((args.eval_size, args.eval_size), dtype=bool) for _ in range(n_gen)]
                g1_arms: dict[str, dict[str, float]] = {}
                g2_arms: dict[str, dict[str, float]] = {}
                g3_arms: dict[str, dict[str, dict[str, float]]] = {}

                for arm in ALL_5_ARMS:
                    gen_list = arm_pils[arm]
                    g1_arms[arm] = evaluate_g1_mask_fidelity(
                        base_normals,
                        gen_list,
                        target_masks,
                        ruler=ruler,
                        ref_bank=ref_bank,
                        ruler_size=args.ruler_size,
                        eval_size=args.eval_size,
                    )
                    syn_feats = extract_multilayer_defect_features(
                        ruler, gen_list, target_masks, ruler_size=args.ruler_size
                    )
                    g2_arms[arm] = {
                        "fd_dinov2": compute_fd_dinov2(real_anom_feats, syn_feats),
                        "ic_diversity": compute_ic_diversity(syn_feats),
                    }
                    tr_imgs = list(base_normals) + list(gen_list)
                    tr_masks = zero_masks_tr + [m.astype(bool) for m in target_masks]
                    g3_arms[arm] = {}
                    for g3_sd in g3_seeds:
                        g3_arms[arm][str(g3_sd)] = train_and_eval_downstream_unet(
                            tr_imgs,
                            tr_masks,
                            eval_test_pils,
                            eval_test_masks,
                            eval_test_labels,
                            img_size=int(args.g3_img_size),
                            base_ch=int(args.unet_base_ch),
                            epochs=int(args.unet_epochs),
                            topk_frac=float(args.topk_frac),
                            backbone="resnet18_unet",
                            resnet_weights=args.resnet_weights,
                            device=device,
                            seed=int(g3_sd),
                        )

                cat_payload = {
                    "category": cat,
                    "arms": list(ALL_5_ARMS),
                    "g3_seeds": g3_seeds,
                    "split_ids": split_ids_cat,
                    "g1": g1_arms,
                    "g2": g2_arms,
                    "g3_by_seed": g3_arms,
                    "elapsed_s": round(time.time() - tc, 2),
                }
                atomic_write_json(eval_cat_dir / f"{cat}.json", cat_payload)
                cat_results[cat] = cat_payload

                print(
                    f"[eval_g123_5seed s={args.shard_idx}] cat={cat} ({cat_payload['elapsed_s']:.1f}s) | "
                    + " | ".join(
                        f"{arm}: psnr={g1_arms[arm]['outside_psnr_db']:.1f}, "
                        f"pAP5={np.mean([g3_arms[arm][str(sd)]['pixel_ap'] for sd in g3_seeds]):.3f}, "
                        f"PRO5={np.mean([g3_arms[arm][str(sd)]['aupro30'] for sd in g3_seeds]):.3f}"
                        for arm in ("anomalyany_feathered_px4", "uniflow_k1_in_ode", "uniflow_k1_posthoc_feathered")
                    ),
                    flush=True,
                )
        finally:
            zstore.close()

    shard_out = args.out or (args.work_root / "eval_shards" / f"shard_{args.shard_idx}_of_{args.num_shards}.json")
    shard_payload = {
        "phase": "eval_g123_5seed",
        "shard_idx": int(args.shard_idx),
        "num_shards": int(args.num_shards),
        "categories": sorted(cat_results.keys()),
        "arms": list(ALL_5_ARMS),
        "g3_seeds": g3_seeds,
        "elapsed_s": round(time.time() - t0, 2),
        "per_category": cat_results,
    }
    atomic_write_json(shard_out, shard_payload)
    print(f"[eval_g123_5seed s={args.shard_idx}] Saved {shard_out} ({shard_payload['elapsed_s']}s)", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Phase 4: Merge All 13 Categories & Compute 5-Seed + Paired Statistics
# ---------------------------------------------------------------------------


def run_merge(args: argparse.Namespace) -> int:
    cache_root = args.work_root / "synth_cache"
    eval_cat_dir = args.work_root / "eval_cats"
    out_path = args.out or (args.work_root / "p1_symmetric_5seed_summary.json")

    cat_payloads: dict[str, dict[str, Any]] = {}
    if args.merge_shards:
        files: list[Path] = []
        for pat in args.merge_shards:
            matches = sorted(glob.glob(pat, recursive=True))
            if not matches and Path(pat).is_file():
                matches = [pat]
            files.extend(Path(m) for m in matches)
        for fp in files:
            d = json.loads(fp.read_text(encoding="utf-8"))
            for cat, cdata in d.get("per_category", {}).items():
                cat_payloads[cat] = cdata
    else:
        for fp in sorted(eval_cat_dir.glob("*.json")):
            cdata = json.loads(fp.read_text(encoding="utf-8"))
            cat_payloads[cdata["category"]] = cdata

    if not cat_payloads:
        raise FileNotFoundError(f"No category evaluation JSONs found under {eval_cat_dir}")

    cats = sorted(cat_payloads.keys())
    g3_seeds = [int(s) for s in next(iter(cat_payloads.values()))["g3_seeds"]]
    seed_strs = [str(s) for s in g3_seeds]

    g1_pc: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in ALL_5_ARMS}
    g2_pc: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in ALL_5_ARMS}
    g3_pc: dict[str, dict[str, dict[str, dict[str, float]]]] = {
        arm: {ss: {} for ss in seed_strs} for arm in ALL_5_ARMS
    }
    split_ids_pc: dict[str, dict[str, list[str]]] = {}
    eval_elapsed_sum = 0.0

    for cat in cats:
        cd = cat_payloads[cat]
        assert [int(s) for s in cd["g3_seeds"]] == g3_seeds, f"Seed list mismatch on {cat}"
        split_ids_pc[cat] = cd["split_ids"]
        eval_elapsed_sum += float(cd.get("elapsed_s", 0.0))
        for arm in ALL_5_ARMS:
            g1_pc[arm][cat] = cd["g1"][arm]
            g2_pc[arm][cat] = cd["g2"][arm]
            for ss in seed_strs:
                g3_pc[arm][ss][cat] = cd["g3_by_seed"][arm][ss]

    total_test_ids = count_split_test_ids(split_ids_pc)
    split_sha = compute_split_ids_sha256(split_ids_pc)

    if not args.allow_partial_merge:
        if cats != sorted(MVTEC_U13):
            raise AssertionError(f"Category mismatch: got {cats} vs expected {sorted(MVTEC_U13)}")
        if total_test_ids != EXPECTED_MVTEC_U13_TEST_IDS:
            raise AssertionError(
                f"Test ID count mismatch: got {total_test_ids} vs {EXPECTED_MVTEC_U13_TEST_IDS}"
            )
        if split_sha != EXPECTED_MVTEC_U13_SPLIT_SHA256:
            raise AssertionError(
                f"split_ids_sha256 mismatch: got {split_sha} vs {EXPECTED_MVTEC_U13_SPLIT_SHA256}"
            )

    # Collect generation latency & Champion metadata from timing files
    aa_times: list[float] = []
    uf_in_ode_times: list[float] = []
    uf_uncl_times: list[float] = []
    peft_load_meta: dict[str, Any] | None = None
    timings_dir = cache_root / "timings"
    if timings_dir.is_dir():
        for tf in sorted(timings_dir.glob("anomalyany_w*.json")):
            td = json.loads(tf.read_text(encoding="utf-8"))
            aa_times.extend(td.get("gen_times_s", []))
        for tf in sorted(timings_dir.glob("uniflow_s*.json")):
            td = json.loads(tf.read_text(encoding="utf-8"))
            uf_in_ode_times.extend(td.get("gen_times_in_ode_s", []))
            uf_uncl_times.extend(td.get("gen_times_unclamped_s", []))
            if peft_load_meta is None and td.get("peft_load_meta"):
                peft_load_meta = td["peft_load_meta"]

    # Aggregate G3 per-seed macros and 5-seed mean ± std
    g3_per_seed_macro: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in ALL_5_ARMS}
    g3_5seed_summary: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in ALL_5_ARMS}
    g3_per_cat_5seed: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in ALL_5_ARMS}

    for arm in ALL_5_ARMS:
        for ss in seed_strs:
            g3_per_seed_macro[arm][ss] = _macro_average(g3_pc[arm][ss])
        for mk in G3_METRICS:
            vals = [g3_per_seed_macro[arm][ss][mk] for ss in seed_strs if mk in g3_per_seed_macro[arm][ss]]
            ms = _mean_std_dict(vals)
            ms["by_seed"] = {
                ss: round(float(g3_per_seed_macro[arm][ss][mk]), 6)
                for ss in seed_strs
                if mk in g3_per_seed_macro[arm][ss]
            }
            g3_5seed_summary[arm][mk] = ms

        for cat in cats:
            g3_per_cat_5seed[arm][cat] = {}
            for mk in G3_METRICS:
                cvals = [g3_pc[arm][ss][cat][mk] for ss in seed_strs if mk in g3_pc[arm][ss][cat]]
                ms = _mean_std_dict(cvals)
                ms["by_seed"] = {
                    ss: round(float(g3_pc[arm][ss][cat][mk]), 6)
                    for ss in seed_strs
                    if mk in g3_pc[arm][ss][cat]
                }
                g3_per_cat_5seed[arm][cat][mk] = ms

    # Paired 13-category statistical comparisons (5-seed per-cat means AND seed-42)
    def _cat_vec_5seed(arm: str, metric: str) -> list[float]:
        return [float(g3_per_cat_5seed[arm][c][metric]["mean"]) for c in cats]

    def _cat_vec_seed(arm: str, metric: str, ss: str) -> list[float]:
        return [float(g3_pc[arm][ss][c][metric]) for c in cats]

    paired_pairs = [
        ("uniflow_k1_in_ode_minus_anomalyany_feathered_px4", "uniflow_k1_in_ode", "anomalyany_feathered_px4"),
        (
            "uniflow_k1_posthoc_feathered_minus_anomalyany_feathered_px4",
            "uniflow_k1_posthoc_feathered",
            "anomalyany_feathered_px4",
        ),
        ("uniflow_k1_unclamped_minus_anomalyany_unclamped", "uniflow_k1_unclamped", "anomalyany_unclamped"),
        ("uniflow_k1_in_ode_minus_uniflow_k1_posthoc_feathered", "uniflow_k1_in_ode", "uniflow_k1_posthoc_feathered"),
        (
            "uniflow_k1_posthoc_feathered_minus_uniflow_k1_unclamped",
            "uniflow_k1_posthoc_feathered",
            "uniflow_k1_unclamped",
        ),
        ("uniflow_k1_in_ode_minus_uniflow_k1_unclamped", "uniflow_k1_in_ode", "uniflow_k1_unclamped"),
        ("anomalyany_feathered_px4_minus_anomalyany_unclamped", "anomalyany_feathered_px4", "anomalyany_unclamped"),
    ]

    s0_str = seed_strs[0]
    paired_stats: dict[str, Any] = {
        "protocol": (
            f"Symmetric paired across MVTec U-13 categories (n={len(cats)}), "
            f"4000 bootstrap resamples (seed=42), two-sided Wilcoxon (full float precision)"
        ),
        "categories": cats,
        "g3_seeds": g3_seeds,
        "comparisons_5seed_cat_mean": {},
        "comparisons_seed42": {},
    }
    for label, arm_a, arm_b in paired_pairs:
        paired_stats["comparisons_5seed_cat_mean"][label] = {
            mk: paired_bootstrap_wilcoxon(
                _cat_vec_5seed(arm_a, mk),
                _cat_vec_5seed(arm_b, mk),
                categories=cats,
                n_bootstrap=4000,
                seed=42,
            )
            for mk in STAT_METRICS
        }
        paired_stats["comparisons_seed42"][label] = {
            mk: paired_bootstrap_wilcoxon(
                _cat_vec_seed(arm_a, mk, s0_str),
                _cat_vec_seed(arm_b, mk, s0_str),
                categories=cats,
                n_bootstrap=4000,
                seed=42,
            )
            for mk in STAT_METRICS
        }

    # Table 3 G1 Out-PSNR & G3 Seed-42 Parity Checks
    g1_summary = {arm: _macro_average(g1_pc[arm]) for arm in ALL_5_ARMS}
    g2_summary = {arm: _macro_average(g2_pc[arm]) for arm in ALL_5_ARMS}
    table3_parity: dict[str, Any] = {}

    ref_checks = [
        ("uniflow_k1_in_ode_vs_table3", "uniflow_k1_in_ode", args.ref_in_ode_json, "fixpoint_inject"),
        ("uniflow_k1_unclamped_vs_table3", "uniflow_k1_unclamped", args.ref_unclamped_json, "fixpoint_inject"),
        ("anomalyany_feathered_px4_vs_table3", "anomalyany_feathered_px4", args.anomalyany_json, "anomalyany_feathered_px4"),
        ("anomalyany_unclamped_vs_table3", "anomalyany_unclamped", args.anomalyany_json, "anomalyany_unclamped"),
    ]
    for label, our_arm, ref_path, ref_arm in ref_checks:
        if ref_path is None or not ref_path.is_file():
            continue
        ref_d = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_g1 = ref_d.get("g1_summary", {}).get(ref_arm, {})
        ref_g3 = ref_d.get("g3_summary", {}).get(ref_arm, {})
        our_g1 = g1_summary[our_arm]
        our_g3_s42 = g3_per_seed_macro[our_arm][s0_str]
        table3_parity[label] = {
            "reference_file": str(ref_path),
            "ref_split_sha256_match": (
                bool(ref_d.get("split_ids_sha256") == split_sha) if ref_d.get("split_ids_sha256") else None
            ),
            "g1_outside_psnr_db": {
                "ours": round(float(our_g1["outside_psnr_db"]), 4),
                "table3_ref": round(float(ref_g1["outside_psnr_db"]), 4) if "outside_psnr_db" in ref_g1 else None,
                "delta": (
                    round(float(our_g1["outside_psnr_db"]) - float(ref_g1["outside_psnr_db"]), 4)
                    if "outside_psnr_db" in ref_g1
                    else None
                ),
            },
            "g3_seed42_delta": {
                mk: round(float(our_g3_s42[mk]) - float(ref_g3[mk]), 6)
                for mk in ("pixel_auroc", "pixel_ap", "aupro30", "image_auroc", "pixel_f1max")
                if mk in our_g3_s42 and mk in ref_g3
            },
        }

    def _lat_stats(xs: Sequence[float]) -> dict[str, Any]:
        if not xs:
            return {"n": 0, "mean": None, "median": None, "std": None}
        arr = np.asarray(xs, dtype=np.float64)
        return {
            "n": int(arr.size),
            "mean": round(float(np.mean(arr)), 4),
            "median": round(float(np.median(arr)), 4),
            "std": round(float(np.std(arr)), 4),
        }

    report: dict[str, Any] = {
        "schema_version": "p1_symmetric_5seed_v1",
        "experiment": "P1_symmetric_5seed_uniflow_vs_anomalyany",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "mvtec_ad",
        "subset": "mvtec_u13",
        "split_fix_commit": "178a2eb",
        "split_ids_sha256": split_sha,
        "total_test_ids": total_test_ids,
        "categories": cats,
        "num_categories": len(cats),
        "arms": list(ALL_5_ARMS),
        "g3_seeds": g3_seeds,
        "g3_backbone": "resnet18_unet",
        "g3_img_size": int(args.g3_img_size),
        "unet_epochs": int(args.unet_epochs),
        "num_gen_per_cat": int(args.num_gen_per_cat),
        "max_test_per_cat": int(args.max_test_per_cat),
        "feather_px": int(args.feather_px),
        "champion_expected_sha256": EXPECTED_CHAMPION_SHA256,
        "peft_load_meta": peft_load_meta,
        "synth_cache_dir": str(cache_root),
        "eval_elapsed_s_sum": round(eval_elapsed_sum, 2),
        "gen_latency_s": {
            "anomalyany": _lat_stats(aa_times),
            "uniflow_in_ode": _lat_stats(uf_in_ode_times),
            "uniflow_unclamped": _lat_stats(uf_uncl_times),
        },
        "g1_summary": g1_summary,
        "g2_summary": g2_summary,
        "g3_5seed_summary": g3_5seed_summary,
        "g3_per_seed_macro": g3_per_seed_macro,
        "paired_statistics": paired_stats,
        "table3_parity_check": table3_parity,
        "g1_per_category": g1_pc,
        "g2_per_category": g2_pc,
        "g3_per_category_5seed": g3_per_cat_5seed,
        "g3_per_seed_per_category": g3_pc,
        "split_ids_per_category": split_ids_pc,
    }
    atomic_write_json(out_path, report)

    print("=== P1 SYMMETRIC 5-SEED SUMMARY (MVTec U-13, seeds=" + ",".join(seed_strs) + ") ===", flush=True)
    print(f"split_ids_sha256={split_sha} | total_test_ids={total_test_ids} | out={out_path}", flush=True)
    for arm in ALL_5_ARMS:
        s = g3_5seed_summary[arm]
        g1 = g1_summary[arm]
        print(
            f"  {arm:30s} | OutPSNR={g1['outside_psnr_db']:6.2f} | "
            f"P-AUROC={s['pixel_auroc']['mean']:.4f}±{s['pixel_auroc']['std']:.4f} | "
            f"P-AP={s['pixel_ap']['mean']:.4f}±{s['pixel_ap']['std']:.4f} | "
            f"PRO30={s['aupro30']['mean']:.4f}±{s['aupro30']['std']:.4f} | "
            f"I-AUROC={s['image_auroc']['mean']:.4f}±{s['image_auroc']['std']:.4f}",
            flush=True,
        )
    print("\n--- Key 13-Cat Paired 5-Seed Deltas ---", flush=True)
    for label in (
        "uniflow_k1_in_ode_minus_anomalyany_feathered_px4",
        "uniflow_k1_posthoc_feathered_minus_anomalyany_feathered_px4",
        "uniflow_k1_unclamped_minus_anomalyany_unclamped",
    ):
        blk = paired_stats["comparisons_5seed_cat_mean"][label]
        print(f"  [{label}]", flush=True)
        for mk in ("pixel_auroc", "pixel_ap", "aupro30", "image_auroc"):
            st = blk[mk]
            print(
                f"    {mk:12s}: Δ={st['mean_delta']:+.4f} CI95={st['ci95']} "
                f"wins={st['wins_str']} p={st['wilcoxon_p']}",
                flush=True,
            )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--phase",
        choices=("prepare_manifest", "gen_anomalyany", "gen_uniflow", "eval_g123_5seed", "merge"),
        required=True,
    )
    p.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    p.add_argument("--mmad-dir", type=Path, default=DEFAULT_MMAD_DIR)
    p.add_argument("--allow-heldout-final", action="store_true")
    p.add_argument("--categories", type=str, default=None, help="Optional comma-separated subset for smoke test")

    # Sharding
    p.add_argument("--worker-idx", type=int, default=0, help="Image-level worker index for gen_anomalyany (0..31)")
    p.add_argument("--num-workers", type=int, default=32, help="Total workers for gen_anomalyany")
    p.add_argument("--shard-idx", type=int, default=0, help="Category shard index for gen_uniflow / eval_g123_5seed")
    p.add_argument("--num-shards", type=int, default=8, help="Total shards for gen_uniflow / eval_g123_5seed")

    # Model paths
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--sensenova-repo", type=Path, default=DEFAULT_SENSENOVA_REPO)
    p.add_argument("--peft-adapter", type=Path, default=DEFAULT_PEFT_ADAPTER)
    p.add_argument("--allow-custom-adapter", action="store_true", default=False)
    p.add_argument("--dinov2-path", type=Path, default=DEFAULT_DINOV2_PATH)
    p.add_argument("--resnet-weights", type=Path, default=DEFAULT_RESNET_WEIGHTS)
    p.add_argument("--sd15-dir", type=Path, default=DEFAULT_SD15_DIR)
    p.add_argument("--openai-dir", type=Path, default=DEFAULT_OPENAI_DIR)
    p.add_argument("--clip-repo", type=Path, default=DEFAULT_CLIP_REPO)
    p.add_argument("--anomalyany-repo", type=Path, default=DEFAULT_ANOMALYANY_REPO)

    # Locked protocol hyperparams
    p.add_argument("--num-gen-per-cat", type=int, default=32)
    p.add_argument("--max-test-per-cat", type=int, default=40)
    p.add_argument("--num-ode-steps", type=int, default=20)
    p.add_argument("--cfg-scale", type=float, default=3.5)
    p.add_argument("--target-pixels", type=int, default=512 * 512)
    p.add_argument("--anomalyany-steps", type=int, default=200)
    p.add_argument("--eval-size", type=int, default=256)
    p.add_argument("--ruler-size", type=int, default=518)
    p.add_argument("--g3-img-size", type=int, default=256)
    p.add_argument("--unet-epochs", type=int, default=30)
    p.add_argument("--unet-base-ch", type=int, default=32)
    p.add_argument("--feather-px", type=int, default=4)
    p.add_argument("--topk-frac", type=float, default=0.005)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--g3-seeds", type=str, default="42,43,44,45,46")

    # Reference & merge options
    p.add_argument("--ref-in-ode-json", type=Path, default=DEFAULT_REF_IN_ODE_JSON)
    p.add_argument("--ref-unclamped-json", type=Path, default=DEFAULT_REF_UNCLAMPED_JSON)
    p.add_argument("--anomalyany-json", type=Path, default=DEFAULT_ANOMALYANY_JSON)
    p.add_argument("--merge-shards", type=str, nargs="+", default=None)
    p.add_argument("--allow-partial-merge", action="store_true", default=False)
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.phase == "prepare_manifest":
        return run_prepare_manifest(args)
    if args.phase == "gen_anomalyany":
        return run_gen_anomalyany(args)
    if args.phase == "gen_uniflow":
        return run_gen_uniflow(args)
    if args.phase == "eval_g123_5seed":
        return run_eval_g123_5seed(args)
    if args.phase == "merge":
        return run_merge(args)
    raise ValueError(f"Unknown phase: {args.phase}")


if __name__ == "__main__":
    raise SystemExit(main())
