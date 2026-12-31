#!/usr/bin/env python3
"""ICML 2027 Rebuttal Arsenal Extras: Multi-Category Latency, Fixed-Target 2x2 Repair, and MMAD-BBox Per-Suite Breakdown.

Three self-contained, resumable evaluation modes (plus shard-merge modes) using locked offline models and results:

  1. `--mode multicat_latency` (+ `--mode merge_multicat_latency`):
     - Strict same-boundary isolated single-image latency benchmark across 4 diverse MVTec U-13 categories
       (`bottle`, `hazelnut`, `metal_nut`, `wood`) using the materialized `p1_5seed/synth_cache/shared/`
       normal + mask + prompt inputs preloaded into RAM (zero disk I/O during timing, G3 excluded,
       `torch.cuda.synchronize()` bracketing every single call, `512^2`, `feather_px=4`).
     - Supports category-level sharding (`--shard-idx 0..3 --num-shards 4`, 1 category per GPU).
     - Benchmarks:
         * `uniflow_k1_unclamped`  : UniFlow-IAD v3 Champion (`--merge-peft`, 20-step ODE, K=1, unclamped; 1 warmup + n=10)
         * `uniflow_k1_in_ode`     : UniFlow-IAD v3 Champion (`--merge-peft`, 20-step ODE, K=1, in-ODE feathered px=4; 1 warmup + n=10)
         * `anomagic_20step`       : Anomagic (SD1.5 + IP-Adapter + ControlNet, 20 steps, strength=0.6; 1 warmup + n=10)
         * `anomalyany_200step`    : AnomalyAny (CVPR'25, 200-step SD1.5 + Attend-and-Excite + CLIP; 1 warmup + n=3)
     - Saves per-category JSONs and merged `multicat_latency_summary.json` (mean +- std, median, exact speedup ratios
       per category and macro-4-category average).

  2. `--mode fixed_target_repair` (+ `--mode merge_fixed_target_repair`):
     - Eliminates any predicted-box target-selection confound on the exact locked 120 multi-defect closed-loop
       images (`60 MVTec-AD + 60 VisA`, 100% locked to `icml_killshot_ablations/autonomous_closed_loop_*.json`).
     - Scores ALL 4 factorial arms (`UU = champion_auto`, `UB = base_same_box`, `BU = uniflow_on_base_box`,
       `BB = base_auto`) + `Placebo` (`champion_placebo`) + `RefCopy` (`ref_copy_same_box`) + `Telea`
       (`telea_same_box`) across ALL 3 independent frozen visual detectors (`dinov2_l`, `patchcore_wrn50`,
       `clip_vitl14_336`) under THREE preassigned, prediction-independent target definitions:
         1. `largest_gt_comp`      : GT defect connected component with largest pixel area on each image
         2. `hottest_preedit_comp` : GT defect connected component with highest pre-edit frozen `DINOv2-L` score
         3. `union_all_gt`         : union of ALL GT defect pixels on each image (total defect suppression)
       plus an internal `pred_box_matched` parity audit against `rebuttal_hardening/p0/phase1_merged.json`.
     - Auto-reuses persisted arm PNGs from `--img-root` (or `/tmp/p0_imgs` if present); if absent (e.g. ephemeral
       pod `/tmp/p0_imgs` was not retained on shared storage), deterministically regenerates and persists all
       7-arm PNGs with identical seeds/manifests/boxes as `eval_p0_repair_hardening.py`. Supports 4-GPU sharding
       (`--shard-idx 0..3 --num-shards 4`) or single-GPU (`--num-shards 1`).
     - Computes exact `N=120` full-cohort AND `n=76` shared-valid paired means, 10,000-resample bootstrap 95% CIs,
       and full-precision two-sided Wilcoxon p-values for Box Swap A (`UU-BU`), Box Swap B (`UB-BB`),
       Render Swap A (`UU-UB`), Render Swap B (`BU-BB`), End-to-End (`UU-BB`), Interaction (`(UU-UB)-(BU-BB)`),
       and Controls (`UU-Placebo`, `UU-RefCopy`, `UU-Telea`, `BU-Placebo`) -> `fixed_target_repair_summary.json`.

  3. `--mode mmad_bbox_persuite` (pure CPU):
     - Reads the locked official MMAD-BBox evaluation JSONs and per-image JSONLs for `UniFlow-IAD (v3 Champion)`,
       `UniFlow-IAD Stage-1 (Arm B s300)`, `AD-Copilot-7B-Thinking`, and all saved Table 4A baselines on disk,
       computing exact per-suite (`DS-MVTec`, `VisA`, `MVTec-LOCO`, `GoodsAD`), micro-5076 overall, and macro-4-suite
       `Union mIoU`, `ACC@0.5`, and `ACC@0.3` plus paired bootstrap / Wilcoxon / McNemar contrasts vs
       `AD-Copilot-7B-Thinking` -> `mmad_bbox_persuite_summary.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Locked Default Paths
# ---------------------------------------------------------------------------

DATA_ROOT = Path("data")
MODELS_DIR = DATA_ROOT / "models"
RESULTS_ROOT = DATA_ROOT / "work" / "final_paper_results"
CHAMPION_RESULTS_ROOT = RESULTS_ROOT / "uniflow_iad_v3_champion"
REBUTTAL_ROOT = CHAMPION_RESULTS_ROOT / "rebuttal_hardening"

DEFAULT_OUT_DIR = REBUTTAL_ROOT / "rebuttal_arsenal"
DEFAULT_P1_CACHE_ROOT = REBUTTAL_ROOT / "p1_5seed" / "synth_cache"
DEFAULT_P0_PHASE1_MERGED = REBUTTAL_ROOT / "p0" / "phase1_merged.json"
DEFAULT_CLOSED_LOOP_DIR = CHAMPION_RESULTS_ROOT / "icml_killshot_ablations"
DEFAULT_EPHEMERAL_P0_IMGS = Path("/tmp/p0_imgs")

DEFAULT_MODEL_DIR = MODELS_DIR / "sensenova" / "SenseNova-U1.5-8B-MoT"
DEFAULT_SENSENOVA_REPO = MODELS_DIR / "ref_code" / "SenseNova-U1"
DEFAULT_CHAMPION_ADAPTER = (
    DATA_ROOT / "work" / "ckpts" / "uniflow_v3_1_dapo_armB_s300" / "step_00000015" / "und_lora_adapter"
)

DEFAULT_ANOMAGIC_SPACE_REPO = MODELS_DIR / "ref_code" / "Anomagic_space"
DEFAULT_ANOMAGIC_MODEL_DIR = MODELS_DIR / "external_sota" / "Anomagic"
DEFAULT_ANOMAGIC_BASE_SD_DIR = MODELS_DIR / "external_sota" / "Realistic_Vision_V4.0_noVAE"

DEFAULT_SD15_DIR = MODELS_DIR / "external_sota" / "stable-diffusion-v1-5"
DEFAULT_OPENAI_DIR = MODELS_DIR / "openai"
DEFAULT_CLIP_REPO = MODELS_DIR / "ref_code" / "CLIP"
DEFAULT_ANOMALYANY_REPO = MODELS_DIR / "ref_code" / "AnomalyAny"

DEFAULT_DINOV2_PATH = MODELS_DIR / "facebook" / "dinov2-large"
DEFAULT_WRN50_DIR = MODELS_DIR / "torchvision" / "wide_resnet50_2_tv_in1k"
DEFAULT_CLIP_PATH = MODELS_DIR / "openai" / "ViT-L-14-336px.pt"

DEFAULT_LATENCY_CATS: tuple[str, ...] = ("bottle", "hazelnut", "metal_nut", "wood")
LATENCY_METHODS: tuple[str, ...] = (
    "uniflow_k1_unclamped",
    "uniflow_k1_in_ode",
    "anomagic_20step",
    "anomalyany_200step",
)

ALL_7_ARMS: tuple[str, ...] = (
    "champion_auto",
    "base_same_box",
    "uniflow_on_base_box",
    "base_auto",
    "champion_placebo",
    "ref_copy_same_box",
    "telea_same_box",
)
ARM_SHORT_ALIASES: dict[str, str] = {
    "champion_auto": "UU",
    "base_same_box": "UB",
    "uniflow_on_base_box": "BU",
    "base_auto": "BB",
    "champion_placebo": "Placebo",
    "ref_copy_same_box": "RefCopy",
    "telea_same_box": "Telea",
}
DETECTOR_NAMES: tuple[str, ...] = (
    "dinov2_l",
    "patchcore_wrn50",
    "clip_vitl14_336",
)
FIXED_TARGET_DEFS: tuple[str, ...] = (
    "largest_gt_comp",
    "hottest_preedit_comp",
    "union_all_gt",
)
ALL_TARGET_DEFS: tuple[str, ...] = FIXED_TARGET_DEFS + ("pred_box_matched",)

MMAD_BBOX_SUITES: tuple[str, ...] = ("DS-MVTec", "VisA", "MVTec-LOCO", "GoodsAD")

# Locked Table 4A MMAD-BBox evaluation files on disk
MMAD_BBOX_MODELS: tuple[tuple[str, str, Path, Path | None], ...] = (
    (
        "uniflow_v3_champion",
        "UniFlow-IAD (v3 Champion, NT)",
        CHAMPION_RESULTS_ROOT / "pillar3_understanding" / "v3_champion_mmad_bbox_5076.official_eval.json",
        CHAMPION_RESULTS_ROOT / "pillar3_understanding" / "v3_champion_mmad_bbox_5076.official_eval.per_image.jsonl",
    ),
    (
        "uniflow_stage1_armB_s300",
        "UniFlow-IAD Stage-1 (Arm B s300, NT)",
        CHAMPION_RESULTS_ROOT / "stage1_ablation_armB_s300" / "stage1_armB_s300_mmad_bbox_5076.official_eval.json",
        CHAMPION_RESULTS_ROOT / "stage1_ablation_armB_s300" / "stage1_armB_s300_mmad_bbox_5076.official_eval.per_image.jsonl",
    ),
    (
        "ad_copilot_7b_thinking",
        "AD-Copilot-7B-Thinking",
        RESULTS_ROOT / "pillar3_understanding" / "ad_copilot_thinking_7b" / "ad_copilot_mmad_bbox.official_eval.json",
        RESULTS_ROOT / "pillar3_understanding" / "ad_copilot_thinking_7b" / "ad_copilot_mmad_bbox.official_eval.per_image.jsonl",
    ),
    (
        "adopd_4b",
        "ADOPD-4B",
        RESULTS_ROOT / "pillar3_understanding" / "adopd_4b" / "adopd_mmad_bbox.official_eval.json",
        RESULTS_ROOT / "pillar3_understanding" / "adopd_4b" / "adopd_mmad_bbox.official_eval.per_image.jsonl",
    ),
    (
        "glm41v_9b_thinking_max4096",
        "GLM-4.1V-9B-Thinking (max4096)",
        RESULTS_ROOT / "pillar3_understanding" / "glm41v_9b_thinking" / "glm41v_mmad_bbox_max4096.official_eval.json",
        RESULTS_ROOT / "pillar3_understanding" / "glm41v_9b_thinking" / "glm41v_mmad_bbox_max4096.official_eval.per_image.jsonl",
    ),
    (
        "glm41v_9b_thinking_default",
        "GLM-4.1V-9B-Thinking (default)",
        RESULTS_ROOT / "pillar3_understanding" / "glm41v_9b_thinking" / "glm41v_mmad_bbox.official_eval.json",
        RESULTS_ROOT / "pillar3_understanding" / "glm41v_9b_thinking" / "glm41v_mmad_bbox.official_eval.per_image.jsonl",
    ),
    (
        "base_sensenova_u15_nt",
        "Base SenseNova-U1.5 (NT)",
        RESULTS_ROOT / "pillar3_understanding" / "base_sensenova" / "base_mmad_bbox.json",
        None,
    ),
    (
        "bagel_7b_mot",
        "BAGEL-7B-MoT",
        RESULTS_ROOT / "pillar3_understanding" / "bagel_7b_mot" / "bagel_mmad_bbox.official_eval.json",
        RESULTS_ROOT / "pillar3_understanding" / "bagel_7b_mot" / "bagel_mmad_bbox.official_eval.per_image.jsonl",
    ),
    (
        "qwen35_9b",
        "Qwen3.5-9B",
        RESULTS_ROOT / "pillar3_understanding" / "qwen35_9b" / "qwen35_mmad_bbox.official_eval.json",
        RESULTS_ROOT / "pillar3_understanding" / "qwen35_9b" / "qwen35_mmad_bbox.official_eval.per_image.jsonl",
    ),
    (
        "omnigen2",
        "OmniGen2",
        RESULTS_ROOT / "pillar3_understanding" / "omnigen2" / "omnigen2_mmad_bbox.official_eval.json",
        RESULTS_ROOT / "pillar3_understanding" / "omnigen2" / "omnigen2_mmad_bbox.official_eval.per_image.jsonl",
    ),
    (
        "internvl35_8b",
        "InternVL3.5-8B",
        RESULTS_ROOT / "pillar3_understanding" / "internvl35_8b" / "internvl35_mmad_bbox.official_eval.json",
        RESULTS_ROOT / "pillar3_understanding" / "internvl35_8b" / "internvl35_mmad_bbox.official_eval.per_image.jsonl",
    ),
)


# ---------------------------------------------------------------------------
# Generic Atomic IO & Statistical Helpers (CPU-safe, 10k bootstrap, Wilcoxon)
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_save_png(im: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.png")
    im.convert("RGB").save(tmp, format="PNG")
    os.replace(tmp, path)


def is_valid_png(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 100:
        return False
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def _summarize_latency_times(times: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(times, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean_s": None, "std_s": None, "median_s": None, "min_s": None, "max_s": None, "samples_s": []}
    return {
        "n": int(arr.size),
        "mean_s": round(float(arr.mean()), 4),
        "std_s": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 4),
        "median_s": round(float(np.median(arr)), 4),
        "min_s": round(float(arr.min()), 4),
        "max_s": round(float(arr.max()), 4),
        "samples_s": [round(float(x), 4) for x in arr.tolist()],
    }


def _safe_ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or abs(float(den)) < 1e-12:
        return None
    return round(float(num) / float(den), 4)


def compute_paired_stats_10k(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired delta, 10,000-resample bootstrap 95% CI, win rate, and FULL-PRECISION two-sided Wilcoxon p-value."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        return {
            "n": 0,
            "mean_a": None,
            "mean_b": None,
            "mean_delta": None,
            "median_delta": None,
            "ci95": [None, None],
            "win_rate_a_gt_b": None,
            "wilcoxon_p": None,
        }
    diff = a - b
    mean_d = float(np.mean(diff))
    rng = np.random.default_rng(int(seed))
    # Chunked bootstrap so large N (e.g. 5076 x 10000) stays low-memory and fast
    n = int(diff.size)
    boot_means = np.empty(int(n_boot), dtype=np.float64)
    chunk = max(1, min(int(n_boot), max(250, 2_000_000 // max(1, n))))
    pos = 0
    while pos < int(n_boot):
        c = min(chunk, int(n_boot) - pos)
        idx = rng.integers(0, n, size=(c, n))
        boot_means[pos : pos + c] = np.mean(diff[idx], axis=1)
        pos += c
    lo, hi = np.percentile(boot_means, [2.5, 97.5])

    if np.any(np.abs(diff) > 1e-12):
        try:
            from scipy.stats import wilcoxon

            p_val = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
        except Exception:
            signs = rng.choice([-1.0, 1.0], size=(int(n_boot), n))
            perm_means = np.abs(np.mean(signs * diff[None, :], axis=1))
            p_val = float((np.sum(perm_means >= abs(mean_d)) + 1) / (int(n_boot) + 1))
    else:
        p_val = 1.0

    return {
        "n": n,
        "mean_a": round(float(np.mean(a)), 6),
        "mean_b": round(float(np.mean(b)), 6),
        "mean_delta": round(mean_d, 6),
        "median_delta": round(float(np.median(diff)), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "win_rate_a_gt_b": round(float(np.mean(diff > 0.0)), 4),
        "n_pos": int(np.sum(diff > 1e-12)),
        "n_neg": int(np.sum(diff < -1e-12)),
        "n_tie": int(np.sum(np.abs(diff) <= 1e-12)),
        "wilcoxon_p": p_val,
    }


def compute_mcnemar_exact(hits_a: Sequence[int | bool], hits_b: Sequence[int | bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes."""
    a = np.asarray(hits_a, dtype=np.int64)
    b = np.asarray(hits_b, dtype=np.int64)
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        from scipy.stats import binomtest

        p_val = float(binomtest(min(n10, n01), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_a_only": n10,
        "n_b_only": n01,
        "n_discordant": n_disc,
        "mcnemar_p": p_val,
    }


def compute_single_arm_summary(vals: Sequence[float], *, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "ci95": [None, None]}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    bmeans = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 6),
        "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 6),
        "median": round(float(np.median(arr)), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
    }


# ===========================================================================
# MODE 1: Multi-Category Isolated Single-Image Latency Benchmark
# ===========================================================================


def _preload_latency_samples_for_cat(
    cache_root: Path,
    manifest: Mapping[str, Any],
    category: str,
    n_needed: int,
) -> list[dict[str, Any]]:
    """Preload `(normal_pil, mask_bool, defect_desc, prompt, ode_seed)` into RAM for zero-I/O timing."""
    cat_tasks = sorted(
        [t for t in manifest["tasks"] if str(t["category"]) == category],
        key=lambda x: int(x["gi"]),
    )
    if len(cat_tasks) < n_needed:
        raise RuntimeError(
            f"Category {category!r} has only {len(cat_tasks)} tasks in {cache_root / 'manifest.json'}, "
            f"need {n_needed}"
        )
    samples: list[dict[str, Any]] = []
    for t in cat_tasks[:n_needed]:
        norm_p = cache_root / str(t["normal_rel"])
        mask_p = cache_root / str(t["mask_rel"])
        with Image.open(norm_p) as im_n:
            n_pil = im_n.convert("RGB").copy()
        with Image.open(mask_p) as im_m:
            m_bool = (np.asarray(im_m.convert("L")) > 127).copy()
        samples.append({
            "gi": int(t["gi"]),
            "category": category,
            "ode_seed": int(t["ode_seed"]),
            "defect_desc": str(t["defect_desc"]),
            "prompt": str(t["prompt"]),
            "img_size_wh": list(t.get("img_size_wh", list(n_pil.size))),
            "mask_area_px": int(m_bool.sum()),
            "normal_pil": n_pil,
            "mask_bool": m_bool,
        })
    return samples


def _compute_latency_speedups(results_map: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    def _get(m: str, k: str) -> float | None:
        return results_map.get(m, {}).get(k)

    uf_in_mean = _get("uniflow_k1_in_ode", "mean_s")
    uf_in_med = _get("uniflow_k1_in_ode", "median_s")
    uf_un_mean = _get("uniflow_k1_unclamped", "mean_s")
    uf_un_med = _get("uniflow_k1_unclamped", "median_s")
    am_mean = _get("anomagic_20step", "mean_s")
    am_med = _get("anomagic_20step", "median_s")
    aa_mean = _get("anomalyany_200step", "mean_s")
    aa_med = _get("anomalyany_200step", "median_s")

    overhead_s = (
        round(float(uf_in_mean) - float(uf_un_mean), 4)
        if (uf_in_mean is not None and uf_un_mean is not None)
        else None
    )
    overhead_pct = (
        round(100.0 * (float(uf_in_mean) - float(uf_un_mean)) / max(float(uf_un_mean), 1e-9), 2)
        if (uf_in_mean is not None and uf_un_mean is not None)
        else None
    )
    return {
        "anomalyany_over_uniflow_in_ode_mean_x": _safe_ratio(aa_mean, uf_in_mean),
        "anomalyany_over_uniflow_in_ode_median_x": _safe_ratio(aa_med, uf_in_med),
        "anomalyany_over_uniflow_unclamped_mean_x": _safe_ratio(aa_mean, uf_un_mean),
        "anomalyany_over_uniflow_unclamped_median_x": _safe_ratio(aa_med, uf_un_med),
        "anomalyany_over_anomagic_mean_x": _safe_ratio(aa_mean, am_mean),
        "anomagic_over_uniflow_in_ode_mean_x": _safe_ratio(am_mean, uf_in_mean),
        "uniflow_in_ode_over_anomagic_mean_x": _safe_ratio(uf_in_mean, am_mean),
        "uniflow_in_ode_over_anomagic_median_x": _safe_ratio(uf_in_med, am_med),
        "in_ode_overhead_over_unclamped_s": overhead_s,
        "in_ode_overhead_over_unclamped_pct": overhead_pct,
    }


def _bench_single_category_latency(
    *,
    category: str,
    samples: Sequence[dict[str, Any]],
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    import torch
    from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter
    from tools.eval_generation_suite import generate_sensenova_inject, load_gen_peft_adapter
    from tools.eval_p1_baselines_5seed import LocalAnomagicWrapper
    from tools.eval_p1_symmetric_5seed import LocalAnomalyAnyWrapper

    t_cat0 = time.time()
    n_warmup = int(args.n_warmup)
    n_uf = int(args.n_uniflow)
    n_am = int(args.n_anomagic)
    n_aa = int(args.n_anomalyany)
    results: dict[str, Any] = {}

    # 1. UniFlow-IAD v3 Champion (--merge-peft, 20-step ODE, 512^2, feather_px=4, K=1 unclamped & in-ODE)
    print(f"[multicat_latency:{category}] Loading UniFlow-IAD v3 Champion on {device}...", flush=True)
    t_load = time.time()
    uf_adapter = SenseNovaFixpointAdapter(
        args.model_dir,
        args.sensenova_repo,
        device=device,
        dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
    )
    peft_meta = load_gen_peft_adapter(uf_adapter, peft_adapter=args.champion_adapter, merge_peft=True)
    assert peft_meta.get("merged_peft") is True, f"Expected merged_peft=True, got {peft_meta}"
    print(f"[multicat_latency:{category}] Loaded UniFlow Champion in {time.time() - t_load:.1f}s", flush=True)

    for method_key, is_unclamped in (
        ("uniflow_k1_unclamped", True),
        ("uniflow_k1_in_ode", False),
    ):
        for wi in range(n_warmup):
            sw = samples[wi % len(samples)]
            _ = generate_sensenova_inject(
                uf_adapter,
                sw["normal_pil"],
                sw["mask_bool"],
                sw["prompt"],
                num_steps=int(args.uniflow_steps),
                cfg_scale=float(args.uniflow_cfg_scale),
                target_pixels=int(args.target_pixels),
                seed=int(sw["ode_seed"]),
                disable_adapter=False,
                unclamped=is_unclamped,
                feather_px=int(args.feather_px),
                same_weight_keep=True,
            )
        times: list[float] = []
        for s in samples[:n_uf]:
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = generate_sensenova_inject(
                uf_adapter,
                s["normal_pil"],
                s["mask_bool"],
                s["prompt"],
                num_steps=int(args.uniflow_steps),
                cfg_scale=float(args.uniflow_cfg_scale),
                target_pixels=int(args.target_pixels),
                seed=int(s["ode_seed"]),
                disable_adapter=False,
                unclamped=is_unclamped,
                feather_px=int(args.feather_px),
                same_weight_keep=True,
            )
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        res = _summarize_latency_times(times)
        results[method_key] = res
        print(
            f"[multicat_latency:{category}] {method_key}: "
            f"mean={res['mean_s']:.4f}s std={res['std_s']:.4f}s median={res['median_s']:.4f}s (n={res['n']})",
            flush=True,
        )

    del uf_adapter
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # 2. Anomagic (20-step DPMSolverMultistep inpaint, strength=0.6, ip_scale=0.1, guidance_scale=7.5)
    print(f"[multicat_latency:{category}] Loading Anomagic on {device}...", flush=True)
    t_load = time.time()
    am_wrapper = LocalAnomagicWrapper(
        args.anomagic_space_repo,
        args.anomagic_model_dir,
        args.anomagic_base_sd_dir,
        device=device,
        dtype=torch.float16 if device.startswith("cuda") else torch.float32,
    )
    print(f"[multicat_latency:{category}] Loaded Anomagic in {time.time() - t_load:.1f}s", flush=True)

    for wi in range(n_warmup):
        sw = samples[wi % len(samples)]
        _ = am_wrapper.generate(
            sw["normal_pil"],
            sw["mask_bool"],
            sw["prompt"],
            sw["defect_desc"],
            num_steps=int(args.anomagic_steps),
            strength=float(args.anomagic_strength),
            ip_scale=float(args.anomagic_ip_scale),
            guidance_scale=float(args.anomagic_guidance_scale),
            seed=int(sw["ode_seed"]),
        )
    am_times: list[float] = []
    for s in samples[:n_am]:
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = am_wrapper.generate(
            s["normal_pil"],
            s["mask_bool"],
            s["prompt"],
            s["defect_desc"],
            num_steps=int(args.anomagic_steps),
            strength=float(args.anomagic_strength),
            ip_scale=float(args.anomagic_ip_scale),
            guidance_scale=float(args.anomagic_guidance_scale),
            seed=int(s["ode_seed"]),
        )
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        am_times.append(time.perf_counter() - t0)
    results["anomagic_20step"] = _summarize_latency_times(am_times)
    print(
        f"[multicat_latency:{category}] anomagic_20step: "
        f"mean={results['anomagic_20step']['mean_s']:.4f}s std={results['anomagic_20step']['std_s']:.4f}s "
        f"median={results['anomagic_20step']['median_s']:.4f}s (n={results['anomagic_20step']['n']})",
        flush=True,
    )

    del am_wrapper
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # 3. AnomalyAny (CVPR'25, 200-step SD1.5 + Attend-and-Excite + CLIP; 1 warmup + n=3)
    print(f"[multicat_latency:{category}] Loading AnomalyAny on {device}...", flush=True)
    t_load = time.time()
    aa_wrapper = LocalAnomalyAnyWrapper(
        sd15_dir=args.sd15_dir,
        openai_dir=args.openai_dir,
        clip_repo=args.clip_repo,
        anomalyany_repo=args.anomalyany_repo,
        device=device,
        num_steps=int(args.anomalyany_steps),
    )
    print(f"[multicat_latency:{category}] Loaded AnomalyAny in {time.time() - t_load:.1f}s", flush=True)

    for wi in range(n_warmup):
        sw = samples[wi % len(samples)]
        _ = aa_wrapper.generate(
            sw["normal_pil"],
            sw["mask_bool"],
            category,
            sw["defect_desc"],
            sw["prompt"],
            seed=int(sw["ode_seed"]),
        )
    aa_times: list[float] = []
    for s in samples[:n_aa]:
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = aa_wrapper.generate(
            s["normal_pil"],
            s["mask_bool"],
            category,
            s["defect_desc"],
            s["prompt"],
            seed=int(s["ode_seed"]),
        )
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        aa_times.append(time.perf_counter() - t0)
    results["anomalyany_200step"] = _summarize_latency_times(aa_times)
    print(
        f"[multicat_latency:{category}] anomalyany_200step: "
        f"mean={results['anomalyany_200step']['mean_s']:.4f}s std={results['anomalyany_200step']['std_s']:.4f}s "
        f"median={results['anomalyany_200step']['median_s']:.4f}s (n={results['anomalyany_200step']['n']})",
        flush=True,
    )

    del aa_wrapper
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    return {
        "schema_version": "rebuttal_arsenal_multicat_latency_cat_v1",
        "created_utc": utc_now_iso(),
        "category": category,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "protocol": {
            "source_cache": str(args.p1_cache_root),
            "preloaded_in_ram": True,
            "g3_excluded": True,
            "cuda_synchronize_bracketed": True,
            "target_pixels": int(args.target_pixels),
            "feather_px": int(args.feather_px),
            "n_warmup": n_warmup,
            "n_uniflow": n_uf,
            "n_anomagic": n_am,
            "n_anomalyany": n_aa,
            "uniflow_steps": int(args.uniflow_steps),
            "uniflow_cfg_scale": float(args.uniflow_cfg_scale),
            "anomagic_steps": int(args.anomagic_steps),
            "anomagic_strength": float(args.anomagic_strength),
            "anomagic_ip_scale": float(args.anomagic_ip_scale),
            "anomagic_guidance_scale": float(args.anomagic_guidance_scale),
            "anomalyany_steps": int(args.anomalyany_steps),
        },
        "sample_meta": [
            {
                "gi": s["gi"],
                "ode_seed": s["ode_seed"],
                "defect_desc": s["defect_desc"],
                "img_size_wh": s["img_size_wh"],
                "mask_area_px": s["mask_area_px"],
            }
            for s in samples
        ],
        "peft_load_meta": peft_meta,
        "results": results,
        "speedup_ratios": _compute_latency_speedups(results),
        "elapsed_s": round(time.time() - t_cat0, 2),
    }


def merge_multicat_latency(args: argparse.Namespace) -> dict[str, Any]:
    cats = [c.strip() for c in str(args.categories).split(",") if c.strip()]
    cat_dir = args.out_dir / "multicat_latency"
    per_cat: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for cat in cats:
        p = cat_dir / f"cat_{cat}.json"
        if not p.is_file():
            missing.append(cat)
        else:
            per_cat[cat] = json.loads(p.read_text(encoding="utf-8"))
    if missing and not args.allow_partial_merge:
        raise FileNotFoundError(f"Missing multicat_latency per-category JSONs for: {missing} in {cat_dir}")

    macro_by_method: dict[str, Any] = {}
    pooled_by_method: dict[str, Any] = {}
    for m in LATENCY_METHODS:
        cat_means = [
            float(per_cat[c]["results"][m]["mean_s"])
            for c in cats
            if c in per_cat and per_cat[c]["results"].get(m, {}).get("mean_s") is not None
        ]
        cat_medians = [
            float(per_cat[c]["results"][m]["median_s"])
            for c in cats
            if c in per_cat and per_cat[c]["results"].get(m, {}).get("median_s") is not None
        ]
        all_samples: list[float] = []
        for c in cats:
            if c in per_cat and m in per_cat[c]["results"]:
                all_samples.extend(per_cat[c]["results"][m].get("samples_s", []))
        macro_by_method[m] = {
            "n_categories": len(cat_means),
            "mean_s": round(float(np.mean(cat_means)), 4) if cat_means else None,
            "std_across_cats_s": round(float(np.std(cat_means, ddof=1)), 4) if len(cat_means) > 1 else 0.0,
            "median_s": round(float(np.mean(cat_medians)), 4) if cat_medians else None,
            "per_category_mean_s": {
                c: per_cat[c]["results"][m]["mean_s"] for c in cats if c in per_cat and m in per_cat[c]["results"]
            },
        }
        pooled_by_method[m] = _summarize_latency_times(all_samples)

    gpu_names = sorted({str(per_cat[c].get("gpu_name", "unknown")) for c in per_cat})
    summary = {
        "schema_version": "rebuttal_arsenal_multicat_latency_summary_v1",
        "created_utc": utc_now_iso(),
        "categories": [c for c in cats if c in per_cat],
        "missing_categories": missing,
        "gpu_names": gpu_names,
        "protocol": next(iter(per_cat.values()))["protocol"] if per_cat else {},
        "macro_average": {
            "methods": macro_by_method,
            "speedup_ratios": _compute_latency_speedups(macro_by_method),
        },
        "pooled_calls": {
            "methods": pooled_by_method,
            "speedup_ratios": _compute_latency_speedups(pooled_by_method),
        },
        "per_category": {
            c: {
                "gpu_name": per_cat[c].get("gpu_name"),
                "results": per_cat[c]["results"],
                "speedup_ratios": per_cat[c]["speedup_ratios"],
            }
            for c in cats
            if c in per_cat
        },
    }
    out_path = args.out or (args.out_dir / "multicat_latency_summary.json")
    atomic_write_json(out_path, summary)
    print(f"[multicat_latency] Merged summary -> {out_path}", flush=True)
    for m in LATENCY_METHODS:
        mm = macro_by_method[m]
        pm = pooled_by_method[m]
        print(
            f"  MACRO {m:22s}: mean={mm['mean_s']}s (+-{mm['std_across_cats_s']}s across cats), "
            f"pooled={pm['mean_s']} +- {pm['std_s']}s (med={pm['median_s']}s, n={pm['n']})",
            flush=True,
        )
    print(f"  MACRO speedups: {json.dumps(summary['macro_average']['speedup_ratios'])}", flush=True)
    return summary


def run_multicat_latency(args: argparse.Namespace) -> int:
    import torch

    cats = [c.strip() for c in str(args.categories).split(",") if c.strip()]
    shard_idx = int(args.shard_idx)
    num_shards = int(args.num_shards)
    if num_shards < 1 or not (0 <= shard_idx < num_shards):
        raise ValueError(f"Invalid shard_idx={shard_idx} for num_shards={num_shards}")
    my_cats = [c for i, c in enumerate(cats) if (i % num_shards) == shard_idx]

    manifest_path = args.p1_cache_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"p1_5seed synth_cache manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_needed = max(int(args.n_uniflow), int(args.n_anomagic), int(args.n_anomalyany), int(args.n_warmup))
    cat_dir = args.out_dir / "multicat_latency"
    cat_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[multicat_latency s={shard_idx}/{num_shards}] device={device} "
        f"my_cats={my_cats} n_needed={n_needed}",
        flush=True,
    )
    for cat in my_cats:
        out_cat = cat_dir / f"cat_{cat}.json"
        if out_cat.is_file() and not args.overwrite:
            try:
                existing = json.loads(out_cat.read_text(encoding="utf-8"))
                if all(m in existing.get("results", {}) for m in LATENCY_METHODS):
                    print(f"[multicat_latency:{cat}] Reusing existing {out_cat}", flush=True)
                    continue
            except Exception:
                pass
        samples = _preload_latency_samples_for_cat(args.p1_cache_root, manifest, cat, n_needed)
        payload = _bench_single_category_latency(category=cat, samples=samples, args=args, device=device)
        atomic_write_json(out_cat, payload)
        print(f"[multicat_latency:{cat}] Saved -> {out_cat}", flush=True)

    if num_shards == 1:
        merge_multicat_latency(args)
    return 0


# ===========================================================================
# MODE 2: Fixed-Target 2x2 Factorial Closed-Loop Repair Audit
# ===========================================================================


def _resolve_existing_img_root(img_root: Path) -> Path | None:
    """Return an existing directory containing saved P0 repair PNGs if present."""
    for cand in (img_root, DEFAULT_EPHEMERAL_P0_IMGS):
        if cand is not None and (cand / "mvtec_ad" / "000" / "champion_auto.png").is_file():
            return cand
    return None


def _score_from_maps(
    *,
    m_orig: np.ndarray,
    m_edit: np.ndarray,
    target_mask_hw: np.ndarray,
    other_mask_hw: np.ndarray | None,
) -> dict[str, Any]:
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

    return {
        "orig_target_score": round(s0_tgt, 6),
        "edited_target_score": round(s1_tgt, 6),
        "target_suppression_pct": round(supp_pct, 4),
        "has_non_target_defects": has_other,
        "non_target_retention_pct": round(ret_pct, 4) if ret_pct is not None else None,
    }


def _zero_edit_target_row(
    *,
    sid: str,
    dataset: str,
    idx: int,
    cat: str,
    num_comps: int,
    has_other: bool,
    target_comp_idx: int | None,
) -> dict[str, Any]:
    return {
        "id": sid,
        "dataset": dataset,
        "idx": int(idx),
        "category": cat,
        "num_gt_components": int(num_comps),
        "has_box": False,
        "target_comp_idx": target_comp_idx,
        "orig_target_score": None,
        "edited_target_score": None,
        "target_suppression_pct": 0.0,
        "has_non_target_defects": bool(has_other),
        "non_target_retention_pct": 100.0 if has_other else None,
    }


def run_fixed_target_repair(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    from iadu.fixpoint.fast_cgf import DEFAULT_PROMPT_NORM
    from iadu.fixpoint.radio_comparator import FrozenGeometricRuler
    from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter
    from tools.eval_heldout_suite import (
        ZipImageStore,
        _pil_to_unit_tensor,
        assert_heldout_final_allowed,
        load_peft_or_s1_checkpoint,
    )
    from tools.eval_p0_repair_hardening import (
        OpenAICLIPViTSpatialRuler,
        PatchCoreWRN50Ruler,
        _load_locked_boxes_by_id,
        precompute_cat_ref_manifest,
        snap_box_to_grid,
    )
    from tools.eval_self_diagnosis_repair_closed_loop import (
        _select_stratified_candidates,
        apply_feathered_local_editor,
        box_norm_to_support_mask,
        find_exact_pixel_placebo_support,
        select_target_box_and_component,
    )
    from tools.eval_signed_direction_ablation import DEFAULT_MVTEC_ZIP, DEFAULT_VISA_ZIP

    assert_heldout_final_allowed(bool(args.allow_heldout_final))

    t0 = time.time()
    shard_idx = int(args.shard_idx)
    num_shards = int(args.num_shards)
    if num_shards < 1 or not (0 <= shard_idx < num_shards):
        raise ValueError(f"Invalid shard_idx={shard_idx} for num_shards={num_shards}")

    shard_dir = args.out_dir / "fixed_target_repair"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_out = shard_dir / f"shard_{shard_idx}_of_{num_shards}.json"
    if shard_out.is_file() and not args.overwrite:
        print(f"[fixed_target_repair] Reusing existing shard {shard_out}", flush=True)
        if num_shards == 1:
            merge_fixed_target_repair(args)
        return 0

    img_root = args.img_root or (args.out_dir / "p0_repair_imgs")
    existing_root = _resolve_existing_img_root(img_root)
    read_root = existing_root if existing_root is not None else img_root
    if existing_root is not None:
        print(f"[fixed_target_repair s={shard_idx}/{num_shards}] Found existing PNG root: {existing_root}", flush=True)
    else:
        print(
            f"[fixed_target_repair s={shard_idx}/{num_shards}] Saved P0 PNGs not found at {img_root} or "
            f"{DEFAULT_EPHEMERAL_P0_IMGS}; will deterministically regenerate & persist to {img_root}",
            flush=True,
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen_dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    # 1. Load locked 120 items (60 MVTec-AD + 60 VisA), precomputing full-dataset `cat_ref_manifest` BEFORE sharding
    shard_items: list[dict[str, Any]] = []
    cat_bank_pils: dict[tuple[str, str], list[Image.Image]] = {}
    global_counter = 0

    with ZipImageStore() as store:
        for dataset_name, zip_path in (("mvtec_ad", DEFAULT_MVTEC_ZIP), ("visa", DEFAULT_VISA_ZIP)):
            locked_json = args.closed_loop_dir / f"autonomous_closed_loop_{dataset_name}.json"
            if not locked_json.is_file():
                raise FileNotFoundError(f"Locked autonomous closed-loop JSON not found: {locked_json}")
            sample_ids, locked_by_id = _load_locked_boxes_by_id(locked_json)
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

            cat_ref_manifest = precompute_cat_ref_manifest(candidates, seed=int(args.seed))

            for idx, (cat, s, comps, _train_good) in enumerate(candidates):
                g_i = global_counter
                global_counter += 1
                if (g_i % num_shards) != shard_idx:
                    continue

                sid = f"{dataset_name}::{cat}::{s.image_member}"
                lk = locked_by_id[sid]
                ode_seed = int(args.seed) + idx * 13

                ref_member = cat_ref_manifest[cat]["ref_member"]
                ref_pil = store.read_pil(s.zip_path, ref_member).convert("RGB")
                query_pil = store.read_pil(s.zip_path, s.image_member).convert("RGB")
                if (dataset_name, cat) not in cat_bank_pils:
                    cat_bank_pils[(dataset_name, cat)] = [
                        store.read_pil(s.zip_path, bm).convert("RGB")
                        for bm in cat_ref_manifest[cat]["bank_members"]
                    ]

                # Precompute largest_gt_comp and union_all_gt (100% independent of any predicted box)
                comp_areas = [int((np.asarray(c["mask"]) > 0.5).sum()) for c in comps]
                largest_idx = int(np.argmax(comp_areas))
                largest_mask = np.asarray(comps[largest_idx]["mask"]) > 0.5
                largest_other = (
                    np.logical_or.reduce([np.asarray(c["mask"]) > 0.5 for ci, c in enumerate(comps) if ci != largest_idx])
                    if len(comps) >= 2
                    else None
                )
                union_mask = np.logical_or.reduce([np.asarray(c["mask"]) > 0.5 for c in comps])

                # Champion box & exact-pixel placebo support (verified 100% against locked JSON)
                champ_info: dict[str, Any] = {"has_box": False}
                if lk["champ_has_box"]:
                    b_ch = list(lk["champ_target_box"])
                    sel_ch = select_target_box_and_component([b_ch], comps, selection_mode="first_pred")
                    c_idx_ch = int(sel_ch["target_comp_idx"]) if sel_ch["target_comp_idx"] is not None else 0
                    c_tgt_ch = np.asarray(comps[c_idx_ch]["mask"]) > 0.5
                    oth_ch = [np.asarray(c["mask"]) > 0.5 for ci, c in enumerate(comps) if ci != c_idx_ch]
                    oth_mask_ch = np.logical_or.reduce(oth_ch) if oth_ch else None
                    oth_boxes_ch = [c["bbox_norm"] for ci, c in enumerate(comps) if ci != c_idx_ch]
                    pla_info = find_exact_pixel_placebo_support(
                        b_ch, forbidden_boxes_norm=oth_boxes_ch, grid_size=64, seed=int(args.seed) + idx
                    )
                    if lk["champ_target_box_snapped"] and pla_info["target_box_snapped"] != lk["champ_target_box_snapped"]:
                        raise RuntimeError(
                            f"Snapped box mismatch for {sid}: {pla_info['target_box_snapped']} vs {lk['champ_target_box_snapped']}"
                        )
                    if lk["placebo_box_norm"] and pla_info["placebo_box_norm"] != lk["placebo_box_norm"]:
                        raise RuntimeError(
                            f"Placebo box mismatch for {sid}: {pla_info['placebo_box_norm']} vs {lk['placebo_box_norm']}"
                        )
                    champ_info = {
                        "has_box": True,
                        "target_box": b_ch,
                        "target_box_snapped": pla_info["target_box_snapped"],
                        "target_comp_idx": c_idx_ch,
                        "target_mask_hw": c_tgt_ch,
                        "other_mask_hw": oth_mask_ch,
                        "sup_target": pla_info["target_mask_64"],
                        "sup_placebo": pla_info["placebo_mask_64"],
                        "placebo_box_norm": pla_info["placebo_box_norm"],
                    }

                # Base box support (for both `base_auto` and `uniflow_on_base_box`)
                base_info: dict[str, Any] = {"has_box": False}
                if lk["base_has_box"]:
                    b_ba = list(lk["base_target_box"])
                    sel_ba = select_target_box_and_component([b_ba], comps, selection_mode="first_pred")
                    c_idx_ba = int(sel_ba["target_comp_idx"]) if sel_ba["target_comp_idx"] is not None else 0
                    c_tgt_ba = np.asarray(comps[c_idx_ba]["mask"]) > 0.5
                    oth_ba = [np.asarray(c["mask"]) > 0.5 for ci, c in enumerate(comps) if ci != c_idx_ba]
                    oth_mask_ba = np.logical_or.reduce(oth_ba) if oth_ba else None
                    sup_ba = box_norm_to_support_mask(b_ba, 64, 64)
                    base_info = {
                        "has_box": True,
                        "target_box": b_ba,
                        "target_box_snapped": snap_box_to_grid(b_ba, 64),
                        "target_comp_idx": c_idx_ba,
                        "target_mask_hw": c_tgt_ba,
                        "other_mask_hw": oth_mask_ba,
                        "sup_target": sup_ba,
                    }

                # Load any already-persisted arm PNGs from `read_root`
                arm_pils: dict[str, Image.Image] = {}
                sample_read_dir = read_root / dataset_name / f"{idx:03d}"
                for ak in ALL_7_ARMS:
                    is_champ_arm = ak in ("champion_auto", "champion_placebo", "base_same_box", "ref_copy_same_box", "telea_same_box")
                    active = champ_info["has_box"] if is_champ_arm else base_info["has_box"]
                    if not active:
                        continue
                    p_arm = sample_read_dir / f"{ak}.png"
                    if is_valid_png(p_arm):
                        with Image.open(p_arm) as im_a:
                            arm_pils[ak] = im_a.convert("RGB").copy()

                shard_items.append({
                    "global_idx": g_i,
                    "idx": idx,
                    "id": sid,
                    "dataset": dataset_name,
                    "category": cat,
                    "image_member": s.image_member,
                    "ref_member": ref_member,
                    "ode_seed": ode_seed,
                    "comps": comps,
                    "comp_areas": comp_areas,
                    "largest_idx": largest_idx,
                    "largest_mask_hw": largest_mask,
                    "largest_other_hw": largest_other,
                    "union_mask_hw": union_mask,
                    "query_pil": query_pil,
                    "ref_pil": ref_pil,
                    "champ": champ_info,
                    "base": base_info,
                    "arm_pils": arm_pils,
                })

    # 2. Check which arms need generation (Pass A = Champion + non-gen, Pass B = Base)
    need_champ_gen = any(
        (it["champ"]["has_box"] and ("champion_auto" not in it["arm_pils"] or "champion_placebo" not in it["arm_pils"]))
        or (it["base"]["has_box"] and "uniflow_on_base_box" not in it["arm_pils"])
        for it in shard_items
    )
    need_base_gen = any(
        (it["champ"]["has_box"] and "base_same_box" not in it["arm_pils"])
        or (it["base"]["has_box"] and "base_auto" not in it["arm_pils"])
        for it in shard_items
    )

    # Always fill fast CPU non-generative arms if missing
    for it in shard_items:
        if it["champ"]["has_box"]:
            if "ref_copy_same_box" not in it["arm_pils"]:
                it["arm_pils"]["ref_copy_same_box"] = apply_feathered_local_editor(
                    it["query_pil"], it["ref_pil"], it["champ"]["sup_target"], "ref_copy", feather_px=int(args.feather_px)
                )
            if "telea_same_box" not in it["arm_pils"]:
                it["arm_pils"]["telea_same_box"] = apply_feathered_local_editor(
                    it["query_pil"], it["ref_pil"], it["champ"]["sup_target"], "telea", feather_px=int(args.feather_px)
                )

    png_source = "loaded_from_disk" if (not need_champ_gen and not need_base_gen) else "regenerated_and_persisted"
    print(
        f"[fixed_target_repair s={shard_idx}/{num_shards}] items={len(shard_items)} "
        f"need_champ_gen={need_champ_gen} need_base_gen={need_base_gen}",
        flush=True,
    )

    if need_champ_gen:
        print(f"[fixed_target_repair s={shard_idx}] Pass A: Loading Locked Champion ({args.champion_adapter})", flush=True)
        champ_adapter = SenseNovaFixpointAdapter(
            model_dir=args.model_dir,
            sensenova_repo=args.sensenova_repo,
            device=device,
            dtype=gen_dtype,
        )
        load_peft_or_s1_checkpoint(
            adapter=champ_adapter,
            ckpt_dir=None,
            device=device,
            peft_adapter=args.champion_adapter,
            merge_peft=True,
            allow_untrained_base=False,
        )
        for k_i, it in enumerate(shard_items, start=1):
            q_pil, r_pil, ode_seed = it["query_pil"], it["ref_pil"], it["ode_seed"]
            if it["champ"]["has_box"]:
                if "champion_auto" not in it["arm_pils"]:
                    it["arm_pils"]["champion_auto"] = champ_adapter.sample_zero_drift_pil(
                        query_img=q_pil,
                        ref_imgs=[r_pil],
                        support_mask=it["champ"]["sup_target"],
                        prompt=DEFAULT_PROMPT_NORM,
                        num_steps=int(args.ode_steps),
                        cfg_scale=float(args.cfg_scale),
                        target_pixels=int(args.target_pixels),
                        seed=ode_seed,
                        disable_adapter_for_null=False,
                        unclamped=False,
                        feather_px=int(args.feather_px),
                        same_weight_keep=True,
                        null_drop_refs=True,
                    )
                if "champion_placebo" not in it["arm_pils"]:
                    it["arm_pils"]["champion_placebo"] = champ_adapter.sample_zero_drift_pil(
                        query_img=q_pil,
                        ref_imgs=[r_pil],
                        support_mask=it["champ"]["sup_placebo"],
                        prompt=DEFAULT_PROMPT_NORM,
                        num_steps=int(args.ode_steps),
                        cfg_scale=float(args.cfg_scale),
                        target_pixels=int(args.target_pixels),
                        seed=ode_seed,
                        disable_adapter_for_null=False,
                        unclamped=False,
                        feather_px=int(args.feather_px),
                        same_weight_keep=True,
                        null_drop_refs=True,
                    )
            if it["base"]["has_box"] and "uniflow_on_base_box" not in it["arm_pils"]:
                it["arm_pils"]["uniflow_on_base_box"] = champ_adapter.sample_zero_drift_pil(
                    query_img=q_pil,
                    ref_imgs=[r_pil],
                    support_mask=it["base"]["sup_target"],
                    prompt=DEFAULT_PROMPT_NORM,
                    num_steps=int(args.ode_steps),
                    cfg_scale=float(args.cfg_scale),
                    target_pixels=int(args.target_pixels),
                    seed=ode_seed,
                    disable_adapter_for_null=False,
                    unclamped=False,
                    feather_px=int(args.feather_px),
                    same_weight_keep=True,
                    null_drop_refs=True,
                )
            if k_i % 5 == 0 or k_i == len(shard_items):
                print(
                    f"[fixed_target_repair s={shard_idx}] Pass A (Champion): {k_i}/{len(shard_items)} "
                    f"({time.time() - t0:.1f}s)",
                    flush=True,
                )
        del champ_adapter
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    if need_base_gen:
        print(f"[fixed_target_repair s={shard_idx}] Pass B: Loading Untrained Base SenseNova-U1.5", flush=True)
        base_adapter = SenseNovaFixpointAdapter(
            model_dir=args.model_dir,
            sensenova_repo=args.sensenova_repo,
            device=device,
            dtype=gen_dtype,
        )
        load_peft_or_s1_checkpoint(
            adapter=base_adapter,
            ckpt_dir=None,
            device=device,
            peft_adapter=None,
            merge_peft=False,
            allow_untrained_base=True,
        )
        for k_i, it in enumerate(shard_items, start=1):
            q_pil, r_pil, ode_seed = it["query_pil"], it["ref_pil"], it["ode_seed"]
            if it["champ"]["has_box"] and "base_same_box" not in it["arm_pils"]:
                it["arm_pils"]["base_same_box"] = base_adapter.sample_zero_drift_pil(
                    query_img=q_pil,
                    ref_imgs=[r_pil],
                    support_mask=it["champ"]["sup_target"],
                    prompt=DEFAULT_PROMPT_NORM,
                    num_steps=int(args.ode_steps),
                    cfg_scale=float(args.cfg_scale),
                    target_pixels=int(args.target_pixels),
                    seed=ode_seed,
                    disable_adapter_for_null=False,
                    unclamped=False,
                    feather_px=int(args.feather_px),
                    same_weight_keep=True,
                    null_drop_refs=True,
                )
            if it["base"]["has_box"] and "base_auto" not in it["arm_pils"]:
                it["arm_pils"]["base_auto"] = base_adapter.sample_zero_drift_pil(
                    query_img=q_pil,
                    ref_imgs=[r_pil],
                    support_mask=it["base"]["sup_target"],
                    prompt=DEFAULT_PROMPT_NORM,
                    num_steps=int(args.ode_steps),
                    cfg_scale=float(args.cfg_scale),
                    target_pixels=int(args.target_pixels),
                    seed=ode_seed,
                    disable_adapter_for_null=False,
                    unclamped=False,
                    feather_px=int(args.feather_px),
                    same_weight_keep=True,
                    null_drop_refs=True,
                )
            if k_i % 5 == 0 or k_i == len(shard_items):
                print(
                    f"[fixed_target_repair s={shard_idx}] Pass B (Base): {k_i}/{len(shard_items)} "
                    f"({time.time() - t0:.1f}s)",
                    flush=True,
                )
        del base_adapter
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # Persist all 7 arm PNGs to `img_root` (native resolution so disk reload is bit-identical to in-memory Pass C)
    if need_champ_gen or need_base_gen or args.persist_imgs:
        for it in shard_items:
            sdir = img_root / it["dataset"] / f"{it['idx']:03d}"
            sdir.mkdir(parents=True, exist_ok=True)
            if not is_valid_png(sdir / "query.png"):
                atomic_save_png(it["query_pil"], sdir / "query.png")
            if not is_valid_png(sdir / "ref.png"):
                atomic_save_png(it["ref_pil"], sdir / "ref.png")
            for ak in ALL_7_ARMS:
                p_arm = sdir / f"{ak}.png"
                if not is_valid_png(p_arm):
                    ed = it["arm_pils"].get(ak)
                    atomic_save_png(ed if ed is not None else it["query_pil"], p_arm)

    # 3. Pass C — Score ALL 7 arms across ALL 3 frozen visual detectors and ALL fixed-target definitions
    #    DINOv2-L runs FIRST so `hottest_preedit_comp` (argmax pre-edit DINOv2-L anomaly score across GT components)
    #    is fixed ONCE per image and shared identically across all 3 detectors and all 7 arms!
    print(f"[fixed_target_repair s={shard_idx}] Pass C: Scoring 3 frozen detectors across {len(shard_items)} items", flush=True)
    detectors_spec: list[tuple[str, Any, int]] = [
        (
            "dinov2_l",
            FrozenGeometricRuler("dinov2", args.dinov2_path, layers=(6, 12, 18, 24), device=device, dtype=gen_dtype),
            int(args.ruler_size),
        ),
        (
            "patchcore_wrn50",
            PatchCoreWRN50Ruler(args.wrn50_dir, device=device, dtype=gen_dtype),
            384,
        ),
        (
            "clip_vitl14_336",
            OpenAICLIPViTSpatialRuler(args.clip_path, layers=(6, 12, 18, 24), device=device, dtype=gen_dtype),
            336,
        ),
    ]

    # results[target_def][det_name][arm] -> list[row]
    rows_out: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        td: {dn: {ak: [] for ak in ALL_7_ARMS} for dn in DETECTOR_NAMES} for td in ALL_TARGET_DEFS
    }
    target_assign_meta: dict[str, dict[str, Any]] = {}

    def _to_mask_res(am: torch.Tensor, hw: tuple[int, int]) -> np.ndarray:
        if am.ndim == 2:
            am = am.unsqueeze(0).unsqueeze(0)
        elif am.ndim == 3:
            am = am.unsqueeze(1)
        return F.interpolate(am.float(), size=hw, mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()

    with torch.no_grad():
        for det_name, ruler, det_size in detectors_spec:
            t_det = time.time()
            cat_banks: dict[tuple[str, str], Any] = {}
            for key, bank_pils in cat_bank_pils.items():
                bank_t = torch.stack([_pil_to_unit_tensor(im, det_size, device) for im in bank_pils])
                cat_banks[key] = ruler.encode_reference_bank(bank_t)

            for it in shard_items:
                sid = it["id"]
                ds = it["dataset"]
                idx = it["idx"]
                cat = it["category"]
                comps = it["comps"]
                n_comps = len(comps)
                hw = it["union_mask_hw"].shape
                cat_state = cat_banks[(ds, cat)]

                orig_t = _pil_to_unit_tensor(it["query_pil"], det_size, device).unsqueeze(0)
                m_orig = _to_mask_res(ruler.compare_with_bank(orig_t, cat_state).anomaly_map, hw)

                # On DINOv2-L (first detector), lock `hottest_preedit_comp` ONCE per image
                if det_name == "dinov2_l":
                    comp_scores = [
                        float(np.mean(m_orig[np.asarray(c["mask"]) > 0.5])) if bool((np.asarray(c["mask"]) > 0.5).any()) else -1e9
                        for c in comps
                    ]
                    hot_idx = int(np.argmax(comp_scores))
                    hot_mask = np.asarray(comps[hot_idx]["mask"]) > 0.5
                    hot_other = (
                        np.logical_or.reduce([np.asarray(c["mask"]) > 0.5 for ci, c in enumerate(comps) if ci != hot_idx])
                        if n_comps >= 2
                        else None
                    )
                    it["hottest_idx"] = hot_idx
                    it["hottest_mask_hw"] = hot_mask
                    it["hottest_other_hw"] = hot_other
                    target_assign_meta[sid] = {
                        "dataset": ds,
                        "idx": idx,
                        "category": cat,
                        "num_gt_components": n_comps,
                        "comp_areas_px": it["comp_areas"],
                        "comp_preedit_dinov2_scores": [round(x, 6) for x in comp_scores],
                        "largest_gt_comp_idx": it["largest_idx"],
                        "hottest_preedit_comp_idx": hot_idx,
                        "largest_equals_hottest": bool(it["largest_idx"] == hot_idx),
                        "champ_has_box": bool(it["champ"]["has_box"]),
                        "base_has_box": bool(it["base"]["has_box"]),
                        "champ_target_comp_idx": it["champ"].get("target_comp_idx"),
                        "base_target_comp_idx": it["base"].get("target_comp_idx"),
                    }

                # Compute anomaly map once per active arm, then evaluate ALL 4 target definitions cleanly
                for ak in ALL_7_ARMS:
                    is_champ_arm = ak in (
                        "champion_auto",
                        "champion_placebo",
                        "base_same_box",
                        "ref_copy_same_box",
                        "telea_same_box",
                    )
                    arm_has_box = bool(it["champ"]["has_box"]) if is_champ_arm else bool(it["base"]["has_box"])

                    if not arm_has_box:
                        for td in ALL_TARGET_DEFS:
                            if td == "largest_gt_comp":
                                has_oth = it["largest_other_hw"] is not None
                                t_ci = it["largest_idx"]
                            elif td == "hottest_preedit_comp":
                                has_oth = it["hottest_other_hw"] is not None
                                t_ci = it["hottest_idx"]
                            elif td == "union_all_gt":
                                has_oth = False
                                t_ci = None
                            else:
                                has_oth = n_comps >= 2
                                t_ci = None
                            rows_out[td][det_name][ak].append(
                                _zero_edit_target_row(
                                    sid=sid,
                                    dataset=ds,
                                    idx=idx,
                                    cat=cat,
                                    num_comps=n_comps,
                                    has_other=has_oth,
                                    target_comp_idx=t_ci,
                                )
                            )
                        continue

                    ed_pil = it["arm_pils"][ak]
                    ed_t = _pil_to_unit_tensor(ed_pil, det_size, device).unsqueeze(0)
                    m_edit = _to_mask_res(ruler.compare_with_bank(ed_t, cat_state).anomaly_map, hw)

                    # Evaluate every target definition using the exact same `(m_orig, m_edit)`
                    if is_champ_arm:
                        pm_tgt = it["champ"]["target_mask_hw"]
                        pm_oth = it["champ"]["other_mask_hw"]
                        pm_ci = it["champ"]["target_comp_idx"]
                    else:
                        pm_tgt = it["base"]["target_mask_hw"]
                        pm_oth = it["base"]["other_mask_hw"]
                        pm_ci = it["base"]["target_comp_idx"]

                    target_specs = (
                        ("largest_gt_comp", it["largest_mask_hw"], it["largest_other_hw"], it["largest_idx"]),
                        ("hottest_preedit_comp", it["hottest_mask_hw"], it["hottest_other_hw"], it["hottest_idx"]),
                        ("union_all_gt", it["union_mask_hw"], None, None),
                        ("pred_box_matched", pm_tgt, pm_oth, pm_ci),
                    )
                    for td, t_mask, o_mask, t_ci in target_specs:
                        sc = _score_from_maps(
                            m_orig=m_orig,
                            m_edit=m_edit,
                            target_mask_hw=t_mask,
                            other_mask_hw=o_mask,
                        )
                        rows_out[td][det_name][ak].append({
                            "id": sid,
                            "dataset": ds,
                            "idx": int(idx),
                            "category": cat,
                            "num_gt_components": n_comps,
                            "has_box": True,
                            "target_comp_idx": t_ci,
                            **sc,
                        })

            print(
                f"[fixed_target_repair s={shard_idx}] Scored {det_name} ({det_size}px) in {time.time() - t_det:.1f}s",
                flush=True,
            )

    payload = {
        "schema_version": "rebuttal_arsenal_fixed_target_repair_shard_v1",
        "created_utc": utc_now_iso(),
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "num_items": len(shard_items),
        "img_root": str(img_root),
        "png_source": png_source,
        "target_assign_meta": target_assign_meta,
        "rows_by_target_def": rows_out,
        "elapsed_s": round(time.time() - t0, 2),
    }
    atomic_write_json(shard_out, payload)
    print(f"[fixed_target_repair s={shard_idx}/{num_shards}] Saved -> {shard_out} ({time.time() - t0:.1f}s)", flush=True)

    if num_shards == 1:
        merge_fixed_target_repair(args)
    return 0


def _compute_fixed_target_block_stats(
    arm_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute arm summaries + full 2x2 factorial contrasts & controls across `full_120`, `shared_valid_76`, `champ_valid_107`."""
    row_maps = {ak: {r["id"]: r for r in rows} for ak, rows in arm_rows.items()}
    all_ids = [r["id"] for r in arm_rows["champion_auto"]]
    champ_valid_ids = [sid for sid in all_ids if row_maps["champion_auto"][sid].get("has_box")]
    base_valid_ids = [sid for sid in all_ids if row_maps["base_auto"][sid].get("has_box")]
    shared_valid_ids = [
        sid for sid in all_ids
        if row_maps["champion_auto"][sid].get("has_box") and row_maps["base_auto"][sid].get("has_box")
    ]

    def _cohort_block(id_list: Sequence[str]) -> dict[str, Any]:
        # Per-arm suppression & retention summaries
        arms_summary: dict[str, Any] = {}
        for ak in ALL_7_ARMS:
            sup_vals = [float(row_maps[ak][sid]["target_suppression_pct"]) for sid in id_list]
            ret_vals = [
                float(row_maps[ak][sid]["non_target_retention_pct"])
                for sid in id_list
                if row_maps[ak][sid].get("non_target_retention_pct") is not None
            ]
            arms_summary[ak] = {
                "alias": ARM_SHORT_ALIASES[ak],
                "n_active_box": sum(1 for sid in id_list if row_maps[ak][sid].get("has_box")),
                "target_suppression_pct": compute_single_arm_summary(sup_vals, n_boot=n_boot, seed=seed),
                "non_target_retention_pct": (
                    compute_single_arm_summary(ret_vals, n_boot=n_boot, seed=seed) if ret_vals else None
                ),
            }

        # Exact 2x2 Factorial + Controls
        def _vec(ak: str) -> list[float]:
            return [float(row_maps[ak][sid]["target_suppression_pct"]) for sid in id_list]

        uu = _vec("champion_auto")
        ub = _vec("base_same_box")
        bu = _vec("uniflow_on_base_box")
        bb = _vec("base_auto")
        pl = _vec("champion_placebo")
        rc = _vec("ref_copy_same_box")
        tl = _vec("telea_same_box")

        # Interaction: (UU - UB) - (BU - BB)
        render_on_u = [u1 - u0 for u1, u0 in zip(uu, ub)]
        render_on_b = [b1 - b0 for b1, b0 in zip(bu, bb)]

        contrasts = {
            "box_swap_A_UU_minus_BU": compute_paired_stats_10k(uu, bu, n_boot=n_boot, seed=seed),
            "box_swap_B_UB_minus_BB": compute_paired_stats_10k(ub, bb, n_boot=n_boot, seed=seed),
            "render_swap_A_UU_minus_UB": compute_paired_stats_10k(uu, ub, n_boot=n_boot, seed=seed),
            "render_swap_B_BU_minus_BB": compute_paired_stats_10k(bu, bb, n_boot=n_boot, seed=seed),
            "end_to_end_UU_minus_BB": compute_paired_stats_10k(uu, bb, n_boot=n_boot, seed=seed),
            "interaction_UU_minus_UB_minus_BU_plus_BB": compute_paired_stats_10k(
                render_on_u, render_on_b, n_boot=n_boot, seed=seed
            ),
            "control_UU_minus_Placebo": compute_paired_stats_10k(uu, pl, n_boot=n_boot, seed=seed),
            "control_UU_minus_RefCopy": compute_paired_stats_10k(uu, rc, n_boot=n_boot, seed=seed),
            "control_UU_minus_Telea": compute_paired_stats_10k(uu, tl, n_boot=n_boot, seed=seed),
            "control_BU_minus_Placebo": compute_paired_stats_10k(bu, pl, n_boot=n_boot, seed=seed),
        }

        return {
            "n": len(id_list),
            "arms": arms_summary,
            "contrasts_target_suppression_pct": contrasts,
        }

    return {
        "counts": {
            "all": len(all_ids),
            "champ_valid_box": len(champ_valid_ids),
            "base_valid_box": len(base_valid_ids),
            "shared_valid_box": len(shared_valid_ids),
        },
        "full_120": _cohort_block(all_ids),
        "shared_valid_76": _cohort_block(shared_valid_ids),
        "champ_valid_107": _cohort_block(champ_valid_ids),
    }


def merge_fixed_target_repair(args: argparse.Namespace) -> dict[str, Any]:
    shard_dir = args.out_dir / "fixed_target_repair"
    num_shards = int(args.num_shards)
    shard_paths = [shard_dir / f"shard_{s}_of_{num_shards}.json" for s in range(num_shards)]
    missing = [str(p) for p in shard_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing fixed_target_repair shards: {missing}")

    pooled: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        td: {dn: {ak: [] for ak in ALL_7_ARMS} for dn in DETECTOR_NAMES} for td in ALL_TARGET_DEFS
    }
    by_ds: dict[str, dict[str, dict[str, dict[str, list[dict[str, Any]]]]]] = {
        ds: {td: {dn: {ak: [] for ak in ALL_7_ARMS} for dn in DETECTOR_NAMES} for td in ALL_TARGET_DEFS}
        for ds in ("mvtec_ad", "visa")
    }
    target_assign_meta: dict[str, Any] = {}
    png_sources: set[str] = set()
    img_root_str: str | None = None

    for sp in shard_paths:
        sd = json.loads(sp.read_text(encoding="utf-8"))
        png_sources.add(str(sd.get("png_source", "unknown")))
        if img_root_str is None:
            img_root_str = sd.get("img_root")
        target_assign_meta.update(sd.get("target_assign_meta", {}))
        for td in ALL_TARGET_DEFS:
            for dn in DETECTOR_NAMES:
                for ak in ALL_7_ARMS:
                    for row in sd["rows_by_target_def"][td][dn][ak]:
                        pooled[td][dn][ak].append(row)
                        by_ds[str(row["dataset"])][td][dn][ak].append(row)

    # Sort deterministically by `(dataset, idx)`
    for td in ALL_TARGET_DEFS:
        for dn in DETECTOR_NAMES:
            for ak in ALL_7_ARMS:
                pooled[td][dn][ak].sort(key=lambda r: (str(r["dataset"]), int(r["idx"])))
                for ds in ("mvtec_ad", "visa"):
                    by_ds[ds][td][dn][ak].sort(key=lambda r: int(r["idx"]))

    n_boot = int(args.n_boot)
    pooled_stats: dict[str, Any] = {}
    per_ds_stats: dict[str, Any] = {"mvtec_ad": {}, "visa": {}}
    for td in ALL_TARGET_DEFS:
        pooled_stats[td] = {
            dn: _compute_fixed_target_block_stats(pooled[td][dn], n_boot=n_boot, seed=42) for dn in DETECTOR_NAMES
        }
        for ds in ("mvtec_ad", "visa"):
            per_ds_stats[ds][td] = {
                dn: _compute_fixed_target_block_stats(by_ds[ds][td][dn], n_boot=n_boot, seed=42) for dn in DETECTOR_NAMES
            }

    # Parity check against locked `rebuttal_hardening/p0/phase1_merged.json` on `pred_box_matched`
    parity_vs_p0: dict[str, Any] = {}
    if args.p0_phase1_merged.is_file():
        p0 = json.loads(args.p0_phase1_merged.read_text(encoding="utf-8"))
        for dn in DETECTOR_NAMES:
            p0_arms = p0["pooled_120"]["detectors"][dn]["arm_summaries"]
            det_parity: dict[str, Any] = {}
            for ak in ALL_7_ARMS:
                ref_v = float(p0_arms[ak]["mean_target_suppression_pct"])
                got_v = float(pooled_stats["pred_box_matched"][dn]["full_120"]["arms"][ak]["target_suppression_pct"]["mean"])
                det_parity[ak] = {
                    "p0_ref_supp_pct": round(ref_v, 4),
                    "got_supp_pct": round(got_v, 4),
                    "abs_delta_pp": round(abs(got_v - ref_v), 4),
                }
            parity_vs_p0[dn] = det_parity

    # Target agreement stats (how often largest == hottest, and how often Champ/Base picked same comp)
    n_tot = len(target_assign_meta)
    n_l_eq_h = sum(1 for v in target_assign_meta.values() if v.get("largest_equals_hottest"))
    n_multi = sum(1 for v in target_assign_meta.values() if int(v.get("num_gt_components", 0)) >= 2)
    shared_meta = [v for v in target_assign_meta.values() if v.get("champ_has_box") and v.get("base_has_box")]
    n_shared_same_comp = sum(
        1 for v in shared_meta if v.get("champ_target_comp_idx") == v.get("base_target_comp_idx")
    )

    summary = {
        "schema_version": "rebuttal_arsenal_fixed_target_repair_summary_v1",
        "created_utc": utc_now_iso(),
        "num_samples": n_tot,
        "n_boot": n_boot,
        "img_root": img_root_str,
        "png_sources": sorted(png_sources),
        "arm_aliases": ARM_SHORT_ALIASES,
        "target_definitions": {
            "largest_gt_comp": "GT defect connected component with largest pixel area on each image (box-independent)",
            "hottest_preedit_comp": "GT defect connected component with highest pre-edit frozen DINOv2-L score (box-independent)",
            "union_all_gt": "Union of all GT defect pixels on each image (total defect suppression, box-independent)",
            "pred_box_matched": "Original P0 predicted-box-matched target component (parity audit vs phase1_merged.json)",
        },
        "cohort_diagnostics": {
            "total_images": n_tot,
            "multi_component_images": n_multi,
            "largest_equals_hottest_count": n_l_eq_h,
            "largest_equals_hottest_pct": round(100.0 * n_l_eq_h / max(1, n_tot), 2),
            "shared_valid_count": len(shared_meta),
            "shared_valid_champ_base_same_comp_count": n_shared_same_comp,
            "shared_valid_champ_base_diff_comp_count": len(shared_meta) - n_shared_same_comp,
        },
        "parity_vs_p0_phase1_merged": parity_vs_p0,
        "pooled_120": pooled_stats,
        "per_dataset": per_ds_stats,
        "per_image_target_assignments": target_assign_meta,
    }

    out_path = args.out or (args.out_dir / "fixed_target_repair_summary.json")
    atomic_write_json(out_path, summary)
    print(f"[fixed_target_repair] Merged summary -> {out_path}", flush=True)
    for td in FIXED_TARGET_DEFS:
        print(f"  === Fixed Target: {td} ===", flush=True)
        for dn in DETECTOR_NAMES:
            blk = pooled_stats[td][dn]["full_120"]
            s_uu = blk["arms"]["champion_auto"]["target_suppression_pct"]["mean"]
            s_ub = blk["arms"]["base_same_box"]["target_suppression_pct"]["mean"]
            s_bu = blk["arms"]["uniflow_on_base_box"]["target_suppression_pct"]["mean"]
            s_bb = blk["arms"]["base_auto"]["target_suppression_pct"]["mean"]
            s_pl = blk["arms"]["champion_placebo"]["target_suppression_pct"]["mean"]
            s_rc = blk["arms"]["ref_copy_same_box"]["target_suppression_pct"]["mean"]
            e2e = blk["contrasts_target_suppression_pct"]["end_to_end_UU_minus_BB"]
            print(
                f"    {dn:16s} N=120 | UU={s_uu:6.2f} UB={s_ub:6.2f} BU={s_bu:6.2f} BB={s_bb:6.2f} "
                f"Pl={s_pl:6.2f} RC={s_rc:6.2f} | E2E={e2e['mean_delta']:+.2f} (p={e2e['wilcoxon_p']:.3e})",
                flush=True,
            )
    return summary


# ===========================================================================
# MODE 3: MMAD-BBox Exact Per-Suite Breakdown (Pure CPU)
# ===========================================================================


def _load_per_image_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            img_p = str(r["image_path"])
            suite = img_p.split("/", 1)[0]
            rows[img_p] = {
                "suite": suite,
                "iou": float(r["iou"]),
                "status": str(r.get("status", "ok")),
                "acc30": 1 if float(r["iou"]) >= 0.3 else 0,
                "acc50": 1 if float(r["iou"]) >= 0.5 else 0,
            }
    return rows


def _extract_mmad_bbox_model_entry(
    model_key: str,
    display_name: str,
    eval_json_path: Path,
    per_image_path: Path | None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]] | None]:
    d = json.loads(eval_json_path.read_text(encoding="utf-8"))
    per_suite: dict[str, dict[str, Any]] = {}

    if "per_dataset" in d:
        source_kind = "official_eval_json"
        overall = {
            "samples": int(d["samples"]),
            "union_miou": round(float(d["miou"]), 6),
            "acc_at_0_5": round(float(d["accuracy_at_iou"]["0.5"]), 6),
            "acc_at_0_3": round(float(d["accuracy_at_iou"]["0.3"]), 6),
            "acc_at_0_2": round(float(d["accuracy_at_iou"].get("0.2", 0.0)), 6),
            "acc_at_0_1": round(float(d["accuracy_at_iou"].get("0.1", 0.0)), 6),
            "no_box_count": int(d.get("images_without_predicted_boxes", 0)),
            "no_box_rate": round(float(d.get("images_without_predicted_boxes", 0)) / max(1, int(d["samples"])), 6),
        }
        for s in MMAD_BBOX_SUITES:
            ps = d["per_dataset"][s]
            per_suite[s] = {
                "samples": int(ps["samples"]),
                "union_miou": round(float(ps["miou"]), 6),
                "acc_at_0_5": round(float(ps["accuracy_at_iou"]["0.5"]), 6),
                "acc_at_0_3": round(float(ps["accuracy_at_iou"]["0.3"]), 6),
                "acc_at_0_2": round(float(ps["accuracy_at_iou"].get("0.2", 0.0)), 6),
                "acc_at_0_1": round(float(ps["accuracy_at_iou"].get("0.1", 0.0)), 6),
            }
    elif "by_dataset" in d:
        source_kind = "eval_mmad_open_summary_json"
        overall = {
            "samples": int(d["count"]),
            "union_miou": round(float(d["union_mIoU"]), 6),
            "acc_at_0_5": round(float(d["union_acc_50"]), 6),
            "acc_at_0_3": round(float(d["union_acc_30"]), 6),
            "acc_at_0_2": round(float(d.get("union_acc_20", 0.0)), 6),
            "acc_at_0_1": round(float(d.get("union_acc_10", 0.0)), 6),
            "no_box_count": None,
            "no_box_rate": None,
        }
        for s in MMAD_BBOX_SUITES:
            ps = d["by_dataset"][s]
            per_suite[s] = {
                "samples": int(ps["count"]),
                "union_miou": round(float(ps["union_mIoU"]), 6),
                "acc_at_0_5": round(float(ps["union_acc_50"]), 6),
                "acc_at_0_3": round(float(ps["union_acc_30"]), 6),
                "acc_at_0_2": None,
                "acc_at_0_1": None,
            }
    else:
        raise ValueError(f"Unrecognized MMAD-BBox JSON schema in {eval_json_path}")

    macro_4suite = {
        "n_suites": len(MMAD_BBOX_SUITES),
        "union_miou": round(float(np.mean([per_suite[s]["union_miou"] for s in MMAD_BBOX_SUITES])), 6),
        "acc_at_0_5": round(float(np.mean([per_suite[s]["acc_at_0_5"] for s in MMAD_BBOX_SUITES])), 6),
        "acc_at_0_3": round(float(np.mean([per_suite[s]["acc_at_0_3"] for s in MMAD_BBOX_SUITES])), 6),
    }

    per_img_map: dict[str, dict[str, Any]] | None = None
    per_image_parity: dict[str, Any] | None = None
    if per_image_path is not None and per_image_path.is_file():
        per_img_map = _load_per_image_jsonl(per_image_path)
        max_abs_diff = 0.0
        for s in MMAD_BBOX_SUITES:
            s_rows = [r for r in per_img_map.values() if r["suite"] == s]
            if not s_rows:
                continue
            miou_chk = float(np.mean([r["iou"] for r in s_rows]))
            acc50_chk = float(np.mean([r["acc50"] for r in s_rows]))
            acc30_chk = float(np.mean([r["acc30"] for r in s_rows]))
            no_box_s = sum(1 for r in s_rows if r["status"] != "ok")
            per_suite[s]["no_box_count"] = no_box_s
            per_suite[s]["no_box_rate"] = round(no_box_s / len(s_rows), 6)
            max_abs_diff = max(
                max_abs_diff,
                abs(miou_chk - per_suite[s]["union_miou"]),
                abs(acc50_chk - per_suite[s]["acc_at_0_5"]),
                abs(acc30_chk - per_suite[s]["acc_at_0_3"]),
            )
        per_image_parity = {
            "n_rows": len(per_img_map),
            "max_abs_diff_vs_official_json": round(max_abs_diff, 8),
            "exact_match": bool(max_abs_diff < 1e-5),
        }

    entry = {
        "model_key": model_key,
        "display_name": display_name,
        "source_kind": source_kind,
        "eval_json_path": str(eval_json_path),
        "per_image_jsonl_path": str(per_image_path) if (per_image_path and per_image_path.is_file()) else None,
        "per_image_parity": per_image_parity,
        "overall_micro_5076": overall,
        "macro_4suite": macro_4suite,
        "per_suite": per_suite,
    }
    return entry, per_img_map


def run_mmad_bbox_persuite(args: argparse.Namespace) -> int:
    t0 = time.time()
    n_boot = int(args.n_boot)

    models_out: dict[str, Any] = {}
    per_img_by_model: dict[str, dict[str, dict[str, Any]]] = {}
    missing_models: list[str] = []

    for model_key, display_name, eval_p, per_img_p in MMAD_BBOX_MODELS:
        if not eval_p.is_file():
            missing_models.append(f"{model_key} ({eval_p})")
            continue
        entry, per_img_map = _extract_mmad_bbox_model_entry(model_key, display_name, eval_p, per_img_p)
        models_out[model_key] = entry
        if per_img_map is not None:
            per_img_by_model[model_key] = per_img_map

    # Paired per-suite + overall statistical comparisons (UniFlow-IAD vs AD-Copilot-7B-Thinking & top Table 4A baselines)
    paired_specs = (
        ("uniflow_v3_champion", "ad_copilot_7b_thinking"),
        ("uniflow_stage1_armB_s300", "ad_copilot_7b_thinking"),
        ("uniflow_v3_champion", "uniflow_stage1_armB_s300"),
        ("uniflow_v3_champion", "adopd_4b"),
        ("uniflow_v3_champion", "glm41v_9b_thinking_max4096"),
        ("uniflow_v3_champion", "bagel_7b_mot"),
        ("uniflow_v3_champion", "qwen35_9b"),
    )
    paired_comparisons: dict[str, Any] = {}
    for mk_a, mk_b in paired_specs:
        if mk_a not in per_img_by_model or mk_b not in per_img_by_model:
            continue
        ma = per_img_by_model[mk_a]
        mb = per_img_by_model[mk_b]
        common_keys = sorted(set(ma.keys()) & set(mb.keys()))
        comp_key = f"{mk_a}_minus_{mk_b}"
        comp_block: dict[str, Any] = {}
        for scope_name in ("ALL_5076",) + MMAD_BBOX_SUITES:
            keys = common_keys if scope_name == "ALL_5076" else [k for k in common_keys if ma[k]["suite"] == scope_name]
            iou_a = [ma[k]["iou"] for k in keys]
            iou_b = [mb[k]["iou"] for k in keys]
            acc50_a = [ma[k]["acc50"] for k in keys]
            acc50_b = [mb[k]["acc50"] for k in keys]
            acc30_a = [ma[k]["acc30"] for k in keys]
            acc30_b = [mb[k]["acc30"] for k in keys]
            st_iou = compute_paired_stats_10k(iou_a, iou_b, n_boot=n_boot, seed=42)
            st_50 = compute_paired_stats_10k(acc50_a, acc50_b, n_boot=n_boot, seed=42)
            st_50.update(compute_mcnemar_exact(acc50_a, acc50_b))
            st_30 = compute_paired_stats_10k(acc30_a, acc30_b, n_boot=n_boot, seed=42)
            st_30.update(compute_mcnemar_exact(acc30_a, acc30_b))
            comp_block[scope_name] = {
                "n": len(keys),
                "union_miou": st_iou,
                "acc_at_0_5": st_50,
                "acc_at_0_3": st_30,
            }
        paired_comparisons[comp_key] = comp_block

    summary = {
        "schema_version": "rebuttal_arsenal_mmad_bbox_persuite_v1",
        "created_utc": utc_now_iso(),
        "suites": list(MMAD_BBOX_SUITES),
        "n_boot": n_boot,
        "missing_models": missing_models,
        "models": models_out,
        "paired_comparisons": paired_comparisons,
        "elapsed_s": round(time.time() - t0, 2),
    }

    out_path = args.out or (args.out_dir / "mmad_bbox_persuite_summary.json")
    atomic_write_json(out_path, summary)
    print(f"[mmad_bbox_persuite] Saved -> {out_path} ({time.time() - t0:.2f}s)", flush=True)
    print(
        "\n| Model | Overall mIoU / @0.5 / @0.3 | DS-MVTec (1226) | VisA (1198) | MVTec-LOCO (993) | GoodsAD (1659) | Macro-4 |",
        flush=True,
    )
    print("|---|---|---|---|---|---|---|", flush=True)
    for mk, entry in models_out.items():
        ov = entry["overall_micro_5076"]
        mc = entry["macro_4suite"]
        ps = entry["per_suite"]
        def _fmt(b: Mapping[str, Any]) -> str:
            return f"{100.0 * b['union_miou']:.2f} / {100.0 * b['acc_at_0_5']:.2f} / {100.0 * b['acc_at_0_3']:.2f}"
        print(
            f"| {entry['display_name']} | {_fmt(ov)} | {_fmt(ps['DS-MVTec'])} | "
            f"{_fmt(ps['VisA'])} | {_fmt(ps['MVTec-LOCO'])} | {_fmt(ps['GoodsAD'])} | {_fmt(mc)} |",
            flush=True,
        )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--mode",
        choices=(
            "multicat_latency",
            "merge_multicat_latency",
            "fixed_target_repair",
            "merge_fixed_target_repair",
            "mmad_bbox_persuite",
        ),
        required=True,
    )
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--out", type=Path, default=None, help="Optional explicit output JSON path for merge/summary modes")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--overwrite", action="store_true", default=False)
    p.add_argument("--allow-partial-merge", action="store_true", default=False)
    p.add_argument("--allow-heldout-final", action="store_true", default=False)
    p.add_argument("--n-boot", type=int, default=10000)

    # Mode 1: multicat_latency options
    p.add_argument("--p1-cache-root", type=Path, default=DEFAULT_P1_CACHE_ROOT)
    p.add_argument("--categories", type=str, default=",".join(DEFAULT_LATENCY_CATS))
    p.add_argument("--n-warmup", type=int, default=1)
    p.add_argument("--n-uniflow", type=int, default=10)
    p.add_argument("--n-anomagic", type=int, default=10)
    p.add_argument("--n-anomalyany", type=int, default=3)
    p.add_argument("--uniflow-steps", type=int, default=20)
    p.add_argument("--uniflow-cfg-scale", type=float, default=3.5)
    p.add_argument("--anomagic-steps", type=int, default=20)
    p.add_argument("--anomagic-strength", type=float, default=0.6)
    p.add_argument("--anomagic-ip-scale", type=float, default=0.1)
    p.add_argument("--anomagic-guidance-scale", type=float, default=7.5)
    p.add_argument("--anomalyany-steps", type=int, default=200)
    p.add_argument("--target-pixels", type=int, default=512 * 512)
    p.add_argument("--feather-px", type=int, default=4)

    # Mode 2: fixed_target_repair options
    p.add_argument("--closed-loop-dir", type=Path, default=DEFAULT_CLOSED_LOOP_DIR)
    p.add_argument("--p0-phase1-merged", type=Path, default=DEFAULT_P0_PHASE1_MERGED)
    p.add_argument("--img-root", type=Path, default=None)
    p.add_argument("--persist-imgs", action="store_true", default=False)
    p.add_argument("--eval-size", type=int, default=256)
    p.add_argument("--ruler-size", type=int, default=518)
    p.add_argument("--min-comp-area-px", type=int, default=16)
    p.add_argument("--ode-steps", type=int, default=20)
    p.add_argument("--cfg-scale", type=float, default=3.5)
    p.add_argument("--seed", type=int, default=0)

    # Offline Model & Repo Paths
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--sensenova-repo", type=Path, default=DEFAULT_SENSENOVA_REPO)
    p.add_argument("--champion-adapter", type=Path, default=DEFAULT_CHAMPION_ADAPTER)
    p.add_argument("--anomagic-space-repo", type=Path, default=DEFAULT_ANOMAGIC_SPACE_REPO)
    p.add_argument("--anomagic-model-dir", type=Path, default=DEFAULT_ANOMAGIC_MODEL_DIR)
    p.add_argument("--anomagic-base-sd-dir", type=Path, default=DEFAULT_ANOMAGIC_BASE_SD_DIR)
    p.add_argument("--sd15-dir", type=Path, default=DEFAULT_SD15_DIR)
    p.add_argument("--openai-dir", type=Path, default=DEFAULT_OPENAI_DIR)
    p.add_argument("--clip-repo", type=Path, default=DEFAULT_CLIP_REPO)
    p.add_argument("--anomalyany-repo", type=Path, default=DEFAULT_ANOMALYANY_REPO)
    p.add_argument("--dinov2-path", type=Path, default=DEFAULT_DINOV2_PATH)
    p.add_argument("--wrn50-dir", type=Path, default=DEFAULT_WRN50_DIR)
    p.add_argument("--clip-path", type=Path, default=DEFAULT_CLIP_PATH)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "multicat_latency":
        return run_multicat_latency(args)
    if args.mode == "merge_multicat_latency":
        merge_multicat_latency(args)
        return 0
    if args.mode == "fixed_target_repair":
        return run_fixed_target_repair(args)
    if args.mode == "merge_fixed_target_repair":
        merge_fixed_target_repair(args)
        return 0
    if args.mode == "mmad_bbox_persuite":
        return run_mmad_bbox_persuite(args)
    raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
