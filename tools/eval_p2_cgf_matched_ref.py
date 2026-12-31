#!/usr/bin/env python3
"""P2: Detection CGF Matched-Reference Causal Ablation (MVTec-AD 15 + VisA 12, 4-shot, 3 seeds).

Directly isolates counterfactual instruction contrast from reference presence in CGF:
  - Standard CGF (`std_cgf`):
      `same_weight_keep=True, null_drop_refs=True`
      `v(z_t | [ref_1..ref_4, query], c_rep)` vs `v(z_t | [query], c_keep)`
  - Matched-Reference CGF (`matched_ref_cgf`):
      `same_weight_keep=True, null_drop_refs=False`
      `v(z_t | [ref_1..ref_4, query], c_rep)` vs `v(z_t | [ref_1..ref_4, query], c_keep)`
      (IDENTICAL 4-shot normal reference images in BOTH passes -> PURE instruction contrast!)

Reuses `tools/eval_heldout_suite.py` verbatim (`load_peft_or_s1_checkpoint`, `sample_nested_references`,
`compute_category_metrics_dual`, `calibrator.pt`, `FrozenGeometricRuler` DINOv2-L, `w_cal=0.50`,
`w_nn=0.40`, `eta=0.50`, `w_pos=0.50`, `t_grid=(0.25, 0.45, 0.65)`, `num_noise=2`, `512x512`) so
`std_*` and `ruler_nn` match Table 2 bit-for-bit.

Evaluates on MVTec-AD (15 classes) + VisA (12 classes) = 27 categories across seeds `0, 1, 2`
(81 `(dataset, category, seed)` tasks, LPT load-balanced across 8 H200 GPUs), and merges with
per-suite & 27-class macro 3-seed `mean ± std`, paired category-level bootstrap 95% CIs (4,000
resamples, seed=42), two-sided Wilcoxon p-values, and Table 2 parity verification.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
from scipy import stats as scipy_stats
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from iadu.fixpoint.fast_cgf import (  # noqa: E402
    _batched_step_inputs,
    _expand_flash_kv_cache,
    _reconstruct_x0_fp32,
    compute_cgf_batched,
)
from iadu.fixpoint.sensenova_adapter import (  # noqa: E402
    DEFAULT_PROMPT_KEEP,
    _pil_to_norm_tensor,
)
from tools.eval_heldout_suite import (  # noqa: E402
    DEFAULT_MMAD_DIR,
    DEFAULT_PROMPT_NORM,
    HELD_OUT_ZIPS,
    ZipImageStore,
    ZipSample,
    _macro_average,
    _pil_to_unit_tensor,
    _upsample_2d,
    assert_heldout_final_allowed,
    compute_category_metrics_dual,
    load_heldout_zip,
    load_peft_or_s1_checkpoint,
    sample_nested_references,
)

DATASETS_DEFAULT: tuple[str, ...] = ("mvtec_ad", "visa")
EXPECTED_CAT_COUNTS: dict[str, int] = {"mvtec_ad": 15, "visa": 12}

VARIANTS: tuple[str, ...] = (
    "ruler_nn",
    "std_raw_cgf",
    "std_cal_cgf",
    "std_global_fuse_raw",
    "std_global_fuse",
    "std_fixpoint_coupled",
    "matched_ref_raw_cgf",
    "matched_ref_cal_cgf",
    "matched_ref_global_fuse_raw",
    "matched_ref_global_fuse",
    "matched_ref_fixpoint_coupled",
)

REPORT_METRICS: tuple[str, ...] = (
    "image_auroc",
    "image_ap",
    "image_f1max",
    "pixel_auroc",
    "pixel_ap",
    "pixel_f1max",
    "aupro30",
)
STAT_METRICS: tuple[str, ...] = (
    "image_auroc",
    "pixel_auroc",
    "pixel_ap",
    "pixel_f1max",
    "aupro30",
)

_DATA_ROOT = Path("data")
DEFAULT_MODEL_DIR = _DATA_ROOT / "models" / "sensenova" / "SenseNova-U1.5-8B-MoT"
DEFAULT_SENSENOVA_REPO = _DATA_ROOT / "models" / "ref_code" / "SenseNova-U1"
DEFAULT_PEFT_ADAPTER = _DATA_ROOT / "work" / "ckpts" / "uniflow_v3_1_dapo_armB_s300" / "step_00000015" / "und_lora_adapter"
DEFAULT_CALIBRATOR_PT = _DATA_ROOT / "work" / "ckpts" / "uniflow_v3_armB_factorized_r128" / "ckpt_step_000300" / "calibrator.pt"
DEFAULT_DINOV2_PATH = _DATA_ROOT / "models" / "facebook" / "dinov2-large"
DEFAULT_PILLAR1_MERGED_DIR = (
    _DATA_ROOT
    / "work"
    / "final_paper_results"
    / "uniflow_iad_v3_champion"
    / "pillar1_detection"
    / "merged"
)
DEFAULT_OUT_PATH = (
    _DATA_ROOT
    / "work"
    / "final_paper_results"
    / "uniflow_iad_v3_champion"
    / "rebuttal_hardening"
    / "p2"
    / "p2_cgf_matched_ref_ablation.json"
)


# ---------------------------------------------------------------------------
# Fast 3-Branch Shared-Condition CGF (`std` + `matched_ref` in 1 `3K` forward)
# ---------------------------------------------------------------------------


def _make_multi_batched_cache(caches: Sequence[Any]) -> Any:
    """Wrap 2+ branch prefix caches in SenseNova's native `BatchedCFGCache`."""
    from sensenova_u1.models.neo_unify.cfg_batching import BatchedCFGCache

    return BatchedCFGCache(tuple(caches))


@torch.no_grad()
def _build_triple_prefix(
    adapter: Any,
    query_img: Image.Image,
    ref_imgs: Sequence[Image.Image],
    prompt_norm: str,
    image_size_wh: tuple[int, int],
    *,
    prompt_keep: str = DEFAULT_PROMPT_KEEP,
    IMG_START_TOKEN: str = "<img>",
    IMG_END_TOKEN: str = "</img>",
    IMG_CONTEXT_TOKEN: str = "<IMG_CONTEXT>",
) -> dict[str, Any]:
    """Build `(kv_cond, kv_null_drop, kv_null_matched)` verbatim matching `adapter._build_pair_prefix`.

    - `kv_cond`:         `[refs, query]` + `prompt_norm`
    - `kv_null_drop`:    `[query]` + `prompt_keep`           (`null_drop_refs=True`)
    - `kv_null_matched`: `[refs, query]` + `prompt_keep`     (`null_drop_refs=False`)
    """
    from sensenova_u1.models.neo_unify.modeling_neo_chat import (
        SYSTEM_MESSAGE_FOR_GEN,
        load_image_native,
        prepare_flash_kv_cache,
    )

    m = adapter.model
    tok = adapter.tokenizer
    m.img_context_token_id = tok.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    images = list(ref_imgs) + [query_img]

    if len(images) > 1:
        multi_prefix = "".join(f"Image-{i + 1}:<image>\n" for i in range(len(images)))
        full_prompt_cond = multi_prefix + prompt_norm
        full_prompt_keep_matched = multi_prefix + prompt_keep
    else:
        full_prompt_cond = "<image>\n" + prompt_norm
        full_prompt_keep_matched = "<image>\n" + prompt_keep
    full_prompt_keep_drop = "<image>\n" + prompt_keep

    pv_list, ghw_list = [], []
    per_img_min = 512 * 512
    per_img_max = min(1024 * 1024, (4096 * 4096) // len(images))
    img_cache = getattr(adapter, "_native_img_cache", None)
    img_cache_max = int(getattr(adapter, "_native_img_cache_maxsize", 32))
    for img in images:
        src_key = getattr(img, "_cache_key", None)
        c_key = (
            (
                src_key,
                img.size,
                img.mode,
                per_img_min,
                per_img_max,
                int(m.patch_size),
                float(m.downsample_ratio),
                str(adapter.device),
                str(adapter.dtype),
            )
            if (src_key is not None and img_cache is not None)
            else None
        )
        if c_key is not None and c_key in img_cache:
            pv_t, ghw_t = img_cache[c_key]
            img_cache.move_to_end(c_key)
        else:
            pv, ghw = load_image_native(
                img.convert("RGB"),
                m.patch_size,
                m.downsample_ratio,
                min_pixels=per_img_min,
                max_pixels=per_img_max,
                upscale=False,
            )
            pv_t = pv.to(device=adapter.device, dtype=adapter.dtype)
            ghw_t = ghw.to(device=adapter.device)
            if c_key is not None and img_cache is not None and img_cache_max > 0:
                img_cache[c_key] = (pv_t, ghw_t)
                img_cache.move_to_end(c_key)
                while len(img_cache) > img_cache_max:
                    img_cache.popitem(last=False)
        pv_list.append(pv_t)
        ghw_list.append(ghw_t)

    pixel_values_all = torch.cat(pv_list)
    grid_hw_all = torch.cat(ghw_list)
    pv_drop = pv_list[-1]
    ghw_drop = ghw_list[-1]

    think_content = "<think>\n\n</think>\n\n" + IMG_START_TOKEN
    q_cond = m._build_t2i_query(full_prompt_cond, system_message=SYSTEM_MESSAGE_FOR_GEN, append_text=think_content)
    q_null_drop = m._build_t2i_query(
        full_prompt_keep_drop, system_message=SYSTEM_MESSAGE_FOR_GEN, append_text=think_content
    )
    q_null_matched = m._build_t2i_query(
        full_prompt_keep_matched, system_message=SYSTEM_MESSAGE_FOR_GEN, append_text=think_content
    )

    for i in range(grid_hw_all.shape[0]):
        n_tok_i = int(grid_hw_all[i, 0] * grid_hw_all[i, 1] * (m.downsample_ratio ** 2))
        img_toks = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * n_tok_i + IMG_END_TOKEN
        q_cond = q_cond.replace("<image>", img_toks, 1)
        q_null_matched = q_null_matched.replace("<image>", img_toks, 1)

    for i in range(ghw_drop.shape[0]):
        n_tok_i = int(ghw_drop[i, 0] * ghw_drop[i, 1] * (m.downsample_ratio ** 2))
        img_toks = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * n_tok_i + IMG_END_TOKEN
        q_null_drop = q_null_drop.replace("<image>", img_toks, 1)

    emb_c, idx_c, mask_c = m._build_it2i_inputs(tok, q_cond, pixel_values_all, grid_hw_all)
    emb_nd, idx_nd, mask_nd = m._build_it2i_inputs(tok, q_null_drop, pv_drop, ghw_drop)
    emb_nm, idx_nm, mask_nm = m._build_it2i_inputs(tok, q_null_matched, pixel_values_all, grid_hw_all)

    merge_size = int(1 / m.downsample_ratio)
    token_h = image_size_wh[1] // (m.patch_size * merge_size)
    token_w = image_size_wh[0] // (m.patch_size * merge_size)
    n_tok = token_h * token_w

    idx_img_c = m._build_t2i_image_indexes(token_h, token_w, idx_c[0].max() + 1, device=emb_c.device)
    idx_img_nd = m._build_t2i_image_indexes(token_h, token_w, idx_nd[0].max() + 1, device=emb_nd.device)
    idx_img_nm = m._build_t2i_image_indexes(token_h, token_w, idx_nm[0].max() + 1, device=emb_nm.device)

    kv_c, _ = adapter._it2i_prefix_forward(emb_c, idx_c, mask_c, enable_grad=False)
    kv_nd, _ = adapter._it2i_prefix_forward(emb_nd, idx_nd, mask_nd, enable_grad=False)
    kv_nm, _ = adapter._it2i_prefix_forward(emb_nm, idx_nm, mask_nm, enable_grad=False)

    prepare_flash_kv_cache(kv_c, current_len=n_tok, batch_size=1)
    prepare_flash_kv_cache(kv_nd, current_len=n_tok, batch_size=1)
    prepare_flash_kv_cache(kv_nm, current_len=n_tok, batch_size=1)

    return {
        "kv_cond": kv_c,
        "kv_null_drop": kv_nd,
        "kv_null_matched": kv_nm,
        "idx_img_cond": idx_img_c,
        "idx_img_null_drop": idx_img_nd,
        "idx_img_null_matched": idx_img_nm,
        "token_h": token_h,
        "token_w": token_w,
        "merge_size": merge_size,
        "grid_h": image_size_wh[1] // m.patch_size,
        "grid_w": image_size_wh[0] // m.patch_size,
        "image_size_wh": image_size_wh,
    }


@torch.no_grad()
def compute_std_and_matched_ref_cgf(
    adapter: Any,
    calibrator: Any,
    query_img: Image.Image,
    ref_imgs: Sequence[Image.Image],
    *,
    prompt_norm: str = DEFAULT_PROMPT_NORM,
    t_grid_sn: tuple[float, ...] = (0.25, 0.45, 0.65),
    num_noise: int = 2,
    target_pixels: int = 512 * 512,
    seed_val: int = 0,
    topk_frac: float = 0.005,
    exact_two_pass: bool = False,
) -> dict[str, Any]:
    """Compute BOTH `std` (`null_drop_refs=True`) and `matched_ref` (`null_drop_refs=False`) CGF.

    Uses a single shared `v_cond` + `3K` `BatchedCFGCache` forward by default (25% fewer velocity
    evaluations & 25% fewer prefix forwards), with clean automatic fallback to `2K+1K` or two
    independent `compute_cgf_batched` calls.
    """
    if not exact_two_pass and len(ref_imgs) > 0:
        try:
            m = adapter.model
            size_wh = adapter._resolve_size(query_img, target_pixels=target_pixels)
            meta = _build_triple_prefix(adapter, query_img, ref_imgs, prompt_norm, size_wh)
            noise_scale = adapter._compute_noise_scale(meta["grid_h"], meta["grid_w"], meta["merge_size"])
            x_src = _pil_to_norm_tensor(query_img, size_wh, adapter.device, adapter.dtype)
            H, W = size_wh[1], size_wh[0]
            token_h, token_w = int(meta["token_h"]), int(meta["token_w"])
            n_tok = token_h * token_w
            ps_full = m.patch_size * int(meta["merge_size"])

            # Exact same RNG draw order as fast_cgf.compute_cgf_batched
            gen = torch.Generator(adapter.device).manual_seed(int(seed_val))
            img_list: list[torch.Tensor] = []
            t_list: list[float] = []
            for t_val in t_grid_sn:
                tf = float(t_val)
                for _ in range(int(num_noise)):
                    eps_img = noise_scale * torch.randn(
                        (1, 3, H, W), device=adapter.device, dtype=adapter.dtype, generator=gen
                    )
                    img_t = tf * x_src + (1.0 - tf) * eps_img
                    img_list.append(img_t)
                    t_list.append(tf)

            k = len(img_list)
            imgs_b = torch.cat(img_list, dim=0)
            t_vec = torch.tensor(t_list, device=adapter.device, dtype=adapter.dtype)
            img_embeds, z, ts_emb = _batched_step_inputs(adapter, imgs_b, t_vec, noise_scale, meta)

            _expand_flash_kv_cache(meta["kv_cond"], current_len=n_tok, batch_size=k)
            _expand_flash_kv_cache(meta["kv_null_drop"], current_len=n_tok, batch_size=k)
            _expand_flash_kv_cache(meta["kv_null_matched"], current_len=n_tok, batch_size=k)

            idx_c = meta["idx_img_cond"]
            idx_nd = meta["idx_img_null_drop"]
            idx_nm = meta["idx_img_null_matched"]
            idx_c_b = idx_c[:, None].expand(-1, k, -1) if idx_c.ndim == 2 else idx_c
            idx_nd_b = idx_nd[:, None].expand(-1, k, -1) if idx_nd.ndim == 2 else idx_nd
            idx_nm_b = idx_nm[:, None].expand(-1, k, -1) if idx_nm.ndim == 2 else idx_nm
            attn_mask = {"full_attention": None}

            v_cond = v_null_drop = v_null_matched = None
            path_used = "3k_shared"
            try:
                triple_cache = _make_multi_batched_cache(
                    (meta["kv_cond"], meta["kv_null_drop"], meta["kv_null_matched"])
                )
                idx_3k = torch.cat([idx_c_b, idx_nd_b, idx_nm_b], dim=1)
                t_3k = torch.cat([t_vec, t_vec, t_vec], dim=0).view(3 * k, 1, 1)
                v_3k = m._t2i_predict_v(
                    torch.cat([img_embeds, img_embeds, img_embeds], dim=0),
                    idx_3k,
                    attn_mask,
                    triple_cache,
                    t_3k,
                    torch.cat([z, z, z], dim=0),
                    image_token_num=n_tok,
                    timestep_embeddings=torch.cat([ts_emb, ts_emb, ts_emb], dim=0),
                    image_size=size_wh,
                )
                v_cond, v_null_drop, v_null_matched = v_3k.chunk(3, dim=0)
            except Exception:
                if torch.cuda.is_available() and str(adapter.device).startswith("cuda"):
                    torch.cuda.empty_cache()
                path_used = "2k_plus_1k_shared"
                pair_cache = _make_multi_batched_cache((meta["kv_cond"], meta["kv_null_drop"]))
                idx_2k = torch.cat([idx_c_b, idx_nd_b], dim=1)
                t_2k = torch.cat([t_vec, t_vec], dim=0).view(2 * k, 1, 1)
                v_2k = m._t2i_predict_v(
                    torch.cat([img_embeds, img_embeds], dim=0),
                    idx_2k,
                    attn_mask,
                    pair_cache,
                    t_2k,
                    torch.cat([z, z], dim=0),
                    image_token_num=n_tok,
                    timestep_embeddings=torch.cat([ts_emb, ts_emb], dim=0),
                    image_size=size_wh,
                )
                v_cond, v_null_drop = v_2k.chunk(2, dim=0)
                t_arg = t_vec[0] if k == 1 else t_vec.view(k, 1, 1)
                v_null_matched = m._t2i_predict_v(
                    img_embeds,
                    idx_nm_b,
                    attn_mask,
                    meta["kv_null_matched"],
                    t_arg,
                    z,
                    image_token_num=n_tok,
                    timestep_embeddings=ts_emb,
                    image_size=size_wh,
                )

            t_k = t_vec.view(k, 1, 1)
            t_eps = float(m.config.t_eps)
            x0_cond = m.unpatchify(_reconstruct_x0_fp32(z, v_cond, t_k, t_eps), ps_full, H, W)
            x0_null_drop = m.unpatchify(_reconstruct_x0_fp32(z, v_null_drop, t_k, t_eps), ps_full, H, W)
            x0_null_matched = m.unpatchify(_reconstruct_x0_fp32(z, v_null_matched, t_k, t_eps), ps_full, H, W)

            d_std = x0_cond - x0_null_drop
            disp_std = d_std.mean(dim=0, keepdim=True)
            amp_std = d_std.norm(dim=1).mean(dim=0, keepdim=True)
            cal_std = calibrator(amp_std).sigmoid()

            d_mr = x0_cond - x0_null_matched
            disp_mr = d_mr.mean(dim=0, keepdim=True)
            amp_mr = d_mr.norm(dim=1).mean(dim=0, keepdim=True)
            cal_mr = calibrator(amp_mr).sigmoid()

            return {
                "path_used": path_used,
                "std": (amp_std, disp_std, cal_std),
                "matched_ref": (amp_mr, disp_mr, cal_mr),
            }
        except Exception as exc:
            print(f"[P2 WARN] 3K shared path failed ({type(exc).__name__}: {exc}); falling back to exact two-pass", flush=True)
            if torch.cuda.is_available() and str(adapter.device).startswith("cuda"):
                torch.cuda.empty_cache()

    # Exact two-pass verbatim call to `compute_cgf_batched`
    cgf_std = compute_cgf_batched(
        adapter,
        query_img=query_img,
        ref_imgs=ref_imgs,
        prompt_norm=prompt_norm,
        t_grid_sn=t_grid_sn,
        num_noise=num_noise,
        init_mode="interpolated",
        target_pixels=target_pixels,
        seed=int(seed_val),
        topk_frac=topk_frac,
        disable_adapter_for_null=False,
        same_weight_keep=True,
        null_drop_refs=True,
        combine_2k=True,
    )
    cgf_mr = compute_cgf_batched(
        adapter,
        query_img=query_img,
        ref_imgs=ref_imgs,
        prompt_norm=prompt_norm,
        t_grid_sn=t_grid_sn,
        num_noise=num_noise,
        init_mode="interpolated",
        target_pixels=target_pixels,
        seed=int(seed_val),
        topk_frac=topk_frac,
        disable_adapter_for_null=False,
        same_weight_keep=True,
        null_drop_refs=False,
        combine_2k=True,
    )
    return {
        "path_used": "exact_two_pass",
        "std": (cgf_std.anomaly_map, cgf_std.displacement, calibrator(cgf_std.anomaly_map).sigmoid()),
        "matched_ref": (cgf_mr.anomaly_map, cgf_mr.displacement, calibrator(cgf_mr.anomaly_map).sigmoid()),
    }


# ---------------------------------------------------------------------------
# Deterministic LPT Load-Balanced Sharding over `(dataset, category, seed)`
# ---------------------------------------------------------------------------


def build_task_list_and_assign_shards(
    mmad_dir: Path,
    datasets: Sequence[str],
    seeds: Sequence[int],
    num_shards: int,
    *,
    categories_filter: Sequence[str] | None = None,
) -> tuple[dict[str, list[ZipSample]], dict[str, dict[str, list[ZipSample]]], list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    """Parse MMAD zips and deterministically LPT-assign `(dataset, category, seed)` units across `num_shards`."""
    all_samples: dict[str, list[ZipSample]] = {}
    by_ds_cat: dict[str, dict[str, list[ZipSample]]] = {}
    tasks: list[dict[str, Any]] = []

    for ds in datasets:
        key = ds.lower().replace("-", "_")
        zpath = mmad_dir / HELD_OUT_ZIPS[key]
        if not zpath.is_file():
            raise FileNotFoundError(f"Held-out zip not found: {zpath}")
        samples = load_heldout_zip(zpath, dataset_name=key, categories=categories_filter)
        all_samples[key] = samples
        cdict: dict[str, list[ZipSample]] = defaultdict(list)
        for s in samples:
            cdict[s.category].append(s)
        by_ds_cat[key] = dict(cdict)
        for cat in sorted(cdict.keys()):
            n_test = sum(1 for s in cdict[cat] if s.split == "test")
            n_train_good = sum(1 for s in cdict[cat] if s.split == "train" and s.label == 0)
            if n_test == 0 or n_train_good == 0:
                continue
            for sd in seeds:
                tasks.append(
                    {
                        "dataset": key,
                        "category": cat,
                        "seed": int(sd),
                        "num_test": int(n_test),
                        "num_train_good": int(n_train_good),
                    }
                )

    # LPT greedy bin-packing: largest num_test first, tie-broken deterministically by (dataset, category, seed)
    ordered = sorted(tasks, key=lambda t: (-t["num_test"], t["dataset"], t["category"], t["seed"]))
    shard_loads = [0 for _ in range(max(1, int(num_shards)))]
    shard_bins: dict[int, list[dict[str, Any]]] = {i: [] for i in range(max(1, int(num_shards)))}
    for t in ordered:
        best_s = min(range(len(shard_loads)), key=lambda idx: (shard_loads[idx], idx))
        shard_bins[best_s].append(t)
        shard_loads[best_s] += t["num_test"]

    # Sort each shard's tasks by (dataset, category, seed) for locality
    for s_idx in shard_bins:
        shard_bins[s_idx].sort(key=lambda t: (t["dataset"], t["category"], t["seed"]))

    return all_samples, by_ds_cat, tasks, shard_bins


# ---------------------------------------------------------------------------
# Statistical Helpers & Atomic I/O
# ---------------------------------------------------------------------------


def paired_bootstrap_wilcoxon(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_bootstrap: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired delta (A - B), bootstrap 95% CI (4000 resamples, seed=42), win rate, two-sided Wilcoxon p."""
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
            "win_rate_a_gt_b": float("nan"),
            "wilcoxon_p": None,
        }
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    if np.allclose(diff, 0.0):
        w_p = 1.0
    else:
        try:
            res = scipy_stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            w_p = float(res.pvalue)
        except Exception:
            w_p = float("nan")

    return {
        "n": n,
        "mean_a": round(float(np.mean(a)), 6),
        "mean_b": round(float(np.mean(b)), 6),
        "mean_delta": round(float(np.mean(diff)), 6),
        "median_delta": round(float(np.median(diff)), 6),
        "ci95": [round(float(ci_lo), 6), round(float(ci_hi), 6)],
        "win_rate_a_gt_b": round(float(np.mean(diff > 0.0)), 4),
        "wilcoxon_p": round(w_p, 6) if math.isfinite(w_p) else None,
    }


def _mean_std_dict(vals: Sequence[float]) -> dict[str, float]:
    arr = np.asarray([float(v) for v in vals if v is not None and math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "std_ddof1": float("nan")}
    return {
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr, ddof=0)), 6),
        "std_ddof1": round(float(np.std(arr, ddof=1)), 6) if arr.size > 1 else 0.0,
    }


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def expand_shard_paths(specs: Sequence[str]) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()
    for raw in specs:
        matches = sorted(glob.glob(raw, recursive=True))
        if not matches and Path(raw).is_file():
            matches = [raw]
        for m in matches:
            p = Path(m)
            key = str(p.resolve())
            if key not in seen and p.is_file():
                seen.add(key)
                found.append(p)
    return found


# ---------------------------------------------------------------------------
# Shard Merger & Full Statistical Aggregation
# ---------------------------------------------------------------------------


def merge_p2_shards(
    shard_specs: Sequence[str],
    out_path: Path,
    *,
    pillar1_merged_dir: Path | None = DEFAULT_PILLAR1_MERGED_DIR,
    allow_partial: bool = False,
) -> dict[str, Any]:
    files = expand_shard_paths(shard_specs)
    if not files:
        raise FileNotFoundError(f"No shard JSONs matched: {shard_specs}")

    # records[ds][seed_str][variant][cat] = metrics_dict
    records: dict[str, dict[str, dict[str, dict[str, dict[str, float]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    cat_counts: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
    load_meta = None
    config_ref = None
    parity_checks: list[dict[str, Any]] = []
    path_counts: dict[str, int] = defaultdict(int)
    elapsed_sum = 0.0
    seeds_seen: set[int] = set()

    for fp in files:
        d = json.loads(fp.read_text(encoding="utf-8"))
        elapsed_sum += float(d.get("elapsed_s", 0.0))
        if load_meta is None:
            load_meta = d.get("load_meta")
        if config_ref is None:
            config_ref = d.get("config")
        if d.get("first_query_parity_check"):
            parity_checks.append(d["first_query_parity_check"])
        for k_p, cnt in d.get("cgf_path_counts", {}).items():
            path_counts[str(k_p)] += int(cnt)

        for entry in d.get("task_results", []):
            ds = str(entry["dataset"])
            cat = str(entry["category"])
            sd = int(entry["seed"])
            sd_str = str(sd)
            seeds_seen.add(sd)
            cat_counts[ds][sd_str][cat] = entry["category_counts"]
            for v in VARIANTS:
                records[ds][sd_str][v][cat] = entry["metrics"][v]

    datasets = sorted(records.keys())
    seeds = sorted(seeds_seen)
    seed_strs = [str(s) for s in seeds]

    if not allow_partial:
        if datasets != sorted(DATASETS_DEFAULT):
            raise AssertionError(f"Expected datasets {sorted(DATASETS_DEFAULT)}, got {datasets}")
        if seeds != [0, 1, 2]:
            raise AssertionError(f"Expected seeds [0, 1, 2], got {seeds}")
        for ds in datasets:
            exp_n = EXPECTED_CAT_COUNTS[ds]
            for ss in seed_strs:
                got_n = len(records[ds][ss][VARIANTS[0]])
                if got_n != exp_n:
                    raise AssertionError(f"Incomplete merge for {ds} seed={ss}: {got_n}/{exp_n} categories")

    # Per-suite 3-seed summaries and per-category 3-seed means
    suites_summary: dict[str, Any] = {}
    all27_cat_3seed: dict[str, dict[str, dict[str, float]]] = {v: {} for v in VARIANTS}  # variant -> "ds/cat" -> metric -> 3-seed mean
    all27_per_seed_cat: dict[str, dict[str, dict[str, dict[str, float]]]] = {
        ss: {v: {} for v in VARIANTS} for ss in seed_strs
    }

    for ds in datasets:
        cats = sorted(records[ds][seed_strs[0]][VARIANTS[0]].keys())
        per_seed_macro: dict[str, dict[str, dict[str, float]]] = {}
        for ss in seed_strs:
            per_seed_macro[ss] = {v: _macro_average(records[ds][ss][v]) for v in VARIANTS}
            for v in VARIANTS:
                for cat in cats:
                    all27_per_seed_cat[ss][v][f"{ds}/{cat}"] = records[ds][ss][v][cat]

        seed3_summary: dict[str, dict[str, Any]] = {v: {} for v in VARIANTS}
        per_cat_3seed: dict[str, dict[str, dict[str, Any]]] = {v: {} for v in VARIANTS}
        for v in VARIANTS:
            for mk in REPORT_METRICS:
                vals = [per_seed_macro[ss][v][mk] for ss in seed_strs if mk in per_seed_macro[ss][v]]
                ms = _mean_std_dict(vals)
                ms["by_seed"] = {
                    ss: round(float(per_seed_macro[ss][v][mk]), 6)
                    for ss in seed_strs
                    if mk in per_seed_macro[ss][v]
                }
                seed3_summary[v][mk] = ms
            for cat in cats:
                per_cat_3seed[v][cat] = {}
                key27 = f"{ds}/{cat}"
                all27_cat_3seed[v][key27] = {}
                for mk in REPORT_METRICS:
                    cvals = [records[ds][ss][v][cat][mk] for ss in seed_strs if cat in records[ds][ss][v]]
                    ms = _mean_std_dict(cvals)
                    per_cat_3seed[v][cat][mk] = ms
                    all27_cat_3seed[v][key27][mk] = float(ms["mean"])

        suites_summary[ds] = {
            "num_categories": len(cats),
            "categories": cats,
            "seeds": seeds,
            "3seed_macro_summary": seed3_summary,
            "per_seed_macro": per_seed_macro,
            "per_category_3seed": per_cat_3seed,
            "per_seed_per_category": {ss: dict(records[ds][ss]) for ss in seed_strs},
            "category_counts_seed0": cat_counts[ds].get(seed_strs[0], {}),
        }

    # 2-suite 27-class macro (macro across all 27 categories per seed -> 3-seed mean ± std)
    macro27_per_seed: dict[str, dict[str, dict[str, float]]] = {}
    macro_ds_equal_per_seed: dict[str, dict[str, dict[str, float]]] = {}
    for ss in seed_strs:
        macro27_per_seed[ss] = {v: _macro_average(all27_per_seed_cat[ss][v]) for v in VARIANTS}
        macro_ds_equal_per_seed[ss] = {}
        for v in VARIANTS:
            macro_ds_equal_per_seed[ss][v] = {
                mk: float(
                    np.mean([suites_summary[ds]["per_seed_macro"][ss][v][mk] for ds in datasets])
                )
                for mk in REPORT_METRICS
            }

    two_suite_27class_3seed: dict[str, dict[str, Any]] = {v: {} for v in VARIANTS}
    two_suite_dataset_equal_3seed: dict[str, dict[str, Any]] = {v: {} for v in VARIANTS}
    for v in VARIANTS:
        for mk in REPORT_METRICS:
            vals27 = [macro27_per_seed[ss][v][mk] for ss in seed_strs]
            ms27 = _mean_std_dict(vals27)
            ms27["by_seed"] = {ss: round(float(macro27_per_seed[ss][v][mk]), 6) for ss in seed_strs}
            two_suite_27class_3seed[v][mk] = ms27

            vals_eq = [macro_ds_equal_per_seed[ss][v][mk] for ss in seed_strs]
            ms_eq = _mean_std_dict(vals_eq)
            ms_eq["by_seed"] = {ss: round(float(macro_ds_equal_per_seed[ss][v][mk]), 6) for ss in seed_strs}
            two_suite_dataset_equal_3seed[v][mk] = ms_eq

    # Paired category-level bootstrap 95% CIs (4000 resamples, seed=42) & two-sided Wilcoxon p-values
    pair_specs = [
        ("std_global_fuse_minus_ruler_nn", "std_global_fuse", "ruler_nn"),
        ("matched_ref_global_fuse_minus_ruler_nn", "matched_ref_global_fuse", "ruler_nn"),
        ("matched_ref_global_fuse_minus_std_global_fuse", "matched_ref_global_fuse", "std_global_fuse"),
        ("std_global_fuse_raw_minus_ruler_nn", "std_global_fuse_raw", "ruler_nn"),
        ("matched_ref_global_fuse_raw_minus_ruler_nn", "matched_ref_global_fuse_raw", "ruler_nn"),
        ("matched_ref_global_fuse_raw_minus_std_global_fuse_raw", "matched_ref_global_fuse_raw", "std_global_fuse_raw"),
        ("matched_ref_cal_cgf_minus_std_cal_cgf", "matched_ref_cal_cgf", "std_cal_cgf"),
        ("matched_ref_raw_cgf_minus_std_raw_cgf", "matched_ref_raw_cgf", "std_raw_cgf"),
        ("std_fixpoint_coupled_minus_ruler_nn", "std_fixpoint_coupled", "ruler_nn"),
        ("matched_ref_fixpoint_coupled_minus_ruler_nn", "matched_ref_fixpoint_coupled", "ruler_nn"),
        ("matched_ref_fixpoint_coupled_minus_std_fixpoint_coupled", "matched_ref_fixpoint_coupled", "std_fixpoint_coupled"),
    ]

    all27_keys = sorted(all27_cat_3seed[VARIANTS[0]].keys())

    def _compute_paired_block(cat_keys: Sequence[str]) -> dict[str, Any]:
        out_b: dict[str, Any] = {}
        for comp_name, va, vb in pair_specs:
            out_b[comp_name] = {
                mk: paired_bootstrap_wilcoxon(
                    [all27_cat_3seed[va][k][mk] for k in cat_keys],
                    [all27_cat_3seed[vb][k][mk] for k in cat_keys],
                    n_bootstrap=4000,
                    seed=42,
                )
                for mk in STAT_METRICS
            }
        return out_b

    paired_stats: dict[str, Any] = {
        "protocol": (
            "Paired category-level statistics on 3-seed category means (n=27 across MVTec-AD+VisA, "
            "plus per-suite n=15 & n=12), 4000 bootstrap resamples (seed=42), two-sided Wilcoxon signed-rank"
        ),
        "all_27_categories": _compute_paired_block(all27_keys),
        "per_suite": {
            ds: _compute_paired_block([k for k in all27_keys if k.startswith(f"{ds}/")])
            for ds in datasets
        },
    }

    # Verify Table 2 parity against existing Pillar 1 merged JSONs (if present)
    table2_parity: dict[str, Any] = {}
    if pillar1_merged_dir is not None and pillar1_merged_dir.is_dir():
        var_map = {
            "ruler_nn": "ruler_nn",
            "std_raw_cgf": "raw_cgf",
            "std_cal_cgf": "cal_cgf",
            "std_global_fuse": "fixpoint_global_fuse",
            "std_fixpoint_coupled": "fixpoint_coupled",
        }
        for ds in datasets:
            ds_parity: dict[str, Any] = {}
            for ss in seed_strs:
                ref_file = pillar1_merged_dir / f"{ds}_k4_s{ss}.json"
                if not ref_file.is_file():
                    continue
                ref_d = json.loads(ref_file.read_text(encoding="utf-8"))
                ref_macro = ref_d["results"][ds]["4shot"]["per_seed"][ss]["macro_summary"]
                s_diff: dict[str, Any] = {}
                for our_v, ref_v in var_map.items():
                    if ref_v not in ref_macro:
                        continue
                    s_diff[our_v] = {
                        mk: round(
                            float(suites_summary[ds]["per_seed_macro"][ss][our_v][mk])
                            - float(ref_macro[ref_v][mk]),
                            6,
                        )
                        for mk in STAT_METRICS
                        if mk in ref_macro[ref_v]
                    }
                ds_parity[f"seed_{ss}"] = s_diff
            if ds_parity:
                table2_parity[ds] = ds_parity

    report: dict[str, Any] = {
        "experiment": "P2_detection_cgf_matched_reference_causal_ablation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": datasets,
        "k_shot": 4,
        "seeds": seeds,
        "total_categories": len(all27_keys),
        "variants": list(VARIANTS),
        "variant_definitions": {
            "ruler_nn": "Frozen DINOv2-L 4-shot patch NN baseline",
            "std_raw_cgf": "Standard CGF (same_weight_keep=True, null_drop_refs=True: repair_with_ref vs keep_no_ref), raw amplitude",
            "std_cal_cgf": "Standard CGF calibrated with locked MonotoneFieldCalibrator (calibrator.pt)",
            "std_global_fuse_raw": "w_cal * std_raw_cgf + w_nn * (ruler_nn / 0.5)",
            "std_global_fuse": "w_cal * std_cal_cgf + w_nn * (ruler_nn / 0.5) [exact Table 2 fixpoint_global_fuse / global_fuse_cal]",
            "std_fixpoint_coupled": "std_global_fuse + w_pos * max(s_pos_std, 0) [exact Table 2 fixpoint_coupled]",
            "matched_ref_raw_cgf": "Matched-Ref CGF (same_weight_keep=True, null_drop_refs=False: repair_with_ref vs keep_with_ref), raw amplitude",
            "matched_ref_cal_cgf": "Matched-Ref CGF calibrated with locked MonotoneFieldCalibrator (calibrator.pt)",
            "matched_ref_global_fuse_raw": "w_cal * matched_ref_raw_cgf + w_nn * (ruler_nn / 0.5)",
            "matched_ref_global_fuse": "w_cal * matched_ref_cal_cgf + w_nn * (ruler_nn / 0.5) [matched_ref global_fuse_cal]",
            "matched_ref_fixpoint_coupled": "matched_ref_global_fuse + w_pos * max(s_pos_matched_ref, 0)",
        },
        "load_meta": load_meta,
        "config": config_ref,
        "cgf_path_counts": dict(path_counts),
        "first_query_parity_checks": parity_checks,
        "elapsed_s_sum": round(elapsed_sum, 2),
        "two_suite_27class_macro_3seed": two_suite_27class_3seed,
        "two_suite_dataset_equal_macro_3seed": two_suite_dataset_equal_3seed,
        "paired_statistics": paired_stats,
        "table2_parity_check": table2_parity,
        "suites": suites_summary,
        "merged_from": [str(f) for f in files],
    }
    _atomic_write_json(out_path, report)
    return report


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mmad-dir", type=Path, default=DEFAULT_MMAD_DIR)
    p.add_argument("--allow-heldout-final", action="store_true", help="Explicitly unlock held-out MVTec-AD/VisA evaluation")
    p.add_argument("--datasets", type=str, default="mvtec_ad,visa")
    p.add_argument("--categories", type=str, default=None, help="Optional comma-separated category filter")
    p.add_argument("--k-shot", type=int, default=4)
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)

    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--sensenova-repo", type=Path, default=DEFAULT_SENSENOVA_REPO)
    p.add_argument("--peft-adapter", type=Path, default=DEFAULT_PEFT_ADAPTER)
    p.add_argument("--calibrator-pt", type=Path, default=DEFAULT_CALIBRATOR_PT)
    p.add_argument("--dinov2-path", type=Path, default=DEFAULT_DINOV2_PATH)
    p.add_argument("--pillar1-merged-dir", type=Path, default=DEFAULT_PILLAR1_MERGED_DIR)

    p.add_argument("--t-grid", type=str, default="0.25,0.45,0.65")
    p.add_argument("--num-noise", type=int, default=2)
    p.add_argument("--target-pixels", type=int, default=512 * 512)
    p.add_argument("--ruler-size", type=int, default=518)
    p.add_argument("--eval-size", type=int, default=256)
    p.add_argument("--topk-frac", type=float, default=0.005)
    p.add_argument("--w-cal", type=float, default=0.50)
    p.add_argument("--w-nn", type=float, default=0.40)
    p.add_argument("--eta", type=float, default=0.50)
    p.add_argument("--w-pos", type=float, default=0.50)
    p.add_argument("--max-test-per-cat", type=int, default=None)
    p.add_argument("--exact-two-pass", action="store_true", default=False, help="Call compute_cgf_batched twice instead of 3K shared-cond")
    p.add_argument("--skip-parity-check", action="store_true", default=False)

    p.add_argument("--merge-shards", type=str, nargs="+", default=None)
    p.add_argument("--allow-partial-merge", action="store_true", default=False)
    p.add_argument("--verify-plan-only", action="store_true", default=False, help="CPU-only check of 27 categories, 81 tasks, and 8-GPU LPT load balance")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    datasets = [d.strip().lower().replace("-", "_") for d in args.datasets.split(",") if d.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    cats_filter = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
    t_grid_sn = tuple(float(t.strip()) for t in args.t_grid.split(",") if t.strip())

    if args.verify_plan_only:
        _, by_ds_cat, tasks, shard_bins = build_task_list_and_assign_shards(
            args.mmad_dir, datasets, seeds, max(1, args.num_shards), categories_filter=cats_filter
        )
        # Verify ref sampling matches Pillar 1 seed 0 if available
        ref_match_count = 0
        for ds in datasets:
            p1_f = args.pillar1_merged_dir / f"{ds}_k{args.k_shot}_s0.json"
            if p1_f.is_file():
                p1_cc = json.loads(p1_f.read_text(encoding="utf-8"))["results"][ds][f"{args.k_shot}shot"]["per_seed"]["0"]["category_counts"]
                for cat, items in sorted(by_ds_cat[ds].items()):
                    train_good = [s for s in items if s.split == "train" and s.label == 0]
                    refs = sample_nested_references(train_good, dataset=ds, category=cat, seed=0, k_shot=args.k_shot)
                    got_members = [r.image_member for r in refs]
                    if cat in p1_cc:
                        assert got_members == p1_cc[cat]["ref_members"], (
                            f"4-shot ref mismatch for {ds}/{cat} s0: {got_members} != {p1_cc[cat]['ref_members']}"
                        )
                        ref_match_count += 1
        shard_loads = {
            str(si): {
                "num_tasks": len(tl),
                "total_test_imgs": sum(t["num_test"] for t in tl),
            }
            for si, tl in sorted(shard_bins.items())
        }
        print(
            json.dumps(
                {
                    "status": "OK",
                    "datasets": {ds: len(by_ds_cat[ds]) for ds in datasets},
                    "total_tasks": len(tasks),
                    "total_query_evals": sum(t["num_test"] for t in tasks),
                    "pillar1_seed0_ref_exact_matches": ref_match_count,
                    "calibrator_pt_exists": args.calibrator_pt.is_file(),
                    "peft_adapter_exists": (args.peft_adapter / "adapter_config.json").is_file(),
                    "shard_loads": shard_loads,
                },
                indent=2,
            )
        )
        return 0

    if args.merge_shards:
        rep = merge_p2_shards(
            args.merge_shards,
            args.out,
            pillar1_merged_dir=args.pillar1_merged_dir,
            allow_partial=args.allow_partial_merge,
        )
        summary_print = {
            "out": str(args.out),
            "total_categories": rep["total_categories"],
            "seeds": rep["seeds"],
            "two_suite_27class_macro_3seed": {
                v: {
                    mk: {
                        "mean": rep["two_suite_27class_macro_3seed"][v][mk]["mean"],
                        "std": rep["two_suite_27class_macro_3seed"][v][mk]["std"],
                    }
                    for mk in ("image_auroc", "pixel_auroc", "pixel_ap", "aupro30")
                }
                for v in (
                    "ruler_nn",
                    "std_raw_cgf",
                    "std_cal_cgf",
                    "std_global_fuse",
                    "matched_ref_raw_cgf",
                    "matched_ref_cal_cgf",
                    "matched_ref_global_fuse",
                )
            },
            "paired_all27_key": {
                k: {
                    mk: rep["paired_statistics"]["all_27_categories"][k][mk]
                    for mk in ("image_auroc", "pixel_ap", "aupro30")
                }
                for k in (
                    "std_global_fuse_minus_ruler_nn",
                    "matched_ref_global_fuse_minus_ruler_nn",
                    "matched_ref_global_fuse_minus_std_global_fuse",
                )
            },
        }
        print(json.dumps(summary_print, indent=2))
        return 0

    assert_heldout_final_allowed(args.allow_heldout_final)
    if not args.calibrator_pt.is_file():
        raise FileNotFoundError(f"Missing calibrator.pt: {args.calibrator_pt}")

    _, by_ds_cat, _, shard_bins = build_task_list_and_assign_shards(
        args.mmad_dir, datasets, seeds, args.num_shards, categories_filter=cats_filter
    )
    my_tasks = shard_bins[args.shard_idx]
    total_imgs = sum(t["num_test"] for t in my_tasks)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    t0 = time.time()

    print(
        f"[P2 shard {args.shard_idx}/{args.num_shards}] device={device} tasks={len(my_tasks)} "
        f"total_imgs={total_imgs} exact_two_pass={args.exact_two_pass}",
        flush=True,
    )

    from iadu.fixpoint.radio_comparator import FrozenGeometricRuler
    from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter

    adapter = SenseNovaFixpointAdapter(args.model_dir, args.sensenova_repo, device=device, dtype=dtype)
    calibrator, load_meta = load_peft_or_s1_checkpoint(
        adapter,
        ckpt_dir=args.calibrator_pt.parent,
        device=device,
        peft_adapter=args.peft_adapter,
        merge_peft=True,
        allow_untrained_base=False,
    )
    if not load_meta["calibrator_loaded"]:
        # Support non-standard calibrator filename if explicitly provided
        state = torch.load(args.calibrator_pt, map_location=device, weights_only=False)
        sd = state["calibrator"] if isinstance(state, dict) and "calibrator" in state else state
        calibrator.load_state_dict(sd)
        calibrator.eval()
        load_meta["cal_path"] = str(args.calibrator_pt)
        load_meta["calibrator_loaded"] = True
    assert load_meta["calibrator_loaded"] is True, f"Failed to load calibrator: {load_meta}"
    assert load_meta["merged_peft"] is True, f"Expected merged_peft=True: {load_meta}"

    ruler = FrozenGeometricRuler("dinov2", args.dinov2_path, device=device, dtype=dtype)
    store = ZipImageStore(pil_cache_maxsize=64)

    task_results: list[dict[str, Any]] = []
    path_counts: dict[str, int] = defaultdict(int)
    first_query_parity: dict[str, Any] | None = None
    done_imgs = 0

    try:
        for ti, task in enumerate(my_tasks):
            ds = task["dataset"]
            cat = task["category"]
            seed = int(task["seed"])
            items = by_ds_cat[ds][cat]
            train_good = [s for s in items if s.split == "train" and s.label == 0]
            test_all = [s for s in items if s.split == "test"]

            ref_samples = sample_nested_references(
                train_good, dataset=ds, category=cat, seed=seed, k_shot=args.k_shot
            )
            ref_pils = [
                store.read_pil(s.zip_path, s.image_member, "RGB", cache=True)
                for s in ref_samples
            ]

            test_sel = test_all
            if args.max_test_per_cat is not None and len(test_sel) > args.max_test_per_cat:
                test_sel = test_sel[: args.max_test_per_cat]

            # Encode DINOv2-L 4-shot reference bank ONCE for this (dataset, category, seed)
            ref_t = torch.stack([_pil_to_unit_tensor(im, args.ruler_size, ruler.device) for im in ref_pils])
            ref_bank = ruler.encode_reference_bank(ref_t)

            cat_t0 = time.perf_counter()
            cat_maps: dict[str, list[np.ndarray]] = {v: [] for v in VARIANTS}
            masks_list: list[np.ndarray] = []

            for idx, s in enumerate(test_sel):
                if s.label == 1 and not s.mask_members:
                    raise FileNotFoundError(
                        f"Missing ground-truth mask for anomalous sample {s.zip_path}::{s.image_member}"
                    )
                q_pil = store.read_pil(s.zip_path, s.image_member, "RGB")
                seed_val = seed * 100000 + idx

                # 1. Frozen DINOv2-L 4-shot NN (ruler_nn)
                x_q = _pil_to_unit_tensor(q_pil, args.ruler_size, ruler.device).unsqueeze(0)
                r0 = ruler.compare_with_bank(x_q, ref_bank)
                m_nn = _upsample_2d(r0.anomaly_map, args.eval_size)

                # 2. Standard CGF (null_drop_refs=True) & Matched-Ref CGF (null_drop_refs=False)
                cgf_res = compute_std_and_matched_ref_cgf(
                    adapter,
                    calibrator,
                    q_pil,
                    ref_pils,
                    prompt_norm=DEFAULT_PROMPT_NORM,
                    t_grid_sn=t_grid_sn,
                    num_noise=args.num_noise,
                    target_pixels=args.target_pixels,
                    seed_val=seed_val,
                    topk_frac=args.topk_frac,
                    exact_two_pass=args.exact_two_pass,
                )
                path_counts[str(cgf_res["path_used"])] += 1
                amp_std, disp_std, cal_std = cgf_res["std"]
                amp_mr, disp_mr, cal_mr = cgf_res["matched_ref"]

                # Optional 1-query parity verification between 3K shared path and exact two-pass on shard 0
                if (
                    first_query_parity is None
                    and args.shard_idx == 0
                    and not args.exact_two_pass
                    and not args.skip_parity_check
                    and ti == 0
                    and idx == 0
                ):
                    ref_two = compute_std_and_matched_ref_cgf(
                        adapter,
                        calibrator,
                        q_pil,
                        ref_pils,
                        prompt_norm=DEFAULT_PROMPT_NORM,
                        t_grid_sn=t_grid_sn,
                        num_noise=args.num_noise,
                        target_pixels=args.target_pixels,
                        seed_val=seed_val,
                        topk_frac=args.topk_frac,
                        exact_two_pass=True,
                    )
                    first_query_parity = {
                        "dataset": ds,
                        "category": cat,
                        "seed": seed,
                        "query_idx": idx,
                        "path_used": cgf_res["path_used"],
                        "std_amp_max_abs_diff": round(float((amp_std - ref_two["std"][0]).abs().max().item()), 6),
                        "std_cal_max_abs_diff": round(float((cal_std - ref_two["std"][2]).abs().max().item()), 6),
                        "matched_ref_amp_max_abs_diff": round(
                            float((amp_mr - ref_two["matched_ref"][0]).abs().max().item()), 6
                        ),
                        "matched_ref_cal_max_abs_diff": round(
                            float((cal_mr - ref_two["matched_ref"][2]).abs().max().item()), 6
                        ),
                    }
                    print(f"[P2 parity check] {json.dumps(first_query_parity)}", flush=True)

                # 3. Causal +D intervention score s_pos for both arms (matching FixpointCoupledScorer)
                fixed_ref = r0.matched_ref
                e0 = (r0.query_feat - fixed_ref).pow(2).sum(dim=1)
                d_pix_std = 0.5 * F.interpolate(
                    disp_std, size=(args.ruler_size, args.ruler_size), mode="bilinear", align_corners=False
                )
                q_pos_std = ruler.extract_patch_grid((x_q + args.eta * d_pix_std).clamp(0.0, 1.0))[-1]
                s_pos_std = e0 - (q_pos_std - fixed_ref).pow(2).sum(dim=1)

                d_pix_mr = 0.5 * F.interpolate(
                    disp_mr, size=(args.ruler_size, args.ruler_size), mode="bilinear", align_corners=False
                )
                q_pos_mr = ruler.extract_patch_grid((x_q + args.eta * d_pix_mr).clamp(0.0, 1.0))[-1]
                s_pos_mr = e0 - (q_pos_mr - fixed_ref).pow(2).sum(dim=1)

                m_std_raw = _upsample_2d(amp_std, args.eval_size)
                m_std_cal = _upsample_2d(cal_std, args.eval_size)
                m_std_pos = _upsample_2d(s_pos_std, args.eval_size)
                m_mr_raw = _upsample_2d(amp_mr, args.eval_size)
                m_mr_cal = _upsample_2d(cal_mr, args.eval_size)
                m_mr_pos = _upsample_2d(s_pos_mr, args.eval_size)

                nn_scaled = args.w_nn * (m_nn / 0.5)
                std_fuse_raw = (args.w_cal * m_std_raw + nn_scaled).astype(np.float32)
                std_fuse_cal = (args.w_cal * m_std_cal + nn_scaled).astype(np.float32)
                std_coupled = (std_fuse_cal + args.w_pos * np.maximum(m_std_pos, 0.0)).astype(np.float32)

                mr_fuse_raw = (args.w_cal * m_mr_raw + nn_scaled).astype(np.float32)
                mr_fuse_cal = (args.w_cal * m_mr_cal + nn_scaled).astype(np.float32)
                mr_coupled = (mr_fuse_cal + args.w_pos * np.maximum(m_mr_pos, 0.0)).astype(np.float32)

                cat_maps["ruler_nn"].append(m_nn.astype(np.float32))
                cat_maps["std_raw_cgf"].append(m_std_raw.astype(np.float32))
                cat_maps["std_cal_cgf"].append(m_std_cal.astype(np.float32))
                cat_maps["std_global_fuse_raw"].append(std_fuse_raw)
                cat_maps["std_global_fuse"].append(std_fuse_cal)
                cat_maps["std_fixpoint_coupled"].append(std_coupled)
                cat_maps["matched_ref_raw_cgf"].append(m_mr_raw.astype(np.float32))
                cat_maps["matched_ref_cal_cgf"].append(m_mr_cal.astype(np.float32))
                cat_maps["matched_ref_global_fuse_raw"].append(mr_fuse_raw)
                cat_maps["matched_ref_global_fuse"].append(mr_fuse_cal)
                cat_maps["matched_ref_fixpoint_coupled"].append(mr_coupled)

                m_eval, _ = store.read_mask_and_width(s.zip_path, s.mask_members, args.eval_size)
                masks_list.append(m_eval)

            labels = np.array([s.label for s in test_sel], dtype=np.uint8)
            masks_arr = np.stack(masks_list, axis=0)
            metrics_by_var: dict[str, dict[str, float]] = {}
            for v in VARIANTS:
                arr = np.stack(cat_maps[v], axis=0)
                metrics_by_var[v] = compute_category_metrics_dual(
                    labels, masks_arr, arr, topk_frac=args.topk_frac
                )

            dt_cat = time.perf_counter() - cat_t0
            done_imgs += len(test_sel)
            task_results.append(
                {
                    "dataset": ds,
                    "category": cat,
                    "seed": seed,
                    "elapsed_s": round(dt_cat, 2),
                    "category_counts": {
                        "effective_k_shot": len(ref_samples),
                        "ref_members": [r.image_member for r in ref_samples],
                        "num_test": len(test_sel),
                        "num_anomalous": int(labels.sum()),
                        "num_normal": int((labels == 0).sum()),
                    },
                    "metrics": metrics_by_var,
                }
            )
            print(
                f"[P2 shard {args.shard_idx}] ({ti + 1}/{len(my_tasks)}, {done_imgs}/{total_imgs} imgs) "
                f"{ds}/{cat} s={seed} in {dt_cat:.1f}s ({dt_cat / max(1, len(test_sel)):.2f}s/img) | "
                f"NN pAP={metrics_by_var['ruler_nn']['pixel_ap']:.3f} | "
                f"std_cal pAP={metrics_by_var['std_cal_cgf']['pixel_ap']:.3f} fuse={metrics_by_var['std_global_fuse']['pixel_ap']:.3f} | "
                f"mr_cal pAP={metrics_by_var['matched_ref_cal_cgf']['pixel_ap']:.3f} fuse={metrics_by_var['matched_ref_global_fuse']['pixel_ap']:.3f}",
                flush=True,
            )
    finally:
        store.close()

    shard_report: dict[str, Any] = {
        "experiment": "P2_detection_cgf_matched_reference_causal_ablation_shard",
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "elapsed_s": round(time.time() - t0, 2),
        "load_meta": load_meta,
        "cgf_path_counts": dict(path_counts),
        "first_query_parity_check": first_query_parity,
        "config": {
            "datasets": datasets,
            "k_shot": args.k_shot,
            "seeds": seeds,
            "t_grid_sn": list(t_grid_sn),
            "num_noise": args.num_noise,
            "target_pixels": args.target_pixels,
            "ruler_size": args.ruler_size,
            "eval_size": args.eval_size,
            "topk_frac": args.topk_frac,
            "w_cal": args.w_cal,
            "w_nn": args.w_nn,
            "eta": args.eta,
            "w_pos": args.w_pos,
            "same_weight_keep": True,
            "merge_peft": True,
            "exact_two_pass": bool(args.exact_two_pass),
            "peft_adapter": str(args.peft_adapter),
            "calibrator_pt": str(args.calibrator_pt),
            "dinov2_path": str(args.dinov2_path),
        },
        "task_results": task_results,
    }
    _atomic_write_json(args.out, shard_report)
    print(f"[P2 shard {args.shard_idx}] Saved {args.out} ({shard_report['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
