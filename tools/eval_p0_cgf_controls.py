#!/usr/bin/env python3
"""P0 CGF mechanism & prompt-symmetry controls (source_dev 6-class & heldout8 8-class).

Implements four controlled mechanism diagnostics without modifying `tools/eval_pair_symmetry.py`
or overwriting existing 4-arm baseline caches:
  1. `minimal_verb_asymmetric`: 5th prompt-pair arm completing the 2x2 factorial
     (prompt wording: original vs minimal_verb) x (keep-branch refs: asymmetric vs matched),
     with CPU `--aggregate` supporting `--baseline-pair-dir` (read-only, plan-verified) to compute:
       - `minimal_asym - orig_asym`
       - `minimal_asym - minimal_matched`
       - Difference-in-Differences (DiD): `(minimal_asym - minimal_matched) - (orig_asym - orig_matched)`
  2. `independent_noise`: truly independent noise realizations (`eps_rep != eps_keep`) for the
     repair and keep branches under the exact same `t_grid_sn` and `num_noise` evaluation budget
     (not merely changing the outer shared seed).
  3. `repair_residual` & `keep_residual`: per-state aggregated one-sided reconstruction residuals
     strictly preserving CGF aggregation order:
       `M_rep  = (1/K) sum_k ||x0_rep_k  - x_q||_2`
       `M_keep = (1/K) sum_k ||x0_keep_k - x_q||_2`
     (never `||mean_k(x0_k) - x_q||_2`, avoiding Jensen aggregation mismatch).
  4. `base_cgf`: native unmerged `SenseNova-U1.5-8B-MoT` (no PEFT adapter loaded or merged,
     never calling `disable_adapter()` on a merged LoRA model).
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import fcntl
import gc
import inspect
import json
import os
from pathlib import Path
import sys
import zipfile
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from iadu.data.v3_source_split import (  # noqa: E402
    V3_SOURCE_DEV_CATEGORIES_BY_SOURCE,
    assert_source_only_record,
    is_v3_source_dev_category,
)
from iadu.fixpoint.fast_cgf import (  # noqa: E402
    _batched_step_inputs,
    _expand_flash_kv_cache,
    _get_flash_cache_batch_size,
    _make_pair_batched_cache,
    _reconstruct_x0_fp32,
    compute_cgf_batched,
)
from iadu.fixpoint.sensenova_adapter import (  # noqa: E402
    DEFAULT_PROMPT_KEEP,
    SenseNovaFixpointAdapter,
    _pil_to_norm_tensor,
)
from tools.eval_heldout_suite import (  # noqa: E402
    DEFAULT_PROMPT_NORM,
    HELD_OUT_ZIPS,
    ZipImageStore,
    ZipSample,
    _macro_average,
    _upsample_2d,
    assert_heldout_final_allowed,
    load_heldout_zip,
    load_peft_or_s1_checkpoint,
)
from tools.eval_p2_cgf_matched_ref import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    DEFAULT_PEFT_ADAPTER,
    DEFAULT_SENSENOVA_REPO,
    _atomic_write_json,
    _DATA_ROOT,
)
from tools.eval_pair_symmetry import (  # noqa: E402
    ANOMALY_LIMIT,
    CATEGORIES as HELDOUT8_CATEGORIES,
    EVAL_SIZE,
    K_SHOT,
    NORMAL_LIMIT,
    NUM_NOISE,
    PAIRS as BASELINE_PAIRS,
    SEED,
    TARGET_PIXELS,
    TIMES,
    TOPK_FRAC,
    PromptPair,
    _MINIMAL,
    build_plan,
    category_metrics,
    read_json,
    save_maps,
    verify_or_write,
)


# ---------------------------------------------------------------------------
# Constants, Splits, Prompts, and Selectable Arms
# ---------------------------------------------------------------------------

SOURCE_DEV_CATEGORIES: tuple[tuple[str, str], ...] = (
    *(("real_iad", cat) for cat in V3_SOURCE_DEV_CATEGORIES_BY_SOURCE["Real-IAD"]),
    *(("real_iad_variety", cat) for cat in V3_SOURCE_DEV_CATEGORIES_BY_SOURCE["Real-IAD_Variety"]),
)

SPLITS: tuple[str, ...] = ("source_dev", "heldout8")

MINIMAL_VERB_ASYMMETRIC_PAIR = PromptPair(
    _MINIMAL.format("removing"),
    _MINIMAL.format("retaining"),
    drop_keep_refs=True,
)

ALL_PROMPT_PAIRS: dict[str, PromptPair] = {
    **BASELINE_PAIRS,
    "minimal_verb_asymmetric": MINIMAL_VERB_ASYMMETRIC_PAIR,
}

STANDARD_CGF_PAIR: PromptPair = BASELINE_PAIRS["original_asymmetric"]

DEFAULT_P0_ARMS: tuple[str, ...] = (
    "minimal_verb_asymmetric",
    "independent_noise",
    "repair_residual",
    "keep_residual",
    "base_cgf",
)

BASELINE_PAIR_ARMS: tuple[str, ...] = tuple(BASELINE_PAIRS.keys())

FACTORIAL_2X2_ARMS: tuple[str, ...] = (
    "original_asymmetric",
    "original_matched",
    "minimal_verb_matched",
    "minimal_verb_asymmetric",
)

ALL_ARMS: tuple[str, ...] = (
    *DEFAULT_P0_ARMS,
    *BASELINE_PAIR_ARMS,
)

BASE_ARMS: frozenset[str] = frozenset({"base_cgf"})
S15_ARMS: frozenset[str] = frozenset(arm for arm in ALL_ARMS if arm not in BASE_ARMS)
COUPLED_STANDARD_ARMS: frozenset[str] = frozenset(
    {"original_asymmetric", "repair_residual", "keep_residual"}
)

INDEPENDENT_KEEP_SEED_OFFSET = 1_000_000_007
_INDEPENDENT_KEEP_SEED_XOR = 0x5A5A5A5A


def derive_independent_keep_seed(seed: int) -> int:
    """Deterministically derive a distinct non-negative RNG seed for the keep branch."""
    s = int(seed)
    keep_seed = ((s & 0x7FFFFFFF) ^ _INDEPENDENT_KEEP_SEED_XOR) + INDEPENDENT_KEEP_SEED_OFFSET
    if keep_seed == s:
        keep_seed += 1
    return int(keep_seed)


def split_categories(split: str) -> tuple[tuple[str, str], ...]:
    if split == "source_dev":
        return SOURCE_DEV_CATEGORIES
    if split == "heldout8":
        return HELDOUT8_CATEGORIES
    raise ValueError(f"Unsupported split={split!r}; expected one of {SPLITS}")


def parse_arms(arms_arg: str | Sequence[str] | None) -> tuple[str, ...]:
    if arms_arg is None:
        return DEFAULT_P0_ARMS
    if isinstance(arms_arg, str):
        raw_tokens = [tok.strip() for tok in arms_arg.split(",") if tok.strip()]
    else:
        raw_tokens = [str(tok).strip() for tok in arms_arg if str(tok).strip()]
    if not raw_tokens:
        raise ValueError("Expected at least one arm in --arms")

    expanded: list[str] = []
    seen: set[str] = set()
    aliases: dict[str, tuple[str, ...]] = {
        "p0": DEFAULT_P0_ARMS,
        "all": ALL_ARMS,
        "factorial_2x2": FACTORIAL_2X2_ARMS,
        "baseline_pairs": BASELINE_PAIR_ARMS,
    }
    for tok in raw_tokens:
        items = aliases.get(tok, (tok,))
        for arm in items:
            if arm not in ALL_ARMS:
                raise ValueError(f"Unknown arm {arm!r}; valid arms: {list(ALL_ARMS)} or aliases {sorted(aliases)}")
            if arm not in seen:
                seen.add(arm)
                expanded.append(arm)
    return tuple(expanded)


def experiment_config(
    data_root: Path,
    split: str,
    *,
    adapter_dir: Path | None = None,
) -> dict[str, Any]:
    cats = split_categories(split)
    resolved_root = data_root.resolve()
    models_cfg = {
        key: str(resolved_root / path.relative_to(_DATA_ROOT))
        for key, path in (
            ("model", DEFAULT_MODEL_DIR),
            ("repo", DEFAULT_SENSENOVA_REPO),
            ("peft", DEFAULT_PEFT_ADAPTER),
        )
    }
    if adapter_dir is not None:
        models_cfg["peft"] = str(Path(adapter_dir).resolve())
    return {
        "version": 1,
        "script": "eval_p0_cgf_controls",
        "split": split,
        "data_root": str(resolved_root),
        "models": models_cfg,
        "categories": [list(pair) for pair in cats],
        "prompt_pairs": {key: asdict(pair) for key, pair in ALL_PROMPT_PAIRS.items()},
        "reference_seed": SEED,
        "reference_count": K_SHOT,
        "max_normal": NORMAL_LIMIT,
        "max_anomalous": ANOMALY_LIMIT,
        "selection": "shuffle within defect type, then round robin; LOCO 8 logical and 8 structural",
        "noise_seed": "reference_seed * 100000 + index in original category test order",
        "independent_keep_seed_rule": "((seed & 0x7fffffff) ^ 0x5a5a5a5a) + 1000000007",
        "time_grid": list(TIMES),
        "noises_per_time": NUM_NOISE,
        "target_pixels": TARGET_PIXELS,
        "eval_size": EVAL_SIZE,
        "topk_fraction": TOPK_FRAC,
    }


# ---------------------------------------------------------------------------
# Core Per-State Residual & Two-Branch (Coupled vs Independent Noise) Engine
# ---------------------------------------------------------------------------


@dataclass
class PerStateTwoBranchOutput:
    """Outputs of a two-branch CGF evaluation with strictly per-state L2 aggregation."""

    cgf_map: torch.Tensor                  # [1, H, W] = (1/K) sum_k ||x0_rep_k - x0_keep_k||_2
    repair_residual_map: torch.Tensor      # [1, H, W] = (1/K) sum_k ||x0_rep_k - x_q||_2
    keep_residual_map: torch.Tensor        # [1, H, W] = (1/K) sum_k ||x0_keep_k - x_q||_2
    independent_noise: bool
    seed_rep: int
    seed_keep: int
    used_batched: bool = False
    used_2k_batched: bool = False
    x0_cond: torch.Tensor | None = None    # [K, 3, H, W] float32 (only when return_tensors=True)
    x0_null: torch.Tensor | None = None    # [K, 3, H, W] float32 (only when return_tensors=True)
    x_query: torch.Tensor | None = None    # [1, 3, H, W] float32 (only when return_tensors=True)
    eps_rep: torch.Tensor | None = None    # [K, 3, H, W] float32 (only when return_tensors=True)
    eps_keep: torch.Tensor | None = None   # [K, 3, H, W] float32 (only when return_tensors=True)


def per_state_l2_residual(x0_states: torch.Tensor, x_ref: torch.Tensor) -> torch.Tensor:
    """Aggregate per-state L2 discrepancy in exact CGF order: `(1/K) sum_k ||x0_k - x_ref||_2`.

    Strictly avoids averaging `x0_k` prior to computing the L2 norm (which introduces Jensen bias).
    """
    if x0_states.ndim != 4:
        raise ValueError(f"Expected x0_states [K, C, H, W], got {tuple(x0_states.shape)}")
    diff = x0_states.float() - x_ref.float()
    return diff.norm(dim=1).mean(dim=0, keepdim=True)


def _build_prefix_for_pair(
    adapter: Any,
    query_img: Image.Image,
    ref_imgs: Sequence[Image.Image],
    pair: PromptPair,
    *,
    target_pixels: int = TARGET_PIXELS,
) -> dict[str, Any]:
    size_wh = adapter._resolve_size(query_img, target_pixels=target_pixels)
    sig = inspect.signature(adapter._build_pair_prefix)
    kwargs_bp: dict[str, Any] = {}
    if "same_weight_keep" in sig.parameters:
        kwargs_bp["same_weight_keep"] = True
    if "null_drop_refs" in sig.parameters:
        kwargs_bp["null_drop_refs"] = bool(pair.drop_keep_refs)
    if "prompt_keep" in sig.parameters:
        kwargs_bp["prompt_keep"] = pair.keep
    return adapter._build_pair_prefix(query_img, ref_imgs, pair.repair, size_wh, **kwargs_bp)


def _compute_two_branch_sequential(
    adapter: Any,
    img_rep_list: Sequence[torch.Tensor],
    img_keep_list: Sequence[torch.Tensor],
    t_list: Sequence[float],
    noise_scale: float,
    meta: Mapping[str, Any],
    size_wh: tuple[int, int],
    *,
    independent_noise: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequential fallback supporting distinct per-branch noisy states `(img_rep_k, img_keep_k)`."""
    m = adapter.model
    h, w = size_wh[1], size_wh[0]
    token_h, token_w = int(meta["token_h"]), int(meta["token_w"])
    n_tok = token_h * token_w
    ps_full = m.patch_size * int(meta["merge_size"])
    attn_mask = {"full_attention": None}

    if not meta.get("grad_enabled", False):
        _expand_flash_kv_cache(meta["kv_cond"], current_len=n_tok, batch_size=1)
        _expand_flash_kv_cache(meta["kv_null"], current_len=n_tok, batch_size=1)

    x0_cond_list: list[torch.Tensor] = []
    x0_null_list: list[torch.Tensor] = []
    for img_rep, img_keep, t_val in zip(img_rep_list, img_keep_list, t_list):
        t_scalar = torch.tensor(float(t_val), device=adapter.device, dtype=adapter.dtype)
        img_embeds_rep, z_rep, ts_emb_rep = adapter._step_inputs(img_rep, t_scalar, noise_scale, meta)
        if independent_noise:
            img_embeds_keep, z_keep, ts_emb_keep = adapter._step_inputs(img_keep, t_scalar, noise_scale, meta)
        else:
            img_embeds_keep, z_keep, ts_emb_keep = img_embeds_rep, z_rep, ts_emb_rep

        v_cond = m._t2i_predict_v(
            img_embeds_rep,
            meta["idx_img_cond"],
            attn_mask,
            meta["kv_cond"],
            t_scalar,
            z_rep,
            image_token_num=n_tok,
            timestep_embeddings=ts_emb_rep,
            image_size=size_wh,
        )
        v_null = m._t2i_predict_v(
            img_embeds_keep,
            meta["idx_img_null"],
            attn_mask,
            meta["kv_null"],
            t_scalar,
            z_keep,
            image_token_num=n_tok,
            timestep_embeddings=ts_emb_keep,
            image_size=size_wh,
        )
        t_eps = float(m.config.t_eps)
        x0_cond_list.append(m.unpatchify(_reconstruct_x0_fp32(z_rep, v_cond, t_scalar, t_eps), ps_full, h, w))
        x0_null_list.append(m.unpatchify(_reconstruct_x0_fp32(z_keep, v_null, t_scalar, t_eps), ps_full, h, w))

    return torch.cat(x0_cond_list, dim=0), torch.cat(x0_null_list, dim=0)


@torch.no_grad()
def compute_two_branch_controls(
    adapter: Any,
    query_img: Image.Image,
    ref_imgs: Sequence[Image.Image],
    *,
    pair: PromptPair = STANDARD_CGF_PAIR,
    t_grid_sn: tuple[float, ...] = TIMES,
    num_noise: int = NUM_NOISE,
    init_mode: str = "interpolated",
    target_pixels: int = TARGET_PIXELS,
    seed: int = 0,
    independent_noise: bool = False,
    meta: dict[str, Any] | None = None,
    combine_2k: bool = True,
    allow_fallback: bool = True,
    return_tensors: bool = False,
) -> PerStateTwoBranchOutput:
    """Evaluate repair and keep branches under coupled OR truly independent noise, returning
    per-state aggregated CGF, repair residual, and keep residual maps.

    - Same-weight keep is ALWAYS active (`disable_adapter()` is never called).
    - When `independent_noise=False`, `eps_rep == eps_keep` matches `compute_cgf_batched` bit-for-bit.
    - When `independent_noise=True`, the keep branch draws an independent noise stream `eps_keep`
      from `derive_independent_keep_seed(seed)` under the exact same `t_grid_sn` and `num_noise` budget,
      and reconstructs `x0_null` from its own `(z_keep, v_null)`.
    - One-sided residuals use `per_state_l2_residual(x0_*, x_query)` (norm per state first, then mean).
    """
    if len(t_grid_sn) == 0 or num_noise < 1:
        raise ValueError(f"Require non-empty t_grid_sn and num_noise>=1, got {t_grid_sn}, {num_noise}")
    if init_mode not in ("interpolated", "pure_noise"):
        raise ValueError(f"Unsupported init_mode={init_mode!r}; expected 'interpolated' or 'pure_noise'")

    m = adapter.model
    size_wh = (
        tuple(meta["image_size_wh"])
        if meta is not None and "image_size_wh" in meta
        else adapter._resolve_size(query_img, target_pixels=target_pixels)
    )
    if meta is None:
        meta = _build_prefix_for_pair(adapter, query_img, ref_imgs, pair, target_pixels=target_pixels)

    noise_scale = adapter._compute_noise_scale(meta["grid_h"], meta["grid_w"], meta["merge_size"])
    x_query_fp32 = _pil_to_norm_tensor(query_img, size_wh, adapter.device, torch.float32)
    x_src = x_query_fp32.to(dtype=adapter.dtype)
    h, w = size_wh[1], size_wh[0]
    token_h, token_w = int(meta["token_h"]), int(meta["token_w"])
    n_tok = token_h * token_w
    ps_full = m.patch_size * int(meta["merge_size"])

    seed_rep = int(seed)
    seed_keep = derive_independent_keep_seed(seed_rep) if independent_noise else seed_rep

    gen_rep = torch.Generator(adapter.device).manual_seed(seed_rep)
    gen_keep = torch.Generator(adapter.device).manual_seed(seed_keep) if independent_noise else None

    eps_rep_list: list[torch.Tensor] = []
    eps_keep_list: list[torch.Tensor] = []
    img_rep_list: list[torch.Tensor] = []
    img_keep_list: list[torch.Tensor] = []
    t_list: list[float] = []

    for t_val in t_grid_sn:
        tf = float(t_val)
        for _ in range(num_noise):
            eps_rep = noise_scale * torch.randn(
                (1, 3, h, w), device=adapter.device, dtype=adapter.dtype, generator=gen_rep
            )
            img_rep = tf * x_src + (1.0 - tf) * eps_rep if init_mode == "interpolated" else eps_rep
            eps_rep_list.append(eps_rep)
            img_rep_list.append(img_rep)

            if independent_noise:
                assert gen_keep is not None
                eps_keep = noise_scale * torch.randn(
                    (1, 3, h, w), device=adapter.device, dtype=adapter.dtype, generator=gen_keep
                )
                img_keep = tf * x_src + (1.0 - tf) * eps_keep if init_mode == "interpolated" else eps_keep
                eps_keep_list.append(eps_keep)
                img_keep_list.append(img_keep)
            else:
                eps_keep_list.append(eps_rep)
                img_keep_list.append(img_rep)
            t_list.append(tf)

    k = len(img_rep_list)
    used_batched = False
    used_2k_batched = False
    orig_cond_bsz = _get_flash_cache_batch_size(meta.get("kv_cond"))
    orig_null_bsz = _get_flash_cache_batch_size(meta.get("kv_null"))

    try:
        imgs_rep_b = torch.cat(img_rep_list, dim=0)  # [K, 3, H, W]
        t_vec = torch.tensor(t_list, device=adapter.device, dtype=adapter.dtype)  # [K]
        img_embeds_rep, z_rep, ts_emb_rep = _batched_step_inputs(adapter, imgs_rep_b, t_vec, noise_scale, meta)
        if independent_noise:
            imgs_keep_b = torch.cat(img_keep_list, dim=0)
            img_embeds_keep, z_keep, ts_emb_keep = _batched_step_inputs(
                adapter, imgs_keep_b, t_vec, noise_scale, meta
            )
        else:
            img_embeds_keep, z_keep, ts_emb_keep = img_embeds_rep, z_rep, ts_emb_rep

        _expand_flash_kv_cache(meta["kv_cond"], current_len=n_tok, batch_size=k)
        _expand_flash_kv_cache(meta["kv_null"], current_len=n_tok, batch_size=k)

        idx_c = meta["idx_img_cond"]
        idx_n = meta["idx_img_null"]
        idx_c_b = idx_c[:, None].expand(-1, k, -1) if idx_c.ndim == 2 else idx_c
        idx_n_b = idx_n[:, None].expand(-1, k, -1) if idx_n.ndim == 2 else idx_n
        t_arg = t_vec[0] if k == 1 else t_vec.view(k, 1, 1)
        attn_mask = {"full_attention": None}

        v_cond = v_null = None

        # Fast path A: Single 2K batched call with branch-specific noisy inputs
        if combine_2k:
            try:
                pair_cache = _make_pair_batched_cache(meta["kv_cond"], meta["kv_null"])
                idx_2k = torch.cat([idx_c_b, idx_n_b], dim=1)
                t_2k = torch.cat([t_vec, t_vec], dim=0).view(2 * k, 1, 1)
                v_2k = m._t2i_predict_v(
                    torch.cat([img_embeds_rep, img_embeds_keep], dim=0),
                    idx_2k,
                    attn_mask,
                    pair_cache,
                    t_2k,
                    torch.cat([z_rep, z_keep], dim=0),
                    image_token_num=n_tok,
                    timestep_embeddings=torch.cat([ts_emb_rep, ts_emb_keep], dim=0),
                    image_size=size_wh,
                )
                v_cond, v_null = v_2k.chunk(2, dim=0)
                used_2k_batched = True
                used_batched = True
            except Exception:
                v_cond = v_null = None
                if torch.cuda.is_available() and str(adapter.device).startswith("cuda"):
                    torch.cuda.empty_cache()

        # Fast path B: Two K-batched calls
        if v_cond is None or v_null is None:
            v_cond = m._t2i_predict_v(
                img_embeds_rep,
                idx_c_b,
                attn_mask,
                meta["kv_cond"],
                t_arg,
                z_rep,
                image_token_num=n_tok,
                timestep_embeddings=ts_emb_rep,
                image_size=size_wh,
            )
            v_null = m._t2i_predict_v(
                img_embeds_keep,
                idx_n_b,
                attn_mask,
                meta["kv_null"],
                t_arg,
                z_keep,
                image_token_num=n_tok,
                timestep_embeddings=ts_emb_keep,
                image_size=size_wh,
            )
            used_batched = True

        t_k = t_vec.view(k, 1, 1)
        t_eps = float(m.config.t_eps)
        x0_cond = m.unpatchify(_reconstruct_x0_fp32(z_rep, v_cond, t_k, t_eps), ps_full, h, w)
        x0_null = m.unpatchify(_reconstruct_x0_fp32(z_keep, v_null, t_k, t_eps), ps_full, h, w)
    except Exception:
        if not allow_fallback:
            raise
        if torch.cuda.is_available() and str(adapter.device).startswith("cuda"):
            torch.cuda.empty_cache()
        x0_cond, x0_null = _compute_two_branch_sequential(
            adapter,
            img_rep_list,
            img_keep_list,
            t_list,
            noise_scale,
            meta,
            size_wh,
            independent_noise=independent_noise,
        )
    finally:
        if orig_cond_bsz is not None and orig_cond_bsz != k:
            _expand_flash_kv_cache(meta.get("kv_cond"), current_len=n_tok, batch_size=orig_cond_bsz)
        if orig_null_bsz is not None and orig_null_bsz != k:
            _expand_flash_kv_cache(meta.get("kv_null"), current_len=n_tok, batch_size=orig_null_bsz)

    cgf_map = per_state_l2_residual(x0_cond, x0_null)
    repair_residual_map = per_state_l2_residual(x0_cond, x_query_fp32)
    keep_residual_map = per_state_l2_residual(x0_null, x_query_fp32)

    return PerStateTwoBranchOutput(
        cgf_map=cgf_map,
        repair_residual_map=repair_residual_map,
        keep_residual_map=keep_residual_map,
        independent_noise=bool(independent_noise),
        seed_rep=seed_rep,
        seed_keep=seed_keep,
        used_batched=used_batched,
        used_2k_batched=used_2k_batched,
        x0_cond=x0_cond.detach().float() if return_tensors else None,
        x0_null=x0_null.detach().float() if return_tensors else None,
        x_query=x_query_fp32.detach().float() if return_tensors else None,
        eps_rep=torch.cat(eps_rep_list, dim=0).detach().float() if return_tensors else None,
        eps_keep=torch.cat(eps_keep_list, dim=0).detach().float() if return_tensors else None,
    )


# ---------------------------------------------------------------------------
# Model Loaders (Strict Separation: Merged s15 PEFT vs Native Unmerged Base)
# ---------------------------------------------------------------------------


def _assert_native_base_unmerged(adapter: Any) -> None:
    """Verify the adapter holds a native unmerged base model with NO PEFT adapter attached/merged."""
    mode = getattr(adapter, "_p0_adapter_mode", None)
    if mode == "s15_merged_peft":
        raise RuntimeError(
            "Refused to run base_cgf on an s15 merged-PEFT adapter; must load native SenseNova-U1.5-8B-MoT."
        )
    model = getattr(adapter, "model", None)
    lm = getattr(model, "language_model", None) if model is not None else None
    inner = getattr(lm, "model", None) if lm is not None else None
    for obj in (model, lm, inner):
        if obj is None:
            continue
        cls_name = type(obj).__name__
        if "peft" in cls_name.lower():
            raise RuntimeError(f"Expected native base model without PEFT wrapper, got {cls_name}")
        if hasattr(obj, "peft_config") and getattr(obj, "peft_config"):
            raise RuntimeError("Expected native base model without peft_config attached.")
        if getattr(obj, "_merged_peft", False):
            raise RuntimeError("Expected native unmerged base model, but _merged_peft flag is set.")


def load_s15_adapter(
    config: Mapping[str, Any],
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> SenseNovaFixpointAdapter:
    paths = {key: Path(path) for key, path in config["models"].items()}
    adapter = SenseNovaFixpointAdapter(paths["model"], paths["repo"], device=device, dtype=dtype)
    _, load_meta = load_peft_or_s1_checkpoint(
        adapter,
        ckpt_dir=None,
        device=device,
        peft_adapter=paths["peft"],
        merge_peft=True,
    )
    if not load_meta["merged_peft"]:
        raise RuntimeError(f"Expected merged s15 PEFT weights: {load_meta}")
    adapter._p0_adapter_mode = "s15_merged_peft"  # type: ignore[attr-defined]
    return adapter


def load_base_adapter(
    config: Mapping[str, Any],
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> SenseNovaFixpointAdapter:
    """Load native unmerged SenseNova-U1.5-8B-MoT directly with ZERO PEFT adapter loading."""
    paths = {key: Path(path) for key, path in config["models"].items()}
    adapter = SenseNovaFixpointAdapter(paths["model"], paths["repo"], device=device, dtype=dtype)
    adapter._p0_adapter_mode = "native_base_unmerged"  # type: ignore[attr-defined]
    _assert_native_base_unmerged(adapter)
    return adapter


def _release_adapter(adapter: Any) -> None:
    if adapter is None:
        return
    del adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Per-Sample Arm Scoring Helpers
# ---------------------------------------------------------------------------


def score_s15_arms(
    adapter: Any,
    query: Image.Image,
    refs: Sequence[Image.Image],
    seed: int,
    arms: Sequence[str],
) -> dict[str, np.ndarray]:
    """Score requested s15 arms for one query, sharing prefixes & coupled forwards cleanly."""
    requested = tuple(arms)
    invalid = [arm for arm in requested if arm not in S15_ARMS]
    if invalid:
        raise ValueError(f"score_s15_arms received non-s15 arms: {invalid}")

    results: dict[str, np.ndarray] = {}
    need_coupled_std = any(arm in COUPLED_STANDARD_ARMS for arm in requested)
    need_indep = "independent_noise" in requested

    shared_std_meta: dict[str, Any] | None = None
    if need_coupled_std or need_indep:
        shared_std_meta = _build_prefix_for_pair(
            adapter, query, refs, STANDARD_CGF_PAIR, target_pixels=TARGET_PIXELS
        )

    if need_coupled_std:
        out_coupled = compute_two_branch_controls(
            adapter,
            query,
            refs,
            pair=STANDARD_CGF_PAIR,
            t_grid_sn=TIMES,
            num_noise=NUM_NOISE,
            init_mode="interpolated",
            target_pixels=TARGET_PIXELS,
            seed=seed,
            independent_noise=False,
            meta=shared_std_meta,
        )
        if "original_asymmetric" in requested:
            results["original_asymmetric"] = _upsample_2d(out_coupled.cgf_map, EVAL_SIZE).astype(
                np.float32, copy=False
            )
        if "repair_residual" in requested:
            results["repair_residual"] = _upsample_2d(out_coupled.repair_residual_map, EVAL_SIZE).astype(
                np.float32, copy=False
            )
        if "keep_residual" in requested:
            results["keep_residual"] = _upsample_2d(out_coupled.keep_residual_map, EVAL_SIZE).astype(
                np.float32, copy=False
            )

    if need_indep:
        out_indep = compute_two_branch_controls(
            adapter,
            query,
            refs,
            pair=STANDARD_CGF_PAIR,
            t_grid_sn=TIMES,
            num_noise=NUM_NOISE,
            init_mode="interpolated",
            target_pixels=TARGET_PIXELS,
            seed=seed,
            independent_noise=True,
            meta=shared_std_meta,
        )
        results["independent_noise"] = _upsample_2d(out_indep.cgf_map, EVAL_SIZE).astype(
            np.float32, copy=False
        )

    for arm in requested:
        if arm in results:
            continue
        pair = ALL_PROMPT_PAIRS[arm]
        out = compute_cgf_batched(
            adapter,
            query_img=query,
            ref_imgs=refs,
            prompt_norm=pair.repair,
            prompt_keep=pair.keep,
            same_weight_keep=True,
            disable_adapter_for_null=False,
            null_drop_refs=pair.drop_keep_refs,
            t_grid_sn=TIMES,
            num_noise=NUM_NOISE,
            init_mode="interpolated",
            target_pixels=TARGET_PIXELS,
            seed=seed,
            topk_frac=TOPK_FRAC,
        )
        results[arm] = _upsample_2d(out.anomaly_map, EVAL_SIZE).astype(np.float32, copy=False)

    return results


def score_base_cgf(
    base_adapter: Any,
    query: Image.Image,
    refs: Sequence[Image.Image],
    seed: int,
) -> np.ndarray:
    """Score native unmerged base SenseNova-U1.5-8B-MoT CGF under standard CGF protocol."""
    _assert_native_base_unmerged(base_adapter)
    out = compute_cgf_batched(
        base_adapter,
        query_img=query,
        ref_imgs=refs,
        prompt_norm=STANDARD_CGF_PAIR.repair,
        prompt_keep=STANDARD_CGF_PAIR.keep,
        same_weight_keep=True,
        disable_adapter_for_null=False,
        null_drop_refs=STANDARD_CGF_PAIR.drop_keep_refs,
        t_grid_sn=TIMES,
        num_noise=NUM_NOISE,
        init_mode="interpolated",
        target_pixels=TARGET_PIXELS,
        seed=seed,
        topk_frac=TOPK_FRAC,
    )
    return _upsample_2d(out.anomaly_map, EVAL_SIZE).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Dataset Loaders (`source_dev` Real-IAD / Real-IAD_Variety & `heldout8`)
# ---------------------------------------------------------------------------


def load_source_dev_samples(data_root: Path, dataset: str, category: str) -> tuple[Path, list[ZipSample]]:
    """Load strictly unseen `V3_SOURCE_DEV_CATEGORIES` samples from Real-IAD or Real-IAD_Variety zips."""
    if not is_v3_source_dev_category(category):
        raise PermissionError(
            f"Category {category!r} is NOT in V3_SOURCE_DEV_CATEGORIES; refused for source_dev split."
        )

    if dataset == "real_iad":
        source_name = "Real-IAD"
        ds_root = data_root / "datasets" / "Real-IAD"
        raw_dir = ds_root / "realiad_1024"
        zip_dir = raw_dir if raw_dir.is_dir() else ds_root
        jsons_zip = ds_root / "realiad_jsons.zip"
    elif dataset == "real_iad_variety":
        source_name = "Real-IAD_Variety"
        ds_root = data_root / "datasets" / "Real-IAD_Variety"
        raw_dir = ds_root / "realiadvariety_raw"
        zip_dir = raw_dir if raw_dir.is_dir() else ds_root
        jsons_zip = ds_root / "realiadvariety_jsons.zip"
    else:
        raise ValueError(f"Unsupported source_dev dataset={dataset!r}")

    zpath = zip_dir / f"{category}.zip"
    if not zpath.is_file():
        raise FileNotFoundError(f"Missing source_dev category zip: {zpath}")
    if not jsons_zip.is_file():
        raise FileNotFoundError(f"Missing source_dev jsons zip: {jsons_zip}")

    with zipfile.ZipFile(jsons_zip, "r") as jzf:
        json_map = {
            Path(name).stem: name
            for name in jzf.namelist()
            if name.endswith(".json") and not name.endswith("/")
        }
        if category not in json_map:
            raise FileNotFoundError(f"Missing {category}.json inside {jsons_zip}")
        meta = json.loads(jzf.read(json_map[category]))

    with zipfile.ZipFile(zpath, "r") as czf:
        members = set(czf.namelist())

    rows: list[ZipSample] = []
    for split_key in ("train", "test"):
        for rec in meta.get(split_key, []):
            raw_img = str(rec.get("image_path", ""))
            img_rel = raw_img if raw_img in members else f"{category}/{raw_img}"
            if img_rel not in members:
                continue
            raw_msk = rec.get("mask_path")
            mask_rel: str | None = None
            if raw_msk:
                cand = str(raw_msk)
                mask_rel = cand if cand in members else (f"{category}/{cand}" if f"{category}/{cand}" in members else None)
            anom_cls = str(rec.get("anomaly_class", "OK"))
            is_true_ok = (
                (anom_cls == "OK")
                and (img_rel.startswith("OK/") or "/OK/" in img_rel)
                and (mask_rel is None)
            )
            is_anom = (anom_cls != "OK") and (mask_rel is not None)
            if not (is_true_ok or is_anom):
                # Skip unmasked views of NG physical parts so normal/ref pools stay 100% clean.
                continue

            assert_source_only_record(
                {
                    "id": f"{dataset}::{category}::{img_rel}",
                    "source": source_name,
                    "category": category,
                    "image_member": img_rel,
                    "mask_member": mask_rel,
                },
                context=f"source_dev:{dataset}/{category}",
            )
            rows.append(
                ZipSample(
                    dataset=dataset,
                    category=category,
                    split=split_key,
                    zip_path=str(zpath),
                    image_member=img_rel,
                    label=1 if is_anom else 0,
                    mask_members=(mask_rel,) if (is_anom and mask_rel is not None) else (),
                    defect="good" if is_true_ok else anom_cls,
                )
            )

    return zpath, rows


def load_category_samples(
    data_root: Path, split: str, dataset: str, category: str
) -> tuple[Path, list[ZipSample]]:
    if split == "heldout8":
        archive = data_root / "datasets" / "MMAD" / HELD_OUT_ZIPS[dataset]
        return archive, load_heldout_zip(archive, dataset, [category])
    if split == "source_dev":
        return load_source_dev_samples(data_root, dataset, category)
    raise ValueError(f"Unsupported split={split!r}")


# ---------------------------------------------------------------------------
# Resumable Per-Rank Execution (8-GPU Parallel, Preemption-Safe, Two-Phase)
# ---------------------------------------------------------------------------


def _arm_dir(folder: Path, arm: str) -> Path:
    return folder / "arms" / arm


def _arm_metrics_path(folder: Path, arm: str) -> Path:
    return _arm_dir(folder, arm) / "metrics.json"


def _arm_map_path(folder: Path, arm: str, idx: int) -> Path:
    return _arm_dir(folder, arm) / f"{idx:05d}.npy"


def _build_plan_payload(
    dataset: str,
    category: str,
    archive: Path,
    refs: Sequence[ZipSample],
    selected: Sequence[tuple[int, ZipSample]],
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "category": category,
        "archive": str(archive),
        "references": [row.image_member for row in refs],
        "queries": [
            {
                "noise_seed": SEED * 100000 + idx,
                "image_member": row.image_member,
                "label": row.label,
                "defect": row.defect,
                "mask_members": list(row.mask_members),
            }
            for idx, row in selected
        ],
    }


def _finalize_arm_metrics(
    folder: Path,
    dataset: str,
    category: str,
    arm: str,
    selected: Sequence[tuple[int, ZipSample]],
    labels: np.ndarray,
    masks: np.ndarray,
) -> None:
    maps_list: list[np.ndarray] = []
    for idx, _ in selected:
        mpath = _arm_map_path(folder, arm, idx)
        arr = np.load(mpath, allow_pickle=False)
        if arr.shape != (EVAL_SIZE, EVAL_SIZE) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid anomaly map for arm={arm!r}: {mpath}")
        maps_list.append(arr.astype(np.float32, copy=False))
    arm_maps = np.stack(maps_list, axis=0)
    _atomic_write_json(
        _arm_metrics_path(folder, arm),
        {
            "dataset": dataset,
            "category": category,
            "arm": arm,
            "metrics": category_metrics(labels, masks, arm_maps),
        },
    )


def _prepare_category_state(
    store: ZipImageStore,
    data_root: Path,
    split: str,
    output_dir: Path,
    dataset: str,
    category: str,
    requested_arms: Sequence[str],
    stack: ExitStack,
) -> dict[str, Any] | None:
    folder = output_dir / f"{dataset}--{category}"
    folder.mkdir(parents=True, exist_ok=True)
    lock_file = stack.enter_context((folder / "run.lock").open("a"))
    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)

    pending_arms = [arm for arm in requested_arms if not _arm_metrics_path(folder, arm).is_file()]
    if not pending_arms:
        return None

    archive, rows = load_category_samples(data_root, split, dataset, category)
    refs, selected = build_plan(rows, dataset, category)
    plan = _build_plan_payload(dataset, category, archive, refs, selected)
    verify_or_write(folder / "plan.json", plan)

    labels = np.asarray([row.label for _, row in selected], dtype=np.uint8)
    masks_list: list[np.ndarray] = []
    for _, row in selected:
        mask, _ = store.read_mask_and_width(row.zip_path, row.mask_members, EVAL_SIZE)
        if row.label and (not mask.any() or mask.all()):
            raise ValueError(f"Expected foreground and background in anomaly mask: {row.image_member}")
        masks_list.append(mask)
    masks = np.stack(masks_list, axis=0)

    return {
        "dataset": dataset,
        "category": category,
        "folder": folder,
        "refs": refs,
        "selected": selected,
        "labels": labels,
        "masks": masks,
        "pending_arms": pending_arms,
    }


def _guard_distinct_dirs(output_dir: Path, baseline_pair_dir: Path | None) -> None:
    if baseline_pair_dir is not None and output_dir.resolve() == baseline_pair_dir.resolve():
        raise ValueError(
            f"--output-dir ({output_dir}) must be distinct from --baseline-pair-dir ({baseline_pair_dir}) "
            "to prevent overwriting existing 4-arm caches."
        )


def run_rank(
    output_dir: Path,
    config: dict[str, Any],
    rank: int,
    world_size: int,
    *,
    arms: Sequence[str] = DEFAULT_P0_ARMS,
    baseline_pair_dir: Path | None = None,
) -> None:
    _guard_distinct_dirs(output_dir, baseline_pair_dir)
    requested_arms = parse_arms(arms)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        verify_or_write(output_dir / "config.json", config)

    split = str(config["split"])
    data_root = Path(config["data_root"])
    categories = [tuple(pair) for pair in config["categories"]]
    rank_categories = categories[rank::world_size]

    s15_requested = tuple(arm for arm in requested_arms if arm in S15_ARMS)
    base_requested = "base_cgf" in requested_arms

    with ZipImageStore() as store, ExitStack() as stack:
        states: list[dict[str, Any]] = []
        for dataset, category in rank_categories:
            st = _prepare_category_state(
                store, data_root, split, output_dir, dataset, category, requested_arms, stack
            )
            if st is not None:
                states.append(st)

        if not states:
            return

        # Phase 1: s15 merged-PEFT arms (load s15 adapter at most once per rank, then free VRAM)
        if s15_requested:
            s15_adapter = None
            try:
                for st in states:
                    pending_s15 = [arm for arm in st["pending_arms"] if arm in S15_ARMS]
                    if not pending_s15:
                        continue
                    folder: Path = st["folder"]
                    for arm in pending_s15:
                        _arm_dir(folder, arm).mkdir(parents=True, exist_ok=True)

                    ref_imgs: list[Image.Image] | None = None
                    selected = st["selected"]
                    for count, (idx, row) in enumerate(selected, 1):
                        missing_here = [arm for arm in pending_s15 if not _arm_map_path(folder, arm, idx).is_file()]
                        if not missing_here:
                            continue
                        if s15_adapter is None:
                            s15_adapter = load_s15_adapter(config)
                        if ref_imgs is None:
                            ref_imgs = [store.read_pil(ref.zip_path, ref.image_member, cache=True) for ref in st["refs"]]
                        image = store.read_pil(row.zip_path, row.image_member, cache=True)
                        arm_maps = score_s15_arms(s15_adapter, image, ref_imgs, SEED * 100000 + idx, missing_here)
                        for arm, amap in arm_maps.items():
                            if amap.shape != (EVAL_SIZE, EVAL_SIZE) or not np.isfinite(amap).all():
                                raise ValueError(f"Invalid anomaly map produced for arm={arm!r}, idx={idx}")
                            save_maps(_arm_map_path(folder, arm, idx), amap)
                        print(
                            f"[rank {rank}] [s15] {st['dataset']}/{st['category']} {count}/{len(selected)} "
                            f"arms={','.join(missing_here)}",
                            flush=True,
                        )

                    for arm in pending_s15:
                        _finalize_arm_metrics(
                            folder, st["dataset"], st["category"], arm, selected, st["labels"], st["masks"]
                        )
                    print(
                        f"[rank {rank}] [s15] completed {st['dataset']}/{st['category']} ({','.join(pending_s15)})",
                        flush=True,
                    )
            finally:
                _release_adapter(s15_adapter)
                s15_adapter = None

        # Phase 2: Native unmerged Base model CGF control (`base_cgf`, ZERO PEFT!)
        if base_requested:
            base_adapter = None
            try:
                for st in states:
                    if "base_cgf" not in st["pending_arms"]:
                        continue
                    folder = st["folder"]
                    _arm_dir(folder, "base_cgf").mkdir(parents=True, exist_ok=True)
                    ref_imgs = None
                    selected = st["selected"]
                    for count, (idx, row) in enumerate(selected, 1):
                        mpath = _arm_map_path(folder, "base_cgf", idx)
                        if mpath.is_file():
                            continue
                        if base_adapter is None:
                            base_adapter = load_base_adapter(config)
                        if ref_imgs is None:
                            ref_imgs = [store.read_pil(ref.zip_path, ref.image_member, cache=True) for ref in st["refs"]]
                        image = store.read_pil(row.zip_path, row.image_member, cache=True)
                        amap = score_base_cgf(base_adapter, image, ref_imgs, SEED * 100000 + idx)
                        if amap.shape != (EVAL_SIZE, EVAL_SIZE) or not np.isfinite(amap).all():
                            raise ValueError(f"Invalid base_cgf anomaly map produced for idx={idx}")
                        save_maps(mpath, amap)
                        print(
                            f"[rank {rank}] [base] {st['dataset']}/{st['category']} {count}/{len(selected)}",
                            flush=True,
                        )

                    _finalize_arm_metrics(
                        folder, st["dataset"], st["category"], "base_cgf", selected, st["labels"], st["masks"]
                    )
                    print(f"[rank {rank}] [base] completed {st['dataset']}/{st['category']}", flush=True)
            finally:
                _release_adapter(base_adapter)
                base_adapter = None


# ---------------------------------------------------------------------------
# Aggregation & 2x2 Factorial DiD Analysis (Read-Only Baseline Merge)
# ---------------------------------------------------------------------------


_PROTOCOL_PARITY_KEYS: tuple[str, ...] = (
    "reference_seed",
    "reference_count",
    "max_normal",
    "max_anomalous",
    "time_grid",
    "noises_per_time",
    "target_pixels",
    "eval_size",
    "topk_fraction",
)


def _verify_baseline_alignment(
    output_dir: Path,
    baseline_pair_dir: Path,
    our_config: Mapping[str, Any],
    dataset: str,
    category: str,
) -> None:
    base_cfg_path = baseline_pair_dir / "config.json"
    if base_cfg_path.is_file():
        base_cfg = read_json(base_cfg_path)
        for key in _PROTOCOL_PARITY_KEYS:
            if key in base_cfg and base_cfg[key] != our_config.get(key):
                raise ValueError(
                    f"Config mismatch on {key!r} between output_dir ({our_config.get(key)!r}) "
                    f"and baseline_pair_dir ({base_cfg[key]!r})"
                )

    our_plan_path = output_dir / f"{dataset}--{category}" / "plan.json"
    base_plan_path = baseline_pair_dir / f"{dataset}--{category}" / "plan.json"
    if not our_plan_path.is_file():
        raise FileNotFoundError(f"Missing plan.json in output_dir: {our_plan_path}")
    if not base_plan_path.is_file():
        raise FileNotFoundError(f"Missing plan.json in baseline_pair_dir: {base_plan_path}")

    our_plan = read_json(our_plan_path)
    base_plan = read_json(base_plan_path)
    for field in ("dataset", "category", "references", "queries"):
        if our_plan.get(field) != base_plan.get(field):
            raise ValueError(
                f"Plan/sample_id mismatch on field {field!r} for {dataset}/{category}: "
                f"{our_plan_path} vs {base_plan_path}"
            )


def _build_contrast_block(
    per_category_delta: dict[str, dict[str, float]],
    groups: Mapping[str, Mapping[str, Any]],
    *,
    formula: str,
) -> dict[str, Any]:
    return {
        "formula": formula,
        "per_category": per_category_delta,
        "macro": {
            group: _macro_average({name: per_category_delta[name] for name in members})
            for group, members in groups.items()
        },
    }


def _discover_available_arms(output_dir: Path, categories: Sequence[Sequence[str]]) -> tuple[str, ...]:
    discovered: set[str] = set()
    for dataset, category in categories:
        arms_root = output_dir / f"{dataset}--{category}" / "arms"
        if arms_root.is_dir():
            for child in sorted(arms_root.iterdir()):
                if child.is_dir() and (child / "metrics.json").is_file() and child.name in ALL_ARMS:
                    discovered.add(child.name)
    ordered = tuple(arm for arm in ALL_ARMS if arm in discovered)
    if not ordered:
        raise FileNotFoundError(f"No completed arm metrics found under {output_dir}")
    return ordered


def aggregate(
    output_dir: Path,
    *,
    arms: Sequence[str] | None = None,
    baseline_pair_dir: Path | None = None,
) -> dict[str, Any]:
    _guard_distinct_dirs(output_dir, baseline_pair_dir)
    config = read_json(output_dir / "config.json")
    categories = [tuple(pair) for pair in config["categories"]]
    requested_arms = parse_arms(arms) if arms is not None else _discover_available_arms(output_dir, categories)

    # 1. Load completed arms from output_dir (fail loudly if any requested arm is missing)
    missing: list[str] = []
    records: dict[str, dict[str, dict[str, float]]] = {}
    arm_sources: dict[str, str] = {}

    for dataset, category in categories:
        folder = output_dir / f"{dataset}--{category}"
        cat_key = f"{dataset}/{category}"
        records[cat_key] = {}
        for arm in requested_arms:
            mpath = _arm_metrics_path(folder, arm)
            if not mpath.is_file():
                missing.append(str(mpath))
                continue
            row = read_json(mpath)
            if (row.get("dataset"), row.get("category"), row.get("arm")) != (dataset, category, arm):
                raise ValueError(f"Unexpected arm metrics metadata in {mpath}")
            records[cat_key][arm] = row["metrics"]
            arm_sources[arm] = "output_dir"

    if missing:
        raise FileNotFoundError("Missing category arm results:\n" + "\n".join(missing))

    # 2. Optionally merge read-only 4-arm baseline results with strict plan/sample_id alignment check
    if baseline_pair_dir is not None:
        base_missing: list[str] = []
        for dataset, category in categories:
            _verify_baseline_alignment(output_dir, baseline_pair_dir, config, dataset, category)
            bm_path = baseline_pair_dir / f"{dataset}--{category}" / "metrics.json"
            if not bm_path.is_file():
                base_missing.append(str(bm_path))
                continue
            brow = read_json(bm_path)
            if (brow.get("dataset"), brow.get("category")) != (dataset, category):
                raise ValueError(f"Unexpected baseline metrics metadata in {bm_path}")
            cat_key = f"{dataset}/{category}"
            for b_arm, b_metrics in brow["metrics"].items():
                if b_arm not in records[cat_key]:
                    records[cat_key][b_arm] = b_metrics
                    arm_sources.setdefault(b_arm, "baseline_pair_dir")
        if base_missing:
            raise FileNotFoundError("Missing baseline pair metrics:\n" + "\n".join(base_missing))

    all_present_arms = tuple(
        arm for arm in ALL_ARMS if all(arm in row for row in records.values())
    )

    groups: dict[str, dict[str, dict[str, dict[str, float]]]] = {"all": records}
    for dataset, _ in categories:
        groups[dataset] = {name: row for name, row in records.items() if name.split("/")[0] == dataset}

    macro = {
        group: {
            arm: _macro_average({name: row[arm] for name, row in members.items()})
            for arm in all_present_arms
        }
        for group, members in groups.items()
    }

    # 3. Full 2x2 factorial analysis whenever all 4 cells are present
    factorial_2x2: dict[str, Any] | None = None
    if all(cell in all_present_arms for cell in FACTORIAL_2X2_ARMS):
        def _diff_two(a: str, b: str) -> dict[str, dict[str, float]]:
            return {
                name: {metric: row[a][metric] - row[b][metric] for metric in row[a]}
                for name, row in records.items()
            }

        did_per_cat = {
            name: {
                metric: (
                    (row["minimal_verb_asymmetric"][metric] - row["minimal_verb_matched"][metric])
                    - (row["original_asymmetric"][metric] - row["original_matched"][metric])
                )
                for metric in row["minimal_verb_asymmetric"]
            }
            for name, row in records.items()
        }
        factorial_2x2 = {
            "cells": list(FACTORIAL_2X2_ARMS),
            "baseline_pair_dir": str(baseline_pair_dir.resolve()) if baseline_pair_dir is not None else None,
            "contrasts": {
                "minimal_asym_minus_orig_asym": _build_contrast_block(
                    _diff_two("minimal_verb_asymmetric", "original_asymmetric"),
                    groups,
                    formula="minimal_verb_asymmetric - original_asymmetric",
                ),
                "minimal_asym_minus_minimal_matched": _build_contrast_block(
                    _diff_two("minimal_verb_asymmetric", "minimal_verb_matched"),
                    groups,
                    formula="minimal_verb_asymmetric - minimal_verb_matched",
                ),
                "did_interaction": _build_contrast_block(
                    did_per_cat,
                    groups,
                    formula="(minimal_verb_asymmetric - minimal_verb_matched) - (original_asymmetric - original_matched)",
                ),
                "orig_asym_minus_orig_matched": _build_contrast_block(
                    _diff_two("original_asymmetric", "original_matched"),
                    groups,
                    formula="original_asymmetric - original_matched",
                ),
                "minimal_matched_minus_orig_matched": _build_contrast_block(
                    _diff_two("minimal_verb_matched", "original_matched"),
                    groups,
                    formula="minimal_verb_matched - original_matched",
                ),
            },
        }

    # 4. Paired contrasts against standard coupled CGF (`original_asymmetric`) and residual pair
    paired_deltas: dict[str, Any] = {}
    if "original_asymmetric" in all_present_arms:
        for arm in all_present_arms:
            if arm == "original_asymmetric":
                continue
            per_cat = {
                name: {
                    metric: row[arm][metric] - row["original_asymmetric"][metric]
                    for metric in row[arm]
                }
                for name, row in records.items()
            }
            paired_deltas[f"{arm}_minus_original_asymmetric"] = _build_contrast_block(
                per_cat,
                groups,
                formula=f"{arm} - original_asymmetric",
            )
    if "repair_residual" in all_present_arms and "keep_residual" in all_present_arms:
        per_cat = {
            name: {
                metric: row["repair_residual"][metric] - row["keep_residual"][metric]
                for metric in row["repair_residual"]
            }
            for name, row in records.items()
        }
        paired_deltas["repair_residual_minus_keep_residual"] = _build_contrast_block(
            per_cat,
            groups,
            formula="repair_residual - keep_residual",
        )

    result = {
        "config": config,
        "arms": list(all_present_arms),
        "arm_sources": arm_sources,
        "baseline_pair_dir": str(baseline_pair_dir.resolve()) if baseline_pair_dir is not None else None,
        "per_category": records,
        "macro": macro,
        "factorial_2x2": factorial_2x2,
        "paired_deltas": paired_deltas,
    }
    _atomic_write_json(output_dir / "summary.json", result)
    return result


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, default="source_dev")
    parser.add_argument(
        "--arms",
        type=str,
        default=None,
        help=(
            "Comma-separated arms to run or aggregate. Defaults to P0 arms "
            f"({','.join(DEFAULT_P0_ARMS)}) when running, or auto-discovered arms when aggregating. "
            "Aliases: p0, all, factorial_2x2, baseline_pairs."
        ),
    )
    parser.add_argument(
        "--baseline-pair-dir",
        type=Path,
        default=None,
        help="Optional read-only 4-arm eval_pair_symmetry output directory for 2x2 DiD aggregation.",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=None,
        help="Optional override PEFT adapter directory (defaults to Stage-1 s300).",
    )
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--allow-heldout-final", action="store_true")
    parser.add_argument("--aggregate", action="store_true", help="Merge all completed category results on CPU.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.aggregate:
        arms = parse_arms(args.arms) if args.arms is not None else None
        result = aggregate(
            args.output_dir,
            arms=arms,
            baseline_pair_dir=args.baseline_pair_dir,
        )
        print(json.dumps({"macro": result["macro"], "factorial_2x2_macro": (result["factorial_2x2"] or {}).get("contrasts", {})}, indent=2))
        return 0

    if not 0 <= args.rank < args.world_size:
        parser.error("expected 0 <= --rank < --world-size")

    if args.split == "heldout8":
        assert_heldout_final_allowed(args.allow_heldout_final)

    arms = parse_arms(args.arms)
    run_rank(
        args.output_dir,
        experiment_config(args.data_root, args.split, adapter_dir=args.adapter_dir),
        args.rank,
        args.world_size,
        arms=arms,
        baseline_pair_dir=args.baseline_pair_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
