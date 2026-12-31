"""Fast batched FIXPOINT / UniFlow Counterfactual Guidance Field (CGF) inference,
stabilized top-q% image scoring, cosine direction anchoring, and step-Pareto benchmarking.

Designed for SenseNova-U1.5-8B-MoT pixel-space rectified flow:
- `topk_image_score`: top-q% mean energy image score (eliminates noisy single-pixel max spikes).
- `cosine_direction_anchor`: preserves pretrained causal repair direction (+D) on defect interior
  M=1 while allowing amplitude sharpening (`mean_{M=1}[1 - cos(d_adapted, d_pretrained.detach())]`).
- `compute_cgf_batched`:
  * Batches all `K = len(t_grid_sn) * num_noise` noisy states into batched `_t2i_predict_v` calls
    reusing expanded prefix KV caches cleanly, with exact sequential fallback over identical
    pre-sampled noise realizations if batching fails.
  * Supports `same_weight_keep=True` + `null_drop_refs=True`: NEVER calls `disable_adapter()`;
    evaluates condition `[refs, query] + c_rep` vs keep `[query] + c_keep` under the exact same
    weights and supports fusing both branches into a single `2K` batched `_t2i_predict_v` call!
  * Returns `FastCGFOutput(CGFOutput)` including cross-noise directional coherence
    `dir_coherence = ||E[D]|| / (E[||D||] + eps)` and optional `_mot_gen` hidden state diff
    `delta_h_gen` (`[H_t, W_t, D]`) for `MoT-Bridge`.
- `eval_step_pareto`: benchmarks 1-step vs 2-step vs 6-step CGF latency and accuracy Pareto frontier.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
import inspect
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from iadu.eval.seg_metrics import category_metrics
from iadu.fixpoint.cgf import CGFOutput
from iadu.fixpoint.sensenova_adapter import DEFAULT_PROMPT_KEEP, _pil_to_norm_tensor


DEFAULT_PROMPT_NORM = (
    "Remove any industrial surface defect on the last image and restore it to normal "
    "condition matching the reference images, preserving everything else identically."
)

DEFAULT_PARETO_CONFIGS: dict[str, tuple[tuple[float, ...], int]] = {
    "1step": ((0.45,), 1),
    "2step": ((0.30, 0.60), 1),
    "3step": ((0.25, 0.45, 0.65), 1),
    "6step": ((0.25, 0.45, 0.65), 2),
}


@dataclass
class FastCGFOutput(CGFOutput):
    """Backward-compatible `CGFOutput` extension carrying `dir_coherence` and optional `delta_h_gen`."""

    dir_coherence: torch.Tensor | None = None    # [B, H, W] = ||E[D]|| / (E[||D||] + eps) in [0, 1]
    delta_h_gen: torch.Tensor | None = None      # [H_t, W_t, D] mean (h_gen_cond - h_gen_keep)


def topk_image_score(
    anomaly_map: torch.Tensor | np.ndarray,
    frac: float = 0.005,
    min_k: int = 1,
) -> torch.Tensor | np.ndarray | float:
    """Compute stabilized image-level anomaly score as the mean of the top-q% pixels.

    Replaces brittle single-pixel `max` with top-`frac` mean energy so isolated texture
    outliers on normal images do not inflate false positives while tiny defects remain salient.

    Supported input shapes:
      - `[H, W]` -> scalar `torch.Tensor` (0-D) or Python `float` (for NumPy input)
      - `[B, H, W]` or `[B, 1, H, W]` -> `[B]` tensor or `[B]` float32 ndarray
    """
    if not (0.0 < float(frac) <= 1.0):
        raise ValueError(f"frac must be in (0, 1], got {frac}")
    if int(min_k) < 1:
        raise ValueError(f"min_k must be >= 1, got {min_k}")

    if isinstance(anomaly_map, torch.Tensor):
        orig_ndim = anomaly_map.ndim
        if orig_ndim == 2:
            t = anomaly_map.unsqueeze(0)
        elif orig_ndim == 3:
            t = anomaly_map
        elif orig_ndim == 4 and anomaly_map.shape[1] == 1:
            t = anomaly_map[:, 0]
        else:
            raise ValueError(
                f"Expected anomaly_map with shape [H,W], [B,H,W], or [B,1,H,W], got {tuple(anomaly_map.shape)}"
            )
        bsz = t.shape[0]
        flat = t.float().reshape(bsz, -1)
        n_pix = flat.shape[1]
        if n_pix == 0:
            raise ValueError("anomaly_map has zero pixels")
        k = max(int(min_k), min(n_pix, int(math.ceil(n_pix * float(frac)))))
        scores = flat.topk(k, dim=1).values.mean(dim=1)
        return scores[0] if orig_ndim == 2 else scores

    arr = np.asarray(anomaly_map, dtype=np.float32)
    orig_ndim = arr.ndim
    if orig_ndim == 2:
        arr = arr[None, :, :]
    elif orig_ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0, :, :]
    elif orig_ndim != 3:
        raise ValueError(
            f"Expected anomaly_map with shape [H,W], [B,H,W], or [B,1,H,W], got {arr.shape}"
        )
    bsz = arr.shape[0]
    flat = arr.reshape(bsz, -1)
    n_pix = flat.shape[1]
    if n_pix == 0:
        raise ValueError("anomaly_map has zero pixels")
    k = max(int(min_k), min(n_pix, int(math.ceil(n_pix * float(frac)))))
    if k == n_pix:
        scores = flat.mean(axis=1).astype(np.float32)
    else:
        part = np.partition(flat, n_pix - k, axis=1)[:, -k:]
        scores = part.mean(axis=1).astype(np.float32)
    return float(scores[0]) if orig_ndim == 2 else scores


def cosine_direction_anchor(
    d_adapted: torch.Tensor,
    d_pretrained: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Cosine direction anchor on defect interior M=1:

        L_dir = mean_{M=1}[ 1 - cos(d_adapted, d_pretrained.detach()) ]

    Preserves the causal repair direction (+D) learned by the pretrained generator on anomalous
    pixels while remaining invariant to positive amplitude sharpening (`c * d_pretrained` for c > 0
    achieves L_dir = 0). Returns a differentiable zero scalar when `mask` has no active pixels or
    when `d_pretrained` has negligible norm on `M=1`.
    """
    if d_adapted.ndim == 3:
        d_a = d_adapted.unsqueeze(0).float()
    elif d_adapted.ndim == 4:
        d_a = d_adapted.float()
    else:
        raise ValueError(f"Expected d_adapted [B,C,H,W] or [C,H,W], got {tuple(d_adapted.shape)}")

    if d_pretrained.ndim == 3:
        d_p = d_pretrained.detach().unsqueeze(0).float()
    elif d_pretrained.ndim == 4:
        d_p = d_pretrained.detach().float()
    else:
        raise ValueError(f"Expected d_pretrained [B,C,H,W] or [C,H,W], got {tuple(d_pretrained.shape)}")

    if d_a.shape != d_p.shape:
        raise ValueError(f"Shape mismatch: d_adapted={tuple(d_a.shape)} vs d_pretrained={tuple(d_p.shape)}")

    bsz, _, h, w = d_a.shape
    m = mask.to(device=d_a.device, dtype=torch.float32)
    if m.ndim == 2:
        m = m[None, None]
    elif m.ndim == 3:
        m = m[:, None]
    elif m.ndim != 4:
        raise ValueError(f"Expected mask [H,W], [B,H,W], or [B,1,H,W], got {tuple(mask.shape)}")

    if m.shape[0] == 1 and bsz > 1:
        m = m.expand(bsz, -1, -1, -1)
    if m.shape[-2:] != (h, w):
        m = F.interpolate(m, size=(h, w), mode="nearest")
    m_bool = m[:, 0] > 0.5  # [B, H, W]

    eps_sq = float(eps) * float(eps)
    norm_p_raw = d_p.pow(2).sum(dim=1).sqrt()  # [B, H, W]
    valid = m_bool & (norm_p_raw > float(eps))
    if not valid.any():
        # Preserve autograd graph cleanly without producing NaNs
        return d_a.sum() * 0.0

    # Add eps^2 inside sqrt for d_a so backward is finite even if d_a == 0 exactly
    norm_a = d_a.pow(2).sum(dim=1).add(eps_sq).sqrt()
    norm_p = norm_p_raw.clamp_min(float(eps))
    dot = (d_a * d_p).sum(dim=1)
    cos = (dot / (norm_a * norm_p)).clamp(-1.0, 1.0)
    return (1.0 - cos[valid]).mean()


def _get_flash_cache_batch_size(past_key_values: Any) -> int | None:
    if past_key_values is None or not hasattr(past_key_values, "layers"):
        return None
    for layer in past_key_values.layers:
        fk = getattr(layer, "flash_k_cache", None)
        if fk is not None:
            return int(fk.shape[0])
    return None


def _expand_flash_kv_cache(past_key_values: Any, current_len: int, batch_size: int) -> None:
    """Resize/reuse preallocated flash KV cache buffers to `batch_size` without recomputing prefix.

    Mirrors `sensenova_u1.models.neo_unify.modeling_neo_chat.prepare_flash_kv_cache`, skipping
    reallocation whenever the existing cache already has matching `(batch_size, prefix_len + current_len)`.
    """
    if past_key_values is None or not hasattr(past_key_values, "layers"):
        return

    layers = past_key_values.layers
    # Fast check: already prepared for this exact batch_size and current_len
    all_ready = True
    for layer in layers:
        past_k = getattr(layer, "keys", None)
        if past_k is None:
            continue
        fk = getattr(layer, "flash_k_cache", None)
        fv = getattr(layer, "flash_v_cache", None)
        prefix_len = getattr(layer, "flash_prefix_len", None)
        if (
            fk is None
            or fv is None
            or prefix_len is None
            or fk.shape[0] != batch_size
            or fk.shape[1] != prefix_len + current_len
        ):
            all_ready = False
            break
    if all_ready:
        return

    for layer in layers:
        past_k = getattr(layer, "keys", None)
        past_v = getattr(layer, "values", None)
        if past_k is None or past_v is None:
            layer.flash_prefix_len = 0
            layer.flash_total_len = current_len
            layer.flash_k_cache = None
            layer.flash_v_cache = None
            continue

        # Original cache layout: [B_prefix, H_kv, S_prefix, D] -> flash layout [B_prefix, S_prefix, H_kv, D]
        past_k_flash = past_k.transpose(1, 2).contiguous()
        past_v_flash = past_v.transpose(1, 2).contiguous()
        prefix_len = int(past_k_flash.shape[1])
        total_len = prefix_len + int(current_len)

        k_cache = torch.empty(
            (batch_size, total_len, past_k_flash.shape[2], past_k_flash.shape[3]),
            device=past_k_flash.device,
            dtype=past_k_flash.dtype,
        )
        v_cache = torch.empty(
            (batch_size, total_len, past_v_flash.shape[2], past_v_flash.shape[3]),
            device=past_v_flash.device,
            dtype=past_v_flash.dtype,
        )
        k_cache[:, :prefix_len].copy_(past_k_flash)
        v_cache[:, :prefix_len].copy_(past_v_flash)

        layer.flash_prefix_len = prefix_len
        layer.flash_total_len = total_len
        layer.flash_k_cache = k_cache
        layer.flash_v_cache = v_cache


class _FallbackPairCFGCache:
    """Drop-in mirror of `sensenova_u1.models.neo_unify.cfg_batching.BatchedCFGCache` for CPU mocks."""

    def __init__(self, branches: Sequence[Any]) -> None:
        self.branches = tuple(branches)
        self.enabled = True

    def get_seq_length(self, layer_idx: int = 0) -> int:
        b0 = self.branches[0]
        if hasattr(b0, "get_seq_length"):
            return int(b0.get_seq_length(layer_idx))
        return int(getattr(b0.layers[layer_idx], "flash_prefix_len", 0))

    def attention(self, layer_idx, q, k, v, attend, **kwargs):
        outputs = []
        for cache, query, key, value in zip(
            self.branches, q.chunk(len(self.branches)), k.chunk(len(self.branches)), v.chunk(len(self.branches))
        ):
            layer = cache.layers[layer_idx]
            start, end = layer.flash_prefix_len, layer.flash_prefix_len + key.shape[1]
            layer.flash_k_cache[:, start:end].copy_(key)
            layer.flash_v_cache[:, start:end].copy_(value)
            outputs.append(attend(query, layer.flash_k_cache[:, :end], layer.flash_v_cache[:, :end], **kwargs))
        return torch.cat(outputs, dim=0)


def _make_pair_batched_cache(kv_cond: Any, kv_null: Any) -> Any:
    """Wrap `(kv_cond, kv_null)` in SenseNova's native `BatchedCFGCache` if available, else fallback mirror."""
    try:
        from sensenova_u1.models.neo_unify.cfg_batching import BatchedCFGCache

        return BatchedCFGCache((kv_cond, kv_null))
    except Exception:
        return _FallbackPairCFGCache((kv_cond, kv_null))


def _find_gen_hidden_hook_target(model: Any, layer_idx: int = -1) -> nn.Module | None:
    """Locate the target `_mot_gen` module whose output is `[B, n_tok, D]` for `delta_h_gen` capture."""
    lm = getattr(model, "language_model", None)
    inner = getattr(lm, "model", None) if lm is not None else None
    if inner is None:
        return None
    base = inner.get_base_model() if hasattr(inner, "get_base_model") else inner
    if hasattr(base, "base_model") and hasattr(base.base_model, "model"):
        base = base.base_model.model

    if int(layer_idx) == -1 and hasattr(base, "norm_mot_gen") and isinstance(base.norm_mot_gen, nn.Module):
        return base.norm_mot_gen
    layers = getattr(base, "layers", None)
    if layers is not None and len(layers) > 0:
        idx = int(layer_idx)
        if idx < 0:
            idx = len(layers) + idx
        idx = max(0, min(len(layers) - 1, idx))
        if isinstance(layers[idx], nn.Module):
            return layers[idx]
    return None


def _batched_step_inputs(
    adapter: Any,
    imgs_batched: torch.Tensor,
    t_vec: torch.Tensor,
    noise_scale: float,
    meta: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute SenseNova-U1.5 step inputs for a batch of K noisy image states simultaneously."""
    m = adapter.model
    k = int(imgs_batched.shape[0])
    grid_h, grid_w = int(meta["grid_h"]), int(meta["grid_w"])
    token_h, token_w = int(meta["token_h"]), int(meta["token_w"])
    merge_size = int(meta["merge_size"])
    n_tok = token_h * token_w

    grid_hw = torch.tensor([[grid_h, grid_w]] * k, device=imgs_batched.device)
    z = m.patchify(imgs_batched, m.patch_size * merge_size)
    image_input = m.patchify(imgs_batched, m.patch_size, channel_first=True)
    image_embeds = m.extract_feature(
        image_input.reshape(k * grid_h * grid_w, -1),
        gen_model=True,
        grid_hw=grid_hw,
    ).view(k, n_tok, -1)

    t_exp = t_vec.unsqueeze(1).expand(k, n_tok).reshape(k * n_tok)
    ts_emb = m.fm_modules["timestep_embedder"](t_exp).view(k, n_tok, -1)
    if getattr(m, "add_noise_scale_embedding", False):
        ns_t = torch.full_like(t_exp, float(noise_scale) / float(m.noise_scale_max_value))
        ts_emb = ts_emb + m.fm_modules["noise_scale_embedder"](ns_t).view(k, n_tok, -1)
    return image_embeds + ts_emb, z, ts_emb


def _null_adapter_ctx(model: Any, disable_adapter_for_null: bool):
    if not disable_adapter_for_null:
        return nullcontext()
    lm = getattr(model, "language_model", None)
    inner = getattr(lm, "model", None)
    if inner is not None and hasattr(inner, "disable_adapter"):
        return inner.disable_adapter()
    if hasattr(model, "disable_adapter"):
        return model.disable_adapter()
    return nullcontext()


def _reconstruct_x0_fp32(
    z: torch.Tensor,
    v: torch.Tensor,
    t_tensor: torch.Tensor,
    t_eps: float,
) -> torch.Tensor:
    """Unified FP32 `x0 = z + max(1 - t, t_eps) * v` reconstruction shared by 2K, K, and sequential paths."""
    one_minus_t = (1.0 - t_tensor.float()).clamp_min(float(t_eps))
    return z.float() + one_minus_t * v.float()


def _compute_cgf_sequential(
    adapter: Any,
    img_list: Sequence[torch.Tensor],
    t_list: Sequence[float],
    noise_scale: float,
    meta: Mapping[str, Any],
    size_wh: tuple[int, int],
    disable_adapter_for_null: bool = True,
    return_gen_hidden: bool = False,
    gen_hidden_layer: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact sequential CGF evaluation over pre-sampled `(img_t, t_val)` states.

    Returns `(x0_cond [K, 3, H, W], x0_null [K, 3, H, W], delta_h_gen [H_t, W_t, D] | None)` in float32.
    """
    m = adapter.model
    H, W = size_wh[1], size_wh[0]
    token_h, token_w = int(meta["token_h"]), int(meta["token_w"])
    n_tok = token_h * token_w
    ps_full = m.patch_size * int(meta["merge_size"])
    attn_mask = {"full_attention": None}

    if not meta.get("grad_enabled", False):
        _expand_flash_kv_cache(meta["kv_cond"], current_len=n_tok, batch_size=1)
        _expand_flash_kv_cache(meta["kv_null"], current_len=n_tok, batch_size=1)

    hook_target = _find_gen_hidden_hook_target(m, gen_hidden_layer) if return_gen_hidden else None
    hook_buf: list[torch.Tensor] = []
    handle = None
    if hook_target is not None:
        def _hook(_mod, _inp, out):
            hs = out[0] if isinstance(out, (tuple, list)) else out
            hook_buf.append(hs[:, -n_tok:].detach().float())
        handle = hook_target.register_forward_hook(_hook)

    x0_cond_list: list[torch.Tensor] = []
    x0_null_list: list[torch.Tensor] = []
    h_cond_list: list[torch.Tensor] = []
    h_null_list: list[torch.Tensor] = []
    try:
        for img_t, t_val in zip(img_list, t_list):
            t_scalar = torch.tensor(float(t_val), device=adapter.device, dtype=adapter.dtype)
            img_embeds, z, ts_emb = adapter._step_inputs(img_t, t_scalar, noise_scale, meta)

            hook_buf.clear()
            v_cond = m._t2i_predict_v(
                img_embeds,
                meta["idx_img_cond"],
                attn_mask,
                meta["kv_cond"],
                t_scalar,
                z,
                image_token_num=n_tok,
                timestep_embeddings=ts_emb,
                image_size=size_wh,
            )
            if return_gen_hidden:
                if hook_buf:
                    h_cond_list.append(hook_buf[-1])
                elif hasattr(m, "_last_gen_hidden") and m._last_gen_hidden is not None:
                    h_cond_list.append(m._last_gen_hidden[:, -n_tok:].detach().float())

            hook_buf.clear()
            with _null_adapter_ctx(m, disable_adapter_for_null):
                v_null = m._t2i_predict_v(
                    img_embeds,
                    meta["idx_img_null"],
                    attn_mask,
                    meta["kv_null"],
                    t_scalar,
                    z,
                    image_token_num=n_tok,
                    timestep_embeddings=ts_emb,
                    image_size=size_wh,
                )
            if return_gen_hidden:
                if hook_buf:
                    h_null_list.append(hook_buf[-1])
                elif hasattr(m, "_last_gen_hidden") and m._last_gen_hidden is not None:
                    h_null_list.append(m._last_gen_hidden[:, -n_tok:].detach().float())

            x0_cond_list.append(
                m.unpatchify(_reconstruct_x0_fp32(z, v_cond, t_scalar, float(m.config.t_eps)), ps_full, H, W)
            )
            x0_null_list.append(
                m.unpatchify(_reconstruct_x0_fp32(z, v_null, t_scalar, float(m.config.t_eps)), ps_full, H, W)
            )
    finally:
        if handle is not None:
            handle.remove()

    delta_h: torch.Tensor | None = None
    if return_gen_hidden and h_cond_list and len(h_cond_list) == len(h_null_list):
        hc = torch.cat(h_cond_list, dim=0)
        hn = torch.cat(h_null_list, dim=0)
        delta_h = (hc - hn).mean(dim=0).view(token_h, token_w, -1)

    return torch.cat(x0_cond_list, dim=0), torch.cat(x0_null_list, dim=0), delta_h


@torch.no_grad()
def compute_cgf_batched(
    adapter: Any,
    query_img: Image.Image,
    ref_imgs: Sequence[Image.Image],
    prompt_norm: str = DEFAULT_PROMPT_NORM,
    t_grid_sn: tuple[float, ...] = (0.25, 0.45, 0.65),
    num_noise: int = 2,
    init_mode: str = "interpolated",
    target_pixels: int = 512 * 512,
    seed: int = 0,
    topk_frac: float = 0.005,
    disable_adapter_for_null: bool = True,
    meta: dict | None = None,
    allow_fallback: bool = True,
    out_stats: dict | None = None,
    *,
    same_weight_keep: bool = False,
    null_drop_refs: bool = False,
    prompt_keep: str = DEFAULT_PROMPT_KEEP,
    return_gen_hidden: bool = False,
    gen_hidden_layer: int = -1,
    combine_2k: bool = True,
) -> FastCGFOutput:
    """Compute pixel-space CGF by batching all `len(t_grid_sn) * num_noise` noisy states.

    - Standard mode (`same_weight_keep=False`): reuses expanded prefix KV caches to run 1 batched
      `_t2i_predict_v` call (batch `K`) for `v_cond` and 1 batched call for `v_null`.
    - Same-weight keep mode (`same_weight_keep=True`): NEVER calls `disable_adapter()`! Evaluates
      condition (`[refs, query] + prompt_norm`) vs keep (`[query] + prompt_keep` when
      `null_drop_refs=True`) under the exact same weights, fusing both into a single `2K` batched
      `_t2i_predict_v` call via `BatchedCFGCache` (falling back cleanly to two `K`-batched calls or
      sequential if `2K` batching is unsupported or hits OOM).
    - Always computes `dir_coherence = ||E[D]|| / (E[||D||] + eps)` in `[0, 1]`.
    - When `return_gen_hidden=True`, captures `_mot_gen` hidden state diff `delta_h_gen` of shape
      `[H_t, W_t, D]` for `MoT-Bridge`.
    """
    if len(t_grid_sn) == 0 or num_noise < 1:
        raise ValueError(f"Require non-empty t_grid_sn and num_noise>=1, got {t_grid_sn}, {num_noise}")
    if init_mode not in ("interpolated", "pure_noise"):
        raise ValueError(f"Unsupported init_mode={init_mode!r}; expected 'interpolated' or 'pure_noise'")

    t0 = time.perf_counter()
    m = adapter.model
    size_wh = tuple(meta["image_size_wh"]) if meta is not None and "image_size_wh" in meta else adapter._resolve_size(query_img, target_pixels=target_pixels)
    if meta is None:
        if same_weight_keep or null_drop_refs:
            sig = inspect.signature(adapter._build_pair_prefix)
            kwargs_bp: dict[str, Any] = {}
            if "same_weight_keep" in sig.parameters:
                kwargs_bp["same_weight_keep"] = same_weight_keep
            if "null_drop_refs" in sig.parameters:
                kwargs_bp["null_drop_refs"] = null_drop_refs
            if "prompt_keep" in sig.parameters:
                kwargs_bp["prompt_keep"] = prompt_keep
            meta = adapter._build_pair_prefix(query_img, ref_imgs, prompt_norm, size_wh, **kwargs_bp)
        else:
            meta = adapter._build_pair_prefix(query_img, ref_imgs, prompt_norm, size_wh)

    # Same-weight keep mode strictly forbids calling `disable_adapter()`!
    eff_disable_null = False if same_weight_keep else bool(disable_adapter_for_null)

    noise_scale = adapter._compute_noise_scale(meta["grid_h"], meta["grid_w"], meta["merge_size"])
    x_src = _pil_to_norm_tensor(query_img, size_wh, adapter.device, adapter.dtype)
    H, W = size_wh[1], size_wh[0]
    token_h, token_w = int(meta["token_h"]), int(meta["token_w"])
    n_tok = token_h * token_w
    ps_full = m.patch_size * int(meta["merge_size"])

    # Pre-sample all K noisy states in exact (t_val, noise_idx) order for deterministic parity
    gen = torch.Generator(adapter.device).manual_seed(seed)
    img_list: list[torch.Tensor] = []
    t_list: list[float] = []
    for t_val in t_grid_sn:
        tf = float(t_val)
        for _ in range(num_noise):
            eps_img = noise_scale * torch.randn((1, 3, H, W), device=adapter.device, dtype=adapter.dtype, generator=gen)
            img_t = tf * x_src + (1.0 - tf) * eps_img if init_mode == "interpolated" else eps_img
            img_list.append(img_t)
            t_list.append(tf)

    k = len(img_list)
    used_batched = False
    used_2k_batched = False
    fallback_err: str | None = None
    delta_h_gen: torch.Tensor | None = None
    orig_cond_bsz = _get_flash_cache_batch_size(meta.get("kv_cond"))
    orig_null_bsz = _get_flash_cache_batch_size(meta.get("kv_null"))

    hook_target = _find_gen_hidden_hook_target(m, gen_hidden_layer) if return_gen_hidden else None
    hook_buf: list[torch.Tensor] = []
    handle = None
    if hook_target is not None:
        def _hook(_mod, _inp, out):
            hs = out[0] if isinstance(out, (tuple, list)) else out
            hook_buf.append(hs[:, -n_tok:].detach().float())
        handle = hook_target.register_forward_hook(_hook)

    try:
        imgs_b = torch.cat(img_list, dim=0)  # [K, 3, H, W]
        t_vec = torch.tensor(t_list, device=adapter.device, dtype=adapter.dtype)  # [K]
        img_embeds, z, ts_emb = _batched_step_inputs(adapter, imgs_b, t_vec, noise_scale, meta)

        _expand_flash_kv_cache(meta["kv_cond"], current_len=n_tok, batch_size=k)
        _expand_flash_kv_cache(meta["kv_null"], current_len=n_tok, batch_size=k)

        idx_c = meta["idx_img_cond"]
        idx_n = meta["idx_img_null"]
        idx_c_b = idx_c[:, None].expand(-1, k, -1) if idx_c.ndim == 2 else idx_c
        idx_n_b = idx_n[:, None].expand(-1, k, -1) if idx_n.ndim == 2 else idx_n
        t_arg = t_vec[0] if k == 1 else t_vec.view(k, 1, 1)
        attn_mask = {"full_attention": None}

        v_cond = v_null = None
        h_cond_b = h_null_b = None

        # Fast path A: Single `2K` batched `_t2i_predict_v` call when weights are shared (`same_weight_keep=True`)
        if same_weight_keep and combine_2k:
            try:
                pair_cache = _make_pair_batched_cache(meta["kv_cond"], meta["kv_null"])
                idx_2k = torch.cat([idx_c_b, idx_n_b], dim=1)
                t_2k = torch.cat([t_vec, t_vec], dim=0).view(2 * k, 1, 1)
                hook_buf.clear()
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
                v_cond, v_null = v_2k.chunk(2, dim=0)
                if return_gen_hidden:
                    h_raw = hook_buf[-1] if hook_buf else (
                        m._last_gen_hidden[:, -n_tok:].detach().float()
                        if hasattr(m, "_last_gen_hidden") and m._last_gen_hidden is not None
                        else None
                    )
                    if h_raw is not None and h_raw.shape[0] == 2 * k:
                        h_cond_b, h_null_b = h_raw.chunk(2, dim=0)
                used_2k_batched = True
                used_batched = True
            except Exception:
                # Fall back cleanly to two `K`-batched calls before sequential fallback
                v_cond = v_null = None
                h_cond_b = h_null_b = None
                if torch.cuda.is_available() and str(adapter.device).startswith("cuda"):
                    torch.cuda.empty_cache()

        # Fast path B: Two `K`-batched `_t2i_predict_v` calls
        if v_cond is None or v_null is None:
            hook_buf.clear()
            v_cond = m._t2i_predict_v(
                img_embeds,
                idx_c_b,
                attn_mask,
                meta["kv_cond"],
                t_arg,
                z,
                image_token_num=n_tok,
                timestep_embeddings=ts_emb,
                image_size=size_wh,
            )
            if return_gen_hidden:
                if hook_buf:
                    h_cond_b = hook_buf[-1]
                elif hasattr(m, "_last_gen_hidden") and m._last_gen_hidden is not None:
                    h_cond_b = m._last_gen_hidden[:, -n_tok:].detach().float()

            hook_buf.clear()
            with _null_adapter_ctx(m, eff_disable_null):
                v_null = m._t2i_predict_v(
                    img_embeds,
                    idx_n_b,
                    attn_mask,
                    meta["kv_null"],
                    t_arg,
                    z,
                    image_token_num=n_tok,
                    timestep_embeddings=ts_emb,
                    image_size=size_wh,
                )
            if return_gen_hidden:
                if hook_buf:
                    h_null_b = hook_buf[-1]
                elif hasattr(m, "_last_gen_hidden") and m._last_gen_hidden is not None:
                    h_null_b = m._last_gen_hidden[:, -n_tok:].detach().float()
            used_batched = True

        t_k = t_vec.view(k, 1, 1)
        x0_cond = m.unpatchify(_reconstruct_x0_fp32(z, v_cond, t_k, float(m.config.t_eps)), ps_full, H, W)  # [K, 3, H, W]
        x0_null = m.unpatchify(_reconstruct_x0_fp32(z, v_null, t_k, float(m.config.t_eps)), ps_full, H, W)  # [K, 3, H, W]
        if return_gen_hidden and h_cond_b is not None and h_null_b is not None:
            delta_h_gen = (h_cond_b - h_null_b).mean(dim=0).view(token_h, token_w, -1)
    except Exception as exc:
        if not allow_fallback:
            raise
        fallback_err = f"{type(exc).__name__}: {exc}"
        if handle is not None:
            handle.remove()
            handle = None
        if torch.cuda.is_available() and str(adapter.device).startswith("cuda"):
            torch.cuda.empty_cache()
        x0_cond, x0_null, delta_h_gen = _compute_cgf_sequential(
            adapter,
            img_list,
            t_list,
            noise_scale,
            meta,
            size_wh,
            disable_adapter_for_null=eff_disable_null,
            return_gen_hidden=return_gen_hidden,
            gen_hidden_layer=gen_hidden_layer,
        )
    finally:
        if handle is not None:
            handle.remove()
        # Restore caller-provided KV cache batch size if it differed from K
        if orig_cond_bsz is not None and orig_cond_bsz != k:
            _expand_flash_kv_cache(meta.get("kv_cond"), current_len=n_tok, batch_size=orig_cond_bsz)
        if orig_null_bsz is not None and orig_null_bsz != k:
            _expand_flash_kv_cache(meta.get("kv_null"), current_len=n_tok, batch_size=orig_null_bsz)

    d = x0_cond - x0_null  # [K, 3, H, W]
    displacement = d.mean(dim=0, keepdim=True)                # [1, 3, H, W]
    anomaly_map = d.norm(dim=1).mean(dim=0, keepdim=True)     # [1, H, W]
    dir_coherence = (displacement.norm(dim=1) / (anomaly_map + 1e-6)).clamp(0.0, 1.0)  # [1, H, W]
    image_score = topk_image_score(anomaly_map, frac=topk_frac)  # [1]
    uncertainty = x0_cond.var(dim=0, unbiased=False).sum(dim=0, keepdim=True)  # [1, H, W]

    if out_stats is not None:
        out_stats["used_batched"] = used_batched
        out_stats["used_2k_batched"] = used_2k_batched
        out_stats["same_weight_keep"] = bool(same_weight_keep)
        out_stats["null_drop_refs"] = bool(null_drop_refs)
        out_stats["num_states"] = k
        out_stats["elapsed_s"] = time.perf_counter() - t0
        out_stats["fallback_error"] = fallback_err

    return FastCGFOutput(
        displacement=displacement,
        anomaly_map=anomaly_map,
        image_score=image_score,
        uncertainty=uncertainty,
        y0_norm_mean=x0_cond.mean(dim=0, keepdim=True),
        y0_null_mean=x0_null.mean(dim=0, keepdim=True),
        dir_coherence=dir_coherence,
        delta_h_gen=delta_h_gen,
    )


@torch.no_grad()
def eval_step_pareto(
    adapter: Any,
    samples: Sequence[Mapping[str, Any]],
    configs: Mapping[str, tuple[tuple[float, ...], int]] | None = None,
    calibrator: torch.nn.Module | None = None,
    eval_size: int = 256,
    target_pixels: int = 512 * 512,
    init_mode: str = "interpolated",
    topk_frac: float = 0.005,
    prompt_norm: str = DEFAULT_PROMPT_NORM,
    seed: int = 0,
    warmup: int = 0,
) -> dict[str, Any]:
    """Benchmark 1-step vs 2-step vs 6-step (etc.) CGF latency and accuracy Pareto frontier.

    Each item in `samples` should be a mapping containing:
      - `query_img`: PIL.Image.Image
      - `ref_imgs`: Sequence[PIL.Image.Image]
      - `label`: int (0 normal, 1 anomaly)
      - `mask`: np.ndarray ([H, W] bool/float)
      - optional `category`: str (default `'default'`)
      - optional `prompt_norm`: str (overrides default `prompt_norm`)
    """
    if not samples:
        raise ValueError("eval_step_pareto requires at least one sample")
    cfgs = dict(configs) if configs is not None else dict(DEFAULT_PARETO_CONFIGS)
    is_cuda = torch.cuda.is_available() and str(adapter.device).startswith("cuda")

    if calibrator is not None:
        calibrator.eval()

    results: dict[str, Any] = {}
    pareto_rows: list[dict[str, Any]] = []

    for name, (t_grid_sn, num_noise) in cfgs.items():
        if warmup > 0:
            s0 = samples[0]
            for _ in range(warmup):
                compute_cgf_batched(
                    adapter,
                    s0["query_img"],
                    s0["ref_imgs"],
                    prompt_norm=s0.get("prompt_norm", prompt_norm),
                    t_grid_sn=tuple(t_grid_sn),
                    num_noise=int(num_noise),
                    init_mode=init_mode,
                    target_pixels=target_pixels,
                    seed=seed,
                    topk_frac=topk_frac,
                )
            if is_cuda:
                torch.cuda.synchronize()

        latencies_ms: list[float] = []
        batched_hits = 0
        by_cat_labels: dict[str, list[int]] = defaultdict(list)
        by_cat_masks: dict[str, list[np.ndarray]] = defaultdict(list)
        by_cat_raw: dict[str, list[np.ndarray]] = defaultdict(list)
        by_cat_raw_sc: dict[str, list[float]] = defaultdict(list)
        by_cat_cal: dict[str, list[np.ndarray]] = defaultdict(list)
        by_cat_cal_sc: dict[str, list[float]] = defaultdict(list)

        t_total_0 = time.perf_counter()
        for idx, s in enumerate(samples):
            if is_cuda:
                torch.cuda.synchronize()
            t_s0 = time.perf_counter()
            stats: dict[str, Any] = {}
            cgf = compute_cgf_batched(
                adapter,
                s["query_img"],
                s["ref_imgs"],
                prompt_norm=s.get("prompt_norm", prompt_norm),
                t_grid_sn=tuple(t_grid_sn),
                num_noise=int(num_noise),
                init_mode=init_mode,
                target_pixels=target_pixels,
                seed=seed * 10000 + idx,
                topk_frac=topk_frac,
                out_stats=stats,
            )
            if is_cuda:
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t_s0) * 1000.0)
            if stats.get("used_batched"):
                batched_hits += 1

            cat = str(s.get("category", "default"))
            by_cat_labels[cat].append(int(s["label"]))

            m_arr = np.asarray(s["mask"], dtype=np.float32)
            if m_arr.shape != (eval_size, eval_size):
                m_t = torch.from_numpy(m_arr)[None, None]
                m_arr = (F.interpolate(m_t, size=(eval_size, eval_size), mode="nearest")[0, 0].numpy() > 0.5)
            else:
                m_arr = m_arr > 0.5
            by_cat_masks[cat].append(m_arr)

            raw_up = F.interpolate(
                cgf.anomaly_map[:, None].float(),
                size=(eval_size, eval_size),
                mode="bilinear",
                align_corners=False,
            )[0, 0].cpu().numpy()
            by_cat_raw[cat].append(raw_up)
            by_cat_raw_sc[cat].append(float(topk_image_score(raw_up, frac=topk_frac)))

            if calibrator is not None:
                cal_prob = calibrator(cgf.anomaly_map, cgf.uncertainty).sigmoid()
                cal_up = F.interpolate(
                    cal_prob[:, None].float(),
                    size=(eval_size, eval_size),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].cpu().numpy()
                by_cat_cal[cat].append(cal_up)
                by_cat_cal_sc[cat].append(float(topk_image_score(cal_up, frac=topk_frac)))

        total_s = time.perf_counter() - t_total_0

        per_cat_raw: dict[str, dict[str, float]] = {}
        per_cat_cal: dict[str, dict[str, float]] = {}
        for cat in sorted(by_cat_labels):
            lbl = np.asarray(by_cat_labels[cat], dtype=np.uint8)
            msk = np.stack(by_cat_masks[cat], axis=0)
            rmap = np.stack(by_cat_raw[cat], axis=0)
            rsc = np.asarray(by_cat_raw_sc[cat], dtype=np.float32)
            per_cat_raw[cat] = category_metrics(lbl, msk, rmap, image_scores=rsc)
            if calibrator is not None:
                cmap = np.stack(by_cat_cal[cat], axis=0)
                csc = np.asarray(by_cat_cal_sc[cat], dtype=np.float32)
                per_cat_cal[cat] = category_metrics(lbl, msk, cmap, image_scores=csc)

        def _macro(pc: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
            keys = sorted({k for v in pc.values() for k in v})
            return {k: float(np.nanmean([v[k] for v in pc.values() if k in v])) for k in keys}

        n_states = len(t_grid_sn) * int(num_noise)
        mean_ms = float(np.mean(latencies_ms))
        med_ms = float(np.median(latencies_ms))
        raw_summary = _macro(per_cat_raw)
        cal_summary = _macro(per_cat_cal) if calibrator is not None else None

        entry = {
            "t_grid_sn": [float(t) for t in t_grid_sn],
            "num_noise": int(num_noise),
            "n_forward_states": n_states,
            "num_samples": len(samples),
            "mean_latency_ms": round(mean_ms, 3),
            "median_latency_ms": round(med_ms, 3),
            "total_s": round(total_s, 3),
            "images_per_sec": round(len(samples) / max(total_s, 1e-9), 3),
            "batched_hit_rate": round(batched_hits / len(samples), 4),
            "raw_summary": raw_summary,
            "per_category_raw": per_cat_raw,
        }
        if cal_summary is not None:
            entry["cal_summary"] = cal_summary
            entry["per_category_cal"] = per_cat_cal
        results[name] = entry

        pareto_rows.append({
            "config": name,
            "n_forward_states": n_states,
            "mean_latency_ms": entry["mean_latency_ms"],
            "images_per_sec": entry["images_per_sec"],
            "raw_image_auroc": raw_summary.get("image_auroc", float("nan")),
            "raw_pixel_ap": raw_summary.get("pixel_ap", float("nan")),
            "raw_aupro30": raw_summary.get("aupro30", float("nan")),
        })

    pareto_rows.sort(key=lambda r: (r["n_forward_states"], r["mean_latency_ms"]))
    return {"configs": results, "pareto_table": pareto_rows}
