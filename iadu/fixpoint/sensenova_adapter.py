"""SenseNova-U1.5-8B-MoT pixel-space adapter for FIXPOINT.

Built directly against OpenSenseNova/SenseNova-U1 (`modeling_neo_chat.py` lines 600-640, 1392-1675):
- Pixel-space rectified flow (NO external ViT, NO VAE!):
    z_t = t * x_0 + (1 - t) * (noise_scale * eps),  t in [0, 1] (t=0 noise -> t=1 clean data)
    v_pred = (x_pred - z_t) / max(1 - t, t_eps)
    => x0_hat = z_t + (1 - t) * v_pred  (directly in full-resolution RGB pixel space!)
- Native CFG null-text branch (`query_img_condition`): keeps all context images (references +
  query) while dropping the edit prompt -> exact `null` branch for CGF.
- Therefore, in SenseNova-U1.5's native pixel space:
    D_theta_pixel = x0_hat(c_norm) - x0_hat(null) = (1 - t) * (out_cond - out_img_cond)
  computed in 6-12 batched forward passes without running full multi-step sampling.
"""

from __future__ import annotations

import inspect
import math
import sys
import types
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from iadu.fixpoint.cgf import CGFOutput


DEFAULT_PROMPT_KEEP = "Preserve the last image identically without altering any pixel."


def _ensure_sensenova_on_path(repo_dir: str | Path) -> None:
    src = str((Path(repo_dir).resolve() / "src"))
    if src not in sys.path:
        sys.path.insert(0, src)


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads `[B, H_kv, S, D]` -> `[B, H_kv * n_rep, S, D]` for GQA."""
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact match to `modeling_qwen3.apply_rotary_pos_emb` without private imports."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_half = torch.cat((-q[..., q.shape[-1] // 2 :], q[..., : q.shape[-1] // 2]), dim=-1)
    k_half = torch.cat((-k[..., k.shape[-1] // 2 :], k[..., : k.shape[-1] // 2]), dim=-1)
    return (q * cos) + (q_half * sin), (k * cos) + (k_half * sin)


def sdpa_und_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
) -> tuple[torch.Tensor, None]:
    """O(N)-memory SDPA replacement for SenseNova `_und` eager attention.

    Preserves native 4D block-causal `attention_mask` semantics (`0.0`/`-inf` additive float mask
    or boolean mask), GQA `repeat_kv`, and explicit `scaling` while avoiding materializing the
    O(N^2) FP32 softmax + BF16 attention-weight tensors during `_und` backward (~197 GiB at 5k tokens).
    """
    n_rep = int(getattr(module, "num_key_value_groups", 1))
    key_states = _repeat_kv(key, n_rep)
    value_states = _repeat_kv(value, n_rep)

    attn_mask: torch.Tensor | None = None
    if attention_mask is not None:
        attn_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        if attn_mask.device != query.device:
            attn_mask = attn_mask.to(device=query.device)
        if attn_mask.is_floating_point() and attn_mask.dtype != query.dtype:
            attn_mask = attn_mask.to(dtype=query.dtype)

    q = query.contiguous() if not query.is_contiguous() else query
    k = key_states.contiguous() if not key_states.is_contiguous() else key_states
    v = value_states.contiguous() if not value_states.is_contiguous() else value_states

    eff_dropout = float(dropout) if getattr(module, "training", False) else 0.0
    attn_output = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attn_mask,
        dropout_p=eff_dropout,
        is_causal=False,
        scale=float(scaling),
    )
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, None


def patch_und_sdpa_attention(model: nn.Module, *, dropout_p: float = 0.0) -> int:
    """Replace eager `_und` attention with `F.scaled_dot_product_attention` across `model`.

    Idempotent & PEFT-compatible: dynamically resolves `q_proj`/`k_proj`/`v_proj`/`o_proj` on each
    attention module (preserving LoRA wrappers) and preserves native 4D block-causal `attention_mask`
    semantics, 3D THW RoPE, Q/K RMSNorm, GQA `repeat_kv`, and KV-cache update/concat paths.
    Delegates back to original eager `forward_und` only if `output_attentions=True` is requested.

    Returns the total number of `_und` attention modules patched on `model`.
    """
    required_attrs = (
        "forward_und",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "q_norm",
        "q_norm_hw",
        "k_norm",
        "k_norm_hw",
        "rotary_emb",
        "rotary_emb_hw",
        "head_dim",
        "num_key_value_groups",
        "scaling",
    )
    patched = 0
    for mod in model.modules():
        if not all(hasattr(mod, attr) for attr in required_attrs):
            continue
        if getattr(mod, "_und_sdpa_patched", False):
            patched += 1
            continue

        orig_forward_und = mod.forward_und
        mod._orig_forward_und = orig_forward_und

        def _forward_und_sdpa(
            self: Any,
            hidden_states: torch.Tensor,
            indexes: torch.LongTensor | None,
            attention_mask: torch.Tensor | None,
            past_key_values: Any = None,
            cache_position: torch.LongTensor | None = None,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            if kwargs.get("output_attentions", False):
                return self._orig_forward_und(
                    hidden_states,
                    indexes,
                    attention_mask,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    **kwargs,
                )

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)

            query_states = self.q_proj(hidden_states).view(hidden_shape)
            query_states_t, query_states_hw = query_states.chunk(2, dim=-1)
            query_states_t = self.q_norm(query_states_t).transpose(1, 2)
            query_states_hw = self.q_norm_hw(query_states_hw).transpose(1, 2)
            query_states_h, query_states_w = query_states_hw.chunk(2, dim=-1)

            key_states = self.k_proj(hidden_states).view(hidden_shape)
            key_states_t, key_states_hw = key_states.chunk(2, dim=-1)
            key_states_t = self.k_norm(key_states_t).transpose(1, 2)
            key_states_hw = self.k_norm_hw(key_states_hw).transpose(1, 2)
            key_states_h, key_states_w = key_states_hw.chunk(2, dim=-1)

            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            # Support both `[3, L]` (single sample) and `[3, B, L]` (batched UND forward)
            pos_t = indexes[0].unsqueeze(0) if indexes.ndim == 2 else indexes[0]
            pos_h = indexes[1].unsqueeze(0) if indexes.ndim == 2 else indexes[1]
            pos_w = indexes[2].unsqueeze(0) if indexes.ndim == 2 else indexes[2]

            cos_t, sin_t = self.rotary_emb(hidden_states, pos_t)
            query_states_t, key_states_t = _apply_rotary_pos_emb(query_states_t, key_states_t, cos_t, sin_t)

            cos_h, sin_h = self.rotary_emb_hw(hidden_states, pos_h)
            query_states_h, key_states_h = _apply_rotary_pos_emb(query_states_h, key_states_h, cos_h, sin_h)

            cos_w, sin_w = self.rotary_emb_hw(hidden_states, pos_w)
            query_states_w, key_states_w = _apply_rotary_pos_emb(query_states_w, key_states_w, cos_w, sin_w)

            query_states = torch.cat([query_states_t, query_states_h, query_states_w], dim=-1)
            key_states = torch.cat([key_states_t, key_states_h, key_states_w], dim=-1)

            if past_key_values is not None:
                update_cache = kwargs.get("update_cache", True)
                if update_cache:
                    key_states, value_states = past_key_values.update(
                        key_states, value_states, self.layer_idx, cache_kwargs=None
                    )
                else:
                    layer = past_key_values.layers[self.layer_idx]
                    past_k, past_v = layer.keys, layer.values
                    if past_k is not None:
                        key_states = torch.cat([past_k, key_states], dim=2)
                        value_states = torch.cat([past_v, value_states], dim=2)

            attn_output, attn_weights = sdpa_und_attention_forward(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                scaling=self.scaling,
                dropout=dropout_p,
            )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights

        mod.forward_und = types.MethodType(_forward_und_sdpa, mod)
        mod._und_sdpa_patched = True
        patched += 1

    if patched > 0:
        model._und_sdpa_patched = True
    return patched


def lm_supports_logits_to_keep(lm: Any) -> bool:
    """Safely check whether `lm.forward` (or callable `lm`) explicitly accepts `logits_to_keep`."""
    fn = getattr(lm, "forward", None)
    if fn is None or not callable(fn):
        fn = lm if callable(lm) else None
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "logits_to_keep" in sig.parameters


def sample_next_token_with_logprob(
    logits_2d: torch.Tensor,
    *,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    forbid_token_ids: Sequence[int] | torch.Tensor | None = None,
    compute_logprob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sample next token IDs `[B]` and exact behavioral log-probs `[B]` (FP32) from `[B, V]` logits.

    - Applies `forbid_token_ids` (setting logits to `-inf`) BEFORE greedy argmax or temperature/top-p
      sampling so forbidden control tokens (e.g. `<IMG_CONTEXT>`, `<img>`, `</img>`) have exact zero
      probability.
    - When greedy decoding (`not do_sample or temperature <= 0`) and `compute_logprob=False`,
      skips full-vocab `log_softmax` and returns `(next_ids, None)` with 100% bit-identical argmax,
      tie-breaking, and forbidden-token masking.
    """
    work = logits_2d.float().clone() if forbid_token_ids is not None else logits_2d.float()
    vocab_size = work.shape[-1]

    if forbid_token_ids is not None:
        if isinstance(forbid_token_ids, torch.Tensor):
            forbid_t = forbid_token_ids.to(device=work.device, dtype=torch.long).reshape(-1)
        else:
            clean_ids = sorted({int(t) for t in forbid_token_ids if t is not None and 0 <= int(t) < vocab_size})
            forbid_t = torch.tensor(clean_ids, device=work.device, dtype=torch.long) if clean_ids else None
        if forbid_t is not None:
            valid = forbid_t[(forbid_t >= 0) & (forbid_t < vocab_size)]
            if valid.numel() > 0:
                work.index_fill_(-1, valid, float("-inf"))
                if bool(torch.isneginf(work).all(dim=-1).any().item()):
                    raise ValueError("forbid_token_ids masked out the entire vocabulary.")

    if not do_sample or float(temperature) <= 0.0:
        next_ids = work.argmax(dim=-1)
        if not compute_logprob:
            return next_ids, None
        log_probs = F.log_softmax(work, dim=-1)
        chosen_lp = log_probs.gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
        return next_ids, chosen_lp

    scaled = work / float(temperature)
    if 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        remove = (cumprobs - probs) > float(top_p)
        remove[..., 0] = False  # always keep highest-probability unmasked token
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        filtered_lp = F.log_softmax(sorted_logits, dim=-1)
        sample_pos = torch.multinomial(filtered_lp.exp(), num_samples=1)
        next_ids = sorted_idx.gather(-1, sample_pos).squeeze(-1)
        chosen_lp = filtered_lp.gather(-1, sample_pos).squeeze(-1)
        return next_ids, chosen_lp

    log_probs = F.log_softmax(scaled, dim=-1)
    next_ids = torch.multinomial(log_probs.exp(), num_samples=1).squeeze(-1)
    chosen_lp = log_probs.gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
    return next_ids, chosen_lp


def feather_mask_cosine(mask: torch.Tensor, feather_px: int = 4) -> torch.Tensor:
    """Apply C1-continuous raised-cosine soft feathering outside the binary core `mask > 0.5`.

    - Inside core (`dist == 0`): weight = 1.0 (full edit strength).
    - Outer transition band (`0 < dist <= feather_px`): `0.5 * (1 + cos(pi * dist / feather_px))`.
    - Beyond `dist >= feather_px`: weight = 0.0 (exact zero-drift background preservation).
    """
    m = mask.float().clamp(0.0, 1.0)
    fp = int(feather_px)
    if fp <= 0:
        return m

    from scipy.ndimage import distance_transform_edt

    orig_ndim = m.ndim
    if orig_ndim == 2:
        m4 = m[None, None]
    elif orig_ndim == 3:
        m4 = m[:, None]
    else:
        m4 = m

    out_list = []
    for b_i in range(m4.shape[0]):
        arr = m4[b_i, 0].detach().cpu().numpy()
        core = arr > 0.5
        if not core.any() or core.all():
            out_list.append(m4[b_i : b_i + 1])
            continue
        dist = distance_transform_edt(~core).astype(np.float32)
        taper = np.where(
            dist <= 0.0,
            1.0,
            np.where(dist < float(fp), 0.5 * (1.0 + np.cos(np.pi * dist / float(fp))), 0.0),
        ).astype(np.float32)
        taper_t = torch.from_numpy(taper).to(device=m.device, dtype=m.dtype)[None, None]
        out_list.append(torch.maximum(m4[b_i : b_i + 1], taper_t))

    res = torch.cat(out_list, dim=0).clamp(0.0, 1.0)
    if orig_ndim == 2:
        return res[0, 0]
    if orig_ndim == 3:
        return res[:, 0]
    return res


def _pil_to_norm_tensor(img: Image.Image, size_wh: tuple[int, int], device: str, dtype: torch.dtype) -> torch.Tensor:
    """Resize PIL RGB to (W, H) and normalize to [-1, 1] matching SenseNova NORM_MEAN/STD=(0.5, 0.5, 0.5)."""
    w, h = size_wh
    resized = img.convert("RGB").resize((w, h), Image.LANCZOS)
    arr = np.array(resized, dtype=np.float32, copy=True) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
    t = (t - 0.5) / 0.5
    return t.to(device=device, dtype=dtype)


class SenseNovaFixpointAdapter:
    """Zero-modification pixel-space adapter exposing SenseNova-U1.5-8B-MoT to FIXPOINT."""

    def __init__(
        self,
        model_dir: str | Path,
        sensenova_repo: str | Path,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        *,
        use_und_sdpa: bool = True,
    ) -> None:
        _ensure_sensenova_on_path(sensenova_repo)
        from sensenova_u1.utils import load_model_and_tokenizer_for_format

        self.device = device
        self.dtype = dtype
        self.model, self.tokenizer = load_model_and_tokenizer_for_format(
            str(model_dir),
            model_format="auto",
            dtype=dtype,
            device=device,
        )
        if use_und_sdpa:
            patch_und_sdpa_attention(self.model)
        self.model.eval()
        self._native_img_cache: OrderedDict[Any, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._native_img_cache_maxsize: int = 32

    def _resolve_size(self, query_img: Image.Image, target_pixels: int = 512 * 512) -> tuple[int, int]:
        from sensenova_u1.models.neo_unify.utils import smart_resize

        merge_size = int(1 / self.model.downsample_ratio)
        factor = self.model.patch_size * merge_size  # 32
        w, h = query_img.size
        rh, rw = smart_resize(h, w, factor=factor, min_pixels=target_pixels, max_pixels=target_pixels)
        return int(rw), int(rh)

    def _compute_noise_scale(self, grid_h: int, grid_w: int, merge_size: int) -> float:
        m = self.model
        noise_scale = float(m.noise_scale)
        if m.noise_scale_mode in ("resolution", "dynamic", "dynamic_sqrt"):
            base = float(m.noise_scale_base_image_seq_len)
            scale = math.sqrt((grid_h * grid_w) / (merge_size ** 2) / base)
            noise_scale = scale * float(m.noise_scale)
            if m.noise_scale_mode == "dynamic_sqrt":
                noise_scale = math.sqrt(noise_scale)
        return min(noise_scale, float(m.noise_scale_max_value))

    def _it2i_prefix_forward(
        self,
        emb: torch.Tensor,
        idx: torch.Tensor,
        mask: dict,
        enable_grad: bool = False,
    ):
        """Run `_it2i_prefix_forward` with optional autograd enabled so gradients flow through KV to `_und`.

        Automatically activates `patch_und_sdpa_attention(self.model)` on `enable_grad=True` paths
        to prevent O(N^2) eager attention OOM on long multi-shot visual prefixes.
        """
        if enable_grad and isinstance(self.model, nn.Module) and not getattr(self.model, "_und_sdpa_patched", False):
            patch_und_sdpa_attention(self.model)
        ctx = torch.enable_grad() if enable_grad else torch.no_grad()
        with ctx:
            if enable_grad and not emb.requires_grad:
                emb = emb.detach().requires_grad_(True)
            return self.model._it2i_prefix_forward(emb, idx, mask)

    def _build_pair_prefix(
        self,
        query_img: Image.Image,
        ref_imgs: Sequence[Image.Image],
        prompt_norm: str,
        image_size_wh: tuple[int, int],
        IMG_START_TOKEN: str = "<img>",
        IMG_END_TOKEN: str = "</img>",
        IMG_CONTEXT_TOKEN: str = "<IMG_CONTEXT>",
        *,
        enable_grad: bool = False,
        same_weight_keep: bool = False,
        null_drop_refs: bool = False,
        prompt_keep: str = DEFAULT_PROMPT_KEEP,
    ) -> dict:
        """Build condition and null/keep prefix KV caches for FIXPOINT / UniFlow.

        - `enable_grad=True`: keeps autograd enabled during prefix encoding and intentionally skips
          in-place `prepare_flash_kv_cache`, allowing `forward_gen`'s out-of-place `torch.cat([past_k, k_cur])`
          path to backpropagate generation losses straight into `_und` linear layers.
        - `same_weight_keep=True`: constructs the keep branch with the exact same system/think prompt
          structure using `prompt_keep` (so no `disable_adapter()` is needed during CGF).
        - `null_drop_refs=True`: feeds only `[query_img]` to the null/keep branch so CGF cleanly isolates
          reference-anchored repair displacement `D = x0([refs, query], c_rep) - x0([query], c_keep)`.
        """
        from sensenova_u1.models.neo_unify.modeling_neo_chat import (
            SYSTEM_MESSAGE_FOR_GEN,
            clear_flash_kv_cache,
            load_image_native,
            prepare_flash_kv_cache,
        )

        m = self.model
        tok = self.tokenizer
        m.img_context_token_id = tok.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        images = list(ref_imgs) + [query_img]

        if len(images) > 1:
            prefix = "".join(f"Image-{i + 1}:<image>\n" for i in range(len(images)))
            full_prompt = prefix + prompt_norm
        else:
            full_prompt = "<image>\n" + prompt_norm

        with torch.no_grad():
            pv_list, ghw_list = [], []
            per_img_min = 512 * 512
            per_img_max = min(1024 * 1024, (4096 * 4096) // len(images))
            img_cache = getattr(self, "_native_img_cache", None)
            img_cache_max = int(getattr(self, "_native_img_cache_maxsize", 32))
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
                        str(self.device),
                        str(self.dtype),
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
                    pv_t = pv.to(device=self.device, dtype=self.dtype)
                    ghw_t = ghw.to(self.device)
                    if c_key is not None and img_cache is not None and img_cache_max > 0:
                        img_cache[c_key] = (pv_t, ghw_t)
                        img_cache.move_to_end(c_key)
                        while len(img_cache) > img_cache_max:
                            img_cache.popitem(last=False)
                pv_list.append(pv_t)
                ghw_list.append(ghw_t)
            pixel_values = torch.cat(pv_list)
            grid_hw = torch.cat(ghw_list)

        if null_drop_refs and len(images) > 1:
            pv_null = pv_list[-1]
            ghw_null = ghw_list[-1]
            n_null_imgs = 1
        else:
            pv_null = pixel_values
            ghw_null = grid_hw
            n_null_imgs = len(images)

        think_content = "<think>\n\n</think>\n\n" + IMG_START_TOKEN
        q_cond = m._build_t2i_query(full_prompt, system_message=SYSTEM_MESSAGE_FOR_GEN, append_text=think_content)

        if same_weight_keep:
            if n_null_imgs > 1:
                null_prefix = "".join(f"Image-{i + 1}:<image>\n" for i in range(n_null_imgs))
                full_keep_prompt = null_prefix + prompt_keep
            else:
                full_keep_prompt = "<image>\n" + prompt_keep
            q_null = m._build_t2i_query(
                full_keep_prompt, system_message=SYSTEM_MESSAGE_FOR_GEN, append_text=think_content
            )
        else:
            q_null = m._build_t2i_query("<image>" * n_null_imgs, append_text=IMG_START_TOKEN)

        for i in range(grid_hw.shape[0]):
            n_tok_i = int(grid_hw[i, 0] * grid_hw[i, 1] * m.downsample_ratio ** 2)
            img_toks = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * n_tok_i + IMG_END_TOKEN
            q_cond = q_cond.replace("<image>", img_toks, 1)

        for i in range(ghw_null.shape[0]):
            n_tok_i = int(ghw_null[i, 0] * ghw_null[i, 1] * m.downsample_ratio ** 2)
            img_toks = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * n_tok_i + IMG_END_TOKEN
            q_null = q_null.replace("<image>", img_toks, 1)

        with torch.no_grad():
            emb_c, idx_c, mask_c = m._build_it2i_inputs(tok, q_cond, pixel_values, grid_hw)
            emb_n, idx_n, mask_n = m._build_it2i_inputs(tok, q_null, pv_null, ghw_null)

            merge_size = int(1 / m.downsample_ratio)
            token_h = image_size_wh[1] // (m.patch_size * merge_size)
            token_w = image_size_wh[0] // (m.patch_size * merge_size)

            idx_img_c = m._build_t2i_image_indexes(token_h, token_w, idx_c[0].max() + 1, device=emb_c.device)
            idx_img_n = m._build_t2i_image_indexes(token_h, token_w, idx_n[0].max() + 1, device=emb_n.device)

        if enable_grad:
            # Build frozen vision/token embeddings under `no_grad` so `enable_input_require_grads()`
            # (gradient checkpointing) cannot trigger leaf-view in-place errors inside `_build_it2i_inputs`,
            # then re-enable `requires_grad=True` on detached embeddings for `_und` LoRA + checkpointing.
            emb_c = emb_c.detach().requires_grad_(True)
            emb_n = emb_n.detach().requires_grad_(True)

        kv_c, _ = self._it2i_prefix_forward(emb_c, idx_c, mask_c, enable_grad=enable_grad)
        kv_n, _ = self._it2i_prefix_forward(emb_n, idx_n, mask_n, enable_grad=enable_grad)

        if enable_grad:
            # Skip in-place Flash KV buffer preallocation so `forward_gen` takes the out-of-place
            # `torch.cat([past_k, k_cur], dim=1)` path with full gradient flow into `_und` K/V projections.
            clear_flash_kv_cache(kv_c)
            clear_flash_kv_cache(kv_n)
        else:
            prepare_flash_kv_cache(kv_c, current_len=token_h * token_w, batch_size=1)
            prepare_flash_kv_cache(kv_n, current_len=token_h * token_w, batch_size=1)

        return {
            "kv_cond": kv_c,
            "kv_null": kv_n,
            "idx_img_cond": idx_img_c,
            "idx_img_null": idx_img_n,
            "token_h": token_h,
            "token_w": token_w,
            "merge_size": merge_size,
            "grid_h": image_size_wh[1] // m.patch_size,
            "grid_w": image_size_wh[0] // m.patch_size,
            "image_size_wh": image_size_wh,
            "grad_enabled": bool(enable_grad),
            "same_weight_keep": bool(same_weight_keep),
            "null_drop_refs": bool(null_drop_refs),
        }

    @torch.no_grad()
    def _step_inputs(self, image_pred: torch.Tensor, t_scalar: torch.Tensor, noise_scale: float, meta: dict):
        m = self.model
        grid_h, grid_w = meta["grid_h"], meta["grid_w"]
        token_h, token_w = meta["token_h"], meta["token_w"]
        merge_size = meta["merge_size"]
        grid_hw = torch.tensor([[grid_h, grid_w]], device=self.device)

        z = m.patchify(image_pred, m.patch_size * merge_size)
        image_input = m.patchify(image_pred, m.patch_size, channel_first=True)
        image_embeds = m.extract_feature(
            image_input.view(grid_h * grid_w, -1),
            gen_model=True,
            grid_hw=grid_hw,
        ).view(1, token_h * token_w, -1)
        t_exp = t_scalar.expand(token_h * token_w)
        ts_emb = m.fm_modules["timestep_embedder"](t_exp).view(1, token_h * token_w, -1)
        if m.add_noise_scale_embedding:
            ns_t = torch.full_like(t_exp, noise_scale / m.noise_scale_max_value)
            ts_emb = ts_emb + m.fm_modules["noise_scale_embedder"](ns_t).view(1, token_h * token_w, -1)
        return image_embeds + ts_emb, z, ts_emb

    @torch.no_grad()
    def compute_cgf_pil(
        self,
        query_img: Image.Image,
        ref_imgs: Sequence[Image.Image],
        prompt_norm: str = "Remove any industrial surface defect on the last image and restore it to normal condition matching the reference images, preserving everything else identically.",
        t_grid_sn: tuple[float, ...] = (0.15, 0.3, 0.5),
        num_noise: int = 2,
        init_mode: str = "pure_noise",
        target_pixels: int = 512 * 512,
        seed: int = 0,
        *,
        same_weight_keep: bool = False,
        null_drop_refs: bool = False,
        prompt_keep: str = DEFAULT_PROMPT_KEEP,
    ) -> CGFOutput:
        """Compute pixel-space CGF directly from SenseNova-U1.5-8B-MoT.

        Note: `t_grid_sn` uses SenseNova's time axis (t=0 pure noise -> t=1 clean data),
        so `t_grid_sn=(0.15, 0.3, 0.5)` corresponds to high-to-mid noise levels where
        1-t in (0.85, 0.7, 0.5).
        """
        m = self.model
        size_wh = self._resolve_size(query_img, target_pixels=target_pixels)
        meta = self._build_pair_prefix(
            query_img,
            ref_imgs,
            prompt_norm,
            size_wh,
            same_weight_keep=same_weight_keep,
            null_drop_refs=null_drop_refs,
            prompt_keep=prompt_keep,
        )
        noise_scale = self._compute_noise_scale(meta["grid_h"], meta["grid_w"], meta["merge_size"])
        x_src = _pil_to_norm_tensor(query_img, size_wh, self.device, self.dtype)

        gen = torch.Generator(self.device).manual_seed(seed)
        H, W = size_wh[1], size_wh[0]
        disp_acc = torch.zeros((1, 3, H, W), device=self.device, dtype=torch.float32)
        amp_acc = torch.zeros((1, H, W), device=self.device, dtype=torch.float32)
        sq_acc = torch.zeros((1,), device=self.device, dtype=torch.float32)
        y0_norm_list: list[torch.Tensor] = []
        y0_null_acc = torch.zeros((1, 3, H, W), device=self.device, dtype=torch.float32)

        attn_mask = {"full_attention": None}
        n_tok = meta["token_h"] * meta["token_w"]
        ps_full = m.patch_size * meta["merge_size"]
        total = len(t_grid_sn) * num_noise

        for t_val in t_grid_sn:
            t_scalar = torch.tensor(float(t_val), device=self.device, dtype=self.dtype)
            one_minus_t = max(1.0 - float(t_val), float(m.config.t_eps))
            for _ in range(num_noise):
                eps_img = noise_scale * torch.randn((1, 3, H, W), device=self.device, dtype=self.dtype, generator=gen)
                if init_mode == "interpolated":
                    img_t = float(t_val) * x_src + (1.0 - float(t_val)) * eps_img
                else:
                    img_t = eps_img

                img_embeds, z, ts_emb = self._step_inputs(img_t, t_scalar, noise_scale, meta)
                v_cond = m._t2i_predict_v(
                    img_embeds, meta["idx_img_cond"], attn_mask, meta["kv_cond"], t_scalar, z,
                    image_token_num=n_tok, timestep_embeddings=ts_emb, image_size=size_wh,
                )
                v_null = m._t2i_predict_v(
                    img_embeds, meta["idx_img_null"], attn_mask, meta["kv_null"], t_scalar, z,
                    image_token_num=n_tok, timestep_embeddings=ts_emb, image_size=size_wh,
                )
                # Direct full-resolution RGB x0 predictions: x_pred = z + (1 - t) * v_pred
                x0_cond = m.unpatchify((z + one_minus_t * v_cond).float(), ps_full, H, W)
                x0_null = m.unpatchify((z + one_minus_t * v_null).float(), ps_full, H, W)
                d = x0_cond - x0_null

                disp_acc += d
                amp_acc += d.norm(dim=1)
                sq_acc += d.flatten(1).pow(2).mean(dim=1)
                y0_norm_list.append(x0_cond)
                y0_null_acc += x0_null

        y0_stack = torch.stack(y0_norm_list, dim=0)
        uncertainty = y0_stack.var(dim=0, unbiased=False).sum(dim=1)
        return CGFOutput(
            displacement=disp_acc / total,
            anomaly_map=amp_acc / total,
            image_score=sq_acc / total,
            uncertainty=uncertainty,
            y0_norm_mean=y0_stack.mean(dim=0),
            y0_null_mean=y0_null_acc / total,
        )

    @torch.no_grad()
    def sample_zero_drift_pil(
        self,
        query_img: Image.Image,
        ref_imgs: Sequence[Image.Image],
        support_mask: torch.Tensor,
        prompt: str,
        num_steps: int = 28,
        cfg_scale: float = 4.0,
        target_pixels: int = 512 * 512,
        seed: int = 0,
        disable_adapter_for_null: bool = True,
        *,
        unclamped: bool = False,
        feather_px: int = 0,
        same_weight_keep: bool = False,
        null_drop_refs: bool = False,
        prompt_keep: str = DEFAULT_PROMPT_KEEP,
    ) -> Image.Image:
        """SenseNova-U1.5 pixel-space Euler ODE with exact zero-drift trajectory projection outside `support_mask`.

        - `feather_px > 0`: applies raised-cosine soft feathering (`feather_mask_cosine`) at the outer
          boundary of `support_mask` to eliminate 0/1 hard-mask seams while keeping exact zero drift
          beyond `feather_px` pixels.
        - `unclamped=True`: disables outside-mask trajectory projection (`img_cur = img_edit`) for
          unconstrained full-image editing/lighting harmony.
        - `same_weight_keep=True`: never calls `disable_adapter()`, using the matched keep prompt branch.
        """
        from contextlib import nullcontext

        m = self.model
        size_wh = self._resolve_size(query_img, target_pixels=target_pixels)
        if same_weight_keep or null_drop_refs:
            meta = self._build_pair_prefix(
                query_img,
                ref_imgs,
                prompt,
                size_wh,
                same_weight_keep=same_weight_keep,
                null_drop_refs=null_drop_refs,
                prompt_keep=prompt_keep,
            )
        else:
            meta = self._build_pair_prefix(query_img, ref_imgs, prompt, size_wh)
        noise_scale = self._compute_noise_scale(meta["grid_h"], meta["grid_w"], meta["merge_size"])
        x_src = _pil_to_norm_tensor(query_img, size_wh, self.device, self.dtype)

        H, W = size_wh[1], size_wh[0]
        mask = support_mask.to(device=self.device, dtype=torch.float32)
        if mask.ndim == 2:
            mask = mask[None, None]
        elif mask.ndim == 3:
            mask = mask[:, None]
        if mask.shape[-2:] != (H, W):
            mask = F.interpolate(mask, size=(H, W), mode="bilinear", align_corners=False)
        mask = mask.clamp(0.0, 1.0)
        if int(feather_px) > 0 and not unclamped:
            mask = feather_mask_cosine(mask, feather_px=int(feather_px))
        mask = mask.to(dtype=self.dtype)

        gen = torch.Generator(self.device).manual_seed(seed)
        init_noise = noise_scale * torch.randn((1, 3, H, W), device=self.device, dtype=self.dtype, generator=gen)
        img_cur = init_noise.clone()

        timesteps = torch.linspace(0.0, 1.0, num_steps + 1, device=self.device)
        timesteps = m._apply_time_schedule(timesteps, meta["token_h"] * meta["token_w"], timestep_shift=3.0)
        attn_mask = {"full_attention": None}
        n_tok = meta["token_h"] * meta["token_w"]
        ps_full = m.patch_size * meta["merge_size"]
        lm_inner = getattr(getattr(m, "language_model", None), "model", None)
        use_disable_null = (not same_weight_keep) and disable_adapter_for_null and lm_inner is not None and hasattr(lm_inner, "disable_adapter")

        for i in range(num_steps):
            t_cur = timesteps[i].to(self.dtype)
            t_nxt = timesteps[i + 1].to(self.dtype)
            img_embeds, z, ts_emb = self._step_inputs(img_cur, t_cur, noise_scale, meta)
            v_cond = m._t2i_predict_v(
                img_embeds, meta["idx_img_cond"], attn_mask, meta["kv_cond"], t_cur, z,
                image_token_num=n_tok, timestep_embeddings=ts_emb, image_size=size_wh,
            )
            if cfg_scale != 1.0:
                null_ctx = lm_inner.disable_adapter() if use_disable_null else nullcontext()
                with null_ctx:
                    v_null = m._t2i_predict_v(
                        img_embeds, meta["idx_img_null"], attn_mask, meta["kv_null"], t_cur, z,
                        image_token_num=n_tok, timestep_embeddings=ts_emb, image_size=size_wh,
                    )
                v_pred = v_null + cfg_scale * (v_cond - v_null)
            else:
                v_pred = v_cond
            z_next = z + (t_nxt - t_cur) * v_pred
            img_edit = m.unpatchify(z_next, ps_full, H, W)
            if unclamped:
                img_cur = img_edit
            else:
                # Exact pixel-space source trajectory projection outside S (at t_nxt=1 -> img_cur == x_src on S^c)
                z_src_nxt = t_nxt * x_src + (1.0 - t_nxt) * init_noise
                img_cur = mask * img_edit + (1.0 - mask) * z_src_nxt

        arr = ((img_cur.float() * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        return Image.fromarray(arr)

    @torch.no_grad()
    def sample_inject_pil(
        self,
        normal_img: Image.Image,
        mask_np: np.ndarray,
        prompt: str,
        num_steps: int = 28,
        cfg_scale: float = 3.5,
        target_pixels: int = 512 * 512,
        seed: int = 0,
        feather_kernel: int | None = None,
        *,
        unclamped: bool = False,
        feather_px: int = 4,
        same_weight_keep: bool = False,
    ) -> Image.Image:
        """Controllable defect injection (`x_n + binary_mask + prompt -> x_a`) with raised-cosine soft feathering.

        - `feather_px=4` (default): applies C1 raised-cosine boundary feathering (`feather_mask_cosine`)
          outside the mask core to remove 0/1 hard-mask seams while guaranteeing exact zero drift beyond
          `feather_px` pixels.
        - `unclamped=True`: disables outside-mask trajectory clamping for free global consistency.
        """
        size_wh = self._resolve_size(normal_img, target_pixels=target_pixels)
        H, W = size_wh[1], size_wh[0]
        supp = torch.from_numpy((np.asarray(mask_np) > 0.5).astype(np.float32))[None, None].to(self.device)
        if supp.shape[-2:] != (H, W):
            supp = (F.interpolate(supp, size=(H, W), mode="nearest") > 0.5).float()
        # Single-rasterization alignment: derive conditioning mask image directly from exact (H, W) `supp`
        m_u8 = (supp[0, 0].detach().cpu().numpy() > 0.5).astype(np.uint8) * 255
        mask_rgb = Image.fromarray(np.stack([m_u8] * 3, axis=-1), mode="RGB")

        if not unclamped:
            if int(feather_px) > 0:
                supp = feather_mask_cosine(supp, feather_px=int(feather_px))
            elif feather_kernel is not None and int(feather_kernel) > 1:
                fk = int(feather_kernel)
                pad = fk // 2
                supp_dil = F.max_pool2d(supp, kernel_size=fk, stride=1, padding=pad)
                supp = torch.maximum(supp, F.avg_pool2d(supp_dil, kernel_size=fk, stride=1, padding=pad))

        return self.sample_zero_drift_pil(
            query_img=normal_img,
            ref_imgs=[mask_rgb],
            support_mask=supp,
            prompt=prompt,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
            target_pixels=target_pixels,
            seed=seed,
            disable_adapter_for_null=not same_weight_keep,
            unclamped=unclamped,
            feather_px=0,  # already feathered above
            same_weight_keep=same_weight_keep,
        )

    @torch.no_grad()
    def generate_und_ids(
        self,
        input_ids: torch.Tensor,
        grid_hw: torch.Tensor,
        eos_token_id: int,
        *,
        pixel_values: torch.Tensor | None = None,
        visual_features: torch.Tensor | None = None,
        max_new_tokens: int = 256,
        do_sample: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.9,
        num_return_sequences: int = 1,
        forbid_token_ids: Sequence[int] | torch.Tensor | None = None,
        return_logprobs: bool = False,
    ) -> list[torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Fast, verified manual KV-cache decoder for SenseNova-U1.5 understanding branch.

        Bypasses `transformers 5.24`'s `generate()` causal-mask mismatch on SenseNova-U1.5's
        custom 3D `thw` indexes (which otherwise collapses decode step >=1 to repeated newlines).
        Prefills the prompt + vision tokens ONCE and decodes `num_return_sequences` responses
        cleanly using `attention_mask={"full_attention": None}` on single-token decode steps.

        - `forbid_token_ids`: optional token IDs masked to `-inf` prior to greedy/sampling selection
          (e.g. `<IMG_CONTEXT>`, `<img>`, `</img>` during DAPO rollouts).
        - `return_logprobs`: when True, returns `(sequences, logprobs)` where each `logprobs[i]`
          is a `[len(sequences[i])]` FP32 tensor of exact behavioral policy log-probabilities.
        """
        from copy import deepcopy
        from transformers.cache_utils import DynamicCache
        from sensenova_u1.models.neo_unify.modeling_qwen3 import create_block_causal_mask

        m = self.model
        lm = m.language_model
        tok = self.tokenizer
        img_ctx_id = getattr(m, "img_context_token_id", None)
        if img_ctx_id is None:
            img_ctx_id = tok.convert_tokens_to_ids("<IMG_CONTEXT>")
            m.img_context_token_id = img_ctx_id
        if getattr(m, "img_start_token_id", None) is None:
            m.img_start_token_id = tok.convert_tokens_to_ids("<img>")

        ids = input_ids.to(self.device)
        indexes = m.get_thw_indexes(ids[0], grid_hw.to(self.device))
        embeds = lm.get_input_embeddings()(ids).detach().clone()

        if visual_features is not None or pixel_values is not None:
            vit = visual_features if visual_features is not None else m.extract_feature(pixel_values.to(self.device, self.dtype), grid_hw=grid_hw.to(self.device))
            B, N, C = embeds.shape
            flat = embeds.reshape(B * N, C)
            selected = ids.reshape(B * N) == img_ctx_id
            if selected.any():
                flat[selected] = vit.reshape(-1, C).to(device=flat.device, dtype=flat.dtype)
            embeds = flat.reshape(B, N, C)

        forbid_ids_t: torch.Tensor | None = None
        if forbid_token_ids is not None:
            if isinstance(forbid_token_ids, torch.Tensor):
                ft = forbid_token_ids.to(device=self.device, dtype=torch.long).reshape(-1)
                ft = ft[ft >= 0]
                if ft.numel() > 0:
                    forbid_ids_t = ft
            else:
                clean_forbid = sorted({int(t) for t in forbid_token_ids if t is not None and int(t) >= 0})
                if clean_forbid:
                    forbid_ids_t = torch.tensor(clean_forbid, device=self.device, dtype=torch.long)

        need_lp = bool(return_logprobs)

        def _sample_next_batch(logits_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
            """Sample next token IDs `[B]` and optional behavioral log-probs `[B]` from `[B, V]` logits."""
            return sample_next_token_with_logprob(
                logits_2d,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                forbid_token_ids=forbid_ids_t,
                compute_logprob=need_lp,
            )

        def _repeat_dynamic_cache(src_cache: Any, batch_size: int) -> Any:
            """Clone `DynamicCache` repeating per-layer K/V tensors along batch dim (no mutation of `src_cache`)."""
            dst = DynamicCache(config=lm.config)
            if hasattr(src_cache, "layers") and src_cache.layers:
                for layer_idx, layer in enumerate(src_cache.layers):
                    k = getattr(layer, "keys", None)
                    v = getattr(layer, "values", None)
                    if k is not None and v is not None:
                        dst.update(
                            k.repeat(batch_size, 1, 1, 1).contiguous(),
                            v.repeat(batch_size, 1, 1, 1).contiguous(),
                            layer_idx,
                        )
                return dst
            if hasattr(src_cache, "key_cache") and src_cache.key_cache:
                for layer_idx, (k, v) in enumerate(zip(src_cache.key_cache, src_cache.value_cache)):
                    dst.update(
                        k.repeat(batch_size, 1, 1, 1).contiguous(),
                        v.repeat(batch_size, 1, 1, 1).contiguous(),
                        layer_idx,
                    )
                return dst
            raise RuntimeError("Unsupported KV cache structure for batched repetition.")

        # Single shared prefill pass (losslessly pass logits_to_keep=1 when supported by lm.forward)
        prefill_cache = DynamicCache(config=lm.config)
        prefill_mask = {"full_attention": create_block_causal_mask(indexes[0]).to(device=embeds.device, dtype=embeds.dtype)}
        prefill_kwargs: dict[str, Any] = {
            "inputs_embeds": embeds,
            "indexes": indexes,
            "attention_mask": prefill_mask,
            "past_key_values": prefill_cache,
            "use_cache": True,
        }
        if lm_supports_logits_to_keep(lm):
            prefill_kwargs["logits_to_keep"] = 1
        out0 = lm(**prefill_kwargs)
        first_logits = out0.logits[0, -1, :]
        base_cur_idx = int(indexes[0].max().item())

        n_seq = max(1, int(num_return_sequences))
        max_steps = max(0, int(max_new_tokens) - 1)

        # Fast parallel batched decode for GRPO/DAPO rollouts (`num_return_sequences > 1` & `do_sample=True`)
        if n_seq > 1 and do_sample:
            try:
                batch_cache = _repeat_dynamic_cache(prefill_cache, n_seq)
                tok_ids, tok_lps = _sample_next_batch(first_logits.unsqueeze(0).expand(n_seq, -1))
                seq_lists: list[list[int]] = [[int(t)] for t in tok_ids.tolist()]
                lp_lists: list[list[float]] = (
                    [[float(lp)] for lp in tok_lps.tolist()] if (need_lp and tok_lps is not None) else []
                )
                finished = tok_ids == eos_token_id
                eos_fill = torch.full((n_seq,), int(eos_token_id), device=self.device, dtype=torch.long)
                cur_idx = base_cur_idx

                for _ in range(max_steps):
                    if bool(finished.all().item()):
                        break
                    cur_idx += 1
                    step_in = torch.where(finished, eos_fill, tok_ids).unsqueeze(1)  # [B, 1]
                    idx_1 = torch.tensor([[cur_idx], [0], [0]], device=self.device, dtype=torch.long)
                    out_s = lm(
                        input_ids=step_in,
                        indexes=idx_1,
                        attention_mask={"full_attention": None},
                        past_key_values=batch_cache,
                        use_cache=True,
                    )
                    next_ids, next_lps = _sample_next_batch(out_s.logits[:, -1, :])
                    next_list = next_ids.tolist()
                    lp_step_list = next_lps.tolist() if (need_lp and next_lps is not None) else None
                    fin_list = finished.tolist()
                    for b_i in range(n_seq):
                        if not fin_list[b_i]:
                            tid = int(next_list[b_i])
                            seq_lists[b_i].append(tid)
                            if lp_step_list is not None:
                                lp_lists[b_i].append(float(lp_step_list[b_i]))
                            if tid == eos_token_id:
                                finished[b_i] = True
                    tok_ids = torch.where(finished, eos_fill, next_ids)

                seqs_out = [torch.tensor(seq, device=self.device, dtype=torch.long) for seq in seq_lists]
                if need_lp:
                    lps_out = [torch.tensor(lps, device=self.device, dtype=torch.float32) for lps in lp_lists]
                    return seqs_out, lps_out
                return seqs_out
            except Exception:
                # Safe automatic fallback to sequential decode using intact `prefill_cache`
                pass

        # Exact sequential path (`num_return_sequences == 1` or fallback)
        results: list[torch.Tensor] = []
        result_lps: list[torch.Tensor] = []
        for seq_i in range(n_seq):
            cache = prefill_cache if seq_i == n_seq - 1 else deepcopy(prefill_cache)
            cur_idx = base_cur_idx
            tok_t, lp_t = _sample_next_batch(first_logits.unsqueeze(0))
            tok_id = int(tok_t.item())
            gen_ids: list[int] = [tok_id]
            gen_lps: list[float] = [float(lp_t.item())] if (need_lp and lp_t is not None) else []
            if tok_id != eos_token_id:
                for _ in range(max_steps):
                    cur_idx += 1
                    nxt_t = torch.tensor([[tok_id]], device=self.device, dtype=torch.long)
                    idx_1 = torch.tensor([[cur_idx], [0], [0]], device=self.device, dtype=torch.long)
                    out_s = lm(
                        input_ids=nxt_t,
                        indexes=idx_1,
                        attention_mask={"full_attention": None},
                        past_key_values=cache,
                        use_cache=True,
                    )
                    tok_t, lp_t = _sample_next_batch(out_s.logits[0, -1, :].unsqueeze(0))
                    tok_id = int(tok_t.item())
                    gen_ids.append(tok_id)
                    if need_lp and lp_t is not None:
                        gen_lps.append(float(lp_t.item()))
                    if tok_id == eos_token_id:
                        break
            results.append(torch.tensor(gen_ids, device=self.device, dtype=torch.long))
            if need_lp:
                result_lps.append(torch.tensor(gen_lps, device=self.device, dtype=torch.float32))
        if need_lp:
            return results, result_lps
        return results
