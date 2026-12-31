"""CPU unit tests for Track 1 UniFlow core engine upgrades (#42).

Verifies:
  1. `SenseNovaNativeRuler` v2:
     - `feature_source="premerge_vit"` extracts 16px translation-invariant features BEFORE 2D-RoPE
       and BEFORE 2x2 merge (`768² -> 48×48`, `896² -> 56×56`).
     - `_und` shallow/mid path wraps `<img>...</img>`, passes explicit `create_block_causal_mask`
       (bidirectional inside image block, never `attention_mask=None`), and early-stops right after
       `max(layers)` with zero leaked hooks.
     - `feature_source="hybrid_shallow"` fuses multi-scale `premerge_vit` + shallow `_und` grids.
     - Soft positional prior `d_ij = 1 - cos + pos_gamma * ||u_i - u_j||^2`, ref ID metadata, and
       128-dim `NativeMetricProj` checkpoint save/load.
  2. Same-weight reference-anchored CGF (`same_weight_keep=True`, `null_drop_refs=True`):
     - NEVER calls `disable_adapter()`.
     - Fuses `[cond, keep]` into a single `2K` batched `_t2i_predict_v` call with exact parity
       against `combine_2k=False` and sequential fallback.
     - Returns `FastCGFOutput` (subclass of `CGFOutput`) with `dir_coherence` (`||E[D]|| / (E[||D||]+eps)`)
       and `delta_h_gen` (`[H_t, W_t, D]`).
  3. Differentiable `_und` prefill (`enable_grad=True`):
     - Skips in-place Flash KV cache so gradients from generation loss flow back through KV tensors
       into `_und` K/V linear weights; `enable_grad=False` preserves default no-grad + Flash cache.
  4. Soft raised-cosine feathering (`feather_mask_cosine`, `feather_px=4`) and `unclamped=True/False`
     on `sample_zero_drift_pil` and `sample_inject_pil`.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

from iadu.fixpoint.cgf import CGFOutput
from iadu.fixpoint.fast_cgf import FastCGFOutput, compute_cgf_batched
from iadu.fixpoint.radio_comparator import (
    FrozenGeometricRuler,
    NativeMetricProj,
    SenseNovaNativeRuler,
)
from iadu.fixpoint.sensenova_adapter import (
    DEFAULT_PROMPT_KEEP,
    SenseNovaFixpointAdapter,
    _ensure_sensenova_on_path,
    feather_mask_cosine,
    patch_und_sdpa_attention,
    sample_next_token_with_logprob,
    sdpa_und_attention_forward,
)


# ---------------------------------------------------------------------------
# 1. SenseNovaNativeRuler v2 (premerge_vit, <img> wrap + block-causal + early stop,
#    hybrid_shallow, soft positional prior, NativeMetricProj)
# ---------------------------------------------------------------------------


class _MockNeoEmbeddings(nn.Module):
    """Mirrors `NEOVisionEmbeddings`: Conv2d(3, C, 16, 16) + gelu + absolute 2D-RoPE + 2x2 merge."""

    def __init__(self, patch_size: int = 16, embed_dim: int = 32, llm_dim: int = 48):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.llm_embed_dim = llm_dim
        self.downsample_factor = 2
        self.patch_embedding = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.dense_embedding = nn.Conv2d(embed_dim, llm_dim, kernel_size=2, stride=2, bias=False)
        self.gelu = nn.GELU()
        self.rope_called_count = 0

    def forward(self, pixel_values: torch.Tensor, grid_hw: torch.Tensor) -> torch.Tensor:
        self.rope_called_count += 1
        pv = pixel_values.view(-1, 3, self.patch_size, self.patch_size)
        pe = self.gelu(self.patch_embedding(pv)).view(-1, self.embed_dim)
        # Position-dependent perturbation simulating absolute 2D-RoPE rotation
        pos = torch.arange(pe.shape[0], device=pe.device, dtype=pe.dtype).unsqueeze(1) * 0.01
        pe = pe * torch.cos(pos) + torch.sin(pos)
        out_list = []
        cur = 0
        for i in range(grid_hw.shape[0]):
            gh, gw = int(grid_hw[i, 0]), int(grid_hw[i, 1])
            grid = pe[cur : cur + gh * gw].view(1, gh, gw, self.embed_dim).permute(0, 3, 1, 2)
            merged = self.dense_embedding(grid).permute(0, 2, 3, 1).reshape(-1, self.llm_embed_dim)
            out_list.append(merged)
            cur += gh * gw
        return torch.cat(out_list, dim=0)


class _MockNeoVisionStem(nn.Module):
    def __init__(self, patch_size: int = 16, embed_dim: int = 32, llm_dim: int = 48):
        super().__init__()
        self.embeddings = _MockNeoEmbeddings(patch_size=patch_size, embed_dim=embed_dim, llm_dim=llm_dim)

    def forward(self, pixel_values, output_hidden_states=False, return_dict=True, grid_hw=None):
        return SimpleNamespace(last_hidden_state=self.embeddings(pixel_values, grid_hw=grid_hw))


class _CountingLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lin = nn.Linear(dim, dim, bias=False)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return x + 0.05 * torch.tanh(self.lin(x))


class _MockNeoUndLM(nn.Module):
    def __init__(self, dim: int = 48, num_layers: int = 20):
        super().__init__()
        self.embed_tokens = nn.Embedding(16, dim)
        self.layers = nn.ModuleList([_CountingLayer(dim) for _ in range(num_layers)])
        self.last_seq_len: int | None = None
        self.last_attention_mask: dict | None = None
        self.last_indexes: torch.Tensor | None = None

    def forward(self, inputs_embeds, indexes=None, attention_mask=None, use_cache=False):
        self.last_seq_len = int(inputs_embeds.shape[1])
        self.last_attention_mask = attention_mask
        self.last_indexes = indexes
        h = inputs_embeds
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(last_hidden_state=h, past_key_values=None)


def _make_mock_neo_v2(patch_size: int = 16, embed_dim: int = 32, llm_dim: int = 48, num_layers: int = 20):
    lm_inner = _MockNeoUndLM(dim=llm_dim, num_layers=num_layers)
    lm_wrap = SimpleNamespace(
        model=lm_inner,
        get_input_embeddings=lambda: lm_inner.embed_tokens,
    )
    tok = SimpleNamespace(convert_tokens_to_ids=lambda s: {"<img>": 2, "</img>": 3}.get(s, -1))
    model = SimpleNamespace(
        patch_size=patch_size,
        downsample_ratio=0.5,
        vision_model=_MockNeoVisionStem(patch_size=patch_size, embed_dim=embed_dim, llm_dim=llm_dim),
        language_model=lm_wrap,
    )
    return SimpleNamespace(model=model, tokenizer=tok, device="cpu", dtype=torch.float32)


def test_sensenova_native_ruler_v2_premerge_shapes_and_translation_invariance():
    torch.manual_seed(0)
    adapter = _make_mock_neo_v2(patch_size=16, embed_dim=32, llm_dim=48, num_layers=6)
    ruler = SenseNovaNativeRuler(adapter, feature_source="premerge_vit")
    assert ruler.patch_size == 16

    # Verify exact high-density shapes at 768² -> 48×48 and 896² -> 56×56 (16px pre-merge!)
    g768 = ruler.extract_patch_grid(torch.rand(1, 3, 768, 768))
    g896 = ruler.extract_patch_grid(torch.rand(1, 3, 896, 896))
    assert len(g768) == 1 and g768[0].shape == (1, 32, 48, 48)
    assert len(g896) == 1 and g896[0].shape == (1, 32, 56, 56)
    # 2D-RoPE embeddings.forward was NEVER invoked in premerge_vit mode!
    assert adapter.model.vision_model.embeddings.rope_called_count == 0

    # Strict translation invariance: shifting an image by 16px (1 patch) shifts features identically!
    img = torch.rand(1, 3, 128, 128)
    shifted = torch.roll(img, shifts=(16, 32), dims=(2, 3))
    f_orig = ruler.extract_patch_grid(img)[0]
    f_shift = ruler.extract_patch_grid(shifted)[0]
    assert torch.allclose(f_shift, torch.roll(f_orig, shifts=(1, 2), dims=(2, 3)), atol=1e-5)


def test_sensenova_native_ruler_v2_img_wrap_block_causal_mask_early_stop_and_hybrid():
    torch.manual_seed(1)
    adapter = _make_mock_neo_v2(patch_size=16, embed_dim=32, llm_dim=48, num_layers=20)
    lm_inner = adapter.model.language_model.model

    ruler = SenseNovaNativeRuler(
        adapter,
        feature_source="hybrid_shallow",
        layers=(2, 6, 10, 14),
        early_stop=True,
    )
    x = torch.rand(1, 3, 128, 128)  # premerge: 8x8; merged _und: 4x4 (n_tok=16)
    grids = ruler.extract_patch_grid(x)

    # 1 premerge_vit grid (8x8, 32d) + 4 shallow _und grids (4x4, 48d)
    assert len(grids) == 5
    assert grids[0].shape == (1, 32, 8, 8)
    assert all(g.shape == (1, 48, 4, 4) for g in grids[1:])

    # Verify <img>...</img> wrapping (n_tok + 2 = 18 tokens) and explicit block-causal mask!
    assert lm_inner.last_seq_len == 18
    assert lm_inner.last_attention_mask is not None and "full_attention" in lm_inner.last_attention_mask
    bmask = lm_inner.last_attention_mask["full_attention"]
    assert bmask is not None and bmask.shape == (1, 1, 18, 18)
    # Inside image block [1:17], attention is 100% bidirectional (0.0 everywhere, NOT causal -inf!)
    assert (bmask[0, 0, 1:17, 1:17] == 0.0).all()
    # Leading <img> (pos 0) cannot attend to image tokens or </img>
    assert torch.isinf(bmask[0, 0, 0, 1:]).all()
    # Trailing </img> (pos 17) can attend to everything
    assert (bmask[0, 0, 17, :] == 0.0).all()

    # Early stop: layers 0..14 ran once, layers 15..19 ran ZERO times, and all hooks were removed!
    assert all(lm_inner.layers[i].calls == 1 for i in range(15))
    assert all(lm_inner.layers[i].calls == 0 for i in range(15, 20))
    assert all(len(layer._forward_hooks) == 0 for layer in lm_inner.layers)

    # Multi-scale `compare_with_bank` fuses cleanly to the finest 8x8 resolution
    ref = torch.full((1, 3, 128, 128), 0.4)
    q = ref.clone()
    q[:, :, 32:48, 32:48] = 0.95  # localized 16x16 defect at (2, 2) on 8x8 grid
    bank = ruler.encode_reference_bank(ref)
    res = ruler.compare_with_bank(q, bank)
    assert res.anomaly_map.shape == (1, 8, 8)
    assert res.anomaly_map[0, 2, 2].item() > 5.0 * max(res.anomaly_map[0, 6, 6].item(), 1e-4)


def test_sensenova_native_ruler_v2_pos_prior_ref_ids_and_metric_proj(tmp_path: Path):
    torch.manual_seed(2)
    adapter = _make_mock_neo_v2(patch_size=16, embed_dim=32, llm_dim=48, num_layers=6)

    # Save & reload 128-dim NativeMetricProj checkpoint
    proj = NativeMetricProj(in_dim=32, out_dim=128)
    ckpt_path = tmp_path / "native_proj.pt"
    torch.save({"state_dict": proj.state_dict(), "in_dim": 32, "out_dim": 128}, ckpt_path)

    ruler = FrozenGeometricRuler(
        "sensenova_native",
        adapter=adapter,
        feature_source="premerge_vit",
        pos_gamma=0.0,
        metric_proj=ckpt_path,
        device="cpu",
        dtype=torch.float32,
    )
    # Build two references with a distinctive bright patch at top-left (0, 0)
    ref0 = torch.full((1, 3, 64, 64), 0.2)
    ref0[:, :, 0:16, 0:16] = 0.9
    ref1 = torch.full((1, 3, 64, 64), 0.2)
    bank = ruler.encode_reference_bank(torch.cat([ref0, ref1], dim=0), ref_ids=[10, 20])
    assert bank[0].shape == (2 * 4 * 4, 128)  # 128-dim projected bank!
    assert torch.equal(bank[0]._ref_ids[:16], torch.full((16,), 10, dtype=torch.long))
    assert torch.equal(bank[0]._ref_ids[16:], torch.full((16,), 20, dtype=torch.long))

    # Query has the EXACT SAME bright patch, but relocated to bottom-right corner (3, 3)!
    q_shifted = torch.full((1, 3, 64, 64), 0.2)
    q_shifted[:, :, 48:64, 48:64] = 0.9

    res_global = ruler.compare_with_bank(q_shifted, bank, pos_gamma=0.0)
    res_pos = ruler.compare_with_bank(q_shifted, bank, pos_gamma=1.5)
    # Global NN (gamma=0) matches relocated patch perfectly (~0); soft positional prior penalizes displacement!
    assert res_global.anomaly_map[0, 3, 3].item() < 1e-4
    assert res_pos.anomaly_map[0, 3, 3].item() > 0.3


# ---------------------------------------------------------------------------
# 2. Same-weight keep 2K batched CGF + delta_h_gen + dir_coherence
# ---------------------------------------------------------------------------


class _MockKVLayerV2:
    def __init__(self, prefix_len: int, tag: float):
        self.keys = torch.full((1, 2, prefix_len, 4), tag)
        self.values = torch.full((1, 2, prefix_len, 4), tag)
        self.flash_prefix_len = prefix_len
        self.flash_total_len = prefix_len
        self.flash_k_cache = None
        self.flash_v_cache = None


class _MockKVCacheV2:
    def __init__(self, prefix_len: int, tag: float, x_src_z: torch.Tensor, x_target: torch.Tensor):
        self.layers = [_MockKVLayerV2(prefix_len, tag=tag)]
        self.x_src_z = x_src_z
        self.x_target = x_target


class _MockNormMotGen(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _MockUniFlowModel:
    def __init__(self, patch_size: int = 4, downsample_ratio: float = 0.5, fail_on_2k: bool = False, fail_on_batch: bool = False):
        self.patch_size = patch_size
        self.downsample_ratio = downsample_ratio
        self.config = SimpleNamespace(t_eps=0.05)
        self.add_noise_scale_embedding = True
        self.noise_scale = 1.0
        self.noise_scale_mode = "fixed"
        self.noise_scale_base_image_seq_len = 64
        self.noise_scale_max_value = 16.0
        self.fail_on_2k = fail_on_2k
        self.fail_on_batch = fail_on_batch
        self.predict_calls: list[int] = []
        self.disable_adapter_calls = 0

        ps_full = patch_size * int(1 / downsample_ratio)
        self._dim = ps_full * ps_full * 3
        self.fm_modules = {
            "timestep_embedder": lambda t_exp: t_exp.unsqueeze(-1).expand(-1, self._dim) * 0.2,
            "noise_scale_embedder": lambda ns_t: ns_t.unsqueeze(-1).expand(-1, self._dim) * 0.1,
        }

        parent = self
        norm_mot_gen = _MockNormMotGen()

        class _InnerLM:
            def __init__(self_inner):
                self_inner.norm_mot_gen = norm_mot_gen

            @contextmanager
            def disable_adapter(self_inner):
                parent.disable_adapter_calls += 1
                yield

        self.language_model = SimpleNamespace(model=_InnerLM())

    def patchify(self, images: torch.Tensor, patch_size: int, channel_first: bool = False) -> torch.Tensor:
        h, w = images.shape[2] // patch_size, images.shape[3] // patch_size
        x = images.reshape(images.shape[0], 3, h, patch_size, w, patch_size)
        x = torch.einsum("nchpwq->nhwcpq", x) if channel_first else torch.einsum("nchpwq->nhwpqc", x)
        return x.reshape(images.shape[0], h * w, patch_size * patch_size * 3)

    def unpatchify(self, x: torch.Tensor, patch_size: int, h: int, w: int) -> torch.Tensor:
        gh, gw = h // patch_size, w // patch_size
        x = x.reshape(x.shape[0], gh, gw, patch_size, patch_size, 3)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], 3, gh * patch_size, gw * patch_size)

    def extract_feature(self, pixel_values: torch.Tensor, gen_model: bool = False, grid_hw: torch.Tensor | None = None):
        k = int(grid_hw.shape[0])
        gh, gw = int(grid_hw[0, 0]), int(grid_hw[0, 1])
        ms = int(1 / self.downsample_ratio)
        th, tw = gh // ms, gw // ms
        x = pixel_values.reshape(k, th, ms, tw, ms, -1).mean(dim=(2, 4)).reshape(k * th * tw, -1)
        if x.shape[-1] < self._dim:
            reps = (self._dim + x.shape[-1] - 1) // x.shape[-1]
            x = x.repeat(1, reps)[:, : self._dim]
        return x[:, : self._dim]

    def _branch_predict(self, cache: _MockKVCacheV2, emb: torch.Tensor, z: torch.Tensor, t: torch.Tensor):
        layer = cache.layers[0]
        src_k = layer.flash_k_cache if layer.flash_k_cache is not None else layer.keys
        tag = float(src_k[0, 0, 0, 0].item())
        h_gen = emb + tag * (cache.x_target - cache.x_src_z)
        x_pred = cache.x_src_z + tag * (cache.x_target - cache.x_src_z) + 0.01 * emb
        denom = (1.0 - t).clamp_min(self.config.t_eps)
        return (x_pred - z) / denom, h_gen

    def _t2i_predict_v(self, input_embeds, indexes_image, attn_mask, past_key_values, t, z, image_token_num, timestep_embeddings=None, image_size=None):
        bsz = int(input_embeds.shape[0])
        self.predict_calls.append(bsz)
        if hasattr(past_key_values, "branches"):
            if self.fail_on_2k:
                raise RuntimeError("Simulated 2K OOM")
            k = bsz // 2
            e_c, e_n = input_embeds.chunk(2, dim=0)
            z_c, z_n = z.chunk(2, dim=0)
            t_c, t_n = t.chunk(2, dim=0)
            v_c, h_c = self._branch_predict(past_key_values.branches[0], e_c, z_c, t_c)
            v_n, h_n = self._branch_predict(past_key_values.branches[1], e_n, z_n, t_n)
            # Trigger `norm_mot_gen` hook with combined [2K, n_tok, D] hidden states
            self.language_model.model.norm_mot_gen(torch.cat([h_c, h_n], dim=0))
            return torch.cat([v_c, v_n], dim=0)
        if self.fail_on_batch and bsz > 1:
            raise RuntimeError("Simulated K-batch OOM")
        v, h = self._branch_predict(past_key_values, input_embeds, z, t)
        self.language_model.model.norm_mot_gen(h)
        return v


class _MockUniFlowAdapter:
    def __init__(self, size: int = 32, fail_on_2k: bool = False, fail_on_batch: bool = False):
        self.device = "cpu"
        self.dtype = torch.float32
        self.size = size
        self.model = _MockUniFlowModel(fail_on_2k=fail_on_2k, fail_on_batch=fail_on_batch)
        self.last_prefix_kwargs: dict | None = None

    def _resolve_size(self, query_img, target_pixels=512 * 512):
        return (self.size, self.size)

    def _compute_noise_scale(self, grid_h, grid_w, merge_size):
        return 1.0

    def _build_pair_prefix(
        self, query_img, ref_imgs, prompt_norm, image_size_wh, *,
        same_weight_keep: bool = False, null_drop_refs: bool = False, prompt_keep: str = DEFAULT_PROMPT_KEEP,
    ):
        self.last_prefix_kwargs = {
            "same_weight_keep": same_weight_keep,
            "null_drop_refs": null_drop_refs,
            "prompt_keep": prompt_keep,
        }
        m = self.model
        w, h = image_size_wh
        ms = int(1 / m.downsample_ratio)
        th, tw = h // (m.patch_size * ms), w // (m.patch_size * ms)
        ps_full = m.patch_size * ms
        q_t = torch.from_numpy((np.array(query_img.resize((w, h), Image.NEAREST), dtype=np.float32) / 255.0 - 0.5) / 0.5).permute(2, 0, 1).unsqueeze(0)
        r_t = torch.from_numpy((np.array(ref_imgs[0].resize((w, h), Image.NEAREST), dtype=np.float32) / 255.0 - 0.5) / 0.5).permute(2, 0, 1).unsqueeze(0)
        xz = m.patchify(q_t, ps_full)
        rz = m.patchify(r_t, ps_full)
        kv_c = _MockKVCacheV2(prefix_len=8, tag=1.0, x_src_z=xz, x_target=rz)
        kv_n = _MockKVCacheV2(prefix_len=4 if null_drop_refs else 8, tag=0.0, x_src_z=xz, x_target=xz)
        return {
            "kv_cond": kv_c,
            "kv_null": kv_n,
            "idx_img_cond": torch.zeros((3, th * tw), dtype=torch.long),
            "idx_img_null": torch.zeros((3, th * tw), dtype=torch.long),
            "token_h": th,
            "token_w": tw,
            "merge_size": ms,
            "grid_h": h // m.patch_size,
            "grid_w": w // m.patch_size,
            "image_size_wh": image_size_wh,
            "same_weight_keep": same_weight_keep,
            "null_drop_refs": null_drop_refs,
        }

    def _step_inputs(self, image_pred, t_scalar, noise_scale, meta):
        m = self.model
        gh, gw, th, tw, ms = meta["grid_h"], meta["grid_w"], meta["token_h"], meta["token_w"], meta["merge_size"]
        z = m.patchify(image_pred, m.patch_size * ms)
        img_in = m.patchify(image_pred, m.patch_size, channel_first=True)
        emb = m.extract_feature(img_in.view(gh * gw, -1), gen_model=True, grid_hw=torch.tensor([[gh, gw]])).view(1, th * tw, -1)
        t_exp = t_scalar.expand(th * tw)
        ts = m.fm_modules["timestep_embedder"](t_exp).view(1, th * tw, -1) + m.fm_modules["noise_scale_embedder"](
            torch.full_like(t_exp, noise_scale / m.noise_scale_max_value)
        ).view(1, th * tw, -1)
        return emb + ts, z, ts


def test_same_weight_keep_2k_batched_no_disable_adapter_and_hidden_diff():
    ref_arr = np.full((32, 32, 3), 120, dtype=np.uint8)
    anom_arr = ref_arr.copy()
    anom_arr[8:16, 8:16] = np.array([250, 20, 20], dtype=np.uint8)
    ref_pil = Image.fromarray(ref_arr)
    anom_pil = Image.fromarray(anom_arr)

    ad_2k = _MockUniFlowAdapter(size=32)
    ad_2xK = _MockUniFlowAdapter(size=32, fail_on_2k=True)
    ad_seq = _MockUniFlowAdapter(size=32, fail_on_2k=True, fail_on_batch=True)

    st_2k, st_2xK, st_seq = {}, {}, {}
    out_2k = compute_cgf_batched(
        ad_2k, anom_pil, [ref_pil],
        t_grid_sn=(0.25, 0.45, 0.65), num_noise=2, seed=7,
        same_weight_keep=True, null_drop_refs=True, return_gen_hidden=True,
        out_stats=st_2k,
    )
    out_2xK = compute_cgf_batched(
        ad_2xK, anom_pil, [ref_pil],
        t_grid_sn=(0.25, 0.45, 0.65), num_noise=2, seed=7,
        same_weight_keep=True, null_drop_refs=True, return_gen_hidden=True,
        out_stats=st_2xK,
    )
    out_seq = compute_cgf_batched(
        ad_seq, anom_pil, [ref_pil],
        t_grid_sn=(0.25, 0.45, 0.65), num_noise=2, seed=7,
        same_weight_keep=True, null_drop_refs=True, return_gen_hidden=True,
        out_stats=st_seq,
    )

    # 1. `disable_adapter()` NEVER called in any path under `same_weight_keep=True`!
    assert ad_2k.model.disable_adapter_calls == 0
    assert ad_2xK.model.disable_adapter_calls == 0
    assert ad_seq.model.disable_adapter_calls == 0
    assert ad_2k.last_prefix_kwargs["same_weight_keep"] is True
    assert ad_2k.last_prefix_kwargs["null_drop_refs"] is True

    # 2. Single 2K=12 batched `_t2i_predict_v` call succeeded!
    assert st_2k["used_2k_batched"] is True and ad_2k.model.predict_calls == [12]
    assert st_2xK["used_2k_batched"] is False and st_2xK["used_batched"] is True
    assert st_seq["used_batched"] is False

    # 3. Return type is backward-compatible `FastCGFOutput(CGFOutput)` with `dir_coherence` & `delta_h_gen`
    assert isinstance(out_2k, CGFOutput) and isinstance(out_2k, FastCGFOutput)
    assert out_2k.dir_coherence is not None and out_2k.dir_coherence.shape == (1, 32, 32)
    assert out_2k.dir_coherence[0, 8:16, 8:16].mean().item() > 0.99  # consistent defect direction!
    assert out_2k.delta_h_gen is not None and out_2k.delta_h_gen.shape == (4, 4, ad_2k.model._dim)
    assert out_2k.delta_h_gen[1, 1].abs().sum().item() > 1.0  # non-zero hidden diff on defect token (1,1)
    assert out_2k.delta_h_gen[3, 3].abs().sum().item() < 1e-5  # zero hidden diff on clean token (3,3)

    # 4. Exact numerical parity across 2K batched, 2×K batched, and sequential fallback!
    for other in (out_2xK, out_seq):
        assert torch.allclose(out_2k.displacement, other.displacement, atol=1e-5)
        assert torch.allclose(out_2k.anomaly_map, other.anomaly_map, atol=1e-5)
        assert torch.allclose(out_2k.dir_coherence, other.dir_coherence, atol=1e-5)
        assert torch.allclose(out_2k.delta_h_gen, other.delta_h_gen, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Differentiable `_und` Prefill (`enable_grad=True` -> KV -> `_und` weights)
# ---------------------------------------------------------------------------


def test_differentiable_und_prefill_kv_gradient_flow():
    """Verify `_it2i_prefix_forward(enable_grad=True)` flows generation loss grads through KV into `_und`."""
    torch.manual_seed(3)
    k_proj_und = nn.Linear(8, 8, bias=False)
    v_proj_und = nn.Linear(8, 8, bias=False)

    class _DiffKVLayer:
        def __init__(self, k: torch.Tensor, v: torch.Tensor):
            self.keys = k    # [1, H, S, D]
            self.values = v  # [1, H, S, D]
            self.flash_k_cache = None
            self.flash_v_cache = None

    class _DiffKVCache:
        def __init__(self, k: torch.Tensor, v: torch.Tensor):
            self.layers = [_DiffKVLayer(k, v)]

    class _MockPrefixModel:
        def _it2i_prefix_forward(self, emb, idx, mask):
            k = k_proj_und(emb).view(1, 2, emb.shape[1], 4)
            v = v_proj_und(emb).view(1, 2, emb.shape[1], 4)
            return _DiffKVCache(k, v), emb

    adapter_stub = SenseNovaFixpointAdapter.__new__(SenseNovaFixpointAdapter)
    adapter_stub.model = _MockPrefixModel()
    adapter_stub.device = "cpu"
    adapter_stub.dtype = torch.float32

    emb = torch.randn(1, 6, 8)
    idx = torch.zeros((3, 6), dtype=torch.long)
    mask = {"full_attention": None}

    # Default `enable_grad=False`: KV tensors do NOT require grad (backward compatible)
    kv_nograd, _ = adapter_stub._it2i_prefix_forward(emb, idx, mask, enable_grad=False)
    assert not kv_nograd.layers[0].keys.requires_grad
    assert not kv_nograd.layers[0].values.requires_grad

    # `enable_grad=True`: KV tensors carry live autograd graph and out-of-place `torch.cat` (no Flash cache)
    # backpropagates generation loss straight into `_und`'s K/V projections!
    kv_grad, _ = adapter_stub._it2i_prefix_forward(emb, idx, mask, enable_grad=True)
    layer = kv_grad.layers[0]
    assert layer.flash_k_cache is None and layer.flash_v_cache is None
    assert layer.keys.requires_grad and layer.values.requires_grad

    # Simulate `modeling_qwen3.py:718-727` out-of-place `torch.cat([past_k, k_cur], dim=1)`
    k_cur = torch.randn(1, 4, 2, 4)
    v_cur = torch.randn(1, 4, 2, 4)
    k_cat = torch.cat([layer.keys.transpose(1, 2).contiguous(), k_cur], dim=1)
    v_cat = torch.cat([layer.values.transpose(1, 2).contiguous(), v_cur], dim=1)
    gen_loss = (k_cat.pow(2).mean() + v_cat.pow(2).mean())
    gen_loss.backward()

    assert k_proj_und.weight.grad is not None and k_proj_und.weight.grad.abs().sum().item() > 0.0
    assert v_proj_und.weight.grad is not None and v_proj_und.weight.grad.abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# 4. Cosine Soft Feathering (`feather_px=4`) & `unclamped` Sampling
# ---------------------------------------------------------------------------


def test_cosine_feather_mask_and_unclamped_sampling():
    # 1. Verify exact raised-cosine profile of `feather_mask_cosine`
    m = torch.zeros(1, 1, 32, 32)
    m[:, :, 12:20, 12:20] = 1.0
    f4 = feather_mask_cosine(m, feather_px=4)
    # Core strictly 1.0
    assert (f4[0, 0, 12:20, 12:20] == 1.0).all()
    # 1px, 2px, 3px outside core strictly decreasing cosine taper in (0, 1):
    # cos(pi*1/4)=0.707 -> 0.8536; cos(pi*2/4)=0 -> 0.5; cos(pi*3/4)=-0.707 -> 0.1464
    assert f4[0, 0, 11, 15].item() == pytest.approx(0.5 * (1.0 + np.cos(np.pi * 1.0 / 4.0)), abs=1e-4)
    assert f4[0, 0, 10, 15].item() == pytest.approx(0.5, abs=1e-4)
    assert f4[0, 0, 9, 15].item() == pytest.approx(0.5 * (1.0 + np.cos(np.pi * 3.0 / 4.0)), abs=1e-4)
    # Beyond feather_px (>= 4px away): exact 0.0 (zero-drift background!)
    assert f4[0, 0, 8, 15].item() == 0.0
    assert (f4[0, 0, :8, :] == 0.0).all()
    # feather_px=0 leaves binary mask untouched
    assert torch.equal(feather_mask_cosine(m, feather_px=0), m)

    # 2. Verify `sample_zero_drift_pil` and `sample_inject_pil` with `feather_px` vs `unclamped=True`
    stub = SenseNovaFixpointAdapter.__new__(SenseNovaFixpointAdapter)
    stub.device = "cpu"
    stub.dtype = torch.float32
    mock_u = _MockUniFlowAdapter(size=32)
    stub.model = mock_u.model
    stub.model._apply_time_schedule = lambda ts, seq_len, timestep_shift=3.0: ts
    stub._resolve_size = mock_u._resolve_size
    stub._compute_noise_scale = mock_u._compute_noise_scale
    stub._step_inputs = mock_u._step_inputs

    # Make mock velocity push the ENTIRE image strongly toward white (+1.0) so we can distinguish clamped vs unclamped
    def _build_white_target_prefix(query_img, ref_imgs, prompt_norm, image_size_wh, **kwargs):
        meta = mock_u._build_pair_prefix(query_img, ref_imgs, prompt_norm, image_size_wh, **kwargs)
        white = torch.ones_like(meta["kv_cond"].x_src_z)
        meta["kv_cond"].x_target = white
        return meta

    stub._build_pair_prefix = _build_white_target_prefix

    src_arr = np.full((32, 32, 3), 60, dtype=np.uint8)
    src_pil = Image.fromarray(src_arr)
    mask_np = np.zeros((32, 32), dtype=np.float32)
    mask_np[12:20, 12:20] = 1.0

    # Clamped with cosine feather_px=4 + same_weight_keep=True
    out_clamped = stub.sample_inject_pil(
        src_pil, mask_np, prompt="inject", num_steps=4, cfg_scale=2.0, seed=0,
        feather_px=4, unclamped=False, same_weight_keep=True,
    )
    arr_c = np.array(out_clamped)
    # Far outside (>= 4px from mask): exact 0 drift!
    assert np.array_equal(arr_c[:7, :7], src_arr[:7, :7])
    # Inside core: shifted strongly brighter toward white!
    assert arr_c[14:18, 14:18].mean() > src_arr[14:18, 14:18].mean() + 40.0
    # Same-weight keep NEVER called disable_adapter!
    assert stub.model.disable_adapter_calls == 0

    # Unclamped=True: pixels far outside mask ARE allowed to move (no trajectory clamping!)
    out_unclamped = stub.sample_inject_pil(
        src_pil, mask_np, prompt="inject", num_steps=4, cfg_scale=2.0, seed=0,
        feather_px=4, unclamped=True, same_weight_keep=True,
    )
    arr_u = np.array(out_unclamped)
    assert arr_u[:7, :7].mean() > src_arr[:7, :7].mean() + 40.0


# ---------------------------------------------------------------------------
# 5. P0-1: `_und` SDPA Attention Patch (`patch_und_sdpa_attention`)
# ---------------------------------------------------------------------------


def test_patch_und_sdpa_attention_block_causal_fwd_bwd_equivalence():
    """Verify SDPA matches eager `_und` on 4D block-causal mask (forward + backward, FP32 & BF16)."""
    sensenova_repo = Path(__file__).resolve().parents[2] / "refs" / "SenseNova-U1"
    if not (sensenova_repo / "src").is_dir():
        pytest.skip(f"SenseNova-U1 reference repo not found at {sensenova_repo}")
    _ensure_sensenova_on_path(sensenova_repo)

    from transformers import Qwen3Config
    from transformers.cache_utils import DynamicCache
    from sensenova_u1.models.neo_unify.modeling_qwen3 import (
        Qwen3Attention,
        create_block_causal_mask,
    )

    cfg = Qwen3Config(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,  # GQA: num_key_value_groups == 2
        head_dim=32,
        attention_dropout=0.0,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=512,
    )
    cfg.rope_theta_hw = 10000.0
    cfg.max_position_embeddings_hw = 128
    cfg.layer_types = ["full_attention"]
    cfg._attn_implementation = "eager"

    # Build realistic 3D THW indexes: 4 text tokens + 9-token bidirectional image block (all t=4) + 5 text tokens
    L = 18
    t_idx = torch.tensor([0, 1, 2, 3] + [4] * 9 + [5, 6, 7, 8, 9], dtype=torch.long)
    h_idx = torch.tensor([0] * 4 + [0, 0, 0, 1, 1, 1, 2, 2, 2] + [0] * 5, dtype=torch.long)
    w_idx = torch.tensor([0] * 4 + [0, 1, 2, 0, 1, 2, 0, 1, 2] + [0] * 5, dtype=torch.long)
    indexes = torch.stack([t_idx, h_idx, w_idx], dim=0)
    block_mask_f32 = create_block_causal_mask(indexes[0])  # [1, 1, L, L] with 0.0 / -inf

    for dtype, fwd_tol, bwd_tol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 1e-2, 2e-2)):
        torch.manual_seed(42)
        attn_eager = Qwen3Attention(cfg, layer_idx=0).to(dtype=dtype)
        attn_sdpa = Qwen3Attention(cfg, layer_idx=0).to(dtype=dtype)
        attn_sdpa.load_state_dict(attn_eager.state_dict())

        # Patch only `attn_sdpa` (also verify idempotency)
        assert patch_und_sdpa_attention(attn_sdpa) == 1
        assert patch_und_sdpa_attention(attn_sdpa) == 1
        assert getattr(attn_sdpa, "_und_sdpa_patched", False) is True
        assert getattr(attn_eager, "_und_sdpa_patched", False) is False

        attn_eager.train()
        attn_sdpa.train()

        x_base = torch.randn(2, L, 128, dtype=dtype)
        x_e = x_base.clone().detach().requires_grad_(True)
        x_s = x_base.clone().detach().requires_grad_(True)
        mask = block_mask_f32.to(dtype=dtype)

        out_e, w_e = attn_eager.forward_und(x_e, indexes, mask)
        out_s, w_s = attn_sdpa.forward_und(x_s, indexes, mask)
        assert w_e is not None  # eager materialized [B, H, L, L] weights
        assert w_s is None      # SDPA did NOT materialize O(N^2) attention weights!

        fwd_diff = (out_e.float() - out_s.float()).abs().max().item()
        fwd_mean = (out_e.float() - out_s.float()).abs().mean().item()
        assert fwd_diff < fwd_tol, f"dtype={dtype} forward max_abs_diff={fwd_diff} >= {fwd_tol}"
        assert fwd_mean < 1e-3, f"dtype={dtype} forward mean_abs_diff={fwd_mean} >= 1e-3"

        # Backward gradient equivalence on input AND all 4 Q/K/V/O projections (normalized by mean)
        grad_out = torch.randn_like(out_e)
        (out_e * grad_out).mean().backward()
        (out_s * grad_out).mean().backward()

        assert (x_e.grad.float() - x_s.grad.float()).abs().max().item() < bwd_tol
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            ge = getattr(attn_eager, proj_name).weight.grad.float()
            gs = getattr(attn_sdpa, proj_name).weight.grad.float()
            g_diff = (ge - gs).abs().max().item()
            assert g_diff < bwd_tol, f"dtype={dtype} {proj_name}.grad max_abs_diff={g_diff} >= {bwd_tol}"

    # Verify KV-cache decode step (attention_mask=None) and auto-patch via `_it2i_prefix_forward(enable_grad=True)`
    torch.manual_seed(7)
    attn_e = Qwen3Attention(cfg, layer_idx=0).eval()
    attn_s = Qwen3Attention(cfg, layer_idx=0).eval()
    attn_s.load_state_dict(attn_e.state_dict())
    patch_und_sdpa_attention(attn_s)

    c_e, c_s = DynamicCache(config=cfg), DynamicCache(config=cfg)
    x_pref = torch.randn(1, L, 128)
    with torch.no_grad():
        attn_e.forward_und(x_pref, indexes, block_mask_f32, past_key_values=c_e)
        attn_s.forward_und(x_pref, indexes, block_mask_f32, past_key_values=c_s)
        x_step = torch.randn(1, 1, 128)
        idx_step = torch.tensor([[10], [0], [0]], dtype=torch.long)
        y_e, _ = attn_e.forward_und(x_step, idx_step, None, past_key_values=c_e)
        y_s, _ = attn_s.forward_und(x_step, idx_step, None, past_key_values=c_s)
    assert (y_e - y_s).abs().max().item() < 1e-5

    # Auto-patch triggered by `_it2i_prefix_forward(..., enable_grad=True)`
    class _WrapModel(nn.Module):
        def __init__(self, attn: nn.Module):
            super().__init__()
            self.attn = attn

        def _it2i_prefix_forward(self, emb, idx, mask):
            out, _ = self.attn.forward_und(emb, idx, mask["full_attention"])
            return None, out

    wrap = _WrapModel(Qwen3Attention(cfg, layer_idx=0))
    assert not getattr(wrap.attn, "_und_sdpa_patched", False)
    stub = SenseNovaFixpointAdapter.__new__(SenseNovaFixpointAdapter)
    stub.model = wrap
    stub.device = "cpu"
    stub.dtype = torch.float32
    _, out_wrap = stub._it2i_prefix_forward(x_pref.clone().requires_grad_(True), indexes, {"full_attention": block_mask_f32}, enable_grad=True)
    assert getattr(wrap.attn, "_und_sdpa_patched", False) is True
    assert out_wrap.requires_grad


# ---------------------------------------------------------------------------
# 6. P0-3: `generate_und_ids` `forbid_token_ids` & Exact `return_logprobs`
# ---------------------------------------------------------------------------


def test_generate_und_ids_forbid_tokens_and_exact_logprobs():
    """Verify `forbid_token_ids` gives 0 hits and `return_logprobs` matches exact behavioral log-probs."""
    torch.manual_seed(19)
    vocab = 32
    forbidden = [29, 30, 31]  # e.g. <IMG_CONTEXT>, <img>, </img>
    eos_id = 2

    # 1. Direct unit test of `sample_next_token_with_logprob`
    logits = torch.randn(8, vocab)
    logits[:, forbidden] = 100.0  # force massive logits on forbidden tokens

    # Greedy must never pick forbidden tokens
    g_ids, g_lps = sample_next_token_with_logprob(logits, do_sample=False, forbid_token_ids=forbidden)
    assert not any(int(t) in forbidden for t in g_ids.tolist())
    masked_ref = logits.clone()
    masked_ref[:, forbidden] = float("-inf")
    ref_g_lps = torch.log_softmax(masked_ref, dim=-1).gather(-1, g_ids.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(g_lps, ref_g_lps, atol=1e-6)

    # Sampling with temperature + top_p must never pick forbidden tokens and returns exact behavioral logprob
    for _ in range(20):
        s_ids, s_lps = sample_next_token_with_logprob(
            logits, do_sample=True, temperature=0.8, top_p=0.9, forbid_token_ids=forbidden
        )
        assert not any(int(t) in forbidden for t in s_ids.tolist())
        assert torch.isfinite(s_lps).all() and (s_lps <= 1e-6).all()

    # Exact parity at top_p=1.0, temperature=0.8
    s_ids, s_lps = sample_next_token_with_logprob(
        logits, do_sample=True, temperature=0.8, top_p=1.0, forbid_token_ids=forbidden
    )
    ref_s_lps = torch.log_softmax(masked_ref / 0.8, dim=-1).gather(-1, s_ids.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(s_lps, ref_s_lps, atol=1e-6)

    # 2. Full `SenseNovaFixpointAdapter.generate_und_ids` (batched & sequential) with mock LM
    sensenova_repo = Path(__file__).resolve().parents[2] / "refs" / "SenseNova-U1"
    if not (sensenova_repo / "src").is_dir():
        pytest.skip(f"SenseNova-U1 reference repo not found at {sensenova_repo}")
    _ensure_sensenova_on_path(sensenova_repo)

    # Fixed deterministic step logits table keyed by current position index
    step_logits_table: dict[int, torch.Tensor] = {}
    for pos in range(20):
        row = torch.linspace(-2.0, 2.0, vocab) + 0.1 * pos
        row[forbidden] = 50.0  # huge temptation on forbidden tokens at EVERY step
        if pos == 7:
            row[eos_id] = 10.0  # encourage termination cleanly
        step_logits_table[pos] = row

    from transformers import Qwen3Config

    class _MockUndLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = Qwen3Config(num_hidden_layers=1, hidden_size=8, num_attention_heads=1, num_key_value_heads=1)
            self.emb = nn.Embedding(vocab, 8)

        def get_input_embeddings(self):
            return self.emb

        def forward(
            self,
            input_ids=None,
            inputs_embeds=None,
            indexes=None,
            attention_mask=None,
            past_key_values=None,
            use_cache=True,
        ):
            bsz = int(inputs_embeds.shape[0] if inputs_embeds is not None else input_ids.shape[0])
            seq_len = int(inputs_embeds.shape[1] if inputs_embeds is not None else input_ids.shape[1])
            if past_key_values is not None:
                k = torch.zeros(bsz, 1, seq_len, 4)
                v = torch.zeros(bsz, 1, seq_len, 4)
                past_key_values.update(k, v, 0)
            pos = int(indexes[0].max().item())
            base_row = step_logits_table[pos % 20].unsqueeze(0).unsqueeze(0).expand(bsz, seq_len, vocab).clone()
            return SimpleNamespace(logits=base_row)

    class _MockGenOwner:
        def __init__(self):
            self.language_model = _MockUndLM()
            self.img_context_token_id = 29
            self.img_start_token_id = 30

        def get_thw_indexes(self, ids_1d: torch.Tensor, grid_hw: torch.Tensor) -> torch.Tensor:
            L = ids_1d.shape[0]
            return torch.stack([torch.arange(L, dtype=torch.long), torch.zeros(L, dtype=torch.long), torch.zeros(L, dtype=torch.long)], dim=0)

    stub = SenseNovaFixpointAdapter.__new__(SenseNovaFixpointAdapter)
    stub.device = "cpu"
    stub.dtype = torch.float32
    stub.model = _MockGenOwner()
    stub.tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda tok: {"<IMG_CONTEXT>": 29, "<img>": 30, "</img>": 31}[tok])

    prompt_ids = torch.tensor([[1, 3, 4, 5]], dtype=torch.long)  # base_cur_idx == 3
    grid_hw = torch.zeros((0, 2), dtype=torch.long)

    # Batched sampling path (`num_return_sequences=4`, `do_sample=True`, `top_p=1.0`, `temperature=0.8`)
    seqs_b, lps_b = stub.generate_und_ids(
        prompt_ids,
        grid_hw,
        eos_token_id=eos_id,
        max_new_tokens=5,
        do_sample=True,
        temperature=0.8,
        top_p=1.0,
        num_return_sequences=4,
        forbid_token_ids=forbidden,
        return_logprobs=True,
    )
    assert len(seqs_b) == 4 and len(lps_b) == 4
    for seq, lps in zip(seqs_b, lps_b):
        assert seq.shape == lps.shape and seq.numel() >= 1
        assert not any(int(t) in forbidden for t in seq.tolist())
        # Verify each step's returned logprob equals exact masked temperature-scaled log_softmax!
        for step_i, (tid, lp_val) in enumerate(zip(seq.tolist(), lps.tolist())):
            pos = 3 + step_i
            raw_l = step_logits_table[pos % 20].clone()
            raw_l[forbidden] = float("-inf")
            expected_lp = float(torch.log_softmax(raw_l / 0.8, dim=-1)[tid].item())
            assert lp_val == pytest.approx(expected_lp, abs=1e-5)

    # Sequential greedy path (`num_return_sequences=1`, `do_sample=False`, `return_logprobs=True`)
    seqs_s, lps_s = stub.generate_und_ids(
        prompt_ids,
        grid_hw,
        eos_token_id=eos_id,
        max_new_tokens=5,
        do_sample=False,
        forbid_token_ids=forbidden,
        return_logprobs=True,
    )
    assert len(seqs_s) == 1 and len(lps_s) == 1
    assert not any(int(t) in forbidden for t in seqs_s[0].tolist())
    assert seqs_s[0].shape == lps_s[0].shape

    # Backward-compatible default (`return_logprobs=False` returns `list[torch.Tensor]`)
    seqs_compat = stub.generate_und_ids(
        prompt_ids,
        grid_hw,
        eos_token_id=eos_id,
        max_new_tokens=4,
        do_sample=False,
        forbid_token_ids=forbidden,
    )
    assert isinstance(seqs_compat, list) and len(seqs_compat) == 1
    assert torch.equal(seqs_compat[0], seqs_s[0][: seqs_compat[0].numel()])


# ---------------------------------------------------------------------------
# 7. P1-5: `fast_cgf.py` Unified FP32 `x0` Reconstruction Across 3 Paths (BF16)
# ---------------------------------------------------------------------------


def test_fast_cgf_three_paths_bf16_fp32_x0_parity():
    """Verify 2K-batched, 2xK-batched, and sequential fallback match identically in BF16."""
    ref_arr = np.full((32, 32, 3), 120, dtype=np.uint8)
    anom_arr = ref_arr.copy()
    anom_arr[8:16, 8:16] = np.array([250, 20, 20], dtype=np.uint8)
    ref_pil = Image.fromarray(ref_arr)
    anom_pil = Image.fromarray(anom_arr)

    class _BF16UniFlowAdapter(_MockUniFlowAdapter):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.dtype = torch.bfloat16

        def _build_pair_prefix(self, query_img, ref_imgs, prompt_norm, image_size_wh, **kwargs):
            meta = super()._build_pair_prefix(query_img, ref_imgs, prompt_norm, image_size_wh, **kwargs)
            for key in ("kv_cond", "kv_null"):
                meta[key].x_src_z = meta[key].x_src_z.to(torch.bfloat16)
                meta[key].x_target = meta[key].x_target.to(torch.bfloat16)
            return meta

    ad_2k = _BF16UniFlowAdapter(size=32)
    ad_2xK = _BF16UniFlowAdapter(size=32, fail_on_2k=True)
    ad_seq = _BF16UniFlowAdapter(size=32, fail_on_2k=True, fail_on_batch=True)

    st_2k, st_2xK, st_seq = {}, {}, {}
    out_2k = compute_cgf_batched(
        ad_2k, anom_pil, [ref_pil],
        t_grid_sn=(0.25, 0.45, 0.65), num_noise=2, seed=13,
        same_weight_keep=True, null_drop_refs=True, out_stats=st_2k,
    )
    out_2xK = compute_cgf_batched(
        ad_2xK, anom_pil, [ref_pil],
        t_grid_sn=(0.25, 0.45, 0.65), num_noise=2, seed=13,
        same_weight_keep=True, null_drop_refs=True, out_stats=st_2xK,
    )
    out_seq = compute_cgf_batched(
        ad_seq, anom_pil, [ref_pil],
        t_grid_sn=(0.25, 0.45, 0.65), num_noise=2, seed=13,
        same_weight_keep=True, null_drop_refs=True, out_stats=st_seq,
    )

    assert st_2k["used_2k_batched"] is True
    assert st_2xK["used_2k_batched"] is False and st_2xK["used_batched"] is True
    assert st_seq["used_batched"] is False

    for other in (out_2xK, out_seq):
        assert torch.allclose(out_2k.displacement, other.displacement, atol=1e-6)
        assert torch.allclose(out_2k.anomaly_map, other.anomaly_map, atol=1e-6)
        assert torch.allclose(out_2k.dir_coherence, other.dir_coherence, atol=1e-6)
        assert torch.allclose(out_2k.image_score, other.image_score, atol=1e-6)


# ---------------------------------------------------------------------------
# 8. Regression: `_build_pair_prefix(enable_grad=True)` + `enable_input_require_grads()`
# ---------------------------------------------------------------------------


def test_build_pair_prefix_enable_grad_with_input_require_grads_no_inplace_crash():
    """Reproduce `modeling_neo_chat.py:681` leaf-view in-place under `enable_input_require_grads()`."""
    sensenova_repo = Path(__file__).resolve().parents[2] / "refs" / "SenseNova-U1"
    if not (sensenova_repo / "src").is_dir():
        pytest.skip(f"SenseNova-U1 reference repo not found at {sensenova_repo}")
    _ensure_sensenova_on_path(sensenova_repo)

    torch.manual_seed(11)
    emb_layer = nn.Embedding(32, 8)
    emb_layer.weight.requires_grad_(False)  # frozen embeddings (LoRA-only training)

    # Exact HF `enable_input_require_grads()` hook behavior (sets requires_grad_(True) when grad is enabled!)
    def _make_inputs_require_grad(_module, _inp, output):
        if torch.is_grad_enabled():
            output.requires_grad_(True)

    emb_layer.register_forward_hook(_make_inputs_require_grad)
    und_k_proj = nn.Linear(8, 8, bias=False)
    und_v_proj = nn.Linear(8, 8, bias=False)

    seen_emb_requires_grad: list[bool] = []
    seen_build_grad_enabled: list[bool] = []

    class _KVLayer:
        def __init__(self, k: torch.Tensor, v: torch.Tensor):
            self.keys = k
            self.values = v
            self.flash_k_cache = None
            self.flash_v_cache = None

    class _KVCache:
        def __init__(self, k: torch.Tensor, v: torch.Tensor):
            self.layers = [_KVLayer(k, v)]

    class _MockNeoModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_size = 16
            self.downsample_ratio = 0.5
            self.img_context_token_id = 29
            self.emb_layer = emb_layer
            self.und_k_proj = und_k_proj
            self.und_v_proj = und_v_proj

        def _build_t2i_query(self, prompt: str, system_message: str | None = None, append_text: str = "") -> str:
            return prompt + append_text

        def _build_it2i_inputs(self, tok, query: str, pixel_values: torch.Tensor, grid_hw: torch.Tensor):
            seen_build_grad_enabled.append(torch.is_grad_enabled())
            # Exact pattern of `modeling_neo_chat.py:681`: view + in-place scatter into `input_embeds`!
            ids = torch.tensor([[1, 2, 29, 29, 3, 4]], dtype=torch.long)
            input_embeds = self.emb_layer(ids)
            B, N, C = input_embeds.shape
            flat = input_embeds.reshape(B * N, C)
            selected = ids.reshape(B * N) == self.img_context_token_id
            vit_embeds = torch.ones((int(selected.sum().item()), C), dtype=flat.dtype)
            # This line raises RuntimeError if `_build_it2i_inputs` ran under `enable_grad()` with `enable_input_require_grads()`!
            flat[selected] = vit_embeds
            emb = flat.reshape(B, N, C)
            idx = torch.stack([torch.arange(N, dtype=torch.long), torch.zeros(N, dtype=torch.long), torch.zeros(N, dtype=torch.long)], dim=0)
            return emb, idx, {"full_attention": None}

        def _build_t2i_image_indexes(self, th: int, tw: int, start_idx: torch.Tensor, device=None):
            return torch.zeros((3, th * tw), dtype=torch.long, device=device)

        def _it2i_prefix_forward(self, emb: torch.Tensor, idx: torch.Tensor, mask: dict):
            seen_emb_requires_grad.append(bool(emb.requires_grad))
            k = self.und_k_proj(emb).view(1, 2, emb.shape[1], 4)
            v = self.und_v_proj(emb).view(1, 2, emb.shape[1], 4)
            return _KVCache(k, v), emb

    stub = SenseNovaFixpointAdapter.__new__(SenseNovaFixpointAdapter)
    stub.device = "cpu"
    stub.dtype = torch.float32
    stub.model = _MockNeoModel()
    stub.tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _t: 29)

    img = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
    meta = stub._build_pair_prefix(
        img,
        [img],
        "remove defect",
        image_size_wh=(64, 64),
        enable_grad=True,
        same_weight_keep=True,
        null_drop_refs=True,
    )

    # 1. `_build_it2i_inputs` MUST run under `torch.no_grad()` (no leaf-view in-place crash!)
    assert seen_build_grad_enabled == [False, False]
    # 2. Detached `emb_c` and `emb_n` passed to `_it2i_prefix_forward` MUST have `requires_grad=True`
    assert seen_emb_requires_grad == [True, True]
    assert meta["grad_enabled"] is True

    # 3. Gradients flow cleanly through `kv_cond` & `kv_null` straight into `_und` K/V weights!
    loss = (
        meta["kv_cond"].layers[0].keys.pow(2).mean()
        + meta["kv_cond"].layers[0].values.pow(2).mean()
        + meta["kv_null"].layers[0].keys.pow(2).mean()
    )
    loss.backward()
    assert und_k_proj.weight.grad is not None and und_k_proj.weight.grad.abs().sum().item() > 0.0
    assert und_v_proj.weight.grad is not None and und_v_proj.weight.grad.abs().sum().item() > 0.0
