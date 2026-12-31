"""CPU unit tests for `tools/eval_p0_cgf_controls.py`.

Covers all four P0 CGF mechanism controls and engineering guarantees:
  1. 5th prompt pair (`minimal_verb_asymmetric`) + full 2x2 factorial DiD aggregation
     merging read-only `--baseline-pair-dir` with strict `plan.json` / sample_id alignment.
  2. Truly independent two-branch noise (`independent_noise`): asserts `eps_rep != eps_keep`,
     near-zero correlation, distinct `z_rep != z_keep` passed into `_t2i_predict_v`, and
     parity across 2K batched / 2xK / sequential paths under identical `(t_grid, num_noise)` budget.
  3. Per-state aggregated one-sided residuals (`repair_residual`, `keep_residual`): asserts
     strict Jensen gap `(1/K) sum_k ||x0_k - x_q||_2 != ||(1/K sum_k x0_k) - x_q||_2` and
     verifies the script strictly executes the former.
  4. Native unmerged Base model control (`base_cgf`): asserts zero PEFT loading, zero
     `disable_adapter()` calls, and explicit rejection of merged/wrapped PEFT adapters.
  5. Both `--split source_dev` (Real-IAD + Real-IAD_Variety unseen categories) and
     `--split heldout8`, config lock, 2-phase memory-safe execution, preemption resume,
     and multi-rank sharding.
"""

from __future__ import annotations

from contextlib import contextmanager
import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch

from iadu.fixpoint.fast_cgf import compute_cgf_batched
from iadu.fixpoint.sensenova_adapter import DEFAULT_PROMPT_KEEP
from tools import eval_p0_cgf_controls as p0
from tools import eval_pair_symmetry as pair_eval


# ---------------------------------------------------------------------------
# Lightweight Mock SenseNova Adapter (CPU, deterministic, noise-sensitive)
# ---------------------------------------------------------------------------


class _MockKVLayer:
    def __init__(self, prefix_len: int, tag: float):
        self.keys = torch.full((1, 2, prefix_len, 4), tag)
        self.values = torch.full((1, 2, prefix_len, 4), tag)
        self.flash_prefix_len = prefix_len
        self.flash_total_len = prefix_len
        self.flash_k_cache = None
        self.flash_v_cache = None


class _MockKVCache:
    def __init__(self, prefix_len: int, tag: float, x_src_z: torch.Tensor, x_target: torch.Tensor):
        self.layers = [_MockKVLayer(prefix_len, tag=tag)]
        self.x_src_z = x_src_z
        self.x_target = x_target


class _MockSenseNovaModel:
    """Noise-sensitive mock flow model capturing branch `(z_rep, z_keep)` inputs."""

    def __init__(
        self,
        patch_size: int = 4,
        downsample_ratio: float = 0.5,
        *,
        fail_on_2k: bool = False,
        fail_on_batch: bool = False,
        noise_coupling: float = 0.35,
    ):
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
        self.noise_coupling = float(noise_coupling)
        self.predict_calls: list[int] = []
        self.captured_z_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.captured_z_single: list[torch.Tensor] = []
        self.disable_adapter_calls = 0

        ps_full = patch_size * int(1 / downsample_ratio)
        self._dim = ps_full * ps_full * 3
        self.fm_modules = {
            "timestep_embedder": lambda t_exp: t_exp.unsqueeze(-1).expand(-1, self._dim) * 0.2,
            "noise_scale_embedder": lambda ns_t: ns_t.unsqueeze(-1).expand(-1, self._dim) * 0.1,
        }

        parent = self

        class _InnerLM:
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

    def _branch_predict(self, cache: _MockKVCache, emb: torch.Tensor, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        layer = cache.layers[0]
        src_k = layer.flash_k_cache if layer.flash_k_cache is not None else layer.keys
        tag = float(src_k[0, 0, 0, 0].item())
        # State-dependent noise term ensures x0_k genuinely varies across k (testing Jensen & noise coupling!)
        x_pred = cache.x_src_z + tag * (cache.x_target - cache.x_src_z) + self.noise_coupling * (z - cache.x_src_z) + 0.02 * emb
        denom = (1.0 - t).clamp_min(self.config.t_eps)
        return (x_pred - z) / denom

    def _t2i_predict_v(
        self,
        input_embeds,
        indexes_image,
        attn_mask,
        past_key_values,
        t,
        z,
        image_token_num,
        timestep_embeddings=None,
        image_size=None,
    ):
        bsz = int(input_embeds.shape[0])
        self.predict_calls.append(bsz)
        if hasattr(past_key_values, "branches"):
            if self.fail_on_2k:
                raise RuntimeError("Simulated 2K OOM")
            e_c, e_n = input_embeds.chunk(2, dim=0)
            z_c, z_n = z.chunk(2, dim=0)
            t_c, t_n = t.chunk(2, dim=0)
            self.captured_z_pairs.append((z_c.detach().clone(), z_n.detach().clone()))
            v_c = self._branch_predict(past_key_values.branches[0], e_c, z_c, t_c)
            v_n = self._branch_predict(past_key_values.branches[1], e_n, z_n, t_n)
            return torch.cat([v_c, v_n], dim=0)
        if self.fail_on_batch and bsz > 1:
            raise RuntimeError("Simulated K-batch OOM")
        self.captured_z_single.append(z.detach().clone())
        return self._branch_predict(past_key_values, input_embeds, z, t)


class _MockAdapter:
    def __init__(
        self,
        size: int = 32,
        *,
        fail_on_2k: bool = False,
        fail_on_batch: bool = False,
        noise_coupling: float = 0.35,
    ):
        self.device = "cpu"
        self.dtype = torch.float32
        self.size = size
        self.model = _MockSenseNovaModel(
            fail_on_2k=fail_on_2k,
            fail_on_batch=fail_on_batch,
            noise_coupling=noise_coupling,
        )
        self.prefix_calls: list[dict] = []

    def _resolve_size(self, query_img, target_pixels=512 * 512):
        return (self.size, self.size)

    def _compute_noise_scale(self, grid_h, grid_w, merge_size):
        return 1.0

    def _build_pair_prefix(
        self,
        query_img,
        ref_imgs,
        prompt_norm,
        image_size_wh,
        *,
        same_weight_keep: bool = False,
        null_drop_refs: bool = False,
        prompt_keep: str = DEFAULT_PROMPT_KEEP,
    ):
        self.prefix_calls.append(
            {
                "prompt_norm": prompt_norm,
                "prompt_keep": prompt_keep,
                "same_weight_keep": same_weight_keep,
                "null_drop_refs": null_drop_refs,
            }
        )
        m = self.model
        w, h = image_size_wh
        ms = int(1 / m.downsample_ratio)
        th, tw = h // (m.patch_size * ms), w // (m.patch_size * ms)
        ps_full = m.patch_size * ms
        q_t = torch.from_numpy(
            (np.array(query_img.resize((w, h), Image.NEAREST), dtype=np.float32) / 255.0 - 0.5) / 0.5
        ).permute(2, 0, 1).unsqueeze(0)
        r_t = torch.from_numpy(
            (np.array(ref_imgs[0].resize((w, h), Image.NEAREST), dtype=np.float32) / 255.0 - 0.5) / 0.5
        ).permute(2, 0, 1).unsqueeze(0)
        xz = m.patchify(q_t, ps_full)
        rz = m.patchify(r_t, ps_full)
        kv_c = _MockKVCache(prefix_len=8, tag=1.0, x_src_z=xz, x_target=rz)
        kv_n = _MockKVCache(prefix_len=4 if null_drop_refs else 8, tag=0.0, x_src_z=xz, x_target=xz)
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
        emb = m.extract_feature(
            img_in.view(gh * gw, -1), gen_model=True, grid_hw=torch.tensor([[gh, gw]])
        ).view(1, th * tw, -1)
        t_exp = t_scalar.expand(th * tw)
        ts = m.fm_modules["timestep_embedder"](t_exp).view(1, th * tw, -1) + m.fm_modules["noise_scale_embedder"](
            torch.full_like(t_exp, noise_scale / m.noise_scale_max_value)
        ).view(1, th * tw, -1)
        return emb + ts, z, ts


def _make_query_and_ref(size: int = 32) -> tuple[Image.Image, list[Image.Image]]:
    ref_arr = np.full((size, size, 3), 120, dtype=np.uint8)
    anom_arr = ref_arr.copy()
    anom_arr[size // 4 : size // 2, size // 4 : size // 2] = np.array([245, 25, 25], dtype=np.uint8)
    return Image.fromarray(anom_arr), [Image.fromarray(ref_arr)]


# ---------------------------------------------------------------------------
# 1. Prompt Pair 5th Arm (`minimal_verb_asymmetric`) & Arm Parsing
# ---------------------------------------------------------------------------


def test_minimal_verb_asymmetric_pair_and_arm_parsing():
    pair = p0.MINIMAL_VERB_ASYMMETRIC_PAIR
    assert pair.repair == pair_eval._MINIMAL.format("removing")
    assert pair.keep == pair_eval._MINIMAL.format("retaining")
    assert pair.drop_keep_refs is True
    assert pair.repair.replace("removing", "retaining") == pair.keep

    matched = p0.ALL_PROMPT_PAIRS["minimal_verb_matched"]
    assert matched.repair == pair.repair
    assert matched.keep == pair.keep
    assert matched.drop_keep_refs is False

    assert p0.parse_arms(None) == p0.DEFAULT_P0_ARMS
    assert p0.parse_arms("p0") == p0.DEFAULT_P0_ARMS
    assert p0.parse_arms("factorial_2x2") == p0.FACTORIAL_2X2_ARMS
    assert p0.parse_arms("base_cgf,independent_noise,base_cgf") == ("base_cgf", "independent_noise")
    with pytest.raises(ValueError, match="Unknown arm"):
        p0.parse_arms("nonexistent_arm")


# ---------------------------------------------------------------------------
# 2. Coupled Parity & Truly Independent Two-Branch Noise (`independent_noise`)
# ---------------------------------------------------------------------------


def test_coupled_controls_match_compute_cgf_batched_exact():
    query, refs = _make_query_and_ref(size=32)
    ad_ref = _MockAdapter(size=32)
    ad_2k = _MockAdapter(size=32)
    ad_2xk = _MockAdapter(size=32, fail_on_2k=True)
    ad_seq = _MockAdapter(size=32, fail_on_2k=True, fail_on_batch=True)

    ref_out = compute_cgf_batched(
        ad_ref,
        query,
        refs,
        prompt_norm=p0.STANDARD_CGF_PAIR.repair,
        prompt_keep=p0.STANDARD_CGF_PAIR.keep,
        same_weight_keep=True,
        disable_adapter_for_null=False,
        null_drop_refs=p0.STANDARD_CGF_PAIR.drop_keep_refs,
        t_grid_sn=p0.TIMES,
        num_noise=p0.NUM_NOISE,
        seed=42,
    )
    out_2k = p0.compute_two_branch_controls(ad_2k, query, refs, seed=42, independent_noise=False, return_tensors=True)
    out_2xk = p0.compute_two_branch_controls(ad_2xk, query, refs, seed=42, independent_noise=False)
    out_seq = p0.compute_two_branch_controls(ad_seq, query, refs, seed=42, independent_noise=False)

    assert out_2k.used_2k_batched is True
    assert out_2xk.used_2k_batched is False and out_2xk.used_batched is True
    assert out_seq.used_batched is False
    assert torch.allclose(out_2k.cgf_map, ref_out.anomaly_map, atol=1e-6)
    assert torch.allclose(out_2xk.cgf_map, ref_out.anomaly_map, atol=1e-6)
    assert torch.allclose(out_seq.cgf_map, ref_out.anomaly_map, atol=1e-6)
    assert torch.equal(out_2k.eps_rep, out_2k.eps_keep)
    assert ad_2k.model.disable_adapter_calls == 0
    assert ad_2xk.model.disable_adapter_calls == 0
    assert ad_seq.model.disable_adapter_calls == 0


def test_independent_noise_uses_truly_independent_branch_tensors():
    query, refs = _make_query_and_ref(size=32)
    ad_coupled = _MockAdapter(size=32)
    ad_indep_2k = _MockAdapter(size=32)
    ad_indep_2xk = _MockAdapter(size=32, fail_on_2k=True)
    ad_indep_seq = _MockAdapter(size=32, fail_on_2k=True, fail_on_batch=True)

    coupled = p0.compute_two_branch_controls(
        ad_coupled, query, refs, seed=17, independent_noise=False, return_tensors=True
    )
    indep_2k = p0.compute_two_branch_controls(
        ad_indep_2k, query, refs, seed=17, independent_noise=True, return_tensors=True
    )
    indep_2xk = p0.compute_two_branch_controls(
        ad_indep_2xk, query, refs, seed=17, independent_noise=True, return_tensors=True
    )
    indep_seq = p0.compute_two_branch_controls(
        ad_indep_seq, query, refs, seed=17, independent_noise=True, return_tensors=True
    )

    # Identical (t_grid, num_noise) evaluation budget: K = 3 * 2 = 6 states per branch
    expected_k = len(p0.TIMES) * p0.NUM_NOISE
    assert indep_2k.eps_rep.shape == (expected_k, 3, 32, 32)
    assert indep_2k.eps_keep.shape == (expected_k, 3, 32, 32)
    assert indep_2k.x0_cond.shape == (expected_k, 3, 32, 32)
    assert indep_2k.x0_null.shape == (expected_k, 3, 32, 32)
    assert indep_2k.seed_rep == 17
    assert indep_2k.seed_keep != indep_2k.seed_rep

    # Repair noise matches coupled CGF bit-for-bit, while keep noise is truly independent!
    assert torch.equal(indep_2k.eps_rep, coupled.eps_rep)
    assert not torch.allclose(indep_2k.eps_rep, indep_2k.eps_keep)
    l2_diff = float((indep_2k.eps_rep - indep_2k.eps_keep).norm().item())
    assert l2_diff > 100.0

    # Pearson correlation between eps_rep and eps_keep must be near zero (contrast coupled = 1.0)
    a = indep_2k.eps_rep.reshape(-1).numpy()
    b = indep_2k.eps_keep.reshape(-1).numpy()
    corr_indep = float(np.corrcoef(a, b)[0, 1])
    assert abs(corr_indep) < 0.05

    ac = coupled.eps_rep.reshape(-1).numpy()
    bc = coupled.eps_keep.reshape(-1).numpy()
    assert abs(float(np.corrcoef(ac, bc)[0, 1]) - 1.0) < 1e-6

    # Directly verify the model actually received distinct z_rep != z_keep in _t2i_predict_v!
    assert len(ad_indep_2k.model.captured_z_pairs) == 1
    z_rep_cap, z_keep_cap = ad_indep_2k.model.captured_z_pairs[0]
    assert not torch.allclose(z_rep_cap, z_keep_cap)
    assert float((z_rep_cap - z_keep_cap).abs().mean().item()) > 0.2

    z_rep_c, z_keep_c = ad_coupled.model.captured_z_pairs[0]
    assert torch.equal(z_rep_c, z_keep_c)

    # All 3 execution paths (2K, 2xK, sequential) agree to floating-point precision
    assert torch.allclose(indep_2k.cgf_map, indep_2xk.cgf_map, atol=1e-5)
    assert torch.allclose(indep_2k.cgf_map, indep_seq.cgf_map, atol=1e-5)
    # Independent noise changes the resulting CGF map compared to coupled shared noise
    assert not torch.allclose(indep_2k.cgf_map, coupled.cgf_map)
    assert float((indep_2k.cgf_map - coupled.cgf_map).abs().mean().item()) > 0.05


# ---------------------------------------------------------------------------
# 3. Per-State Aggregation Order vs Jensen Bias (`repair_residual`, `keep_residual`)
# ---------------------------------------------------------------------------


def test_per_state_residual_order_avoids_jensen_mean_first_bias():
    # A. Direct constructed zero-mean random states: mean-first vanishes while per-state > 0!
    gen = torch.Generator().manual_seed(123)
    x_q = torch.randn((1, 3, 16, 16), generator=gen)
    half = torch.randn((3, 3, 16, 16), generator=gen)
    # Symmetrized fluctuations -> exact zero mean around x_q, so ||mean(x0) - x_q||_2 == 0!
    x0_states = x_q + torch.cat([half, -half], dim=0)

    per_state = p0.per_state_l2_residual(x0_states, x_q)
    mean_first = (x0_states.mean(dim=0, keepdim=True) - x_q).norm(dim=1)
    assert torch.allclose(mean_first, torch.zeros_like(mean_first), atol=1e-6)
    assert float(per_state.min().item()) > 0.0
    assert float(per_state.mean().item()) > 1.0
    assert not torch.allclose(per_state, mean_first)

    # B. General random states: strict Jensen inequality per_state > mean_first
    x0_rand = x_q + torch.randn((6, 3, 16, 16), generator=gen)
    per_state_r = p0.per_state_l2_residual(x0_rand, x_q)
    mean_first_r = (x0_rand.mean(dim=0, keepdim=True) - x_q).norm(dim=1)
    assert (per_state_r > mean_first_r + 1e-4).all()

    # C. End-to-end verification through `compute_two_branch_controls` & `score_s15_arms`
    query, refs = _make_query_and_ref(size=32)
    adapter = _MockAdapter(size=32, noise_coupling=0.4)
    out = p0.compute_two_branch_controls(adapter, query, refs, seed=9, independent_noise=False, return_tensors=True)

    expected_rep = (out.x0_cond - out.x_query).norm(dim=1).mean(dim=0, keepdim=True)
    expected_keep = (out.x0_null - out.x_query).norm(dim=1).mean(dim=0, keepdim=True)
    wrong_jensen_rep = (out.x0_cond.mean(dim=0, keepdim=True) - out.x_query).norm(dim=1)
    wrong_jensen_keep = (out.x0_null.mean(dim=0, keepdim=True) - out.x_query).norm(dim=1)

    assert torch.allclose(out.repair_residual_map, expected_rep, atol=1e-6)
    assert torch.allclose(out.keep_residual_map, expected_keep, atol=1e-6)
    assert (out.repair_residual_map > wrong_jensen_rep + 1e-4).all()
    assert (out.keep_residual_map > wrong_jensen_keep + 1e-4).all()

    # Verify `score_s15_arms` shares a single prefix across coupled + independent_noise
    adapter_shared = _MockAdapter(size=32, noise_coupling=0.4)
    scored = p0.score_s15_arms(
        adapter_shared,
        query,
        refs,
        seed=9,
        arms=("original_asymmetric", "repair_residual", "keep_residual", "independent_noise"),
    )
    # Only ONE prefix build for all 4 standard-prompt arms!
    assert len(adapter_shared.prefix_calls) == 1
    assert set(scored) == {"original_asymmetric", "repair_residual", "keep_residual", "independent_noise"}
    expected_rep_up = p0._upsample_2d(expected_rep, p0.EVAL_SIZE)
    expected_keep_up = p0._upsample_2d(expected_keep, p0.EVAL_SIZE)
    wrong_rep_up = p0._upsample_2d(wrong_jensen_rep, p0.EVAL_SIZE)
    np.testing.assert_allclose(scored["repair_residual"], expected_rep_up, atol=1e-5)
    np.testing.assert_allclose(scored["keep_residual"], expected_keep_up, atol=1e-5)
    assert float(np.mean(scored["repair_residual"] - wrong_rep_up)) > 0.05


# ---------------------------------------------------------------------------
# 4. Native Unmerged Base Model Control (`base_cgf`)
# ---------------------------------------------------------------------------


def test_base_cgf_loads_native_unmerged_without_peft_or_disable_adapter(monkeypatch, tmp_path):
    init_calls: list[tuple[Path, Path, str, torch.dtype]] = []

    class _FakeSenseNovaAdapter(_MockAdapter):
        def __init__(self, model_dir, repo_dir, device="cuda", dtype=torch.bfloat16):
            super().__init__(size=32)
            init_calls.append((Path(model_dir), Path(repo_dir), device, dtype))

    def _forbid_peft(*args, **kwargs):
        raise AssertionError("load_peft_or_s1_checkpoint MUST NOT be called when loading native base adapter!")

    monkeypatch.setattr(p0, "SenseNovaFixpointAdapter", _FakeSenseNovaAdapter)
    monkeypatch.setattr(p0, "load_peft_or_s1_checkpoint", _forbid_peft)

    cfg = p0.experiment_config(tmp_path / "data", split="source_dev")
    base_adapter = p0.load_base_adapter(cfg, device="cpu", dtype=torch.float32)

    assert len(init_calls) == 1
    assert init_calls[0][0] == Path(cfg["models"]["model"])
    assert init_calls[0][1] == Path(cfg["models"]["repo"])
    assert base_adapter._p0_adapter_mode == "native_base_unmerged"

    query, refs = _make_query_and_ref(size=32)
    bmap = p0.score_base_cgf(base_adapter, query, refs, seed=5)
    assert bmap.shape == (p0.EVAL_SIZE, p0.EVAL_SIZE)
    assert np.isfinite(bmap).all()
    assert base_adapter.model.disable_adapter_calls == 0

    # Reject s15 merged-PEFT adapter if passed to score_base_cgf
    merged_fake = _MockAdapter(size=32)
    merged_fake._p0_adapter_mode = "s15_merged_peft"
    with pytest.raises(RuntimeError, match="s15 merged-PEFT"):
        p0.score_base_cgf(merged_fake, query, refs, seed=5)

    # Reject any model carrying PEFT adapter metadata / PeftModel wrapper
    peft_wrapped = _MockAdapter(size=32)
    peft_wrapped.model.language_model.model.peft_config = {"default": object()}
    with pytest.raises(RuntimeError, match="peft_config"):
        p0.score_base_cgf(peft_wrapped, query, refs, seed=5)


# ---------------------------------------------------------------------------
# Helpers for Synthetic Zip Fixtures (Heldout8 & Source-Dev)
# ---------------------------------------------------------------------------


def _png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _make_heldout_loco_archive(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normal = _png_bytes(Image.new("RGB", (8, 8), color=(0, 0, 0)))
    pos_img = Image.new("RGB", (8, 8), color=(0, 0, 0))
    pos_img.paste((255, 255, 255), (2, 2, 6, 6))
    defect = _png_bytes(pos_img)
    pos_mask = Image.new("L", (8, 8), color=0)
    pos_mask.paste(255, (2, 2, 6, 6))
    mask = _png_bytes(pos_mask)
    with zipfile.ZipFile(path, "w") as zf:
        for idx in range(6):
            zf.writestr(f"sample/train/good/{idx:03d}.png", normal)
        for idx in range(12):
            zf.writestr(f"sample/test/good/{idx:03d}.png", normal)
        for subtype in ("logical_anomalies", "structural_anomalies"):
            for idx in range(12):
                zf.writestr(f"sample/test/{subtype}/{idx:03d}.png", defect)
                zf.writestr(f"sample/ground_truth/{subtype}/{idx:03d}/000.png", mask)


def _make_source_dev_archives(data_root: Path) -> None:
    normal_rgb = _png_bytes(Image.new("RGB", (8, 8), color=(0, 0, 0)))
    pos_img = Image.new("RGB", (8, 8), color=(0, 0, 0))
    pos_img.paste((255, 255, 255), (2, 2, 6, 6))
    defect_rgb = _png_bytes(pos_img)
    pos_mask = Image.new("L", (8, 8), color=0)
    pos_mask.paste(255, (2, 2, 6, 6))
    mask_l = _png_bytes(pos_mask)

    # 1. Real-IAD (`eraser`) with `<cat>/...` prefix + unmasked NG view that MUST be skipped!
    ri_root = data_root / "datasets" / "Real-IAD"
    (ri_root / "realiad_1024").mkdir(parents=True, exist_ok=True)
    ri_meta = {"train": [], "test": []}
    with zipfile.ZipFile(ri_root / "realiad_1024" / "eraser.zip", "w") as czf:
        for i in range(6):
            rel = f"OK/S000{i+1}/eraser_{i+1:04d}_OK_C1_0001.jpg"
            czf.writestr(f"eraser/{rel}", normal_rgb)
            ri_meta["train"].append({"category": "eraser", "image_path": rel, "mask_path": None, "anomaly_class": "OK"})
        for i in range(10):
            rel = f"OK/S010{i+1}/eraser_{i+1:04d}_OK_C1_0002.jpg"
            czf.writestr(f"eraser/{rel}", normal_rgb)
            ri_meta["test"].append({"category": "eraser", "image_path": rel, "mask_path": None, "anomaly_class": "OK"})
        # Unmasked camera view of an NG part (should be excluded by loader!)
        unmasked_ng = "NG/AK/S0999/eraser_0999_NG_AK_C5_0001.jpg"
        czf.writestr(f"eraser/{unmasked_ng}", defect_rgb)
        ri_meta["test"].append({"category": "eraser", "image_path": unmasked_ng, "mask_path": None, "anomaly_class": "OK"})
        for defect_cls in ("AK", "HS"):
            for i in range(10):
                img_rel = f"NG/{defect_cls}/S020{i+1}/eraser_{i+1:04d}_NG_{defect_cls}_C1.jpg"
                msk_rel = f"NG/{defect_cls}/S020{i+1}/eraser_{i+1:04d}_NG_{defect_cls}_C1.png"
                czf.writestr(f"eraser/{img_rel}", defect_rgb)
                czf.writestr(f"eraser/{msk_rel}", mask_l)
                ri_meta["test"].append(
                    {"category": "eraser", "image_path": img_rel, "mask_path": msk_rel, "anomaly_class": defect_cls}
                )
    with zipfile.ZipFile(ri_root / "realiad_jsons.zip", "w") as jzf:
        jzf.writestr("realiad_jsons/eraser.json", json.dumps(ri_meta))

    # 2. Real-IAD_Variety (`flow_control_valve`) without `<cat>/` prefix
    rv_root = data_root / "datasets" / "Real-IAD_Variety"
    (rv_root / "realiadvariety_raw").mkdir(parents=True, exist_ok=True)
    rv_meta = {"train": [], "test": []}
    with zipfile.ZipFile(rv_root / "realiadvariety_raw" / "flow_control_valve.zip", "w") as czf:
        for i in range(6):
            rel = f"OK/S000{i+1}/flow_control_valve_{i+1:04d}_OK_C1.png"
            czf.writestr(rel, normal_rgb)
            rv_meta["train"].append(
                {"category": "flow_control_valve", "image_path": rel, "mask_path": None, "anomaly_class": "OK"}
            )
        for i in range(10):
            rel = f"OK/S010{i+1}/flow_control_valve_{i+1:04d}_OK_C1.png"
            czf.writestr(rel, normal_rgb)
            rv_meta["test"].append(
                {"category": "flow_control_valve", "image_path": rel, "mask_path": None, "anomaly_class": "OK"}
            )
        for defect_cls in ("Abrasion", "Fracture"):
            for i in range(10):
                img_rel = f"NG/{defect_cls}/S020{i+1}/flow_control_valve_{i+1:04d}_NG_{defect_cls}_C1.png"
                msk_rel = f"NG/{defect_cls}/S020{i+1}/flow_control_valve_{i+1:04d}_NG_{defect_cls}_C1_mask.png"
                czf.writestr(img_rel, defect_rgb)
                czf.writestr(msk_rel, mask_l)
                rv_meta["test"].append(
                    {
                        "category": "flow_control_valve",
                        "image_path": img_rel,
                        "mask_path": msk_rel,
                        "anomaly_class": defect_cls,
                    }
                )
    with zipfile.ZipFile(rv_root / "realiadvariety_jsons.zip", "w") as jzf:
        jzf.writestr("Real-IAD_Variety_jsons/flow_control_valve.json", json.dumps(rv_meta))


# ---------------------------------------------------------------------------
# 5. 2x2 Factorial DiD Aggregation with Read-Only `--baseline-pair-dir`
# ---------------------------------------------------------------------------


def test_2x2_factorial_did_aggregation_and_baseline_plan_guard(tmp_path, monkeypatch):
    root = tmp_path / "data"
    baseline_dir = tmp_path / "baseline_4arm"
    p0_dir = tmp_path / "p0_controls"
    _make_heldout_loco_archive(root / "datasets" / "MMAD" / "MVTec-LOCO.zip")

    monkeypatch.setattr(pair_eval, "CATEGORIES", (("mvtec_loco", "sample"),))
    monkeypatch.setattr(p0, "HELDOUT8_CATEGORIES", (("mvtec_loco", "sample"),))
    monkeypatch.setattr(pair_eval, "EVAL_SIZE", 8)
    monkeypatch.setattr(p0, "EVAL_SIZE", 8)

    # Create a genuine 4-arm baseline output directory (via eval_pair_symmetry)
    monkeypatch.setattr(pair_eval, "load_adapter", lambda _: None)

    def _fake_baseline_score(adapter, image, refs, seed):
        intensity = np.asarray(image, dtype=np.float32)[..., 0] / 255.0
        # Distinct constant offsets per baseline pair so normal_mean_cgf / fg_mean differ cleanly
        return np.stack([intensity + 0.10, intensity + 0.30, intensity + 0.45, intensity + 0.60], axis=0)

    monkeypatch.setattr(pair_eval, "score_pairs", _fake_baseline_score)
    pair_eval.run_rank(baseline_dir, pair_eval.experiment_config(root), 0, 1)

    baseline_snapshot = {
        str(p.relative_to(baseline_dir)): p.read_bytes()
        for p in sorted(baseline_dir.rglob("*"))
        if p.is_file()
    }

    # Same-dir guard MUST refuse writing into baseline_dir
    cfg = p0.experiment_config(root, split="heldout8")
    with pytest.raises(ValueError, match="must be distinct"):
        p0.run_rank(baseline_dir, cfg, 0, 1, arms=p0.DEFAULT_P0_ARMS, baseline_pair_dir=baseline_dir)

    # Run P0 controls into separate p0_dir
    monkeypatch.setattr(p0, "load_s15_adapter", lambda _: SimpleNamespace(_p0_adapter_mode="s15_merged_peft"))
    monkeypatch.setattr(p0, "load_base_adapter", lambda _: SimpleNamespace(_p0_adapter_mode="native_base_unmerged"))

    def _fake_s15_score(adapter, image, refs, seed, arms):
        intensity = np.asarray(image, dtype=np.float32)[..., 0] / 255.0
        offsets = {
            "minimal_verb_asymmetric": 0.80,
            "independent_noise": 0.25,
            "repair_residual": 0.55,
            "keep_residual": 0.15,
        }
        return {arm: (intensity + offsets[arm]).astype(np.float32) for arm in arms}

    def _fake_base_score(adapter, image, refs, seed):
        intensity = np.asarray(image, dtype=np.float32)[..., 0] / 255.0
        return (intensity + 0.05).astype(np.float32)

    monkeypatch.setattr(p0, "score_s15_arms", _fake_s15_score)
    monkeypatch.setattr(p0, "score_base_cgf", _fake_base_score)

    p0.run_rank(p0_dir, cfg, 0, 1, arms=p0.DEFAULT_P0_ARMS, baseline_pair_dir=baseline_dir)
    summary = p0.aggregate(p0_dir, baseline_pair_dir=baseline_dir)

    # Verify baseline_dir was strictly read-only (0 files changed or added!)
    baseline_after = {
        str(p.relative_to(baseline_dir)): p.read_bytes()
        for p in sorted(baseline_dir.rglob("*"))
        if p.is_file()
    }
    assert baseline_after == baseline_snapshot

    # Verify exact 2x2 factorial contrasts on `normal_mean_cgf` (exact known constants!):
    #   orig_asym = 0.10, orig_matched = 0.30, minimal_matched = 0.45, minimal_asym = 0.80
    #   minimal_asym - orig_asym         = 0.80 - 0.10 = +0.70
    #   minimal_asym - minimal_matched   = 0.80 - 0.45 = +0.35
    #   orig_asym    - orig_matched      = 0.10 - 0.30 = -0.20
    #   DiD = (0.80 - 0.45) - (0.10 - 0.30) = +0.35 - (-0.20) = +0.55
    #   equivalently (0.80 - 0.10) - (0.45 - 0.30) = +0.70 - 0.15 = +0.55
    f2x2 = summary["factorial_2x2"]
    assert f2x2 is not None
    contrasts = f2x2["contrasts"]
    c1 = contrasts["minimal_asym_minus_orig_asym"]["macro"]["all"]["normal_mean_cgf"]
    c2 = contrasts["minimal_asym_minus_minimal_matched"]["macro"]["all"]["normal_mean_cgf"]
    did = contrasts["did_interaction"]["macro"]["all"]["normal_mean_cgf"]
    assert abs(c1 - 0.70) < 1e-5
    assert abs(c2 - 0.35) < 1e-5
    assert abs(did - 0.55) < 1e-5

    # Verify paired deltas against original_asymmetric + repair vs keep residual
    pd = summary["paired_deltas"]
    assert abs(pd["independent_noise_minus_original_asymmetric"]["macro"]["all"]["normal_mean_cgf"] - 0.15) < 1e-5
    assert abs(pd["base_cgf_minus_original_asymmetric"]["macro"]["all"]["normal_mean_cgf"] - (-0.05)) < 1e-5
    assert abs(pd["repair_residual_minus_keep_residual"]["macro"]["all"]["normal_mean_cgf"] - 0.40) < 1e-5
    assert summary["arm_sources"]["minimal_verb_asymmetric"] == "output_dir"
    assert summary["arm_sources"]["original_asymmetric"] == "baseline_pair_dir"

    # Tampering with baseline plan.json sample_id MUST fail loudly!
    bplan_path = baseline_dir / "mvtec_loco--sample" / "plan.json"
    tampered = json.loads(bplan_path.read_text(encoding="utf-8"))
    tampered["queries"][0]["noise_seed"] += 999
    bplan_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="Plan/sample_id mismatch"):
        p0.aggregate(p0_dir, baseline_pair_dir=baseline_dir)


# ---------------------------------------------------------------------------
# 6. `source_dev` Split Loader, Preemption Resume, Config Lock & Multi-Rank
# ---------------------------------------------------------------------------


def test_source_dev_split_preemption_resume_and_multirank(tmp_path, monkeypatch):
    root = tmp_path / "data"
    out_dir = tmp_path / "source_dev_out"
    _make_source_dev_archives(root)

    # Reject non-source-dev categories strictly!
    with pytest.raises(PermissionError, match="NOT in V3_SOURCE_DEV_CATEGORIES"):
        p0.load_source_dev_samples(root, "real_iad", "bottle")

    # Verify unmasked NG view was filtered out of Real-IAD eraser
    _, eraser_rows = p0.load_source_dev_samples(root, "real_iad", "eraser")
    assert all("S0999" not in r.image_member for r in eraser_rows)
    assert all(r.label == 0 or len(r.mask_members) == 1 for r in eraser_rows)

    monkeypatch.setattr(
        p0,
        "SOURCE_DEV_CATEGORIES",
        (("real_iad", "eraser"), ("real_iad_variety", "flow_control_valve")),
    )
    monkeypatch.setattr(p0, "EVAL_SIZE", 8)

    load_events: list[str] = []

    def _fake_load_s15(_cfg):
        load_events.append("s15")
        return SimpleNamespace(_p0_adapter_mode="s15_merged_peft")

    def _fake_load_base(_cfg):
        load_events.append("base")
        return SimpleNamespace(_p0_adapter_mode="native_base_unmerged")

    monkeypatch.setattr(p0, "load_s15_adapter", _fake_load_s15)
    monkeypatch.setattr(p0, "load_base_adapter", _fake_load_base)

    cfg = p0.experiment_config(root, split="source_dev")
    arms_phase1 = ("minimal_verb_asymmetric", "independent_noise", "repair_residual", "keep_residual")

    # Simulate preemption on rank 0 after 2 images
    seen_before_crash: list[int] = []

    def _crashing_s15(adapter, image, refs, seed, arms):
        seen_before_crash.append(seed)
        if len(seen_before_crash) > 2:
            raise RuntimeError("preempted by cluster scheduler")
        intensity = np.asarray(image, dtype=np.float32)[..., 0] / 255.0
        return {arm: (intensity + 0.1).astype(np.float32) for arm in arms}

    monkeypatch.setattr(p0, "score_s15_arms", _crashing_s15)
    with pytest.raises(RuntimeError, match="preempted"):
        p0.run_rank(out_dir, cfg, rank=0, world_size=2, arms=arms_phase1)

    # Config lock MUST reject mismatched config on resume
    bad_cfg = {**cfg, "reference_seed": 999}
    with pytest.raises(ValueError, match="Saved evaluation inputs differ"):
        p0.run_rank(out_dir, bad_cfg, rank=0, world_size=2, arms=arms_phase1)

    # Resume rank 0: must skip the 2 already-saved images!
    resumed_rank0_seeds: list[int] = []

    def _ok_s15(adapter, image, refs, seed, arms):
        resumed_rank0_seeds.append(seed)
        intensity = np.asarray(image, dtype=np.float32)[..., 0] / 255.0
        return {arm: (intensity + 0.2).astype(np.float32) for arm in arms}

    monkeypatch.setattr(p0, "score_s15_arms", _ok_s15)
    p0.run_rank(out_dir, cfg, rank=0, world_size=2, arms=arms_phase1)

    plan_r0 = p0.read_json(out_dir / "real_iad--eraser" / "plan.json")
    expected_seeds_r0 = [q["noise_seed"] for q in plan_r0["queries"]]
    assert [*seen_before_crash[:2], *resumed_rank0_seeds] == expected_seeds_r0

    # Aggregation fails loudly while rank 1 is still missing
    with pytest.raises(FileNotFoundError, match="Missing category arm results"):
        p0.aggregate(out_dir, arms=arms_phase1)

    # Run rank 1 for Phase 1 arms + run `base_cgf` incrementally on both ranks
    monkeypatch.setattr(
        p0,
        "score_base_cgf",
        lambda adapter, image, refs, seed: (np.asarray(image, dtype=np.float32)[..., 0] / 255.0 + 0.05).astype(
            np.float32
        ),
    )
    p0.run_rank(out_dir, cfg, rank=1, world_size=2, arms=arms_phase1)

    # Now add `base_cgf` incrementally into the same output_dir without recomputing s15 arms!
    load_events.clear()
    p0.run_rank(out_dir, cfg, rank=0, world_size=2, arms=p0.DEFAULT_P0_ARMS)
    p0.run_rank(out_dir, cfg, rank=1, world_size=2, arms=p0.DEFAULT_P0_ARMS)
    # Only base adapter was loaded; s15 arms were already cached and skipped!
    assert load_events == ["base", "base"]

    summary = p0.aggregate(out_dir, arms=p0.DEFAULT_P0_ARMS)
    assert set(summary["per_category"]) == {"real_iad/eraser", "real_iad_variety/flow_control_valve"}
    assert set(summary["arms"]) == set(p0.DEFAULT_P0_ARMS)
    assert summary["macro"]["all"]["base_cgf"]["image_auroc"] == 1.0
    assert summary["macro"]["all"]["base_cgf"]["pixel_ap"] == 1.0
    assert p0.read_json(out_dir / "summary.json") == summary
