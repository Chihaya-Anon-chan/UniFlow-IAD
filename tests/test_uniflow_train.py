"""CPU unit tests for UniFlow-IAD Single-Weight Unified MoT DDP Trainer (`train_uniflow_ddp.py`).

Covers all Round-2 3/3 unanimous specification requirements & guardrails:
  1. `d_pure = x0_rep - x0_keep.detach()` has strictly ZERO gradient into `x0_keep` from
     `L_field`, `L_margin`, and `repair_main`, while `L_keep` enforces 3x weight on `M=1`
     and caps `_mot_gen` KEEP gradient norm to <= 25% of repair main loss.
  2. Differentiable `_und` KV co-adaptation: `scale_kv_cache_gradients` is forward-exact identity,
     scales backward gradients into `_und` K/V by exact `kv_grad_scale` (ramping 0 -> 0.15 over 35
     steps), and produces strictly zero gradient under `--detach-kv`.
  3. Pure K=1 unified LoRA with `--share-input-basis` (`r_und != r_gen` and `r_und == r_gen`):
     shared `A` accumulates gradients from both `_und` and `_mot_gen`, `export_standard_peft_adapter()`
     materializes a 100% vanilla PEFT checkpoint that matches forward outputs within `1e-5` both
     before and after `merge_and_unload()`, and warmstart (`fold_into_base` & `subspace_init`) works.
  4. Stratified optimizer parameter groups: exact LRs & weight decays including
     `mot_bridge_gates` (`gamma_*`, `lr=1e-3, weight_decay=0.0`) separate from `mot_bridge_body`
     (`lr=3e-4`), `lora_a_and_b_und` (`2e-5`), `lora_b_gen` (`3e-5`), and `calibrator` (`2e-3`).
  5. Multi-turn `turns` & native `<img>` action token supervision: Turn-2+ tokens and assistant `<img>`
     tokens enter causal LM loss with positive counts (`t2_plus_loss_tokens > 0`,
     `img_action_loss_tokens > 0`) while system, user, and `<IMG_CONTEXT>` tokens stay masked `-100`.
  6. 10-step `4 REPAIR+KEEP : 2 INJECT : 4 UND` schedule, `t > 0.75` gated `L_inj_detail`,
     `L_text_contrast`, signed paired bidirectional `L_pair`, `CleanBaseImageStore`, atomic
     checkpoint save/load (`unified_lora/`, `standard_peft_export/`, `mot_bridge.pt`,
     `calibrator.pt`, `COMPLETE`), and CLI defaults.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
import re
from types import SimpleNamespace

import numpy as np
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from iadu.fixpoint.cgf import MonotoneFieldCalibrator
from iadu.fixpoint.mot_bridge import MoTBridge
import iadu.fixpoint.sensenova_adapter as sensenova_adapter_mod
from iadu.fixpoint.train_uniflow_ddp import (
    DEFAULT_STEP_CYCLE,
    CleanBaseImageStore,
    SharedBasisLoraA,
    _run_inject_microstep,
    accumulate_repair_keep_split_grads,
    attach_unified_lora,
    backward_repair_keep_with_grad_cap,
    build_arg_parser,
    build_multiturn_masked_labels,
    build_uniflow_param_groups,
    collate_und_batch,
    collect_mot_gen_trainable_params,
    compute_batched_causal_lm_loss,
    compute_kv_grad_scale,
    compute_linear_ramp,
    compute_paired_repair_displacement,
    compute_signed_paired_loss,
    compute_text_contrast_loss,
    compute_uniflow_injection_losses,
    compute_uniflow_repair_keep_losses,
    enable_und_sdpa_and_checkpointing,
    export_standard_peft_adapter,
    find_latest_uniflow_checkpoint,
    get_step_task,
    load_uniflow_checkpoint,
    save_uniflow_checkpoint,
    scale_kv_cache_gradients,
    sync_and_cap_global_repair_keep_grads,
    sync_gradients_ddp_active_aware,
    warmstart_fold_ckpts_into_base,
    warmstart_subspace_init,
)
from iadu.fixpoint.train_und_lora import compute_causal_lm_loss


# ---------------------------------------------------------------------------
# Lightweight Mock SenseNova-U1.5 MoT Backbone & Tokenizer for CPU Tests
# ---------------------------------------------------------------------------


class _MockMoTAttn(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.q_proj_mot_gen = nn.Linear(dim, dim, bias=False)
        self.k_proj_mot_gen = nn.Linear(dim, dim, bias=False)
        self.v_proj_mot_gen = nn.Linear(dim, dim, bias=False)
        self.o_proj_mot_gen = nn.Linear(dim, dim, bias=False)

    def forward_und(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))

    def forward_gen(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj_mot_gen(self.q_proj_mot_gen(x) + self.k_proj_mot_gen(x) + self.v_proj_mot_gen(x))


class _MockMoTMLP(nn.Module):
    def __init__(self, dim: int = 16, inter: int = 24) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, inter, bias=False)
        self.up_proj = nn.Linear(dim, inter, bias=False)
        self.down_proj = nn.Linear(inter, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockMoTLayer(nn.Module):
    def __init__(self, dim: int = 16, inter: int = 24) -> None:
        super().__init__()
        self.self_attn = _MockMoTAttn(dim)
        self.mlp = _MockMoTMLP(dim, inter)
        self.mlp_mot_gen = _MockMoTMLP(dim, inter)

    def forward_und(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.self_attn.forward_und(x)
        return h + self.mlp(h)

    def forward_gen(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.self_attn.forward_gen(x)
        return h + self.mlp_mot_gen(h)


class _MockMoTBackbone(nn.Module):
    def __init__(self, dim: int = 16, inter: int = 24, num_layers: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MockMoTLayer(dim, inter) for _ in range(num_layers)])

    def forward(self, x_und: torch.Tensor, x_gen: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        hu = x_und
        hg = x_und if x_gen is None else x_gen
        for layer in self.layers:
            hu = layer.forward_und(hu)
            hg = layer.forward_gen(hg)
        return hu, hg


class _MockSpecialTokenizer:
    """Deterministic special-token-aware whitespace/word tokenizer for CPU multi-turn tests."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {
            "<pad>": 0,
            "<|im_start|>": 1,
            "<|im_end|>": 2,
            "<img>": 3,
            "</img>": 4,
            "<IMG_CONTEXT>": 5,
            "<think>": 6,
            "</think>": 7,
        }
        self._pat = re.compile(
            r"<\|im_start\|>|<\|im_end\|>|<IMG_CONTEXT>|<img>|</img>|<think>|</think>|[A-Za-z0-9_./:-]+|[^\s]"
        )

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab.get(tok, -1)

    def __call__(self, text: str, add_special_tokens: bool = False, return_tensors: str | None = None):
        ids: list[int] = []
        for piece in self._pat.findall(text):
            if piece not in self.vocab:
                self.vocab[piece] = len(self.vocab)
            ids.append(self.vocab[piece])
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


# ---------------------------------------------------------------------------
# 1. `d_pure = x0_rep - x0_keep.detach()` Zero-Grad Guardrail & 3x KEEP Cap
# ---------------------------------------------------------------------------


def test_d_pure_zero_grad_on_x0_keep_and_3x_roi_keep_weight() -> None:
    torch.manual_seed(0)
    calibrator = MonotoneFieldCalibrator(in_channels=2, hidden=16)

    x_q = torch.randn(2, 3, 16, 16)
    mask = torch.zeros(2, 1, 16, 16)
    mask[:, :, 4:10, 4:10] = 1.0

    x0_rep = (x_q + 0.3 * torch.randn_like(x_q)).detach().requires_grad_(True)
    x0_keep = (x_q + 0.1 * torch.randn_like(x_q)).detach().requires_grad_(True)

    losses = compute_uniflow_repair_keep_losses(
        x0_rep=x0_rep,
        x0_keep=x0_keep,
        x_q=x_q,
        mask_hw=mask,
        calibrator=calibrator,
        lambda_field=1.0,
        lambda_margin=1.0,
        lambda_idem=2.0,
        lambda_keep=0.10,
    )

    # A. Backprop ONLY `L_field + L_margin` -> `x0_keep` MUST receive strictly ZERO gradient!
    (losses["field"] + losses["margin"]).backward(retain_graph=True)
    assert x0_rep.grad is not None and x0_rep.grad.abs().sum().item() > 0.0
    assert x0_keep.grad is None, "GUARDRAIL VIOLATION: L_field/L_margin leaked gradient into x0_keep!"

    # B. Backprop full `repair_main` -> `x0_keep` STILL receives strictly ZERO gradient!
    x0_rep.grad = None
    losses["repair_main"].backward(retain_graph=True)
    assert x0_rep.grad is not None and x0_rep.grad.abs().sum().item() > 0.0
    assert x0_keep.grad is None, "GUARDRAIL VIOLATION: repair_main leaked gradient into x0_keep!"

    # C. Backprop `keep_raw` -> `M=1` pixels get EXACTLY 3x the gradient of equal-error `M=0` pixels!
    x0_k_eq = (x_q + 0.25).detach().requires_grad_(True)  # identical residual +0.25 everywhere
    losses_eq = compute_uniflow_repair_keep_losses(
        x0_rep=x0_rep.detach().requires_grad_(True),
        x0_keep=x0_k_eq,
        x_q=x_q,
        mask_hw=mask,
        calibrator=calibrator,
        lambda_keep=0.10,
    )
    losses_eq["keep_raw"].backward()
    assert x0_k_eq.grad is not None
    roi_grad = x0_k_eq.grad[:, :, 6, 6].abs().mean().item()
    bg_grad = x0_k_eq.grad[:, :, 0, 0].abs().mean().item()
    assert roi_grad == pytest.approx(3.0 * bg_grad, rel=1e-5)

    # D. PSNR monitoring values are finite and accurate
    assert math.isfinite(float(losses["psnr_keep_all"].item()))
    assert math.isfinite(float(losses["psnr_keep_roi"].item()))


def test_keep_grad_norm_capped_to_25pct_of_repair_main_on_mot_gen() -> None:
    torch.manual_seed(1)
    w_gen = nn.Parameter(torch.randn(8, 8))
    x = torch.randn(4, 8)
    # Deliberately make KEEP loss 100x stronger than repair_main on w_gen
    repair_main = (0.05 * (x @ w_gen)).pow(2).mean()
    keep_weighted = (5.0 * (x @ w_gen)).pow(2).mean()

    stats = backward_repair_keep_with_grad_cap(
        repair_main,
        keep_weighted,
        mot_gen_params=[w_gen],
        cap_ratio=0.25,
        grad_scale=1.0,
        retain_graph_first=True,
    )
    assert stats["rep_gen_grad_norm"] > 0.0
    assert stats["keep_gen_grad_norm"] > 0.25 * stats["rep_gen_grad_norm"]
    assert stats["keep_grad_scale_applied"] < 1.0

    # Resulting combined grad norm cannot exceed (1 + 0.25) * rep_norm by triangle inequality
    assert w_gen.grad is not None
    effective_keep_norm = stats["keep_gen_grad_norm"] * stats["keep_grad_scale_applied"]
    assert effective_keep_norm == pytest.approx(0.25 * stats["rep_gen_grad_norm"], rel=1e-4)
    assert w_gen.grad.norm().item() <= (1.25 + 1e-4) * stats["rep_gen_grad_norm"]


# ---------------------------------------------------------------------------
# 2. Differentiable `_und` KV Co-adaptation (`kv_grad_scale` & `--detach-kv`)
# ---------------------------------------------------------------------------


def test_kv_grad_scale_flows_exact_scaled_grad_to_und_and_detach_kv_is_zero() -> None:
    torch.manual_seed(2)
    # Ramp schedule check: 0 -> 0.15 over first 35 steps; 0.0 under --detach-kv
    assert compute_kv_grad_scale(0, ramp_steps=35, max_scale=0.15, detach_kv=False) == 0.0
    assert compute_kv_grad_scale(1, ramp_steps=35, max_scale=0.15, detach_kv=False) == pytest.approx(0.15 / 35.0)
    assert compute_kv_grad_scale(35, ramp_steps=35, max_scale=0.15, detach_kv=False) == pytest.approx(0.15)
    assert compute_kv_grad_scale(100, ramp_steps=35, max_scale=0.15, detach_kv=False) == pytest.approx(0.15)
    assert compute_kv_grad_scale(35, ramp_steps=35, max_scale=0.15, detach_kv=True) == 0.0

    class _KVLayer:
        def __init__(self, k: torch.Tensor, v: torch.Tensor):
            self.keys = k
            self.values = v

    class _KVCache:
        def __init__(self, k: torch.Tensor, v: torch.Tensor):
            self.layers = [_KVLayer(k, v)]

    k_proj_und = nn.Linear(8, 8, bias=False)
    v_proj_und = nn.Linear(8, 8, bias=False)
    emb = torch.randn(1, 5, 8)
    target_k = torch.randn(1, 2, 5, 4)
    target_v = torch.randn(1, 2, 5, 4)

    # Run A: full scale = 1.0
    k1 = k_proj_und(emb).view(1, 2, 5, 4)
    v1 = v_proj_und(emb).view(1, 2, 5, 4)
    kv1 = _KVCache(k1, v1)
    assert scale_kv_cache_gradients(kv1, scale=1.0, detach=False) == 2
    assert torch.equal(kv1.layers[0].keys, k1)
    assert torch.equal(kv1.layers[0].values, v1)
    ((kv1.layers[0].keys - target_k).pow(2).mean() + (kv1.layers[0].values - target_v).pow(2).mean()).backward()
    gk_full = k_proj_und.weight.grad.detach().clone()
    gv_full = v_proj_und.weight.grad.detach().clone()
    assert gk_full.abs().sum().item() > 0.0 and gv_full.abs().sum().item() > 0.0

    # Run B: scaled = 0.15 -> forward identical, backward EXACTLY 0.15 * full grad!
    k_proj_und.zero_grad(set_to_none=True)
    v_proj_und.zero_grad(set_to_none=True)
    k2 = k_proj_und(emb).view(1, 2, 5, 4)
    v2 = v_proj_und(emb).view(1, 2, 5, 4)
    kv2 = _KVCache(k2, v2)
    scale_kv_cache_gradients(kv2, scale=0.15, detach=False)
    assert torch.equal(kv2.layers[0].keys, k2)
    assert torch.equal(kv2.layers[0].values, v2)
    ((kv2.layers[0].keys - target_k).pow(2).mean() + (kv2.layers[0].values - target_v).pow(2).mean()).backward()
    assert k_proj_und.weight.grad is not None and v_proj_und.weight.grad is not None
    assert torch.allclose(k_proj_und.weight.grad, 0.15 * gk_full, atol=1e-6)
    assert torch.allclose(v_proj_und.weight.grad, 0.15 * gv_full, atol=1e-6)

    # Run C: `--detach-kv` (`detach=True`) -> strictly ZERO / None gradient into `_und`!
    k_proj_und.zero_grad(set_to_none=True)
    v_proj_und.zero_grad(set_to_none=True)
    k3 = k_proj_und(emb).view(1, 2, 5, 4)
    v3 = v_proj_und(emb).view(1, 2, 5, 4)
    kv3 = _KVCache(k3, v3)
    scale_kv_cache_gradients(kv3, scale=0.15, detach=True)
    assert not kv3.layers[0].keys.requires_grad
    assert not kv3.layers[0].values.requires_grad
    dummy_gen_w = nn.Parameter(torch.ones(1))
    loss_det = dummy_gen_w * ((kv3.layers[0].keys - target_k).pow(2).mean() + (kv3.layers[0].values - target_v).pow(2).mean())
    loss_det.backward()
    assert k_proj_und.weight.grad is None
    assert v_proj_und.weight.grad is None


# ---------------------------------------------------------------------------
# 3. Shared Input Basis A -> Standard PEFT Export & `merge_and_unload()` Equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rank_und,rank_gen", [(4, 8), (6, 6)])
def test_share_input_basis_export_standard_peft_exact_forward_equivalence(
    tmp_path: Path,
    rank_und: int,
    rank_gen: int,
) -> None:
    torch.manual_seed(10 + rank_gen)
    base_orig = _MockMoTBackbone(dim=16, inter=24, num_layers=2)
    base_for_reload = copy.deepcopy(base_orig)

    peft_shared, info = attach_unified_lora(
        base_orig,
        rank_und=rank_und,
        rank_gen=rank_gen,
        dropout=0.0,
        gen_arch="pure_k1",
        share_input_basis=True,
    )
    assert info["share_input_basis"] is True
    assert info["shared_pair_count"] == 2 * 7  # 2 layers x (q,k,v,o + gate,up,down)

    # Populate all trainable LoRA weights with non-zero values so delta is non-trivial
    with torch.no_grad():
        for p in peft_shared.parameters():
            if p.requires_grad:
                p.copy_(torch.randn_like(p) * 0.15)

    # Verify actual parameter sharing & dual-expert gradient accumulation into shared A
    q_und = peft_shared.base_model.model.layers[0].self_attn.q_proj
    q_gen = peft_shared.base_model.model.layers[0].self_attn.q_proj_mot_gen
    assert isinstance(q_gen.lora_A["default"], SharedBasisLoraA)
    assert q_gen.lora_A["default"].shared_linear is q_und.lora_A["default"]

    x_und = torch.randn(2, 5, 16)
    x_gen = torch.randn(2, 5, 16)
    peft_shared.eval()
    with torch.no_grad():
        out_u_shared, out_g_shared = peft_shared(x_und, x_gen)

    # Export to 100% standard PEFT directory (materializing shared A -> independent tensors)
    export_dir = export_standard_peft_adapter(peft_shared, tmp_path / f"peft_{rank_und}_{rank_gen}")
    assert (export_dir / "adapter_config.json").is_file()
    assert (export_dir / "adapter_model.safetensors").is_file()

    # Load with VANILLA `PeftModel.from_pretrained` (zero custom classes!)
    reloaded = PeftModel.from_pretrained(base_for_reload, str(export_dir))
    reloaded.eval()
    with torch.no_grad():
        out_u_std, out_g_std = reloaded(x_und, x_gen)

    assert torch.allclose(out_u_shared, out_u_std, atol=1e-5), (
        f"UND forward mismatch after PEFT export: max_diff={(out_u_shared - out_u_std).abs().max().item()}"
    )
    assert torch.allclose(out_g_shared, out_g_std, atol=1e-5), (
        f"GEN forward mismatch after PEFT export: max_diff={(out_g_shared - out_g_std).abs().max().item()}"
    )

    # `merge_and_unload()` into plain base model MUST ALSO match within 1e-5!
    merged = reloaded.merge_and_unload()
    merged.eval()
    with torch.no_grad():
        out_u_merged, out_g_merged = merged(x_und, x_gen)

    assert torch.allclose(out_u_shared, out_u_merged, atol=1e-5)
    assert torch.allclose(out_g_shared, out_g_merged, atol=1e-5)


def test_warmstart_fold_and_subspace_init(tmp_path: Path) -> None:
    torch.manual_seed(21)
    base_ref = _MockMoTBackbone(dim=12, inter=16, num_layers=1)

    # Create separate old repair (_mot_gen) and und (_und) PEFT checkpoints
    m_rep = copy.deepcopy(base_ref)
    cfg_rep = LoraConfig(r=2, lora_alpha=4, target_modules=r".*(q_proj_mot_gen|mlp_mot_gen\.gate_proj)$", bias="none")
    pm_rep = get_peft_model(m_rep, cfg_rep)
    with torch.no_grad():
        for p in pm_rep.parameters():
            if p.requires_grad:
                p.copy_(torch.randn_like(p) * 0.2)
    rep_dir = tmp_path / "old_repair"
    pm_rep.save_pretrained(str(rep_dir))

    m_und = copy.deepcopy(base_ref)
    cfg_und = LoraConfig(r=2, lora_alpha=4, target_modules=r".*self_attn\.q_proj$|.*mlp\.gate_proj$", bias="none")
    pm_und = get_peft_model(m_und, cfg_und)
    with torch.no_grad():
        for p in pm_und.parameters():
            if p.requires_grad:
                p.copy_(torch.randn_like(p) * 0.2)
    und_dir = tmp_path / "old_und"
    pm_und.save_pretrained(str(und_dir))

    # Ground-truth merged output from old checkpoints
    x = torch.randn(2, 4, 12)
    m_gt_u = pm_und.merge_and_unload()
    m_gt_g = pm_rep.merge_and_unload()
    with torch.no_grad():
        ref_u = m_gt_u.layers[0].self_attn.q_proj(x)
        ref_g = m_gt_g.layers[0].self_attn.q_proj_mot_gen(x)

    # Mode 1: fold_into_base
    m_fold = copy.deepcopy(base_ref)
    ws_fold = warmstart_fold_ckpts_into_base(m_fold, [rep_dir, und_dir])
    assert ws_fold["folded_modules"] == 4
    with torch.no_grad():
        assert torch.allclose(m_fold.layers[0].self_attn.q_proj(x), ref_u, atol=1e-5)
        assert torch.allclose(m_fold.layers[0].self_attn.q_proj_mot_gen(x), ref_g, atol=1e-5)

    # Mode 2: subspace_init with shared input basis (r_und=4, r_gen=6 >= 2+2=4 -> EXACT reconstruction!)
    m_sub = copy.deepcopy(base_ref)
    pm_sub, _ = attach_unified_lora(m_sub, rank_und=4, rank_gen=6, dropout=0.0, share_input_basis=True)
    ws_sub = warmstart_subspace_init(pm_sub, [rep_dir, und_dir])
    assert ws_sub["initialized_modules"] == 4
    pm_sub.eval()
    with torch.no_grad():
        got_u = pm_sub.base_model.model.layers[0].self_attn.q_proj(x)
        got_g = pm_sub.base_model.model.layers[0].self_attn.q_proj_mot_gen(x)
        assert torch.allclose(got_u, ref_u, atol=1e-4)
        assert torch.allclose(got_g, ref_g, atol=1e-4)


# ---------------------------------------------------------------------------
# 4. Stratified LR Parameter Groups (incl. `MoT-Bridge` `gamma_*` Gate Group)
# ---------------------------------------------------------------------------


def test_stratified_param_groups_and_mot_bridge_gate_lr_config() -> None:
    backbone = _MockMoTBackbone(dim=16, inter=24, num_layers=1)
    peft_model, _ = attach_unified_lora(backbone, rank_und=4, rank_gen=8, share_input_basis=True)
    bridge = MoTBridge(hidden_size=16, gen_hidden_dim=16, conv_channels=8, mlp_hidden_dim=16, gen_bottleneck_dim=8)
    calibrator = MonotoneFieldCalibrator(in_channels=2, hidden=16)

    groups = build_uniflow_param_groups(
        peft_model,
        mot_bridge=bridge,
        calibrator=calibrator,
        lr_und=2e-5,
        lr_b_gen=3e-5,
        lr_bridge=3e-4,
        lr_bridge_gate=1e-3,
        lr_cal=2e-3,
        weight_decay=0.01,
    )
    by_name = {g["name"]: g for g in groups}
    assert set(by_name.keys()) == {
        "lora_a_and_b_und",
        "lora_b_gen",
        "mot_bridge_body",
        "mot_bridge_gates",
        "calibrator",
    }

    assert by_name["lora_a_and_b_und"]["lr"] == pytest.approx(2e-5)
    assert by_name["lora_a_and_b_und"]["weight_decay"] == pytest.approx(0.01)
    assert by_name["lora_b_gen"]["lr"] == pytest.approx(3e-5)
    assert by_name["lora_b_gen"]["weight_decay"] == pytest.approx(0.01)
    assert by_name["mot_bridge_body"]["lr"] == pytest.approx(3e-4)
    assert by_name["mot_bridge_body"]["weight_decay"] == pytest.approx(0.01)

    # Critical Zero-Init guardrail: scalar gates `gamma_*` MUST have lr=1e-3 & weight_decay=0.0!
    assert by_name["mot_bridge_gates"]["lr"] == pytest.approx(1e-3)
    assert by_name["mot_bridge_gates"]["weight_decay"] == 0.0
    gate_ids = {id(p) for p in by_name["mot_bridge_gates"]["params"]}
    expected_gate_ids = {
        id(p) for p in (bridge.gamma_1, bridge.gamma_2, getattr(bridge, "gamma_summary", None)) if p is not None
    }
    assert gate_ids == expected_gate_ids

    # Also verify `gamma_summary` is included when `emit_summary_token=True`
    bridge_with_sum = MoTBridge(
        hidden_size=16, gen_hidden_dim=16, conv_channels=8, mlp_hidden_dim=16, gen_bottleneck_dim=8, emit_summary_token=True
    )
    grp_sum = {g["name"]: g for g in build_uniflow_param_groups(peft_model, mot_bridge=bridge_with_sum, calibrator=calibrator)}
    assert {id(p) for p in grp_sum["mot_bridge_gates"]["params"]} == {
        id(bridge_with_sum.gamma_1), id(bridge_with_sum.gamma_2), id(bridge_with_sum.gamma_summary)
    }

    assert by_name["calibrator"]["lr"] == pytest.approx(2e-3)
    assert by_name["calibrator"]["weight_decay"] == 0.0

    # Zero duplicate parameters across all optimizer groups
    all_pids = [id(p) for g in groups for p in g["params"]]
    assert len(all_pids) == len(set(all_pids))

    # AdamW accepts groups cleanly
    opt = torch.optim.AdamW(groups)
    assert len(opt.param_groups) == 5


# ---------------------------------------------------------------------------
# 5. Multi-Turn `turns` & Native `<img>` Action Tokens Entering Causal LM Loss
# ---------------------------------------------------------------------------


def test_multiturn_turns_and_native_img_action_tokens_enter_loss() -> None:
    tok = _MockSpecialTokenizer()
    grid_hw = torch.tensor([[4, 4], [4, 4]], dtype=torch.long)  # downsample 0.5 -> 2x2=4 tokens per image

    # 2-turn `localize_to_repair` conversation with `<GEN_REPAIR .../>` action tag
    turns_action = [
        {"role": "user", "content": "Image-1:<image>\nImage-2:<image>\nInspect this PCB for defects."},
        {
            "role": "assistant",
            "content": "<think>Checking solder joint in top-left.</think>\nVerdict: anomaly\nBBox: [0.10, 0.12, 0.25, 0.28]",
        },
        {"role": "user", "content": "Repair the localized defect cleanly."},
        {
            "role": "assistant",
            "content": '<think>Triggering targeted pixel-space repair.</think>\n<GEN_REPAIR target_bbox="[0.10, 0.12, 0.25, 0.28]" instruction="Remove solder bridge"/>',
        },
    ]

    input_ids, labels, stats = build_multiturn_masked_labels(
        tok,
        turns_action,
        grid_hw=grid_hw,
        downsample_ratio=0.5,
        append_native_img_on_action=True,
    )

    assert stats["has_multi_turn"] == 1
    assert stats["num_assistant_turns"] == 2
    assert stats["t1_loss_tokens"] > 0
    assert stats["t2_plus_loss_tokens"] > 0
    assert stats["img_action_loss_tokens"] > 0
    assert stats["total_loss_tokens"] == stats["t1_loss_tokens"] + stats["t2_plus_loss_tokens"]

    # Every `<IMG_CONTEXT>` token MUST be masked (-100), while assistant `<img>` MUST NOT be masked!
    img_ctx_id = tok.convert_tokens_to_ids("<IMG_CONTEXT>")
    img_start_id = tok.convert_tokens_to_ids("<img>")
    assert (labels[input_ids == img_ctx_id] == -100).all()
    assert int((labels[:, 1:] == img_start_id).sum().item()) == stats["img_action_loss_tokens"]

    # Verify causal LM loss & gradient flow on unmasked Turn-2 + `<img>` logits
    vocab_size = max(tok.vocab.values()) + 4
    logits = torch.randn(1, input_ids.shape[1], vocab_size, requires_grad=True)
    loss = compute_causal_lm_loss(logits, labels, ignore_index=-100)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    # The logit slot predicting assistant `<img>` MUST carry non-zero gradient!
    img_pred_positions = (labels[0, 1:] == img_start_id).nonzero(as_tuple=False).squeeze(-1)
    assert img_pred_positions.numel() >= 1
    assert logits.grad[0, img_pred_positions, :].abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# 6. Schedule, Injection Fixes (`t>0.75` Detail, Text Contrast, L_pair),
#    CleanBaseImageStore, Atomic Checkpoints & CLI Defaults
# ---------------------------------------------------------------------------


def test_step_cycle_injection_losses_clean_base_and_atomic_checkpoint(tmp_path: Path) -> None:
    # A. Deterministic 10-step cycle: 4 REPAIR+KEEP : 2 INJECT : 4 UND
    tasks_10 = [get_step_task(s, DEFAULT_STEP_CYCLE) for s in range(1, 11)]
    assert tasks_10.count("repair_keep") == 4
    assert tasks_10.count("inject") == 2
    assert tasks_10.count("und") == 4
    assert compute_linear_ramp(0, 0.05, 0.20, 400) == pytest.approx(0.05)
    assert compute_linear_ramp(200, 0.05, 0.20, 400) == pytest.approx(0.125)
    assert compute_linear_ramp(400, 0.05, 0.20, 400) == pytest.approx(0.20)

    # B. Injection detail loss strictly gated to t > 0.75 + text contrast + L_pair
    torch.manual_seed(33)
    x_n = torch.zeros(1, 3, 16, 16)
    x_a = x_n.clone()
    x_a[:, :, 4:12, 4:12] = 0.8
    mask = torch.zeros(1, 1, 16, 16)
    mask[:, :, 4:12, 4:12] = 1.0
    img_t = 0.5 * x_a + 0.5 * torch.randn_like(x_a)
    v_pos = torch.randn(1, 3, 16, 16, requires_grad=True)
    v_neg = torch.randn(1, 3, 16, 16, requires_grad=True)
    x0_p = (img_t + 0.2 * v_pos).clamp(-1.5, 1.5)

    inj_low_t = compute_uniflow_injection_losses(
        v_pos, x0_p, x_n, x_a, img_t, 0.5, t_val=0.50, mask_hw=mask,
        v_pred_neg_img=v_neg, lambda_inj_detail=0.1, inj_detail_t_min=0.75,
        lambda_text_contrast=0.1, lambda_pair=0.2,
    )
    assert float(inj_low_t["inj_detail"].item()) == 0.0  # gated OFF when t <= 0.75!
    assert float(inj_low_t["text_contrast"].item()) > 0.0
    assert float(inj_low_t["pair"].item()) > 0.0

    inj_high_t = compute_uniflow_injection_losses(
        v_pos, x0_p, x_n, x_a, img_t, 0.15, t_val=0.85, mask_hw=mask,
        v_pred_neg_img=v_neg, lambda_inj_detail=0.1, inj_detail_t_min=0.75,
        lambda_text_contrast=0.1, lambda_pair=0.2,
    )
    assert float(inj_high_t["inj_detail"].item()) > 0.0  # gated ON when t > 0.75!

    # Signed paired bidirectional antisymmetry check: exact opposite vectors achieve near-zero loss
    d_inj_gt = x_a - x_n
    d_rep_gt = x_n - x_a
    l_pair_opt = compute_signed_paired_loss(d_rep_gt, d_inj_gt, x_n, x_a, mask)
    l_pair_bad = compute_signed_paired_loss(d_inj_gt, d_inj_gt, x_n, x_a, mask)  # wrong sign on repair!
    assert float(l_pair_opt.item()) < 1e-4
    assert float(l_pair_bad.item()) > 0.5

    # Text contrast check: better pos than neg lowers loss vs reversed
    v_tgt = (x_a - img_t) / 0.5
    l_tc_good = compute_text_contrast_loss(v_tgt + 0.01, v_tgt + 0.8, v_tgt, mask, margin=0.05)
    l_tc_bad = compute_text_contrast_loss(v_tgt + 0.8, v_tgt + 0.01, v_tgt, mask, margin=0.05)
    assert float(l_tc_good.item()) < float(l_tc_bad.item())

    # C. CleanBaseImageStore lookup (direct category/stem AND precompute_clean_bases manifest.jsonl)
    cb_dir = tmp_path / "clean_bases"
    (cb_dir / "pcb").mkdir(parents=True)
    Image.new("RGB", (16, 16), (120, 130, 140)).save(cb_dir / "pcb" / "sample_001.png")
    (cb_dir / "images" / "ab").mkdir(parents=True)
    m_img_path = cb_dir / "images" / "ab" / "manifest_img.png"
    Image.new("RGB", (20, 20), (90, 95, 100)).save(m_img_path)
    (cb_dir / "manifest.jsonl").write_text(
        '{"id":"rec_42","category":"switch","image_member":"switch/NG/HS/img_42.jpg","clean_base_path":"'
        + str(m_img_path)
        + '"}\n',
        encoding="utf-8",
    )
    store = CleanBaseImageStore(cb_dir)
    hit = store.lookup("pcb", image_member="NG/HS/sample_001.jpg")
    assert hit is not None and hit.size == (16, 16)
    hit_m = store.lookup("switch", image_member="NG/HS/img_42.jpg")
    assert hit_m is not None and hit_m.size == (20, 20)
    assert store.lookup("pcb", image_member="NG/HS/missing.jpg") is None

    # D. Atomic checkpoint save & reload round-trip
    backbone = _MockMoTBackbone(dim=16, inter=24, num_layers=1)
    peft_model, attach_info = attach_unified_lora(backbone, rank_und=4, rank_gen=8, share_input_basis=True)
    bridge = MoTBridge(hidden_size=16, gen_hidden_dim=16, conv_channels=8, mlp_hidden_dim=16, gen_bottleneck_dim=8)
    cal = MonotoneFieldCalibrator(in_channels=2, hidden=16)
    with torch.no_grad():
        bridge.gamma_1.fill_(0.42)
    groups = build_uniflow_param_groups(peft_model, bridge, cal)
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)

    ckpt_dir = save_uniflow_checkpoint(
        tmp_path / "ckpts",
        step=50,
        peft_model=peft_model,
        mot_bridge=bridge,
        calibrator=cal,
        optimizer=opt,
        scheduler=sched,
        attach_info=attach_info,
    )
    assert (ckpt_dir / "COMPLETE").is_file()
    assert (ckpt_dir / "unified_lora" / "unified_lora.pt").is_file()
    assert (ckpt_dir / "standard_peft_export" / "adapter_model.safetensors").is_file()
    assert (ckpt_dir / "mot_bridge.pt").is_file()
    assert (ckpt_dir / "calibrator.pt").is_file()
    assert find_latest_uniflow_checkpoint(tmp_path / "ckpts") == ckpt_dir

    with torch.no_grad():
        bridge.gamma_1.fill_(0.0)
    state = load_uniflow_checkpoint(ckpt_dir, peft_model, bridge, cal, opt, sched, restore_rng=False)
    assert state["step"] == 50
    assert float(bridge.gamma_1.item()) == pytest.approx(0.42, abs=1e-6)

    # E. CLI defaults match Round-2 3/3 specification
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--model-dir", "/tmp/m",
            "--sensenova-repo", "/tmp/sn",
            "--realiad-root", "/tmp/r",
            "--und-jsonl", "/tmp/u.jsonl",
            "--out-dir", "/tmp/o",
        ]
    )
    assert args.gen_arch == "pure_k1"
    assert args.grad_accum == 1
    assert args.micro_batch_und == 8
    assert args.micro_batch_gen == 4
    assert args.lr_und == pytest.approx(2e-5)
    assert args.lr_b_gen == pytest.approx(3e-5)
    assert args.lr_bridge == pytest.approx(3e-4)
    assert args.lr_bridge_gate == pytest.approx(1e-3)
    assert args.lr_cal == pytest.approx(2e-3)
    assert args.warmup_steps == 35
    assert args.min_lr_ratio == pytest.approx(0.10)
    assert args.grad_clip == pytest.approx(1.0)
    assert args.lambda_keep_start == pytest.approx(0.05)
    assert args.lambda_keep_end == pytest.approx(0.20)
    assert args.lambda_inj_detail == pytest.approx(0.10)
    assert args.inj_detail_t_min == pytest.approx(0.75)
    assert args.cfg_drop_prob == pytest.approx(0.15)
    assert args.lambda_text_contrast == pytest.approx(0.10)
    assert args.kv_grad_scale_max == pytest.approx(0.15)
    assert args.kv_grad_ramp_steps == 35
    assert args.bridge_perturb_prob == pytest.approx(0.15)
    assert args.warmstart_mode == "subspace_init"
    assert args.grad_checkpointing is True


# ---------------------------------------------------------------------------
# 7. Pre-Flight Audit Fixes (P0-1, P1-1, P1-3a, P1-3b, P1-3c)
# ---------------------------------------------------------------------------


def test_p0_und_sdpa_patch_and_grad_checkpointing_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify P0-1: calls `sensenova_adapter.patch_und_sdpa_attention` when available, supports
    both `[3, L]` and `[3, B, L]` indexes in SDPA `forward_und`, and checkpoints differentiable
    `_it2i_prefix_forward` without wiping `past_key_values`."""
    torch.manual_seed(77)
    track1_calls: list[nn.Module] = []
    monkeypatch.setattr(
        sensenova_adapter_mod,
        "patch_und_sdpa_attention",
        lambda m: track1_calls.append(m),
        raising=False,
    )

    class _MockRope(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.dim = dim

        def forward(self, x: torch.Tensor, pos: torch.Tensor):
            # pos: [B, L] -> cos/sin [B, L, dim]
            assert pos.ndim == 2, f"Expected 2D [B, L] pos_ids, got {tuple(pos.shape)}"
            ang = pos.float().unsqueeze(-1) * torch.linspace(0.01, 0.1, self.dim, device=x.device).view(1, 1, -1)
            return ang.cos().to(x.dtype), ang.sin().to(x.dtype)

    class _MockQwen3Attn(nn.Module):
        def __init__(self, hidden: int = 16, n_heads: int = 2, n_kv: int = 1) -> None:
            super().__init__()
            self.layer_idx = 0
            self.head_dim = hidden // n_heads  # 8 (4 for t, 2 for h, 2 for w)
            self.num_key_value_groups = n_heads // n_kv
            self.scaling = self.head_dim ** -0.5
            self.attention_dropout = 0.0
            self.q_proj = nn.Linear(hidden, hidden, bias=False)
            self.k_proj = nn.Linear(hidden, n_kv * self.head_dim, bias=False)
            self.v_proj = nn.Linear(hidden, n_kv * self.head_dim, bias=False)
            self.o_proj = nn.Linear(hidden, hidden, bias=False)
            self.q_norm = nn.Identity()
            self.q_norm_hw = nn.Identity()
            self.k_norm = nn.Identity()
            self.k_norm_hw = nn.Identity()
            self.rotary_emb = _MockRope(self.head_dim // 2)
            self.rotary_emb_hw = _MockRope(self.head_dim // 4)

        def forward_und(self, *args, **kwargs):
            raise AssertionError("Eager forward_und must be replaced by SDPA patch!")

    class _MockDecoderLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _MockQwen3Attn()
            self.attention_type = "full_attention"
            self.gradient_checkpointing = False

        def forward_und(self, hidden_states, indexes=None, attention_mask=None, past_key_values=None, **kwargs):
            out, _ = self.self_attn.forward_und(
                hidden_states,
                indexes=indexes,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                **kwargs,
            )
            return hidden_states + out

    class _MockLMBase(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=1)
            self.layers = nn.ModuleList([_MockDecoderLayer()])
            self.norm = nn.Identity()
            self.gradient_checkpointing = False

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            self.gradient_checkpointing = True
            for layer in self.layers:
                layer.gradient_checkpointing = True

    class _MockOuterModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = SimpleNamespace(model=_MockLMBase())

        def _it2i_prefix_forward(self, emb, idx, mask):
            raise AssertionError("Original uncheckpointed prefix forward should be wrapped when grad enabled!")

    model = _MockOuterModel()
    info = enable_und_sdpa_and_checkpointing(model, use_sdpa=True, grad_checkpointing=True)
    assert info["used_track1_sdpa_patch"] is True and len(track1_calls) == 1
    assert info["sdpa_layers_patched"] == 1
    assert info["grad_checkpointing_enabled"] is True
    assert info["prefix_ckpt_wrapped"] is True

    # 1. Batched `[3, B, L]` SDPA forward works cleanly with 4D additive mask
    x_b = torch.randn(3, 7, 16)
    idx_b = torch.arange(7).view(1, 1, 7).expand(3, 3, 7).clone()
    mask_b = torch.zeros(3, 1, 7, 7)
    out_b, _ = model.language_model.model.layers[0].self_attn.forward_und(x_b, idx_b, mask_b)
    assert out_b.shape == (3, 7, 16) and torch.isfinite(out_b).all()

    # 2. Checkpointed differentiable `_it2i_prefix_forward` preserves intact grad-enabled `past_key_values`!
    emb_p = torch.randn(1, 5, 16)
    idx_p = torch.arange(5).view(1, 5).expand(3, 5).clone()
    mask_p = {"full_attention": torch.zeros(1, 1, 5, 5)}
    with torch.enable_grad():
        kv, h_out = model._it2i_prefix_forward(emb_p, idx_p, mask_p)
        k_l = kv.layers[0].keys
        v_l = kv.layers[0].values
        assert k_l is not None and v_l is not None
        assert k_l.requires_grad and v_l.requires_grad
        (k_l.pow(2).mean() + v_l.pow(2).mean() + h_out.pow(2).mean()).backward()

    attn = model.language_model.model.layers[0].self_attn
    assert attn.k_proj.weight.grad is not None and attn.k_proj.weight.grad.abs().sum().item() > 0.0
    assert attn.v_proj.weight.grad is not None and attn.v_proj.weight.grad.abs().sum().item() > 0.0


def test_p1_true_tensor_batched_und_collate_and_token_normalized_ce() -> None:
    """Verify P1-1: true `[B, L_max, D]` collation right-pads sequences, blocks pad attention without
    NaNs, preserves `MoTBridge` gradients, and normalizes CE by total valid reply tokens across batch."""
    torch.manual_seed(88)
    dim, vocab = 16, 32
    lens = [6, 11, 8]
    prepared = []
    valid_counts = [2, 6, 3]  # different reply lengths -> token-normalized != seq-average!
    leaf_embeds = []

    for li, vc in zip(lens, valid_counts):
        emb = torch.randn(1, li, dim, requires_grad=True)
        leaf_embeds.append(emb)
        lbl = torch.full((1, li), -100, dtype=torch.long)
        lbl[0, li - vc :] = torch.randint(0, vocab, (vc,))
        idx = torch.arange(li, dtype=torch.long).unsqueeze(0).expand(3, li).clone()
        bmask = torch.triu(torch.full((1, 1, li, li), float("-inf")), diagonal=1)
        prepared.append(
            {
                "input_embeds": emb,
                "labels": lbl,
                "indexes": idx,
                "block_mask": bmask,
                "tok_stats": {"total_loss_tokens": vc, "t2_plus_loss_tokens": 1},
            }
        )

    batch = collate_und_batch(prepared, pad_label=-100)
    assert batch["input_embeds"].shape == (3, 11, dim)
    assert batch["labels"].shape == (3, 11)
    assert batch["indexes"].shape == (3, 3, 11)
    attn_m = batch["attention_mask"]["full_attention"]
    assert attn_m.shape == (3, 1, 11, 11)
    # Pad labels strictly -100
    assert (batch["labels"][0, 6:] == -100).all()
    assert (batch["labels"][2, 8:] == -100).all()
    # Valid tokens NEVER attend to pad keys, and pad rows have finite self-attention (no NaN in SDPA)
    assert (attn_m[0, 0, :6, 6:] < -1e20).all()
    assert float(attn_m[0, 0, 7, 7].item()) == 0.0

    # Run ONE batched SDPA + linear head forward pass
    qkv = nn.Linear(dim, dim, bias=False)
    lm_head = nn.Linear(dim, vocab, bias=False)
    h = qkv(batch["input_embeds"]).unsqueeze(1)  # [B, 1, L_max, D]
    sdpa_out = F.scaled_dot_product_attention(h, h, h, attn_mask=attn_m, is_causal=False).squeeze(1)
    logits = lm_head(sdpa_out)  # [3, 11, V]
    loss_batch, n_valid = compute_batched_causal_lm_loss(logits, batch["labels"], ignore_index=-100)
    assert n_valid == sum(valid_counts)
    assert torch.isfinite(loss_batch)

    # Exact parity against manual sum-of-valid-token CE / total_valid_tokens
    manual_sum = 0.0
    for b_i, li in enumerate(lens):
        sh_l = logits[b_i, : li - 1, :]
        sh_y = batch["labels"][b_i, 1:li]
        manual_sum += float(F.cross_entropy(sh_l.float(), sh_y, ignore_index=-100, reduction="sum").item())
    assert float(loss_batch.item()) == pytest.approx(manual_sum / float(sum(valid_counts)), rel=1e-5)

    # Backward flows finite gradients cleanly into all 3 leaf embeddings (MoTBridge autograd preserved!)
    loss_batch.backward()
    for emb in leaf_embeds:
        assert emb.grad is not None and torch.isfinite(emb.grad).all() and emb.grad.abs().sum().item() > 0.0


def test_p1_active_aware_ddp_preserves_none_grad_and_global_keep_cap() -> None:
    """Verify P1-3a: inactive params strictly keep `grad=None` (AdamW does NOT touch their weights,
    momentum, or weight decay), and global KEEP <= 25% REPAIR cap is enforced on aggregated grads."""
    torch.manual_seed(99)
    p_active = nn.Parameter(torch.randn(4, 4))
    p_inactive_none = nn.Parameter(torch.randn(4, 4))
    p_inactive_zero = nn.Parameter(torch.randn(4, 4))

    orig_inact_none = p_inactive_none.detach().clone()
    orig_inact_zero = p_inactive_zero.detach().clone()

    opt = torch.optim.AdamW([p_active, p_inactive_none, p_inactive_zero], lr=1e-2, weight_decay=0.1)

    # Simulate an interleaved step where only `p_active` receives a non-zero grad
    p_active.grad = torch.ones_like(p_active) * 0.5
    p_inactive_none.grad = None
    p_inactive_zero.grad = torch.zeros_like(p_inactive_zero)

    st = sync_gradients_ddp_active_aware([p_active, p_inactive_none, p_inactive_zero])
    assert st["active_params"] == 1
    assert st["inactive_params"] == 2
    assert p_active.grad is not None
    assert p_inactive_none.grad is None
    assert p_inactive_zero.grad is None

    opt.step()
    # Active param moved; BOTH inactive params are bit-identical and have ZERO AdamW state!
    assert not torch.equal(p_active.detach(), torch.zeros_like(p_active))
    assert torch.equal(p_inactive_none.detach(), orig_inact_none)
    assert torch.equal(p_inactive_zero.detach(), orig_inact_zero)
    assert p_inactive_none not in opt.state
    assert p_inactive_zero not in opt.state

    # Global split-buffer KEEP <= 25% REPAIR cap across multiple micro-steps
    w_gen = nn.Parameter(torch.randn(6, 6))
    w_unused_bridge = nn.Parameter(torch.randn(6, 6))
    rep_acc: list[torch.Tensor | None] = [None]
    keep_acc: list[torch.Tensor | None] = [None]

    for _ in range(2):
        x = torch.randn(3, 6)
        l_rep = (0.05 * (x @ w_gen)).pow(2).mean()
        l_keep = (4.0 * (x @ w_gen)).pow(2).mean()
        accumulate_repair_keep_split_grads(
            l_rep, l_keep, [w_gen], rep_acc, keep_acc, grad_scale=0.5, retain_graph_first=True
        )

    cap_res = sync_and_cap_global_repair_keep_grads(
        [w_gen, w_unused_bridge],
        [w_gen],
        rep_acc,
        keep_acc,
        cap_ratio=0.25,
    )
    assert w_unused_bridge.grad is None, "Unused MoT-Bridge param must remain grad=None on REPAIR+KEEP step!"
    assert w_gen.grad is not None
    assert cap_res["keep_grad_scale_applied"] < 1.0
    assert cap_res["keep_gen_grad_norm"] * cap_res["keep_grad_scale_applied"] == pytest.approx(
        0.25 * cap_res["rep_gen_grad_norm"], rel=1e-4
    )


def test_p1_paired_repair_displacement_wired_into_inject_l_pair() -> None:
    """Verify P1-3b: `_run_inject_microstep` computes a real non-zero `d_rep_pair` under identical
    `(t, eps)` and feeds it into `compute_signed_paired_loss`, flowing antisymmetry grads to `_mot_gen`."""
    torch.manual_seed(101)
    ps = 4
    w_gen = nn.Parameter(torch.randn(ps * ps * 3, ps * ps * 3) * 0.05)
    calls: list[tuple[str, bool]] = []

    class _MockPairedModel:
        def __init__(self) -> None:
            self.patch_size = 2
            self.downsample_ratio = 0.5
            self.config = SimpleNamespace(t_eps=0.05)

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

        def _t2i_predict_v(self, img_embeds, idx, attn_mask, kv, t_scalar, z, **kwargs):
            calls.append((kv["tag"], torch.is_grad_enabled()))
            sign = 1.0 if kv["tag"] == "cond" else -0.25
            return sign * (z @ w_gen) + kv["bias"]

    class _MockPairedAdapter:
        def __init__(self) -> None:
            self.device = "cpu"
            self.dtype = torch.float32
            self.model = _MockPairedModel()
            self.prefix_prompts: list[str] = []

        def _resolve_size(self, img, target_pixels=256):
            return (16, 16)

        def _compute_noise_scale(self, gh, gw, ms):
            return 1.0

        def _build_pair_prefix(self, q_img, ref_imgs, prompt, size_wh, **kwargs):
            self.prefix_prompts.append(prompt)
            b_val = 0.3 if "synthesize" in prompt.lower() else (-0.25 if "remove" in prompt.lower() else 0.05)
            return {
                "kv_cond": {"tag": "cond", "bias": b_val},
                "kv_null": {"tag": "null", "bias": 0.0},
                "idx_img_cond": torch.zeros((3, 16), dtype=torch.long),
                "idx_img_null": torch.zeros((3, 16), dtype=torch.long),
                "token_h": 4,
                "token_w": 4,
                "merge_size": 2,
                "grid_h": 8,
                "grid_w": 8,
                "image_size_wh": size_wh,
            }

        def _step_inputs(self, img_t, t_scalar, noise_scale, meta):
            z = self.model.patchify(img_t, 4)
            return z, z, torch.zeros_like(z)

    ad = _MockPairedAdapter()
    x_n_pil = Image.new("RGB", (16, 16), (100, 100, 100))
    x_a_arr = np.full((16, 16, 3), 100, dtype=np.uint8)
    x_a_arr[4:12, 4:12] = 230
    x_a_pil = Image.fromarray(x_a_arr)
    mask = np.zeros((16, 16), dtype=np.float32)
    mask[4:12, 4:12] = 1.0

    # 1. Direct check of `compute_paired_repair_displacement`
    z_in = ad.model.patchify(torch.randn(1, 3, 16, 16), 4)
    d_rep = compute_paired_repair_displacement(
        ad,
        x_a_pil=x_a_pil,
        x_n_pil=x_n_pil,
        repair_prompt="Remove defect",
        size_wh=(16, 16),
        img_embeds=z_in,
        z=z_in,
        ts_emb=torch.zeros_like(z_in),
        t_scalar=torch.tensor(0.5),
        one_minus_t=0.5,
        n_tok=16,
        ps_full=4,
    )
    assert d_rep.shape == (1, 3, 16, 16)
    assert d_rep.requires_grad and d_rep.abs().sum().item() > 0.0
    # Keep branch ran under `torch.no_grad()` while repair branch ran with grad enabled!
    assert ("null", False) in calls and ("cond", True) in calls

    # 2. End-to-end `_run_inject_microstep` executes paired repair + backward cleanly
    w_gen.grad = None
    calls.clear()
    ep = {
        "query_img": x_a_pil,
        "normal_img": x_n_pil,
        "mask": mask,
        "category": "pcb",
        "anomaly_class": "HS",
        "inject_prompt": "Synthesize a surface scratch defect.",
        "repair_prompt": "Remove any surface scratch defect.",
    }
    args = build_arg_parser().parse_args(
        [
            "--model-dir", "/tmp/m",
            "--sensenova-repo", "/tmp/sn",
            "--realiad-root", "/tmp/r",
            "--und-jsonl", "/tmp/u.jsonl",
            "--out-dir", "/tmp/o",
            "--cfg-drop-prob", "0.0",
            "--lambda-pair", "0.5",
            "--lambda-text-contrast", "0.1",
            "--detach-kv",
        ]
    )
    out = _run_inject_microstep(
        ad,
        ep,
        train_rng=random.Random(0),
        gen=torch.Generator().manual_seed(0),
        args=args,
        kv_grad_scale=0.0,
        grad_scale=1.0,
    )
    assert out["pair"] > 0.0
    assert ("null", False) in calls, "Paired repair keep branch was not invoked inside _run_inject_microstep!"
    assert w_gen.grad is not None and w_gen.grad.abs().sum().item() > 0.0


def test_p1_warmstart_subspace_default_and_fold_into_base_official_export_equivalence(tmp_path: Path) -> None:
    """Verify P1-3c:
      - `subspace_init` (new default) exports standard PEFT directly matching untouched official base
        with `meta.json: requires_folded_base == False`.
      - Explicit `fold_into_base` records `meta.json: requires_folded_base == True` AND concatenates
        old+new factors so loading standard PEFT onto the UNTOUCHED official base matches live folded
        + trained model within `1e-5` (zero lost warmstart weights!).
    """
    torch.manual_seed(55)
    official_base = _MockMoTBackbone(dim=12, inter=16, num_layers=1)

    # Create old repair & und checkpoints
    m_rep = copy.deepcopy(official_base)
    pm_rep = get_peft_model(
        m_rep,
        LoraConfig(r=2, lora_alpha=4, target_modules=r".*(q_proj_mot_gen|mlp_mot_gen\.gate_proj)$", bias="none"),
    )
    with torch.no_grad():
        for p in pm_rep.parameters():
            if p.requires_grad:
                p.copy_(torch.randn_like(p) * 0.25)
    rep_dir = tmp_path / "old_rep"
    pm_rep.save_pretrained(str(rep_dir))

    m_und = copy.deepcopy(official_base)
    pm_und = get_peft_model(
        m_und,
        LoraConfig(r=2, lora_alpha=4, target_modules=r".*self_attn\.q_proj$|.*mlp\.gate_proj$", bias="none"),
    )
    with torch.no_grad():
        for p in pm_und.parameters():
            if p.requires_grad:
                p.copy_(torch.randn_like(p) * 0.25)
    und_dir = tmp_path / "old_und"
    pm_und.save_pretrained(str(und_dir))

    x_u = torch.randn(2, 4, 12)
    x_g = torch.randn(2, 4, 12)

    # 1. `subspace_init` (default): export -> reload on UNTOUCHED official_base -> exact match!
    m_sub = copy.deepcopy(official_base)
    pm_sub, _ = attach_unified_lora(m_sub, rank_und=4, rank_gen=6, dropout=0.0, share_input_basis=True)
    warmstart_subspace_init(pm_sub, [rep_dir, und_dir])
    # Simulate further training updates
    with torch.no_grad():
        for p in pm_sub.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.03)
    pm_sub.eval()
    with torch.no_grad():
        live_sub_u, live_sub_g = pm_sub(x_u, x_g)

    exp_sub = export_standard_peft_adapter(pm_sub, tmp_path / "exp_subspace", warmstart_mode="subspace_init")
    meta_sub = json.loads((exp_sub / "meta.json").read_text(encoding="utf-8"))
    assert meta_sub["requires_folded_base"] is False
    assert meta_sub["official_base_compatible"] is True

    rel_sub = PeftModel.from_pretrained(copy.deepcopy(official_base), str(exp_sub)).merge_and_unload()
    rel_sub.eval()
    with torch.no_grad():
        got_sub_u, got_sub_g = rel_sub(x_u, x_g)
    assert torch.allclose(live_sub_u, got_sub_u, atol=1e-5)
    assert torch.allclose(live_sub_g, got_sub_g, atol=1e-5)

    # 2. Explicit `fold_into_base`: export marks `requires_folded_base=True` AND exports combined old+new
    #    factors so loading onto UNTOUCHED `official_base` matches live folded+trained model to < 1e-5!
    m_fold = copy.deepcopy(official_base)
    warmstart_fold_ckpts_into_base(m_fold, [rep_dir, und_dir])
    pm_fold, attach_fold = attach_unified_lora(m_fold, rank_und=4, rank_gen=6, dropout=0.0, share_input_basis=True)
    assert attach_fold["has_folded_base_deltas"] is True
    with torch.no_grad():
        for p in pm_fold.parameters():
            if p.requires_grad:
                p.copy_(torch.randn_like(p) * 0.1)
    pm_fold.eval()
    with torch.no_grad():
        live_fold_u, live_fold_g = pm_fold(x_u, x_g)

    exp_fold = export_standard_peft_adapter(pm_fold, tmp_path / "exp_fold", warmstart_mode="fold_into_base")
    meta_fold = json.loads((exp_fold / "meta.json").read_text(encoding="utf-8"))
    assert meta_fold["requires_folded_base"] is True
    assert meta_fold["combined_delta_exported"] is True
    assert meta_fold["combined_modules"] == 4

    rel_fold = PeftModel.from_pretrained(copy.deepcopy(official_base), str(exp_fold)).merge_and_unload()
    rel_fold.eval()
    with torch.no_grad():
        got_fold_u, got_fold_g = rel_fold(x_u, x_g)
    assert torch.allclose(live_fold_u, got_fold_u, atol=1e-5)
    assert torch.allclose(live_fold_g, got_fold_g, atol=1e-5)


def test_silicon_gate_help_parent_ckpt_probe_and_input_require_grads_no_leaf_inplace(tmp_path: Path) -> None:
    """Verify the 3 H200 silicon-gate fixes:
      1. `build_arg_parser().format_help()` succeeds cleanly (no `%` formatting crash).
      2. `_load_peft_weights_and_scaling` / `warmstart_subspace_init` auto-probes `lora_adapter/`
         and `und_lora_adapter/` when given parent checkpoint dirs (e.g. `ckpt_step_000200`).
      3. Under HF `enable_input_require_grads()` hook (`output.requires_grad_(True)` on `embed_tokens`),
         detach+clone + `MoTBridge` + out-of-place `masked_scatter` avoids leaf-view in-place errors
         and preserves gradients into both `MoTBridge` and `_und`.
    """
    # 1. `--help` renders cleanly
    help_txt = build_arg_parser().format_help()
    assert "100% delta" in help_txt and "--warmstart-mode" in help_txt

    # 2. Parent-directory auto-probing (`lora_adapter/` and `und_lora_adapter/`)
    torch.manual_seed(123)
    base = _MockMoTBackbone(dim=12, inter=16, num_layers=1)
    pm_rep = get_peft_model(
        copy.deepcopy(base),
        LoraConfig(r=2, lora_alpha=4, target_modules=r".*q_proj_mot_gen$", bias="none"),
    )
    pm_und = get_peft_model(
        copy.deepcopy(base),
        LoraConfig(r=2, lora_alpha=4, target_modules=r".*self_attn\.q_proj$", bias="none"),
    )
    rep_parent = tmp_path / "ckpt_step_000200_rep"
    und_parent = tmp_path / "ckpt_step_000200_und"
    pm_rep.save_pretrained(str(rep_parent / "lora_adapter"))
    pm_und.save_pretrained(str(und_parent / "und_lora_adapter"))

    pm_uni, _ = attach_unified_lora(copy.deepcopy(base), rank_und=4, rank_gen=6, share_input_basis=True)
    ws = warmstart_subspace_init(pm_uni, [rep_parent, und_parent])
    assert ws["initialized_modules"] == 2

    # 3. `enable_input_require_grads()` hook on frozen `embed_tokens` + MoTBridge + masked_scatter
    embed_tokens = nn.Embedding(32, 16)
    embed_tokens.weight.requires_grad_(False)
    embed_tokens.register_forward_hook(lambda _m, _i, out: out.requires_grad_(True))

    bridge = MoTBridge(hidden_size=16, gen_hidden_dim=16, conv_channels=8, mlp_hidden_dim=16, gen_bottleneck_dim=8)
    input_ids = torch.tensor([[1, 5, 5, 5, 5, 2]], dtype=torch.long)  # 4 `<IMG_CONTEXT>` tokens (id=5)
    grid_hw = torch.tensor([[4, 4]], dtype=torch.long)                 # downsample 0.5 -> 2x2=4 tokens
    field = torch.randn(1, 6, 32, 32)

    with torch.no_grad():
        vit_embeds = torch.randn(4, 16).detach().clone()
        base_embeds = embed_tokens(input_ids).detach().clone()
    assert not base_embeds.requires_grad

    vit_inj, _ = bridge.inject_into_vit_embeds(
        vit_embeds=vit_embeds, grid_hw=grid_hw, query_img_index=0, field=field, downsample_ratio=0.5
    )
    sel = input_ids == 5
    in_embeds = base_embeds.masked_scatter(sel.unsqueeze(-1).expand_as(base_embeds), vit_inj.reshape(-1, 16))
    assert in_embeds.requires_grad

    und_proj = nn.Linear(16, 16, bias=False)
    loss = und_proj(in_embeds).pow(2).mean()
    loss.backward()
    assert und_proj.weight.grad is not None and und_proj.weight.grad.abs().sum().item() > 0.0
    assert bridge.gamma_1.grad is not None and abs(float(bridge.gamma_1.grad.item())) > 0.0


