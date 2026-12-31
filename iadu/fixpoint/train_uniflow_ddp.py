#!/usr/bin/env python3
"""UniFlow-IAD Single-Weight Unified MoT DDP Trainer for SenseNova-U1.5-8B-MoT.

Implements the Round-2 3/3 unanimous architecture & training protocol:
  1. Single Permanent Unified Adapter (`Pure K=1`, 0 calls to `set_adapter()` / `disable_adapter()`):
     - Default `--gen-arch pure_k1` attaches ONE unified PEFT LoRA covering both `_und` (`r=32/64`)
       and `_mot_gen` (`r=64/128`), optionally sharing input basis `A` across same-layer same-projection
       pairs (`--share-input-basis`) while keeping independent `B_und`, `B_gen`.
     - `export_standard_peft_adapter()` materializes shared `A` into a 100% standard PEFT checkpoint
       (`adapter_config.json` + `adapter_model.safetensors`) ready for vanilla `merge_and_unload()`.
     - Supports `--warmstart-from-ckpts <repair_ckpt> <und_ckpt>` (`fold_into_base` or `subspace_init`)
       as well as `--from-base` for equal-budget ablation, plus optional `--gen-arch prefix_gated_k2`.
  2. H200 141GB Native Large Batch (`--grad-accum 1`, `--micro-batch-und 8`, `--micro-batch-gen 4`):
     - Deterministic 10-step interleaved cycle: `4 REPAIR+KEEP : 2 INJECT : 4 UND`.
     - Stratified LRs: `A / B_und = 2e-5`, `B_gen = 3e-5`, `MoT-Bridge body = 3e-4`,
       `MoT-Bridge scalar gates (gamma_*) = 1e-3 (weight_decay=0.0)`, `calibrator = 2e-3`;
       35-step linear warmup + cosine decay to 10% + `clip_grad_norm = 1.0`.
  3. Pure Bidirectional Flow (`REPAIR / KEEP / INJECT`) with All Roundtable Guardrails:
     - Hard-coded `d_pure = x0_rep - x0_keep.detach()` fed to `L_field` / `L_margin` (0 grad to `x0_keep`).
     - `L_keep = ((1 + 2*M) * (x0_keep - x_q)^2).mean()` (3x weight on `M=1` forbidding sneaky repair),
       linearly ramped `0.05 -> 0.20`, with `_mot_gen` KEEP gradient norm capped to <= 25% of repair main
       loss, plus live `psnr_keep_all` & `psnr_keep_roi` monitoring.
     - Multi-shot mixed training `k_shot in {0, 1, 2, 4}` (25% uniform), `same_weight_keep=True`,
       `null_drop_refs=True`.
     - MVTec synthesis fixes: `--clean-base-dir` (offline self-repaired clean bases), `--no-telea`,
       `--lambda-inj-detail 0.1` strictly gated to `t > 0.75`, `--cfg-drop-prob 0.15`,
       `--lambda-text-contrast 0.1` (same image/mask/noise mismatched-prompt margin), and signed
       paired bidirectional loss `L_pair`.
     - Differentiable `_und` KV co-adaptation (`enable_grad=True`) with forward-identity / backward-scale
       `kv_grad_scale` hook ramping `0 -> 0.15` over first 35 steps (`--detach-kv` ablation switch).
  4. Joint Understanding, Dual-Mode (Non-Thinking + Deep Thinking), Multi-Turn `turns` & Native `<img>`:
     - Consumes dual-mode and multi-turn `turns` JSONLs with unmasked Turn-2+ and native `<img>` action
       supervision, logging exact `t2_plus_loss_tokens` & `img_action_loss_tokens` counts.
     - Injects physical fields via `MoTBridge` with 15% random `shifted` / `zero` perturbation immunity.
     - Atomic preemption-safe checkpointing (`unified_lora/`, `standard_peft_export/`, `mot_bridge.pt`,
       `calibrator.pt`, `trainer_state.pt`, `COMPLETE`).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import time
from typing import Any, Mapping, Sequence
import zipfile

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from iadu.data.lineage import is_heldout
from iadu.data.realiad import RealIADZipDataset
from iadu.data.sources import load_mvtec_style
from iadu.eval.bucket_eval import defect_short_axis_px, evaluate_by_defect_width
from iadu.eval.seg_eval import load_mask
from iadu.eval.seg_metrics import category_metrics
from iadu.fixpoint.cgf import MonotoneFieldCalibrator, field_supervision_loss
from iadu.fixpoint.fast_cgf import (
    DEFAULT_PROMPT_NORM,
    compute_cgf_batched,
    cosine_direction_anchor,
    topk_image_score,
)
from iadu.fixpoint.mot_bridge import (
    MoTBridge,
    load_mot_bridge,
    pack_physical_field,
    save_mot_bridge,
)
import iadu.fixpoint.sensenova_adapter as sensenova_adapter_mod
from iadu.fixpoint.sensenova_adapter import (
    DEFAULT_PROMPT_KEEP,
    SenseNovaFixpointAdapter,
    _pil_to_norm_tensor,
)
from iadu.fixpoint.train_s2_ddp import (
    DEFAULT_INJECT_PROMPT_TPL,
    DEFAULT_PROMPT_NORM_ZERO_SHOT,
    MOT_GEN_LORA_TARGET_REGEX,
    REAL_IAD_CLASS_NAMES,
    CounterfactualIADIndex,
    MultiSourceEpisodeSampler,
    RealIADVarietyZipDataset,
    _atomic_torch_save,
    _fsync_dir_safe,
    barrier_if_distributed,
    broadcast_trainable_params,
    build_warmup_cosine_scheduler,
    compute_margin_loss,
    init_distributed,
    make_inpainted_normal_pil,
    make_mask_condition_pil,
    multiscale_sobel_detail_loss,
    rasterize_binary_mask_hw,
    sync_gradients_ddp,
)
from iadu.fixpoint.train_und_lora import (
    UND_LORA_TARGET_REGEX,
    UND_SYSTEM_PROMPT,
    _check_record_lineage,
    compute_causal_lm_loss,
    load_precomputed_cgf_npz,
)


# ---------------------------------------------------------------------------
# Constants & Unified Target Patterns
# ---------------------------------------------------------------------------

UNIFIED_LORA_TARGET_REGEX: str = (
    r"(?:^|.*\.)self_attn\.(q_proj|k_proj|v_proj|o_proj"
    r"|q_proj_mot_gen|k_proj_mot_gen|v_proj_mot_gen|o_proj_mot_gen)$"
    r"|(?:^|.*\.)(?:mlp|mlp_mot_gen)\.(gate_proj|up_proj|down_proj)$"
)

MOT_GEN_RANK_PATTERN_KEY: str = (
    r".*(?:_mot_gen|mlp_mot_gen\.(?:gate_proj|up_proj|down_proj))$"
)

# Deterministic 10-step interleaved cycle: 4 REPAIR+KEEP : 2 INJECT : 4 UND
DEFAULT_STEP_CYCLE: tuple[str, ...] = (
    "repair_keep",
    "und",
    "repair_keep",
    "und",
    "inject",
    "repair_keep",
    "und",
    "repair_keep",
    "und",
    "inject",
)

DEFAULT_K_SHOT_CHOICES: tuple[int, ...] = (0, 1, 2, 4)

_ACTION_TAG_DETECT_RE = re.compile(r"<\s*(GEN_REPAIR|GEN_INJECT)\b", re.IGNORECASE)
_DECISION_LINE_PREFIX_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?(?:verdict|answer|bbox(?:es)?|action|defect\s*type|region)(?:\*\*)?\s*[:\-]",
    re.IGNORECASE,
)
_THINK_SPAN_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UND_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "fm_modules",
    "vision_model",
    "lm_head",
    "embed_tokens",
)
_MOT_GEN_NAME_RE = re.compile(r"(?:_mot_gen|mlp_mot_gen\.)")
_PROJ_PAIR_RE = re.compile(
    r"^(?P<prefix>.*\.)?(?P<block>self_attn|mlp|mlp_mot_gen)\.(?P<proj>q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)(?P<gen_suf>_mot_gen)?$"
)


def is_mot_gen_module_name(name: str) -> bool:
    """Return True iff `name` belongs to the `_mot_gen` generation expert."""
    return bool(_MOT_GEN_NAME_RE.search(name))


def get_step_task(step: int, cycle: Sequence[str] = DEFAULT_STEP_CYCLE) -> str:
    """Deterministic 1-indexed task scheduler (`4 REPAIR+KEEP : 2 INJECT : 4 UND`)."""
    if not cycle:
        raise ValueError("Step cycle must be non-empty.")
    idx = (max(1, int(step)) - 1) % len(cycle)
    return str(cycle[idx])


def compute_linear_ramp(step: int, start_val: float, end_val: float, ramp_steps: int) -> float:
    """Linear ramp from `start_val` (step <= 0) to `end_val` (step >= ramp_steps)."""
    if ramp_steps <= 0:
        return float(end_val)
    frac = min(1.0, max(0.0, float(step) / float(ramp_steps)))
    return float(start_val) + frac * (float(end_val) - float(start_val))


def compute_kv_grad_scale(
    step: int,
    ramp_steps: int = 35,
    max_scale: float = 0.15,
    detach_kv: bool = False,
) -> float:
    """Compute `_und` KV co-adaptation gradient scale (0 -> `max_scale` over `ramp_steps`)."""
    if detach_kv or float(max_scale) <= 0.0:
        return 0.0
    if int(step) <= 0:
        return 0.0
    if int(ramp_steps) <= 0:
        return float(max_scale)
    return float(max_scale) * min(1.0, float(step) / float(ramp_steps))


# ---------------------------------------------------------------------------
# 1. Pure K=1 Unified Adapter, Shared Input Basis A, Standard PEFT Export & Warmstart
# ---------------------------------------------------------------------------


class SharedBasisLoraA(nn.Module):
    """Drop-in PEFT `lora_A` module sharing input basis rows with its paired projection.

    - Owns a reference to `shared_linear` (the paired module's `nn.Linear(in_f, r_shared, bias=False)`),
      so PyTorch naturally deduplicates the shared parameter and accumulates gradients from both
      `_und` and `_mot_gen` directly into `shared_linear.weight`.
    - When `r_total > r_shared` (e.g. `r_und=32`, `r_gen=64`), allocates `extra_linear` of shape
      `[r_total - r_shared, in_f]` and concatenates `[shared_linear(x), extra_linear(x)]`.
    - Exposes `@property def weight` returning the exact `[r_total, in_f]` effective matrix so
      PEFT `lora.Linear.forward` (`lora_A.weight.dtype`) and `merge()` work seamlessly.
    """

    def __init__(
        self,
        shared_linear: nn.Linear,
        extra_linear: nn.Linear | None = None,
    ) -> None:
        super().__init__()
        self.shared_linear = shared_linear
        self.extra_linear = extra_linear
        self.in_features = int(shared_linear.in_features)
        self.out_features = int(shared_linear.out_features) + (
            int(extra_linear.out_features) if extra_linear is not None else 0
        )

    def effective_weight(self) -> torch.Tensor:
        if self.extra_linear is None:
            return self.shared_linear.weight
        return torch.cat([self.shared_linear.weight, self.extra_linear.weight], dim=0)

    @property
    def weight(self) -> torch.Tensor:
        return self.effective_weight()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_shared = self.shared_linear(x)
        if self.extra_linear is None:
            return out_shared
        return torch.cat([out_shared, self.extra_linear(x)], dim=-1)


class PrefixGatedK2LoraBranch(nn.Module):
    """Optional K=2 prefix-gated LoRA residual branch for short ablation (`--gen-arch prefix_gated_k2`)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float,
        dropout: float = 0.05,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.rank = int(rank)
        self.scaling = float(alpha) / float(max(1, self.rank))
        self.dropout = nn.Dropout(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.lora_A_k2 = nn.Linear(in_features, self.rank, bias=False, device=device, dtype=dtype)
        self.lora_B_k2 = nn.Linear(self.rank, out_features, bias=False, device=device, dtype=dtype)
        self.gate_proj = nn.Linear(in_features, 1, bias=True, device=device, dtype=dtype)
        nn.init.kaiming_uniform_(self.lora_A_k2.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B_k2.weight)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_cast = x.to(dtype=self.lora_A_k2.weight.dtype)
        # Pool along sequence/token dimension for lightweight prefix-level gating
        pooled = x_cast.mean(dim=-2, keepdim=True) if x_cast.ndim >= 3 else x_cast
        gate = torch.sigmoid(self.gate_proj(pooled))
        return gate * self.lora_B_k2(self.lora_A_k2(self.dropout(x_cast))) * self.scaling


def _canonical_pair_key(module_name: str) -> tuple[str, bool] | None:
    """Map `_und` and `_mot_gen` module names to a shared `(canonical_key, is_gen)` pair.

    Examples:
      `base_model.model.layers.0.self_attn.q_proj`         -> (`...layers.0.self_attn.q_proj`, False)
      `base_model.model.layers.0.self_attn.q_proj_mot_gen` -> (`...layers.0.self_attn.q_proj`, True)
      `base_model.model.layers.0.mlp.gate_proj`            -> (`...layers.0.mlp.gate_proj`, False)
      `base_model.model.layers.0.mlp_mot_gen.gate_proj`    -> (`...layers.0.mlp.gate_proj`, True)
    """
    m = _PROJ_PAIR_RE.match(module_name)
    if not m:
        return None
    prefix = m.group("prefix") or ""
    block = m.group("block")
    proj = m.group("proj")
    gen_suf = m.group("gen_suf")
    is_gen = (block == "mlp_mot_gen") or bool(gen_suf)
    canon_block = "mlp" if block == "mlp_mot_gen" else block
    return f"{prefix}{canon_block}.{proj}", is_gen


def _apply_shared_input_basis(peft_model: nn.Module, adapter_name: str = "default") -> list[dict[str, Any]]:
    """Share input basis `lora_A` between same-layer same-projection `(_und, _mot_gen)` pairs."""
    from peft.tuners.lora import LoraLayer

    grouped: dict[str, dict[str, tuple[str, Any]]] = defaultdict(dict)
    for name, mod in peft_model.named_modules():
        if not isinstance(mod, LoraLayer):
            continue
        if adapter_name not in mod.lora_A or adapter_name not in mod.lora_B:
            continue
        parsed = _canonical_pair_key(name)
        if parsed is None:
            continue
        canon_key, is_gen = parsed
        grouped[canon_key]["gen" if is_gen else "und"] = (name, mod)

    paired_info: list[dict[str, Any]] = []
    for canon_key, pair in sorted(grouped.items()):
        if "und" not in pair or "gen" not in pair:
            continue
        und_name, und_mod = pair["und"]
        gen_name, gen_mod = pair["gen"]
        a_und = und_mod.lora_A[adapter_name]
        a_gen = gen_mod.lora_A[adapter_name]
        if int(a_und.in_features) != int(a_gen.in_features):
            continue

        r_und = int(a_und.out_features)
        r_gen = int(a_gen.out_features)
        in_f = int(a_und.in_features)
        r_shared = min(r_und, r_gen)

        if r_und <= r_gen:
            # `_und` owns the shared basis `A_shared`; `_mot_gen` wraps `(A_shared, A_extra)`
            extra: nn.Linear | None = None
            if r_gen > r_shared:
                extra = nn.Linear(
                    in_f,
                    r_gen - r_shared,
                    bias=False,
                    device=a_gen.weight.device,
                    dtype=a_gen.weight.dtype,
                )
                with torch.no_grad():
                    extra.weight.copy_(a_gen.weight[r_shared:])
            gen_mod.lora_A[adapter_name] = SharedBasisLoraA(a_und, extra)
            owner = "und"
        else:
            # `_mot_gen` owns the shared basis `A_shared`; `_und` wraps `(A_shared, A_extra)`
            extra = nn.Linear(
                in_f,
                r_und - r_shared,
                bias=False,
                device=a_und.weight.device,
                dtype=a_und.weight.dtype,
            )
            with torch.no_grad():
                extra.weight.copy_(a_und.weight[r_shared:])
            und_mod.lora_A[adapter_name] = SharedBasisLoraA(a_gen, extra)
            owner = "gen"

        paired_info.append(
            {
                "canonical": canon_key,
                "und_module": und_name,
                "gen_module": gen_name,
                "in_features": in_f,
                "rank_und": r_und,
                "rank_gen": r_gen,
                "rank_shared": r_shared,
                "owner": owner,
            }
        )
    return paired_info


def _attach_prefix_gated_k2_branches(
    peft_model: nn.Module,
    rank_gen: int,
    alpha_gen: int,
    dropout: float,
    adapter_name: str = "default",
) -> int:
    """Attach optional K=2 prefix-gated LoRA residual hooks onto `_mot_gen` LoraLayers."""
    from peft.tuners.lora import LoraLayer

    n_attached = 0
    for name, mod in peft_model.named_modules():
        if not isinstance(mod, LoraLayer) or not is_mot_gen_module_name(name):
            continue
        if adapter_name not in mod.lora_A or adapter_name not in mod.lora_B:
            continue
        a_mod = mod.lora_A[adapter_name]
        b_mod = mod.lora_B[adapter_name]
        branch = PrefixGatedK2LoraBranch(
            in_features=int(a_mod.in_features),
            out_features=int(b_mod.out_features),
            rank=int(rank_gen),
            alpha=float(alpha_gen),
            dropout=float(dropout),
            device=b_mod.weight.device,
            dtype=b_mod.weight.dtype,
        )
        mod.add_module("uniflow_k2_branch", branch)

        def _k2_hook(module, inputs, output):
            if not inputs:
                return output
            return output + module.uniflow_k2_branch(inputs[0]).to(dtype=output.dtype)

        mod.register_forward_hook(_k2_hook)
        n_attached += 1
    return n_attached


def verify_unified_trainable_invariants(model: nn.Module) -> dict[str, Any]:
    """Programmatically verify ONLY `_und` + `_mot_gen` LoRA (and optional K2) params are trainable."""
    bad_names: list[str] = []
    und_params = 0
    gen_params = 0
    total_params = 0
    seen_ids: set[int] = set()

    for name, p in model.named_parameters():
        pid = id(p)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        total_params += p.numel()
        if not p.requires_grad:
            continue
        if any(bad in name for bad in _UND_FORBIDDEN_SUBSTRINGS):
            bad_names.append(name)
            continue
        if "lora_" not in name and "uniflow_k2_branch" not in name:
            bad_names.append(name)
            continue
        if is_mot_gen_module_name(name):
            gen_params += p.numel()
        else:
            und_params += p.numel()

    if bad_names:
        raise RuntimeError(f"INVARIANT VIOLATION: unexpected trainable params: {bad_names[:10]}")
    if und_params + gen_params == 0:
        raise RuntimeError("No trainable unified LoRA parameters found.")
    return {
        "und_trainable_params": und_params,
        "gen_trainable_params": gen_params,
        "total_trainable_params": und_params + gen_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * (und_params + gen_params) / max(1, total_params), 4),
    }


def attach_unified_lora(
    language_backbone: nn.Module,
    *,
    rank_und: int = 32,
    alpha_und: int | None = None,
    rank_gen: int = 64,
    alpha_gen: int | None = None,
    dropout: float = 0.05,
    gen_arch: str = "pure_k1",
    share_input_basis: bool = False,
    adapter_name: str = "default",
) -> tuple[nn.Module, dict[str, Any]]:
    """Attach a single permanent unified PEFT adapter covering `_und` and `_mot_gen`.

    Zero `set_adapter()` calls during training or inference. Supports `--share-input-basis`
    (shared `A` with independent `B_und`, `B_gen`) and optional `--gen-arch prefix_gated_k2`.
    """
    from peft import LoraConfig, get_peft_model

    if gen_arch not in ("pure_k1", "prefix_gated_k2"):
        raise ValueError(f"Unsupported gen_arch={gen_arch!r}; expected 'pure_k1' or 'prefix_gated_k2'")

    r_und = int(rank_und)
    a_und = int(alpha_und) if alpha_und is not None else 2 * r_und
    r_gen = int(rank_gen)
    a_gen = int(alpha_gen) if alpha_gen is not None else 2 * r_gen

    for p in language_backbone.parameters():
        p.requires_grad_(False)

    rank_pattern = {MOT_GEN_RANK_PATTERN_KEY: r_gen} if r_gen != r_und else {}
    alpha_pattern = {MOT_GEN_RANK_PATTERN_KEY: a_gen} if a_gen != a_und else {}

    cfg = LoraConfig(
        r=r_und,
        lora_alpha=a_und,
        lora_dropout=float(dropout),
        bias="none",
        target_modules=UNIFIED_LORA_TARGET_REGEX,
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
    )
    peft_model = get_peft_model(language_backbone, cfg, adapter_name=adapter_name)

    shared_pairs: list[dict[str, Any]] = []
    if share_input_basis:
        shared_pairs = _apply_shared_input_basis(peft_model, adapter_name=adapter_name)

    k2_attached = 0
    if gen_arch == "prefix_gated_k2":
        k2_attached = _attach_prefix_gated_k2_branches(
            peft_model,
            rank_gen=r_gen,
            alpha_gen=a_gen,
            dropout=float(dropout),
            adapter_name=adapter_name,
        )

    inv = verify_unified_trainable_invariants(peft_model)
    folded_deltas = getattr(language_backbone, "_uniflow_folded_deltas", None)
    if folded_deltas:
        peft_model._uniflow_folded_deltas = folded_deltas
    info = {
        **inv,
        "gen_arch": gen_arch,
        "rank_und": r_und,
        "alpha_und": a_und,
        "rank_gen": r_gen,
        "alpha_gen": a_gen,
        "share_input_basis": bool(share_input_basis),
        "shared_pair_count": len(shared_pairs),
        "k2_branches_attached": k2_attached,
        "adapter_name": adapter_name,
        "has_folded_base_deltas": bool(folded_deltas),
    }
    return peft_model, info


def _load_peft_weights_and_scaling(
    ckpt_path: str | Path,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, float]], dict[str, Any]]:
    """Load `(lora_A, lora_B, scaling)` per normalized module suffix from a PEFT dir or `.pt` file."""
    p = Path(ckpt_path)
    cfg: dict[str, Any] = {}
    sd: dict[str, torch.Tensor] = {}

    if p.is_dir():
        def _has_adapter_weights(d: Path) -> bool:
            return (
                (d / "adapter_model.safetensors").is_file()
                or (d / "adapter_model.bin").is_file()
                or (d / "lora_weights.pt").is_file()
            )

        # Auto-probe standard checkpoint subdirectories if caller passed a parent dir (e.g. `ckpt_step_000200`)
        if not (p / "adapter_config.json").is_file() and not _has_adapter_weights(p):
            for sub in ("lora_adapter", "und_lora_adapter", "standard_peft_export", "unified_lora"):
                cand = p / sub
                if cand.is_dir() and ((cand / "adapter_config.json").is_file() or _has_adapter_weights(cand)):
                    p = cand
                    break

        cfg_file = p / "adapter_config.json"
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        st_file = p / "adapter_model.safetensors"
        bin_file = p / "adapter_model.bin"
        pt_file = p / "lora_weights.pt"
        if st_file.is_file():
            from safetensors.torch import load_file

            sd = load_file(str(st_file), device="cpu")
        elif bin_file.is_file():
            sd = torch.load(bin_file, map_location="cpu", weights_only=False)
        elif pt_file.is_file():
            sd = torch.load(pt_file, map_location="cpu", weights_only=False)
        else:
            raise FileNotFoundError(f"No PEFT adapter weights found under {p}")
    elif p.is_file():
        if p.suffix == ".safetensors":
            from safetensors.torch import load_file

            sd = load_file(str(p), device="cpu")
        else:
            sd = torch.load(p, map_location="cpu", weights_only=False)
        cfg_file = p.parent / "adapter_config.json"
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError(f"Warmstart checkpoint does not exist: {p}")

    default_r = int(cfg.get("r", 16))
    default_alpha = float(cfg.get("lora_alpha", default_r * 2))
    rank_pat = dict(cfg.get("rank_pattern") or {})
    alpha_pat = dict(cfg.get("alpha_pattern") or {})

    by_mod: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    for k, v in sd.items():
        # Normalize keys like `base_model.model.layers.0.self_attn.q_proj.lora_A[.default].weight`
        m = re.match(r"^(?:base_model\.model\.)?(?P<mod>.+?)\.(?P<ab>lora_A|lora_B)(?:\.[^.]+)?\.weight$", k)
        if not m:
            continue
        by_mod[m.group("mod")][m.group("ab")] = v.detach().cpu()

    parsed: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for mod_key, pair in by_mod.items():
        if "lora_A" not in pair or "lora_B" not in pair:
            continue
        a_w = pair["lora_A"]
        b_w = pair["lora_B"]
        r_eff = int(a_w.shape[0])
        alpha_eff = default_alpha
        for pat, val in alpha_pat.items():
            if re.search(pat, mod_key):
                alpha_eff = float(val)
                break
        if not cfg and r_eff > 0:
            alpha_eff = float(2 * r_eff)
        else:
            for pat, val in rank_pat.items():
                if re.search(pat, mod_key):
                    r_eff = int(val)
                    break
        scaling = float(alpha_eff) / float(max(1, r_eff))
        parsed[mod_key] = (a_w, b_w, scaling)
    return parsed, cfg


def warmstart_fold_ckpts_into_base(
    language_backbone: nn.Module,
    ckpt_paths: Sequence[str | Path],
) -> dict[str, Any]:
    """Fold previously verified LoRA deltas (`delta_W = scaling * B @ A`) directly into base Linear weights.

    Also records exact folded `(A_old, B_old, scaling_old)` factors on `language_backbone._uniflow_folded_deltas`
    so `export_standard_peft_adapter()` can emit both `meta.json` (`requires_folded_base=True`) and
    complete combined factors (`delta_old + delta_new`) directly reproducible on the untouched official base.
    """
    linear_map: dict[str, nn.Linear] = {
        name: mod for name, mod in language_backbone.named_modules() if isinstance(mod, nn.Linear)
    }
    folded = 0
    skipped = 0
    folded_deltas: dict[str, list[tuple[torch.Tensor, torch.Tensor, float]]] = defaultdict(list)
    for ckpt in ckpt_paths:
        parsed, _ = _load_peft_weights_and_scaling(ckpt)
        for mod_key, (a_w, b_w, scaling) in parsed.items():
            resolved_name: str | None = None
            target = linear_map.get(mod_key)
            if target is not None:
                resolved_name = mod_key
            else:
                for lname, lmod in linear_map.items():
                    if lname.endswith(mod_key) or mod_key.endswith(lname):
                        target = lmod
                        resolved_name = lname
                        break
            if target is None or resolved_name is None:
                skipped += 1
                continue
            with torch.no_grad():
                delta = (b_w.float() @ a_w.float()) * float(scaling)
                if tuple(delta.shape) != tuple(target.weight.shape):
                    skipped += 1
                    continue
                target.weight.add_(delta.to(device=target.weight.device, dtype=target.weight.dtype))
                folded_deltas[resolved_name].append((a_w.detach().cpu().clone(), b_w.detach().cpu().clone(), float(scaling)))
                folded += 1
    language_backbone._uniflow_folded_deltas = dict(folded_deltas)
    return {
        "mode": "fold_into_base",
        "folded_modules": folded,
        "skipped_modules": skipped,
        "recorded_folded_keys": len(folded_deltas),
    }


def warmstart_subspace_init(
    peft_model: nn.Module,
    ckpt_paths: Sequence[str | Path],
    adapter_name: str = "default",
) -> dict[str, Any]:
    """Initialize unified LoRA `(A, B)` via row-space union SVD + exact least-squares `B` projection.

    Works seamlessly for both independent `A` and `--share-input-basis` (`SharedBasisLoraA`).
    """
    from peft.tuners.lora import LoraLayer

    # Merge all old deltas keyed by normalized module name
    old_by_mod: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for ckpt in ckpt_paths:
        parsed, _ = _load_peft_weights_and_scaling(ckpt)
        old_by_mod.update(parsed)

    # Index current LoraLayers by normalized name (stripping `base_model.model.`)
    lora_mods: dict[str, Any] = {}
    for full_name, mod in peft_model.named_modules():
        if isinstance(mod, LoraLayer) and adapter_name in mod.lora_A and adapter_name in mod.lora_B:
            norm_name = re.sub(r"^base_model\.model\.", "", full_name)
            lora_mods[norm_name] = mod

    # Group paired modules sharing a `SharedBasisLoraA`
    by_shared_id: dict[int, list[tuple[str, Any]]] = defaultdict(list)
    for norm_name, mod in lora_mods.items():
        a_mod = mod.lora_A[adapter_name]
        shared_lin = a_mod.shared_linear if isinstance(a_mod, SharedBasisLoraA) else a_mod
        by_shared_id[id(shared_lin)].append((norm_name, mod))

    initialized = 0
    for group in by_shared_id.values():
        matched_entries: list[tuple[str, Any, torch.Tensor, torch.Tensor, float]] = []
        for norm_name, mod in group:
            hit = old_by_mod.get(norm_name)
            if hit is not None:
                matched_entries.append((norm_name, mod, hit[0], hit[1], hit[2]))
        if not matched_entries:
            continue

        # Build row-space union from all old `A` matrices in this shared group
        row_blocks: list[torch.Tensor] = []
        for _, _, a_old, b_old, sc_old in matched_entries:
            # Weight row space by column norms of B so high-energy directions dominate SVD
            b_norms = b_old.float().norm(dim=0, keepdim=True).T.clamp_min(1e-6) * float(sc_old)
            row_blocks.append(a_old.float() * b_norms)
        stacked = torch.cat(row_blocks, dim=0)  # [sum_r_old, in_f]
        _, _, vh = torch.linalg.svd(stacked, full_matrices=False)  # [min(R, in_f), in_f]

        # Populate shared linear first
        first_a = group[0][1].lora_A[adapter_name]
        shared_lin = first_a.shared_linear if isinstance(first_a, SharedBasisLoraA) else first_a
        r_shared = int(shared_lin.out_features)
        in_f = int(shared_lin.in_features)
        k_take = min(r_shared, int(vh.shape[0]))
        with torch.no_grad():
            if k_take > 0:
                shared_lin.weight[:k_take].copy_(vh[:k_take].to(device=shared_lin.weight.device, dtype=shared_lin.weight.dtype))
            # Populate extra_linear (if any member has SharedBasisLoraA with extra rows)
            for _, mod in group:
                a_m = mod.lora_A[adapter_name]
                if isinstance(a_m, SharedBasisLoraA) and a_m.extra_linear is not None:
                    r_ext = int(a_m.extra_linear.out_features)
                    rem = vh[k_take : k_take + r_ext]
                    if rem.shape[0] > 0:
                        a_m.extra_linear.weight[: rem.shape[0]].copy_(
                            rem.to(device=a_m.extra_linear.weight.device, dtype=a_m.extra_linear.weight.dtype)
                        )

            # Exact least-squares projection `B_new = (delta_W / scaling_new) @ pinv(A_new)`
            for _, mod, a_old, b_old, sc_old in matched_entries:
                a_new = mod.lora_A[adapter_name].weight.detach().float().cpu()  # [r_new, in_f]
                delta_w = (b_old.float() @ a_old.float()) * float(sc_old)       # [out_f, in_f]
                sc_new = float(mod.scaling[adapter_name])
                if a_new.shape[1] != in_f or abs(sc_new) < 1e-12:
                    continue
                pinv_a = torch.linalg.pinv(a_new)  # [in_f, r_new]
                b_new = (delta_w @ pinv_a) / sc_new
                b_mod = mod.lora_B[adapter_name]
                if tuple(b_new.shape) == tuple(b_mod.weight.shape):
                    b_mod.weight.copy_(b_new.to(device=b_mod.weight.device, dtype=b_mod.weight.dtype))
                    initialized += 1

    return {"mode": "subspace_init", "initialized_modules": initialized}


def export_standard_peft_adapter(
    peft_model: nn.Module,
    export_dir: str | Path,
    adapter_name: str = "default",
    *,
    folded_deltas: Mapping[str, Sequence[tuple[torch.Tensor, torch.Tensor, float]]] | None = None,
    warmstart_mode: str | None = None,
) -> Path:
    """Export unified LoRA (including `--share-input-basis` shared `A`) to a 100% standard PEFT directory.

    - Expands every `SharedBasisLoraA` into an independent contiguous `lora_A.weight` tensor so
      vanilla `PeftModel.from_pretrained(base_model, export_dir)` + `merge_and_unload()` works with
      zero custom classes and exact numerical equivalence (< 1e-5).
    - Always writes `meta.json` recording `requires_folded_base` and `warmstart_mode`.
    - When `fold_into_base` was explicitly used (`folded_deltas` recorded on `peft_model`), concatenates
      old + new low-rank factors (`[A_old; A_new]`, `[s_old*B_old, s_new*B_new]` with `alpha_comb = r_comb`,
      so `scaling == 1.0`) so the exported adapter is 100% reproducible directly on top of the untouched
      official Apache-2.0 base with zero lost warmstart weights!
    """
    import copy
    from peft.tuners.lora import LoraLayer
    from safetensors.torch import save_file

    out = Path(export_dir)
    out.mkdir(parents=True, exist_ok=True)

    folded_map = dict(folded_deltas) if folded_deltas is not None else dict(getattr(peft_model, "_uniflow_folded_deltas", None) or {})
    has_folded = bool(folded_map)

    export_cfg = copy.deepcopy(peft_model.peft_config[adapter_name])
    orig_rank_pat = dict(getattr(export_cfg, "rank_pattern", None) or {})
    orig_alpha_pat = dict(getattr(export_cfg, "alpha_pattern", None) or {})
    per_mod_rank_pat: dict[str, int] = {}
    per_mod_alpha_pat: dict[str, float | int] = {}

    # Materialized, cloned, contiguous standard PEFT state dict (zero shared storage!)
    state_dict: dict[str, torch.Tensor] = {}
    combined_modules = 0
    for mod_name, mod in peft_model.named_modules():
        if not isinstance(mod, LoraLayer):
            continue
        if adapter_name not in mod.lora_A or adapter_name not in mod.lora_B:
            continue
        a_w = mod.lora_A[adapter_name].weight.detach().cpu().clone().contiguous()
        b_w = mod.lora_B[adapter_name].weight.detach().cpu().clone().contiguous()
        norm_name = re.sub(r"^base_model\.model\.", "", mod_name)
        pat_key = re.escape(norm_name)

        old_entries = folded_map.get(norm_name)
        if old_entries:
            out_dtype = a_w.dtype
            sc_new = float(mod.scaling[adapter_name])
            a_parts = [a_old.float() for a_old, _, _ in old_entries] + [a_w.float()]
            b_parts = [b_old.float() * float(sc_old) for _, b_old, sc_old in old_entries] + [b_w.float() * sc_new]
            a_comb = torch.cat(a_parts, dim=0).to(dtype=out_dtype).contiguous()
            b_comb = torch.cat(b_parts, dim=1).to(dtype=out_dtype).contiguous()
            r_comb = int(a_comb.shape[0])
            per_mod_rank_pat[pat_key] = r_comb
            per_mod_alpha_pat[pat_key] = r_comb
            state_dict[f"{mod_name}.lora_A.weight"] = a_comb
            state_dict[f"{mod_name}.lora_B.weight"] = b_comb
            combined_modules += 1
        else:
            r_cur = int(a_w.shape[0])
            a_cur = int(round(float(mod.scaling[adapter_name]) * float(r_cur)))
            per_mod_rank_pat[pat_key] = r_cur
            per_mod_alpha_pat[pat_key] = a_cur
            state_dict[f"{mod_name}.lora_A.weight"] = a_w
            state_dict[f"{mod_name}.lora_B.weight"] = b_w

    if not state_dict:
        raise RuntimeError("No LoraLayer weights found to export.")

    if combined_modules > 0:
        # Use exact per-module entries (no broad wildcard that JSON key-sorting could reorder ahead!)
        export_cfg.rank_pattern = per_mod_rank_pat
        export_cfg.alpha_pattern = per_mod_alpha_pat
    else:
        export_cfg.rank_pattern = orig_rank_pat
        export_cfg.alpha_pattern = orig_alpha_pat
    export_cfg.save_pretrained(str(out))
    save_file(state_dict, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})

    meta_payload = {
        "requires_folded_base": bool(has_folded),
        "warmstart_mode": warmstart_mode or ("fold_into_base" if has_folded else "subspace_init"),
        "combined_delta_exported": bool(combined_modules > 0),
        "combined_modules": int(combined_modules),
        "official_base_compatible": True,
        "adapter_name": adapter_name,
    }
    (out / "meta.json").write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# 1b. P0-1: `_und` SDPA Attention Patch + Memory-Safe Gradient Checkpointing
# ---------------------------------------------------------------------------


def _repeat_kv_heads(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, num_kv_heads, n_rep, slen, head_dim)
        .reshape(batch, num_kv_heads * n_rep, slen, head_dim)
    )


def _patch_qwen3_und_sdpa_and_batch_indexes(model: nn.Module) -> int:
    """Ensure every SenseNova `Qwen3Attention.forward_und` uses O(L) SDPA (preserving 4D block-causal mask)
    and supports BOTH 2D `[3, L]` and 3D batched `[3, B, L]` `indexes`."""
    import types

    patched = 0
    seen_ids: set[int] = set()
    roots: list[nn.Module] = [model]
    lm_base = _unwrap_lm_base(model)
    if lm_base is not None:
        roots.append(lm_base)
    all_mods: list[nn.Module] = []
    for root in roots:
        for mod in root.modules():
            if id(mod) not in seen_ids:
                seen_ids.add(id(mod))
                all_mods.append(mod)
    for mod in all_mods:
        if not (
            hasattr(mod, "forward_und")
            and hasattr(mod, "q_proj")
            and hasattr(mod, "k_proj")
            and hasattr(mod, "v_proj")
            and hasattr(mod, "o_proj")
            and hasattr(mod, "rotary_emb")
            and hasattr(mod, "rotary_emb_hw")
        ):
            continue

        def _forward_und_sdpa(
            self,
            hidden_states: torch.Tensor,
            indexes: torch.Tensor | None,
            attention_mask: torch.Tensor | None,
            past_key_values: Any = None,
            cache_position: torch.Tensor | None = None,
            **kwargs,
        ):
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

            # Support both `[3, L]` (single sample) and `[3, B, L]` (true batched UND forward)
            pos_t = indexes[0].unsqueeze(0) if indexes.ndim == 2 else indexes[0]
            pos_h = indexes[1].unsqueeze(0) if indexes.ndim == 2 else indexes[1]
            pos_w = indexes[2].unsqueeze(0) if indexes.ndim == 2 else indexes[2]

            def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
                cos_u = cos.unsqueeze(1)
                sin_u = sin.unsqueeze(1)
                q_half1, q_half2 = q[..., : q.shape[-1] // 2], q[..., q.shape[-1] // 2 :]
                k_half1, k_half2 = k[..., : k.shape[-1] // 2], k[..., k.shape[-1] // 2 :]
                q_rot = torch.cat((-q_half2, q_half1), dim=-1)
                k_rot = torch.cat((-k_half2, k_half1), dim=-1)
                return (q * cos_u) + (q_rot * sin_u), (k * cos_u) + (k_rot * sin_u)

            cos_t, sin_t = self.rotary_emb(hidden_states, pos_t)
            query_states_t, key_states_t = _apply_rope(query_states_t, key_states_t, cos_t, sin_t)

            cos_h, sin_h = self.rotary_emb_hw(hidden_states, pos_h)
            query_states_h, key_states_h = _apply_rope(query_states_h, key_states_h, cos_h, sin_h)

            cos_w, sin_w = self.rotary_emb_hw(hidden_states, pos_w)
            query_states_w, key_states_w = _apply_rope(query_states_w, key_states_w, cos_w, sin_w)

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

            # Optional pure-tensor KV capture hook for checkpointed differentiable `_it2i_prefix_forward`
            kv_capture = kwargs.get("_uniflow_kv_capture", None)
            if kv_capture is not None:
                kv_capture.append((key_states, value_states))

            n_groups = getattr(self, "num_key_value_groups", max(1, query_states.shape[1] // max(1, key_states.shape[1])))
            k_attn = _repeat_kv_heads(key_states, n_groups)
            v_attn = _repeat_kv_heads(value_states, n_groups)

            attn_mask_sdpa = attention_mask
            if attn_mask_sdpa is not None and attn_mask_sdpa.dtype != query_states.dtype:
                attn_mask_sdpa = attn_mask_sdpa.to(device=query_states.device, dtype=query_states.dtype)

            dropout_p = 0.0 if not self.training else float(getattr(self, "attention_dropout", 0.0))
            attn_out = F.scaled_dot_product_attention(
                query_states,
                k_attn,
                v_attn,
                attn_mask=attn_mask_sdpa,
                dropout_p=dropout_p,
                is_causal=False,
                scale=float(self.scaling),
            )
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(*input_shape, -1)
            return self.o_proj(attn_out), None

        mod.forward_und = types.MethodType(_forward_und_sdpa, mod)
        patched += 1
    return patched


def _unwrap_lm_base(model: Any) -> nn.Module | None:
    lm = getattr(model, "language_model", None)
    inner = getattr(lm, "model", None) if lm is not None else None
    if inner is None:
        return None
    base = inner.get_base_model() if hasattr(inner, "get_base_model") else inner
    if hasattr(base, "base_model") and hasattr(base.base_model, "model"):
        base = base.base_model.model
    return base if isinstance(base, nn.Module) else None


def enable_und_sdpa_and_checkpointing(
    model: nn.Module,
    *,
    use_sdpa: bool = True,
    grad_checkpointing: bool = True,
) -> dict[str, Any]:
    """P0-1 OOM Guard: switch `_und` eager attention -> 4D block-causal SDPA & enable gradient checkpointing.

    1. Calls `sensenova_adapter.patch_und_sdpa_attention(model)` when available (safe `hasattr` check),
       and ensures `forward_und` uses `F.scaled_dot_product_attention` with both `[3, L]` and batched
       `[3, B, L]` 3D `indexes`.
    2. When `grad_checkpointing=True`, enables non-reentrant gradient checkpointing on `_und` decoder
       layers AND wraps `_it2i_prefix_forward` with a cache-safe per-layer `checkpoint(..., use_reentrant=False)`
       path so HF `GradientCheckpointingLayer.__call__` never wipes `past_key_values=None` during
       differentiable 4-shot `_und` prefill!
    """
    import types
    from torch.utils.checkpoint import checkpoint as ckpt_fn

    used_track1_patch = False
    sdpa_layers_patched = 0
    if use_sdpa:
        if hasattr(sensenova_adapter_mod, "patch_und_sdpa_attention"):
            sensenova_adapter_mod.patch_und_sdpa_attention(model)
            used_track1_patch = True
        sdpa_layers_patched = _patch_qwen3_und_sdpa_and_batch_indexes(model)

    gc_enabled = False
    prefix_ckpt_wrapped = False
    lm_base = _unwrap_lm_base(model)
    if grad_checkpointing and lm_base is not None:
        if hasattr(lm_base, "gradient_checkpointing_enable"):
            try:
                lm_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                gc_enabled = True
            except TypeError:
                lm_base.gradient_checkpointing_enable()
                gc_enabled = True
        elif hasattr(lm_base, "gradient_checkpointing"):
            lm_base.gradient_checkpointing = True
            gc_enabled = True

        # Wrap `_it2i_prefix_forward` so differentiable prefill (`enable_grad=True`, `use_cache=True`)
        # checkpoints each layer cleanly WITHOUT HF `GradientCheckpointingLayer` wiping `past_key_values=None`!
        if hasattr(model, "_it2i_prefix_forward") and not getattr(model, "_uniflow_prefix_ckpt_wrapped", False):
            orig_prefix_fn = model._it2i_prefix_forward

            def _checkpointed_it2i_prefix_forward(self, emb, idx, mask):
                if not torch.is_grad_enabled():
                    return orig_prefix_fn(emb, idx, mask)

                base = _unwrap_lm_base(self)
                layers = getattr(base, "layers", None) if base is not None else None
                if base is None or layers is None or not len(layers):
                    return orig_prefix_fn(emb, idx, mask)

                from transformers.cache_utils import DynamicCache

                base_cfg = getattr(base, "config", None)
                cache = DynamicCache(config=base_cfg) if (base_cfg is not None and hasattr(base_cfg, "get_text_config")) else DynamicCache()
                h = emb if emb.requires_grad else emb.detach().requires_grad_(True)
                attn_map = mask if isinstance(mask, dict) else {"full_attention": mask}
                if hasattr(base, "current_index"):
                    base.current_index = idx[0].max()

                for layer_idx, decoder_layer in enumerate(layers):
                    attn_m = attn_map.get(getattr(decoder_layer, "attention_type", "full_attention"), attn_map.get("full_attention"))

                    def _run_layer(h_in: torch.Tensor, _layer=decoder_layer, _am=attn_m):
                        kv_buf: list[tuple[torch.Tensor, torch.Tensor]] = []
                        prev_gc = getattr(_layer, "gradient_checkpointing", False)
                        _layer.gradient_checkpointing = False
                        try:
                            h_out = _layer.forward_und(
                                h_in,
                                image_gen_indicators=None,
                                exist_non_image_gen_tokens=True,
                                exist_image_gen_tokens=False,
                                indexes=idx,
                                attention_mask=_am,
                                position_ids=None,
                                past_key_values=None,
                                use_cache=False,
                                cache_position=None,
                                _uniflow_kv_capture=kv_buf,
                            )
                        finally:
                            _layer.gradient_checkpointing = prev_gc
                        if not kv_buf:
                            raise RuntimeError("SDPA KV capture hook did not fire during checkpointed prefix forward.")
                        return h_out, kv_buf[-1][0], kv_buf[-1][1]

                    h, k_l, v_l = ckpt_fn(_run_layer, h, use_reentrant=False)
                    cache.update(k_l, v_l, layer_idx, cache_kwargs=None)

                if hasattr(base, "norm") and base.norm is not None:
                    h = base.norm(h)
                return cache, h

            model._it2i_prefix_forward = types.MethodType(_checkpointed_it2i_prefix_forward, model)
            model._uniflow_prefix_ckpt_wrapped = True
            prefix_ckpt_wrapped = True

    return {
        "used_track1_sdpa_patch": used_track1_patch,
        "sdpa_layers_patched": sdpa_layers_patched,
        "grad_checkpointing_enabled": gc_enabled,
        "prefix_ckpt_wrapped": prefix_ckpt_wrapped,
    }


# ---------------------------------------------------------------------------
# 2. Stratified Optimizer Param Groups
# ---------------------------------------------------------------------------


def build_uniflow_param_groups(
    peft_model: nn.Module,
    mot_bridge: MoTBridge | None = None,
    calibrator: MonotoneFieldCalibrator | None = None,
    *,
    lr_und: float = 2e-5,
    lr_b_gen: float = 3e-5,
    lr_bridge: float = 3e-4,
    lr_bridge_gate: float = 1e-3,
    lr_cal: float = 2e-3,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Build stratified AdamW parameter groups matching Round-2 3/3 specification:

      - `lora_a_and_b_und`: `lr = 2e-5`, `weight_decay = 0.01` (`A` incl. shared `A`, + `B_und`)
      - `lora_b_gen`:       `lr = 3e-5`, `weight_decay = 0.01` (`B_gen` + optional K2 branch)
      - `mot_bridge_body`:  `lr = 3e-4`, `weight_decay = 0.01` (`MoTBridge` conv/MLP/norm layers)
      - `mot_bridge_gates`: `lr = 1e-3`, `weight_decay = 0.0`  (`gamma_1`, `gamma_2`, `gamma_summary`!)
      - `calibrator`:       `lr = 2e-3`, `weight_decay = 0.0`  (`MonotoneFieldCalibrator`)
    """
    seen: set[int] = set()
    lora_a_and_b_und: list[nn.Parameter] = []
    lora_b_gen: list[nn.Parameter] = []

    for name, p in peft_model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if "uniflow_k2_branch" in name:
            lora_b_gen.append(p)
        elif "lora_B" in name and is_mot_gen_module_name(name):
            lora_b_gen.append(p)
        else:
            # All lora_A (shared, _und, or _mot_gen extra_A) + all _und lora_B
            lora_a_and_b_und.append(p)

    bridge_body: list[nn.Parameter] = []
    bridge_gates: list[nn.Parameter] = []
    if mot_bridge is not None:
        for name, p in mot_bridge.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            leaf = name.rsplit(".", 1)[-1]
            if leaf.startswith("gamma_"):
                bridge_gates.append(p)
            else:
                bridge_body.append(p)

    cal_params: list[nn.Parameter] = []
    if calibrator is not None:
        for _, p in calibrator.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            cal_params.append(p)

    groups: list[dict[str, Any]] = []
    if lora_a_and_b_und:
        groups.append(
            {
                "name": "lora_a_and_b_und",
                "params": lora_a_and_b_und,
                "lr": float(lr_und),
                "weight_decay": float(weight_decay),
            }
        )
    if lora_b_gen:
        groups.append(
            {
                "name": "lora_b_gen",
                "params": lora_b_gen,
                "lr": float(lr_b_gen),
                "weight_decay": float(weight_decay),
            }
        )
    if bridge_body:
        groups.append(
            {
                "name": "mot_bridge_body",
                "params": bridge_body,
                "lr": float(lr_bridge),
                "weight_decay": float(weight_decay),
            }
        )
    if bridge_gates:
        groups.append(
            {
                "name": "mot_bridge_gates",
                "params": bridge_gates,
                "lr": float(lr_bridge_gate),
                "weight_decay": 0.0,
            }
        )
    if cal_params:
        groups.append(
            {
                "name": "calibrator",
                "params": cal_params,
                "lr": float(lr_cal),
                "weight_decay": 0.0,
            }
        )
    return groups


def collect_mot_gen_trainable_params(peft_model: nn.Module) -> list[nn.Parameter]:
    """Return deduplicated trainable parameters belonging to `_mot_gen` (for KEEP gradient capping)."""
    seen: set[int] = set()
    out: list[nn.Parameter] = []
    for name, p in peft_model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        if is_mot_gen_module_name(name):
            seen.add(id(p))
            out.append(p)
    return out


# ---------------------------------------------------------------------------
# 3. Differentiable `_und` KV Co-adaptation Gradient Scaling Hook
# ---------------------------------------------------------------------------


class _GradScaleFunction(torch.autograd.Function):
    """Forward exact identity; backward multiplies incoming gradient by scalar `scale`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if grad_output is None:
            return None, None
        return grad_output * ctx.scale, None


def scale_tensor_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Identity in forward pass; multiplies gradient by `scale` in backward pass."""
    if not x.requires_grad:
        return x
    return _GradScaleFunction.apply(x, float(scale))


def scale_kv_cache_gradients(
    past_key_values: Any,
    scale: float,
    detach: bool = False,
) -> int:
    """Attach forward-identity / backward-multiply `kv_grad_scale` hook on `past_key_values` K/V tensors.

    When `detach=True` or `scale <= 0.0`, detaches every K/V tensor so zero gradient reaches `_und`.
    Supports both SenseNova `DynamicCache.layers` (`.keys`, `.values`) and legacy `key_cache`/`value_cache`.
    """
    if past_key_values is None:
        return 0
    hooked = 0
    do_detach = bool(detach) or float(scale) <= 0.0

    if hasattr(past_key_values, "layers") and past_key_values.layers is not None:
        for layer in past_key_values.layers:
            for attr in ("keys", "values"):
                t = getattr(layer, attr, None)
                if not isinstance(t, torch.Tensor):
                    continue
                if do_detach:
                    setattr(layer, attr, t.detach())
                    hooked += 1
                elif t.requires_grad:
                    setattr(layer, attr, scale_tensor_grad(t, float(scale)))
                    hooked += 1
        return hooked

    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for idx in range(len(past_key_values.key_cache)):
            k = past_key_values.key_cache[idx]
            v = past_key_values.value_cache[idx]
            if isinstance(k, torch.Tensor):
                past_key_values.key_cache[idx] = k.detach() if do_detach else (scale_tensor_grad(k, float(scale)) if k.requires_grad else k)
                hooked += 1
            if isinstance(v, torch.Tensor):
                past_key_values.value_cache[idx] = v.detach() if do_detach else (scale_tensor_grad(v, float(scale)) if v.requires_grad else v)
                hooked += 1
    return hooked


# ---------------------------------------------------------------------------
# 4. Pure REPAIR / KEEP / INJECT Losses & Guardrails
# ---------------------------------------------------------------------------


def compute_psnr_from_norm(
    x_pred: torch.Tensor,
    x_target: torch.Tensor,
    mask_hw: torch.Tensor | None = None,
) -> tuple[float, float]:
    """Compute `(psnr_all_db, psnr_roi_db)` on `[0, 1]` scale from `[-1, 1]` tensors."""
    with torch.no_grad():
        p01 = (x_pred.detach().float() * 0.5 + 0.5).clamp(0.0, 1.0)
        t01 = (x_target.detach().float() * 0.5 + 0.5).clamp(0.0, 1.0)
        sq = (p01 - t01).pow(2)
        mse_all = float(sq.mean().item())
        psnr_all = float(-10.0 * math.log10(max(mse_all, 1e-10)))

        psnr_roi = float("nan")
        if mask_hw is not None:
            m = mask_hw.to(device=sq.device, dtype=torch.float32)
            if m.ndim == 2:
                m = m[None, None]
            elif m.ndim == 3:
                m = m[:, None]
            if m.shape[-2:] != sq.shape[-2:]:
                m = (F.interpolate(m, size=sq.shape[-2:], mode="nearest") > 0.5).float()
            if (m > 0.5).any():
                mse_roi = float(((sq * m).sum() / (m.sum().clamp_min(1.0) * float(sq.shape[1]))).item())
                psnr_roi = float(-10.0 * math.log10(max(mse_roi, 1e-10)))
    return psnr_all, psnr_roi


def compute_uniflow_repair_keep_losses(
    x0_rep: torch.Tensor,
    x0_keep: torch.Tensor,
    x_q: torch.Tensor,
    mask_hw: torch.Tensor,
    calibrator: MonotoneFieldCalibrator,
    *,
    d_pretrained: torch.Tensor | None = None,
    x_clean: torch.Tensor | None = None,
    lambda_field: float = 1.0,
    lambda_margin: float = 1.0,
    lambda_idem: float = 2.0,
    lambda_dir_anchor: float = 0.5,
    lambda_repair_clean: float = 10.0,
    lambda_range: float = 0.5,
    lambda_keep: float = 0.05,
    lambda_bg_flow_match: float = 0.0,
    pos_weight: float = 4.0,
    focal_gamma: float = 2.0,
    margin_target: float = 0.20,
) -> dict[str, torch.Tensor]:
    """Compute pure same-weight REPAIR + KEEP losses with mandatory Roundtable guardrails:

      1. HARD-CODED `d_pure = x0_rep - x0_keep.detach()` fed to `L_field`, `L_margin`, `L_dir_anchor`
         so `L_field`/`L_margin` NEVER push `x0_keep` in the opposite direction into artifacts!
      2. `L_keep = ((1 + 2*M) * (x0_keep - x_q)^2).mean()` (3x weight on `M=1` forbidding sneaky repair).
      3. Separate `"repair_main"` and `"keep_weighted"` outputs so `_mot_gen` KEEP gradients can be
         capped cleanly to <= 25% of repair main loss.
    """
    x0_r = x0_rep.float()
    x0_k = x0_keep.float()
    xq = x_q.detach().float()

    m = mask_hw.to(device=x0_r.device, dtype=torch.float32)
    if m.ndim == 2:
        m = m[None, None]
    elif m.ndim == 3:
        m = m[:, None]
    if m.shape[-2:] != x0_r.shape[-2:]:
        m = (F.interpolate(m, size=x0_r.shape[-2:], mode="nearest") > 0.5).float()

    # GUARDRAIL: strictly detach `x0_keep` inside `d_pure` so zero field/margin gradient flows to `x0_keep`!
    d_pure = x0_r - x0_k.detach()
    amp = d_pure.pow(2).sum(dim=1).add(1e-8).sqrt()  # [B, H, W]

    logits = calibrator(amp)
    l_field = field_supervision_loss(
        logits,
        m[:, 0],
        dice_weight=1.0,
        pos_weight=pos_weight,
        focal_gamma=focal_gamma,
    )

    if float(lambda_margin) > 0.0:
        l_margin = compute_margin_loss(amp, m, margin=margin_target)
    else:
        l_margin = x0_r.sum() * 0.0

    bg = 1.0 - m
    l_idem = ((x0_r - xq).pow(2) * bg).sum() / bg.sum().clamp_min(1.0) / float(x0_r.shape[1])
    if float(lambda_bg_flow_match) > 0.0:
        l_bg_flow = (d_pure.pow(2) * bg).sum() / bg.sum().clamp_min(1.0) / float(x0_r.shape[1])
    else:
        l_bg_flow = x0_r.sum() * 0.0

    if float(lambda_dir_anchor) > 0.0 and d_pretrained is not None:
        l_dir = cosine_direction_anchor(d_pure, d_pretrained, m)
    else:
        l_dir = x0_r.sum() * 0.0

    if float(lambda_repair_clean) > 0.0 and x_clean is not None and (m > 0.5).any():
        x_cl = x_clean.detach().float()
        if x_cl.shape[-2:] != x0_r.shape[-2:]:
            x_cl = F.interpolate(x_cl, size=x0_r.shape[-2:], mode="bilinear", align_corners=False)
        l_repair_clean = ((x0_r - x_cl).pow(2) * m).sum() / m.sum().clamp_min(1.0) / float(x0_r.shape[1])
    else:
        l_repair_clean = x0_r.sum() * 0.0

    l_range_rep = (x0_r.abs() - 1.0).clamp_min(0.0).pow(2).mean()

    repair_main = (
        float(lambda_field) * l_field
        + float(lambda_margin) * l_margin
        + float(lambda_idem) * l_idem
        + float(lambda_bg_flow_match) * l_bg_flow
        + float(lambda_dir_anchor) * l_dir
        + float(lambda_repair_clean) * l_repair_clean
        + float(lambda_range) * l_range_rep
    )

    # GUARDRAIL: L_keep applies 3x weight on defect interior M=1 (`1 + 2*M`) to strictly forbid sneaky repair!
    l_keep_raw = ((1.0 + 2.0 * m) * (x0_k - xq).pow(2)).mean()
    l_range_keep = (x0_k.abs() - 1.0).clamp_min(0.0).pow(2).mean()
    keep_weighted = float(lambda_keep) * l_keep_raw + float(lambda_range) * l_range_keep

    psnr_all, psnr_roi = compute_psnr_from_norm(x0_k, xq, m)
    total = repair_main + keep_weighted

    return {
        "total": total,
        "repair_main": repair_main,
        "keep_raw": l_keep_raw,
        "keep_weighted": keep_weighted,
        "field": l_field,
        "margin": l_margin,
        "idem": l_idem,
        "bg_flow": l_bg_flow,
        "dir_anchor": l_dir,
        "repair_clean": l_repair_clean,
        "range": l_range_rep + l_range_keep,
        "psnr_keep_all": torch.tensor(psnr_all, device=x0_r.device),
        "psnr_keep_roi": torch.tensor(psnr_roi, device=x0_r.device),
    }


def backward_repair_keep_with_grad_cap(
    repair_main_loss: torch.Tensor,
    keep_weighted_loss: torch.Tensor,
    mot_gen_params: Sequence[nn.Parameter],
    *,
    cap_ratio: float = 0.25,
    grad_scale: float = 1.0,
    retain_graph_first: bool = False,
) -> dict[str, float]:
    """Backpropagate `repair_main_loss` and `keep_weighted_loss`, capping KEEP's `_mot_gen` grad norm.

    Ensures `||grad_mot_gen(keep_weighted_loss)||_2 <= cap_ratio * ||grad_mot_gen(repair_main_loss)||_2`
    so the KEEP constraint never overwhelms the primary repair/CGF update on `_mot_gen`.
    """
    gen_params = [p for p in mot_gen_params if p.requires_grad]

    # Snapshot any pre-existing accumulated grads on `_mot_gen` (e.g. from prior micro-batches)
    pre_grads: list[torch.Tensor | None] = [
        p.grad.detach().clone() if p.grad is not None else None for p in gen_params
    ]
    for p in gen_params:
        p.grad = None

    # 1. Backward primary repair/CGF loss
    (repair_main_loss * float(grad_scale)).backward(retain_graph=bool(retain_graph_first))
    rep_grads: list[torch.Tensor | None] = [
        p.grad.detach().clone() if p.grad is not None else None for p in gen_params
    ]
    rep_sq = sum(float(g.float().pow(2).sum().item()) for g in rep_grads if g is not None)
    rep_norm = math.sqrt(max(rep_sq, 0.0))

    # 2. Backward KEEP loss cleanly isolated on `_mot_gen`
    for p in gen_params:
        p.grad = None
    (keep_weighted_loss * float(grad_scale)).backward()
    keep_grads: list[torch.Tensor | None] = [
        p.grad.detach() if p.grad is not None else None for p in gen_params
    ]
    keep_sq = sum(float(g.float().pow(2).sum().item()) for g in keep_grads if g is not None)
    keep_norm = math.sqrt(max(keep_sq, 0.0))

    scale_applied = 1.0
    if float(cap_ratio) > 0.0 and rep_norm > 1e-12 and keep_norm > float(cap_ratio) * rep_norm:
        scale_applied = (float(cap_ratio) * rep_norm) / (keep_norm + 1e-12)

    # 3. Combine: pre_grad + rep_grad + scale_applied * keep_grad
    for p, g_pre, g_rep, g_keep in zip(gen_params, pre_grads, rep_grads, keep_grads):
        acc: torch.Tensor | None = None
        if g_pre is not None:
            acc = g_pre
        if g_rep is not None:
            acc = g_rep if acc is None else (acc + g_rep)
        if g_keep is not None:
            gk = g_keep * scale_applied if scale_applied != 1.0 else g_keep
            acc = gk if acc is None else (acc + gk)
        p.grad = acc

    return {
        "rep_gen_grad_norm": rep_norm,
        "keep_gen_grad_norm": keep_norm,
        "keep_grad_scale_applied": scale_applied,
    }


def _sync_tensor_list_ddp_active_aware(
    tensors: list[torch.Tensor | None],
    ref_params: Sequence[nn.Parameter],
) -> tuple[list[torch.Tensor | None], int, int]:
    """Active-mask-aware DDP all-reduce for a parallel gradient list (preserving `None` for globally inactive params)."""
    n = len(ref_params)
    if n == 0:
        return tensors, 0, 0

    first_dev = ref_params[0].device
    local_flags = [
        1 if (g is not None and bool((g != 0).any().item())) else 0
        for g in tensors
    ]

    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if is_dist:
        flag_t = torch.tensor(local_flags, dtype=torch.int32, device=first_dev)
        dist.all_reduce(flag_t, op=dist.ReduceOp.MAX)
        global_flags = flag_t.tolist()
    else:
        global_flags = local_flags

    out: list[torch.Tensor | None] = [None] * n
    by_key: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = defaultdict(list)
    active_count = 0
    inactive_count = 0

    for i, (g, p, is_act) in enumerate(zip(tensors, ref_params, global_flags)):
        if not is_act:
            out[i] = None
            inactive_count += 1
            continue
        active_count += 1
        g_eff = g if g is not None else torch.zeros_like(p.data)
        out[i] = g_eff
        if is_dist:
            by_key[(g_eff.device, g_eff.dtype)].append(g_eff)

    if is_dist and by_key:
        inv_ws = 1.0 / float(dist.get_world_size())
        for grads in by_key.values():
            if len(grads) == 1:
                dist.all_reduce(grads[0], op=dist.ReduceOp.SUM)
                grads[0].mul_(inv_ws)
                continue
            flat = torch._utils._flatten_dense_tensors(grads)
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.mul_(inv_ws)
            for g_dst, synced in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
                g_dst.copy_(synced)

    return out, active_count, inactive_count


def sync_gradients_ddp_active_aware(params: Sequence[nn.Parameter]) -> dict[str, int]:
    """P1-3a: Active-mask-aware coalesced DDP gradient sync that preserves `p.grad = None` for inactive params.

    First all-reduces a global active mask (1 iff at least one rank produced a non-zero gradient).
    - Globally inactive params (`global_active == 0`) strictly keep `p.grad = None`, so `AdamW`
      skips momentum & weight-decay updates on unused experts during interleaved steps!
    - Globally active params (`global_active == 1`) are coalesced per-dtype and averaged across ranks.
    """
    req_params = [p for p in params if p.requires_grad]
    if not req_params:
        return {"active_params": 0, "inactive_params": 0}
    grads = [p.grad for p in req_params]
    synced, n_act, n_inact = _sync_tensor_list_ddp_active_aware(grads, req_params)
    for p, g in zip(req_params, synced):
        p.grad = g
    return {"active_params": n_act, "inactive_params": n_inact}


def accumulate_repair_keep_split_grads(
    repair_main_loss: torch.Tensor,
    keep_weighted_loss: torch.Tensor,
    mot_gen_params: Sequence[nn.Parameter],
    rep_grad_acc: list[torch.Tensor | None],
    keep_grad_acc: list[torch.Tensor | None],
    *,
    grad_scale: float = 1.0,
    retain_graph_first: bool = False,
) -> None:
    """Accumulate `repair_main` and `keep_weighted` gradients on `_mot_gen` into separate buffers.

    Non-`_mot_gen` parameters (e.g. `calibrator`, `_und` KV) accumulate normally into `.grad`, while
    `_mot_gen` gradients are split into `(rep_grad_acc, keep_grad_acc)` so the 25% KEEP norm cap
    can be applied on globally DDP-aggregated gradients in `sync_and_cap_global_repair_keep_grads`.
    """
    gen_params = [p for p in mot_gen_params if p.requires_grad]
    if len(rep_grad_acc) != len(gen_params) or len(keep_grad_acc) != len(gen_params):
        raise ValueError("rep_grad_acc and keep_grad_acc must match length of trainable mot_gen_params.")

    for p in gen_params:
        p.grad = None

    (repair_main_loss * float(grad_scale)).backward(retain_graph=bool(retain_graph_first))
    for i, p in enumerate(gen_params):
        if p.grad is not None:
            g = p.grad.detach()
            rep_grad_acc[i] = g.clone() if rep_grad_acc[i] is None else (rep_grad_acc[i] + g)
            p.grad = None

    (keep_weighted_loss * float(grad_scale)).backward()
    for i, p in enumerate(gen_params):
        if p.grad is not None:
            g = p.grad.detach()
            keep_grad_acc[i] = g.clone() if keep_grad_acc[i] is None else (keep_grad_acc[i] + g)
            p.grad = None


def sync_and_cap_global_repair_keep_grads(
    all_trainable: Sequence[nn.Parameter],
    mot_gen_params: Sequence[nn.Parameter],
    rep_grad_acc: list[torch.Tensor | None],
    keep_grad_acc: list[torch.Tensor | None],
    *,
    cap_ratio: float = 0.25,
) -> dict[str, float]:
    """P1-3a: Globally sync non-`_mot_gen`, `rep_grad_acc`, and `keep_grad_acc` (active-aware),
    then enforce `||global_keep_gen||_2 <= cap_ratio * ||global_rep_gen||_2` on aggregated gradients."""
    gen_params = [p for p in mot_gen_params if p.requires_grad]
    gen_ids = {id(p) for p in gen_params}
    other_params = [p for p in all_trainable if p.requires_grad and id(p) not in gen_ids]

    other_stats = sync_gradients_ddp_active_aware(other_params)
    rep_synced, rep_act, _ = _sync_tensor_list_ddp_active_aware(rep_grad_acc, gen_params)
    keep_synced, keep_act, _ = _sync_tensor_list_ddp_active_aware(keep_grad_acc, gen_params)

    rep_sq = sum(float(g.float().pow(2).sum().item()) for g in rep_synced if g is not None)
    keep_sq = sum(float(g.float().pow(2).sum().item()) for g in keep_synced if g is not None)
    rep_norm = math.sqrt(max(rep_sq, 0.0))
    keep_norm = math.sqrt(max(keep_sq, 0.0))

    scale_applied = 1.0
    if float(cap_ratio) > 0.0 and rep_norm > 1e-12 and keep_norm > float(cap_ratio) * rep_norm:
        scale_applied = (float(cap_ratio) * rep_norm) / (keep_norm + 1e-12)

    gen_active = 0
    gen_inactive = 0
    for p, g_rep, g_keep in zip(gen_params, rep_synced, keep_synced):
        if g_rep is None and g_keep is None:
            p.grad = None
            gen_inactive += 1
            continue
        gen_active += 1
        acc: torch.Tensor | None = g_rep
        if g_keep is not None:
            gk = g_keep * scale_applied if scale_applied != 1.0 else g_keep
            acc = gk if acc is None else (acc + gk)
        p.grad = acc

    return {
        "rep_gen_grad_norm": rep_norm,
        "keep_gen_grad_norm": keep_norm,
        "keep_grad_scale_applied": scale_applied,
        "active_params": float(other_stats["active_params"] + gen_active),
        "inactive_params": float(other_stats["inactive_params"] + gen_inactive),
        "rep_gen_active": float(rep_act),
        "keep_gen_active": float(keep_act),
    }


def compute_text_contrast_loss(
    v_pred_pos: torch.Tensor,
    v_pred_neg: torch.Tensor,
    v_target: torch.Tensor,
    mask_hw: torch.Tensor,
    *,
    margin: float = 0.05,
    beta: float = 10.0,
) -> torch.Tensor:
    """Mismatched-text contrast margin loss under identical `(image, mask, noise)`.

    Enforces `MSE_M(v_pred_neg, v_target) - MSE_M(v_pred_pos, v_target) >= margin` via smooth
    softplus hinge so text prompts causally steer the synthesized defect appearance inside `M=1`.
    """
    vp = v_pred_pos.float()
    vn = v_pred_neg.float()
    vt = v_target.detach().float()
    m = mask_hw.to(device=vp.device, dtype=torch.float32)
    if m.ndim == 2:
        m = m[None, None]
    elif m.ndim == 3:
        m = m[:, None]
    if m.shape[-2:] != vp.shape[-2:]:
        m = (F.interpolate(m, size=vp.shape[-2:], mode="nearest") > 0.5).float()
    if not (m > 0.5).any():
        return vp.sum() * 0.0

    denom = m.sum().clamp_min(1.0) * float(vp.shape[1])
    err_pos = ((vp - vt).pow(2) * m).sum() / denom
    err_neg = ((vn - vt).pow(2) * m).sum() / denom
    b = float(beta)
    return F.softplus(b * (float(margin) - (err_neg - err_pos))) / b


def compute_signed_paired_loss(
    d_rep: torch.Tensor | None,
    d_inj: torch.Tensor | None,
    x_n: torch.Tensor,
    x_a: torch.Tensor,
    mask_hw: torch.Tensor,
    *,
    antisym_weight: float = 0.5,
) -> torch.Tensor:
    """Signed paired bidirectional displacement loss `L_pair` on paired `(x_n, x_a, M)`.

    - In injection direction (`x_n -> x_a`): target signed vector on `M=1` is `+(x_a - x_n)`.
    - In repair direction (`x_a -> x_n`): target signed vector on `M=1` is `-(x_a - x_n) = (x_n - x_a)`.
    - When both `d_rep` and `d_inj` are supplied, additionally enforces bidirectional antisymmetry
      `||d_rep + d_inj||^2_{M=1}` and signed cosine opposition `1 + cos(d_rep, d_inj)` on `M=1`.
    """
    ref = d_inj if d_inj is not None else d_rep
    if ref is None:
        raise ValueError("At least one of `d_rep` or `d_inj` must be provided.")
    xn = x_n.detach().float()
    xa = x_a.detach().float()
    m = mask_hw.to(device=ref.device, dtype=torch.float32)
    if m.ndim == 2:
        m = m[None, None]
    elif m.ndim == 3:
        m = m[:, None]
    if m.shape[-2:] != ref.shape[-2:]:
        m = (F.interpolate(m, size=ref.shape[-2:], mode="nearest") > 0.5).float()
    if not (m > 0.5).any():
        return ref.float().sum() * 0.0

    denom = m.sum().clamp_min(1.0) * float(ref.shape[1])
    delta_gt_inj = xa - xn  # signed vector pointing normal -> anomaly
    terms: list[torch.Tensor] = []

    if d_inj is not None:
        di = d_inj.float()
        l_inj_signed = ((di - delta_gt_inj).pow(2) * m).sum() / denom
        l_inj_cos = cosine_direction_anchor(di, delta_gt_inj, m)
        terms.append(l_inj_signed + 0.25 * l_inj_cos)

    if d_rep is not None:
        dr = d_rep.float()
        delta_gt_rep = -delta_gt_inj
        l_rep_signed = ((dr - delta_gt_rep).pow(2) * m).sum() / denom
        l_rep_cos = cosine_direction_anchor(dr, delta_gt_rep, m)
        terms.append(l_rep_signed + 0.25 * l_rep_cos)

    if d_rep is not None and d_inj is not None and float(antisym_weight) > 0.0:
        dr = d_rep.float()
        di = d_inj.float()
        l_anti = ((dr + di).pow(2) * m).sum() / denom
        terms.append(float(antisym_weight) * l_anti)

    return torch.stack(terms).mean()


def compute_uniflow_injection_losses(
    v_pred_img: torch.Tensor,
    x0_pred: torch.Tensor,
    x_n: torch.Tensor,
    x_a: torch.Tensor,
    img_t: torch.Tensor,
    one_minus_t: float | torch.Tensor,
    t_val: float,
    mask_hw: torch.Tensor,
    *,
    v_pred_neg_img: torch.Tensor | None = None,
    d_rep_pair: torch.Tensor | None = None,
    lambda_inj_vel: float = 1.0,
    lambda_inj_idem: float = 2.0,
    lambda_inj_detail: float = 0.1,
    inj_detail_t_min: float = 0.75,
    lambda_text_contrast: float = 0.1,
    text_contrast_margin: float = 0.05,
    lambda_pair: float = 0.2,
    lambda_range: float = 0.5,
    lambda_inject_bg: float = 0.0,
    inject_bg_dilate_px: int = 2,
) -> dict[str, torch.Tensor]:
    """Compute UniFlow controllable defect-injection losses:

      - `L_inj_vel`: pixel-space velocity MSE strictly inside `M=1`
      - `L_inj_idem`: fixed-point idempotence MSE strictly outside `M=0`
      - `L_inj_detail`: Sobel/L1 high-frequency detail ONLY when `t_val > inj_detail_t_min` (0.75)!
      - `L_text_contrast`: mismatched-prompt contrast margin under same `(x_n, mask, img_t, t)`
      - `L_pair`: signed paired bidirectional displacement loss on `(x_n, x_a, M)`
      - `L_range`: `[-1, 1]` physical range guard
      - `L_inject_bg` (v3): mask-exterior velocity preservation MSE on `1 - dilated_mask` matching
        the clean identity velocity target `v_clean = (x_n - img_t) / (1 - t)` (0.0 by default for v2 compat)
    """
    vp = v_pred_img.float()
    x0_p = x0_pred.float()
    xn = x_n.detach().float()
    xa = x_a.detach().float()
    zt = img_t.detach().float()

    m = mask_hw.to(device=vp.device, dtype=torch.float32)
    if m.ndim == 2:
        m = m[None, None]
    elif m.ndim == 3:
        m = m[:, None]
    if m.shape[-2:] != vp.shape[-2:]:
        m = (F.interpolate(m, size=vp.shape[-2:], mode="nearest") > 0.5).float()

    if isinstance(one_minus_t, torch.Tensor):
        denom = one_minus_t.to(device=vp.device, dtype=torch.float32)
        while denom.ndim < vp.ndim:
            denom = denom.unsqueeze(-1)
    else:
        denom = float(one_minus_t)

    v_target = (xa - zt) / denom
    ch = float(vp.shape[1])

    if (m > 0.5).any():
        l_inj_vel = ((vp - v_target).pow(2) * m).sum() / m.sum().clamp_min(1.0) / ch
    else:
        l_inj_vel = vp.sum() * 0.0

    bg = 1.0 - m
    if (bg > 0.5).any():
        l_inj_idem = ((x0_p - xn).pow(2) * bg).sum() / bg.sum().clamp_min(1.0) / ch
    else:
        l_inj_idem = x0_p.sum() * 0.0

    # Strictly apply high-frequency detail loss ONLY at low-noise timesteps `t > 0.75`!
    if float(lambda_inj_detail) > 0.0 and float(t_val) > float(inj_detail_t_min) and (m > 0.5).any():
        l_inj_detail, l_inj_l1, l_inj_sobel = multiscale_sobel_detail_loss(x0_p, xa, m)
    else:
        l_inj_detail = l_inj_l1 = l_inj_sobel = x0_p.sum() * 0.0

    if float(lambda_text_contrast) > 0.0 and v_pred_neg_img is not None and (m > 0.5).any():
        l_text_contrast = compute_text_contrast_loss(
            vp,
            v_pred_neg_img,
            v_target,
            m,
            margin=text_contrast_margin,
        )
    else:
        l_text_contrast = vp.sum() * 0.0

    if float(lambda_pair) > 0.0 and (m > 0.5).any():
        d_inj = x0_p - xn
        l_pair = compute_signed_paired_loss(d_rep=d_rep_pair, d_inj=d_inj, x_n=xn, x_a=xa, mask_hw=m)
    else:
        l_pair = x0_p.sum() * 0.0

    l_range = (x0_p.abs() - 1.0).clamp_min(0.0).pow(2).mean()

    # v3: Explicit mask-exterior velocity preservation loss on (1 - dilated_mask) matching v_clean
    if float(lambda_inject_bg) > 0.0:
        dil_r = max(0, int(inject_bg_dilate_px))
        if dil_r > 0:
            m_dil = F.max_pool2d(m, kernel_size=2 * dil_r + 1, stride=1, padding=dil_r)
        else:
            m_dil = m
        bg_ext = (1.0 - m_dil).clamp(0.0, 1.0)
        if (bg_ext > 0.5).any():
            v_clean = (xn - zt) / denom
            l_inject_bg = ((vp - v_clean).pow(2) * bg_ext).sum() / bg_ext.sum().clamp_min(1.0) / ch
        else:
            l_inject_bg = vp.sum() * 0.0
    else:
        l_inject_bg = vp.sum() * 0.0

    total = (
        float(lambda_inj_vel) * l_inj_vel
        + float(lambda_inj_idem) * l_inj_idem
        + float(lambda_inj_detail) * l_inj_detail
        + float(lambda_text_contrast) * l_text_contrast
        + float(lambda_pair) * l_pair
        + float(lambda_range) * l_range
        + float(lambda_inject_bg) * l_inject_bg
    )
    return {
        "total": total,
        "inj_vel": l_inj_vel,
        "inj_idem": l_inj_idem,
        "inj_detail": l_inj_detail,
        "inj_l1": l_inj_l1,
        "inj_sobel": l_inj_sobel,
        "text_contrast": l_text_contrast,
        "pair": l_pair,
        "range": l_range,
        "inject_bg": l_inject_bg,
    }


# ---------------------------------------------------------------------------
# 5. Clean Base Store (`--clean-base-dir`, `--no-telea`) & Multi-Shot Flow Sampler
# ---------------------------------------------------------------------------


class CleanBaseImageStore:
    """Resolves offline self-repaired clean base images `x_hat_n` from `--clean-base-dir`.

    Supports both `tools/precompute_clean_bases.py` manifests (`manifest.jsonl` /
    `manifest_shard_*_of_*.jsonl` + `images/<h[:2]>/<h[:24]>.png` layout) and direct
    `<category>/<stem>.png` directory layouts.
    """

    def __init__(self, clean_base_dir: str | Path | None) -> None:
        self.root = Path(clean_base_dir) if clean_base_dir is not None else None
        self._by_cat_member: dict[tuple[str, str], Path] = {}
        self._by_member: dict[str, Path] = {}
        self._by_id: dict[str, Path] = {}
        if self.root is not None and self.root.is_dir():
            self._load_manifests()

    def _load_manifests(self) -> None:
        assert self.root is not None
        manifest_files: list[Path] = []
        merged = self.root / "manifest.jsonl"
        if merged.is_file():
            manifest_files.append(merged)
        manifest_files.extend(sorted(self.root.glob("manifest_shard_*_of_*.jsonl")))

        for mf in manifest_files:
            try:
                lines = mf.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                raw_p = rec.get("clean_base_path") or rec.get("clean_base_relpath")
                if not raw_p:
                    continue
                p = Path(str(raw_p))
                if not p.is_absolute():
                    p = self.root / p
                if not p.is_file():
                    rel_p = rec.get("clean_base_relpath")
                    if rel_p and (self.root / str(rel_p)).is_file():
                        p = self.root / str(rel_p)
                    else:
                        continue
                cat = str(rec.get("category") or "")
                mem = str(rec.get("image_member") or "")
                rid = str(rec.get("id") or "")
                if rid:
                    self._by_id.setdefault(rid, p)
                if mem:
                    self._by_member.setdefault(mem, p)
                    if cat:
                        self._by_cat_member.setdefault((cat, mem), p)
                        if mem.startswith(f"{cat}/"):
                            self._by_cat_member.setdefault((cat, mem[len(cat) + 1 :]), p)
                        else:
                            self._by_cat_member.setdefault((cat, f"{cat}/{mem}"), p)

    def lookup(
        self,
        category: str,
        image_member: str | None = None,
        record_id: str | None = None,
    ) -> Image.Image | None:
        if self.root is None or not self.root.is_dir():
            return None

        # 1. O(1) manifest lookup (`tools/precompute_clean_bases.py` contract)
        hit_path: Path | None = None
        if record_id and str(record_id) in self._by_id:
            hit_path = self._by_id[str(record_id)]
        elif image_member:
            hit_path = (
                self._by_cat_member.get((category, str(image_member)))
                or self._by_member.get(str(image_member))
            )
        if hit_path is not None and hit_path.is_file():
            with Image.open(hit_path) as im:
                return im.convert("RGB")

        # 2. Direct hash & category/stem fallback paths
        cands: list[Path] = []
        if record_id:
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(record_id))
            h_full = hashlib.sha1(str(record_id).encode("utf-8")).hexdigest()
            cands.extend(
                [
                    self.root / "images" / h_full[:2] / f"{h_full[:24]}.png",
                    self.root / "images" / h_full[:2] / f"{h_full[:24]}.jpg",
                    self.root / f"{safe_id}.png",
                    self.root / f"{safe_id}.jpg",
                    self.root / f"{h_full[:16]}.png",
                    self.root / f"{h_full[:16]}.jpg",
                ]
            )

        if image_member:
            rel = Path(str(image_member))
            stem = rel.stem
            sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{category}__{image_member}")
            h_mem = hashlib.sha1(f"{category}:{image_member}".encode("utf-8")).hexdigest()
            cands.extend(
                [
                    self.root / "images" / h_mem[:2] / f"{h_mem[:24]}.png",
                    self.root / category / rel.with_suffix(".png"),
                    self.root / category / rel.with_suffix(".jpg"),
                    self.root / category / f"{stem}.png",
                    self.root / category / f"{stem}.jpg",
                    self.root / f"{sanitized}.png",
                    self.root / f"{sanitized}.jpg",
                    self.root / f"{h_mem[:16]}.png",
                    self.root / f"{h_mem[:16]}.jpg",
                ]
            )

        for cand in cands:
            if cand.is_file():
                with Image.open(cand) as im:
                    return im.convert("RGB")
        return None


def sample_mismatched_inject_prompt(
    category: str,
    true_defect_class: str,
    rng: random.Random,
) -> str:
    """Construct a semantically mismatched defect injection prompt for `L_text_contrast`."""
    cat_txt = str(category).replace("_", " ")
    true_norm = str(true_defect_class).strip().lower().replace("_", " ")
    true_desc = REAL_IAD_CLASS_NAMES.get(true_defect_class, true_norm).lower()
    pool = [
        desc
        for code, desc in REAL_IAD_CLASS_NAMES.items()
        if code != "OK"
        and code.lower() != true_norm
        and desc.lower() != true_desc
        and true_norm not in desc.lower()
    ]
    if not pool:
        pool = ["deep surface scratch", "dark oil stain", "structural crack", "missing component"]
    neg_desc = rng.choice(pool)
    return DEFAULT_INJECT_PROMPT_TPL.format(defect_desc=neg_desc, category=cat_txt)


class UniFlowFlowSampler:
    """Multi-shot (`k_shot in {0, 1, 2, 4}`) flow episode sampler with clean-base & `--no-telea` support."""

    def __init__(
        self,
        base_sampler: MultiSourceEpisodeSampler,
        *,
        k_shot_choices: Sequence[int] = DEFAULT_K_SHOT_CHOICES,
        clean_base_store: CleanBaseImageStore | None = None,
        no_telea: bool = False,
    ) -> None:
        self.base_sampler = base_sampler
        self.k_shot_choices = tuple(int(k) for k in k_shot_choices) if k_shot_choices else DEFAULT_K_SHOT_CHOICES
        self.clean_base_store = clean_base_store or CleanBaseImageStore(None)
        self.no_telea = bool(no_telea)
        self.k_shot_counts: Counter[int] = Counter()
        self.clean_base_hits: int = 0
        self.telea_fallbacks: int = 0

    def _sample_k_refs(
        self,
        ep: dict[str, Any],
        k_shot: int,
        rng: random.Random,
    ) -> list[Image.Image]:
        if k_shot <= 0:
            return []
        existing = list(ep.get("ref_imgs") or [])
        if len(existing) >= k_shot:
            return existing[:k_shot]

        cat = str(ep.get("category", ""))
        src = str(ep.get("source", "real_iad"))
        img_mem = ep.get("image_member")
        ds = (
            self.base_sampler.variety
            if (src == "variety" and self.base_sampler.variety is not None and cat in self.base_sampler.variety.cat_ref_pool)
            else self.base_sampler.realiad
        )
        pool = [c for c in ds.cat_ref_pool.get(cat, []) if c.image_member != img_mem]
        if not pool and self.base_sampler.variety is not None:
            pool = [c for c in self.base_sampler.variety.cat_ref_pool.get(cat, []) if c.image_member != img_mem]
            ds = self.base_sampler.variety
        if not pool:
            # Pad with existing refs if category pool is tiny
            while len(existing) < k_shot and existing:
                existing.append(existing[0])
            return existing[:k_shot]

        need = k_shot - len(existing)
        if len(pool) >= need:
            picked = rng.sample(pool, need)
        else:
            picked = [rng.choice(pool) for _ in range(need)]
        for c in picked:
            existing.append(ds._read_pil(c.zip_path, c.image_member, "RGB"))
        return existing[:k_shot]

    def sample_repair_keep_episode(
        self,
        rng: random.Random,
        np_rng: np.random.Generator,
    ) -> dict[str, Any]:
        old_inj = self.base_sampler.inject_prob
        old_zs = self.base_sampler.zero_shot_prob
        self.base_sampler.inject_prob = 0.0
        self.base_sampler.zero_shot_prob = 0.0
        try:
            ep = self.base_sampler.sample_episode(rng, np_rng)
        finally:
            self.base_sampler.inject_prob = old_inj
            self.base_sampler.zero_shot_prob = old_zs

        k_shot = int(rng.choice(self.k_shot_choices))
        self.k_shot_counts[k_shot] += 1
        ep["k_shot"] = k_shot
        ep["episode_type"] = "repair_keep"

        if k_shot == 0:
            ep["ref_imgs"] = []
            ep["is_zero_shot"] = True
            ep["repair_prompt"] = DEFAULT_PROMPT_NORM_ZERO_SHOT
        else:
            ep["ref_imgs"] = self._sample_k_refs(ep, k_shot, rng)
            ep["is_zero_shot"] = False

        # Attach offline self-repaired clean base if available (and not already procedural normal_img)
        if ep.get("normal_img") is None and ep.get("is_anomaly"):
            cb = self.clean_base_store.lookup(
                category=str(ep.get("category", "")),
                image_member=ep.get("image_member"),
            )
            if cb is not None:
                ep["normal_img"] = cb
                self.clean_base_hits += 1
        return ep

    def sample_inject_episode(
        self,
        rng: random.Random,
        np_rng: np.random.Generator,
        max_attempts: int = 8,
    ) -> dict[str, Any]:
        old_inj = self.base_sampler.inject_prob
        self.base_sampler.inject_prob = 1.0
        try:
            for _ in range(max(1, int(max_attempts))):
                # Temporarily sample without Telea if we want to prioritize clean_base_store first
                ep = self.base_sampler.sample_episode(rng, np_rng)
                src = str(ep.get("source", ""))
                has_true_clean = src in ("proc_struct", "proc_logic") and ep.get("normal_img") is not None
                if not has_true_clean:
                    cb = self.clean_base_store.lookup(
                        category=str(ep.get("category", "")),
                        image_member=ep.get("image_member"),
                    )
                    if cb is not None:
                        ep["normal_img"] = cb
                        self.clean_base_hits += 1
                        has_true_clean = True
                if has_true_clean:
                    ep["clean_base_source"] = "procedural" if src in ("proc_struct", "proc_logic") else "clean_base_dir"
                    ep["neg_inject_prompt"] = sample_mismatched_inject_prompt(
                        str(ep.get("category", "part")),
                        str(ep.get("anomaly_class", "defect")),
                        rng,
                    )
                    return ep
                if not self.no_telea:
                    if ep.get("normal_img") is None:
                        ep["normal_img"] = make_inpainted_normal_pil(ep["query_img"], ep["mask"])
                    ep["clean_base_source"] = "telea"
                    self.telea_fallbacks += 1
                    ep["neg_inject_prompt"] = sample_mismatched_inject_prompt(
                        str(ep.get("category", "part")),
                        str(ep.get("anomaly_class", "defect")),
                        rng,
                    )
                    return ep
            # If `--no-telea` and all random draws lacked clean bases, draw a guaranteed procedural clean episode
            ep = self.base_sampler.sample_procedural_episode(rng, np_rng, episode_type="inject")
            ep["clean_base_source"] = "procedural_no_telea_fallback"
            ep["neg_inject_prompt"] = sample_mismatched_inject_prompt(
                str(ep.get("category", "part")),
                str(ep.get("anomaly_class", "defect")),
                rng,
            )
            return ep
        finally:
            self.base_sampler.inject_prob = old_inj


# ---------------------------------------------------------------------------
# 6. Dual-Mode + Multi-Turn `turns` + Native `<img>` Understanding Pipeline
# ---------------------------------------------------------------------------


@dataclass
class UniFlowUndSample:
    record_id: str
    images: list[Image.Image]
    turns: list[dict[str, str]]
    reasoning_mode: str
    is_anomaly: bool
    query_img_index: int
    field_npz: dict[str, Any] | None = None
    category: str = ""
    has_blind_repair: bool = False
    blind_repair_shuffled: bool = False
    is_mcq: bool = False


def insert_native_self_repair_placeholder(
    user_content: str,
    *,
    num_base_images: int,
) -> str:
    """Insert `Image-N (Blind Counterfactual Self-Repair): <image>` into the first user turn
    without disturbing existing reference/query `<image>` ordering or any assistant GT labels.
    """
    slot_num = int(num_base_images) + 1
    repair_line = f"Image-{slot_num} (Blind Counterfactual Self-Repair): <image>"
    if "Blind Counterfactual Self-Repair" in user_content and user_content.count("<image>") >= slot_num:
        return user_content

    text = user_content
    n_ph = text.count("<image>")
    if n_ph < num_base_images:
        if num_base_images == 2 and n_ph == 0:
            text = f"Image-1:<image>\nImage-2:<image>\n{text}"
        elif num_base_images == 1 and n_ph == 0:
            text = f"<image>\n{text}"
        else:
            text = ("<image>\n" * (num_base_images - n_ph)) + text

    # Insert right after the line containing the last existing `<image>` placeholder so slot order
    # strictly matches `[ref_1..ref_k, query, blind_repair]`.
    last_pos = text.rfind("<image>")
    if last_pos >= 0:
        nl_pos = text.find("\n", last_pos)
        if nl_pos >= 0:
            return text[: nl_pos + 1] + repair_line + "\n" + text[nl_pos + 1 :]
        return text + "\n" + repair_line
    return f"{repair_line}\n{text}"


def _tokenize_no_special(tokenizer: Any, text: str) -> list[int]:
    out = tokenizer(text, add_special_tokens=False)
    ids = out["input_ids"] if isinstance(out, Mapping) else out.input_ids
    if isinstance(ids, torch.Tensor):
        ids = ids.reshape(-1).tolist()
    elif ids and isinstance(ids[0], (list, tuple)):
        ids = list(ids[0])
    return [int(x) for x in ids]


def build_multiturn_masked_labels(
    tokenizer: Any,
    turns: Sequence[Mapping[str, Any]],
    *,
    system_message: str = UND_SYSTEM_PROMPT,
    grid_hw: torch.Tensor | Sequence[Sequence[int]] | None = None,
    downsample_ratio: float = 0.5,
    max_seq_len: int = 4096,
    img_start_token: str = "<img>",
    img_end_token: str = "</img>",
    img_context_token: str = "<IMG_CONTEXT>",
    append_native_img_on_action: bool = True,
    user_header: str = "<|im_start|>user\n",
    assistant_header: str = "<|im_start|>assistant\n",
    system_header: str = "<|im_start|>system\n",
    turn_sep: str = "<|im_end|>\n",
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Tokenize multi-turn dialogue with strict assistant-only loss masking and native `<img>` counting.

    - Masks system prompt, ALL user turns, role headers, and `<IMG_CONTEXT>` tokens with `ignore_index`.
    - Keeps ALL assistant turns (Turn 1, Turn 2, Turn 3, ...) AND assistant-emitted `<img>` action
      trigger tokens UNMASKED so they directly enter cross-entropy loss!
    - Returns `(input_ids [1, L], labels [1, L], stats)` where `stats` reports exact shifted-label counts:
      `total_loss_tokens`, `t1_loss_tokens`, `t2_plus_loss_tokens`, `img_action_loss_tokens`,
      `num_assistant_turns`, `has_multi_turn`.
    """
    if not turns:
        raise ValueError("build_multiturn_masked_labels requires at least one turn.")

    img_ctx_id = int(tokenizer.convert_tokens_to_ids(img_context_token))
    img_start_id = int(tokenizer.convert_tokens_to_ids(img_start_token))

    # Prepare per-image `<IMG_CONTEXT>` expansion strings
    img_expansions: list[str] = []
    if grid_hw is not None:
        ghw_list = grid_hw.tolist() if isinstance(grid_hw, torch.Tensor) else list(grid_hw)
        for row in ghw_list:
            n_tok = max(1, int(round(float(row[0]) * float(row[1]) * (float(downsample_ratio) ** 2))))
            img_expansions.append(img_start_token + img_context_token * n_tok + img_end_token)
    img_cursor = 0

    def _expand_images(text: str) -> str:
        nonlocal img_cursor
        while "<image>" in text and img_cursor < len(img_expansions):
            text = text.replace("<image>", img_expansions[img_cursor], 1)
            img_cursor += 1
        return text

    all_ids: list[int] = []
    all_labels: list[int] = []
    turn_tags: list[int] = []  # 0 = masked, 1 = assistant turn 1, 2+ = assistant turn >= 2

    if system_message:
        sys_ids = _tokenize_no_special(tokenizer, f"{system_header}{system_message}{turn_sep}")
        all_ids.extend(sys_ids)
        all_labels.extend([ignore_index] * len(sys_ids))
        turn_tags.extend([0] * len(sys_ids))

    asst_turn_idx = 0
    for turn in turns:
        role = str(turn.get("role", "user")).strip().lower()
        content = str(turn.get("content", "")).strip()
        if role == "user":
            content_exp = _expand_images(content)
            u_ids = _tokenize_no_special(tokenizer, f"{user_header}{content_exp}{turn_sep}")
            all_ids.extend(u_ids)
            all_labels.extend([ignore_index] * len(u_ids))
            turn_tags.extend([0] * len(u_ids))
        elif role == "assistant":
            asst_turn_idx += 1
            hdr_ids = _tokenize_no_special(tokenizer, assistant_header)
            all_ids.extend(hdr_ids)
            all_labels.extend([ignore_index] * len(hdr_ids))
            turn_tags.extend([0] * len(hdr_ids))

            if append_native_img_on_action and _ACTION_TAG_DETECT_RE.search(content) and img_start_token not in content:
                content = f"{content}\n{img_start_token}"

            a_ids = _tokenize_no_special(tokenizer, f"{content}{turn_sep}")
            all_ids.extend(a_ids)
            # Only mask `<IMG_CONTEXT>` if it ever appeared; NEVER mask assistant `<img>` action tokens!
            a_lbls = [ignore_index if tid == img_ctx_id else tid for tid in a_ids]
            all_labels.extend(a_lbls)
            turn_tags.extend([asst_turn_idx if lbl != ignore_index else 0 for lbl in a_lbls])

    if len(all_ids) > int(max_seq_len):
        all_ids = all_ids[: int(max_seq_len)]
        all_labels = all_labels[: int(max_seq_len)]
        turn_tags = turn_tags[: int(max_seq_len)]

    input_ids = torch.tensor([all_ids], dtype=torch.long)
    labels = torch.tensor([all_labels], dtype=torch.long)

    # Exact shifted-label statistics (matching `compute_causal_lm_loss` which slices `labels[:, 1:]`)
    shift_lbl = all_labels[1:]
    shift_tag = turn_tags[1:]
    total_loss_tokens = sum(1 for v in shift_lbl if v != ignore_index)
    t1_loss_tokens = sum(1 for v, tg in zip(shift_lbl, shift_tag) if v != ignore_index and tg == 1)
    t2_plus_loss_tokens = sum(1 for v, tg in zip(shift_lbl, shift_tag) if v != ignore_index and tg >= 2)
    img_action_loss_tokens = sum(
        1 for v in shift_lbl if v != ignore_index and img_start_id >= 0 and v == img_start_id
    )

    stats = {
        "total_loss_tokens": int(total_loss_tokens),
        "t1_loss_tokens": int(t1_loss_tokens),
        "t2_plus_loss_tokens": int(t2_plus_loss_tokens),
        "img_action_loss_tokens": int(img_action_loss_tokens),
        "num_assistant_turns": int(asst_turn_idx),
        "has_multi_turn": 1 if asst_turn_idx >= 2 else 0,
    }
    return input_ids, labels, stats


class UniFlowUndDataset:
    """Loads dual-mode (Non-Thinking + Deep Thinking) & multi-turn `turns` JSONL datasets."""

    def __init__(
        self,
        jsonl_paths: Sequence[str | Path],
        *,
        realiad_root: str | Path | None = None,
        variety_root: str | Path | None = None,
        image_root: str | Path | None = None,
        cf_evidence_dir: str | Path | None = None,
        seed: int = 42,
        use_native_self_repair_slot: bool = False,
        self_repair_shuffle_prob: float = 0.15,
    ) -> None:
        self.realiad_root = Path(realiad_root) if realiad_root is not None else None
        self.variety_root = Path(variety_root) if variety_root is not None else None
        self.image_root = Path(image_root) if image_root is not None else None
        self.cf_evidence_dir = Path(cf_evidence_dir) if cf_evidence_dir is not None else None
        self.seed = int(seed)
        self.use_native_self_repair_slot = bool(use_native_self_repair_slot)
        self.self_repair_shuffle_prob = max(0.0, min(1.0, float(self_repair_shuffle_prob)))
        self._rng = random.Random(self.seed + 7919)
        self._zips: dict[str, zipfile.ZipFile] = {}
        self._zip_members: dict[str, set[str]] = {}

        self.records: list[dict[str, Any]] = []
        self.multi_turn_indices: list[int] = []
        self.blind_repair_pool: list[tuple[int, str]] = []
        self.thinking_count = 0
        self.non_thinking_count = 0

        for jp in jsonl_paths:
            p = Path(jp)
            if not p.is_file():
                raise FileNotFoundError(f"Understanding JSONL not found: {p}")
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("status") not in (None, "ok"):
                    continue
                _check_record_lineage(rec)
                if not (rec.get("turns") or (rec.get("user_prompt") and rec.get("assistant_target"))):
                    continue
                idx = len(self.records)
                self.records.append(rec)
                brp = rec.get("blind_repair_path")
                if brp:
                    self.blind_repair_pool.append((idx, str(brp)))
                turns = rec.get("turns")
                if isinstance(turns, list) and sum(1 for t in turns if str(t.get("role", "")).lower() == "assistant") >= 2:
                    self.multi_turn_indices.append(idx)
                rmode = str(rec.get("reasoning_mode", "non_thinking")).lower()
                if "think" in rmode and "non" not in rmode:
                    self.thinking_count += 1
                else:
                    self.non_thinking_count += 1

        if not self.records:
            raise ValueError(f"No valid understanding records loaded from {jsonl_paths}")

    def __len__(self) -> int:
        return len(self.records)

    def _open_zip(self, zip_path: Path) -> tuple[zipfile.ZipFile, set[str]]:
        key = str(zip_path)
        zf = self._zips.get(key)
        if zf is None:
            zf = zipfile.ZipFile(zip_path)
            self._zips[key] = zf
            self._zip_members[key] = set(zf.namelist())
        return zf, self._zip_members[key]

    def _read_from_zip(self, zip_path: Path, member: str, cat: str) -> Image.Image | None:
        if not zip_path.is_file():
            return None
        zf, members = self._open_zip(zip_path)
        prefix = f"{cat}/"
        cands = [member, member[len(prefix) :] if member.startswith(prefix) else prefix + member]
        for c in cands:
            if c in members:
                with Image.open(io.BytesIO(zf.read(c))) as im:
                    return im.convert("RGB")
        return None

    def _read_image(
        self,
        local_path: str | None,
        member: str | None,
        cat: str | None,
        source: str | None,
    ) -> Image.Image:
        if local_path:
            p = Path(local_path)
            if not p.is_absolute() and self.image_root is not None:
                p = self.image_root / p
            if p.is_file():
                with Image.open(p) as im:
                    return im.convert("RGB")
        if member:
            c = str(cat or member.split("/")[0])
            src_low = str(source or "").lower()
            is_var = ("variety" in src_low) or ("realiadvariety" in src_low)
            r_zips = [self.realiad_root / "realiad_1024" / f"{c}.zip", self.realiad_root / f"{c}.zip"] if self.realiad_root else []
            v_zips = [self.variety_root / "realiadvariety_raw" / f"{c}.zip", self.variety_root / f"{c}.zip"] if self.variety_root else []
            for zp in ((v_zips + r_zips) if is_var else (r_zips + v_zips)):
                img = self._read_from_zip(zp, member, c)
                if img is not None:
                    return img
        raise FileNotFoundError(f"Cannot resolve image: local={local_path!r}, member={member!r}, cat={cat!r}")

    def load_sample(self, idx: int, rng: random.Random | None = None) -> UniFlowUndSample:
        rec = self.records[idx]
        cat = str(rec.get("category", ""))
        src = rec.get("source")
        q_img = self._read_image(rec.get("image_path"), rec.get("image_member"), cat, src)

        images: list[Image.Image] = []
        has_ref = rec.get("has_reference")
        raw_ref_paths = rec.get("ref_image_paths")
        if (has_ref is not False) and isinstance(raw_ref_paths, (list, tuple)) and len(raw_ref_paths) > 0:
            for rp in raw_ref_paths:
                if rp:
                    try:
                        images.append(self._read_image(str(rp), None, cat, src))
                    except FileNotFoundError:
                        pass
        elif (has_ref is not False) and (rec.get("ref_path") or rec.get("ref_member")):
            try:
                ref_img = self._read_image(rec.get("ref_path"), rec.get("ref_member"), cat, src)
                images.append(ref_img)
            except FileNotFoundError:
                pass
        images.append(q_img)
        query_img_index = len(images) - 1
        num_base_images = len(images)

        raw_turns = rec.get("turns")
        if isinstance(raw_turns, list) and raw_turns:
            turns = [{"role": str(t["role"]), "content": str(t["content"])} for t in raw_turns]
        else:
            turns = [
                {"role": "user", "content": str(rec["user_prompt"])},
                {"role": "assistant", "content": str(rec["assistant_target"])},
            ]

        # v3: Optional Native Zero-Sidecar Closed-Loop Self-Repair Visual Input slot
        # with anti-sycophancy shuffle immunity (GT labels stay strictly anchored to Query!).
        has_blind_repair = False
        blind_repair_shuffled = False
        raw_brp = rec.get("blind_repair_path")
        if self.use_native_self_repair_slot and raw_brp:
            chosen_brp = str(raw_brp)
            eff_rng = rng if rng is not None else self._rng
            if (
                self.self_repair_shuffle_prob > 0.0
                and len(self.blind_repair_pool) >= 2
                and eff_rng.random() < self.self_repair_shuffle_prob
            ):
                other_cands = [p for r_i, p in self.blind_repair_pool if r_i != idx and p != chosen_brp]
                if not other_cands:
                    other_cands = [p for r_i, p in self.blind_repair_pool if r_i != idx]
                if other_cands:
                    chosen_brp = eff_rng.choice(other_cands)
                    blind_repair_shuffled = True
            try:
                rep_img = self._read_image(chosen_brp, None, cat, src)
                images.append(rep_img)
                has_blind_repair = True
            except FileNotFoundError:
                has_blind_repair = False
                blind_repair_shuffled = False

        # Ensure first user turn contains exact `<image>` placeholders matching `len(images)`
        if turns and turns[0]["role"].lower() == "user":
            if has_blind_repair:
                turns[0]["content"] = insert_native_self_repair_placeholder(
                    turns[0]["content"], num_base_images=num_base_images
                )
            else:
                n_ph = turns[0]["content"].count("<image>")
                if n_ph < len(images):
                    if len(images) == 2 and n_ph == 0:
                        turns[0]["content"] = f"Image-1:<image>\nImage-2:<image>\n{turns[0]['content']}"
                    elif len(images) == 1 and n_ph == 0:
                        turns[0]["content"] = f"<image>\n{turns[0]['content']}"
                    else:
                        turns[0]["content"] = ("<image>\n" * (len(images) - n_ph)) + turns[0]["content"]

        npz = load_precomputed_cgf_npz(self.cf_evidence_dir, rec) if self.cf_evidence_dir is not None else None
        is_mcq_flag = (str(rec.get("task_bucket") or "").strip().lower() == "mcq") or (
            rec.get("mcq_answer") is not None
        )
        return UniFlowUndSample(
            record_id=str(rec.get("id", idx)),
            images=images,
            turns=turns,
            reasoning_mode=str(rec.get("reasoning_mode", "non_thinking")),
            is_anomaly=bool(rec.get("is_anomaly", False)),
            query_img_index=query_img_index,
            field_npz=npz,
            category=cat,
            has_blind_repair=has_blind_repair,
            blind_repair_shuffled=blind_repair_shuffled,
            is_mcq=is_mcq_flag,
        )

    def sample_index(self, rng: random.Random, multi_turn_boost: float = 0.0) -> int:
        if self.multi_turn_indices and float(multi_turn_boost) > 0.0 and rng.random() < float(multi_turn_boost):
            return rng.choice(self.multi_turn_indices)
        return rng.randrange(len(self.records))

    def close(self) -> None:
        for zf in self._zips.values():
            zf.close()
        self._zips.clear()
        self._zip_members.clear()


# ---------------------------------------------------------------------------
# 7. Micro-Step Forward / Backward Runners (REPAIR+KEEP, INJECT, UND+MoT-Bridge)
# ---------------------------------------------------------------------------


def _run_repair_keep_microstep(
    adapter: SenseNovaFixpointAdapter,
    calibrator: MonotoneFieldCalibrator,
    ep: Mapping[str, Any],
    *,
    mot_gen_params: Sequence[nn.Parameter],
    train_rng: random.Random,
    gen: torch.Generator,
    args: argparse.Namespace,
    lambda_keep: float,
    kv_grad_scale: float,
    grad_scale: float,
    rep_grad_acc: list[torch.Tensor | None] | None = None,
    keep_grad_acc: list[torch.Tensor | None] | None = None,
) -> dict[str, float]:
    """Same-weight REPAIR + KEEP flow micro-step with differentiable `_und` KV co-adaptation."""
    q_pil = ep["query_img"]
    ref_pils = list(ep.get("ref_imgs") or [])
    prompt_rep = str(ep.get("repair_prompt", DEFAULT_PROMPT_NORM))
    size_wh = adapter._resolve_size(q_pil, target_pixels=args.target_pixels)
    H, W = size_wh[1], size_wh[0]

    # CFG prompt drop on REPAIR with `cfg_drop_prob` (disabled under `--matched-ref-keep` so
    # empty-prompt repair never teaches `_mot_gen` to ignore prompt_keep on shared [refs, query] KV)
    if (
        not bool(getattr(args, "matched_ref_keep", False))
        and float(args.cfg_drop_prob) > 0.0
        and train_rng.random() < float(args.cfg_drop_prob)
    ):
        prompt_rep = ""

    enable_kv_grad = (not bool(args.detach_kv)) and (float(kv_grad_scale) > 0.0)
    null_drop_refs = not bool(getattr(args, "matched_ref_keep", False))
    meta = adapter._build_pair_prefix(
        q_pil,
        ref_pils,
        prompt_rep,
        size_wh,
        enable_grad=enable_kv_grad,
        same_weight_keep=True,
        null_drop_refs=null_drop_refs,
        prompt_keep=DEFAULT_PROMPT_KEEP,
    )
    # Attach forward-identity / backward-multiply `kv_grad_scale` hook on `_und` KV caches
    scale_kv_cache_gradients(meta["kv_cond"], scale=kv_grad_scale, detach=not enable_kv_grad)
    scale_kv_cache_gradients(meta["kv_null"], scale=kv_grad_scale, detach=not enable_kv_grad)

    noise_scale = adapter._compute_noise_scale(meta["grid_h"], meta["grid_w"], meta["merge_size"])
    x_q = _pil_to_norm_tensor(q_pil, size_wh, adapter.device, adapter.dtype)
    n_tok = meta["token_h"] * meta["token_w"]
    ps_full = adapter.model.patch_size * meta["merge_size"]
    attn_mask = {"full_attention": None}

    t_val = train_rng.uniform(args.t_min, args.t_max)
    t_scalar = torch.tensor(t_val, device=adapter.device, dtype=adapter.dtype)
    one_minus_t = max(1.0 - t_val, float(adapter.model.config.t_eps))

    eps_img = noise_scale * torch.randn((1, 3, H, W), device=adapter.device, dtype=adapter.dtype, generator=gen)
    img_t = t_val * x_q + (1.0 - t_val) * eps_img
    img_embeds, z, ts_emb = adapter._step_inputs(img_t, t_scalar, noise_scale, meta)

    mask_hw = rasterize_binary_mask_hw(ep["mask"], H, W, device=adapter.device)
    x_clean = (
        _pil_to_norm_tensor(ep["normal_img"], size_wh, adapter.device, adapter.dtype)
        if ep.get("normal_img") is not None
        else None
    )

    with torch.enable_grad():
        v_rep = adapter.model._t2i_predict_v(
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
        v_keep = adapter.model._t2i_predict_v(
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
        x0_rep = adapter.model.unpatchify((z + one_minus_t * v_rep).float(), ps_full, H, W)
        x0_keep = adapter.model.unpatchify((z + one_minus_t * v_keep).float(), ps_full, H, W)

        losses = compute_uniflow_repair_keep_losses(
            x0_rep=x0_rep,
            x0_keep=x0_keep,
            x_q=x_q,
            mask_hw=mask_hw,
            calibrator=calibrator,
            d_pretrained=None,
            x_clean=x_clean,
            lambda_field=args.lambda_field,
            lambda_margin=args.lambda_margin,
            lambda_idem=args.lambda_idem,
            lambda_dir_anchor=0.0,
            lambda_repair_clean=args.lambda_repair_clean,
            lambda_range=args.lambda_range,
            lambda_keep=lambda_keep,
            lambda_bg_flow_match=float(getattr(args, "lambda_bg_flow_match", 0.0)),
            pos_weight=args.pos_weight,
            focal_gamma=args.focal_gamma,
            margin_target=args.margin_target,
        )
        if rep_grad_acc is not None and keep_grad_acc is not None:
            accumulate_repair_keep_split_grads(
                losses["repair_main"],
                losses["keep_weighted"],
                mot_gen_params,
                rep_grad_acc,
                keep_grad_acc,
                grad_scale=grad_scale,
                retain_graph_first=False,
            )
            cap_scale_val = 1.0
        else:
            cap_stats = backward_repair_keep_with_grad_cap(
                losses["repair_main"],
                losses["keep_weighted"],
                mot_gen_params,
                cap_ratio=args.keep_grad_cap_ratio,
                grad_scale=grad_scale,
                retain_graph_first=False,
            )
            cap_scale_val = float(cap_stats["keep_grad_scale_applied"])

    out = {k: float(v.item()) * grad_scale for k, v in losses.items() if k not in ("psnr_keep_all", "psnr_keep_roi")}
    out["psnr_keep_all"] = float(losses["psnr_keep_all"].item())
    out["psnr_keep_roi"] = float(losses["psnr_keep_roi"].item())
    out["keep_grad_scale_applied"] = cap_scale_val
    return out


def compute_paired_repair_displacement(
    adapter: Any,
    *,
    x_a_pil: Image.Image,
    x_n_pil: Image.Image,
    repair_prompt: str,
    size_wh: tuple[int, int],
    img_embeds: torch.Tensor,
    z: torch.Tensor,
    ts_emb: torch.Tensor,
    t_scalar: torch.Tensor,
    one_minus_t: float,
    n_tok: int,
    ps_full: int,
    kv_grad_scale: float = 0.0,
    detach_kv: bool = True,
    null_drop_refs: bool = True,
) -> torch.Tensor:
    """P1-3b: Compute paired same-weight repair displacement `d_rep_pair = x0_rep(x_a) - x0_keep(x_a).detach()`
    under the EXACT same `(t, eps)` noisy state `img_t = t*x_a + (1-t)*eps` for true bidirectional `L_pair`."""
    H, W = int(size_wh[1]), int(size_wh[0])
    attn_mask = {"full_attention": None}
    enable_kv_grad = (not bool(detach_kv)) and (float(kv_grad_scale) > 0.0)
    meta_rep = adapter._build_pair_prefix(
        x_a_pil,
        [x_n_pil],
        repair_prompt,
        size_wh,
        enable_grad=enable_kv_grad,
        same_weight_keep=True,
        null_drop_refs=bool(null_drop_refs),
        prompt_keep=DEFAULT_PROMPT_KEEP,
    )
    scale_kv_cache_gradients(meta_rep["kv_cond"], scale=kv_grad_scale, detach=not enable_kv_grad)

    with torch.no_grad():
        v_keep_pair = adapter.model._t2i_predict_v(
            img_embeds,
            meta_rep["idx_img_null"],
            attn_mask,
            meta_rep["kv_null"],
            t_scalar,
            z,
            image_token_num=n_tok,
            timestep_embeddings=ts_emb,
            image_size=size_wh,
        )
        x0_keep_pair = adapter.model.unpatchify((z + one_minus_t * v_keep_pair).float(), ps_full, H, W).detach()

    with torch.enable_grad():
        v_rep_pair = adapter.model._t2i_predict_v(
            img_embeds,
            meta_rep["idx_img_cond"],
            attn_mask,
            meta_rep["kv_cond"],
            t_scalar,
            z,
            image_token_num=n_tok,
            timestep_embeddings=ts_emb,
            image_size=size_wh,
        )
        x0_rep_pair = adapter.model.unpatchify((z + one_minus_t * v_rep_pair).float(), ps_full, H, W)
    return x0_rep_pair - x0_keep_pair


def _run_inject_microstep(
    adapter: SenseNovaFixpointAdapter,
    ep: Mapping[str, Any],
    *,
    train_rng: random.Random,
    gen: torch.Generator,
    args: argparse.Namespace,
    kv_grad_scale: float,
    grad_scale: float,
) -> dict[str, float]:
    """Controllable defect-injection micro-step with `t>0.75` detail, CFG drop, text contrast & paired `L_pair`."""
    x_a_pil = ep["query_img"]
    x_n_pil = ep["normal_img"]
    prompt_pos = str(ep.get("inject_prompt", DEFAULT_INJECT_PROMPT_TPL.format(defect_desc="surface", category="part")))
    prompt_neg = str(ep.get("neg_inject_prompt") or sample_mismatched_inject_prompt(str(ep.get("category", "part")), str(ep.get("anomaly_class", "defect")), train_rng))
    prompt_rep_pair = str(ep.get("repair_prompt", DEFAULT_PROMPT_NORM))

    # 15% CFG prompt drop (disables text-contrast and paired repair on dropped sample)
    cfg_dropped = float(args.cfg_drop_prob) > 0.0 and train_rng.random() < float(args.cfg_drop_prob)
    if cfg_dropped:
        prompt_pos = ""

    size_wh = adapter._resolve_size(x_n_pil, target_pixels=args.target_pixels)
    H, W = size_wh[1], size_wh[0]

    mask_hw = rasterize_binary_mask_hw(ep["mask"], H, W, device=adapter.device)
    mask_pil = make_mask_condition_pil(mask_hw[0, 0].detach().cpu().numpy(), size_wh)

    enable_kv_grad = (not bool(args.detach_kv)) and (float(kv_grad_scale) > 0.0)
    meta = adapter._build_pair_prefix(
        x_n_pil,
        [mask_pil],
        prompt_pos,
        size_wh,
        enable_grad=enable_kv_grad,
        same_weight_keep=True,
        null_drop_refs=True,
    )
    scale_kv_cache_gradients(meta["kv_cond"], scale=kv_grad_scale, detach=not enable_kv_grad)

    noise_scale = adapter._compute_noise_scale(meta["grid_h"], meta["grid_w"], meta["merge_size"])
    x_n = _pil_to_norm_tensor(x_n_pil, size_wh, adapter.device, adapter.dtype)
    x_a = _pil_to_norm_tensor(x_a_pil, size_wh, adapter.device, adapter.dtype)
    n_tok = meta["token_h"] * meta["token_w"]
    ps_full = adapter.model.patch_size * meta["merge_size"]
    attn_mask = {"full_attention": None}

    # Sample t across [t_min, t_max_inj] (default up to 0.95 so t > 0.75 detail gate is exercised!)
    t_val = train_rng.uniform(args.t_min, args.t_max_inj)
    t_scalar = torch.tensor(t_val, device=adapter.device, dtype=adapter.dtype)
    one_minus_t = max(1.0 - t_val, float(adapter.model.config.t_eps))

    eps_img = noise_scale * torch.randn((1, 3, H, W), device=adapter.device, dtype=adapter.dtype, generator=gen)
    img_t = t_val * x_a + (1.0 - t_val) * eps_img
    img_embeds, z, ts_emb = adapter._step_inputs(img_t, t_scalar, noise_scale, meta)

    has_fg = bool((mask_hw > 0.5).any().item())
    use_text_contrast = (not cfg_dropped) and float(args.lambda_text_contrast) > 0.0 and has_fg
    v_pred_neg_img: torch.Tensor | None = None
    if use_text_contrast:
        meta_neg = adapter._build_pair_prefix(
            x_n_pil,
            [mask_pil],
            prompt_neg,
            size_wh,
            enable_grad=False,
            same_weight_keep=True,
            null_drop_refs=True,
        )
        with torch.enable_grad():
            v_neg = adapter.model._t2i_predict_v(
                img_embeds,
                meta_neg["idx_img_cond"],
                attn_mask,
                meta_neg["kv_cond"],
                t_scalar,
                z,
                image_token_num=n_tok,
                timestep_embeddings=ts_emb,
                image_size=size_wh,
            )
            v_pred_neg_img = adapter.model.unpatchify(v_neg.float(), ps_full, H, W)

    # P1-3b: Real paired bidirectional repair displacement under identical `(t, eps)` noisy state!
    d_rep_pair: torch.Tensor | None = None
    if (not cfg_dropped) and float(args.lambda_pair) > 0.0 and has_fg:
        d_rep_pair = compute_paired_repair_displacement(
            adapter,
            x_a_pil=x_a_pil,
            x_n_pil=x_n_pil,
            repair_prompt=prompt_rep_pair,
            size_wh=size_wh,
            img_embeds=img_embeds,
            z=z,
            ts_emb=ts_emb,
            t_scalar=t_scalar,
            one_minus_t=one_minus_t,
            n_tok=n_tok,
            ps_full=ps_full,
            kv_grad_scale=0.0,
            detach_kv=True,
            null_drop_refs=not bool(getattr(args, "matched_ref_keep", False)),
        )

    with torch.enable_grad():
        v_pred = adapter.model._t2i_predict_v(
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
        v_pred_img = adapter.model.unpatchify(v_pred.float(), ps_full, H, W)
        x0_pred = adapter.model.unpatchify((z + one_minus_t * v_pred).float(), ps_full, H, W)

        losses = compute_uniflow_injection_losses(
            v_pred_img=v_pred_img,
            x0_pred=x0_pred,
            x_n=x_n,
            x_a=x_a,
            img_t=img_t,
            one_minus_t=one_minus_t,
            t_val=t_val,
            mask_hw=mask_hw,
            v_pred_neg_img=v_pred_neg_img,
            d_rep_pair=d_rep_pair,
            lambda_inj_vel=args.lambda_inj_vel,
            lambda_inj_idem=args.lambda_inj_idem,
            lambda_inj_detail=args.lambda_inj_detail,
            inj_detail_t_min=args.inj_detail_t_min,
            lambda_text_contrast=args.lambda_text_contrast,
            text_contrast_margin=args.text_contrast_margin,
            lambda_pair=args.lambda_pair,
            lambda_range=args.lambda_range,
            lambda_inject_bg=float(getattr(args, "lambda_inject_bg", 0.0)),
        )
        (losses["total"] * float(grad_scale)).backward()

    return {k: float(v.item()) * grad_scale for k, v in losses.items()}


def collate_und_batch(
    prepared_items: Sequence[Mapping[str, Any]],
    *,
    pad_label: int = -100,
) -> dict[str, Any]:
    """P1-1: Right-pad a list of prepared UND samples into true `[B, L_max, D]` tensors.

    Each item must contain:
      - `input_embeds`: `[1, L_i, D]` (may carry live autograd graph from `MoTBridge`)
      - `labels`: `[1, L_i]` long
      - `indexes`: `[3, L_i]` long
      - `block_mask`: `[1, 1, L_i, L_i]` float additive attention mask (0 allow, `-inf`/`finfo.min` block)
      - `tok_stats`: dict[str, int]
    Pad queries attend strictly to themselves on the diagonal (`0.0`) and never see valid tokens,
    preventing all-`-inf` softmax NaNs in SDPA backward while valid tokens never attend to pad keys.
    """
    if not prepared_items:
        raise ValueError("collate_und_batch requires at least one prepared sample.")

    bsz = len(prepared_items)
    max_len = max(int(it["input_embeds"].shape[1]) for it in prepared_items)
    dev = prepared_items[0]["input_embeds"].device
    dtype = prepared_items[0]["input_embeds"].dtype
    min_val = torch.finfo(dtype).min if dtype.is_floating_point else -1e9

    emb_rows: list[torch.Tensor] = []
    lbl_rows: list[torch.Tensor] = []
    idx_rows: list[torch.Tensor] = []
    mask_rows: list[torch.Tensor] = []
    agg_stats: Counter[str] = Counter()

    for it in prepared_items:
        emb = it["input_embeds"]  # [1, L_i, D]
        lbl = it["labels"]        # [1, L_i]
        idx = it["indexes"]       # [3, L_i]
        bmask = it["block_mask"]  # [1, 1, L_i, L_i]
        li = int(emb.shape[1])
        pad_len = max_len - li

        if pad_len > 0:
            emb_p = F.pad(emb, (0, 0, 0, pad_len), value=0.0)
            lbl_p = F.pad(lbl, (0, pad_len), value=int(pad_label))
            last_idx = idx[:, -1:].expand(3, pad_len)
            idx_p = torch.cat([idx, last_idx], dim=1)
        else:
            emb_p = emb
            lbl_p = lbl
            idx_p = idx

        # Build `[1, 1, L_max, L_max]` additive attention mask
        m_full = torch.full((1, 1, max_len, max_len), min_val, device=dev, dtype=dtype)
        m_full[:, :, :li, :li] = bmask.to(device=dev, dtype=dtype)
        if pad_len > 0:
            pad_pos = torch.arange(li, max_len, device=dev)
            m_full[:, :, pad_pos, pad_pos] = 0.0

        emb_rows.append(emb_p)
        lbl_rows.append(lbl_p)
        idx_rows.append(idx_p)
        mask_rows.append(m_full)
        for k, v in (it.get("tok_stats") or {}).items():
            agg_stats[k] += int(v)

    batch_embeds = torch.cat(emb_rows, dim=0)            # [B, L_max, D]
    batch_labels = torch.cat(lbl_rows, dim=0)            # [B, L_max]
    batch_indexes = torch.stack(idx_rows, dim=1)         # [3, B, L_max]
    batch_attn_mask = torch.cat(mask_rows, dim=0)        # [B, 1, L_max, L_max]
    return {
        "input_embeds": batch_embeds,
        "labels": batch_labels,
        "indexes": batch_indexes,
        "attention_mask": {"full_attention": batch_attn_mask},
        "tok_stats": dict(agg_stats),
        "batch_size": bsz,
        "max_seq_len": max_len,
    }


def _decode_single_token_piece(tokenizer: Any, tid: int) -> str:
    if hasattr(tokenizer, "decode") and callable(tokenizer.decode):
        try:
            return str(tokenizer.decode([int(tid)], skip_special_tokens=False))
        except TypeError:
            return str(tokenizer.decode([int(tid)]))
    if hasattr(tokenizer, "convert_ids_to_tokens") and callable(tokenizer.convert_ids_to_tokens):
        tok_s = tokenizer.convert_ids_to_tokens(int(tid))
        return "" if tok_s is None else str(tok_s)
    return ""


def build_decision_token_weights(
    labels: torch.Tensor,
    tokenizer: Any,
    decision_weight: float = 1.0,
    img_token_weight: float = 1.0,
    img_token_id: int = 151670,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Build per-token loss weights upweighting assistant decision lines & native `<img>` action tokens.

    - Supervised assistant tokens (`labels != ignore_index`) default to `1.0`; masked tokens get `0.0`.
    - Tokens belonging to decision lines outside `<think>...</think>` (`Verdict:`, `Answer:`,
      `BBox:`, `Action:`, `Defect Type:`, `Region:`, or `<GEN_REPAIR>`/`<GEN_INJECT>` action tags)
      receive `decision_weight`.
    - Native `<img>` action tokens (`tid == img_token_id`, default `151670`) receive `img_token_weight`.
    - When `decision_weight == 1.0` and `img_token_weight == 1.0`, returns exact flat `1.0/0.0` weights.
    """
    was_1d = labels.ndim == 1
    lbl_2d = labels.unsqueeze(0) if was_1d else labels
    if lbl_2d.ndim != 2:
        raise ValueError(f"build_decision_token_weights expects 1D or 2D labels, got shape {tuple(labels.shape)}")

    ign = int(ignore_index)
    dw = float(decision_weight)
    iw = float(img_token_weight)
    img_id = int(img_token_id)

    valid = lbl_2d != ign
    weights = torch.where(valid, torch.ones_like(lbl_2d, dtype=torch.float32), torch.zeros_like(lbl_2d, dtype=torch.float32))
    if dw == 1.0 and iw == 1.0:
        return weights.squeeze(0) if was_1d else weights

    piece_cache: dict[int, str] = {}
    bsz, seq_len = lbl_2d.shape
    lbl_cpu = lbl_2d.detach().cpu().tolist()

    for b in range(bsz):
        row = lbl_cpu[b]
        t = 0
        while t < seq_len:
            if row[t] == ign:
                t += 1
                continue
            s = t
            while t < seq_len and row[t] != ign:
                t += 1
            e = t
            span_ids = row[s:e]

            # Fast path when only img_token_weight differs from 1.0
            if dw == 1.0:
                if img_id >= 0:
                    for k, tid in enumerate(span_ids):
                        if int(tid) == img_id:
                            weights[b, s + k] = iw
                continue

            pieces: list[str] = []
            tok_spans: list[tuple[int, int]] = []
            cursor = 0
            for tid in span_ids:
                tid_i = int(tid)
                p_str = piece_cache.get(tid_i)
                if p_str is None:
                    p_str = _decode_single_token_piece(tokenizer, tid_i)
                    piece_cache[tid_i] = p_str
                pieces.append(p_str)
                tok_spans.append((cursor, cursor + len(p_str)))
                cursor += len(p_str)

            full_text = "".join(pieces)
            think_spans = [(m.start(), m.end()) for m in _THINK_SPAN_RE.finditer(full_text)]

            decision_char_spans: list[tuple[int, int]] = []
            pos = 0
            for line in full_text.splitlines(keepends=True):
                l_start = pos
                l_end = pos + len(line)
                pos = l_end
                stripped = line.strip()
                if not stripped:
                    continue
                c_start = l_start + (len(line) - len(line.lstrip()))
                c_end = l_end - (len(line) - len(line.rstrip()))
                if any(ts <= c_start and c_end <= te for ts, te in think_spans):
                    continue
                if _DECISION_LINE_PREFIX_RE.match(line) or _ACTION_TAG_DETECT_RE.search(line):
                    decision_char_spans.append((c_start, c_end))

            for k, tid in enumerate(span_ids):
                if img_id >= 0 and int(tid) == img_id:
                    weights[b, s + k] = iw
                    continue
                if not decision_char_spans:
                    continue
                p_str = pieces[k]
                t0, t1 = tok_spans[k]
                l_nl = len(p_str) - len(p_str.lstrip("\r\n"))
                r_nl = len(p_str) - len(p_str.rstrip("\r\n"))
                nt0 = t0 + l_nl
                nt1 = t1 - r_nl
                if nt0 < nt1 and any(max(nt0, ds) < min(nt1, de) for ds, de in decision_char_spans):
                    weights[b, s + k] = dw

    return weights.squeeze(0) if was_1d else weights


def compute_batched_causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    token_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Exact token-normalized (or decision-weighted) shifted cross-entropy over valid assistant tokens in `[B, L, V]`."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous().to(device=shift_logits.device)
    valid_mask = shift_labels != int(ignore_index)
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        raise ValueError("All target tokens in batch are masked (-100); cannot compute causal LM loss.")
    if token_weights is None:
        loss_sum = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_labels.view(-1),
            ignore_index=int(ignore_index),
            reduction="sum",
        )
        return loss_sum / float(n_valid), n_valid

    shift_w = token_weights[:, 1:].contiguous().to(device=shift_logits.device, dtype=torch.float32)
    shift_w = torch.where(valid_mask, shift_w, torch.zeros_like(shift_w))
    loss_per_tok = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)).float(),
        shift_labels.view(-1),
        ignore_index=int(ignore_index),
        reduction="none",
    ).view_as(shift_labels)
    denom = shift_w.sum().clamp_min(1.0)
    return (loss_per_tok * shift_w).sum() / denom, n_valid


def _prepare_und_sample_inputs(
    adapter: SenseNovaFixpointAdapter,
    mot_bridge: MoTBridge | None,
    calibrator: MonotoneFieldCalibrator | None,
    sample: UniFlowUndSample,
    *,
    train_rng: random.Random,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Prepare a single UND sample's embeddings (with MoT-Bridge + 15% perturbation immunity), labels & masks."""
    from sensenova_u1.models.neo_unify.modeling_neo_chat import load_image_native
    from sensenova_u1.models.neo_unify.modeling_qwen3 import create_block_causal_mask

    m = adapter.model
    tok = adapter.tokenizer
    device = adapter.device
    dtype = adapter.dtype

    img_ctx_id = int(tok.convert_tokens_to_ids("<IMG_CONTEXT>"))
    img_start_id = int(tok.convert_tokens_to_ids("<img>"))
    m.img_context_token_id = img_ctx_id
    m.img_start_token_id = img_start_id

    pv_list, ghw_list = [], []
    per_img_max = min(int(args.und_max_pixels), (2048 * 2048) // max(1, len(sample.images)))
    per_img_min = min(int(args.und_min_pixels), per_img_max)
    for img in sample.images:
        pv, ghw = load_image_native(
            img.convert("RGB"),
            m.patch_size,
            m.downsample_ratio,
            min_pixels=per_img_min,
            max_pixels=per_img_max,
            upscale=False,
        )
        pv_list.append(pv.to(device=device, dtype=dtype))
        ghw_list.append(ghw.to(device=device))
    pixel_values = torch.cat(pv_list, dim=0)
    grid_hw = torch.cat(ghw_list, dim=0)

    input_ids, labels, tok_stats = build_multiturn_masked_labels(
        tok,
        sample.turns,
        system_message=UND_SYSTEM_PROMPT,
        grid_hw=grid_hw,
        downsample_ratio=float(m.downsample_ratio),
        max_seq_len=int(args.max_seq_len),
        append_native_img_on_action=bool(args.append_native_img_on_action),
    )
    input_ids = input_ids.to(device)
    labels = labels.to(device)

    indexes = m.get_thw_indexes(input_ids[0], grid_hw)
    block_mask = create_block_causal_mask(indexes[0]).to(device=device, dtype=dtype)

    # Guard against HF `enable_input_require_grads()` forward hooks on frozen `embed_tokens`:
    # detach+clone under `torch.no_grad()` so no leaf-view in-place error can ever occur!
    with torch.no_grad():
        vit_embeds = m.extract_feature(pixel_values, grid_hw=grid_hw).detach().clone()
        base_input_embeds = m.language_model.get_input_embeddings()(input_ids).detach().clone()

    # Optional MoT-Bridge continuous physical field injection with 15% shift/zero immunity
    if mot_bridge is not None:
        field_t: torch.Tensor | None = None
        delta_h_gen: torch.Tensor | None = None
        if sample.field_npz is not None and "cal_map" in sample.field_npz:
            cal_map = sample.field_npz["cal_map"]
            field_t = pack_physical_field(cal_prob=cal_map, device=device, dtype=torch.float32)
        elif args.online_bridge_cgf and calibrator is not None:
            q_pil = sample.images[sample.query_img_index]
            ref_pils = sample.images[: sample.query_img_index]
            cgf = compute_cgf_batched(
                adapter,
                q_pil,
                ref_pils,
                t_grid_sn=(0.45,),
                num_noise=1,
                target_pixels=args.target_pixels,
                same_weight_keep=True,
                null_drop_refs=not bool(getattr(args, "matched_ref_keep", False)),
                return_gen_hidden=bool(mot_bridge.config.use_gen_hidden),
            )
            with torch.no_grad():
                p_cal = calibrator(cgf.anomaly_map).sigmoid()
            field_t = pack_physical_field(
                displacement=cgf.displacement,
                anomaly_map=cgf.anomaly_map,
                cal_prob=p_cal,
                uncertainty=cgf.uncertainty,
                device=device,
                dtype=torch.float32,
            )
            delta_h_gen = cgf.delta_h_gen

        if field_t is not None:
            if train_rng.random() < float(args.bridge_perturb_prob):
                interv_mode = "shifted" if train_rng.random() < 0.5 else "zero"
            else:
                interv_mode = "aligned"
            vit_embeds, _ = mot_bridge.inject_into_vit_embeds(
                vit_embeds=vit_embeds,
                grid_hw=grid_hw,
                query_img_index=sample.query_img_index,
                field=field_t,
                delta_h_gen=delta_h_gen,
                downsample_ratio=float(m.downsample_ratio),
                intervention_mode=interv_mode,
                rng=train_rng,
            )

    # Out-of-place scatter so autograd into `mot_bridge` is 100% preserved
    _, _, C = base_input_embeds.shape
    selected_mask = input_ids == img_ctx_id
    vit_flat = vit_embeds.reshape(-1, C).to(device=device, dtype=base_input_embeds.dtype)
    if int(selected_mask.sum().item()) != int(vit_flat.shape[0]):
        raise RuntimeError(
            f"Image token mismatch: {int(selected_mask.sum().item())} slots vs {int(vit_flat.shape[0])} features"
        )
    input_embeds = base_input_embeds.masked_scatter(selected_mask.unsqueeze(-1).expand_as(base_input_embeds), vit_flat)
    return {
        "input_embeds": input_embeds,
        "labels": labels,
        "indexes": indexes,
        "block_mask": block_mask,
        "tok_stats": tok_stats,
    }


def mcq_choice_weights(labels: torch.Tensor, tokenizer: Any, answer: str, fraction: float) -> torch.Tensor:
    """Allocate a fixed share of a single replay example's shifted CE to its decision."""
    if labels.ndim != 2 or labels.shape[0] != 1 or not 0 < fraction < 1 or answer not in tuple("ABCD"):
        raise ValueError("Expected one four- or two-way example and a choice fraction in (0,1)")
    prefix = _tokenize_no_special(tokenizer, "Answer:")
    pattern = _tokenize_no_special(tokenizer, f"Answer: {answer}")
    if len(pattern) != len(prefix) + 1 or pattern[:-1] != prefix:
        raise ValueError("Expected a single decision token after Answer:")
    shifted = labels[0, 1:]
    if shifted.numel() < len(pattern):
        raise ValueError("Truncated choice")
    windows = shifted.unfold(0, len(pattern), 1)
    match = (windows == labels.new_tensor(pattern)).all(dim=-1).nonzero().flatten()
    if match.numel() != 1:
        raise ValueError("Missing, ambiguous or mismatched gold answer in assistant tokens")
    weights = torch.ones_like(labels, dtype=torch.float32)
    weights[0, match.item() + len(pattern)] = (shifted.ne(-100).sum() - 1) * fraction / (1 - fraction)
    return weights


def _run_und_batch(
    adapter: SenseNovaFixpointAdapter,
    mot_bridge: MoTBridge | None,
    calibrator: MonotoneFieldCalibrator | None,
    samples: Sequence[UniFlowUndSample],
    *,
    train_rng: random.Random,
    args: argparse.Namespace,
    grad_scale: float,
    mcq_answer: str | None = None,
    choice_fraction: float = 0.0,
) -> tuple[float, dict[str, int]]:
    """P1-1: True `[B, L_max, D]` tensor-batched UND forward & backward with exact token-normalized CE."""
    prepared = [
        _prepare_und_sample_inputs(
            adapter,
            mot_bridge,
            calibrator,
            sample,
            train_rng=train_rng,
            args=args,
        )
        for sample in samples
    ]
    batch = collate_und_batch(prepared, pad_label=-100)
    m = adapter.model
    batch_embeds = batch["input_embeds"]
    if not batch_embeds.requires_grad:
        batch_embeds = batch_embeds.detach().requires_grad_(True)

    dec_w = float(getattr(args, "decision_token_weight", 1.0))
    img_w = float(getattr(args, "img_token_weight", 1.0))
    tok_weights: torch.Tensor | None = None
    und_decision_tokens = 0
    if choice_fraction and mcq_answer is not None:
        if dec_w != 1.0 or img_w != 1.0:
            raise ValueError("Do not combine choice weighting with decision-line weighting")
        tok_weights = mcq_choice_weights(batch["labels"], adapter.tokenizer, mcq_answer, choice_fraction)
        und_decision_tokens = 1
    elif dec_w != 1.0 or img_w != 1.0:
        raw_img_id = adapter.tokenizer.convert_tokens_to_ids("<img>")
        img_id = int(raw_img_id) if (raw_img_id is not None and int(raw_img_id) >= 0) else 151670
        tok_weights = build_decision_token_weights(
            batch["labels"],
            adapter.tokenizer,
            decision_weight=dec_w,
            img_token_weight=img_w,
            img_token_id=img_id,
            ignore_index=-100,
        )
        shift_lbl = batch["labels"][:, 1:]
        shift_w = tok_weights[:, 1:]
        und_decision_tokens = int(((shift_w > 1.0) & (shift_lbl != -100)).sum().item())

    base_mcq_kl_w = float(getattr(args, "base_mcq_kl_weight", 0.0))
    mcq_idx = [i for i, s in enumerate(samples) if bool(getattr(s, "is_mcq", False))]
    base_mcq_logits: torch.Tensor | None = None
    if base_mcq_kl_w > 0.0 and mcq_idx and hasattr(m.language_model.model, "disable_adapter"):
        with torch.no_grad(), m.language_model.model.disable_adapter():
            b_out = m.language_model.model(
                inputs_embeds=batch_embeds.detach(),
                indexes=batch["indexes"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
            )
            base_mcq_logits = m.language_model.lm_head(b_out.last_hidden_state).detach()

    base_mcq_kl_val = 0.0
    with torch.enable_grad():
        outputs = m.language_model.model(
            inputs_embeds=batch_embeds,
            indexes=batch["indexes"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        )
        logits = m.language_model.lm_head(outputs.last_hidden_state)
        loss, n_valid = compute_batched_causal_lm_loss(
            logits,
            batch["labels"],
            ignore_index=-100,
            token_weights=tok_weights,
        )
        total_loss = loss
        if base_mcq_logits is not None and mcq_idx:
            idx_t = torch.tensor(mcq_idx, device=logits.device, dtype=torch.long)
            s_sub = logits.index_select(0, idx_t)[:, :-1, :].float()
            t_sub = base_mcq_logits.index_select(0, idx_t)[:, :-1, :].float()
            lbl_sub = batch["labels"].index_select(0, idx_t)[:, 1:].to(device=logits.device)
            valid_m = lbl_sub != -100
            log_p_s = F.log_softmax(s_sub, dim=-1)
            p_t = F.softmax(t_sub, dim=-1)
            kl_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1)
            kl_tok = torch.where(valid_m, kl_tok, torch.zeros_like(kl_tok))
            per_s_kl = kl_tok.sum(dim=1) / valid_m.float().sum(dim=1).clamp_min(1.0)
            kl_mean = per_s_kl.mean()
            mcq_frac = float(len(mcq_idx)) / float(max(1, len(samples)))
            total_loss = total_loss + (base_mcq_kl_w * mcq_frac) * kl_mean
            base_mcq_kl_val = float(kl_mean.detach().item())
        (total_loss * float(grad_scale)).backward()

    tok_stats = dict(batch["tok_stats"])
    tok_stats["decision_loss_tokens"] = int(und_decision_tokens)
    tok_stats["und_decision_frac_num"] = int(und_decision_tokens)
    tok_stats["und_decision_frac_den"] = int(n_valid)
    tok_stats["und_decision_frac"] = float(und_decision_tokens) / float(max(1, n_valid))
    if base_mcq_logits is not None and mcq_idx:
        tok_stats["base_mcq_kl_x1e4"] = int(round(base_mcq_kl_val * 10000.0))
        tok_stats["base_mcq_kl_cnt"] = 1
    return float(loss.item()) * grad_scale, tok_stats


def _run_und_microstep(
    adapter: SenseNovaFixpointAdapter,
    mot_bridge: MoTBridge | None,
    calibrator: MonotoneFieldCalibrator | None,
    sample: UniFlowUndSample,
    *,
    train_rng: random.Random,
    args: argparse.Namespace,
    grad_scale: float,
) -> tuple[float, dict[str, int]]:
    """Single-sample convenience wrapper delegating to true batched `_run_und_batch`."""
    return _run_und_batch(
        adapter,
        mot_bridge,
        calibrator,
        [sample],
        train_rng=train_rng,
        args=args,
        grad_scale=grad_scale,
    )


# ---------------------------------------------------------------------------
# 8. Atomic Preemption-Safe Checkpointing
# ---------------------------------------------------------------------------


def save_uniflow_checkpoint(
    out_dir: str | Path,
    step: int,
    peft_model: nn.Module,
    mot_bridge: MoTBridge | None,
    calibrator: MonotoneFieldCalibrator,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    attach_info: dict[str, Any] | None = None,
    args_dict: dict[str, Any] | None = None,
    extra_state: dict[str, Any] | None = None,
    adapter_name: str = "default",
    keep_last: int = 3,
) -> Path:
    """Atomically save UniFlow checkpoint:

      ckpt_step_<step:06d>/
        ├── unified_lora/           (exact resumable unified adapter weights + config)
        ├── standard_peft_export/   (100% vanilla PEFT export for `merge_and_unload()`)
        ├── mot_bridge.pt           (MoTBridge config + state_dict)
        ├── calibrator.pt           (MonotoneFieldCalibrator state_dict)
        ├── trainer_state.pt        (optimizer, scheduler, step, RNG, stats)
        └── COMPLETE
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    final_dir = root / f"ckpt_step_{step:06d}"
    tmp_dir = root / f"ckpt_step_{step:06d}.tmp.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Resumable unified_lora/ (preserves shared A / K2 branches bit-exactly)
    uni_dir = tmp_dir / "unified_lora"
    uni_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(peft_model, "peft_config") and adapter_name in peft_model.peft_config:
        peft_model.peft_config[adapter_name].save_pretrained(str(uni_dir))
    trainable_sd = {
        k: v.detach().cpu().clone()
        for k, v in peft_model.named_parameters()
        if v.requires_grad
    }
    _atomic_torch_save(
        {
            "state_dict": trainable_sd,
            "attach_info": attach_info or {},
            "adapter_name": adapter_name,
        },
        uni_dir / "unified_lora.pt",
    )

    # 2. 100% standard PEFT export (shared A materialized + full combined delta if fold_into_base + meta.json)
    ws_mode = (args_dict or {}).get("warmstart_mode")
    export_standard_peft_adapter(
        peft_model,
        tmp_dir / "standard_peft_export",
        adapter_name=adapter_name,
        warmstart_mode=str(ws_mode) if ws_mode else None,
    )

    # 3. MoT-Bridge
    if mot_bridge is not None:
        save_mot_bridge(mot_bridge, tmp_dir / "mot_bridge.pt")

    # 4. Calibrator
    _atomic_torch_save(
        {
            "step": int(step),
            "calibrator": calibrator.state_dict(),
            "args": args_dict or {},
        },
        tmp_dir / "calibrator.pt",
    )

    # 5. Full trainer state
    trainer_payload: dict[str, Any] = {
        "step": int(step),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "attach_info": attach_info or {},
        "extra": extra_state or {},
        "args": args_dict or {},
    }
    if torch.cuda.is_available():
        trainer_payload["rng_cuda"] = torch.cuda.get_rng_state()
    _atomic_torch_save(trainer_payload, tmp_dir / "trainer_state.pt")

    (tmp_dir / "COMPLETE").write_text(f"{step}\n", encoding="utf-8")
    _fsync_dir_safe(tmp_dir)

    if final_dir.exists():
        shutil.rmtree(final_dir)
    os.replace(tmp_dir, final_dir)

    ptr_tmp = root / f"latest.part.{os.getpid()}"
    ptr_tmp.write_text(final_dir.name + "\n", encoding="utf-8")
    os.replace(ptr_tmp, root / "latest")
    _fsync_dir_safe(root)

    if keep_last > 0:
        complete = sorted(
            p for p in root.glob("ckpt_step_*")
            if p.is_dir() and ".tmp" not in p.name and (p / "COMPLETE").exists()
        )
        for old in complete[:-keep_last]:
            shutil.rmtree(old, ignore_errors=True)

    return final_dir


def find_latest_uniflow_checkpoint(out_dir: str | Path) -> Path | None:
    root = Path(out_dir)
    if not root.exists():
        return None
    ptr = root / "latest"
    if ptr.is_file():
        cand = root / ptr.read_text(encoding="utf-8").strip()
        if cand.is_dir() and (cand / "COMPLETE").exists():
            return cand
    complete = sorted(
        p for p in root.glob("ckpt_step_*")
        if p.is_dir() and ".tmp" not in p.name and (p / "COMPLETE").exists()
    )
    return complete[-1] if complete else None


def load_uniflow_checkpoint(
    ckpt_dir: str | Path,
    peft_model: nn.Module,
    mot_bridge: MoTBridge | None,
    calibrator: MonotoneFieldCalibrator,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    *,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Restore UniFlow checkpoint in-place (preserving optimizer parameter identities)."""
    cdir = Path(ckpt_dir)
    if not (cdir / "COMPLETE").exists():
        raise FileNotFoundError(f"Incomplete UniFlow checkpoint (missing COMPLETE): {cdir}")

    uni_pt = cdir / "unified_lora" / "unified_lora.pt"
    if uni_pt.is_file():
        payload = torch.load(uni_pt, map_location=map_location, weights_only=False)
        sd = payload.get("state_dict") or {}
        param_map = dict(peft_model.named_parameters())
        with torch.no_grad():
            for k, v in sd.items():
                if k in param_map:
                    param_map[k].copy_(v.to(device=param_map[k].device, dtype=param_map[k].dtype))

    bridge_pt = cdir / "mot_bridge.pt"
    if mot_bridge is not None and bridge_pt.is_file():
        b_ckpt = torch.load(bridge_pt, map_location=map_location, weights_only=False)
        mot_bridge.load_state_dict(b_ckpt["state_dict"], strict=True)

    cal_pt = cdir / "calibrator.pt"
    if cal_pt.is_file():
        cal_ckpt = torch.load(cal_pt, map_location=map_location, weights_only=False)
        calibrator.load_state_dict(cal_ckpt["calibrator"], strict=True)

    state = torch.load(cdir / "trainer_state.pt", map_location=map_location, weights_only=False)
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and "scheduler" in state:
        scheduler.load_state_dict(state["scheduler"])
    if restore_rng:
        if "rng_python" in state:
            random.setstate(state["rng_python"])
        if "rng_numpy" in state:
            np.random.set_state(state["rng_numpy"])
        if "rng_torch" in state and isinstance(state["rng_torch"], torch.Tensor):
            torch.set_rng_state(state["rng_torch"].cpu())
        if "rng_cuda" in state and torch.cuda.is_available() and isinstance(state["rng_cuda"], torch.Tensor):
            torch.cuda.set_rng_state(state["rng_cuda"].cpu())
    return state


# ---------------------------------------------------------------------------
# 9. Periodic Rank-0 Zero-Shot Dev Evaluation (Same-Weight Keep, 0 `disable_adapter`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_uniflow_dev(
    adapter: SenseNovaFixpointAdapter,
    calibrator: MonotoneFieldCalibrator,
    dev_root: Path,
    dev_name: str = "reinad_dev_mvtec",
    *,
    k_shot: int = 1,
    max_test_per_cat: int = 24,
    t_grid_sn: tuple[float, ...] = (0.25, 0.45, 0.65),
    num_noise: int = 1,
    target_pixels: int = 512 * 512,
    eval_size: int = 256,
    topk_frac: float = 0.005,
    seed: int = 0,
    null_drop_refs: bool = True,
) -> dict[str, Any]:
    """Same-weight zero-shot dev evaluation (never calls `disable_adapter()`)."""
    if is_heldout([dev_name]):
        raise RuntimeError(f"REFUSED: {dev_name} is in HELDOUT_DATASETS!")

    adapter.model.eval()
    calibrator.eval()
    samples = load_mvtec_style(dev_root, dev_name)
    by_cat = defaultdict(list)
    for s in samples:
        by_cat[s.category].append(s)

    per_cat_raw: dict[str, dict[str, float]] = {}
    per_cat_cal: dict[str, dict[str, float]] = {}
    all_masks, all_raw, all_cal, all_widths = [], [], [], []
    keep_all_psnrs, keep_roi_psnrs = [], []
    t0 = time.time()

    for cat, items in sorted(by_cat.items()):
        train = [s for s in items if s.split == "train" and s.label == 0]
        test = [s for s in items if s.split == "test"]
        if not test or len(train) < k_shot:
            continue
        rng = random.Random(f"{cat}-{seed}")
        ref_pils = [Image.open(s.image).convert("RGB") for s in rng.sample(train, k_shot)] if k_shot > 0 else []

        if len(test) > max_test_per_cat:
            pos = [s for s in test if s.label == 1]
            neg = [s for s in test if s.label == 0]
            half = max_test_per_cat // 2
            test = rng.sample(pos, min(len(pos), half)) + rng.sample(
                neg, min(len(neg), max_test_per_cat - min(len(pos), half))
            )

        raw_maps, cal_maps, raw_scores, cal_scores = [], [], [], []
        for idx, s in enumerate(test):
            with Image.open(s.image) as im:
                q_pil = im.convert("RGB")
            cgf = compute_cgf_batched(
                adapter,
                q_pil,
                ref_pils,
                prompt_norm=DEFAULT_PROMPT_NORM if k_shot > 0 else DEFAULT_PROMPT_NORM_ZERO_SHOT,
                t_grid_sn=t_grid_sn,
                num_noise=num_noise,
                init_mode="interpolated",
                target_pixels=target_pixels,
                seed=seed * 10000 + idx,
                topk_frac=topk_frac,
                same_weight_keep=True,
                null_drop_refs=bool(null_drop_refs),
            )
            amp = cgf.anomaly_map
            cal_prob = calibrator(amp).sigmoid()
            H, W = amp.shape[-2], amp.shape[-1]
            x_src = _pil_to_norm_tensor(q_pil, (W, H), adapter.device, torch.float32)
            gt_t = torch.from_numpy(load_mask(s.mask, H)).to(adapter.device) if s.label == 1 else None
            p_all, p_roi = compute_psnr_from_norm(cgf.y0_null_mean, x_src, gt_t)
            keep_all_psnrs.append(p_all)
            if math.isfinite(p_roi):
                keep_roi_psnrs.append(p_roi)

            raw_up = F.interpolate(amp[:, None], size=(eval_size, eval_size), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            cal_up = F.interpolate(cal_prob[:, None], size=(eval_size, eval_size), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            raw_maps.append(raw_up)
            cal_maps.append(cal_up)
            raw_scores.append(float(topk_image_score(raw_up, frac=topk_frac)))
            cal_scores.append(float(topk_image_score(cal_up, frac=topk_frac)))

        labels = np.array([s.label for s in test], dtype=np.uint8)
        masks_arr = np.stack([load_mask(s.mask, eval_size) for s in test], axis=0)
        raw_arr = np.stack(raw_maps, axis=0)
        cal_arr = np.stack(cal_maps, axis=0)
        widths = [defect_short_axis_px(np.asarray(Image.open(s.mask).convert("L")) > 0) if s.mask else 0.0 for s in test]
        per_cat_raw[cat] = category_metrics(labels, masks_arr, raw_arr, image_scores=np.asarray(raw_scores, dtype=np.float32))
        per_cat_cal[cat] = category_metrics(labels, masks_arr, cal_arr, image_scores=np.asarray(cal_scores, dtype=np.float32))
        all_masks.append(masks_arr)
        all_raw.append(raw_arr)
        all_cal.append(cal_arr)
        all_widths.extend(widths)

    def _macro(pc: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
        keys = sorted({mk for v in pc.values() for mk in v})
        return {k: float(np.nanmean([v[k] for v in pc.values() if k in v])) for k in keys}

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "raw_cgf_summary": _macro(per_cat_raw),
        "cal_cgf_summary": _macro(per_cat_cal),
        "keep_fidelity": {
            "psnr_keep_all_db": round(float(np.mean(keep_all_psnrs)), 2) if keep_all_psnrs else float("nan"),
            "psnr_keep_roi_db": round(float(np.mean(keep_roi_psnrs)), 2) if keep_roi_psnrs else float("nan"),
        },
        "raw_buckets": evaluate_by_defect_width(np.concatenate(all_masks, axis=0), np.concatenate(all_raw, axis=0), all_widths) if all_masks else {},
        "cal_buckets": evaluate_by_defect_width(np.concatenate(all_masks, axis=0), np.concatenate(all_cal, axis=0), all_widths) if all_masks else {},
    }


# ---------------------------------------------------------------------------
# 10. CLI Parser & Main DDP Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--sensenova-repo", type=Path, required=True)
    parser.add_argument("--realiad-root", type=Path, required=True)
    parser.add_argument("--variety-root", type=Path, default=None)
    parser.add_argument("--cf-jsonl", type=Path, default=None)
    parser.add_argument("--und-jsonl", type=Path, nargs="+", required=True, help="Dual-mode + multi-turn `turns` understanding JSONL file(s)")
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--cf-evidence-dir", type=Path, default=None, help="Precomputed CGF .npz directory for MoT-Bridge")
    parser.add_argument("--clean-base-dir", type=Path, default=None, help="Offline self-repaired clean base images x_hat_n")
    parser.add_argument("--no-telea", action="store_true", help="Forbid Telea inpainting fallback on real anomalous inject episodes")
    parser.add_argument(
        "--exclude-v3-source-dev",
        action="store_true",
        default=False,
        help="Exclude all 6 unseen V3_SOURCE_DEV_CATEGORIES from Real-IAD, Real-IAD_Variety, CounterfactualIADIndex, and assert 0 overlap in und_jsonl",
    )
    parser.add_argument("--dev-root", type=Path, default=None)
    parser.add_argument("--dev-name", type=str, default="reinad_dev_mvtec")
    parser.add_argument("--out-dir", type=Path, required=True)

    # Unified Pure K=1 architecture & initialization
    parser.add_argument("--gen-arch", type=str, choices=("pure_k1", "prefix_gated_k2"), default="pure_k1")
    parser.add_argument("--rank-und", type=int, default=32)
    parser.add_argument("--alpha-und", type=int, default=None)
    parser.add_argument("--rank-gen", type=int, default=64)
    parser.add_argument("--alpha-gen", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--share-input-basis", action="store_true", help="Share input basis A across same-layer same-projection (_und, _mot_gen) pairs")
    init_group = parser.add_mutually_exclusive_group()
    init_group.add_argument(
        "--warmstart-from-ckpts",
        type=Path,
        nargs=2,
        metavar=("REPAIR_CKPT", "UND_CKPT"),
        default=None,
        help="Warmstart from verified <repair_ckpt> and <und_ckpt>",
    )
    init_group.add_argument("--from-base", action="store_true", help="Train cleanly from base weights for equal-budget ablation")
    parser.add_argument(
        "--warmstart-mode",
        type=str,
        choices=("subspace_init", "fold_into_base"),
        default="subspace_init",
        help="Default `subspace_init` keeps 100%% delta in LoRA relative to official base; `fold_into_base` folds into base and exports combined delta + meta.json",
    )
    parser.add_argument("--grad-checkpointing", action="store_true", default=True, help="Enable memory-safe gradient checkpointing on _und & differentiable prefix")
    parser.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    parser.add_argument("--no-und-sdpa", action="store_true", default=False, help="Disable _und SDPA patch (not recommended; eager 4-shot OOMs)")

    # H200 native large batch & stratified LR schedule
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--und-grad-accum", type=int, default=0, help="Optional separate grad-accum for UND steps (0 = use --grad-accum)")
    parser.add_argument("--und-epoch-shuffle", action="store_true", default=False, help="Iterate UND dataset in deterministic distributed integer epochs without replacement")
    parser.add_argument("--base-mcq-kl-weight", type=float, default=0.0, help="Forward KL(p_Base || p_student) on MCQ samples via disable_adapter() to prevent VLM domain narrowing")
    parser.add_argument("--matched-ref-keep", action="store_true", default=False, help="Use symmetric matched-reference KEEP branch (null_drop_refs=False) in training & dev eval")
    parser.add_argument("--lambda-bg-flow-match", type=float, default=0.0, help="Generation-safe background flow alignment weight on (1 - mask): ||(x0_rep - sg(x0_keep)) * bg||^2")
    parser.add_argument("--micro-batch-und", type=int, default=8)
    parser.add_argument("--micro-batch-gen", type=int, default=4)
    parser.add_argument("--lr-und", type=float, default=2e-5, help="LR for A / B_und")
    parser.add_argument("--lr-b-gen", type=float, default=3e-5, help="LR for B_gen")
    parser.add_argument("--lr-bridge", type=float, default=3e-4, help="LR for MoT-Bridge body")
    parser.add_argument("--lr-bridge-gate", type=float, default=1e-3, help="LR for MoT-Bridge scalar gates gamma_* (weight_decay=0)")
    parser.add_argument("--lr-cal", type=float, default=2e-3, help="LR for MonotoneFieldCalibrator")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=35)
    parser.add_argument("--min-lr-ratio", type=float, default=0.10)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    # Pure REPAIR / KEEP / INJECT loss weights & guardrails
    parser.add_argument("--lambda-field", type=float, default=1.0)
    parser.add_argument("--lambda-margin", type=float, default=1.0)
    parser.add_argument("--lambda-idem", type=float, default=2.0)
    parser.add_argument("--lambda-repair-clean", type=float, default=10.0)
    parser.add_argument("--lambda-keep-start", type=float, default=0.05)
    parser.add_argument("--lambda-keep-end", type=float, default=0.20)
    parser.add_argument("--lambda-keep-ramp-steps", type=int, default=400)
    parser.add_argument("--keep-grad-cap-ratio", type=float, default=0.25, help="Max KEEP grad norm on _mot_gen relative to repair main loss")
    parser.add_argument("--lambda-inj-vel", type=float, default=1.0)
    parser.add_argument("--lambda-inj-idem", type=float, default=2.0)
    parser.add_argument("--lambda-inj-detail", type=float, default=0.1)
    parser.add_argument("--inj-detail-t-min", type=float, default=0.75, help="Apply L_inj_detail strictly when t > inj_detail_t_min")
    parser.add_argument("--cfg-drop-prob", type=float, default=0.15)
    parser.add_argument("--lambda-text-contrast", type=float, default=0.1)
    parser.add_argument("--text-contrast-margin", type=float, default=0.05)
    parser.add_argument("--lambda-pair", type=float, default=0.2)
    parser.add_argument("--lambda-range", type=float, default=0.5)
    parser.add_argument(
        "--lambda-inject-bg",
        type=float,
        default=0.0,
        help="v3 mask-exterior velocity preservation weight L_inject_bg on (1 - dilated_mask) matching v_clean (default 0.0 for v2 compat; v3 recommended 2.0)",
    )
    parser.add_argument("--pos-weight", type=float, default=4.0)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--margin-target", type=float, default=0.20)

    # Differentiable `_und` KV co-adaptation
    parser.add_argument("--kv-grad-scale-max", type=float, default=0.15)
    parser.add_argument("--kv-grad-ramp-steps", type=int, default=35)
    parser.add_argument("--detach-kv", action="store_true", help="Ablation switch: detach _und KV cache (0 grad to _und from flow)")

    # Multi-shot, multi-source, MoT-Bridge & Understanding options
    parser.add_argument("--k-shot-choices", type=str, default="0,1,2,4")
    parser.add_argument("--variety-prob", type=float, default=0.20)
    parser.add_argument("--cf-prob", type=float, default=0.15)
    parser.add_argument("--procedural-prob", type=float, default=0.20)
    parser.add_argument("--logical-in-proc-prob", type=float, default=0.40)
    parser.add_argument("--use-mot-bridge", action="store_true", default=True)
    parser.add_argument("--no-mot-bridge", dest="use_mot_bridge", action="store_false")
    parser.add_argument("--mot-bridge-ckpt", type=Path, default=None)
    parser.add_argument("--bridge-perturb-prob", type=float, default=0.15)
    parser.add_argument("--online-bridge-cgf", action="store_true", help="Compute live 1-step CGF + delta_h_gen when precomputed npz is absent")
    parser.add_argument("--multi-turn-boost", type=float, default=0.25, help="Sampling boost probability for multi-turn `turns` records")
    parser.add_argument("--append-native-img-on-action", action="store_true", default=True)
    parser.add_argument("--no-append-native-img-on-action", dest="append_native_img_on_action", action="store_false")
    parser.add_argument(
        "--decision-token-weight",
        type=float,
        default=1.0,
        help="v3 loss weight multiplier for assistant decision lines (Verdict/Answer/BBox/Action/Defect Type/Region); default 1.0 for v2 compat, v3 recommended 3.0-4.0",
    )
    parser.add_argument(
        "--img-token-weight",
        type=float,
        default=1.0,
        help="v3 loss weight multiplier for native <img> action tokens (default 1.0 for v2 compat; v3 recommended 4.0)",
    )
    parser.add_argument(
        "--use-native-self-repair-slot",
        action="store_true",
        default=False,
        help="v3 zero-sidecar closed-loop self-repair input: insert precomputed `blind_repair_path` as an extra native SenseNova image slot",
    )
    parser.add_argument(
        "--self-repair-shuffle-prob",
        type=float,
        default=0.15,
        help="Anti-sycophancy shuffle probability replacing `blind_repair_path` with another sample's repair image while keeping GT labels anchored to Query (default 0.15)",
    )

    # Resolution, noise schedule, logging, eval & checkpointing
    parser.add_argument("--target-pixels", type=int, default=512 * 512)
    parser.add_argument("--und-min-pixels", type=int, default=384 * 384)
    parser.add_argument("--und-max-pixels", type=int, default=768 * 768)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--t-min", type=float, default=0.20)
    parser.add_argument("--t-max", type=float, default=0.70)
    parser.add_argument("--t-max-inj", type=float, default=0.95)
    parser.add_argument("--topk-frac", type=float, default=0.005)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--keep-last-ckpts", type=int, default=3)
    parser.add_argument("--max-eval-per-cat", type=int, default=24)
    parser.add_argument("--resume", type=str, choices=("auto", "must", "never"), default="auto")
    parser.add_argument("--skip-step0-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dev_root is not None and is_heldout([args.dev_name]):
        raise SystemExit(f"REFUSED: {args.dev_name} is in HELDOUT_DATASETS.")

    rank, local_rank, world_size, device = init_distributed()
    is_main = rank == 0

    rank_seed = int(args.seed) + rank * 1009
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rank_seed)

    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[UniFlow-DDP] Starting world_size={world_size} (rank={rank}, device={device}, "
            f"gen_arch={args.gen_arch}, share_input_basis={args.share_input_basis}, "
            f"grad_accum={args.grad_accum}, mb_und={args.micro_batch_und}, mb_gen={args.micro_batch_gen})",
            flush=True,
        )
    barrier_if_distributed()

    adapter = SenseNovaFixpointAdapter(
        args.model_dir,
        args.sensenova_repo,
        device=device,
        dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
    )
    for p in adapter.model.parameters():
        p.requires_grad_(False)

    # Optional warmstart fold into base weights before attaching unified Pure K=1 LoRA
    if args.warmstart_from_ckpts is not None and not args.from_base and args.warmstart_mode == "fold_into_base":
        ws_info = warmstart_fold_ckpts_into_base(adapter.model.language_model.model, args.warmstart_from_ckpts)
        if is_main:
            print(f"[UniFlow-DDP] Warmstart fold_into_base: {ws_info}", flush=True)

    adapter.model.language_model.model, attach_info = attach_unified_lora(
        adapter.model.language_model.model,
        rank_und=args.rank_und,
        alpha_und=args.alpha_und,
        rank_gen=args.rank_gen,
        alpha_gen=args.alpha_gen,
        dropout=args.lora_dropout,
        gen_arch=args.gen_arch,
        share_input_basis=args.share_input_basis,
    )

    if args.warmstart_from_ckpts is not None and not args.from_base and args.warmstart_mode == "subspace_init":
        ws_info = warmstart_subspace_init(adapter.model.language_model.model, args.warmstart_from_ckpts)
        if is_main:
            print(f"[UniFlow-DDP] Warmstart subspace_init: {ws_info}", flush=True)

    # P0-1: Switch `_und` eager attention -> 4D block-causal SDPA & enable memory-safe gradient checkpointing
    mem_info = enable_und_sdpa_and_checkpointing(
        adapter.model,
        use_sdpa=not args.no_und_sdpa,
        grad_checkpointing=bool(args.grad_checkpointing),
    )
    if is_main:
        print(f"[UniFlow-DDP] Memory & attention config: {mem_info}", flush=True)

    # MoT-Bridge & MonotoneFieldCalibrator
    mot_bridge: MoTBridge | None = None
    if args.use_mot_bridge:
        if args.mot_bridge_ckpt is not None:
            mot_bridge = load_mot_bridge(args.mot_bridge_ckpt, device=device, dtype=torch.float32)
        else:
            h_size = int(getattr(adapter.model.language_model.config, "hidden_size", 4096))
            mot_bridge = MoTBridge(hidden_size=h_size, gen_hidden_dim=h_size).to(device=device, dtype=torch.float32)

    calibrator = MonotoneFieldCalibrator(in_channels=2, hidden=32).to(device=device, dtype=torch.float32)

    param_groups = build_uniflow_param_groups(
        adapter.model.language_model.model,
        mot_bridge=mot_bridge,
        calibrator=calibrator,
        lr_und=args.lr_und,
        lr_b_gen=args.lr_b_gen,
        lr_bridge=args.lr_bridge,
        lr_bridge_gate=args.lr_bridge_gate,
        lr_cal=args.lr_cal,
        weight_decay=args.weight_decay,
    )
    all_trainable: list[nn.Parameter] = [p for g in param_groups for p in g["params"]]
    mot_gen_params = collect_mot_gen_trainable_params(adapter.model.language_model.model)

    optimizer = torch.optim.AdamW(param_groups)
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_steps=args.steps,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
    )

    if is_main:
        grp_summary = ", ".join(
            f"{g['name']}(n={sum(p.numel() for p in g['params']):,}, lr={g['lr']:.1e}, wd={g['weight_decay']})"
            for g in param_groups
        )
        print(f"[UniFlow-DDP] Unified adapter attached: {attach_info}", flush=True)
        print(f"[UniFlow-DDP] Param groups: {grp_summary}", flush=True)

    # Atomic resume
    start_step = 0
    if args.resume != "never":
        latest_ckpt = find_latest_uniflow_checkpoint(args.out_dir)
        if latest_ckpt is not None:
            state = load_uniflow_checkpoint(
                latest_ckpt,
                adapter.model.language_model.model,
                mot_bridge,
                calibrator,
                optimizer=optimizer,
                scheduler=scheduler,
                map_location=device,
                restore_rng=is_main,
            )
            start_step = int(state.get("step", 0))
            if is_main:
                print(f"[UniFlow-DDP] Resumed from {latest_ckpt} at step={start_step}", flush=True)
        elif args.resume == "must":
            raise SystemExit(f"REFUSED: --resume=must specified but no COMPLETE checkpoint in {args.out_dir}")

    broadcast_trainable_params(all_trainable, src=0)
    barrier_if_distributed()

    # Datasets
    k_choices = tuple(int(x.strip()) for x in str(args.k_shot_choices).split(",") if x.strip() != "")
    excl_cats: set[str] | None = None
    if bool(getattr(args, "exclude_v3_source_dev", False)):
        from iadu.data.v3_source_split import V3_SOURCE_DEV_CATEGORIES, assert_no_source_dev_leakage

        excl_cats = set(V3_SOURCE_DEV_CATEGORIES)
    realiad_ds = RealIADZipDataset(
        args.realiad_root,
        exclude_categories=excl_cats,
        k_shot=1,
        anomaly_ratio=0.65,
        seed=rank_seed,
    )
    variety_ds = (
        RealIADVarietyZipDataset(
            args.variety_root,
            k_shot=1,
            anomaly_ratio=0.65,
            seed=rank_seed,
            exclude_categories=excl_cats,
        )
        if args.variety_root is not None
        else None
    )
    cf_idx = (
        CounterfactualIADIndex(args.cf_jsonl, exclude_categories=excl_cats)
        if (args.cf_jsonl is not None and args.cf_prob > 0.0)
        else None
    )
    base_flow_sampler = MultiSourceEpisodeSampler(
        realiad_ds,
        variety=variety_ds,
        cf_index=cf_idx,
        variety_prob=args.variety_prob,
        cf_prob=args.cf_prob,
        procedural_prob=args.procedural_prob,
        logical_in_proc_prob=args.logical_in_proc_prob,
        inject_prob=0.25,
        zero_shot_prob=0.0,
    )
    flow_sampler = UniFlowFlowSampler(
        base_flow_sampler,
        k_shot_choices=k_choices,
        clean_base_store=CleanBaseImageStore(args.clean_base_dir),
        no_telea=args.no_telea,
    )
    und_ds = UniFlowUndDataset(
        args.und_jsonl,
        realiad_root=args.realiad_root,
        variety_root=args.variety_root,
        image_root=args.image_root,
        cf_evidence_dir=args.cf_evidence_dir,
        seed=rank_seed,
        use_native_self_repair_slot=bool(args.use_native_self_repair_slot),
        self_repair_shuffle_prob=float(args.self_repair_shuffle_prob),
    )
    if excl_cats:
        assert_no_source_dev_leakage(und_ds.records, dev_categories=excl_cats, context="train_uniflow_ddp.und_ds")

    if is_main:
        print(
            f"[UniFlow-DDP] Data ready: Real-IAD({len(realiad_ds.categories)} cats), "
            f"UND({len(und_ds)} recs: think={und_ds.thinking_count}, non_think={und_ds.non_thinking_count}, "
            f"multi_turn={len(und_ds.multi_turn_indices)}), k_shot_choices={k_choices}, no_telea={args.no_telea}",
            flush=True,
        )

    metrics_path = args.out_dir / "metrics.jsonl"

    def _run_rank0_eval(step: int) -> None:
        if args.dev_root is None or not args.dev_root.is_dir():
            return
        barrier_if_distributed()
        if is_main:
            ev = evaluate_uniflow_dev(
                adapter,
                calibrator,
                args.dev_root,
                args.dev_name,
                k_shot=1,
                max_test_per_cat=args.max_eval_per_cat,
                target_pixels=args.target_pixels,
                topk_frac=args.topk_frac,
                seed=0,
                null_drop_refs=not bool(getattr(args, "matched_ref_keep", False)),
            )
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": step, **ev}) + "\n")
            rs = ev["raw_cgf_summary"]
            kf = ev["keep_fidelity"]
            print(
                f"[EVAL step={step:5d} ({ev['elapsed_s']}s)] RAW: I={rs.get('image_auroc', float('nan')):.3f} "
                f"P={rs.get('pixel_auroc', float('nan')):.3f} AP={rs.get('pixel_ap', float('nan')):.3f} "
                f"PRO={rs.get('aupro30', float('nan')):.3f} | KEEP: all={kf['psnr_keep_all_db']:.1f}dB "
                f"roi={kf['psnr_keep_roi_db']:.1f}dB",
                flush=True,
            )
        barrier_if_distributed()

    if start_step == 0 and not args.skip_step0_eval and args.dev_root is not None:
        _run_rank0_eval(0)

    train_rng = random.Random(rank_seed + 1337 + start_step)
    np_rng = np.random.default_rng(rank_seed + 4242 + start_step)
    gen = torch.Generator(device=device).manual_seed(rank_seed + 99 + start_step)
    optimizer.zero_grad(set_to_none=True)
    t_start = time.time()

    running: dict[str, list[float]] = defaultdict(list)
    cum_tok_stats: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    und_epoch_cursor = 0
    if start_step > 0 and args.resume != "never":
        _latest_for_cur = find_latest_uniflow_checkpoint(args.out_dir)
        if _latest_for_cur is not None and (_latest_for_cur / "trainer_state.pt").is_file():
            try:
                _st = torch.load(_latest_for_cur / "trainer_state.pt", map_location="cpu", weights_only=False)
                und_epoch_cursor = int((_st.get("extra_state") or {}).get("und_epoch_cursor", 0))
            except Exception:
                pass
    _und_epoch_cache: dict[int, list[int]] = {}

    def _draw_und_epoch_indices(n_local: int) -> list[int]:
        nonlocal und_epoch_cursor
        n_total = len(und_ds)
        out_idxs: list[int] = []
        for s_i in range(n_local):
            gpos = und_epoch_cursor + s_i * world_size + rank
            ep_id = gpos // n_total
            perm = _und_epoch_cache.get(ep_id)
            if perm is None:
                perm = list(range(n_total))
                random.Random(int(args.seed) + 7919 * ep_id).shuffle(perm)
                if len(_und_epoch_cache) > 4:
                    _und_epoch_cache.clear()
                _und_epoch_cache[ep_id] = perm
            out_idxs.append(perm[gpos % n_total])
        und_epoch_cursor += n_local * world_size
        return out_idxs

    args_serializable = {k: [str(x) for x in v] if isinstance(v, list) else (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}

    for step in range(start_step + 1, args.steps + 1):
        adapter.model.train()
        calibrator.train()
        if mot_bridge is not None:
            mot_bridge.train()

        task = get_step_task(step, DEFAULT_STEP_CYCLE)
        task_counts[task] += 1
        lambda_keep = compute_linear_ramp(step, args.lambda_keep_start, args.lambda_keep_end, args.lambda_keep_ramp_steps)
        kv_scale = compute_kv_grad_scale(step, args.kv_grad_ramp_steps, args.kv_grad_scale_max, detach_kv=args.detach_kv)

        grad_accum = max(1, int(args.grad_accum))
        step_metrics: dict[str, float] = defaultdict(float)
        step_psnr_all: list[float] = []
        step_psnr_roi: list[float] = []

        if task == "repair_keep":
            n_micro = max(1, int(args.micro_batch_gen)) * grad_accum
            grad_scale = 1.0 / float(n_micro)
            rep_grad_acc: list[torch.Tensor | None] = [None] * len(mot_gen_params)
            keep_grad_acc: list[torch.Tensor | None] = [None] * len(mot_gen_params)
            for _ in range(n_micro):
                ep = flow_sampler.sample_repair_keep_episode(train_rng, np_rng)
                out_l = _run_repair_keep_microstep(
                    adapter,
                    calibrator,
                    ep,
                    mot_gen_params=mot_gen_params,
                    train_rng=train_rng,
                    gen=gen,
                    args=args,
                    lambda_keep=lambda_keep,
                    kv_grad_scale=kv_scale,
                    grad_scale=grad_scale,
                    rep_grad_acc=rep_grad_acc,
                    keep_grad_acc=keep_grad_acc,
                )
                for k, v in out_l.items():
                    if k == "psnr_keep_all" and math.isfinite(v):
                        step_psnr_all.append(v)
                    elif k == "psnr_keep_roi" and math.isfinite(v):
                        step_psnr_roi.append(v)
                    else:
                        step_metrics[k] += v
            # P1-3a: Global active-aware DDP sync + global KEEP <= 25% REPAIR cap
            cap_global = sync_and_cap_global_repair_keep_grads(
                all_trainable,
                mot_gen_params,
                rep_grad_acc,
                keep_grad_acc,
                cap_ratio=args.keep_grad_cap_ratio,
            )
            step_metrics["keep_grad_scale_applied"] = float(cap_global["keep_grad_scale_applied"])
        elif task == "inject":
            n_micro = max(1, int(args.micro_batch_gen)) * grad_accum
            grad_scale = 1.0 / float(n_micro)
            for _ in range(n_micro):
                ep = flow_sampler.sample_inject_episode(train_rng, np_rng)
                out_l = _run_inject_microstep(
                    adapter,
                    ep,
                    train_rng=train_rng,
                    gen=gen,
                    args=args,
                    kv_grad_scale=kv_scale,
                    grad_scale=grad_scale,
                )
                for k, v in out_l.items():
                    step_metrics[k] += v
            # P1-3a: Active-aware DDP sync preserving `grad=None` for unused experts
            sync_gradients_ddp_active_aware(all_trainable)
        else:
            # P1-1: True `[micro_batch_und, L_max, D]` Tensor-Core batched forward & backward
            und_ga = int(getattr(args, "und_grad_accum", 0)) or grad_accum
            grad_scale = 1.0 / float(und_ga)
            mb_und = max(1, int(args.micro_batch_und))
            dec_num_step = 0
            dec_den_step = 0
            bkl_num_step = 0.0
            bkl_den_step = 0
            for _ in range(und_ga):
                if bool(getattr(args, "und_epoch_shuffle", False)):
                    chosen_idxs = _draw_und_epoch_indices(mb_und)
                else:
                    chosen_idxs = [
                        und_ds.sample_index(train_rng, multi_turn_boost=args.multi_turn_boost)
                        for _ in range(mb_und)
                    ]
                batch_samples = [und_ds.load_sample(ci, rng=train_rng) for ci in chosen_idxs]
                u_loss, t_stats = _run_und_batch(
                    adapter,
                    mot_bridge,
                    calibrator,
                    batch_samples,
                    train_rng=train_rng,
                    args=args,
                    grad_scale=grad_scale,
                )
                step_metrics["und_loss"] += u_loss
                dec_num_step += int(t_stats.get("und_decision_frac_num", 0))
                dec_den_step += int(t_stats.get("und_decision_frac_den", 0))
                if "base_mcq_kl_cnt" in t_stats:
                    bkl_num_step += float(t_stats.get("base_mcq_kl_x1e4", 0)) / 10000.0
                    bkl_den_step += int(t_stats.get("base_mcq_kl_cnt", 0))
                for tk, tv in t_stats.items():
                    if tk in ("und_decision_frac", "base_mcq_kl_x1e4", "base_mcq_kl_cnt"):
                        continue
                    cum_tok_stats[tk] += int(tv)
            if dec_den_step > 0:
                step_metrics["und_decision_frac"] = float(dec_num_step) / float(dec_den_step)
            if bkl_den_step > 0:
                step_metrics["base_mcq_kl"] = bkl_num_step / float(bkl_den_step)
            # P1-3a: Active-aware DDP sync preserving `grad=None` for unused `_mot_gen` & `calibrator`
            sync_gradients_ddp_active_aware(all_trainable)

        active_for_clip = [p for p in all_trainable if p.grad is not None]
        if active_for_clip:
            torch.nn.utils.clip_grad_norm_(active_for_clip, max_norm=args.grad_clip)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        for k, v in step_metrics.items():
            running[k].append(v)
        if step_psnr_all:
            running["psnr_keep_all"].append(float(np.mean(step_psnr_all)))
        if step_psnr_roi:
            running["psnr_keep_roi"].append(float(np.mean(step_psnr_roi)))

        if is_main and (step % args.log_every == 0 or step == start_step + 1):
            def _avg(key: str) -> float:
                vals = running.get(key)
                return float(np.mean(vals)) if vals else float("nan")

            lrs = {g["name"]: float(pg["lr"]) for g, pg in zip(param_groups, optimizer.param_groups)}
            gate_str = ""
            if mot_bridge is not None:
                gs_val = (
                    f"{math.tanh(float(mot_bridge.gamma_summary.item())):+.3f}"
                    if getattr(mot_bridge, "gamma_summary", None) is not None
                    else "off"
                )
                gate_str = (
                    f" gates=(g1={math.tanh(float(mot_bridge.gamma_1.item())):+.3f},"
                    f"g2={math.tanh(float(mot_bridge.gamma_2.item())):+.3f},"
                    f"gs={gs_val})"
                )
            print(
                f"[step {step:5d}/{args.steps} {task:11s}] ({time.time() - t_start:6.1f}s) "
                f"lr_und={lrs.get('lora_a_and_b_und', 0.0):.2e} lr_bg={lrs.get('lora_b_gen', 0.0):.2e} "
                f"kv_sc={kv_scale:.3f} lam_k={lambda_keep:.3f} | "
                f"rep={_avg('repair_main'):.4f} keep={_avg('keep_raw'):.4f} "
                f"psnrK=({_avg('psnr_keep_all'):.1f}/{_avg('psnr_keep_roi'):.1f}dB) | "
                f"inj={_avg('inj_vel'):.4f} injBg={_avg('inject_bg'):.4f} det={_avg('inj_detail'):.4f} txtC={_avg('text_contrast'):.4f} pair={_avg('pair'):.4f} | "
                f"und={_avg('und_loss'):.4f} bkl={_avg('base_mcq_kl'):.4f} bgF={_avg('bg_flow'):.4f} decF={_avg('und_decision_frac'):.3f} T2tok={cum_tok_stats['t2_plus_loss_tokens']} "
                f"IMGtok={cum_tok_stats['img_action_loss_tokens']} MT={cum_tok_stats['has_multi_turn']}{gate_str}",
                flush=True,
            )
            running.clear()

        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps):
            _run_rank0_eval(step)

        if args.save_every > 0 and (step % args.save_every == 0 or step == args.steps):
            barrier_if_distributed()
            if is_main:
                saved = save_uniflow_checkpoint(
                    args.out_dir,
                    step,
                    adapter.model.language_model.model,
                    mot_bridge,
                    calibrator,
                    optimizer,
                    scheduler,
                    attach_info=attach_info,
                    args_dict=args_serializable,
                    extra_state={
                        "cum_tok_stats": dict(cum_tok_stats),
                        "task_counts": dict(task_counts),
                        "k_shot_counts": dict(flow_sampler.k_shot_counts),
                        "und_epoch_cursor": int(und_epoch_cursor),
                    },
                    keep_last=args.keep_last_ckpts,
                )
                print(f"[UniFlow-DDP] Saved atomic checkpoint -> {saved}", flush=True)
            barrier_if_distributed()

    realiad_ds.close()
    if variety_ds is not None:
        variety_ds.close()
    und_ds.close()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    if is_main:
        print(f"[UniFlow-DDP] Finished in {time.time() - t_start:.1f}s. Artifacts at {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
