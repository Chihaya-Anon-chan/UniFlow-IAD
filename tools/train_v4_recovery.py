"""UniFlow-IAD Stage-2 Anchored Understanding SFT Trainer (8-GPU DDP, preemption-safe).

Implements Stage-2 anchored understanding refinement:
1. Strict freeze of ALL `mot_gen` tensors (both LoRA-A and LoRA-B). Only `und`
   LoRA-A (`lr_a=1.5e-6`) and `und` LoRA-B (`lr_b=9e-6`) enter two separate
   AdamW parameter groups (`weight_decay=0.01`, `grad_clip=1.0`, warmup +
   cosine decay).
2. Group- and swap-pair-preserving deterministic batch scheduler: never splits a
   4-image shared-option group (`group_id` / `replay_group_id`) or a same-image
   A/B dual-order pair (`swap_pair_id`) across optimizer updates, and packs
   `swap_pair_id` pairs into the same micro-batch whenever `micro_batch_size >= 2`.
3. True batched (`B >= 1`) per-sample token weighting + task-normalized loss
   aggregation (`0.45 L_MCQ + 0.25 L_Box + 0.23 L_Action + 0.07 L_Logical +
   0.10 L_anchor + 0.05 L_KV`) plus A/B swap consistency `L_swap = 0.2 * SmoothL1(d1 - d2)`
   with a reserved 4-way permutation consistency weight (`perm4_swap_weight`).
   `L_anchor` strictly excludes all MCQ samples (never distills erroneous s300 MCQ).
   `L_KV` runs every `kv_every` (default 4) steps on generation prefix KV caches
   and can be disabled via `--kv-weight 0`.
4. Preemption-safe atomic checkpointing: all ranks
   synchronize and gather RNG states before `.partial -> .pt` atomic commit of
   trainable params, optimizer, LR scheduler, step, full data-scheduler cursor,
   per-rank Python/NumPy/Torch/CUDA RNG states, and a standard PEFT adapter
   export preserving `mot_gen` weights bit-identically. Supports milestone
   adapter retention via `--save-candidates 64,96,128`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import time
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from iadu.fixpoint.train_s2_ddp import (
    _atomic_torch_save,
    _fsync_dir_safe,
    barrier_if_distributed,
    broadcast_trainable_params,
    build_warmup_cosine_scheduler,
    init_distributed,
)
from iadu.fixpoint.train_uniflow_ddp import (
    _ACTION_TAG_DETECT_RE,
    _DECISION_LINE_PREFIX_RE,
    _THINK_SPAN_RE,
    _decode_single_token_piece,
    _prepare_und_sample_inputs,
    _tokenize_no_special,
    collate_und_batch,
    enable_und_sdpa_and_checkpointing,
    is_mot_gen_module_name,
    sync_gradients_ddp_active_aware,
    UniFlowUndDataset,
)


# ---------------------------------------------------------------------------
# Constants & Task Normalization
# ---------------------------------------------------------------------------

TASK_BUCKETS: tuple[str, ...] = ("mcq", "box", "action", "logical")

DEFAULT_TASK_RATIOS: dict[str, float] = {
    "mcq": 0.50,
    "box": 0.25,
    "action": 0.19,
    "logical": 0.06,
}

DEFAULT_LOSS_WEIGHTS: dict[str, float] = {
    "mcq": 0.45,
    "box": 0.25,
    "action": 0.23,
    "logical": 0.07,
}

_FORBIDDEN_TRAINABLE_SUBSTRINGS: tuple[str, ...] = (
    "_mot_gen",
    "mlp_mot_gen",
    "uniflow_k2_branch",
    "fm_modules",
    "vision_model",
    "lm_head",
    "embed_tokens",
    ".und_ref.",
    ".ref.",
    "teacher",
)

_UND_LORA_A_RE = re.compile(
    r"(?:^|\.)(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))"
    r"\.lora_A(?:\.(?P<adapter>[^.]+))?\.weight$"
)
_UND_LORA_B_RE = re.compile(
    r"(?:^|\.)(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))"
    r"\.lora_B(?:\.(?P<adapter>[^.]+))?\.weight$"
)
_ANY_LORA_A_RE = re.compile(r"\.lora_A(?:\.(?P<adapter>[^.]+))?\.weight$")
_ANY_LORA_B_RE = re.compile(r"\.lora_B(?:\.(?P<adapter>[^.]+))?\.weight$")

_BOX_DECISION_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?(?:verdict|bbox(?:es)?|box(?:es)?|coord(?:inate)?s?|region)(?:\*\*)?\s*[:\-]",
    re.IGNORECASE,
)
_BBOX_COORD_SPAN_RE = re.compile(
    r"\[\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\]"
)
_ACTION_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?action(?:\*\*)?\s*[:\-]",
    re.IGNORECASE,
)
_ACTION_TYPE_SPAN_RE = re.compile(
    r"<\s*(?:GEN_REPAIR|GEN_INJECT|REPAIR|INJECT|INSPECT|STOP|DONE)\b[^>]*>"
    r"|(?:^|\b)(?:GEN_REPAIR|GEN_INJECT|REPAIR|INJECT|NO_ACTION|PASS|STOP)(?:\b|$)",
    re.IGNORECASE,
)
_SHORT_MCQ_ONLY_RE = re.compile(r"^\s*Answer\s*:\s*[A-D]\s*\.?\s*$", re.IGNORECASE)


@dataclass
class V4RecoveryConfig:
    """Complete hyperparameters for UniFlow-IAD Path-2 recovery SFT."""

    steps: int = 128
    global_batch_size: int = 64
    micro_batch_size: int = 2
    grad_accum: int = 4
    world_size: int = 8

    # Optimizer & LR schedule
    lr_a: float = 2e-6
    lr_b: float = 8e-6
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_steps: int = 16
    min_lr_ratio: float = 0.20

    # Sampling ratios
    ratio_mcq: float = 0.50
    ratio_box: float = 0.25
    ratio_action: float = 0.19
    ratio_logical: float = 0.06

    # Task & auxiliary loss weights
    w_mcq: float = 0.45
    w_box: float = 0.25
    w_action: float = 0.23
    w_logical: float = 0.07
    w_swap: float = 0.20
    swap_beta: float = 1.0
    perm4_swap_weight: float = 0.0
    w_anchor: float = 0.10
    w_base_mcq_kl: float = 0.0
    reset_und_lora_b: bool = False
    anchor_temperature: float = 1.0
    w_kv: float = 0.05
    kv_every: int = 4

    # Per-sample token weighting
    mcq_answer_share: float = 0.35
    mcq_short_answer_weight: float = 2.0
    box_decision_weight: float = 2.5
    action_type_weight: float = 3.0
    img_token_weight: float = 4.0
    img_token_id: int = 151670

    # Checkpointing & reproducibility
    save_every: int = 16
    save_candidates: tuple[int, ...] = (64, 96, 128)
    keep_last_ckpts: int = 3
    seed: int = 42
    adapter_name: str = "und"
    ref_adapter_name: str = "und_ref"
    expected_mot_gen_tensors: int | None = None

    def task_ratios(self) -> dict[str, float]:
        return {
            "mcq": float(self.ratio_mcq),
            "box": float(self.ratio_box),
            "action": float(self.ratio_action),
            "logical": float(self.ratio_logical),
        }

    def task_loss_weights(self) -> dict[str, float]:
        return {
            "mcq": float(self.w_mcq),
            "box": float(self.w_box),
            "action": float(self.w_action),
            "logical": float(self.w_logical),
        }

    def validate(self) -> None:
        if self.global_batch_size != self.world_size * self.micro_batch_size * self.grad_accum:
            raise ValueError(
                f"global_batch_size ({self.global_batch_size}) must equal "
                f"world_size ({self.world_size}) * micro_batch_size ({self.micro_batch_size}) * "
                f"grad_accum ({self.grad_accum}) = {self.world_size * self.micro_batch_size * self.grad_accum}"
            )
        if not (0.0 < self.mcq_answer_share < 1.0):
            raise ValueError(f"mcq_answer_share must be in (0, 1), got {self.mcq_answer_share}")
        if self.w_kv < 0.0 or self.w_anchor < 0.0 or self.w_base_mcq_kl < 0.0 or self.w_swap < 0.0 or self.perm4_swap_weight < 0.0:
            raise ValueError("Auxiliary loss weights must be non-negative.")
        if self.kv_every < 1:
            raise ValueError(f"kv_every must be >= 1, got {self.kv_every}")

    def to_signature(self) -> dict[str, Any]:
        return {
            "steps": int(self.steps),
            "global_batch_size": int(self.global_batch_size),
            "micro_batch_size": int(self.micro_batch_size),
            "grad_accum": int(self.grad_accum),
            "world_size": int(self.world_size),
            "lr_a": float(self.lr_a),
            "lr_b": float(self.lr_b),
            "weight_decay": float(self.weight_decay),
            "grad_clip": float(self.grad_clip),
            "warmup_steps": int(self.warmup_steps),
            "min_lr_ratio": float(self.min_lr_ratio),
            "ratios": self.task_ratios(),
            "task_loss_weights": self.task_loss_weights(),
            "w_swap": float(self.w_swap),
            "swap_beta": float(self.swap_beta),
            "perm4_swap_weight": float(self.perm4_swap_weight),
            "w_anchor": float(self.w_anchor),
            "w_kv": float(self.w_kv),
            "kv_every": int(self.kv_every),
            "mcq_answer_share": float(self.mcq_answer_share),
            "box_decision_weight": float(self.box_decision_weight),
            "action_type_weight": float(self.action_type_weight),
            "img_token_weight": float(self.img_token_weight),
            "seed": int(self.seed),
        }


# ---------------------------------------------------------------------------
# 1. Ironclad `mot_gen` Freeze & Differentiated `und` LoRA-A/B Param Groups
# ---------------------------------------------------------------------------


def classify_v4_param_name(
    name: str,
    adapter_name: str | None = None,
) -> tuple[str, str | None]:
    """Classify parameter into `('mot_gen', 'A'|'B'|'other')`, `('und_lora', 'A'|'B')`, or `('frozen_other', None)`.

    Fixes the `train_uniflow_ddp.py:1150-1161` bug: EVERY parameter matching
    `is_mot_gen_module_name(name)` — including BOTH `lora_A` and `lora_B` — is
    unconditionally classified as `'mot_gen'` and NEVER enters any optimizer group.
    """
    if is_mot_gen_module_name(name) or "uniflow_k2_branch" in name:
        if ".lora_A" in name:
            return "mot_gen", "A"
        if ".lora_B" in name:
            return "mot_gen", "B"
        return "mot_gen", "other"

    if any(bad in name for bad in _FORBIDDEN_TRAINABLE_SUBSTRINGS):
        return "frozen_other", None

    m_a = _UND_LORA_A_RE.search(name)
    if m_a is not None:
        found_adapter = m_a.group("adapter")
        if adapter_name is None or found_adapter is None or found_adapter == adapter_name:
            return "und_lora", "A"
        return "frozen_other", None

    m_b = _UND_LORA_B_RE.search(name)
    if m_b is not None:
        found_adapter = m_b.group("adapter")
        if adapter_name is None or found_adapter is None or found_adapter == adapter_name:
            return "und_lora", "B"
        return "frozen_other", None

    return "frozen_other", None


def freeze_mot_gen_and_enforce_und_only(
    model: nn.Module,
    *,
    adapter_name: str | None = None,
    expected_mot_gen_tensors: int | None = None,
) -> dict[str, Any]:
    """Strictly freeze all `mot_gen` (A & B) and non-`und` params; enable only `und` LoRA-A/B."""
    mot_gen_names: list[str] = []
    mot_gen_a = 0
    mot_gen_b = 0
    mot_gen_active_lora_a = 0
    mot_gen_active_lora_b = 0
    und_a_names: list[str] = []
    und_b_names: list[str] = []
    trainable_params = 0
    total_params = 0

    for name, p in model.named_parameters():
        total_params += p.numel()
        role, sub = classify_v4_param_name(name, adapter_name=adapter_name)
        if role == "mot_gen":
            p.requires_grad_(False)
            mot_gen_names.append(name)
            if sub == "A":
                mot_gen_a += 1
                m_a = _ANY_LORA_A_RE.search(name)
                found_ad = m_a.group("adapter") if m_a is not None else None
                if adapter_name is None or found_ad is None or found_ad == adapter_name:
                    mot_gen_active_lora_a += 1
            elif sub == "B":
                mot_gen_b += 1
                m_b = _ANY_LORA_B_RE.search(name)
                found_ad = m_b.group("adapter") if m_b is not None else None
                if adapter_name is None or found_ad is None or found_ad == adapter_name:
                    mot_gen_active_lora_b += 1
        elif role == "und_lora":
            p.requires_grad_(True)
            trainable_params += p.numel()
            if sub == "A":
                und_a_names.append(name)
            else:
                und_b_names.append(name)
        else:
            p.requires_grad_(False)

    mot_gen_active_lora_total = mot_gen_active_lora_a + mot_gen_active_lora_b
    if expected_mot_gen_tensors is not None and mot_gen_active_lora_total != int(expected_mot_gen_tensors):
        raise RuntimeError(
            f"Expected {expected_mot_gen_tensors} frozen active-adapter mot_gen LoRA tensors, "
            f"found {mot_gen_active_lora_total} (active A={mot_gen_active_lora_a}, active B={mot_gen_active_lora_b}; "
            f"total frozen mot_gen tensors incl. ref/base={len(mot_gen_names)})."
        )
    if not und_a_names and not und_b_names:
        raise RuntimeError(
            f"No trainable `und` LoRA-A/B parameters found (adapter_name={adapter_name!r})."
        )

    return {
        "mot_gen_frozen_tensors": len(mot_gen_names),
        "mot_gen_active_lora_frozen": mot_gen_active_lora_total,
        "mot_gen_active_lora_a_frozen": mot_gen_active_lora_a,
        "mot_gen_active_lora_b_frozen": mot_gen_active_lora_b,
        "mot_gen_a_frozen": mot_gen_a,
        "mot_gen_b_frozen": mot_gen_b,
        "und_a_tensors": len(und_a_names),
        "und_b_tensors": len(und_b_names),
        "trainable_tensors": len(und_a_names) + len(und_b_names),
        "trainable_params": trainable_params,
        "total_params": total_params,
    }


def verify_v4_recovery_freeze_invariants(
    model: nn.Module,
    param_groups: Sequence[Mapping[str, Any]],
    *,
    adapter_name: str | None = None,
) -> dict[str, Any]:
    """Programmatic audit that 0 `mot_gen` tensors are trainable or in optimizer param_groups."""
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    mot_gen_ids: set[int] = set()
    mot_gen_trainable: list[str] = []
    unexpected_trainable: list[str] = []

    for name, p in model.named_parameters():
        role, _ = classify_v4_param_name(name, adapter_name=adapter_name)
        if role == "mot_gen":
            mot_gen_ids.add(id(p))
            if p.requires_grad:
                mot_gen_trainable.append(name)
        elif p.requires_grad and role != "und_lora":
            unexpected_trainable.append(name)

    if mot_gen_trainable:
        raise RuntimeError(
            f"FREEZE VIOLATION: mot_gen params have requires_grad=True ({len(mot_gen_trainable)}): "
            f"{mot_gen_trainable[:8]}"
        )
    if unexpected_trainable:
        raise RuntimeError(
            f"FREEZE VIOLATION: non-und-LoRA params have requires_grad=True ({len(unexpected_trainable)}): "
            f"{unexpected_trainable[:8]}"
        )

    seen_in_opt: set[int] = set()
    group_counts: dict[str, int] = {}
    for g in param_groups:
        gname = str(g.get("name", ""))
        if gname not in ("und_lora_a", "und_lora_b"):
            raise RuntimeError(f"Unexpected optimizer param group {gname!r}; only und_lora_a/und_lora_b allowed.")
        expected_sub = "A" if gname == "und_lora_a" else "B"
        params = list(g.get("params") or [])
        group_counts[gname] = len(params)
        for p in params:
            pid = id(p)
            pname = id_to_name.get(pid, "<unknown>")
            if pid in mot_gen_ids:
                raise RuntimeError(f"FREEZE VIOLATION: mot_gen param leaked into optimizer group {gname!r}: {pname}")
            if not p.requires_grad:
                raise RuntimeError(f"Optimizer group {gname!r} contains frozen param: {pname}")
            if pid in seen_in_opt:
                raise RuntimeError(f"Duplicate param in optimizer groups: {pname}")
            role, sub = classify_v4_param_name(pname, adapter_name=adapter_name)
            if role != "und_lora" or sub != expected_sub:
                raise RuntimeError(
                    f"Param {pname!r} (role={role}, sub={sub}) misplaced in optimizer group {gname!r}."
                )
            seen_in_opt.add(pid)

    return {
        "mot_gen_frozen_tensors": len(mot_gen_ids),
        "mot_gen_in_optimizer": 0,
        "group_counts": group_counts,
        "total_optimizer_tensors": len(seen_in_opt),
    }


def build_v4_recovery_param_groups(
    model: nn.Module,
    *,
    lr_a: float = 2e-6,
    lr_b: float = 8e-6,
    weight_decay: float = 0.01,
    adapter_name: str | None = None,
    expected_mot_gen_tensors: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Freeze all `mot_gen` (A & B) and build the two differentiated `und` AdamW param groups."""
    report = freeze_mot_gen_and_enforce_und_only(
        model,
        adapter_name=adapter_name,
        expected_mot_gen_tensors=expected_mot_gen_tensors,
    )
    und_a: list[nn.Parameter] = []
    und_b: list[nn.Parameter] = []
    seen: set[int] = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        role, sub = classify_v4_param_name(name, adapter_name=adapter_name)
        if role != "und_lora":
            raise RuntimeError(f"Internal error: trainable param {name!r} is not und_lora.")
        seen.add(id(p))
        if sub == "A":
            und_a.append(p)
        elif sub == "B":
            und_b.append(p)

    groups: list[dict[str, Any]] = []
    if und_a:
        groups.append(
            {
                "name": "und_lora_a",
                "params": und_a,
                "lr": float(lr_a),
                "weight_decay": float(weight_decay),
            }
        )
    if und_b:
        groups.append(
            {
                "name": "und_lora_b",
                "params": und_b,
                "lr": float(lr_b),
                "weight_decay": float(weight_decay),
            }
        )
    audit = verify_v4_recovery_freeze_invariants(model, groups, adapter_name=adapter_name)
    report["audit"] = audit
    return groups, report


def snapshot_mot_gen_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Capture a CPU byte-exact snapshot of every `mot_gen` parameter (both A and B)."""
    snap: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        role, _ = classify_v4_param_name(name)
        if role == "mot_gen":
            snap[name] = p.detach().cpu().clone()
    return snap


def compute_mot_gen_fingerprint(model: nn.Module) -> str:
    """Compute a deterministic SHA-256 digest over all `mot_gen` parameter names, shapes, and raw bytes."""
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        role, _ = classify_v4_param_name(name)
        if role != "mot_gen":
            continue
        t = p.detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def assert_mot_gen_bitwise_unchanged(
    model: nn.Module,
    snapshot: Mapping[str, torch.Tensor],
) -> dict[str, float]:
    """Assert every `mot_gen` tensor is bit-identical (`max_abs_diff == 0.0`) to its initial snapshot."""
    cur_map = dict(model.named_parameters())
    max_diff = 0.0
    checked = 0
    for name, ref in snapshot.items():
        if name not in cur_map:
            raise RuntimeError(f"Missing mot_gen parameter {name!r} during integrity check.")
        cur = cur_map[name].detach().cpu()
        if not torch.equal(cur, ref):
            diff = float((cur.float() - ref.float()).abs().max().item()) if cur.numel() > 0 else 0.0
            raise RuntimeError(
                f"mot_gen parameter drifted! name={name!r}, max_abs_diff={diff:.3e}"
            )
        checked += 1
    return {"checked_tensors": float(checked), "max_abs_diff": 0.0}


def disable_lora_dropout(model: nn.Module) -> int:
    """Zero out all LoRA dropout modules so forward passes are strictly deterministic."""
    n = 0
    for mod in model.modules():
        drop = getattr(mod, "lora_dropout", None)
        if isinstance(drop, nn.ModuleDict):
            for k in list(drop.keys()):
                if isinstance(drop[k], nn.Dropout) and drop[k].p != 0.0:
                    drop[k].p = 0.0
                    n += 1
        elif isinstance(drop, nn.Dropout) and drop.p != 0.0:
            drop.p = 0.0
            n += 1
    return n


def attach_v4_recovery_adapters(
    language_backbone: nn.Module,
    init_adapter_dir: str | Path,
    *,
    need_ref_adapter: bool = True,
    adapter_name: str = "und",
    ref_adapter_name: str = "und_ref",
    expected_mot_gen_tensors: int | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load complete `armB s300` PEFT adapter (+ optional frozen `s300` teacher adapter) with ironclad freeze."""
    from peft import PeftModel

    init_dir = Path(init_adapter_dir)
    if not (init_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {init_dir}")

    for p in language_backbone.parameters():
        p.requires_grad_(False)

    peft_model = PeftModel.from_pretrained(
        language_backbone,
        str(init_dir),
        adapter_name=adapter_name,
        is_trainable=True,
    )
    if need_ref_adapter:
        peft_model.load_adapter(str(init_dir), adapter_name=ref_adapter_name, is_trainable=False)

    peft_model.set_adapter(adapter_name)
    n_drop = disable_lora_dropout(peft_model)
    report = freeze_mot_gen_and_enforce_und_only(
        peft_model,
        adapter_name=adapter_name,
        expected_mot_gen_tensors=expected_mot_gen_tensors,
    )
    report["lora_dropout_zeroed"] = n_drop
    report["has_ref_adapter"] = bool(need_ref_adapter)
    return peft_model, report


@contextlib.contextmanager
def use_frozen_s300_teacher(
    peft_model: nn.Module,
    *,
    ref_adapter_name: str = "und_ref",
    active_adapter_name: str = "und",
) -> Iterator[None]:
    """Temporarily switch PEFT model to frozen `s300` teacher adapter and restore `und`-only freeze on exit.

    Guards against PEFT's `set_adapter()` side-effect that flips `requires_grad=True`
    on ALL parameters of the restored adapter (which would otherwise unfreeze `mot_gen`!).
    """
    peft_model.set_adapter(ref_adapter_name)
    for p in peft_model.parameters():
        p.requires_grad_(False)
    try:
        yield
    finally:
        peft_model.set_adapter(active_adapter_name)
        freeze_mot_gen_and_enforce_und_only(peft_model, adapter_name=active_adapter_name)


# ---------------------------------------------------------------------------
# 2. Task Bucketing & Group/Swap-Pair-Preserving Deterministic Batch Scheduler
# ---------------------------------------------------------------------------


def normalize_task_bucket(rec: Mapping[str, Any]) -> str:
    """Map heterogeneous IAD record schemas to one of `{'mcq', 'box', 'action', 'logical'}`."""
    explicit = str(rec.get("task_bucket") or rec.get("task_family") or "").strip().lower()
    if explicit in TASK_BUCKETS:
        return explicit

    raw_type = " ".join(
        str(rec.get(k) or "")
        for k in ("task_type", "replay_task", "subtask", "category_type", "source_task")
    ).lower()

    if "logical" in raw_type or "logic" in raw_type:
        return "logical"
    if any(tok in raw_type for tok in ("action", "interact", "gen_repair", "gen_inject", "tool", "multi_turn")):
        return "action"
    if any(tok in raw_type for tok in ("box", "bbox", "ground", "loc", "verdict", "normal_refusal")):
        return "box"
    if any(tok in raw_type for tok in ("mcq", "choice", "defect_cls", "defect_desc", "anomaly_det", "analysis")):
        return "mcq"

    if rec.get("mcq_answer") is not None or rec.get("swap_pair_id") is not None:
        return "mcq"

    # Fallback inspection of assistant text
    text = _extract_assistant_text(rec)
    if _ACTION_TAG_DETECT_RE.search(text) or "<img>" in text or _ACTION_LINE_RE.search(text):
        return "action"
    if _BOX_DECISION_LINE_RE.search(text):
        return "box"
    if "Answer:" in text:
        return "mcq"
    return "box"


def _extract_assistant_text(rec: Mapping[str, Any]) -> str:
    turns = rec.get("turns")
    if isinstance(turns, list) and turns:
        parts = [str(t.get("content", "")) for t in turns if str(t.get("role", "")).lower() == "assistant"]
        if parts:
            return "\n".join(parts)
    return str(rec.get("assistant_target") or "")


def is_mcq_record(rec: Mapping[str, Any]) -> bool:
    return normalize_task_bucket(rec) == "mcq" or (rec.get("mcq_answer") is not None)


def is_anchor_eligible_record(rec: Mapping[str, Any]) -> bool:
    """`L_anchor` is ONLY allowed on non-MCQ localization/interaction/logical samples."""
    if is_mcq_record(rec):
        return False
    if rec.get("anchor_eligible") is False:
        return False
    return True


def _get_group_id(rec: Mapping[str, Any]) -> str | None:
    gid = rec.get("group_id")
    if gid is None:
        gid = rec.get("replay_group_id")
    if gid is None or str(gid).strip() == "":
        return None
    return str(gid)


def _get_swap_pair_id(rec: Mapping[str, Any]) -> str | None:
    spid = rec.get("swap_pair_id")
    if spid is None or str(spid).strip() == "":
        return None
    return str(spid)


def _get_swap_order(rec: Mapping[str, Any]) -> str | None:
    raw = rec.get("swap_order") or rec.get("pair_order") or rec.get("order") or rec.get("pair_side")
    if raw is not None:
        val = str(raw).strip().upper()
        if val in ("AB", "BA", "ORIG", "ORIGINAL", "SWAPPED", "SWAP"):
            if val in ("AB", "ORIG", "ORIGINAL"):
                return "AB"
            return "BA"
    rid = str(rec.get("id") or "").upper()
    if rid.endswith("_AB") or "_AB_" in rid:
        return "AB"
    if rid.endswith("_BA") or "_BA_" in rid:
        return "BA"
    return None


@dataclass(frozen=True)
class AtomicUnit:
    """An indivisible scheduling unit (single sample, 2-sample swap pair, or 4-image group)."""

    unit_id: str
    bucket: str
    kind: str  # "single" | "swap_pair" | "group"
    indices: tuple[int, ...]
    group_ids: tuple[str, ...] = ()
    swap_pair_ids: tuple[str, ...] = ()

    @property
    def size(self) -> int:
        return len(self.indices)


@dataclass
class StepPlan:
    """Deterministic global-to-local micro-batch assignment for one optimizer step."""

    step: int
    world_size: int
    micro_batch_size: int
    grad_accum: int
    rank_micro_batches: list[list[list[int]]]  # [rank][accum_idx] -> list[record_idx]
    global_indices: list[int]
    bucket_counts: dict[str, int]
    swap_pair_count: int
    anchor_eligible_count: int

    def for_rank(self, rank: int) -> list[list[int]]:
        return self.rank_micro_batches[int(rank)]


def _compute_hamilton_quotas(total: int, ratios: Mapping[str, float]) -> dict[str, int]:
    """Allocate integer counts summing exactly to `total` via largest-remainder method."""
    active = {k: max(0.0, float(v)) for k, v in ratios.items()}
    s = sum(active.values())
    if s <= 0.0:
        raise ValueError("Task ratios must sum to a positive value.")
    exact = {k: total * (v / s) for k, v in active.items()}
    floors = {k: int(math.floor(x)) for k, x in exact.items()}
    rem = total - sum(floors.values())
    order = sorted(active.keys(), key=lambda k: (exact[k] - floors[k], active[k], k), reverse=True)
    for k in order[:rem]:
        floors[k] += 1
    return floors


def build_atomic_units(records: Sequence[Mapping[str, Any]]) -> dict[str, list[AtomicUnit]]:
    """Partition dataset records into indivisible atomic units preserving `group_id` & `swap_pair_id`."""
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    by_group: dict[str, list[int]] = defaultdict(list)
    by_swap: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        gid = _get_group_id(rec)
        if gid is not None:
            by_group[gid].append(idx)
        spid = _get_swap_pair_id(rec)
        if spid is not None:
            by_swap[spid].append(idx)

    for spid, idxs in by_swap.items():
        if len(idxs) != 2:
            raise ValueError(f"swap_pair_id={spid!r} must have exactly 2 records, found {len(idxs)}.")
        union(idxs[0], idxs[1])

    for gid, idxs in by_group.items():
        first = idxs[0]
        for other in idxs[1:]:
            union(first, other)

    components: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        components[find(idx)].append(idx)

    buckets: dict[str, list[AtomicUnit]] = {b: [] for b in TASK_BUCKETS}
    for root in sorted(components.keys()):
        comp = components[root]
        comp_buckets = {normalize_task_bucket(records[i]) for i in comp}
        if len(comp_buckets) != 1:
            raise ValueError(
                f"Atomic unit containing indices {comp} spans multiple task buckets: {sorted(comp_buckets)}"
            )
        bucket = next(iter(comp_buckets))
        gids = tuple(sorted({g for i in comp if (g := _get_group_id(records[i])) is not None}))
        spids = tuple(sorted({s for i in comp if (s := _get_swap_pair_id(records[i])) is not None}))

        # Order swap pairs adjacently with AB before BA so downstream packing keeps pairs together.
        ordered_indices: list[int] = []
        used: set[int] = set()
        for spid in spids:
            pair = [i for i in comp if _get_swap_pair_id(records[i]) == spid]
            pair.sort(key=lambda i: (0 if _get_swap_order(records[i]) == "AB" else 1, i))
            for i in pair:
                if i not in used:
                    ordered_indices.append(i)
                    used.add(i)
        for i in sorted(comp):
            if i not in used:
                ordered_indices.append(i)
                used.add(i)

        if len(spids) == 1 and len(ordered_indices) == 2:
            kind = "swap_pair"
            uid = f"swap:{spids[0]}"
        elif gids:
            kind = "group"
            uid = f"group:{gids[0]}"
        elif spids:
            kind = "swap_pair"
            uid = f"swap:{spids[0]}"
        else:
            kind = "single"
            uid = f"single:{ordered_indices[0]}"

        buckets[bucket].append(
            AtomicUnit(
                unit_id=uid,
                bucket=bucket,
                kind=kind,
                indices=tuple(ordered_indices),
                group_ids=gids,
                swap_pair_ids=spids,
            )
        )

    for b in buckets:
        buckets[b].sort(key=lambda u: u.unit_id)
    return buckets


class V4RecoveryBatchScheduler:
    """Deterministic, fully-serializable scheduler preserving groups & A/B swap pairs.

    Guarantees:
      - Every `group_id` (4-image shared option group) and every `swap_pair_id`
        (same-image A/B dual-order pair) is NEVER split across optimizer steps.
      - Every `swap_pair_id` is packed into the SAME micro-batch whenever
        `micro_batch_size >= 2` (or adjacent accum slots on the same rank when
        `micro_batch_size == 1` and `grad_accum >= 2`).
      - Full cursor + RNG state round-trips losslessly through `state_dict()` /
        `load_state_dict()`, yielding bit-identical step plans across preemption.
    """

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        global_batch_size: int = 64,
        world_size: int = 8,
        micro_batch_size: int = 2,
        grad_accum: int = 4,
        ratios: Mapping[str, float] | None = None,
        seed: int = 42,
    ) -> None:
        if global_batch_size != world_size * micro_batch_size * grad_accum:
            raise ValueError(
                f"global_batch_size ({global_batch_size}) != world_size*micro_batch_size*grad_accum "
                f"({world_size * micro_batch_size * grad_accum})"
            )
        self.records = list(records)
        self.global_batch_size = int(global_batch_size)
        self.world_size = int(world_size)
        self.micro_batch_size = int(micro_batch_size)
        self.grad_accum = int(grad_accum)
        self.ratios = dict(DEFAULT_TASK_RATIOS if ratios is None else ratios)
        self.seed = int(seed)

        self.units_by_bucket = build_atomic_units(self.records)
        self.active_buckets = [b for b in TASK_BUCKETS if self.ratios.get(b, 0.0) > 0.0 and self.units_by_bucket[b]]
        if not self.active_buckets:
            raise ValueError("No records available for any positively-weighted task bucket.")
        missing = [b for b in TASK_BUCKETS if self.ratios.get(b, 0.0) > 0.0 and not self.units_by_bucket[b]]
        if missing:
            raise ValueError(f"Task buckets have positive ratio but 0 records: {missing}")

        self.target_counts = _compute_hamilton_quotas(
            self.global_batch_size,
            {b: self.ratios[b] for b in self.active_buckets},
        )

        self._rng = random.Random(self.seed)
        self._step_index = 0
        self._bucket_state: dict[str, dict[str, Any]] = {}
        for b in self.active_buckets:
            self._bucket_state[b] = self._init_bucket_state(b, epoch=0)

    def _init_bucket_state(self, bucket: str, epoch: int) -> dict[str, Any]:
        n_units = len(self.units_by_bucket[bucket])
        order = list(range(n_units))
        self._rng.shuffle(order)
        return {
            "epoch": int(epoch),
            "order": order,
            "cursor": 0,
            "skipped": [],
        }

    def _advance_epoch(self, bucket: str) -> None:
        st = self._bucket_state[bucket]
        prev_skipped = list(st["skipped"])
        new_st = self._init_bucket_state(bucket, epoch=int(st["epoch"]) + 1)
        new_st["skipped"] = prev_skipped
        self._bucket_state[bucket] = new_st

    def _pop_fitting_unit(self, bucket: str, max_size: int) -> AtomicUnit | None:
        """Deterministically draw the next available unit with `unit.size <= max_size`."""
        units = self.units_by_bucket[bucket]
        st = self._bucket_state[bucket]

        # 1. Prioritize previously skipped units (ensures zero starvation & 100% coverage)
        for pos, uidx in enumerate(st["skipped"]):
            if units[uidx].size <= max_size:
                st["skipped"].pop(pos)
                return units[uidx]

        # 2. Scan forward in current epoch order (wrapping at most once)
        for _attempt in range(2):
            order = st["order"]
            while st["cursor"] < len(order):
                uidx = order[st["cursor"]]
                st["cursor"] += 1
                u = units[uidx]
                if u.size <= max_size:
                    return u
                st["skipped"].append(uidx)
            self._advance_epoch(bucket)
            st = self._bucket_state[bucket]
        return None

    def _draw_bucket_units(self, bucket: str, quota: int) -> list[AtomicUnit]:
        chosen: list[AtomicUnit] = []
        remaining = int(quota)
        while remaining > 0:
            u = self._pop_fitting_unit(bucket, max_size=remaining)
            if u is None:
                break
            chosen.append(u)
            remaining -= u.size
        return chosen

    def _pack_units_into_micro_batches(self, units: list[AtomicUnit]) -> list[list[list[int]]]:
        """Pack chosen units into `[world_size][grad_accum]` slots of exact size `micro_batch_size`.

        Priority:
          1. Swap pairs (`size == 2`, or paired sub-blocks inside compound units): packed
             into the SAME `(rank, accum_idx)` micro-batch whenever `micro_batch_size >= 2`.
          2. Larger groups (`group_id`): kept together on the same rank/step when possible,
             never split across optimizer steps.
          3. Single samples: fill remaining capacity in deterministic shuffled order.
        """
        W, G, M = self.world_size, self.grad_accum, self.micro_batch_size
        bins: list[list[list[int]]] = [[[] for _ in range(G)] for _ in range(W)]
        # Round-robin slot list: `(accum_idx, rank)` spreads work evenly across ranks first
        slots: list[tuple[int, int]] = [(r, a) for a in range(G) for r in range(W)]

        def place_chunk_in_single_bin(chunk: Sequence[int], start_offset: int) -> bool:
            k = len(chunk)
            for off in range(len(slots)):
                r, a = slots[(start_offset + off) % len(slots)]
                if len(bins[r][a]) + k <= M:
                    bins[r][a].extend(chunk)
                    return True
            return False

        # Partition units into swap-pair chunks (size 2), group blocks, and singles.
        swap_chunks: list[list[int]] = []
        group_chunks: list[list[int]] = []
        singles: list[int] = []

        for u in units:
            if u.kind == "swap_pair":
                # Compound swap units are already ordered in adjacent [AB, BA] pairs.
                idxs = list(u.indices)
                while len(idxs) >= 2:
                    swap_chunks.append(idxs[:2])
                    idxs = idxs[2:]
                singles.extend(idxs)
            elif u.kind == "group":
                # If a group also contains swap pairs, keep those pairs atomic too.
                if u.swap_pair_ids:
                    used: set[int] = set()
                    for spid in u.swap_pair_ids:
                        pair = [i for i in u.indices if _get_swap_pair_id(self.records[i]) == spid]
                        if len(pair) == 2:
                            swap_chunks.append(pair)
                            used.update(pair)
                    rem = [i for i in u.indices if i not in used]
                    if rem:
                        group_chunks.append(rem)
                else:
                    group_chunks.append(list(u.indices))
            else:
                singles.extend(u.indices)

        self._rng.shuffle(swap_chunks)
        self._rng.shuffle(group_chunks)
        self._rng.shuffle(singles)

        cursor_slot = 0
        # 1. Place swap pairs
        for pair in swap_chunks:
            if M >= 2:
                placed = place_chunk_in_single_bin(pair, cursor_slot)
                if not placed:
                    raise RuntimeError(
                        f"Cannot pack swap_pair of size 2 into micro_batch_size={M} bins without splitting."
                    )
                cursor_slot = (cursor_slot + 1) % len(slots)
            else:
                # micro_batch_size == 1: place both elements on the SAME rank across adjacent accum slots if possible.
                placed_same_rank = False
                for r_off in range(W):
                    r = (cursor_slot + r_off) % W
                    free_a = [a for a in range(G) if len(bins[r][a]) == 0]
                    if len(free_a) >= 2:
                        bins[r][free_a[0]].append(pair[0])
                        bins[r][free_a[1]].append(pair[1])
                        placed_same_rank = True
                        cursor_slot = (r + 1) % W
                        break
                if not placed_same_rank:
                    for item in pair:
                        if not place_chunk_in_single_bin([item], cursor_slot):
                            raise RuntimeError("Insufficient bin capacity while placing swap pair.")
                        cursor_slot = (cursor_slot + 1) % len(slots)

        # 2. Place multi-sample groups (whole bin if fits, else contiguous slots on same rank/step)
        for grp in group_chunks:
            if len(grp) <= M and place_chunk_in_single_bin(grp, cursor_slot):
                cursor_slot = (cursor_slot + 1) % len(slots)
                continue
            # Try placing entire group on one rank across its accum slots
            placed_one_rank = False
            for r_off in range(W):
                r = (cursor_slot + r_off) % W
                cap = sum(M - len(bins[r][a]) for a in range(G))
                if cap >= len(grp):
                    rem = list(grp)
                    for a in range(G):
                        space = M - len(bins[r][a])
                        if space > 0 and rem:
                            bins[r][a].extend(rem[:space])
                            rem = rem[space:]
                    placed_one_rank = True
                    cursor_slot = (r + 1) % W
                    break
            if not placed_one_rank:
                for item in grp:
                    if not place_chunk_in_single_bin([item], cursor_slot):
                        raise RuntimeError("Insufficient bin capacity while placing group.")
                    cursor_slot = (cursor_slot + 1) % len(slots)

        # 3. Fill remaining capacity with singles
        for item in singles:
            if not place_chunk_in_single_bin([item], cursor_slot):
                raise RuntimeError("Insufficient bin capacity while placing single sample.")
            cursor_slot = (cursor_slot + 1) % len(slots)

        # Verify exact capacity fill
        for r in range(W):
            for a in range(G):
                if len(bins[r][a]) != M:
                    raise RuntimeError(
                        f"Bin ({r}, {a}) filled with {len(bins[r][a])} != micro_batch_size={M}."
                    )
        return bins

    def next_step_plan(self) -> StepPlan:
        """Advance scheduler by 1 optimizer step and return its exact `StepPlan`."""
        self._step_index += 1
        chosen_units: list[AtomicUnit] = []
        drawn_total = 0

        for b in self.active_buckets:
            quota = self.target_counts[b]
            b_units = self._draw_bucket_units(b, quota)
            chosen_units.extend(b_units)
            drawn_total += sum(u.size for u in b_units)

        # If indivisible unit sizes left a small remainder (< min unit size in a bucket),
        # fill from any active bucket that has a fitting unit (never splitting any unit).
        deficit = self.global_batch_size - drawn_total
        while deficit > 0:
            filled_any = False
            for b in self.active_buckets:
                u = self._pop_fitting_unit(b, max_size=deficit)
                if u is not None:
                    chosen_units.append(u)
                    deficit -= u.size
                    filled_any = True
                    if deficit == 0:
                        break
            if not filled_any:
                raise RuntimeError(
                    f"Cannot assemble exact global_batch_size={self.global_batch_size} without splitting "
                    f"atomic units (remaining deficit={deficit}). Add single/pair units or adjust batch size."
                )

        rank_mbs = self._pack_units_into_micro_batches(chosen_units)
        global_indices = [idx for r_mbs in rank_mbs for mb in r_mbs for idx in mb]

        bucket_counts = {b: 0 for b in TASK_BUCKETS}
        swap_pairs_seen: set[str] = set()
        anchor_cnt = 0
        for idx in global_indices:
            rec = self.records[idx]
            bucket_counts[normalize_task_bucket(rec)] += 1
            spid = _get_swap_pair_id(rec)
            if spid is not None:
                swap_pairs_seen.add(spid)
            if is_anchor_eligible_record(rec):
                anchor_cnt += 1

        return StepPlan(
            step=self._step_index,
            world_size=self.world_size,
            micro_batch_size=self.micro_batch_size,
            grad_accum=self.grad_accum,
            rank_micro_batches=rank_mbs,
            global_indices=global_indices,
            bucket_counts=bucket_counts,
            swap_pair_count=len(swap_pairs_seen),
            anchor_eligible_count=anchor_cnt,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "step_index": int(self._step_index),
            "seed": int(self.seed),
            "global_batch_size": int(self.global_batch_size),
            "world_size": int(self.world_size),
            "micro_batch_size": int(self.micro_batch_size),
            "grad_accum": int(self.grad_accum),
            "ratios": dict(self.ratios),
            "rng_state": self._rng.getstate(),
            "bucket_state": {
                b: {
                    "epoch": int(st["epoch"]),
                    "order": list(st["order"]),
                    "cursor": int(st["cursor"]),
                    "skipped": list(st["skipped"]),
                }
                for b, st in self._bucket_state.items()
            },
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if (
            int(state["global_batch_size"]) != self.global_batch_size
            or int(state["world_size"]) != self.world_size
            or int(state["micro_batch_size"]) != self.micro_batch_size
            or int(state["grad_accum"]) != self.grad_accum
        ):
            raise ValueError("Batch scheduler geometry mismatch while restoring checkpoint.")
        self._step_index = int(state["step_index"])
        self._rng.setstate(state["rng_state"])
        saved_bs = state["bucket_state"]
        if set(saved_bs.keys()) != set(self._bucket_state.keys()):
            raise ValueError("Task bucket set mismatch while restoring scheduler state.")
        for b, st in saved_bs.items():
            self._bucket_state[b] = {
                "epoch": int(st["epoch"]),
                "order": list(st["order"]),
                "cursor": int(st["cursor"]),
                "skipped": list(st["skipped"]),
            }


# ---------------------------------------------------------------------------
# 3. True Batched Per-Sample Token Weighting, L_swap, L_anchor & L_KV
# ---------------------------------------------------------------------------


def resolve_choice_token_ids(tokenizer: Any, choices: Sequence[str] = ("A", "B", "C", "D")) -> dict[str, int]:
    """Resolve single decision-letter token IDs as tokenized right after `'Answer:'`."""
    prefix = _tokenize_no_special(tokenizer, "Answer:")
    out: dict[str, int] = {}
    for ch in choices:
        pat = _tokenize_no_special(tokenizer, f"Answer: {ch}")
        if len(pat) == len(prefix) + 1 and pat[:-1] == prefix:
            out[ch] = int(pat[-1])
        else:
            # Fallback to standalone token if tokenizer doesn't merge leading space
            solo = _tokenize_no_special(tokenizer, f" {ch}") or _tokenize_no_special(tokenizer, ch)
            if not solo:
                raise ValueError(f"Cannot resolve token id for choice {ch!r}")
            out[ch] = int(solo[-1])
    return out


def find_mcq_answer_label_position(
    label_row: torch.Tensor,
    tokenizer: Any,
    answer: str,
    *,
    ignore_index: int = -100,
) -> int:
    """Locate the 0-based index `pos` in `label_row` holding the first decision letter token.

    Since causal LM predicts `labels[pos]` from `logits[pos - 1]`, `pos` is always >= 1
    and `label_row[pos] != ignore_index`.
    """
    ans = str(answer).strip().upper()
    if ans not in ("A", "B", "C", "D"):
        raise ValueError(f"Invalid MCQ answer {answer!r}; expected one of A/B/C/D.")

    prefix = _tokenize_no_special(tokenizer, "Answer:")
    pattern = _tokenize_no_special(tokenizer, f"Answer: {ans}")
    shifted = label_row[1:]
    if len(pattern) == len(prefix) + 1 and pattern[:-1] == prefix and shifted.numel() >= len(pattern):
        windows = shifted.unfold(0, len(pattern), 1)
        target = label_row.new_tensor(pattern)
        matches = (windows == target).all(dim=-1).nonzero(as_tuple=False).flatten()
        if matches.numel() >= 1:
            # First occurrence of `Answer: <X>` (the primary decision position)
            return int(matches[0].item()) + len(pattern)

    # Fallback: match pattern without space or decode token pieces
    alt_pat = _tokenize_no_special(tokenizer, f"Answer:{ans}")
    if alt_pat and shifted.numel() >= len(alt_pat):
        windows = shifted.unfold(0, len(alt_pat), 1)
        matches = (windows == label_row.new_tensor(alt_pat)).all(dim=-1).nonzero(as_tuple=False).flatten()
        if matches.numel() >= 1:
            return int(matches[0].item()) + len(alt_pat)

    # Final fallback: decode supervised span and find `Answer: <X>`
    row_list = label_row.detach().cpu().tolist()
    ign = int(ignore_index)
    pieces: list[str] = []
    positions: list[int] = []
    for pos in range(1, len(row_list)):
        tid = int(row_list[pos])
        if tid == ign:
            continue
        pieces.append(_decode_single_token_piece(tokenizer, tid))
        positions.append(pos)
    full_text = "".join(pieces)
    m = re.search(rf"Answer\s*:\s*({re.escape(ans)})\b", full_text)
    if m is not None:
        target_char = m.start(1)
        cur = 0
        for p_str, pos in zip(pieces, positions):
            nxt = cur + len(p_str)
            if cur <= target_char < nxt:
                return pos
            cur = nxt

    raise ValueError(f"Could not locate gold MCQ decision token 'Answer: {ans}' in supervised labels.")


def _is_short_mcq_sample(
    rec: Mapping[str, Any],
    n_valid_shifted: int,
    decoded_supervised_text: str | None = None,
) -> bool:
    if rec.get("has_explanation") is True:
        return False
    if rec.get("has_explanation") is False or rec.get("short_answer_only") is True:
        return True
    if decoded_supervised_text is not None:
        stripped_dec = _THINK_SPAN_RE.sub("", decoded_supervised_text).strip()
        if _SHORT_MCQ_ONLY_RE.match(stripped_dec):
            return True
    raw_txt = _THINK_SPAN_RE.sub("", _extract_assistant_text(rec)).strip()
    if raw_txt and _SHORT_MCQ_ONLY_RE.match(raw_txt):
        return True
    return n_valid_shifted <= 4


def _decode_row_supervised_spans(
    row_ids: Sequence[int],
    tokenizer: Any,
    ignore_index: int,
    piece_cache: dict[int, str],
) -> list[tuple[int, list[int], list[str], list[tuple[int, int]], str]]:
    """Decode contiguous non-`ignore_index` spans in `row_ids` (skipping index 0 which is never shifted)."""
    spans = []
    seq_len = len(row_ids)
    t = 1
    while t < seq_len:
        if row_ids[t] == ignore_index:
            t += 1
            continue
        s = t
        while t < seq_len and row_ids[t] != ignore_index:
            t += 1
        span_ids = [int(x) for x in row_ids[s:t]]
        pieces: list[str] = []
        char_spans: list[tuple[int, int]] = []
        cur = 0
        for tid in span_ids:
            p_str = piece_cache.get(tid)
            if p_str is None:
                p_str = _decode_single_token_piece(tokenizer, tid)
                piece_cache[tid] = p_str
            pieces.append(p_str)
            char_spans.append((cur, cur + len(p_str)))
            cur += len(p_str)
        spans.append((s, span_ids, pieces, char_spans, "".join(pieces)))
    return spans


def _mark_char_ranges(
    weights_row: torch.Tensor,
    start_idx: int,
    pieces: Sequence[str],
    char_spans: Sequence[tuple[int, int]],
    target_ranges: Sequence[tuple[int, int]],
    weight_value: float,
) -> None:
    if not target_ranges:
        return
    for k, (p_str, (t0, t1)) in enumerate(zip(pieces, char_spans)):
        l_nl = len(p_str) - len(p_str.lstrip("\r\n"))
        r_nl = len(p_str) - len(p_str.rstrip("\r\n"))
        nt0 = t0 + l_nl
        nt1 = t1 - r_nl
        if nt0 < nt1 and any(max(nt0, ds) < min(nt1, de) for ds, de in target_ranges):
            pos = start_idx + k
            if float(weights_row[pos].item()) < weight_value:
                weights_row[pos] = float(weight_value)


def build_v4_batch_token_weights(
    labels: torch.Tensor,
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    mcq_answer_share: float = 0.35,
    mcq_short_answer_weight: float = 2.0,
    box_decision_weight: float = 2.5,
    action_type_weight: float = 3.0,
    img_token_weight: float = 4.0,
    img_token_id: int = 151670,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, list[int | None]]:
    """Build true batched (`B >= 1`) per-sample token weights across MCQ / Box / Action / Logical.

    Rules:
      - MCQ with explanation: the answer-letter token receives exact `mcq_answer_share` (default 35%)
        of that sample's CE weight sum; all other valid tokens share `1 - mcq_answer_share` (65%).
      - Pure `Answer: X` MCQ: answer-letter token gets `mcq_short_answer_weight` (default 2.0) and
        per-sample normalization prevents dilution by longer samples.
      - Box: coordinate spans & `Verdict:` / `BBox:` decision lines get `box_decision_weight` (2.5).
      - Action: `Action:` / `<GEN_REPAIR>` / `<GEN_INJECT>` tokens get `action_type_weight` (3.0),
        and native `<img>` tokens get `img_token_weight` (4.0).
      - Logical: baseline 1.0 (plus `<img>` -> 4.0 and `Verdict:`/`BBox:` -> 2.5 if present).
    """
    if labels.ndim != 2:
        raise ValueError(f"Expected 2D labels [B, L], got shape {tuple(labels.shape)}")
    bsz, _ = labels.shape
    if len(records) != bsz:
        raise ValueError(f"len(records)={len(records)} != batch_size={bsz}")
    if not (0.0 < float(mcq_answer_share) < 1.0):
        raise ValueError(f"mcq_answer_share must be in (0, 1), got {mcq_answer_share}")

    ign = int(ignore_index)
    valid = labels != ign
    weights = torch.where(
        valid,
        torch.ones_like(labels, dtype=torch.float32),
        torch.zeros_like(labels, dtype=torch.float32),
    )
    # Position 0 is never predicted in shifted causal LM
    weights[:, 0] = 0.0

    piece_cache: dict[int, str] = {}
    lbl_cpu = labels.detach().cpu().tolist()
    answer_positions: list[int | None] = [None] * bsz

    for b in range(bsz):
        rec = records[b]
        bucket = normalize_task_bucket(rec)
        shifted_valid_mask = labels[b, 1:] != ign
        n_valid = int(shifted_valid_mask.sum().item())
        if n_valid == 0:
            raise ValueError(f"Sample index {b} (id={rec.get('id')!r}) has 0 supervised tokens.")

        row_ids = lbl_cpu[b]

        if bucket == "mcq" and rec.get("mcq_answer") is not None:
            ans = str(rec["mcq_answer"]).strip().upper()
            ans_pos = find_mcq_answer_label_position(labels[b], tokenizer, ans, ignore_index=ign)
            answer_positions[b] = ans_pos

            spans = _decode_row_supervised_spans(row_ids, tokenizer, ign, piece_cache)
            full_dec = "\n".join(s[4] for s in spans)
            if _is_short_mcq_sample(rec, n_valid, decoded_supervised_text=full_dec):
                weights[b, ans_pos] = float(mcq_short_answer_weight)
            else:
                n_other = n_valid - 1
                if n_other > 0:
                    share = float(mcq_answer_share)
                    weights[b, ans_pos] = float(n_other) * share / (1.0 - share)
                else:
                    weights[b, ans_pos] = float(mcq_short_answer_weight)
            continue

        # Non-MCQ (or MCQ without explicit mcq_answer): decode spans for Box / Action / Logical weighting
        spans = _decode_row_supervised_spans(row_ids, tokenizer, ign, piece_cache)
        for s_idx, span_ids, pieces, char_spans, full_text in spans:
            think_spans = [(m.start(), m.end()) for m in _THINK_SPAN_RE.finditer(full_text)]

            def _in_think(c0: int, c1: int) -> bool:
                return any(ts <= c0 and c1 <= te for ts, te in think_spans)

            box_ranges: list[tuple[int, int]] = []
            action_ranges: list[tuple[int, int]] = []

            pos = 0
            for line in full_text.splitlines(keepends=True):
                l0, l1 = pos, pos + len(line)
                pos = l1
                if not line.strip():
                    continue
                c0 = l0 + (len(line) - len(line.lstrip()))
                c1 = l1 - (len(line) - len(line.rstrip()))
                if _in_think(c0, c1):
                    continue
                if bucket in ("box", "logical") and _BOX_DECISION_LINE_RE.match(line):
                    box_ranges.append((c0, c1))
                if bucket == "action":
                    if _ACTION_LINE_RE.match(line) or _ACTION_TAG_DETECT_RE.search(line):
                        action_ranges.append((c0, c1))
                    elif _BOX_DECISION_LINE_RE.match(line):
                        box_ranges.append((c0, c1))

            if bucket in ("box", "logical"):
                for m in _BBOX_COORD_SPAN_RE.finditer(full_text):
                    if not _in_think(m.start(), m.end()):
                        box_ranges.append((m.start(), m.end()))

            if bucket == "action":
                for m in _ACTION_TYPE_SPAN_RE.finditer(full_text):
                    if not _in_think(m.start(), m.end()):
                        action_ranges.append((m.start(), m.end()))

            _mark_char_ranges(weights[b], s_idx, pieces, char_spans, box_ranges, float(box_decision_weight))
            _mark_char_ranges(weights[b], s_idx, pieces, char_spans, action_ranges, float(action_type_weight))

            if img_token_id >= 0:
                for k, tid in enumerate(span_ids):
                    if int(tid) == int(img_token_id):
                        weights[b, s_idx + k] = float(img_token_weight)

    return weights, answer_positions


def compute_per_sample_weighted_ce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    token_weights: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-sample weighted causal LM CE `[B]` and valid token counts `[B]`."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous().to(device=shift_logits.device)
    shift_w = token_weights[:, 1:].contiguous().to(device=shift_logits.device, dtype=torch.float32)

    valid_mask = shift_labels != int(ignore_index)
    shift_w = torch.where(valid_mask, shift_w, torch.zeros_like(shift_w))

    bsz, seq_m1, vocab = shift_logits.shape
    ce_tok = F.cross_entropy(
        shift_logits.view(bsz * seq_m1, vocab).float(),
        shift_labels.view(bsz * seq_m1),
        ignore_index=int(ignore_index),
        reduction="none",
    ).view(bsz, seq_m1)

    num = (ce_tok * shift_w).sum(dim=1)
    den = shift_w.sum(dim=1).clamp_min(1e-8)
    per_sample_ce = num / den
    n_valid = valid_mask.sum(dim=1)
    return per_sample_ce, n_valid


def compute_swap_consistency_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    records: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    answer_positions: Sequence[int | None] | None = None,
    swap_weight: float = 0.20,
    swap_beta: float = 1.0,
    perm4_weight: float = 0.0,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute same-image A/B dual-order swap consistency loss (and optional 4-way permutation loss).

    For each paired `(x, AB)` and `(x, BA)` sharing `swap_pair_id`, at each sample's
    first answer logit position (`pos - 1`):
        d1 = z_A(x, AB) - z_B(x, AB)
        d2 = z_B(x, BA) - z_A(x, BA)
        L_swap = swap_weight * SmoothL1(d1 - d2, 0; beta=swap_beta)

    Also reserves `perm4_weight` for 4-way option permutation consistency when records
    carry a `swap_perm` mapping (e.g. `{"A": "C", "B": "A", "C": "D", "D": "B"}`).
    """
    device = logits.device
    zero = logits.sum() * 0.0
    choice_ids = resolve_choice_token_ids(tokenizer, ("A", "B", "C", "D"))
    id_a, id_b = choice_ids["A"], choice_ids["B"]

    by_pair: dict[str, list[int]] = defaultdict(list)
    for b, rec in enumerate(records):
        spid = _get_swap_pair_id(rec)
        if spid is not None:
            by_pair[spid].append(b)

    def _get_logit_pos(b: int) -> int:
        if answer_positions is not None and answer_positions[b] is not None:
            pos = int(answer_positions[b])
        else:
            ans = str(records[b]["mcq_answer"]).strip().upper()
            pos = find_mcq_answer_label_position(labels[b], tokenizer, ans, ignore_index=ignore_index)
        if pos <= 0 or pos >= logits.shape[1]:
            raise ValueError(f"Invalid answer label position {pos} for seq_len={logits.shape[1]}")
        return pos - 1

    pair_losses: list[torch.Tensor] = []
    perm4_losses: list[torch.Tensor] = []
    d1_vals: list[float] = []
    d2_vals: list[float] = []

    for spid in sorted(by_pair.keys()):
        members = by_pair[spid]
        if len(members) != 2:
            continue
        m0, m1 = members[0], members[1]
        o0, o1 = _get_swap_order(records[m0]), _get_swap_order(records[m1])
        if o0 == "BA" and o1 == "AB":
            idx_ab, idx_ba = m1, m0
        else:
            idx_ab, idx_ba = m0, m1

        p_ab = _get_logit_pos(idx_ab)
        p_ba = _get_logit_pos(idx_ba)
        z_ab = logits[idx_ab, p_ab].float()
        z_ba = logits[idx_ba, p_ba].float()

        # Check for optional 4-way permutation consistency
        perm = records[idx_ba].get("swap_perm") or records[idx_ab].get("swap_perm")
        if isinstance(perm, Mapping) and len(perm) == 4 and float(perm4_weight) > 0.0:
            # Map each original choice c in {A,B,C,D} -> mapped choice perm[c]
            orig_keys = ["A", "B", "C", "D"]
            z1 = torch.stack([z_ab[choice_ids[c]] for c in orig_keys])
            z2 = torch.stack([z_ba[choice_ids[str(perm[c]).upper()]] for c in orig_keys])
            # Center logits (invariant to additive shift across choices)
            diff_4 = (z1 - z1.mean()) - (z2 - z2.mean())
            perm4_losses.append(
                F.smooth_l1_loss(diff_4, torch.zeros_like(diff_4), beta=float(swap_beta), reduction="mean")
            )
            continue

        d1 = z_ab[id_a] - z_ab[id_b]
        d2 = z_ba[id_b] - z_ba[id_a]
        diff = d1 - d2
        loss_p = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=float(swap_beta), reduction="mean")
        pair_losses.append(loss_p)
        d1_vals.append(float(d1.detach().item()))
        d2_vals.append(float(d2.detach().item()))

    if pair_losses:
        raw_ab_sum = torch.stack(pair_losses).sum()
        raw_ab_mean = raw_ab_sum / float(len(pair_losses))
    else:
        raw_ab_sum = zero
        raw_ab_mean = zero

    if perm4_losses:
        raw_p4_sum = torch.stack(perm4_losses).sum()
        raw_p4_mean = raw_p4_sum / float(len(perm4_losses))
    else:
        raw_p4_sum = zero
        raw_p4_mean = zero

    weighted_mean = float(swap_weight) * raw_ab_mean + float(perm4_weight) * raw_p4_mean
    return weighted_mean, {
        "num_pairs": len(pair_losses),
        "num_perm4_pairs": len(perm4_losses),
        "raw_ab_sum": raw_ab_sum,
        "raw_ab_mean": float(raw_ab_mean.detach().item()),
        "raw_perm4_sum": raw_p4_sum,
        "raw_perm4_mean": float(raw_p4_mean.detach().item()),
        "d1_mean": float(np.mean(d1_vals)) if d1_vals else 0.0,
        "d2_mean": float(np.mean(d2_vals)) if d2_vals else 0.0,
    }


def compute_non_mcq_anchor_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    records: Sequence[Mapping[str, Any]],
    *,
    temperature: float = 1.0,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute forward KL `KL(p_teacher || p_student)` STRICTLY on non-MCQ eligible samples.

    Returns `(mean_kl_over_eligible, sum_kl_over_eligible, num_eligible)`.
    MCQ samples are hard-masked out so `s300`'s erroneous MCQ distribution is NEVER distilled.
    """
    bsz = student_logits.shape[0]
    if len(records) != bsz:
        raise ValueError(f"len(records)={len(records)} != batch_size={bsz}")
    zero = student_logits.sum() * 0.0
    eligible_idx = [b for b, rec in enumerate(records) if is_anchor_eligible_record(rec)]
    if not eligible_idx:
        return zero, zero, 0

    idx_t = torch.tensor(eligible_idx, device=student_logits.device, dtype=torch.long)
    s_sub = student_logits.index_select(0, idx_t)[:, :-1, :].float()
    t_sub = teacher_logits.detach().index_select(0, idx_t)[:, :-1, :].float()
    lbl_sub = labels.index_select(0, idx_t)[:, 1:].to(device=student_logits.device)
    valid = lbl_sub != int(ignore_index)

    temp = max(1e-4, float(temperature))
    log_p_s = F.log_softmax(s_sub / temp, dim=-1)
    p_t = F.softmax(t_sub / temp, dim=-1)
    kl_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (temp * temp)
    kl_tok = torch.where(valid, kl_tok, torch.zeros_like(kl_tok))

    per_sample_den = valid.float().sum(dim=1).clamp_min(1.0)
    per_sample_kl = kl_tok.sum(dim=1) / per_sample_den
    kl_sum = per_sample_kl.sum()
    kl_mean = kl_sum / float(len(eligible_idx))
    return kl_mean, kl_sum, len(eligible_idx)


def compute_mcq_base_anchor_kl_loss(
    student_logits: torch.Tensor,
    base_teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    records: Sequence[Mapping[str, Any]],
    *,
    temperature: float = 1.0,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute forward KL `KL(p_Base || p_student)` STRICTLY on MCQ samples.

    Preserves Base SenseNova's open-world visual-language semantics (`DefAna`/`DefDesc`)
    without distilling `s300`'s degraded MCQ distribution.
    """
    bsz = student_logits.shape[0]
    if len(records) != bsz:
        raise ValueError(f"len(records)={len(records)} != batch_size={bsz}")
    zero = student_logits.sum() * 0.0
    mcq_idx = [b for b, rec in enumerate(records) if is_mcq_record(rec)]
    if not mcq_idx:
        return zero, zero, 0

    idx_t = torch.tensor(mcq_idx, device=student_logits.device, dtype=torch.long)
    s_sub = student_logits.index_select(0, idx_t)[:, :-1, :].float()
    t_sub = base_teacher_logits.detach().index_select(0, idx_t)[:, :-1, :].float()
    lbl_sub = labels.index_select(0, idx_t)[:, 1:].to(device=student_logits.device)
    valid = lbl_sub != int(ignore_index)

    temp = max(1e-4, float(temperature))
    log_p_s = F.log_softmax(s_sub / temp, dim=-1)
    p_t = F.softmax(t_sub / temp, dim=-1)
    kl_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (temp * temp)
    kl_tok = torch.where(valid, kl_tok, torch.zeros_like(kl_tok))

    per_sample_den = valid.float().sum(dim=1).clamp_min(1.0)
    per_sample_kl = kl_tok.sum(dim=1) / per_sample_den
    kl_sum = per_sample_kl.sum()
    kl_mean = kl_sum / float(len(mcq_idx))
    return kl_mean, kl_sum, len(mcq_idx)


def _extract_kv_pairs(kv_cache: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Extract per-layer `(K, V)` tensor pairs from DynamicCache or list/tuple of `(K, V)`."""
    if kv_cache is None:
        return []
    if hasattr(kv_cache, "layers") and kv_cache.layers is not None:
        pairs = []
        for layer in kv_cache.layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor):
                pairs.append((k, v))
        return pairs
    if hasattr(kv_cache, "key_cache") and hasattr(kv_cache, "value_cache"):
        return [
            (k, v)
            for k, v in zip(kv_cache.key_cache, kv_cache.value_cache)
            if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)
        ]
    if isinstance(kv_cache, (list, tuple)):
        pairs = []
        for item in kv_cache:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                k, v = item[0], item[1]
                if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor):
                    pairs.append((k, v))
        return pairs
    raise TypeError(f"Unsupported KV cache type: {type(kv_cache)!r}")


def compute_normalized_kv_l2_loss(
    student_kv: Any,
    teacher_kv: Any,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute scale-invariant normalized L2 drift error between student & frozen teacher prefix KVs."""
    s_pairs = _extract_kv_pairs(student_kv)
    t_pairs = _extract_kv_pairs(teacher_kv)
    if not s_pairs or len(s_pairs) != len(t_pairs):
        raise ValueError(f"KV layer count mismatch: student={len(s_pairs)}, teacher={len(t_pairs)}")

    layer_losses: list[torch.Tensor] = []
    for (ks, vs), (kt, vt) in zip(s_pairs, t_pairs):
        kt_d = kt.detach().to(device=ks.device, dtype=torch.float32)
        vt_d = vt.detach().to(device=vs.device, dtype=torch.float32)
        ks_f = ks.float()
        vs_f = vs.float()
        k_err = (ks_f - kt_d).pow(2).sum() / (kt_d.pow(2).sum() + float(eps))
        v_err = (vs_f - vt_d).pow(2).sum() / (vt_d.pow(2).sum() + float(eps))
        layer_losses.append(0.5 * (k_err + v_err))
    return torch.stack(layer_losses).mean()


# ---------------------------------------------------------------------------
# 4. Preemption-Safe Atomic Checkpointing, RNG Capture & PEFT Export
# ---------------------------------------------------------------------------


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state and isinstance(state["torch"], torch.Tensor):
        torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available() and isinstance(state["cuda"], torch.Tensor):
        torch.cuda.set_rng_state(state["cuda"].cpu())


def gather_all_rank_rng_states(rank: int, world_size: int) -> dict[int, dict[str, Any]]:
    local_rng = capture_rng_state()
    is_dist = dist.is_available() and dist.is_initialized() and world_size > 1
    if not is_dist:
        return {int(rank): local_rng}
    gathered: list[Any] = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, local_rng)
    return {r: gathered[r] for r in range(world_size)}


def export_v4_peft_adapter_atomic(
    model: nn.Module,
    target_dir: str | Path,
    *,
    init_adapter_dir: str | Path | None = None,
    mot_gen_snapshot: Mapping[str, torch.Tensor] | None = None,
    adapter_name: str = "und",
    meta: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically export a standard PEFT adapter preserving all `mot_gen` tensors bit-identically."""
    from safetensors.torch import load_file, save_file

    if mot_gen_snapshot is not None:
        assert_mot_gen_bitwise_unchanged(model, mot_gen_snapshot)

    out = Path(target_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.partial.{os.getpid()}"
    backup = out.parent / f".{out.name}.old.{os.getpid()}"
    for d in (tmp, backup):
        if d.exists():
            shutil.rmtree(d)
    tmp.mkdir(parents=True, exist_ok=True)

    # Check whether `model` is a real PEFT model with `peft_config`
    is_peft = hasattr(model, "peft_config") and isinstance(getattr(model, "peft_config"), Mapping)
    init_dir = Path(init_adapter_dir) if init_adapter_dir is not None else None
    init_tensors: dict[str, torch.Tensor] = {}
    if init_dir is not None and (init_dir / "adapter_model.safetensors").is_file():
        init_tensors = load_file(str(init_dir / "adapter_model.safetensors"), device="cpu")

    if is_peft and adapter_name in model.peft_config:
        from peft.tuners.lora import LoraLayer

        cfg = model.peft_config[adapter_name]
        cfg.save_pretrained(str(tmp))
        sd: dict[str, torch.Tensor] = {}
        for mod_name, mod in model.named_modules():
            if not isinstance(mod, LoraLayer):
                continue
            if adapter_name not in mod.lora_A or adapter_name not in mod.lora_B:
                continue
            ka = f"{mod_name}.lora_A.weight"
            kb = f"{mod_name}.lora_B.weight"
            wa = mod.lora_A[adapter_name].weight.detach().cpu().clone().contiguous()
            wb = mod.lora_B[adapter_name].weight.detach().cpu().clone().contiguous()
            if is_mot_gen_module_name(mod_name):
                if ka in init_tensors:
                    if not torch.equal(wa, init_tensors[ka].to(wa.dtype)):
                        raise RuntimeError(f"mot_gen export mismatch on {ka}")
                    wa = init_tensors[ka].contiguous()
                if kb in init_tensors:
                    if not torch.equal(wb, init_tensors[kb].to(wb.dtype)):
                        raise RuntimeError(f"mot_gen export mismatch on {kb}")
                    wb = init_tensors[kb].contiguous()
            sd[ka] = wa
            sd[kb] = wb
        save_file(sd, str(tmp / "adapter_model.safetensors"), metadata={"format": "pt"})
    else:
        # Toy/non-PEFT module export (for lightweight CPU unit tests & direct state inspection)
        sd = {}
        for name, p in model.named_parameters():
            role, _ = classify_v4_param_name(name, adapter_name=None)
            if role in ("und_lora", "mot_gen"):
                sd[name] = p.detach().cpu().clone().contiguous()
        if init_dir is not None and (init_dir / "adapter_config.json").is_file():
            shutil.copy2(init_dir / "adapter_config.json", tmp / "adapter_config.json")
        save_file(sd, str(tmp / "adapter_model.safetensors"), metadata={"format": "pt"})

    meta_payload = {
        "adapter_name": adapter_name,
        "mot_gen_fingerprint": compute_mot_gen_fingerprint(model),
        "mot_gen_bitwise_preserved": True,
        **(dict(meta) if meta is not None else {}),
    }
    (tmp / "meta.json").write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
    (tmp / "COMPLETE").write_text("ok\n", encoding="utf-8")
    _fsync_dir_safe(tmp)

    had_existing = out.exists()
    if had_existing:
        os.replace(out, backup)
    try:
        os.replace(tmp, out)
    except Exception:
        if had_existing and backup.exists() and not out.exists():
            os.replace(backup, out)
        raise
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
    _fsync_dir_safe(out.parent)
    return out


def save_v4_recovery_checkpoint(
    out_dir: str | Path,
    step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
    data_scheduler: V4RecoveryBatchScheduler,
    *,
    rank: int = 0,
    world_size: int = 1,
    recipe_signature: Mapping[str, Any] | None = None,
    init_adapter_dir: str | Path | None = None,
    mot_gen_snapshot: Mapping[str, torch.Tensor] | None = None,
    adapter_name: str = "und",
    save_candidates: Sequence[int] = (),
    keep_last: int = 3,
    extra_state: Mapping[str, Any] | None = None,
) -> Path | None:
    """Atomically commit full resumable state after all ranks synchronize."""
    rank_rng_states = gather_all_rank_rng_states(rank=rank, world_size=world_size)
    barrier_if_distributed()

    saved_dir: Path | None = None
    if int(rank) == 0:
        if mot_gen_snapshot is not None:
            assert_mot_gen_bitwise_unchanged(model, mot_gen_snapshot)

        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        final_dir = root / f"ckpt_step_{int(step):06d}"
        tmp_dir = root / f"ckpt_step_{int(step):06d}.partial.{os.getpid()}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        trainable_sd = {
            k: p.detach().cpu().clone()
            for k, p in model.named_parameters()
            if p.requires_grad
        }
        mot_fp = compute_mot_gen_fingerprint(model)

        payload = {
            "step": int(step),
            "trainable_weights": trainable_sd,
            "mot_gen_fingerprint": mot_fp,
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "data_scheduler": data_scheduler.state_dict(),
            "rank_rng_states": rank_rng_states,
            "recipe_signature": dict(recipe_signature or {}),
            "extra_state": dict(extra_state or {}),
        }

        state_partial = tmp_dir / "state.partial"
        with state_partial.open("wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(state_partial, tmp_dir / "state.pt")

        export_v4_peft_adapter_atomic(
            model,
            tmp_dir / "peft_adapter",
            init_adapter_dir=init_adapter_dir,
            mot_gen_snapshot=mot_gen_snapshot,
            adapter_name=adapter_name,
            meta={"step": int(step)},
        )

        (tmp_dir / "COMPLETE").write_text(f"{int(step)}\n", encoding="utf-8")
        _fsync_dir_safe(tmp_dir)

        backup_dir = root / f".ckpt_step_{int(step):06d}.old.{os.getpid()}"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        had_existing = final_dir.exists()
        if had_existing:
            os.replace(final_dir, backup_dir)
        try:
            os.replace(tmp_dir, final_dir)
        except Exception:
            if had_existing and backup_dir.exists() and not final_dir.exists():
                os.replace(backup_dir, final_dir)
            raise
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

        ptr_partial = root / f"latest.partial.{os.getpid()}"
        ptr_partial.write_text(final_dir.name + "\n", encoding="utf-8")
        os.replace(ptr_partial, root / "latest")
        _fsync_dir_safe(root)

        # Preserve milestone candidate adapter copies separately from rolling checkpoint pruning
        if int(step) in {int(s) for s in save_candidates}:
            cand_dir = root / "candidates" / f"step_{int(step):06d}"
            export_v4_peft_adapter_atomic(
                model,
                cand_dir,
                init_adapter_dir=init_adapter_dir,
                mot_gen_snapshot=mot_gen_snapshot,
                adapter_name=adapter_name,
                meta={"step": int(step), "milestone_candidate": True},
            )

        if int(keep_last) > 0:
            complete = sorted(
                p for p in root.glob("ckpt_step_*")
                if p.is_dir() and ".partial" not in p.name and (p / "COMPLETE").is_file()
            )
            for old in complete[:-int(keep_last)]:
                shutil.rmtree(old, ignore_errors=True)

        saved_dir = final_dir

    barrier_if_distributed()
    return saved_dir


def find_latest_v4_checkpoint(out_dir: str | Path) -> Path | None:
    root = Path(out_dir)
    if not root.is_dir():
        return None
    ptr = root / "latest"
    if ptr.is_file():
        cand = root / ptr.read_text(encoding="utf-8").strip()
        if cand.is_dir() and (cand / "COMPLETE").is_file() and (cand / "state.pt").is_file():
            return cand
    complete = sorted(
        p for p in root.glob("ckpt_step_*")
        if p.is_dir() and ".partial" not in p.name and (p / "COMPLETE").is_file() and (p / "state.pt").is_file()
    )
    return complete[-1] if complete else None


def load_v4_recovery_checkpoint(
    ckpt_dir: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
    data_scheduler: V4RecoveryBatchScheduler,
    *,
    rank: int = 0,
    map_location: str | torch.device = "cpu",
    expected_recipe_signature: Mapping[str, Any] | None = None,
    mot_gen_snapshot: Mapping[str, torch.Tensor] | None = None,
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Restore full training state in-place, preserving parameter object identities for AdamW."""
    cdir = Path(ckpt_dir)
    if not (cdir / "COMPLETE").is_file() or not (cdir / "state.pt").is_file():
        raise FileNotFoundError(f"Incomplete v4 recovery checkpoint: {cdir}")

    state = torch.load(cdir / "state.pt", map_location=map_location, weights_only=False)
    if expected_recipe_signature is not None:
        saved_sig = state.get("recipe_signature") or {}
        if saved_sig and dict(saved_sig) != dict(expected_recipe_signature):
            raise ValueError(
                f"Recipe signature mismatch on resume!\nSaved: {saved_sig}\nCurrent: {dict(expected_recipe_signature)}"
            )

    cur_fp = compute_mot_gen_fingerprint(model)
    saved_fp = state.get("mot_gen_fingerprint")
    if saved_fp is not None and cur_fp != saved_fp:
        raise RuntimeError(
            f"mot_gen fingerprint mismatch on resume: saved={saved_fp}, current={cur_fp}"
        )
    if mot_gen_snapshot is not None:
        assert_mot_gen_bitwise_unchanged(model, mot_gen_snapshot)

    saved_weights = state["trainable_weights"]
    trainable_map = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if set(saved_weights.keys()) != set(trainable_map.keys()):
        raise ValueError("Trainable parameter key set mismatch on checkpoint restore.")

    with torch.no_grad():
        for k, p in trainable_map.items():
            p.copy_(saved_weights[k].to(device=p.device, dtype=p.dtype))

    optimizer.load_state_dict(state["optimizer"])
    lr_scheduler.load_state_dict(state["lr_scheduler"])
    data_scheduler.load_state_dict(state["data_scheduler"])

    if restore_rng:
        rank_rngs = state.get("rank_rng_states") or {}
        rng_entry = rank_rngs.get(int(rank))
        if rng_entry is None and 0 in rank_rngs:
            rng_entry = rank_rngs[0]
        if rng_entry is not None:
            restore_rng_state(rng_entry)

    broadcast_trainable_params(list(trainable_map.values()), src=0)
    barrier_if_distributed()
    return state


# ---------------------------------------------------------------------------
# 5. Unified Recovery Trainer Engine (Shared by 8-GPU Prod & CPU Toy Tests)
# ---------------------------------------------------------------------------


@dataclass
class ForwardBatchOutput:
    """Standardized micro-batch forward output consumed by `V4RecoveryTrainer`."""

    logits: torch.Tensor
    labels: torch.Tensor
    teacher_logits: torch.Tensor | None = None
    base_mcq_teacher_logits: torch.Tensor | None = None


class V4RecoveryTrainer:
    """Production & unit-testable recovery SFT engine with exact task normalization."""

    def __init__(
        self,
        model: nn.Module,
        records: Sequence[Mapping[str, Any]],
        tokenizer: Any,
        config: V4RecoveryConfig,
        *,
        forward_micro_batch_fn: Callable[[Sequence[int], Sequence[Mapping[str, Any]]], ForwardBatchOutput],
        kv_loss_fn: Callable[[int, StepPlan], torch.Tensor | None] | None = None,
        out_dir: str | Path | None = None,
        init_adapter_dir: str | Path | None = None,
        rank: int = 0,
        adapter_name_for_freeze: str | None = None,
    ) -> None:
        config.validate()
        self.model = model
        self.records = list(records)
        self.tokenizer = tokenizer
        self.config = config
        self.forward_micro_batch_fn = forward_micro_batch_fn
        self.kv_loss_fn = kv_loss_fn
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.init_adapter_dir = Path(init_adapter_dir) if init_adapter_dir is not None else None
        self.rank = int(rank)
        self.adapter_name_for_freeze = adapter_name_for_freeze

        self.param_groups, self.freeze_report = build_v4_recovery_param_groups(
            self.model,
            lr_a=config.lr_a,
            lr_b=config.lr_b,
            weight_decay=config.weight_decay,
            adapter_name=adapter_name_for_freeze,
            expected_mot_gen_tensors=config.expected_mot_gen_tensors,
        )
        self.trainable_params: list[nn.Parameter] = [p for g in self.param_groups for p in g["params"]]
        self.mot_gen_snapshot = snapshot_mot_gen_state(self.model) if self.rank == 0 else {}

        self.optimizer = torch.optim.AdamW(self.param_groups)
        self.lr_scheduler = build_warmup_cosine_scheduler(
            self.optimizer,
            total_steps=config.steps,
            warmup_steps=config.warmup_steps,
            min_lr_ratio=config.min_lr_ratio,
        )
        self.data_scheduler = V4RecoveryBatchScheduler(
            self.records,
            global_batch_size=config.global_batch_size,
            world_size=config.world_size,
            micro_batch_size=config.micro_batch_size,
            grad_accum=config.grad_accum,
            ratios=config.task_ratios(),
            seed=config.seed,
        )
        self.current_step = 0
        self.step_history: list[dict[str, Any]] = []

    def resume_if_available(self, mode: str = "auto", map_location: str | torch.device = "cpu") -> int:
        if mode == "never" or self.out_dir is None:
            return 0
        latest = find_latest_v4_checkpoint(self.out_dir)
        if latest is None:
            if mode == "must":
                raise FileNotFoundError(f"No COMPLETE checkpoint in {self.out_dir} for resume=must")
            return 0
        state = load_v4_recovery_checkpoint(
            latest,
            self.model,
            self.optimizer,
            self.lr_scheduler,
            self.data_scheduler,
            rank=self.rank,
            map_location=map_location,
            expected_recipe_signature=self.config.to_signature(),
            mot_gen_snapshot=self.mot_gen_snapshot,
            restore_rng=True,
        )
        self.current_step = int(state["step"])
        return self.current_step

    def train_one_step(self) -> dict[str, Any]:
        """Execute one full optimizer step across all micro-batches with exact task normalization."""
        cfg = self.config
        plan = self.data_scheduler.next_step_plan()
        step = plan.step
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        task_weights = cfg.task_loss_weights()
        world = float(cfg.world_size)
        local_mbs = plan.for_rank(self.rank)

        metrics_acc: dict[str, float] = defaultdict(float)
        task_loss_sum: dict[str, float] = {b: 0.0 for b in TASK_BUCKETS}
        task_sample_seen: dict[str, int] = {b: 0 for b in TASK_BUCKETS}
        swap_pairs_local = 0
        anchor_local = 0
        base_mcq_kl_local = 0

        for mb_indices in local_mbs:
            mb_records = [self.records[i] for i in mb_indices]
            fwd = self.forward_micro_batch_fn(mb_indices, mb_records)
            logits = fwd.logits
            labels = fwd.labels

            tok_weights, ans_positions = build_v4_batch_token_weights(
                labels,
                self.tokenizer,
                mb_records,
                mcq_answer_share=cfg.mcq_answer_share,
                mcq_short_answer_weight=cfg.mcq_short_answer_weight,
                box_decision_weight=cfg.box_decision_weight,
                action_type_weight=cfg.action_type_weight,
                img_token_weight=cfg.img_token_weight,
                img_token_id=cfg.img_token_id,
            )
            per_sample_ce, _ = compute_per_sample_weighted_ce(logits, labels, tok_weights)

            # Exact global task-normalized weighting (mathematically identical to full-batch normalization)
            mb_loss = logits.sum() * 0.0
            for b_i, rec in enumerate(mb_records):
                bucket = normalize_task_bucket(rec)
                n_global_b = max(1, int(plan.bucket_counts.get(bucket, 0)))
                w_b = task_weights[bucket]
                scale = world * (w_b / float(n_global_b))
                mb_loss = mb_loss + per_sample_ce[b_i] * scale
                task_loss_sum[bucket] += float(per_sample_ce[b_i].detach().item())
                task_sample_seen[bucket] += 1

            # Same-image A/B swap consistency loss (plus reserved 4-way permutation term)
            if (cfg.w_swap > 0.0 or cfg.perm4_swap_weight > 0.0) and plan.swap_pair_count > 0:
                _, swap_info = compute_swap_consistency_loss(
                    logits,
                    labels,
                    mb_records,
                    self.tokenizer,
                    answer_positions=ans_positions,
                    swap_weight=cfg.w_swap,
                    swap_beta=cfg.swap_beta,
                    perm4_weight=cfg.perm4_swap_weight,
                )
                n_pairs_mb = int(swap_info["num_pairs"])
                if n_pairs_mb > 0 and cfg.w_swap > 0.0:
                    swap_scale = world * (cfg.w_swap / float(plan.swap_pair_count))
                    mb_loss = mb_loss + swap_info["raw_ab_sum"] * swap_scale
                    metrics_acc["loss_swap_raw_sum"] += float(swap_info["raw_ab_sum"].detach().item())
                    swap_pairs_local += n_pairs_mb
                n_p4_mb = int(swap_info["num_perm4_pairs"])
                if n_p4_mb > 0 and cfg.perm4_swap_weight > 0.0:
                    p4_scale = world * (cfg.perm4_swap_weight / float(max(1, plan.swap_pair_count)))
                    mb_loss = mb_loss + swap_info["raw_perm4_sum"] * p4_scale

            # Non-MCQ frozen s300 teacher KL anchor (strictly excludes MCQ!)
            if cfg.w_anchor > 0.0 and fwd.teacher_logits is not None and plan.anchor_eligible_count > 0:
                _, kl_sum, n_elig = compute_non_mcq_anchor_kl_loss(
                    logits,
                    fwd.teacher_logits,
                    labels,
                    mb_records,
                    temperature=cfg.anchor_temperature,
                )
                if n_elig > 0:
                    anchor_scale = world * (cfg.w_anchor / float(plan.anchor_eligible_count))
                    mb_loss = mb_loss + kl_sum * anchor_scale
                    metrics_acc["loss_anchor_sum"] += float(kl_sum.detach().item())
                    anchor_local += n_elig

            # MCQ frozen Base SenseNova KL anchor (prevents open-world VLM forgetting!)
            n_global_mcq = int(plan.bucket_counts.get("mcq", 0))
            if cfg.w_base_mcq_kl > 0.0 and fwd.base_mcq_teacher_logits is not None and n_global_mcq > 0:
                _, bkl_sum, n_mcq_elig = compute_mcq_base_anchor_kl_loss(
                    logits,
                    fwd.base_mcq_teacher_logits,
                    labels,
                    mb_records,
                    temperature=cfg.anchor_temperature,
                )
                if n_mcq_elig > 0:
                    bkl_scale = world * (cfg.w_base_mcq_kl / float(n_global_mcq))
                    mb_loss = mb_loss + bkl_sum * bkl_scale
                    metrics_acc["loss_base_mcq_kl_sum"] += float(bkl_sum.detach().item())
                    base_mcq_kl_local += n_mcq_elig

            mb_loss.backward()

        # Generation prefix KV anchor every `kv_every` steps (disable via `--kv-weight 0`)
        kv_val = 0.0
        kv_triggered = False
        if cfg.w_kv > 0.0 and (step % cfg.kv_every == 0) and self.kv_loss_fn is not None:
            kv_loss = self.kv_loss_fn(step, plan)
            if kv_loss is not None:
                (kv_loss * float(cfg.w_kv)).backward()
                kv_val = float(kv_loss.detach().item())
                kv_triggered = True

        # DDP active-aware gradient synchronization
        sync_stats = sync_gradients_ddp_active_aware(self.trainable_params)

        active_params = [p for p in self.trainable_params if p.grad is not None]
        grad_norm = 0.0
        if active_params:
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    active_params,
                    max_norm=float(cfg.grad_clip),
                    error_if_nonfinite=True,
                ).item()
            )

        lrs_before_step = {g["name"]: float(pg["lr"]) for g, pg in zip(self.param_groups, self.optimizer.param_groups)}
        self.optimizer.step()
        self.lr_scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.current_step = step

        # Ironclad post-step invariant verification (zero drift on mot_gen; checked on step<=2, save cadence & final step)
        if self.mot_gen_snapshot and (
            step <= 2
            or (cfg.save_every > 0 and step % cfg.save_every == 0)
            or step == cfg.steps
        ):
            assert_mot_gen_bitwise_unchanged(self.model, self.mot_gen_snapshot)

        record_summary = {
            "step": int(step),
            "global_indices": list(plan.global_indices),
            "local_micro_batches": [list(mb) for mb in local_mbs],
            "lrs": lrs_before_step,
            "grad_norm": grad_norm,
            "active_params": int(sync_stats["active_params"]),
            "task_ce": {
                b: (task_loss_sum[b] / float(task_sample_seen[b])) if task_sample_seen[b] > 0 else 0.0
                for b in TASK_BUCKETS
            },
            "loss_swap_raw": (metrics_acc["loss_swap_raw_sum"] / float(swap_pairs_local)) if swap_pairs_local > 0 else 0.0,
            "loss_anchor": (metrics_acc["loss_anchor_sum"] / float(anchor_local)) if anchor_local > 0 else 0.0,
            "loss_base_mcq_kl": (metrics_acc["loss_base_mcq_kl_sum"] / float(base_mcq_kl_local)) if base_mcq_kl_local > 0 else 0.0,
            "loss_kv": kv_val,
            "kv_triggered": kv_triggered,
        }
        self.step_history.append(record_summary)
        return record_summary

    def run(self, max_steps: int | None = None) -> list[dict[str, Any]]:
        target_steps = int(self.config.steps if max_steps is None else max_steps)
        logs: list[dict[str, Any]] = []
        while self.current_step < target_steps:
            rec = self.train_one_step()
            logs.append(rec)
            step = rec["step"]
            if self.out_dir is not None and (
                (self.config.save_every > 0 and step % self.config.save_every == 0)
                or step == self.config.steps
                or step in set(self.config.save_candidates)
            ):
                save_v4_recovery_checkpoint(
                    self.out_dir,
                    step,
                    self.model,
                    self.optimizer,
                    self.lr_scheduler,
                    self.data_scheduler,
                    rank=self.rank,
                    world_size=self.config.world_size,
                    recipe_signature=self.config.to_signature(),
                    init_adapter_dir=self.init_adapter_dir,
                    mot_gen_snapshot=self.mot_gen_snapshot,
                    adapter_name=self.config.adapter_name,
                    save_candidates=self.config.save_candidates,
                    keep_last=self.config.keep_last_ckpts,
                )
        return logs


# ---------------------------------------------------------------------------
# 6. CLI & 8-GPU Production Entry Point
# ---------------------------------------------------------------------------


def parse_candidates_csv(spec: str) -> tuple[int, ...]:
    if not spec or not spec.strip():
        return ()
    return tuple(sorted({int(x.strip()) for x in spec.split(",") if x.strip()}))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="UniFlow-IAD Path-2 Recovery SFT Trainer (8-GPU DDP)")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--sensenova-repo", type=Path, required=True)
    p.add_argument("--init-adapter", type=Path, required=True, help="armB s300 complete PEFT adapter directory")
    p.add_argument("--train-jsonl", type=Path, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--realiad-root", type=Path, default=None)
    p.add_argument("--variety-root", type=Path, default=None)
    p.add_argument("--image-root", type=Path, default=None)

    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--global-batch-size", type=int, default=64)
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)

    p.add_argument("--lr-a", type=float, default=2e-6)
    p.add_argument("--lr-b", type=float, default=8e-6)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=16)
    p.add_argument("--min-lr-ratio", type=float, default=0.20)

    p.add_argument("--ratio-mcq", type=float, default=0.50)
    p.add_argument("--ratio-box", type=float, default=0.25)
    p.add_argument("--ratio-action", type=float, default=0.19)
    p.add_argument("--ratio-logical", type=float, default=0.06)

    p.add_argument("--w-mcq", type=float, default=0.45)
    p.add_argument("--w-box", type=float, default=0.25)
    p.add_argument("--w-action", type=float, default=0.23)
    p.add_argument("--w-logical", type=float, default=0.07)
    p.add_argument("--swap-weight", type=float, default=0.20)
    p.add_argument("--swap-beta", type=float, default=1.0)
    p.add_argument("--perm4-swap-weight", type=float, default=0.0)
    p.add_argument("--anchor-weight", type=float, default=0.10)
    p.add_argument("--base-mcq-kl-weight", type=float, default=0.0, help="Forward KL(p_Base || p_student) on MCQ samples via disable_adapter()")
    p.add_argument("--reset-und-lora-b", action="store_true", default=False, help="Zero-init active und lora_B so Step 0 und == pure Base SenseNova while mot_gen remains frozen s300")
    p.add_argument("--anchor-temperature", type=float, default=1.0)
    p.add_argument("--kv-weight", type=float, default=0.05)
    p.add_argument("--kv-every", type=int, default=4)

    p.add_argument("--mcq-answer-share", type=float, default=0.35)
    p.add_argument("--mcq-short-answer-weight", type=float, default=2.0)
    p.add_argument("--box-decision-weight", type=float, default=2.5)
    p.add_argument("--action-type-weight", type=float, default=3.0)
    p.add_argument("--img-token-weight", type=float, default=4.0)

    p.add_argument("--und-min-pixels", type=int, default=384 * 384)
    p.add_argument("--und-max-pixels", type=int, default=768 * 768)
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--target-pixels", type=int, default=512 * 512)
    p.add_argument("--append-native-img-on-action", action="store_true", default=True)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--no-und-sdpa", action="store_true")

    p.add_argument("--expected-mot-gen-tensors", type=int, default=588)
    p.add_argument("--save-every", type=int, default=16)
    p.add_argument("--save-candidates", type=str, default="64,96,128")
    p.add_argument("--keep-last-ckpts", type=int, default=3)
    p.add_argument("--resume", type=str, choices=("auto", "must", "never"), default="auto")
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter

    args = build_arg_parser().parse_args(argv)
    rank, _, world_size, device = init_distributed()
    is_main = rank == 0

    rank_seed = int(args.seed) + rank * 1009
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rank_seed)

    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    barrier_if_distributed()

    adapter = SenseNovaFixpointAdapter(
        args.model_dir,
        args.sensenova_repo,
        device=device,
        dtype=torch.bfloat16 if str(device).startswith("cuda") else torch.float32,
    )
    for p in adapter.model.parameters():
        p.requires_grad_(False)

    need_ref = (float(args.anchor_weight) > 0.0) or (float(args.kv_weight) > 0.0)
    peft_lm, attach_report = attach_v4_recovery_adapters(
        adapter.model.language_model.model,
        args.init_adapter,
        need_ref_adapter=need_ref,
        adapter_name="und",
        ref_adapter_name="und_ref",
        expected_mot_gen_tensors=args.expected_mot_gen_tensors if args.expected_mot_gen_tensors > 0 else None,
    )
    if args.reset_und_lora_b:
        reset_cnt = 0
        with torch.no_grad():
            for name, p in peft_lm.named_parameters():
                role, ab = classify_v4_param_name(name, adapter_name="und")
                if role == "und_lora" and ab == "B":
                    p.zero_()
                    reset_cnt += 1
        if is_main:
            print(f"[V4-RECOVERY] --reset-und-lora-b zeroed {reset_cnt} active und lora_B tensors (Step 0 und == Base SenseNova; mot_gen untouched)", flush=True)
    adapter.model.language_model.model = peft_lm
    enable_und_sdpa_and_checkpointing(
        adapter.model,
        use_sdpa=not args.no_und_sdpa,
        grad_checkpointing=bool(args.grad_checkpointing),
    )

    dataset = UniFlowUndDataset(
        args.train_jsonl,
        realiad_root=args.realiad_root,
        variety_root=args.variety_root,
        image_root=args.image_root,
        seed=rank_seed,
    )

    raw_img_id = adapter.tokenizer.convert_tokens_to_ids("<img>")
    img_token_id = int(raw_img_id) if (raw_img_id is not None and int(raw_img_id) >= 0) else 151670

    cfg = V4RecoveryConfig(
        steps=args.steps,
        global_batch_size=args.global_batch_size,
        micro_batch_size=args.micro_batch_size,
        grad_accum=args.grad_accum,
        world_size=world_size,
        lr_a=args.lr_a,
        lr_b=args.lr_b,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        ratio_mcq=args.ratio_mcq,
        ratio_box=args.ratio_box,
        ratio_action=args.ratio_action,
        ratio_logical=args.ratio_logical,
        w_mcq=args.w_mcq,
        w_box=args.w_box,
        w_action=args.w_action,
        w_logical=args.w_logical,
        w_swap=args.swap_weight,
        swap_beta=args.swap_beta,
        perm4_swap_weight=args.perm4_swap_weight,
        w_anchor=args.anchor_weight,
        w_base_mcq_kl=args.base_mcq_kl_weight,
        reset_und_lora_b=bool(args.reset_und_lora_b),
        anchor_temperature=args.anchor_temperature,
        w_kv=args.kv_weight,
        kv_every=args.kv_every,
        mcq_answer_share=args.mcq_answer_share,
        mcq_short_answer_weight=args.mcq_short_answer_weight,
        box_decision_weight=args.box_decision_weight,
        action_type_weight=args.action_type_weight,
        img_token_weight=args.img_token_weight,
        img_token_id=img_token_id,
        save_every=args.save_every,
        save_candidates=parse_candidates_csv(args.save_candidates),
        keep_last_ckpts=args.keep_last_ckpts,
        seed=args.seed,
        adapter_name="und",
        ref_adapter_name="und_ref",
        expected_mot_gen_tensors=args.expected_mot_gen_tensors if args.expected_mot_gen_tensors > 0 else None,
    )

    prep_opts = SimpleNamespace(
        und_min_pixels=args.und_min_pixels,
        und_max_pixels=args.und_max_pixels,
        max_seq_len=args.max_seq_len,
        append_native_img_on_action=args.append_native_img_on_action,
        online_bridge_cgf=False,
        bridge_perturb_prob=0.0,
        target_pixels=args.target_pixels,
    )
    # Reuse Python's global RNG module (captured & restored per-rank in checkpoints)
    sample_rng = random

    def _forward_micro_batch(mb_indices: Sequence[int], mb_records: Sequence[Mapping[str, Any]]) -> ForwardBatchOutput:
        samples = [dataset.load_sample(i, rng=sample_rng) for i in mb_indices]
        prepared = [
            _prepare_und_sample_inputs(adapter, None, None, s, train_rng=sample_rng, args=prep_opts)
            for s in samples
        ]
        batch = collate_und_batch(prepared, pad_label=-100)
        batch_embeds = batch["input_embeds"]
        if not batch_embeds.requires_grad:
            batch_embeds = batch_embeds.detach().requires_grad_(True)

        teacher_logits: torch.Tensor | None = None
        if cfg.w_anchor > 0.0 and any(is_anchor_eligible_record(r) for r in mb_records):
            with torch.no_grad(), use_frozen_s300_teacher(
                peft_lm, ref_adapter_name=cfg.ref_adapter_name, active_adapter_name=cfg.adapter_name
            ):
                t_out = adapter.model.language_model.model(
                    inputs_embeds=batch_embeds.detach(),
                    indexes=batch["indexes"],
                    attention_mask=batch["attention_mask"],
                    use_cache=False,
                )
                teacher_logits = adapter.model.language_model.lm_head(t_out.last_hidden_state).detach()

        base_mcq_teacher_logits: torch.Tensor | None = None
        if cfg.w_base_mcq_kl > 0.0 and any(is_mcq_record(r) for r in mb_records):
            with torch.no_grad(), peft_lm.disable_adapter():
                b_out = adapter.model.language_model.model(
                    inputs_embeds=batch_embeds.detach(),
                    indexes=batch["indexes"],
                    attention_mask=batch["attention_mask"],
                    use_cache=False,
                )
                base_mcq_teacher_logits = adapter.model.language_model.lm_head(b_out.last_hidden_state).detach()

        with torch.enable_grad():
            s_out = adapter.model.language_model.model(
                inputs_embeds=batch_embeds,
                indexes=batch["indexes"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
            )
            student_logits = adapter.model.language_model.lm_head(s_out.last_hidden_state)
        return ForwardBatchOutput(
            logits=student_logits,
            labels=batch["labels"],
            teacher_logits=teacher_logits,
            base_mcq_teacher_logits=base_mcq_teacher_logits,
        )

    def _kv_prefix_loss(step: int, plan: StepPlan) -> torch.Tensor | None:
        if cfg.w_kv <= 0.0:
            return None
        local_mbs = plan.for_rank(rank)
        if not local_mbs or not local_mbs[0]:
            return None
        probe_idx = local_mbs[0][0]
        probe_sample = dataset.load_sample(probe_idx, rng=sample_rng)
        q_img = probe_sample.images[probe_sample.query_img_index]
        ref_imgs = probe_sample.images[: probe_sample.query_img_index]
        rw, rh = adapter._resolve_size(q_img, target_pixels=args.target_pixels)
        with torch.no_grad(), use_frozen_s300_teacher(
            peft_lm, ref_adapter_name=cfg.ref_adapter_name, active_adapter_name=cfg.adapter_name
        ):
            t_pref = adapter._build_pair_prefix(
                q_img, ref_imgs, prompt_norm="Remove any surface defect and restore normal appearance.",
                image_size_wh=(rw, rh), enable_grad=False, same_weight_keep=True, null_drop_refs=True,
            )
        s_pref = adapter._build_pair_prefix(
            q_img, ref_imgs, prompt_norm="Remove any surface defect and restore normal appearance.",
            image_size_wh=(rw, rh), enable_grad=True, same_weight_keep=True, null_drop_refs=True,
        )
        return compute_normalized_kv_l2_loss(s_pref["kv_cond"], t_pref["kv_cond"])

    trainer = V4RecoveryTrainer(
        model=peft_lm,
        records=dataset.records,
        tokenizer=adapter.tokenizer,
        config=cfg,
        forward_micro_batch_fn=_forward_micro_batch,
        kv_loss_fn=_kv_prefix_loss if cfg.w_kv > 0.0 else None,
        out_dir=args.out_dir,
        init_adapter_dir=args.init_adapter,
        rank=rank,
        adapter_name_for_freeze=cfg.adapter_name,
    )
    start_step = trainer.resume_if_available(mode=args.resume, map_location=device)
    if is_main:
        print(
            f"[V4-Recovery] attach={attach_report} resume_step={start_step} "
            f"world={world_size} gbs={cfg.global_batch_size} mb={cfg.micro_batch_size} accum={cfg.grad_accum}",
            flush=True,
        )

    t0 = time.time()
    metrics_path = args.out_dir / "metrics.jsonl"
    while trainer.current_step < cfg.steps:
        rec = trainer.train_one_step()
        step = rec["step"]
        if is_main and (step % args.log_every == 0 or step == start_step + 1):
            ce = rec["task_ce"]
            print(
                f"[step {step:4d}/{cfg.steps}] ({time.time() - t0:6.1f}s) "
                f"lrA={rec['lrs'].get('und_lora_a', 0.0):.2e} lrB={rec['lrs'].get('und_lora_b', 0.0):.2e} "
                f"mcq={ce['mcq']:.4f} box={ce['box']:.4f} act={ce['action']:.4f} log={ce['logical']:.4f} "
                f"swap={rec['loss_swap_raw']:.4f} anc={rec['loss_anchor']:.4f} "
                f"kv={rec['loss_kv']:.4f}{'*' if rec['kv_triggered'] else ''} norm={rec['grad_norm']:.3f}",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

        if (
            (cfg.save_every > 0 and step % cfg.save_every == 0)
            or step == cfg.steps
            or step in set(cfg.save_candidates)
        ):
            saved = save_v4_recovery_checkpoint(
                args.out_dir,
                step,
                peft_lm,
                trainer.optimizer,
                trainer.lr_scheduler,
                trainer.data_scheduler,
                rank=rank,
                world_size=world_size,
                recipe_signature=cfg.to_signature(),
                init_adapter_dir=args.init_adapter,
                mot_gen_snapshot=trainer.mot_gen_snapshot,
                adapter_name=cfg.adapter_name,
                save_candidates=cfg.save_candidates,
                keep_last=cfg.keep_last_ckpts,
            )
            if is_main and saved is not None:
                print(f"[V4-Recovery] Atomic checkpoint saved -> {saved}", flush=True)

    dataset.close()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
