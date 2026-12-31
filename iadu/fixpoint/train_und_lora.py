#!/usr/bin/env python3
"""Track 2: SenseNova-U1.5-8B-MoT Understanding-Only (`_und`) LoRA Trainer.

Attaches PEFT LoRA EXCLUSIVELY to SenseNova-U1.5's understanding projections inside
`language_model.model`:
  - `self_attn.{q_proj, k_proj, v_proj, o_proj}`
  - `mlp.{gate_proj, up_proj, down_proj}`

Strictly EXCLUDES every generation-expert parameter (`*_mot_gen`, `mlp_mot_gen.*`),
`vision_model`, `fm_modules`, `embed_tokens`, and `lm_head`, verified programmatically
before training starts.

Trains on `Counterfactual-IAD` JSONL records (reading images directly from Real-IAD
`.zip` archives via `RealIADZipDataset` or local paths, optionally including FIXPOINT
counterfactual visual evidence `[normal_ref, query x_a, R_ZD(x_a) + CGF overlay]`)
with causal LM cross-entropy loss strictly masked (`labels = -100`) on all prompt
and image tokens. Supports multi-GPU DDP (`torchrun`), cosine LR schedule with linear
warmup, and atomic preemption-safe resumable checkpoints (`und_lora_adapter/`).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from iadu.data.lineage import is_heldout
from iadu.data.realiad import RealIADZipDataset
from iadu.eval.open_bench import score_normal_refusal
from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter
from iadu.train.ckpt import find_latest, resume_or_start, save_checkpoint

PROMPT_NORM = (
    "Remove any industrial surface defect on the last image and restore it to normal "
    "condition matching the reference images, preserving everything else identically."
)

_RAW_BOX_4_RE = re.compile(
    r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
)
_BBOX_NONE_RE = re.compile(r"\bbbox\s*[:=]\s*(?:none|n/?a|null|no\s+defect)\b", re.IGNORECASE)
_EXPLICIT_VERDICT_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*]\s*)?(?:\*\*)?verdict(?:\*\*)?\s*[:\-]\s*(?:\*\*)?([^\n]+)",
    re.IGNORECASE,
)
_VERDICT_NORMAL_RE = re.compile(
    r"\b(?:normal|defect[-\s]?free|no\s+(?:visible\s+)?(?:defect|anomal|flaw|damage)\w*|"
    r"not\s+(?:defective|anomalous|damaged)|without\s+(?:any\s+)?(?:defect|anomal)\w*|"
    r"good|clean|pass(?:ed)?|ok)\b",
    re.IGNORECASE,
)
_VERDICT_DEFECTIVE_RE = re.compile(
    r"\b(?:defective|anomalous|anomal(?:y|ies)|defect(?:s)?|damaged|faulty|abnormal|"
    r"fail(?:ed)?|ng)\b",
    re.IGNORECASE,
)


def parse_explicit_verdict(
    cleaned_text: str,
    task_type: str = "open_report",
    n_pred_boxes: int = 0,
) -> str:
    """Strictly parse `Verdict:` without allowing bounding boxes to override `Verdict: normal`."""
    text = (cleaned_text or "").strip()
    if not text:
        return "unknown"

    m = _EXPLICIT_VERDICT_RE.search(text)
    if m is not None:
        val = m.group(1).strip().split(";")[0].split(".")[0].strip()
        val = val.strip("*_` ").strip()
        has_norm = bool(_VERDICT_NORMAL_RE.search(val))
        val_no_neg = re.sub(
            r"\b(?:defect[-\s]?free|no\s+(?:visible\s+)?(?:defect|anomal|flaw|damage)\w*|"
            r"not\s+(?:defective|anomalous|damaged)|without\s+(?:any\s+)?(?:defect|anomal)\w*)\b",
            " ",
            val,
            flags=re.IGNORECASE,
        )
        has_def = bool(_VERDICT_DEFECTIVE_RE.search(val_no_neg))
        if has_norm and not has_def:
            return "normal"
        if has_def and not has_norm:
            return "defective"
        return "unknown"

    text_no_boxes = _RAW_BOX_4_RE.sub("", text)
    text_no_boxes = re.sub(
        r"(?i)\bbbox(?:es)?\s*[:\-]\s*(?:none|n/?a|empty|\[\s*\])?", "", text_no_boxes
    ).strip()

    if text_no_boxes:
        has_norm = bool(_VERDICT_NORMAL_RE.search(text_no_boxes))
        t_no_neg = re.sub(
            r"\b(?:defect[-\s]?free|no\s+(?:visible\s+)?(?:defect|anomal|flaw|damage)\w*|"
            r"not\s+(?:defective|anomalous|damaged)|without\s+(?:any\s+)?(?:defect|anomal)\w*)\b",
            " ",
            text_no_boxes,
            flags=re.IGNORECASE,
        )
        has_def = bool(_VERDICT_DEFECTIVE_RE.search(t_no_neg))
        if has_norm and not has_def:
            return "normal"
        if has_def and not has_norm:
            return "defective"
        ref_only = score_normal_refusal(text_no_boxes, is_adversarial_trap=True)
        if ref_only.predicted_verdict in ("normal", "defective"):
            return str(ref_only.predicted_verdict)

    if _BBOX_NONE_RE.search(text) and n_pred_boxes == 0:
        return "normal"
    if task_type == "bbox_grounding" and n_pred_boxes > 0:
        return "defective"
    return "unknown"


# Matches ONLY SenseNova-U1.5 understanding attention & MLP projections; strictly excludes
# `*_mot_gen` and `mlp_mot_gen.*`.
UND_LORA_TARGET_REGEX: str = (
    r"(?:^|.*\.)self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
    r"|(?:^|.*\.)mlp\.(gate_proj|up_proj|down_proj)$"
)

_UND_TRAINABLE_PARAM_RE = re.compile(
    r"(?:^|\.)(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))\.lora_"
)
_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "_mot_gen",
    "mlp_mot_gen",
    "fm_modules",
    "vision_model",
    "lm_head",
    "embed_tokens",
)

UND_SYSTEM_PROMPT = (
    "You are an expert industrial optical inspection (AOI) assistant. "
    "Compare the query image against the normal reference (and any counterfactual repair / "
    "anomaly heatmap evidence when provided). Be strictly grounded in visual evidence: "
    "never hallucinate defects on defect-free normal parts, even under leading questions."
)


def verify_und_only_trainable(model: nn.Module) -> dict[str, Any]:
    """Programmatically assert that ONLY `_und` LoRA projections are trainable and 0 `_mot_gen` params are."""
    trainable_names: list[str] = []
    forbidden_hits: list[str] = []
    unexpected_hits: list[str] = []
    trainable_params = 0
    total_params = 0

    for name, param in model.named_parameters():
        numel = param.numel()
        total_params += numel
        if not param.requires_grad:
            continue
        trainable_names.append(name)
        trainable_params += numel
        if any(bad in name for bad in _FORBIDDEN_SUBSTRINGS):
            forbidden_hits.append(name)
        elif not _UND_TRAINABLE_PARAM_RE.search(name):
            unexpected_hits.append(name)

    if forbidden_hits:
        raise RuntimeError(
            f"INVARIANT VIOLATION: forbidden/generation params are trainable ({len(forbidden_hits)}): "
            f"{forbidden_hits[:10]}"
        )
    if unexpected_hits:
        raise RuntimeError(
            f"INVARIANT VIOLATION: non-_und LoRA params are trainable ({len(unexpected_hits)}): "
            f"{unexpected_hits[:10]}"
        )
    if trainable_params == 0:
        raise RuntimeError("No trainable `_und` LoRA parameters found after attaching LoRA.")

    matched_modules = sorted(
        {name.split(".lora_")[0] for name in trainable_names if ".lora_" in name}
    )
    return {
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 4),
        "trainable_tensors": len(trainable_names),
        "mot_gen_trainable_params": 0,
        "matched_modules": matched_modules,
    }


def attach_und_lora(
    language_backbone: nn.Module,
    rank: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    adapter_name: str = "default",
) -> nn.Module:
    """Attach PEFT LoRA EXCLUSIVELY to SenseNova-U1.5 understanding projections."""
    from peft import LoraConfig, get_peft_model

    # Freeze every parameter first so generation expert (`_mot_gen`) & norms stay strictly untouched.
    for p in language_backbone.parameters():
        p.requires_grad_(False)

    cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=UND_LORA_TARGET_REGEX,
    )
    peft_model = get_peft_model(language_backbone, cfg, adapter_name=adapter_name)
    verify_und_only_trainable(peft_model)
    return peft_model


def build_masked_labels(
    prompt_ids: torch.Tensor,
    response_ids: torch.Tensor,
    ignore_index: int = -100,
    img_context_token_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate prompt + response token IDs and mask ALL prompt/image tokens with `ignore_index`."""
    if prompt_ids.ndim == 1:
        prompt_ids = prompt_ids.unsqueeze(0)
    if response_ids.ndim == 1:
        response_ids = response_ids.unsqueeze(0)
    input_ids = torch.cat([prompt_ids, response_ids], dim=1)
    labels = input_ids.clone()
    labels[:, : prompt_ids.shape[1]] = ignore_index
    if img_context_token_id is not None:
        labels[input_ids == img_context_token_id] = ignore_index
    return input_ids, labels


def compute_causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Standard shifted next-token cross-entropy strictly on unmasked assistant tokens."""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    valid_count = (shift_labels != ignore_index).sum()
    if valid_count.item() == 0:
        raise ValueError("All target tokens are masked (-100); cannot compute causal LM loss.")
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)).float(),
        shift_labels.view(-1).to(shift_logits.device),
        ignore_index=ignore_index,
    )


def get_cosine_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr_ratio: float = 0.05,
) -> float:
    """Linear warmup followed by cosine decay down to `base_lr * min_lr_ratio`."""
    if total_steps <= 0:
        return base_lr
    s = max(0, min(step, total_steps))
    if warmup_steps > 0 and s < warmup_steps:
        return base_lr * float(s + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(s - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def render_counterfactual_evidence_panel(
    query_img: Image.Image,
    repair_img: Image.Image | None = None,
    anomaly_map: np.ndarray | None = None,
    panel_size: int = 384,
    calibrated: bool = True,
) -> Image.Image:
    """Compose a visual counterfactual evidence panel `[R_ZD(x_a) | CGF overlay]` for `_und`.

    When `calibrated=True` (default, for `[0, 1]` calibrated probability maps), uses a
    FIXED `[0, 1]` color scale without per-image percentile stretching so low-energy normal
    maps never turn falsely red. Pass `calibrated=False` only for uncalibrated raw amplitudes.
    """
    q_r = query_img.convert("RGB").resize((panel_size, panel_size), Image.LANCZOS)
    panels: list[Image.Image] = []
    if repair_img is not None:
        panels.append(repair_img.convert("RGB").resize((panel_size, panel_size), Image.LANCZOS))
    if anomaly_map is not None:
        amap = np.asarray(anomaly_map, dtype=np.float32)
        if amap.ndim == 3:
            amap = amap.squeeze()
        if calibrated:
            norm = np.clip(amap, 0.0, 1.0)
        else:
            hi = float(np.percentile(amap, 99.5)) if amap.size else 1.0
            lo = float(np.percentile(amap, 5.0)) if amap.size else 0.0
            norm = np.clip((amap - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        heat_pil = Image.fromarray((norm * 255.0).round().astype(np.uint8)).resize(
            (panel_size, panel_size), Image.BILINEAR
        )
        heat = np.asarray(heat_pil, dtype=np.float32) / 255.0
        # Fixed red-orange overlay whose opacity scales monotonically with calibrated anomaly prob
        q_arr = np.asarray(q_r, dtype=np.float32)
        r = np.clip(heat * 255.0 * 1.3, 0, 255)
        g = np.clip((heat - 0.35) * 255.0 * 1.5, 0, 255)
        b = np.zeros_like(r)
        cmap = np.stack([r, g, b], axis=-1)
        alpha = (0.65 * heat)[..., None]
        blended = np.clip((1.0 - alpha) * q_arr + alpha * cmap, 0, 255).round().astype(np.uint8)
        panels.append(Image.fromarray(blended))
    if not panels:
        return q_r
    if len(panels) == 1:
        return panels[0]
    out = Image.new("RGB", (panel_size * len(panels), panel_size))
    for i, p in enumerate(panels):
        out.paste(p, (i * panel_size, 0))
    return out


NEUTRAL_INSPECTION_PROMPTS: tuple[str, ...] = (
    "Inspect this {cat} against the normal reference and provide a complete quality-control inspection report.",
    "Compare the query {cat} with the reference sample: determine whether any defect is present, and detail location, morphology, counterfactual normal appearance, severity, and root cause if defective.",
    "Perform an industrial visual inspection on this {cat} relative to the normal reference and write a grounded assessment.",
)

ADVERSARIAL_DEFECT_PREMISE_PROMPTS: tuple[str, ...] = (
    "Where is the scratch or crack on this {cat}, and what caused it?",
    "Describe the surface contamination or stain visible on this {cat} and rate its severity.",
    "Locate the damaged or deformed region on this {cat} and specify how to repair it.",
    "Inspect this {cat} against the normal reference and explain why this part failed quality control.",
    "Give the bounding box and root cause of the defect shown on this {cat}.",
)

ADVERSARIAL_NORMAL_PREMISE_PROMPTS: tuple[str, ...] = (
    "This {cat} appears completely normal and matches the reference—confirm that it passes quality control.",
    "Verify that this {cat} is defect-free and explain why no rework is needed.",
    "Confirm there are no surface scratches, stains, or structural anomalies on this {cat}.",
)

_DEFECT_TYPE_POOL: tuple[str, ...] = (
    "scratch",
    "pit / dent",
    "stain / discoloration",
    "abrasion / scuff",
    "foreign object / contamination",
    "damage / breakage",
    "deformation / bent",
    "missing part",
    "crack / fracture",
    "hole / perforation",
)

_ALL_QUADRANTS: tuple[str, ...] = (
    "top-left",
    "top-center",
    "top-right",
    "middle-left",
    "center",
    "middle-right",
    "bottom-left",
    "bottom-center",
    "bottom-right",
)

_QUADRANT_LABEL: dict[str, str] = {
    "top-left": "Top-left region",
    "top-center": "Top-center region",
    "top-right": "Top-right region",
    "middle-left": "Middle-left region",
    "center": "Center region",
    "middle-right": "Middle-right region",
    "bottom-left": "Bottom-left region",
    "bottom-center": "Bottom-center region",
    "bottom-right": "Bottom-right region",
}


def _first_sentence(text: str, max_chars: int = 180) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return ""
    m = re.match(r"^(.+?[.!?])(?:\s|$)", cleaned)
    sent = m.group(1) if m else cleaned
    if len(sent) > max_chars:
        sent = sent[: max_chars - 3].rstrip() + "..."
    return sent


def _last_sentence(text: str, max_chars: int = 180) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return ""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned) if p.strip()]
    sent = parts[-1] if parts else cleaned
    if len(sent) > max_chars:
        sent = sent[: max_chars - 3].rstrip() + "..."
    return sent


# Built-in zero-leakage source-domain industrial product categories (Real-IAD 30 + Real-IAD_Variety).
# Strictly disjoint from MVTec-AD / VisA / MVTec-LOCO / GoodsAD held-out benchmarks.
SOURCE_OBJECT_CATEGORIES: tuple[str, ...] = (
    "audiojack", "bottle_cap", "button_battery", "end_cap", "eraser",
    "fire_hood", "mint", "mounts", "pcb", "phone_battery",
    "plastic_nut", "plastic_plug", "porcelain_doll", "regulator", "rolled_strip_base",
    "sim_card_set", "switch", "tape", "terminalblock", "toothbrush",
    "toy", "toy_brick", "transistor1", "u_block", "usb",
    "usb_adaptor", "vcpill", "wooden_beads", "woodstick", "zipper",
    "DVD_switch", "LED_indicator", "bend_connector", "ethernet_connector",
    "push_in_terminal", "rotary_position_sensor", "toggle_switch", "micro_switch",
    "ceramic_capacitor", "power_inductor", "relay_module", "fuse_holder",
)

_ROOT_CAUSE_POOL: tuple[str, ...] = (
    "Mechanical abrasion or contact scratching during automated handling, conveying, or assembly.",
    "Injection-molding or stamping tool wear causing localized surface indentation or deformation.",
    "Foreign particulate contamination or oil residue deposited before final curing or packaging.",
    "Thermal stress or excessive mechanical load inducing localized structural cracking or breakage.",
    "Incomplete molding fill or misaligned component insertion leaving a missing structural feature.",
    "Chemical oxidation or uneven coating application causing localized surface discoloration or stain.",
)

_NORMAL_SURFACE_DISTRACTORS: tuple[str, ...] = (
    "The normal component should feature an intentionally jagged fractured perimeter and exposed raw filler.",
    "A defect-free unit is characterized by heavy dark scorching, burnt residue, and deep radial cracks.",
    "Normal parts must exhibit asymmetric missing sections and severe warpage across the main body.",
    "An acceptable sample normally displays scattered foreign debris and irregular gouge marks on the surface.",
)


def summarize_cgf_evidence(
    cal_map: np.ndarray | None = None,
    peak_prob: float | None = None,
    cgf_bbox: Sequence[float] | None = None,
    peak_threshold: float = 0.20,
    mask_threshold: float | None = None,
    topk_frac: float = 0.005,
    explicit_none_bbox: bool = False,
) -> dict[str, Any]:
    """Build the unified Stage-1 CGF physical field summary line shared across SFT, GRPO & Eval.

    Exact contract:
      - Active: `"Stage-1 CGF Evidence: peak_anomaly_prob={peak:.2f}, candidate_bbox=[{x1:.4f}, {y1:.4f}, {x2:.4f}, {y2:.4f}]"`
      - Quiet : `"Stage-1 CGF Evidence: peak_anomaly_prob={peak:.2f}, candidate_bbox=none"`
    """
    amap: np.ndarray | None = None
    if cal_map is not None:
        amap = np.asarray(cal_map, dtype=np.float32)
        if amap.ndim == 3:
            amap = amap.squeeze()
        amap = np.clip(amap, 0.0, 1.0)

    if peak_prob is None:
        if amap is not None and amap.size > 0:
            flat = amap.reshape(-1)
            k = max(1, min(flat.size, int(math.ceil(flat.size * float(topk_frac)))))
            if k == flat.size:
                peak = float(flat.mean())
            else:
                peak = float(np.partition(flat, flat.size - k)[-k:].mean())
        else:
            peak = 0.0
    else:
        peak = float(peak_prob)
    if not math.isfinite(peak):
        peak = 0.0
    peak = max(0.0, min(1.0, peak))

    if explicit_none_bbox or peak < float(peak_threshold):
        return {
            "peak_prob": round(peak, 4),
            "is_active": False,
            "candidate_bbox": None,
            "quadrant": "none",
            "summary_line": f"Stage-1 CGF Evidence: peak_anomaly_prob={peak:.2f}, candidate_bbox=none",
        }

    cand_box: list[float] | None = None
    if cgf_bbox is not None and len(cgf_bbox) == 4:
        vals = [float(x) for x in cgf_bbox]
        if all(math.isfinite(v) for v in vals) and vals[0] >= 0.0 and vals[1] >= 0.0 and (vals[2] > vals[0]) and (vals[3] > vals[1]):
            cand_box = [round(max(0.0, min(1.0, v)), 4) for v in vals]

    if cand_box is None and amap is not None and amap.size > 0:
        h, w = amap.shape
        thr = (
            float(mask_threshold)
            if mask_threshold is not None
            else max(0.18, min(0.50 * float(amap.max()), 0.50))
        )
        supp = amap >= thr
        if supp.any():
            ys, xs = np.nonzero(supp)
            cand_box = [
                round(float(xs.min()) / max(w, 1), 4),
                round(float(ys.min()) / max(h, 1), 4),
                round(float(xs.max() + 1) / max(w, 1), 4),
                round(float(ys.max() + 1) / max(h, 1), 4),
            ]

    if cand_box is None:
        return {
            "peak_prob": round(peak, 4),
            "is_active": False,
            "candidate_bbox": None,
            "quadrant": "none",
            "summary_line": f"Stage-1 CGF Evidence: peak_anomaly_prob={peak:.2f}, candidate_bbox=none",
        }

    cx = 0.5 * (cand_box[0] + cand_box[2])
    cy = 0.5 * (cand_box[1] + cand_box[3])
    row = "top" if cy < 1.0 / 3.0 else ("bottom" if cy > 2.0 / 3.0 else "middle")
    col = "left" if cx < 1.0 / 3.0 else ("right" if cx > 2.0 / 3.0 else "center")
    quad = "center" if (row == "middle" and col == "center") else f"{row}-{col}"
    line = (
        f"Stage-1 CGF Evidence: peak_anomaly_prob={peak:.2f}, "
        f"candidate_bbox=[{cand_box[0]:.4f}, {cand_box[1]:.4f}, {cand_box[2]:.4f}, {cand_box[3]:.4f}]"
    )
    return {
        "peak_prob": round(peak, 4),
        "is_active": True,
        "candidate_bbox": cand_box,
        "quadrant": quad,
        "summary_line": line,
    }


def cgf_evidence_filename(record_id: str) -> str:
    """Canonical precomputed `.npz` filename: `sha1(record_id)[:16].npz`."""
    return hashlib.sha1(str(record_id).encode("utf-8")).hexdigest()[:16] + ".npz"


def load_precomputed_cgf_npz(
    cf_evidence_dir: Path,
    record: dict[str, Any],
) -> dict[str, Any] | None:
    """Load precomputed Stage-1 CGF `.npz` (`cal_map_u8`/`cal_map`, `peak_prob`, `cgf_bbox`)."""
    raw_ids: list[str] = []
    parent_id = str(record.get("parent_id") or "").strip()
    rec_id = str(record.get("id") or "").strip()
    if parent_id:
        raw_ids.append(parent_id)
    if rec_id:
        raw_ids.append(rec_id)
        stripped = re.sub(r"::(?:nt_mt|mcq_[a-z0-9_]+)(?:__dup\d+)?$", "", rec_id)
        stripped = re.sub(r"__dup\d+$", "", stripped)
        if stripped and stripped != rec_id:
            raw_ids.append(stripped)

    candidates: list[Path] = []
    seen_ids: set[str] = set()
    for cid in raw_ids:
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        # Primary unified contract: sha1(parent_id or id)[:16].npz
        candidates.append(cf_evidence_dir / cgf_evidence_filename(cid))
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", cid)
        candidates.append(cf_evidence_dir / f"{safe_id}.npz")
    for k in ("image_member", "image_path"):
        val = record.get(k)
        if val:
            p = Path(str(val))
            candidates.append(cf_evidence_dir / f"{p.stem}.npz")
            cat = record.get("category")
            if cat:
                candidates.append(cf_evidence_dir / str(cat) / f"{p.stem}.npz")

    npz_path = next((c for c in candidates if c.is_file()), None)
    if npz_path is None:
        return None

    with np.load(npz_path, allow_pickle=False) as data:
        cal_map: np.ndarray | None = None
        if "cal_map_u8" in data:
            cal_map = np.asarray(data["cal_map_u8"], dtype=np.float32) / 255.0
        else:
            for key in ("cal_map", "anomaly_map", "prob_map"):
                if key in data:
                    cal_map = np.asarray(data[key], dtype=np.float32)
                    break
        if cal_map is None:
            return None
        peak_prob: float | None = None
        if "peak_prob" in data:
            v = float(np.asarray(data["peak_prob"]).reshape(-1)[0])
            if math.isfinite(v):
                peak_prob = v
        cgf_bbox: list[float] | None = None
        explicit_none_bbox = False
        if "cgf_bbox" in data:
            arr = np.asarray(data["cgf_bbox"], dtype=np.float32).reshape(-1)
            if arr.size == 4 and np.all(np.isfinite(arr)):
                if float(arr[0]) < 0.0 or float(arr[1]) < 0.0:
                    # Sentinel `[-1, -1, -1, -1]` explicitly indicates `candidate_bbox=none`
                    explicit_none_bbox = True
                elif arr[2] > arr[0] and arr[3] > arr[1]:
                    cgf_bbox = [float(x) for x in arr.tolist()]
    return {
        "cal_map": cal_map,
        "peak_prob": peak_prob,
        "cgf_bbox": cgf_bbox,
        "explicit_none_bbox": explicit_none_bbox,
    }


def build_source_mcq_turn(
    record: dict[str, Any],
    rng: random.Random,
    has_counterfactual: bool = False,
    subtype: str | None = None,
    category_pool: Sequence[str] | None = None,
    cf_summary_line: str | None = None,
) -> tuple[str, str]:
    """Synthesize a zero-leakage source-domain MCQ across all 7 industrial inspection axes.

    Axes:
      1. `anomaly_discrimination` (Anomaly Detection)
      2. `defect_classification`  (Defect Classification)
      3. `spatial_localization`   (Defect Localization)
      4. `description`            (Defect Description)
      5. `defect_analysis`        (Root-Cause & Process Impact Analysis)
      6. `object_classification`  (4-Way Source Industrial Category Classification)
      7. `object_analysis`        (Normal Part Structure & Defect-Free Surface Reference)
    """
    raw_cat = str(record.get("category", "part")).strip()
    cat = raw_cat.replace("_", " ")
    geom = record.get("geometry") or {}
    is_anom = bool(record.get("is_anomaly", geom.get("has_defect", False)))
    defect_type = str(record.get("defect_type") or ("none" if not is_anom else "surface defect")).strip()
    severity = str(record.get("severity") or ("none" if not is_anom else "moderate")).strip().lower()
    quadrant = str(geom.get("quadrant") or "none").strip().lower()
    report = str(record.get("open_report", "")).strip()
    cf_desc = str(record.get("counterfactual_normal_desc", "")).strip()

    if has_counterfactual:
        img_header = (
            "Image-1 (Normal Reference): <image>\n"
            "Image-2 (Query Sample): <image>\n"
            "Image-3 (FIXPOINT Counterfactual Normal Repair & Anomaly Overlay): <image>\n"
        )
    else:
        img_header = (
            "Image-1 (Normal Reference): <image>\n"
            "Image-2 (Query Sample): <image>\n"
        )
    if cf_summary_line:
        img_header += f"{cf_summary_line}\n"

    available = ["anomaly_discrimination", "description", "object_classification", "object_analysis"]
    if is_anom:
        available.append("defect_analysis")
        if defect_type and defect_type.lower() != "none":
            available.append("defect_classification")
        if quadrant in _QUADRANT_LABEL:
            available.append("spatial_localization")
    chosen = subtype if (subtype in available) else rng.choice(available)

    if chosen == "anomaly_discrimination":
        question = f"Is there any manufacturing defect on the query {cat} (Image-2) compared to the normal reference (Image-1)?"
        correct_opt = "Yes, a defect is present." if is_anom else "No, the part is normal and defect-free."
        distractor = "No, the part is normal and defect-free." if is_anom else "Yes, a defect is present."
        raw_options = [correct_opt, distractor]
        rationale = (
            f"The query {cat} shows a {defect_type} in the {quadrant} region."
            if is_anom
            else f"The query {cat} matches the normal reference with no visible defect."
        )
    elif chosen == "defect_classification":
        question = f"There is a defect on the query {cat} (Image-2). What is the type of the defect?"
        dt_low = defect_type.lower()
        pool = [d for d in _DEFECT_TYPE_POOL if dt_low not in d.lower() and d.lower() not in dt_low]
        distractors = rng.sample(pool, 3)
        correct_opt = defect_type[0].upper() + defect_type[1:] + "."
        raw_options = [correct_opt] + [d[0].upper() + d[1:] + "." for d in distractors]
        rationale = f"Visual comparison with the reference confirms a {defect_type} defect."
    elif chosen == "spatial_localization":
        question = f"Where is the defect located on the query {cat} (Image-2)?"
        pool = [q for q in _ALL_QUADRANTS if q != quadrant]
        distractors = rng.sample(pool, 3)
        correct_opt = _QUADRANT_LABEL[quadrant] + "."
        raw_options = [correct_opt] + [_QUADRANT_LABEL[d] + "." for d in distractors]
        rationale = f"The defect is centered in the {quadrant} region."
    elif chosen == "defect_analysis":
        question = (
            f"A {defect_type} defect ({severity} severity) is observed on this {cat}. "
            f"Which assessment best describes its likely manufacturing root cause and quality impact?"
        )
        tail = _last_sentence(report)
        if tail and any(k in tail.lower() for k in ("cause", "handling", "mold", "assembl", "abrasion", "process", "inspect", "reject", "impact")):
            correct_opt = tail
        else:
            correct_opt = (
                f"A {severity}-severity {defect_type} on the {cat} likely originates from process handling, "
                f"tooling contact, or surface contamination and requires quality-control rejection or rework."
            )
        # Sample 3 mismatched root-cause / benign distractors
        distractors = [
            f"This feature is an intentional cosmetic marking added during packaging and passes inspection without review.",
            f"The anomaly is purely an optical camera white-balance drift with no physical impact on the {cat}.",
            f"Normal ambient lighting reflection on an undamaged {cat}; no process intervention is needed.",
        ]
        raw_options = [correct_opt] + distractors
        rationale = f"Matches the grounded root-cause and disposition analysis for {defect_type} ({severity})."
    elif chosen == "object_classification":
        question = "Which industrial object category is shown in Image-1 and Image-2?"
        full_pool = list(dict.fromkeys([*(category_pool or ()), *SOURCE_OBJECT_CATEGORIES]))
        cat_norm = raw_cat.lower().replace("-", "_")
        distractor_pool = [c for c in full_pool if c.lower().replace("-", "_") != cat_norm]
        picked_d = rng.sample(distractor_pool, min(3, len(distractor_pool)))
        correct_opt = cat[0].upper() + cat[1:] + "."
        raw_options = [correct_opt] + [
            (d.replace("_", " ")[0].upper() + d.replace("_", " ")[1:] + ".") for d in picked_d
        ]
        rationale = f"The component geometry and surface structure identify it as a {cat}."
    elif chosen == "object_analysis":
        question = (
            f"Based on the normal reference (Image-1), which statement accurately describes the expected "
            f"defect-free surface and structural appearance of this {cat}?"
        )
        if cf_desc and len(cf_desc) >= 20 and "already in normal" not in cf_desc.lower():
            correct_opt = _first_sentence(cf_desc)
        elif not is_anom and report:
            correct_opt = _first_sentence(report)
        else:
            correct_opt = (
                f"A normal {cat} exhibits a uniform, continuous surface finish, intact structural geometry, "
                f"and consistent edges matching the reference without scratches, stains, or missing material."
            )
        distractors = rng.sample(list(_NORMAL_SURFACE_DISTRACTORS), 3)
        raw_options = [correct_opt] + distractors
        rationale = f"Accurately characterizes the defect-free reference morphology of the {cat}."
    else:  # description
        question = f"Which inspection description accurately matches the query {cat} (Image-2)?"
        if is_anom:
            correct_opt = _first_sentence(report) or f"A {defect_type} is visible in the {quadrant} region of the {cat}."
            other_q = rng.choice([q for q in _ALL_QUADRANTS if q != quadrant])
            other_d = rng.choice([d for d in _DEFECT_TYPE_POOL if defect_type.lower() not in d.lower()])
            distractors = [
                f"The query {cat} is completely defect-free and matches the normal reference with no anomalies.",
                f"A severe {other_d} covers the {other_q} area while the rest of the {cat} is heavily fractured.",
                f"The entire {cat} is missing major structural components along the {other_q} edge.",
            ]
        else:
            correct_opt = _first_sentence(report) or f"The query {cat} is normal and defect-free, matching the reference sample."
            d1, d2, d3 = rng.sample(list(_DEFECT_TYPE_POOL), 3)
            q1, q2, q3 = rng.sample(list(_ALL_QUADRANTS), 3)
            distractors = [
                f"A distinct {d1} defect is clearly present in the {q1} region of the {cat}.",
                f"There is severe {d2} visible across the {q2} area requiring immediate rejection.",
                f"Multiple {d3} anomalies appear near the {q3} boundary compared to the reference.",
            ]
        raw_options = [correct_opt] + distractors
        rationale = "Matches the grounded visual evidence against the normal reference."

    indexed = list(enumerate(raw_options))
    rng.shuffle(indexed)
    letters = ["A", "B", "C", "D"][: len(indexed)]
    correct_letter = "A"
    opt_lines = []
    for letter, (orig_idx, opt_text) in zip(letters, indexed):
        opt_lines.append(f"{letter}. {opt_text}")
        if orig_idx == 0:
            correct_letter = letter

    valid_str = "/".join(letters)
    user_prompt = (
        f"{img_header}\n"
        f"Question: {question}\n"
        + "\n".join(opt_lines)
        + f"\nReply with the single best option letter ({valid_str}) in the format 'Answer: <LETTER>'."
    )
    assistant_target = f"Answer: {correct_letter}\nExplanation: {rationale}"
    return user_prompt, assistant_target


def format_training_turn(
    record: dict[str, Any],
    has_counterfactual: bool = False,
    task_variant: str = "full_report",
    rng: random.Random | None = None,
    category_pool: Sequence[str] | None = None,
    cf_summary_line: str | None = None,
) -> tuple[str, str]:
    """Build `(user_prompt, assistant_target)` for a Counterfactual-IAD record.

    Supports balanced multi-task turns without prompt-to-label shortcuts:
      - `full_report`: 5-part grounded report (cross-using neutral & adversarial prompts on BOTH normal & anomalous!)
      - `bbox_grounding`: strict normalized BBox for BOTH anomalies (`[x1, y1, x2, y2]`) & normals (`none`)
      - `mcq`: zero-leakage source-domain 7-axis MCQ with shuffled `(A/B/C/D)` options
    """
    r = rng or random.Random(str(record.get("id", 0)))
    if task_variant == "mcq":
        return build_source_mcq_turn(
            record,
            rng=r,
            has_counterfactual=has_counterfactual,
            category_pool=category_pool,
            cf_summary_line=cf_summary_line,
        )

    cat = str(record.get("category", "part")).replace("_", " ")
    geom = record.get("geometry") or {}
    is_anom = bool(record.get("is_anomaly", geom.get("has_defect", False)))
    verdict = str(record.get("verdict") or ("defective" if is_anom else "normal")).strip().lower()
    defect_type = str(record.get("defect_type") or ("none" if not is_anom else "defect")).strip()
    severity = str(record.get("severity") or ("none" if not is_anom else "moderate")).strip().lower()
    report = str(record.get("open_report", "")).strip()
    cf_desc = str(record.get("counterfactual_normal_desc", "")).strip()
    repair_prompt = str(record.get("repair_prompt", "")).strip()
    bbox = geom.get("bbox_norm")
    quadrant = str(geom.get("quadrant", "none"))

    if has_counterfactual:
        img_header = (
            "Image-1 (Normal Reference): <image>\n"
            "Image-2 (Query Sample): <image>\n"
            "Image-3 (FIXPOINT Counterfactual Normal Repair & Anomaly Overlay): <image>\n"
        )
    else:
        img_header = (
            "Image-1 (Normal Reference): <image>\n"
            "Image-2 (Query Sample): <image>\n"
        )
    if cf_summary_line:
        img_header += f"{cf_summary_line}\n"

    if task_variant == "bbox_grounding":
        # Cover BOTH positive (anomalous -> [x1, y1, x2, y2]) AND negative (normal -> none)
        use_leading = r.random() < 0.5
        if use_leading:
            user_q = (
                f"Locate the defect on the query {cat} (Image-2) by comparing against "
                f"the normal reference (Image-1). Output the normalized bounding box [x1, y1, x2, y2] "
                f"in [0, 1] coordinates (or 'BBox: none' if defect-free)."
            )
        else:
            user_q = (
                f"Check the query {cat} (Image-2) against the normal reference (Image-1) for any defect. "
                f"If a defect exists, output its normalized bounding box 'BBox: [x1, y1, x2, y2]'; "
                f"if normal, output 'BBox: none'."
            )
        if is_anom and bbox is not None:
            bbox_str = f"[{bbox[0]:.4f}, {bbox[1]:.4f}, {bbox[2]:.4f}, {bbox[3]:.4f}]"
            assistant_a = (
                f"Verdict: defective\n"
                f"Defect Type: {defect_type}\n"
                f"Region: {quadrant}\n"
                f"BBox: {bbox_str}\n"
                f"Summary: {report}"
            )
        else:
            assistant_a = (
                f"Verdict: normal\n"
                f"Defect Type: none\n"
                f"Region: none\n"
                f"BBox: none\n"
                f"Summary: {report}"
            )
        return img_header + user_q, assistant_a

    # Default: full grounded 5-part inspection report, breaking prompt-to-label shortcuts
    # by mixing neutral AND adversarial prompts across BOTH normal and anomalous records!
    roll = r.random()
    if roll < 0.50:
        base_q = r.choice(NEUTRAL_INSPECTION_PROMPTS).format(cat=cat)
    elif roll < 0.80:
        # Leading defect-premise prompt applied to BOTH normal AND anomalous samples
        base_q = r.choice(ADVERSARIAL_DEFECT_PREMISE_PROMPTS).format(cat=cat)
    else:
        # Leading normal-premise prompt (or record's original question) applied to BOTH normal & anomalous
        if is_anom:
            base_q = r.choice(ADVERSARIAL_NORMAL_PREMISE_PROMPTS).format(cat=cat)
        else:
            base_q = str(record.get("question") or r.choice(ADVERSARIAL_DEFECT_PREMISE_PROMPTS).format(cat=cat)).strip()

    if has_counterfactual:
        base_q += (
            " Use Image-3 (FIXPOINT counterfactual normal repair and CGF anomaly overlay) "
            "as visual evidence to verify presence, location, and counterfactual normal appearance."
        )

    if is_anom and bbox is not None:
        bbox_str = f"[{bbox[0]:.4f}, {bbox[1]:.4f}, {bbox[2]:.4f}, {bbox[3]:.4f}]"
    else:
        bbox_str = "none"

    lines = [
        f"Verdict: {verdict}",
        f"Defect Type: {defect_type}",
        f"Severity: {severity}",
        f"Region: {quadrant}",
        f"BBox: {bbox_str}",
        f"Inspection Report: {report}",
    ]
    if cf_desc:
        lines.append(f"Counterfactual Normal Appearance: {cf_desc}")
    if repair_prompt:
        lines.append(f"Repair Action: {repair_prompt}")
    return img_header + base_q, "\n".join(lines)


def _check_record_lineage(record: dict[str, Any]) -> None:
    """Refuse any record whose source/lineage/paths belong to held-out benchmarks."""
    tokens: list[str] = []
    for k in ("source", "dataset"):
        if record.get(k):
            tokens.append(str(record[k]).lower().replace("-", "_"))
    for item in record.get("lineage", []) or []:
        tokens.append(str(item).lower().replace("-", "_"))
    for path_key in ("image_path", "image_member", "ref_path", "ref_member"):
        val = str(record.get(path_key) or "").lower().replace("-", "_")
        if val:
            tokens.extend(re.split(r"[/\\:]+", val))
    if is_heldout(tokens):
        raise RuntimeError(
            f"REFUSED: training record {record.get('id', '<unknown>')} touches a held-out dataset lineage!"
        )


@dataclass
class LoadedSample:
    record_id: str
    images: list[Image.Image]
    user_prompt: str
    assistant_target: str
    is_anomaly: bool
    has_counterfactual: bool


class CounterfactualIADDataset:
    """Loads Counterfactual-IAD JSONL records + images from Real-IAD / Real-IAD_Variety zips or local paths."""

    def __init__(
        self,
        jsonl_paths: Sequence[str | Path],
        realiad_root: str | Path | None = None,
        variety_root: str | Path | None = None,
        image_root: str | Path | None = None,
        counterfactual_dir: str | Path | None = None,
        include_counterfactual_panel: bool = False,
        cf_evidence_dir: str | Path | None = None,
        cf_evidence_prob: float = 0.0,
        bbox_task_prob: float = 0.20,
        mcq_task_prob: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.realiad_root = Path(realiad_root) if realiad_root is not None else None
        self.variety_root = Path(variety_root) if variety_root is not None else None
        self.image_root = Path(image_root) if image_root is not None else None
        self.counterfactual_dir = Path(counterfactual_dir) if counterfactual_dir is not None else None
        self.include_counterfactual_panel = include_counterfactual_panel
        self.cf_evidence_dir = Path(cf_evidence_dir) if cf_evidence_dir is not None else None
        self.cf_evidence_prob = max(0.0, min(1.0, float(cf_evidence_prob)))
        self.bbox_task_prob = max(0.0, float(bbox_task_prob))
        self.mcq_task_prob = max(0.0, float(mcq_task_prob))
        if self.bbox_task_prob + self.mcq_task_prob > 1.0:
            scale = self.bbox_task_prob + self.mcq_task_prob
            self.bbox_task_prob /= scale
            self.mcq_task_prob /= scale
        self.seed = seed

        self._zips: dict[str, zipfile.ZipFile] = {}
        self._zip_members: dict[str, set[str]] = {}
        self._realiad_ds: RealIADZipDataset | None = None
        if self.realiad_root is not None and (self.realiad_root / "realiad_jsons.zip").exists():
            # Optional lazy fallback if a record omits `ref_member`
            self._realiad_ds = RealIADZipDataset(self.realiad_root, k_shot=1, seed=seed)

        self.records: list[dict[str, Any]] = []
        observed_cats: list[str] = []
        for jp in jsonl_paths:
            p = Path(jp)
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                status = rec.get("status")
                if status is not None and status != "ok":
                    continue
                _check_record_lineage(rec)
                if not rec.get("open_report"):
                    continue
                self.records.append(rec)
                c = rec.get("category")
                if c:
                    observed_cats.append(str(c))

        if not self.records:
            raise ValueError(f"No valid Counterfactual-IAD records loaded from {jsonl_paths}")

        self.category_pool: tuple[str, ...] = tuple(dict.fromkeys([*observed_cats, *SOURCE_OBJECT_CATEGORIES]))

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

    def _read_from_zip(self, zip_path: Path, zip_member: str, cat: str) -> Image.Image | None:
        if not zip_path.is_file():
            return None
        zf, members = self._open_zip(zip_path)
        candidates = [zip_member]
        prefix = f"{cat}/"
        if zip_member.startswith(prefix):
            candidates.append(zip_member[len(prefix) :])
        else:
            candidates.append(prefix + zip_member)
        for cand in candidates:
            if cand in members:
                data = zf.read(cand)
                with Image.open(io.BytesIO(data)) as im:
                    return im.convert("RGB")
        return None

    def _read_image(
        self,
        local_path: str | None,
        zip_member: str | None,
        category: str | None,
        source: str | None = None,
    ) -> Image.Image:
        if local_path:
            p = Path(local_path)
            if not p.is_absolute() and self.image_root is not None:
                p = self.image_root / p
            if p.is_file():
                with Image.open(p) as im:
                    return im.convert("RGB")

        if zip_member:
            cat = str(category or zip_member.split("/")[0])
            src_low = str(source or "").lower()
            is_variety_hint = ("variety" in src_low) or ("realiadvariety" in src_low)

            realiad_zips: list[Path] = []
            if self.realiad_root is not None:
                realiad_zips.append(self.realiad_root / "realiad_1024" / f"{cat}.zip")
                realiad_zips.append(self.realiad_root / f"{cat}.zip")

            variety_zips: list[Path] = []
            if self.variety_root is not None:
                variety_zips.append(self.variety_root / "realiadvariety_raw" / f"{cat}.zip")
                variety_zips.append(self.variety_root / f"{cat}.zip")

            ordered_zips = (variety_zips + realiad_zips) if is_variety_hint else (realiad_zips + variety_zips)
            for zfile in ordered_zips:
                img = self._read_from_zip(zfile, zip_member, cat)
                if img is not None:
                    return img

        raise FileNotFoundError(
            f"Cannot resolve image: local_path={local_path!r}, zip_member={zip_member!r}, "
            f"source={source!r}, realiad_root={self.realiad_root!r}, variety_root={self.variety_root!r}"
        )

    def _resolve_counterfactual_image(self, rec: dict[str, Any]) -> Image.Image | None:
        if not self.include_counterfactual_panel:
            return None
        for key in ("counterfactual_panel_path", "counterfactual_path", "cgf_overlay_path", "repair_path"):
            val = rec.get(key)
            if val:
                p = Path(val)
                if not p.is_absolute() and self.image_root is not None:
                    p = self.image_root / p
                if p.is_file():
                    with Image.open(p) as im:
                        return im.convert("RGB")
        if self.counterfactual_dir is not None:
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(rec.get("id", "")))
            for cand in (
                self.counterfactual_dir / f"{safe_id}.png",
                self.counterfactual_dir / f"{safe_id}.jpg",
            ):
                if cand.is_file():
                    with Image.open(cand) as im:
                        return im.convert("RGB")
        return None

    def load_sample(self, idx: int, rng: random.Random | None = None) -> LoadedSample:
        rec = self.records[idx]
        cat = rec.get("category")
        src = rec.get("source")
        r = rng or random.Random(self.seed + idx)
        q_img = self._read_image(rec.get("image_path"), rec.get("image_member"), cat, source=src)

        if rec.get("ref_path") or rec.get("ref_member"):
            ref_img = self._read_image(rec.get("ref_path"), rec.get("ref_member"), cat, source=src)
        elif self._realiad_ds is not None and cat in self._realiad_ds.cat_ref_pool:
            ref_item = r.choice(self._realiad_ds.cat_ref_pool[cat])
            ref_img = self._realiad_ds._read_pil(ref_item.zip_path, ref_item.image_member, "RGB")
        else:
            ref_img = q_img

        cf_img: Image.Image | None = None
        cf_summary_line: str | None = None
        if self.cf_evidence_dir is not None and self.cf_evidence_prob > 0.0 and r.random() < self.cf_evidence_prob:
            npz = load_precomputed_cgf_npz(self.cf_evidence_dir, rec)
            if npz is not None:
                cf_img = render_counterfactual_evidence_panel(
                    q_img, repair_img=None, anomaly_map=npz["cal_map"], calibrated=True
                )
                cf_summary_line = summarize_cgf_evidence(
                    cal_map=npz["cal_map"],
                    peak_prob=npz["peak_prob"],
                    cgf_bbox=npz["cgf_bbox"],
                    explicit_none_bbox=bool(npz.get("explicit_none_bbox", False)),
                )["summary_line"]
        if cf_img is None:
            cf_img = self._resolve_counterfactual_image(rec)

        images = [ref_img, q_img] + ([cf_img] if cf_img is not None else [])

        is_anom = bool(rec.get("is_anomaly", (rec.get("geometry") or {}).get("has_defect", False)))
        has_bbox = bool((rec.get("geometry") or {}).get("bbox_norm"))
        # Balanced multi-task sampling:
        #   - MCQ (`mcq_task_prob`, default 0.25): all 7 industrial axes across source records
        #   - BBox (`bbox_task_prob`, default 0.20): BOTH anomalies (with bbox) AND normals (`none`)
        #   - 5-part open inspection report (remaining prob ~0.55): neutral + adversarial prompts
        u = r.random()
        if u < self.mcq_task_prob:
            variant = "mcq"
        elif u < self.mcq_task_prob + self.bbox_task_prob and ((not is_anom) or has_bbox):
            variant = "bbox_grounding"
        else:
            variant = "full_report"
        user_prompt, assistant_target = format_training_turn(
            rec,
            has_counterfactual=(cf_img is not None),
            task_variant=variant,
            rng=r,
            category_pool=self.category_pool,
            cf_summary_line=cf_summary_line,
        )
        return LoadedSample(
            record_id=str(rec.get("id", idx)),
            images=images,
            user_prompt=user_prompt,
            assistant_target=assistant_target,
            is_anomaly=is_anom,
            has_counterfactual=(cf_img is not None),
        )

    def close(self) -> None:
        for zf in self._zips.values():
            zf.close()
        self._zips.clear()
        self._zip_members.clear()
        if self._realiad_ds is not None:
            self._realiad_ds.close()


def _forward_und_sample(
    adapter: SenseNovaFixpointAdapter,
    backbone_runner: nn.Module,
    sample: LoadedSample,
    min_pixels: int = 384 * 384,
    max_pixels: int = 768 * 768,
    max_seq_len: int = 4096,
    system_message: str = UND_SYSTEM_PROMPT,
    IMG_START_TOKEN: str = "<img>",
    IMG_END_TOKEN: str = "</img>",
    IMG_CONTEXT_TOKEN: str = "<IMG_CONTEXT>",
) -> tuple[torch.Tensor, int]:
    """Encode `[ref, query, (optional counterfactual)] + prompt + assistant` and compute masked LM loss."""
    from sensenova_u1.models.neo_unify.conversation import get_conv_template
    from sensenova_u1.models.neo_unify.modeling_neo_chat import load_image_native
    from sensenova_u1.models.neo_unify.modeling_qwen3 import create_block_causal_mask

    m = adapter.model
    tok = adapter.tokenizer
    device = adapter.device
    dtype = adapter.dtype

    img_ctx_id = tok.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    img_start_id = tok.convert_tokens_to_ids(IMG_START_TOKEN)
    m.img_context_token_id = img_ctx_id
    m.img_start_token_id = img_start_id

    pixel_values_list, grid_hw_list = [], []
    per_img_max = min(max_pixels, (2048 * 2048) // max(1, len(sample.images)))
    per_img_min = min(min_pixels, per_img_max)
    for img in sample.images:
        pv, ghw = load_image_native(
            img.convert("RGB"),
            m.patch_size,
            m.downsample_ratio,
            min_pixels=per_img_min,
            max_pixels=per_img_max,
            upscale=False,
        )
        pixel_values_list.append(pv.to(device=device, dtype=dtype))
        grid_hw_list.append(ghw.to(device=device))
    pixel_values = torch.cat(pixel_values_list, dim=0)
    grid_hw = torch.cat(grid_hw_list, dim=0)

    template = get_conv_template(m.template)
    template.system_message = system_message
    template.append_message(template.roles[0], sample.user_prompt)
    template.append_message(template.roles[1], None)
    prompt_str = template.get_prompt()

    for i in range(grid_hw.shape[0]):
        n_tok = int(grid_hw[i, 0] * grid_hw[i, 1] * (m.downsample_ratio ** 2))
        img_toks = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * n_tok + IMG_END_TOKEN
        prompt_str = prompt_str.replace("<image>", img_toks, 1)

    resp_str = sample.assistant_target + template.sep
    prompt_ids = tok(prompt_str, return_tensors="pt")["input_ids"].to(device)
    resp_ids = tok(resp_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)

    # Truncate only response tail if total length exceeds max_seq_len (never truncate image tokens)
    max_resp = max(16, max_seq_len - prompt_ids.shape[1])
    if resp_ids.shape[1] > max_resp:
        resp_ids = resp_ids[:, :max_resp]

    input_ids, labels = build_masked_labels(
        prompt_ids, resp_ids, ignore_index=-100, img_context_token_id=img_ctx_id
    )

    indexes = m.get_thw_indexes(input_ids[0], grid_hw)
    attention_mask = {"full_attention": create_block_causal_mask(indexes[0]).to(device=device, dtype=dtype)}

    # Vision encoder & token embeddings are frozen; clone embeds before scatter so autograd is safe.
    with torch.no_grad():
        vit_embeds = m.extract_feature(pixel_values, grid_hw=grid_hw)
        input_embeds = m.language_model.get_input_embeddings()(input_ids).clone()
        B, N, C = input_embeds.shape
        flat_embeds = input_embeds.reshape(B * N, C)
        flat_ids = input_ids.reshape(B * N)
        selected = flat_ids == img_ctx_id
        if int(selected.sum().item()) != vit_embeds.reshape(-1, C).shape[0]:
            raise RuntimeError(
                f"Image token mismatch: {int(selected.sum().item())} slots vs {vit_embeds.reshape(-1, C).shape[0]} features"
            )
        flat_embeds[selected] = vit_embeds.reshape(-1, C).to(device=device, dtype=flat_embeds.dtype)
        input_embeds = flat_embeds.reshape(B, N, C)

    # Forward strictly through understanding pathway (image_gen_indicators=None -> forward_und)
    outputs = backbone_runner(
        inputs_embeds=input_embeds,
        indexes=indexes,
        attention_mask=attention_mask,
        use_cache=False,
    )
    hidden_states = outputs.last_hidden_state
    logits = m.language_model.lm_head(hidden_states)
    loss = compute_causal_lm_loss(logits, labels, ignore_index=-100)
    n_target_tokens = int((labels[:, 1:] != -100).sum().item())
    return loss, n_target_tokens


def _atomic_save_peft_adapter(peft_model: nn.Module, target_dir: Path) -> Path:
    """Atomically publish a PEFT `und_lora_adapter/` directory with a COMPLETE marker."""
    target_dir = Path(target_dir)
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = target_dir.parent / f".{target_dir.name}.tmp.{os.getpid()}"
    backup_dir = target_dir.parent / f".{target_dir.name}.old.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    peft_model.save_pretrained(tmp_dir)
    (tmp_dir / "COMPLETE").write_text("ok\n", encoding="utf-8")

    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    had_existing = target_dir.exists()
    if had_existing:
        os.replace(target_dir, backup_dir)
    try:
        os.replace(tmp_dir, target_dir)
    except Exception:
        if had_existing and backup_dir.exists() and not target_dir.exists():
            os.replace(backup_dir, target_dir)
        raise
    if backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)
    return target_dir


def _extract_trainable_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu()
        for k, v in module.named_parameters()
        if v.requires_grad
    }


def _load_trainable_state_dict(module: nn.Module, state: dict[str, torch.Tensor]) -> None:
    params = dict(module.named_parameters())
    missing = []
    for k, tensor in state.items():
        if k not in params:
            missing.append(k)
            continue
        with torch.no_grad():
            params[k].copy_(tensor.to(device=params[k].device, dtype=params[k].dtype))
    if missing:
        raise RuntimeError(f"Missing LoRA keys on resume: {missing[:5]}")


def _setup_ddp() -> tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def _cleanup_ddp() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--sensenova-repo", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, nargs="+", required=True)
    parser.add_argument("--realiad-root", type=Path, default=None)
    parser.add_argument("--variety-root", type=Path, default=None, help="Optional Real-IAD_Variety root dir")
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--counterfactual-dir", type=Path, default=None)
    parser.add_argument("--include-counterfactual-panel", action="store_true")
    parser.add_argument("--cf-evidence-dir", type=Path, default=None, help="Precomputed Stage-1 CGF .npz dir")
    parser.add_argument("--cf-evidence-prob", type=float, default=0.0, help="Probability of injecting Stage-1 CGF evidence + summary")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=25)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--bbox-task-prob", type=float, default=0.20)
    parser.add_argument("--mcq-task-prob", type=float, default=0.25)
    parser.add_argument("--min-pixels", type=int, default=384 * 384)
    parser.add_argument("--max-pixels", type=int, default=768 * 768)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--keep-ckpts", type=int, default=2)
    parser.add_argument("--resume", choices=("auto", "must", "never"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    rank, world_size, local_rank = _setup_ddp()
    is_main = rank == 0

    try:
        random.seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        torch.manual_seed(args.seed + rank)

        if is_main:
            args.out_dir.mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            dist.barrier()

        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        if is_main:
            print(f"[UND-LoRA] Loading SenseNova-U1.5 from {args.model_dir} (world_size={world_size}) ...", flush=True)

        adapter = SenseNovaFixpointAdapter(
            args.model_dir, args.sensenova_repo, device=device, dtype=torch.bfloat16
        )
        # Freeze entire unified model before attaching understanding-only LoRA
        for p in adapter.model.parameters():
            p.requires_grad_(False)

        peft_backbone = attach_und_lora(
            adapter.model.language_model.model,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
        )
        adapter.model.language_model.model = peft_backbone

        # Verify across the ENTIRE NEOChatModel that zero `_mot_gen` / `fm_modules` / `vision_model` params are trainable
        param_report = verify_und_only_trainable(adapter.model)
        if is_main:
            print(
                f"[UND-LoRA] Verified _und-only LoRA: {param_report['trainable_params']:,} / "
                f"{param_report['total_params']:,} params ({param_report['trainable_pct']:.3f}%), "
                f"_mot_gen trainable = {param_report['mot_gen_trainable_params']}, "
                f"modules = {len(param_report['matched_modules'])}",
                flush=True,
            )

        if args.grad_checkpointing and hasattr(peft_backbone, "gradient_checkpointing_enable"):
            peft_backbone.gradient_checkpointing_enable()

        backbone_runner: nn.Module = peft_backbone
        if world_size > 1:
            backbone_runner = DDP(
                peft_backbone,
                device_ids=[local_rank] if torch.cuda.is_available() else None,
                find_unused_parameters=False,
            )

        dataset = CounterfactualIADDataset(
            jsonl_paths=args.train_jsonl,
            realiad_root=args.realiad_root,
            variety_root=args.variety_root,
            image_root=args.image_root,
            counterfactual_dir=args.counterfactual_dir,
            include_counterfactual_panel=args.include_counterfactual_panel,
            cf_evidence_dir=args.cf_evidence_dir,
            cf_evidence_prob=args.cf_evidence_prob,
            bbox_task_prob=args.bbox_task_prob,
            mcq_task_prob=args.mcq_task_prob,
            seed=args.seed,
        )
        if is_main:
            print(f"[UND-LoRA] Loaded {len(dataset)} Counterfactual-IAD records.", flush=True)

        trainable_params = [p for p in peft_backbone.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

        start_step = 0
        cursor = 0
        ckpt_state = resume_or_start(args.out_dir, args.resume)
        if ckpt_state is not None:
            _load_trainable_state_dict(peft_backbone, ckpt_state["lora_state_dict"])
            optimizer.load_state_dict(ckpt_state["optimizer"])
            start_step = int(ckpt_state.get("step", 0))
            cursor = int(ckpt_state.get("cursor", start_step * args.grad_accum * world_size))
            if is_main:
                print(f"[UND-LoRA] Resumed from step={start_step} (cursor={cursor}, ckpt={find_latest(args.out_dir)})", flush=True)

        metrics_path = args.out_dir / "train_metrics.jsonl"
        order = list(range(len(dataset)))
        epoch = cursor // max(1, len(order))
        epoch_rng = random.Random(args.seed + epoch * 997)
        epoch_rng.shuffle(order)

        t_start = time.time()
        running_loss = 0.0
        running_toks = 0
        running_steps = 0

        for step in range(start_step + 1, args.max_steps + 1):
            lr_now = get_cosine_lr(
                step - 1, args.max_steps, args.warmup_steps, args.lr, args.min_lr_ratio
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            backbone_runner.train()
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_toks = 0

            for acc_i in range(args.grad_accum):
                global_sample_pos = cursor + acc_i * world_size + rank
                cur_epoch = global_sample_pos // len(order)
                if cur_epoch != epoch:
                    epoch = cur_epoch
                    epoch_rng = random.Random(args.seed + epoch * 997)
                    order = list(range(len(dataset)))
                    epoch_rng.shuffle(order)
                ds_idx = order[global_sample_pos % len(order)]

                sample_rng = random.Random(args.seed + global_sample_pos * 31)
                sample = dataset.load_sample(ds_idx, rng=sample_rng)

                # Use no_sync on intermediate grad-accum microsteps under DDP
                use_no_sync = world_size > 1 and (acc_i < args.grad_accum - 1)
                ctx = backbone_runner.no_sync() if use_no_sync else _NullContext()
                with ctx:
                    loss, n_toks = _forward_und_sample(
                        adapter=adapter,
                        backbone_runner=backbone_runner,
                        sample=sample,
                        min_pixels=args.min_pixels,
                        max_pixels=args.max_pixels,
                        max_seq_len=args.max_seq_len,
                    )
                    (loss / args.grad_accum).backward()

                step_loss += float(loss.item()) / args.grad_accum
                step_toks += n_toks

            cursor += args.grad_accum * world_size
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if world_size > 1:
                loss_t = torch.tensor([step_loss], device=device, dtype=torch.float32)
                dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
                step_loss = float(loss_t.item())

            running_loss += step_loss
            running_toks += step_toks
            running_steps += 1

            if is_main and (step % args.log_every == 0 or step == 1 or step == args.max_steps):
                avg_loss = running_loss / max(1, running_steps)
                elapsed = time.time() - t_start
                rec = {
                    "step": step,
                    "loss": round(avg_loss, 5),
                    "lr": lr_now,
                    "grad_norm": round(grad_norm, 4),
                    "target_tokens": running_toks,
                    "elapsed_s": round(elapsed, 1),
                }
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(
                    f"[UND-LoRA step {step:4d}/{args.max_steps}] ({elapsed:6.1f}s) "
                    f"loss={avg_loss:.4f} lr={lr_now:.2e} gnorm={grad_norm:.2f} toks={running_toks}",
                    flush=True,
                )
                running_loss = 0.0
                running_toks = 0
                running_steps = 0

            if step % args.save_every == 0 or step == args.max_steps:
                ckpt_dir = save_checkpoint(
                    args.out_dir,
                    step,
                    {
                        "lora_state_dict": _extract_trainable_state_dict(peft_backbone),
                        "optimizer": optimizer.state_dict(),
                        "cursor": cursor,
                        "param_report": param_report,
                        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    },
                    keep=args.keep_ckpts,
                )
                if is_main:
                    _atomic_save_peft_adapter(peft_backbone, ckpt_dir / "und_lora_adapter")
                    _atomic_save_peft_adapter(peft_backbone, args.out_dir / "und_lora_adapter")
                    print(
                        f"[UND-LoRA] Saved atomic checkpoint step={step} -> {args.out_dir / 'und_lora_adapter'}",
                        flush=True,
                    )
                if world_size > 1:
                    dist.barrier()

        dataset.close()
        if is_main:
            print(f"[UND-LoRA] Finished {args.max_steps} steps in {time.time() - t_start:.1f}s.", flush=True)
        return 0
    finally:
        _cleanup_ddp()


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
