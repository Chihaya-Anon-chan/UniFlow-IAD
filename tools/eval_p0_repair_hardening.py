#!/usr/bin/env python3
"""ICML 2027 Rebuttal P0 Hardening Suite for UniFlow-IAD Autonomous Closed-Loop Repair.

Directly closes BOTH blind reviewers' Major Weakness #1 on the EXACT 120 real multi-defect
industrial images (`60 MVTec-AD + 60 VisA`, 100% box-locked to `autonomous_closed_loop_*.json`):

  1. Multi-Detector Frozen Re-Inspection (3 completely distinct pretrained vision families):
     - `dinov2_l`        : Self-supervised ViT-L/14 (`facebook/dinov2-large`, 518px, layers 6,12,18,24)
     - `patchcore_wrn50` : Supervised ImageNet-1K CNN (`torchvision wide_resnet50_2`, 384px,
                           PatchCore layer2+layer3 3x3 avg-pooled L2-normalized k-NN)
     - `clip_vitl14_336` : Language-image contrastive ViT-L/14@336 (`openai/ViT-L-14-336px.pt`,
                           336px, pure-PyTorch multi-layer spatial patch k-NN on layers 6,12,18,24)

  2. Complete 2x2 Reciprocal Swap Attribution (7 Arms):
     - `champion_auto`       : Locked Champion 20-step ODE on Champion's exact autonomous box
     - `champion_placebo`    : Locked Champion 20-step ODE on exact pixel-area-matched disjoint placebo box
     - `base_same_box`       : Untrained Base 20-step ODE on Champion's exact snapped box & seed
     - `base_auto`           : Untrained Base 20-step ODE on Base's exact autonomous box & seed
     - `uniflow_on_base_box` : NEW RECIPROCAL SWAP — Locked Champion 20-step ODE on Base's exact
                               snapped box & seed (when Base emits no box: 0% supp, 100% ret)
     - `ref_copy_same_box`   : Non-generative reference coordinate paste on Champion's feathered support
     - `telea_same_box`      : Non-generative OpenCV Telea inpaint on Champion's feathered support

  3. Position-Debiased Double-Blind VLM-as-a-Judge (`Qwen/Qwen3.5-9B`, Non-Thinking greedy):
     - Evaluates BOTH `(A, B)` and `(B, A)` orders on 2x3 full + 2.5x-zoom composite panels
       (accompanied by the 1-shot normal reference) across 5 matchups:
         1. `champion_auto` vs `champion_placebo`    (n=107 valid boxes)
         2. `champion_auto` vs `ref_copy_same_box`   (n=107 valid boxes)
         3. `champion_auto` vs `telea_same_box`      (n=107 valid boxes)
         4. `champion_auto` vs `base_same_box`       (n=107 valid boxes)
         5. `champion_auto` vs `base_auto`           (n=120 all + n=76 shared-valid-box breakdown)
     - Strict Consistent Win requires winning BOTH `(M1, M2)` and `(M2, M1)` orders; reports exact
       two-sided binomial sign-test p-values, raw order-averaged win rates, and quality sub-scores.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from iadu.fixpoint.fast_cgf import DEFAULT_PROMPT_NORM
from iadu.fixpoint.radio_comparator import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    FrozenGeometricRuler,
    GeometricResidual,
    _compare_grids_with_bank,
    _encode_bank_from_grids,
)
from tools.eval_heldout_suite import (
    ZipImageStore,
    _pil_to_unit_tensor,
    assert_heldout_final_allowed,
    load_peft_or_s1_checkpoint,
)
from tools.eval_self_diagnosis_repair_closed_loop import (
    _select_stratified_candidates,
    _summarize_autonomous_arm,
    apply_feathered_local_editor,
    box_norm_to_support_mask,
    compute_adapter_sha256,
    compute_paired_stats_exact,
    find_exact_pixel_placebo_support,
    score_single_edit_with_frozen_ruler,
    select_target_box_and_component,
)
from tools.eval_signed_direction_ablation import (
    DEFAULT_DINOV2_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_MVTEC_ZIP,
    DEFAULT_SENSENOVA_REPO,
    DEFAULT_VISA_ZIP,
)

# ---------------------------------------------------------------------------
# Locked Model & Data Defaults
# ---------------------------------------------------------------------------

DEFAULT_CHAMPION_ADAPTER = Path("checkpoints/uniflow_iad_stage2_lora")
DEFAULT_WRN50_DIR = Path("models/torchvision/wide_resnet50_2_tv_in1k")
DEFAULT_CLIP_PATH = Path("models/openai/ViT-L-14-336px.pt")
DEFAULT_QWEN35_DIR = Path("models/Qwen/Qwen3.5-9B")
DEFAULT_CLOSED_LOOP_DIR = Path("work/eval_benchmarks/repair_closed_loop")
DEFAULT_IMG_ROOT = Path("work/p0_imgs")
DEFAULT_OUT_DIR = Path("work/eval_benchmarks/repair_controls")

ALL_7_ARMS: tuple[str, ...] = (
    "champion_auto",
    "champion_placebo",
    "base_same_box",
    "base_auto",
    "uniflow_on_base_box",
    "ref_copy_same_box",
    "telea_same_box",
)

DETECTOR_NAMES: tuple[str, ...] = (
    "dinov2_l",
    "patchcore_wrn50",
    "clip_vitl14_336",
)

KEY_PAIRED_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("base_same_box", "base_auto"),
    ("champion_auto", "uniflow_on_base_box"),
    ("champion_auto", "base_same_box"),
    ("uniflow_on_base_box", "base_auto"),
    ("champion_auto", "champion_placebo"),
    ("champion_auto", "ref_copy_same_box"),
    ("champion_auto", "telea_same_box"),
    ("champion_auto", "base_auto"),
    ("uniflow_on_base_box", "champion_placebo"),
)

VLM_MATCHUPS: tuple[tuple[str, str, str, str], ...] = (
    # (matchup_id, arm1, arm2, scope)
    ("champion_auto_vs_champion_placebo", "champion_auto", "champion_placebo", "champ_valid_box"),
    ("champion_auto_vs_ref_copy_same_box", "champion_auto", "ref_copy_same_box", "champ_valid_box"),
    ("champion_auto_vs_telea_same_box", "champion_auto", "telea_same_box", "champ_valid_box"),
    ("champion_auto_vs_base_same_box", "champion_auto", "base_same_box", "champ_valid_box"),
    ("champion_auto_vs_base_auto", "champion_auto", "base_auto", "all_120"),
)

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


# ---------------------------------------------------------------------------
# Atomic IO & Geometry Helpers
# ---------------------------------------------------------------------------


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def snap_box_to_grid(box_norm: Sequence[float], grid_size: int = 64) -> list[float]:
    """Exact same 64x64 integer snapping as `box_norm_to_support_mask` and `find_exact_pixel_placebo_support`."""
    g = int(grid_size)
    x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in box_norm]
    ix1 = max(0, min(g - 1, int(math.floor(x1 * g))))
    iy1 = max(0, min(g - 1, int(math.floor(y1 * g))))
    ix2 = max(ix1 + 1, min(g, int(math.ceil(x2 * g))))
    iy2 = max(iy1 + 1, min(g, int(math.ceil(y2 * g))))
    return [
        round(ix1 / float(g), 6),
        round(iy1 / float(g), 6),
        round(ix2 / float(g), 6),
        round(iy2 / float(g), 6),
    ]


def precompute_cat_ref_manifest(
    candidates: Sequence[tuple[str, Any, list[dict[str, Any]], list[Any]]],
    *,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Reproduce the EXACT `cat_ref_manifest` from `evaluate_autonomous_stage1_champion_and_simple`.

    MUST run over the full 60-sample `candidates` list BEFORE sharding so every GPU shard draws
    the 100% identical `(ref_member, bank_members)` per category as the locked Table 8 run.
    """
    rng = np.random.default_rng(int(seed))
    manifest: dict[str, dict[str, Any]] = {}
    for cat, _s, _comps, train_good in candidates:
        if cat in manifest:
            continue
        ref_idx = int(rng.integers(0, len(train_good)))
        ref_s = train_good[ref_idx]
        bank_n = min(4, len(train_good))
        bank_idx = rng.choice(len(train_good), size=bank_n, replace=False)
        bank_members = [train_good[int(i)].image_member for i in bank_idx]
        manifest[cat] = {
            "ref_member": ref_s.image_member,
            "bank_members": bank_members,
        }
    return manifest


# ---------------------------------------------------------------------------
# Independent Frozen Visual Detectors (#2: PatchCore WRN50, #3: OpenAI CLIP)
# ---------------------------------------------------------------------------


class PatchCoreWRN50Ruler(nn.Module):
    """Frozen ImageNet-1K WideResNet50-2 PatchCore k-NN detector (Roth et al., CVPR 2022).

    Completely different architecture (supervised CNN) & pretraining (ImageNet-1K) vs DINOv2-L.
    Extracts `layer2` (512-d) + `layer3` (1024-d), applies PatchCore's 3x3 stride-1 avg-pool
    local neighborhood aggregation to each stage, upsamples `layer3` to `layer2` resolution,
    L2-normalizes each stage before concatenation and after concatenation -> `[B, 1536, H/8, W/8]`.
    """

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_WRN50_DIR,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        import safetensors.torch
        import torchvision.models as tvm

        self.kind = "patchcore_wrn50"
        self.device = str(device)
        self.dtype = dtype
        self.input_size = 384

        p = Path(model_dir)
        sf_path = p if p.is_file() else (p / "model.safetensors")
        if not sf_path.is_file():
            raise FileNotFoundError(f"WideResNet50-2 weights not found at {sf_path}")

        backbone = tvm.wide_resnet50_2(weights=None)
        sd = safetensors.torch.load_file(str(sf_path), device="cpu")
        backbone.load_state_dict(sd, strict=True)
        backbone.eval().requires_grad_(False)
        self.backbone = backbone

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))
        self.to(device=self.device)
        # Keep CNN in target dtype on GPU (bf16/fp32) while keeping mean/std in fp32 for safe norm
        self.backbone.to(device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def extract_patch_grid(self, images: torch.Tensor) -> list[torch.Tensor]:
        """Extract single fused `[B, 1536, H/8, W/8]` L2-normalized PatchCore feature grid."""
        x = images.to(device=self.device, dtype=torch.float32)
        if x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        x = ((x - self.mean) / self.std).to(dtype=self.dtype)

        m = self.backbone
        h = m.conv1(x)
        h = m.bn1(h)
        h = m.relu(h)
        h = m.maxpool(h)
        h = m.layer1(h)
        f2 = m.layer2(h)  # [B, 512, 48, 48] at 384px
        f3 = m.layer3(f2)  # [B, 1024, 24, 24] at 384px

        p2 = F.avg_pool2d(f2.float(), kernel_size=3, stride=1, padding=1)
        p3 = F.avg_pool2d(f3.float(), kernel_size=3, stride=1, padding=1)
        p3_up = F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False)

        p2_n = F.normalize(p2, dim=1)
        p3_n = F.normalize(p3_up, dim=1)
        fused = F.normalize(torch.cat([p2_n, p3_n], dim=1), dim=1)
        return [fused]

    @torch.no_grad()
    def encode_reference_bank(
        self,
        ref_images: torch.Tensor,
        ref_ids: Sequence[int] | None = None,
    ) -> list[torch.Tensor]:
        return _encode_bank_from_grids(self.extract_patch_grid(ref_images), ref_ids=ref_ids)

    @torch.no_grad()
    def compare_with_bank(
        self,
        query_images: torch.Tensor,
        ref_bank: list[torch.Tensor],
        topk: int = 1,
        pos_gamma: float = 0.0,
    ) -> GeometricResidual:
        return _compare_grids_with_bank(self.extract_patch_grid(query_images), ref_bank, topk=topk, pos_gamma=pos_gamma)


class _QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class _CLIPResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=False)
        self.ln_1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            OrderedDict([
                ("c_fc", nn.Linear(d_model, d_model * 4)),
                ("gelu", _QuickGELU()),
                ("c_proj", nn.Linear(d_model * 4, d_model)),
            ])
        )
        self.ln_2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln_1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x


class OpenAICLIPViTSpatialRuler(nn.Module):
    """Frozen OpenAI CLIP ViT-L/14@336 spatial patch-token k-NN detector.

    Loads exact weights from OpenAI's TorchScript `ViT-L-14-336px.pt` via `state_dict()` into a clean
    pure-PyTorch ViT module (avoiding OpenAI TorchScript's hardcoded `cuda:0` / fp16 trace) and
    extracts L2-normalized 24x24 spatial patch tokens at layers `(6, 12, 18, 24)`.
    """

    def __init__(
        self,
        clip_pt_path: Path | str = DEFAULT_CLIP_PATH,
        *,
        layers: tuple[int, ...] = (6, 12, 18, 24),
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.kind = "clip_vitl14_336"
        self.device = str(device)
        self.dtype = dtype
        self.layers = tuple(int(i) for i in layers)

        p = Path(clip_pt_path)
        if not p.is_file():
            raise FileNotFoundError(f"OpenAI CLIP checkpoint not found at {p}")

        jit_model = torch.jit.load(str(p), map_location="cpu")
        full_sd = jit_model.state_dict()
        del jit_model

        width = int(full_sd["visual.conv1.weight"].shape[0])
        patch_size = int(full_sd["visual.conv1.weight"].shape[2])
        n_pos = int(full_sd["visual.positional_embedding"].shape[0])
        grid_size = int(round((n_pos - 1) ** 0.5))
        if grid_size * grid_size + 1 != n_pos:
            raise ValueError(f"Unexpected CLIP positional_embedding shape: {full_sd['visual.positional_embedding'].shape}")
        n_layers = len({
            int(k.split(".")[3])
            for k in full_sd
            if k.startswith("visual.transformer.resblocks.")
        })
        n_heads = width // 64

        self.width = width
        self.patch_size = patch_size
        self.grid_size = grid_size
        self.input_size = grid_size * patch_size  # 24 * 14 = 336

        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size, bias=False)
        self.class_embedding = nn.Parameter(torch.empty(width))
        self.positional_embedding = nn.Parameter(torch.empty(n_pos, width))
        self.ln_pre = nn.LayerNorm(width)
        self.resblocks = nn.ModuleList([_CLIPResidualAttentionBlock(width, n_heads) for _ in range(n_layers)])
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(torch.empty_like(full_sd["visual.proj"].float()))

        # Map TorchScript `visual.*` keys -> pure PyTorch module keys
        vis_sd: dict[str, torch.Tensor] = {}
        for k, v in full_sd.items():
            if not k.startswith("visual."):
                continue
            sub = k[len("visual."):]
            if sub.startswith("transformer.resblocks."):
                sub = sub[len("transformer."):]
            vis_sd[sub] = v.float()
        del full_sd

        self.load_state_dict(vis_sd, strict=True)
        self.eval().requires_grad_(False)

        self.register_buffer("mean", torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1))
        self.to(device=self.device, dtype=self.dtype)
        # Keep mean/std in fp32 for accurate normalization
        self.mean = self.mean.float()
        self.std = self.std.float()

    @torch.no_grad()
    def _forward_tokens(self, images: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        x = images.to(device=self.device, dtype=torch.float32)
        if x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bicubic", align_corners=False)
        x = ((x - self.mean) / self.std).to(dtype=self.dtype)

        x = self.conv1(x)  # [B, D, G, G]
        b, d, gh, gw = x.shape
        x = x.reshape(b, d, gh * gw).permute(0, 2, 1)  # [B, G*G, D]
        cls_tok = self.class_embedding.to(dtype=x.dtype).view(1, 1, d).expand(b, 1, d)
        x = torch.cat([cls_tok, x], dim=1)  # [B, 1+G*G, D]
        x = x + self.positional_embedding.to(dtype=x.dtype)
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2).contiguous()  # [L, B, D]

        n_blocks = len(self.resblocks)
        target_set = set(self.layers)
        grids: list[torch.Tensor] = []
        for bi, blk in enumerate(self.resblocks, start=1):
            x = blk(x)
            if bi in target_set:
                spatial = x[1:, :, :].permute(1, 0, 2)  # [B, G*G, D]
                if bi == n_blocks:
                    spatial = self.ln_post(spatial)
                spatial_n = F.normalize(spatial.float(), dim=-1)
                grids.append(spatial_n.transpose(1, 2).reshape(b, d, gh, gw))

        cls_out = self.ln_post(x[0, :, :]) @ self.proj.to(dtype=x.dtype)
        return grids, cls_out.float()

    @torch.no_grad()
    def extract_patch_grid(self, images: torch.Tensor) -> list[torch.Tensor]:
        grids, _ = self._forward_tokens(images)
        return grids

    @torch.no_grad()
    def encode_reference_bank(
        self,
        ref_images: torch.Tensor,
        ref_ids: Sequence[int] | None = None,
    ) -> list[torch.Tensor]:
        return _encode_bank_from_grids(self.extract_patch_grid(ref_images), ref_ids=ref_ids)

    @torch.no_grad()
    def compare_with_bank(
        self,
        query_images: torch.Tensor,
        ref_bank: list[torch.Tensor],
        topk: int = 1,
        pos_gamma: float = 0.0,
    ) -> GeometricResidual:
        return _compare_grids_with_bank(self.extract_patch_grid(query_images), ref_bank, topk=topk, pos_gamma=pos_gamma)


# ---------------------------------------------------------------------------
# Phase 1: Sharded Generation (7 Arms) + Save 512x512 Images + 3-Detector Eval
# ---------------------------------------------------------------------------


def _load_locked_boxes_by_id(locked_json: Path) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Extract exact locked `sample_ids` and per-ID Champion/Placebo/Base box info from Table-8 JSON."""
    data = json.loads(locked_json.read_text(encoding="utf-8"))
    sample_ids = list(data["sample_ids"])
    arms = data["per_arm_rows"]
    ch_map = {r["id"]: r for r in arms["champion_auto"]}
    pl_map = {r["id"]: r for r in arms["champion_placebo"]}
    ba_map = {r["id"]: r for r in arms["base_auto"]}

    locked: dict[str, dict[str, Any]] = {}
    for sid in sample_ids:
        cr = ch_map[sid]
        pr = pl_map[sid]
        br = ba_map[sid]
        locked[sid] = {
            "champ_has_box": bool(cr.get("has_box", False)),
            "champ_target_box": cr.get("target_box"),
            "champ_target_box_snapped": cr.get("target_box_snapped"),
            "champ_diag_iou0": bool(cr.get("diagnosis_hit_iou0", False)),
            "champ_diag_iou50": bool(cr.get("diagnosis_hit_iou50", False)),
            "champ_target_box_iou": float(cr.get("target_box_iou", 0.0)),
            "champ_orig_target_score_ref": cr.get("orig_target_score"),
            "champ_supp_ref": float(cr.get("target_suppression_pct", 0.0)),
            "placebo_box_norm": pr.get("placebo_box_norm"),
            "exact_pixel_area_match": bool(pr.get("exact_pixel_area_match", False)),
            "strictly_disjoint": bool(pr.get("strictly_disjoint", False)),
            "base_has_box": bool(br.get("has_box", False)),
            "base_target_box": br.get("target_box"),
            "base_diag_iou0": bool(br.get("diagnosis_hit_iou0", False)),
            "base_diag_iou50": bool(br.get("diagnosis_hit_iou50", False)),
            "base_target_box_iou": float(br.get("target_box_iou", 0.0)),
            "base_supp_ref": float(br.get("target_suppression_pct", 0.0)),
        }
    return sample_ids, locked


def _save_512_rgb(im: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC).save(path, format="PNG")


def _zero_box_row(
    *,
    sid: str,
    idx: int,
    cat: str,
    num_comps: int,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": sid,
        "idx": int(idx),
        "category": cat,
        "num_gt_components": int(num_comps),
        "has_box": False,
        "target_suppression_pct": 0.0,
        "has_non_target_defects": bool(num_comps >= 2),
        "non_target_retention_pct": 100.0 if num_comps >= 2 else None,
        "exterior_psnr_db": None,
    }
    if extra:
        row.update(extra)
    return row


@torch.no_grad()
def run_phase1_shard(args: argparse.Namespace) -> dict[str, Any]:
    """Generate all 7 arms for one dataset shard, save 512x512 PNGs, and score with all 3 frozen detectors."""
    from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter

    t0 = time.time()
    dataset_name = str(args.dataset)
    zip_path = args.mvtec_zip if dataset_name == "mvtec_ad" else args.visa_zip
    locked_json = args.locked_closed_loop_json or (DEFAULT_CLOSED_LOOP_DIR / f"autonomous_closed_loop_{dataset_name}.json")
    if not locked_json.is_file():
        raise FileNotFoundError(f"Locked autonomous closed-loop JSON not found: {locked_json}")

    sample_ids, locked_by_id = _load_locked_boxes_by_id(locked_json)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen_dtype = torch.bfloat16 if device == "cuda" else torch.float32

    # 1. Load exact 60 candidates and precompute full-cohort `cat_ref_manifest` BEFORE sharding
    shard_items: list[dict[str, Any]] = []
    cat_bank_pils: dict[str, list[Image.Image]] = {}
    with ZipImageStore() as store:
        candidates, _ = _select_stratified_candidates(
            dataset_name=dataset_name,
            zip_path=zip_path,
            store=store,
            eval_size=int(args.eval_size),
            min_comp_area_px=int(args.min_comp_area_px),
            max_samples=len(sample_ids),
            allowed_ids=sample_ids,
        )
        if len(candidates) != len(sample_ids):
            raise RuntimeError(f"Expected {len(sample_ids)} candidates for {dataset_name}, got {len(candidates)}")

        cat_ref_manifest = precompute_cat_ref_manifest(candidates, seed=int(args.seed))
        my_indices = [i for i in range(len(candidates)) if (i % int(args.num_shards)) == int(args.shard_id)]
        print(
            f"[phase1:{dataset_name}:s{args.shard_id}/{args.num_shards}] "
            f"Locked {len(candidates)} samples, running {len(my_indices)} shard items on {device}",
            flush=True,
        )

        # Load PILs, masks, and exact box supports for this shard's items
        for idx in my_indices:
            cat, s, comps, _train_good = candidates[idx]
            sid = f"{dataset_name}::{cat}::{s.image_member}"
            lk = locked_by_id[sid]
            ode_seed = int(args.seed) + idx * 13

            ref_member = cat_ref_manifest[cat]["ref_member"]
            ref_pil = store.read_pil(s.zip_path, ref_member).convert("RGB")
            query_pil = store.read_pil(s.zip_path, s.image_member).convert("RGB")
            if cat not in cat_bank_pils:
                cat_bank_pils[cat] = [
                    store.read_pil(s.zip_path, bm).convert("RGB")
                    for bm in cat_ref_manifest[cat]["bank_members"]
                ]

            full_mask_hw = np.logical_or.reduce([c["mask"] for c in comps]).astype(bool)

            # Champion box & exact-pixel placebo support (verified 100% against locked JSON)
            champ_info: dict[str, Any] = {"has_box": False}
            if lk["champ_has_box"]:
                b_ch = list(lk["champ_target_box"])
                sel_ch = select_target_box_and_component([b_ch], comps, selection_mode="first_pred")
                c_idx_ch = int(sel_ch["target_comp_idx"]) if sel_ch["target_comp_idx"] is not None else 0
                c_tgt_ch = comps[c_idx_ch]["mask"]
                oth_ch = [c for ci, c in enumerate(comps) if ci != c_idx_ch]
                oth_mask_ch = np.logical_or.reduce([c["mask"] for c in oth_ch]) if oth_ch else None
                oth_boxes_ch = [c["bbox_norm"] for c in oth_ch]

                pla_info = find_exact_pixel_placebo_support(
                    b_ch, forbidden_boxes_norm=oth_boxes_ch, grid_size=64, seed=int(args.seed) + idx
                )
                if lk["champ_target_box_snapped"] and pla_info["target_box_snapped"] != lk["champ_target_box_snapped"]:
                    raise RuntimeError(
                        f"Snapped box mismatch for {sid}: {pla_info['target_box_snapped']} vs {lk['champ_target_box_snapped']}"
                    )
                if lk["placebo_box_norm"] and pla_info["placebo_box_norm"] != lk["placebo_box_norm"]:
                    raise RuntimeError(
                        f"Placebo box mismatch for {sid}: {pla_info['placebo_box_norm']} vs {lk['placebo_box_norm']}"
                    )
                champ_info = {
                    "has_box": True,
                    "target_box": b_ch,
                    "target_box_snapped": pla_info["target_box_snapped"],
                    "target_comp_idx": c_idx_ch,
                    "target_mask_hw": c_tgt_ch,
                    "other_mask_hw": oth_mask_ch,
                    "sup_target": pla_info["target_mask_64"],
                    "sup_placebo": pla_info["placebo_mask_64"],
                    "placebo_box_norm": pla_info["placebo_box_norm"],
                    "target_px_64": pla_info["target_px"],
                    "placebo_px_64": pla_info["placebo_px"],
                    "exact_pixel_area_match": pla_info["exact_pixel_area_match"],
                    "strictly_disjoint": pla_info["strictly_disjoint"],
                }

            # Base box support (for BOTH `base_auto` and reciprocal swap `uniflow_on_base_box`)
            base_info: dict[str, Any] = {"has_box": False}
            if lk["base_has_box"]:
                b_ba = list(lk["base_target_box"])
                sel_ba = select_target_box_and_component([b_ba], comps, selection_mode="first_pred")
                c_idx_ba = int(sel_ba["target_comp_idx"]) if sel_ba["target_comp_idx"] is not None else 0
                c_tgt_ba = comps[c_idx_ba]["mask"]
                oth_ba = [c for ci, c in enumerate(comps) if ci != c_idx_ba]
                oth_mask_ba = np.logical_or.reduce([c["mask"] for c in oth_ba]) if oth_ba else None
                sup_ba = box_norm_to_support_mask(b_ba, 64, 64)
                b_ba_snap = snap_box_to_grid(b_ba, 64)
                base_info = {
                    "has_box": True,
                    "target_box": b_ba,
                    "target_box_snapped": b_ba_snap,
                    "target_comp_idx": c_idx_ba,
                    "target_mask_hw": c_tgt_ba,
                    "other_mask_hw": oth_mask_ba,
                    "sup_target": sup_ba,
                    "target_px_64": int(sup_ba.sum().item()),
                }

            shard_items.append({
                "idx": idx,
                "id": sid,
                "dataset": dataset_name,
                "category": cat,
                "image_member": s.image_member,
                "ref_member": ref_member,
                "ode_seed": ode_seed,
                "comps": comps,
                "full_mask_hw": full_mask_hw,
                "query_pil": query_pil,
                "ref_pil": ref_pil,
                "locked": lk,
                "champ": champ_info,
                "base": base_info,
                "arm_pils": {},  # arm_name -> raw PIL returned by ODE / local editor (or None if no box)
            })

    # 2. Pass A — Locked Champion (`merge_peft=True`):
    #    Runs `champion_auto`, `champion_placebo`, `uniflow_on_base_box`, plus non-gen `ref_copy_same_box` & `telea_same_box`
    print(f"[phase1:{dataset_name}:s{args.shard_id}] Pass A: Loading Locked Champion ({args.champion_adapter})", flush=True)
    champ_adapter = SenseNovaFixpointAdapter(
        model_dir=args.model_dir,
        sensenova_repo=args.sensenova_repo,
        device=device,
        dtype=gen_dtype,
    )
    _, champ_meta = load_peft_or_s1_checkpoint(
        adapter=champ_adapter,
        ckpt_dir=None,
        device=device,
        peft_adapter=args.champion_adapter,
        merge_peft=True,
        allow_untrained_base=False,
    )
    champ_meta = dict(champ_meta)
    champ_meta["adapter_sha256"] = compute_adapter_sha256(args.champion_adapter)

    for k_i, item in enumerate(shard_items):
        q_pil = item["query_pil"]
        r_pil = item["ref_pil"]
        ode_seed = item["ode_seed"]
        if item["champ"]["has_box"]:
            item["arm_pils"]["champion_auto"] = champ_adapter.sample_zero_drift_pil(
                query_img=q_pil,
                ref_imgs=[r_pil],
                support_mask=item["champ"]["sup_target"],
                prompt=DEFAULT_PROMPT_NORM,
                num_steps=int(args.ode_steps),
                cfg_scale=float(args.cfg_scale),
                target_pixels=int(args.target_pixels),
                seed=ode_seed,
                disable_adapter_for_null=False,
                unclamped=False,
                feather_px=int(args.feather_px),
                same_weight_keep=True,
                null_drop_refs=True,
            )
            item["arm_pils"]["champion_placebo"] = champ_adapter.sample_zero_drift_pil(
                query_img=q_pil,
                ref_imgs=[r_pil],
                support_mask=item["champ"]["sup_placebo"],
                prompt=DEFAULT_PROMPT_NORM,
                num_steps=int(args.ode_steps),
                cfg_scale=float(args.cfg_scale),
                target_pixels=int(args.target_pixels),
                seed=ode_seed,
                disable_adapter_for_null=False,
                unclamped=False,
                feather_px=int(args.feather_px),
                same_weight_keep=True,
                null_drop_refs=True,
            )
            item["arm_pils"]["ref_copy_same_box"] = apply_feathered_local_editor(
                q_pil, r_pil, item["champ"]["sup_target"], "ref_copy", feather_px=int(args.feather_px)
            )
            item["arm_pils"]["telea_same_box"] = apply_feathered_local_editor(
                q_pil, r_pil, item["champ"]["sup_target"], "telea", feather_px=int(args.feather_px)
            )
        if item["base"]["has_box"]:
            # RECIPROCAL SWAP: Locked Champion 20-step ODE on Base's exact snapped box & seed!
            item["arm_pils"]["uniflow_on_base_box"] = champ_adapter.sample_zero_drift_pil(
                query_img=q_pil,
                ref_imgs=[r_pil],
                support_mask=item["base"]["sup_target"],
                prompt=DEFAULT_PROMPT_NORM,
                num_steps=int(args.ode_steps),
                cfg_scale=float(args.cfg_scale),
                target_pixels=int(args.target_pixels),
                seed=ode_seed,
                disable_adapter_for_null=False,
                unclamped=False,
                feather_px=int(args.feather_px),
                same_weight_keep=True,
                null_drop_refs=True,
            )
        if (k_i + 1) % 5 == 0 or (k_i + 1) == len(shard_items):
            print(
                f"[phase1:{dataset_name}:s{args.shard_id}] Pass A (Champion): {k_i + 1}/{len(shard_items)} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

    del champ_adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Pass B — Untrained Base SenseNova-U1.5:
    #    Runs `base_same_box` (Base ODE on Champion's box) and `base_auto` (Base ODE on Base's box)
    print(f"[phase1:{dataset_name}:s{args.shard_id}] Pass B: Loading Untrained Base SenseNova-U1.5", flush=True)
    base_adapter = SenseNovaFixpointAdapter(
        model_dir=args.model_dir,
        sensenova_repo=args.sensenova_repo,
        device=device,
        dtype=gen_dtype,
    )
    _, base_meta = load_peft_or_s1_checkpoint(
        adapter=base_adapter,
        ckpt_dir=None,
        device=device,
        peft_adapter=None,
        merge_peft=False,
        allow_untrained_base=True,
    )

    for k_i, item in enumerate(shard_items):
        q_pil = item["query_pil"]
        r_pil = item["ref_pil"]
        ode_seed = item["ode_seed"]
        if item["champ"]["has_box"]:
            item["arm_pils"]["base_same_box"] = base_adapter.sample_zero_drift_pil(
                query_img=q_pil,
                ref_imgs=[r_pil],
                support_mask=item["champ"]["sup_target"],
                prompt=DEFAULT_PROMPT_NORM,
                num_steps=int(args.ode_steps),
                cfg_scale=float(args.cfg_scale),
                target_pixels=int(args.target_pixels),
                seed=ode_seed,
                disable_adapter_for_null=False,
                unclamped=False,
                feather_px=int(args.feather_px),
                same_weight_keep=True,
                null_drop_refs=True,
            )
        if item["base"]["has_box"]:
            item["arm_pils"]["base_auto"] = base_adapter.sample_zero_drift_pil(
                query_img=q_pil,
                ref_imgs=[r_pil],
                support_mask=item["base"]["sup_target"],
                prompt=DEFAULT_PROMPT_NORM,
                num_steps=int(args.ode_steps),
                cfg_scale=float(args.cfg_scale),
                target_pixels=int(args.target_pixels),
                seed=ode_seed,
                disable_adapter_for_null=False,
                unclamped=False,
                feather_px=int(args.feather_px),
                same_weight_keep=True,
                null_drop_refs=True,
            )
        if (k_i + 1) % 5 == 0 or (k_i + 1) == len(shard_items):
            print(
                f"[phase1:{dataset_name}:s{args.shard_id}] Pass B (Base): {k_i + 1}/{len(shard_items)} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

    del base_adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Save 512x512 RGB images + mask.npy + meta.json for ALL 7 arms to `{img_root}/{dataset}/{idx:03d}/`
    img_root = Path(args.img_root)
    for item in shard_items:
        sample_dir = img_root / dataset_name / f"{item['idx']:03d}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        _save_512_rgb(item["query_pil"], sample_dir / "query.png")
        _save_512_rgb(item["ref_pil"], sample_dir / "ref.png")
        np.save(sample_dir / "mask.npy", item["full_mask_hw"])

        arm_has_box: dict[str, bool] = {}
        for ak in ALL_7_ARMS:
            ed_pil = item["arm_pils"].get(ak)
            arm_has_box[ak] = ed_pil is not None
            _save_512_rgb(ed_pil if ed_pil is not None else item["query_pil"], sample_dir / f"{ak}.png")

        meta_payload = {
            "id": item["id"],
            "dataset": dataset_name,
            "idx": int(item["idx"]),
            "category": item["category"],
            "image_member": item["image_member"],
            "ref_member": item["ref_member"],
            "ode_seed": int(item["ode_seed"]),
            "num_gt_components": len(item["comps"]),
            "gt_component_boxes": [c["bbox_norm"] for c in item["comps"]],
            "champ_has_box": bool(item["champ"]["has_box"]),
            "champ_target_box": item["champ"].get("target_box"),
            "champ_target_box_snapped": item["champ"].get("target_box_snapped"),
            "champ_target_comp_idx": item["champ"].get("target_comp_idx"),
            "placebo_box_norm": item["champ"].get("placebo_box_norm"),
            "base_has_box": bool(item["base"]["has_box"]),
            "base_target_box": item["base"].get("target_box"),
            "base_target_box_snapped": item["base"].get("target_box_snapped"),
            "base_target_comp_idx": item["base"].get("target_comp_idx"),
            "arm_has_box": arm_has_box,
        }
        atomic_write_json(sample_dir / "meta.json", meta_payload)

    # 5. Pass C — Score ALL 7 arms across THREE independent frozen visual detectors
    print(f"[phase1:{dataset_name}:s{args.shard_id}] Pass C: Scoring with 3 frozen detectors", flush=True)
    detectors_spec: list[tuple[str, Any, int]] = [
        (
            "dinov2_l",
            FrozenGeometricRuler("dinov2", args.dinov2_path, layers=(6, 12, 18, 24), device=device, dtype=gen_dtype),
            int(args.ruler_size),
        ),
        (
            "patchcore_wrn50",
            PatchCoreWRN50Ruler(args.wrn50_dir, device=device, dtype=gen_dtype),
            384,
        ),
        (
            "clip_vitl14_336",
            OpenAICLIPViTSpatialRuler(args.clip_path, layers=(6, 12, 18, 24), device=device, dtype=gen_dtype),
            336,
        ),
    ]

    detector_rows: dict[str, dict[str, list[dict[str, Any]]]] = {
        dn: {ak: [] for ak in ALL_7_ARMS} for dn, _, _ in detectors_spec
    }

    for det_name, ruler, det_size in detectors_spec:
        t_det = time.time()
        cat_banks: dict[str, Any] = {}
        for cat, bank_pils in cat_bank_pils.items():
            bank_t = torch.stack([_pil_to_unit_tensor(im, det_size, device) for im in bank_pils])
            cat_banks[cat] = ruler.encode_reference_bank(bank_t)

        for item in shard_items:
            sid = item["id"]
            idx = item["idx"]
            cat = item["category"]
            n_comps = len(item["comps"])
            lk = item["locked"]
            cat_state = cat_banks[cat]
            orig_t = _pil_to_unit_tensor(item["query_pil"], det_size, device).unsqueeze(0)
            m_orig_cache: np.ndarray | None = None

            # Group 1: Champion-box arms (`champion_auto`, `champion_placebo`, `base_same_box`, `ref_copy_same_box`, `telea_same_box`)
            champ_arms = ("champion_auto", "champion_placebo", "base_same_box", "ref_copy_same_box", "telea_same_box")
            if not item["champ"]["has_box"]:
                for ak in champ_arms:
                    extra: dict[str, Any] = {}
                    if ak == "champion_auto":
                        extra.update({
                            "diagnosis_hit_iou0": False,
                            "diagnosis_hit_iou50": False,
                            "target_box_iou": 0.0,
                        })
                    detector_rows[det_name][ak].append(
                        _zero_box_row(sid=sid, idx=idx, cat=cat, num_comps=n_comps, extra=extra)
                    )
            else:
                ch = item["champ"]
                for ak in champ_arms:
                    ed_pil = item["arm_pils"][ak]
                    ed_box = ch["placebo_box_norm"] if ak == "champion_placebo" else ch["target_box_snapped"]
                    ed_t = _pil_to_unit_tensor(ed_pil, det_size, device).unsqueeze(0)
                    sc = score_single_edit_with_frozen_ruler(
                        orig_01=orig_t,
                        edited_01=ed_t,
                        ruler=ruler,
                        cat_state=cat_state,
                        target_mask_hw=ch["target_mask_hw"],
                        other_mask_hw=ch["other_mask_hw"],
                        edit_box_norm=ed_box,
                        amap_orig_cache=m_orig_cache,
                    )
                    if m_orig_cache is None:
                        m_orig_cache = sc["_m_orig"]
                    sc.pop("_m_orig", None)
                    row: dict[str, Any] = {
                        "id": sid,
                        "idx": int(idx),
                        "category": cat,
                        "num_gt_components": n_comps,
                        "has_box": True,
                        **sc,
                    }
                    if ak == "champion_auto":
                        row.update({
                            "diagnosis_hit_iou0": lk["champ_diag_iou0"],
                            "diagnosis_hit_iou50": lk["champ_diag_iou50"],
                            "target_box_iou": lk["champ_target_box_iou"],
                            "target_box": ch["target_box"],
                            "target_box_snapped": ch["target_box_snapped"],
                            "target_px_64": ch["target_px_64"],
                        })
                    elif ak == "champion_placebo":
                        row.update({
                            "placebo_box_norm": ch["placebo_box_norm"],
                            "placebo_px_64": ch["placebo_px_64"],
                            "target_px_64": ch["target_px_64"],
                            "exact_pixel_area_match": ch["exact_pixel_area_match"],
                            "strictly_disjoint": ch["strictly_disjoint"],
                        })
                    else:
                        row["target_box_snapped"] = ch["target_box_snapped"]
                    detector_rows[det_name][ak].append(row)

            # Group 2: Base-box arms (`base_auto`, `uniflow_on_base_box`)
            base_arms = ("base_auto", "uniflow_on_base_box")
            if not item["base"]["has_box"]:
                for ak in base_arms:
                    extra = {}
                    if ak == "base_auto":
                        extra.update({
                            "diagnosis_hit_iou0": False,
                            "diagnosis_hit_iou50": False,
                            "target_box_iou": 0.0,
                        })
                    detector_rows[det_name][ak].append(
                        _zero_box_row(sid=sid, idx=idx, cat=cat, num_comps=n_comps, extra=extra)
                    )
            else:
                ba = item["base"]
                for ak in base_arms:
                    ed_pil = item["arm_pils"][ak]
                    ed_t = _pil_to_unit_tensor(ed_pil, det_size, device).unsqueeze(0)
                    sc = score_single_edit_with_frozen_ruler(
                        orig_01=orig_t,
                        edited_01=ed_t,
                        ruler=ruler,
                        cat_state=cat_state,
                        target_mask_hw=ba["target_mask_hw"],
                        other_mask_hw=ba["other_mask_hw"],
                        edit_box_norm=ba["target_box_snapped"],
                        amap_orig_cache=m_orig_cache,
                    )
                    if m_orig_cache is None:
                        m_orig_cache = sc["_m_orig"]
                    sc.pop("_m_orig", None)
                    row = {
                        "id": sid,
                        "idx": int(idx),
                        "category": cat,
                        "num_gt_components": n_comps,
                        "has_box": True,
                        "target_box": ba["target_box"],
                        "target_box_snapped": ba["target_box_snapped"],
                        "target_px_64": ba["target_px_64"],
                        **sc,
                    }
                    if ak == "base_auto":
                        row.update({
                            "diagnosis_hit_iou0": lk["base_diag_iou0"],
                            "diagnosis_hit_iou50": lk["base_diag_iou50"],
                            "target_box_iou": lk["base_target_box_iou"],
                        })
                    detector_rows[det_name][ak].append(row)

        print(
            f"[phase1:{dataset_name}:s{args.shard_id}] Scored {det_name} ({det_size}px) "
            f"in {time.time() - t_det:.1f}s",
            flush=True,
        )

    return {
        "schema_version": "icml2027_p0_phase1_shard_v1",
        "dataset": dataset_name,
        "shard_id": int(args.shard_id),
        "num_shards": int(args.num_shards),
        "num_items": len(shard_items),
        "locked_closed_loop_json": str(locked_json),
        "img_root": str(img_root),
        "checkpoints": {
            "champion": champ_meta,
            "base": base_meta,
        },
        "detectors": detector_rows,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Phase 1 Aggregation & Statistical Analysis (All 3 Detectors x 7 Arms)
# ---------------------------------------------------------------------------


def _compute_detector_block_stats(
    arm_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Summarize all 7 arms and compute paired bootstrap 95% CIs + Wilcoxon p-values for all key pairs."""
    arm_summaries = {ak: _summarize_autonomous_arm(arm_rows[ak]) for ak in ALL_7_ARMS if ak in arm_rows}
    row_maps = {ak: {r["id"]: r for r in rows} for ak, rows in arm_rows.items()}
    all_ids = [r["id"] for r in arm_rows["champion_auto"]]
    champ_valid_ids = [sid for sid in all_ids if row_maps["champion_auto"][sid].get("has_box")]
    base_valid_ids = [sid for sid in all_ids if row_maps["base_auto"][sid].get("has_box")]
    shared_valid_ids = [
        sid for sid in all_ids
        if row_maps["champion_auto"][sid].get("has_box") and row_maps["base_auto"][sid].get("has_box")
    ]

    def _paired_for_ids(id_list: Sequence[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for arm_a, arm_b in KEY_PAIRED_COMPARISONS:
            if arm_a not in row_maps or arm_b not in row_maps:
                continue
            a_sup = [float(row_maps[arm_a][sid]["target_suppression_pct"]) for sid in id_list]
            b_sup = [float(row_maps[arm_b][sid]["target_suppression_pct"]) for sid in id_list]
            ret_ids = [
                sid for sid in id_list
                if row_maps[arm_a][sid].get("non_target_retention_pct") is not None
                and row_maps[arm_b][sid].get("non_target_retention_pct") is not None
            ]
            a_ret = [float(row_maps[arm_a][sid]["non_target_retention_pct"]) for sid in ret_ids]
            b_ret = [float(row_maps[arm_b][sid]["non_target_retention_pct"]) for sid in ret_ids]
            psnr_ids = [
                sid for sid in id_list
                if row_maps[arm_a][sid].get("exterior_psnr_db") is not None
                and row_maps[arm_b][sid].get("exterior_psnr_db") is not None
            ]
            a_psnr = [float(row_maps[arm_a][sid]["exterior_psnr_db"]) for sid in psnr_ids]
            b_psnr = [float(row_maps[arm_b][sid]["exterior_psnr_db"]) for sid in psnr_ids]
            out[f"{arm_a}_minus_{arm_b}"] = {
                "target_suppression_pct": compute_paired_stats_exact(a_sup, b_sup, n_boot=n_boot, seed=seed),
                "non_target_retention_pct": (
                    compute_paired_stats_exact(a_ret, b_ret, n_boot=n_boot, seed=seed) if ret_ids else None
                ),
                "exterior_psnr_db": (
                    compute_paired_stats_exact(a_psnr, b_psnr, n_boot=n_boot, seed=seed) if psnr_ids else None
                ),
            }
        return out

    return {
        "counts": {
            "all": len(all_ids),
            "champ_valid_box": len(champ_valid_ids),
            "base_valid_box": len(base_valid_ids),
            "shared_valid_box": len(shared_valid_ids),
        },
        "arm_summaries": arm_summaries,
        "paired_all_samples": _paired_for_ids(all_ids),
        "paired_champ_valid_box": _paired_for_ids(champ_valid_ids),
        "paired_base_valid_box": _paired_for_ids(base_valid_ids),
        "paired_shared_valid_box": _paired_for_ids(shared_valid_ids),
    }


def merge_phase1_shards(shard_paths: Sequence[Path], closed_loop_dir: Path = DEFAULT_CLOSED_LOOP_DIR) -> dict[str, Any]:
    """Merge all Phase 1 shards into per-dataset + pooled_120 multi-detector summaries with Table-8 parity checks."""
    by_ds: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}
    checkpoints: dict[str, Any] = {}
    img_root: str | None = None

    for sp in shard_paths:
        sd = json.loads(Path(sp).read_text(encoding="utf-8"))
        ds = str(sd["dataset"])
        if not checkpoints and sd.get("checkpoints"):
            checkpoints = sd["checkpoints"]
        if img_root is None and sd.get("img_root"):
            img_root = str(sd["img_root"])
        if ds not in by_ds:
            by_ds[ds] = {dn: {ak: [] for ak in ALL_7_ARMS} for dn in DETECTOR_NAMES}
        for dn in DETECTOR_NAMES:
            for ak in ALL_7_ARMS:
                by_ds[ds][dn][ak].extend(sd["detectors"][dn][ak])

    # Sort deterministically by `idx` and verify exact parity vs locked Table-8 JSONs
    parity_checks: dict[str, Any] = {}
    datasets_out: dict[str, Any] = {}
    pooled_arms: dict[str, dict[str, list[dict[str, Any]]]] = {
        dn: {ak: [] for ak in ALL_7_ARMS} for dn in DETECTOR_NAMES
    }

    for ds in sorted(by_ds.keys()):
        for dn in DETECTOR_NAMES:
            for ak in ALL_7_ARMS:
                by_ds[ds][dn][ak].sort(key=lambda r: int(r["idx"]))
                pooled_arms[dn][ak].extend(by_ds[ds][dn][ak])

        datasets_out[ds] = {
            "num_samples": len(by_ds[ds]["dinov2_l"]["champion_auto"]),
            "detectors": {
                dn: _compute_detector_block_stats(by_ds[ds][dn]) for dn in DETECTOR_NAMES
            },
            "per_arm_rows": by_ds[ds],
        }

        locked_p = closed_loop_dir / f"autonomous_closed_loop_{ds}.json"
        if locked_p.is_file():
            lk_d = json.loads(locked_p.read_text(encoding="utf-8"))
            ref_ids = lk_d["sample_ids"]
            got_ids = [r["id"] for r in by_ds[ds]["dinov2_l"]["champion_auto"]]
            ref_ch = float(lk_d["arm_summaries"]["champion_auto"]["mean_target_suppression_pct"])
            got_ch = float(datasets_out[ds]["detectors"]["dinov2_l"]["arm_summaries"]["champion_auto"]["mean_target_suppression_pct"])
            ref_ba = float(lk_d["arm_summaries"]["base_auto"]["mean_target_suppression_pct"])
            got_ba = float(datasets_out[ds]["detectors"]["dinov2_l"]["arm_summaries"]["base_auto"]["mean_target_suppression_pct"])
            ref_rc = float(lk_d["arm_summaries"]["ref_copy_same_box"]["mean_target_suppression_pct"])
            got_rc = float(datasets_out[ds]["detectors"]["dinov2_l"]["arm_summaries"]["ref_copy_same_box"]["mean_target_suppression_pct"])
            parity_checks[ds] = {
                "ids_exact_match": bool(got_ids == ref_ids),
                "champion_auto_ref_supp": round(ref_ch, 4),
                "champion_auto_got_supp": round(got_ch, 4),
                "champion_auto_abs_delta_pp": round(abs(got_ch - ref_ch), 4),
                "within_0_1pp": bool(abs(got_ch - ref_ch) <= 0.10),
                "base_auto_ref_supp": round(ref_ba, 4),
                "base_auto_got_supp": round(got_ba, 4),
                "base_auto_abs_delta_pp": round(abs(got_ba - ref_ba), 4),
                "ref_copy_ref_supp": round(ref_rc, 4),
                "ref_copy_got_supp": round(got_rc, 4),
                "ref_copy_abs_delta_pp": round(abs(got_rc - ref_rc), 4),
            }

    pooled_out = {
        "num_samples": len(pooled_arms["dinov2_l"]["champion_auto"]),
        "detectors": {
            dn: _compute_detector_block_stats(pooled_arms[dn]) for dn in DETECTOR_NAMES
        },
    }

    return {
        "schema_version": "icml2027_p0_phase1_merged_v1",
        "img_root": img_root,
        "checkpoints": checkpoints,
        "parity_check_vs_table8": parity_checks,
        "datasets": datasets_out,
        "pooled_120": pooled_out,
    }


# ---------------------------------------------------------------------------
# Phase 2: Position-Debiased Double-Blind VLM-as-a-Judge (`Qwen3.5-9B`)
# ---------------------------------------------------------------------------

VLM_JUDGE_SYSTEM_PROMPT = (
    "You are an expert industrial visual quality inspector conducting a strictly blind A/B evaluation "
    "of local defect repair on manufacturing inspection images. You must judge objectively based solely "
    "on visual evidence, penalizing both incomplete defect removal AND pasted rectangular seams, "
    "misaligned textures, blur halos, or collateral damage outside the target defect."
)


def _compute_zoom_crop_box(
    boxes_norm: Sequence[Sequence[float]],
    img_w: int,
    img_h: int,
    *,
    min_crop_frac: float = 0.36,
    max_crop_frac: float = 0.70,
    context_margin: float = 0.10,
) -> tuple[int, int, int, int]:
    """Compute a square ~2.5x zoom crop covering the target defect + edit boundary seam context."""
    valid = [b for b in boxes_norm if b is not None and len(b) == 4]
    if not valid:
        cx, cy = 0.5, 0.5
        side = min_crop_frac
    else:
        ux1 = min(float(b[0]) for b in valid)
        uy1 = min(float(b[1]) for b in valid)
        ux2 = max(float(b[2]) for b in valid)
        uy2 = max(float(b[3]) for b in valid)
        cx = 0.5 * (ux1 + ux2)
        cy = 0.5 * (uy1 + uy2)
        span = max(ux2 - ux1, uy2 - uy1) + 2.0 * float(context_margin)
        side = max(float(min_crop_frac), min(float(max_crop_frac), span))

    half = 0.5 * side
    x1 = max(0.0, min(1.0 - side, cx - half))
    y1 = max(0.0, min(1.0 - side, cy - half))
    x2 = min(1.0, x1 + side)
    y2 = min(1.0, y1 + side)
    px1 = max(0, min(img_w - 2, int(round(x1 * img_w))))
    py1 = max(0, min(img_h - 2, int(round(y1 * img_h))))
    px2 = max(px1 + 2, min(img_w, int(round(x2 * img_w))))
    py2 = max(py1 + 2, min(img_h, int(round(y2 * img_h))))
    return (px1, py1, px2, py2)


def build_vlm_judge_composite(
    *,
    query_pil: Image.Image,
    cand_a_pil: Image.Image,
    cand_b_pil: Image.Image,
    target_gt_boxes: Sequence[Sequence[float]],
    other_gt_boxes: Sequence[Sequence[float]],
    zoom_focus_boxes: Sequence[Sequence[float]],
    panel_size: int = 384,
) -> Image.Image:
    """Build a crisp 2-row x 3-col blind comparison composite:
    Row 1 (Full View):  [Original Query (Red=Target GT, Cyan=Other GT) | Candidate A | Candidate B]
    Row 2 (~2.5x Zoom): [Original Zoom                                 | Candidate A Zoom | Candidate B Zoom]
    """
    q_rgb = query_pil.convert("RGB")
    a_rgb = cand_a_pil.convert("RGB").resize(q_rgb.size, Image.Resampling.BICUBIC)
    b_rgb = cand_b_pil.convert("RGB").resize(q_rgb.size, Image.Resampling.BICUBIC)
    w, h = q_rgb.size

    def _draw_norm_box(draw: ImageDraw.ImageDraw, box: Sequence[float], size: int, color: tuple[int, int, int], width: int) -> None:
        x1, y1, x2, y2 = [float(v) * size for v in box]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)

    # Row 1: Full panels
    q_full = q_rgb.resize((panel_size, panel_size), Image.Resampling.BICUBIC)
    dq = ImageDraw.Draw(q_full)
    for ob in other_gt_boxes:
        _draw_norm_box(dq, ob, panel_size, (0, 225, 255), width=3)
    for tb in target_gt_boxes:
        _draw_norm_box(dq, tb, panel_size, (255, 45, 45), width=4)

    a_full = a_rgb.resize((panel_size, panel_size), Image.Resampling.BICUBIC)
    b_full = b_rgb.resize((panel_size, panel_size), Image.Resampling.BICUBIC)

    # Row 2: ~2.5x Zoom panels centered on target + edit seam region
    crop_px = _compute_zoom_crop_box(zoom_focus_boxes, w, h)
    q_zoom = q_rgb.crop(crop_px).resize((panel_size, panel_size), Image.Resampling.BICUBIC)
    # Draw thin red outline of target GT box inside the Original Zoom panel only (never on A/B!)
    cx1, cy1, cx2, cy2 = crop_px
    cw = max(1, cx2 - cx1)
    ch = max(1, cy2 - cy1)
    dqz = ImageDraw.Draw(q_zoom)
    for tb in target_gt_boxes:
        rx1 = (float(tb[0]) * w - cx1) / float(cw) * panel_size
        ry1 = (float(tb[1]) * h - cy1) / float(ch) * panel_size
        rx2 = (float(tb[2]) * w - cx1) / float(cw) * panel_size
        ry2 = (float(tb[3]) * h - cy1) / float(ch) * panel_size
        dqz.rectangle([rx1, ry1, rx2, ry2], outline=(255, 45, 45), width=3)

    a_zoom = a_rgb.crop(crop_px).resize((panel_size, panel_size), Image.Resampling.BICUBIC)
    b_zoom = b_rgb.crop(crop_px).resize((panel_size, panel_size), Image.Resampling.BICUBIC)

    gap = 6
    lbl_h = 24
    total_w = 3 * panel_size + 4 * gap
    total_h = 2 * (lbl_h + panel_size) + 3 * gap
    canvas = Image.new("RGB", (total_w, total_h), (20, 20, 24))
    dc = ImageDraw.Draw(canvas)

    row1 = [
        ("Original Query (Red=Target, Cyan=Other)", q_full),
        ("Candidate A (Full View)", a_full),
        ("Candidate B (Full View)", b_full),
    ]
    row2 = [
        ("Original (2.5x Zoom on Target)", q_zoom),
        ("Candidate A (2.5x Zoom)", a_zoom),
        ("Candidate B (2.5x Zoom)", b_zoom),
    ]
    for r_idx, row_panels in enumerate((row1, row2)):
        y_lbl = gap + r_idx * (lbl_h + panel_size + gap)
        y_img = y_lbl + lbl_h
        for c_idx, (lbl, im) in enumerate(row_panels):
            x0 = gap + c_idx * (panel_size + gap)
            dc.text((x0 + 4, y_lbl + 4), lbl, fill=(235, 235, 242))
            canvas.paste(im, (x0, y_img))
    return canvas


def build_vlm_judge_prompt(category: str, *, autonomous_different_targets: bool = False) -> str:
    cat_h = category.replace("_", " ")
    if autonomous_different_targets:
        target_clause = (
            "The two candidates autonomously localized and repaired a defect on this "
            f"{cat_h} (GT defects highlighted in red/cyan on the Original panel)."
        )
    else:
        target_clause = (
            f"The goal is to locally repair ONLY the target defect marked by the RED box on this {cat_h} "
            "while preserving the rest of the object (including any secondary defects in CYAN boxes)."
        )
    return (
        "Image-1 is a defect-free normal reference sample of this object.\n"
        "Image-2 is a 2x3 blind comparison grid: Top row shows Full View [Original | Candidate A | Candidate B]; "
        "Bottom row shows a 2.5x Zoom around the target region [Original | Candidate A | Candidate B].\n"
        f"{target_clause}\n\n"
        "Compare Candidate A vs Candidate B strictly on these 3 criteria:\n"
        "1. Defect Removal: How cleanly is the target defect removed compared to the normal reference?\n"
        "2. Realism & Seamlessness: Does the repaired patch blend seamlessly into surrounding texture, "
        "geometry, and lighting? Heavily penalize visible rectangular paste boundaries, misaligned "
        "copied background/edges, smudged blur, or synthetic artifacts even if the defect is covered.\n"
        "3. Zero Collateral Damage: Are regions outside the target defect (including CYAN secondary defects "
        "and normal structure) preserved faithfully without unintended edits?\n\n"
        "Respond with ONLY one compact JSON object (no markdown fences, no extra text):\n"
        '{"winner": "A"|"B"|"TIE", "defect_removed_a": 1-5, "defect_removed_b": 1-5, '
        '"realism_seam_a": 1-5, "realism_seam_b": 1-5, "no_collateral_a": 1-5, "no_collateral_b": 1-5, '
        '"reason": "one short sentence"}'
    )


def parse_vlm_judge_json(raw_text: str) -> dict[str, Any]:
    """Robustly parse structured JSON from Qwen3.5-9B judge output."""
    text = raw_text.strip()
    # Strip optional <think>...</think> or markdown fences
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.MULTILINE).strip()

    parsed: dict[str, Any] | None = None
    m_obj = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m_obj:
        try:
            obj = json.loads(m_obj.group(0))
            if isinstance(obj, dict):
                parsed = obj
        except Exception:
            parsed = None

    def _norm_winner(val: Any) -> str | None:
        if val is None:
            return None
        s = str(val).strip().upper()
        if s in ("A", "CANDIDATE A", "CANDIDATE_A"):
            return "A"
        if s in ("B", "CANDIDATE B", "CANDIDATE_B"):
            return "B"
        if s in ("TIE", "DRAW", "EQUAL", "NEITHER", "BOTH"):
            return "TIE"
        return None

    def _clamp_score(val: Any) -> float | None:
        try:
            f = float(val)
            if math.isfinite(f):
                return max(1.0, min(5.0, f))
        except Exception:
            pass
        return None

    if parsed is not None:
        w = _norm_winner(parsed.get("winner"))
        if w is not None:
            return {
                "parse_ok": True,
                "winner": w,
                "defect_removed_a": _clamp_score(parsed.get("defect_removed_a")),
                "defect_removed_b": _clamp_score(parsed.get("defect_removed_b")),
                "realism_seam_a": _clamp_score(parsed.get("realism_seam_a")),
                "realism_seam_b": _clamp_score(parsed.get("realism_seam_b")),
                "no_collateral_a": _clamp_score(parsed.get("no_collateral_a")),
                "no_collateral_b": _clamp_score(parsed.get("no_collateral_b")),
                "reason": str(parsed.get("reason", ""))[:240],
            }

    # Regex fallback if JSON was truncated
    m_w = re.search(r'"winner"\s*:\s*"?(A|B|TIE)"?', text, flags=re.IGNORECASE)
    if m_w:
        return {
            "parse_ok": True,
            "winner": m_w.group(1).upper(),
            "defect_removed_a": None,
            "defect_removed_b": None,
            "realism_seam_a": None,
            "realism_seam_b": None,
            "no_collateral_a": None,
            "no_collateral_b": None,
            "reason": text[:240],
        }

    return {
        "parse_ok": False,
        "winner": "TIE",
        "defect_removed_a": None,
        "defect_removed_b": None,
        "realism_seam_a": None,
        "realism_seam_b": None,
        "no_collateral_a": None,
        "no_collateral_b": None,
        "reason": f"PARSE_FAIL: {text[:200]}",
    }


class Qwen35BlindJudge:
    """Thin wrapper around `Qwen/Qwen3.5-9B` matching `eval_modular_vlm_interact600.py` verbatim."""

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_QWEN35_DIR,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        min_pixels: int = 256 * 256,
        max_pixels: int = 1280 * 1024,
    ) -> None:
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        self.device = str(device)
        self.dtype = dtype
        self.max_pixels = int(max_pixels)

        self.processor = AutoProcessor.from_pretrained(
            str(model_dir),
            size={"shortest_edge": int(min_pixels), "longest_edge": int(max_pixels)},
        )
        self.processor.tokenizer.padding_side = "left"

        attn_impl = "sdpa"
        try:
            import flash_attn  # noqa: F401
            attn_impl = "flash_attention_2"
        except Exception:
            attn_impl = "sdpa"
        self.attn_impl = attn_impl

        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(model_dir),
            dtype=dtype,
            attn_implementation=attn_impl,
        ).to(self.device).eval()

        tok = self.processor.tokenizer
        self.eos_ids: set[int] = set()
        for eid in (
            getattr(tok, "eos_token_id", None),
            getattr(self.model.config, "eos_token_id", None),
            getattr(self.model.generation_config, "eos_token_id", None),
        ):
            if isinstance(eid, int):
                self.eos_ids.add(eid)
            elif isinstance(eid, (list, tuple)):
                self.eos_ids.update(int(x) for x in eid if x is not None)
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            self.eos_ids.add(im_end)
        self.pad_id = getattr(tok, "pad_token_id", None)

    @torch.no_grad()
    def judge_pair(
        self,
        ref_pil: Image.Image,
        composite_pil: Image.Image,
        user_prompt: str,
        *,
        max_new_tokens: int = 160,
    ) -> tuple[str, dict[str, Any]]:
        imgs = [ref_pil.convert("RGB").resize((384, 384), Image.Resampling.BICUBIC), composite_pil.convert("RGB")]
        messages = [
            {"role": "system", "content": VLM_JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Image-1 (Normal Reference): "},
                    {"type": "image", "image": imgs[0]},
                    {"type": "text", "text": "\nImage-2 (Blind Comparison Grid): "},
                    {"type": "image", "image": imgs[1]},
                    {"type": "text", "text": "\n" + user_prompt},
                ],
            },
        ]
        text_prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.processor(
            text=[text_prompt],
            images=imgs,
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        in_len = int(inputs["input_ids"].shape[1])
        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
        )
        row = out_ids[0, in_len:].tolist()
        eos_pos: int | None = None
        for idx, tid in enumerate(row):
            if tid in self.eos_ids or (self.pad_id is not None and tid == self.pad_id):
                eos_pos = idx
                break
        trimmed = row[:eos_pos] if eos_pos is not None else row
        decoded = self.processor.tokenizer.decode(trimmed, skip_special_tokens=True).strip()
        return decoded, parse_vlm_judge_json(decoded)


def _discover_phase2_jobs(img_root: Path) -> list[dict[str, Any]]:
    """Deterministically build all 548 (sample x matchup) evaluation jobs from saved Phase-1 metadata."""
    samples_meta: list[tuple[Path, dict[str, Any]]] = []
    for ds in ("mvtec_ad", "visa"):
        ds_dir = img_root / ds
        if not ds_dir.is_dir():
            raise FileNotFoundError(f"Missing Phase 1 image directory: {ds_dir}")
        for idx_dir in sorted(ds_dir.iterdir()):
            mp = idx_dir / "meta.json"
            if mp.is_file():
                samples_meta.append((idx_dir, json.loads(mp.read_text(encoding="utf-8"))))

    jobs: list[dict[str, Any]] = []
    for matchup_id, arm1, arm2, scope in VLM_MATCHUPS:
        for idx_dir, meta in samples_meta:
            if scope == "champ_valid_box" and not bool(meta.get("champ_has_box")):
                continue
            jobs.append({
                "matchup_id": matchup_id,
                "arm1": arm1,
                "arm2": arm2,
                "scope": scope,
                "sample_dir": str(idx_dir),
                "meta": meta,
            })
    return jobs


def _combine_position_debiased_orders(res_ab: Mapping[str, Any], res_ba: Mapping[str, Any]) -> dict[str, Any]:
    """Map `(M1, M2)` and `(M2, M1)` verdicts into strict position-debiased outcomes."""
    map_ab = {"A": "M1", "B": "M2", "TIE": "TIE"}
    map_ba = {"A": "M2", "B": "M1", "TIE": "TIE"}
    v_ab = map_ab.get(str(res_ab.get("winner", "TIE")).upper(), "TIE")
    v_ba = map_ba.get(str(res_ba.get("winner", "TIE")).upper(), "TIE")

    if v_ab == "M1" and v_ba == "M1":
        cons = "M1"
    elif v_ab == "M2" and v_ba == "M2":
        cons = "M2"
    elif v_ab == "TIE" and v_ba == "TIE":
        cons = "TIE"
    else:
        cons = "INCONSISTENT"

    def _avg_sub(key_a: str, key_b: str) -> tuple[float | None, float | None]:
        # In order_ab: A=M1, B=M2. In order_ba: A=M2, B=M1.
        m1_vals = [v for v in (res_ab.get(key_a), res_ba.get(key_b)) if v is not None]
        m2_vals = [v for v in (res_ab.get(key_b), res_ba.get(key_a)) if v is not None]
        return (
            round(float(np.mean(m1_vals)), 3) if m1_vals else None,
            round(float(np.mean(m2_vals)), 3) if m2_vals else None,
        )

    def_m1, def_m2 = _avg_sub("defect_removed_a", "defect_removed_b")
    real_m1, real_m2 = _avg_sub("realism_seam_a", "realism_seam_b")
    col_m1, col_m2 = _avg_sub("no_collateral_a", "no_collateral_b")

    return {
        "verdict_order_ab": v_ab,
        "verdict_order_ba": v_ba,
        "consistent_verdict": cons,
        "position_consistent": bool(v_ab == v_ba),
        "m1_defect_removed": def_m1,
        "m2_defect_removed": def_m2,
        "m1_realism_seam": real_m1,
        "m2_realism_seam": real_m2,
        "m1_no_collateral": col_m1,
        "m2_no_collateral": col_m2,
    }


@torch.no_grad()
def run_phase2_shard(args: argparse.Namespace) -> dict[str, Any]:
    """Run position-debiased double-blind `Qwen3.5-9B` judging for one shard across all 5 matchups."""
    t0 = time.time()
    img_root = Path(args.img_root)
    all_jobs = _discover_phase2_jobs(img_root)
    my_jobs = [j for i, j in enumerate(all_jobs) if (i % int(args.num_shards)) == int(args.shard_id)]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(
        f"[phase2:s{args.shard_id}/{args.num_shards}] Total jobs={len(all_jobs)}, "
        f"my_jobs={len(my_jobs)} on {device} (model={args.qwen35_dir})",
        flush=True,
    )
    judge = Qwen35BlindJudge(args.qwen35_dir, device=device, dtype=dtype)

    records: list[dict[str, Any]] = []
    for ji, job in enumerate(my_jobs):
        sdir = Path(job["sample_dir"])
        meta = job["meta"]
        arm1 = job["arm1"]
        arm2 = job["arm2"]
        m_id = job["matchup_id"]

        q_pil = Image.open(sdir / "query.png").convert("RGB")
        r_pil = Image.open(sdir / "ref.png").convert("RGB")
        m1_pil = Image.open(sdir / f"{arm1}.png").convert("RGB")
        m2_pil = Image.open(sdir / f"{arm2}.png").convert("RGB")

        ch_has = bool(meta.get("champ_has_box"))
        ba_has = bool(meta.get("base_has_box"))
        subset_tag = (
            "shared_valid_box" if (ch_has and ba_has)
            else "only_champ_box" if (ch_has and not ba_has)
            else "only_base_box" if (not ch_has and ba_has)
            else "neither_box"
        )

        # Deterministic exact-pixel tie check (e.g. 12 `neither_box` images in champion_auto vs base_auto)
        if np.array_equal(np.asarray(m1_pil), np.asarray(m2_pil)):
            rec = {
                "matchup_id": m_id,
                "arm1": arm1,
                "arm2": arm2,
                "dataset": meta["dataset"],
                "idx": int(meta["idx"]),
                "id": meta["id"],
                "category": meta["category"],
                "subset_tag": subset_tag,
                "skipped_identical": True,
                "verdict_order_ab": "TIE",
                "verdict_order_ba": "TIE",
                "consistent_verdict": "TIE",
                "position_consistent": True,
                "parse_ok_ab": True,
                "parse_ok_ba": True,
                "m1_defect_removed": None,
                "m2_defect_removed": None,
                "m1_realism_seam": None,
                "m2_realism_seam": None,
                "m1_no_collateral": None,
                "m2_no_collateral": None,
                "reason_ab": "pixel_identical",
                "reason_ba": "pixel_identical",
            }
            records.append(rec)
            continue

        gt_boxes = list(meta.get("gt_component_boxes") or [])
        ch_ci = meta.get("champ_target_comp_idx")
        ba_ci = meta.get("base_target_comp_idx")
        diff_targets = (
            m_id == "champion_auto_vs_base_auto"
            and ch_has and ba_has
            and ch_ci is not None and ba_ci is not None
            and int(ch_ci) != int(ba_ci)
        )

        if m_id == "champion_auto_vs_base_auto" and (not ch_has) and ba_has and ba_ci is not None:
            tgt_idxs = {int(ba_ci)}
            focus_boxes = [gt_boxes[int(ba_ci)], meta.get("base_target_box_snapped")]
        elif diff_targets:
            tgt_idxs = {int(ch_ci), int(ba_ci)}
            focus_boxes = [
                gt_boxes[int(ch_ci)],
                gt_boxes[int(ba_ci)],
                meta.get("champ_target_box_snapped"),
                meta.get("base_target_box_snapped"),
            ]
        else:
            tgt_idxs = {int(ch_ci)} if ch_ci is not None else set()
            focus_boxes = [
                gt_boxes[int(ch_ci)] if (ch_ci is not None and int(ch_ci) < len(gt_boxes)) else None,
                meta.get("champ_target_box_snapped"),
            ]

        target_gt_boxes = [gt_boxes[i] for i in sorted(tgt_idxs) if 0 <= i < len(gt_boxes)]
        other_gt_boxes = [gt_boxes[i] for i in range(len(gt_boxes)) if i not in tgt_idxs]
        prompt = build_vlm_judge_prompt(meta["category"], autonomous_different_targets=diff_targets)

        # Order 1: A = arm1 (M1), B = arm2 (M2)
        comp_ab = build_vlm_judge_composite(
            query_pil=q_pil,
            cand_a_pil=m1_pil,
            cand_b_pil=m2_pil,
            target_gt_boxes=target_gt_boxes,
            other_gt_boxes=other_gt_boxes,
            zoom_focus_boxes=focus_boxes,
        )
        raw_ab, parsed_ab = judge.judge_pair(r_pil, comp_ab, prompt, max_new_tokens=int(args.judge_max_tokens))

        # Order 2: A = arm2 (M2), B = arm1 (M1)
        comp_ba = build_vlm_judge_composite(
            query_pil=q_pil,
            cand_a_pil=m2_pil,
            cand_b_pil=m1_pil,
            target_gt_boxes=target_gt_boxes,
            other_gt_boxes=other_gt_boxes,
            zoom_focus_boxes=focus_boxes,
        )
        raw_ba, parsed_ba = judge.judge_pair(r_pil, comp_ba, prompt, max_new_tokens=int(args.judge_max_tokens))

        comb = _combine_position_debiased_orders(parsed_ab, parsed_ba)
        records.append({
            "matchup_id": m_id,
            "arm1": arm1,
            "arm2": arm2,
            "dataset": meta["dataset"],
            "idx": int(meta["idx"]),
            "id": meta["id"],
            "category": meta["category"],
            "subset_tag": subset_tag,
            "diff_targets": bool(diff_targets),
            "skipped_identical": False,
            **comb,
            "parse_ok_ab": bool(parsed_ab["parse_ok"]),
            "parse_ok_ba": bool(parsed_ba["parse_ok"]),
            "reason_ab": parsed_ab.get("reason", ""),
            "reason_ba": parsed_ba.get("reason", ""),
            "raw_ab": raw_ab[:300],
            "raw_ba": raw_ba[:300],
        })

        if (ji + 1) % 10 == 0 or (ji + 1) == len(my_jobs):
            print(
                f"[phase2:s{args.shard_id}] {ji + 1}/{len(my_jobs)} "
                f"({m_id} | {meta['dataset']}/{meta['idx']:03d} -> {comb['consistent_verdict']}) "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    return {
        "schema_version": "icml2027_p0_phase2_shard_v1",
        "shard_id": int(args.shard_id),
        "num_shards": int(args.num_shards),
        "model_dir": str(args.qwen35_dir),
        "attn_impl": judge.attn_impl,
        "num_records": len(records),
        "records": records,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _exact_two_sided_binomial_p(k: int, n: int) -> float | None:
    if n <= 0:
        return None
    try:
        from scipy.stats import binomtest
        return float(binomtest(int(k), int(n), p=0.5, alternative="two-sided").pvalue)
    except Exception:
        # Exact fallback using math.comb
        tot = 2 ** n
        p_k = math.comb(n, k)
        tail = sum(math.comb(n, i) for i in range(n + 1) if math.comb(n, i) <= p_k)
        return float(min(1.0, tail / float(tot)))


def _summarize_vlm_records(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    if n == 0:
        return {"n": 0}
    c_m1 = sum(1 for r in recs if r["consistent_verdict"] == "M1")
    c_m2 = sum(1 for r in recs if r["consistent_verdict"] == "M2")
    c_tie = sum(1 for r in recs if r["consistent_verdict"] == "TIE")
    c_inc = sum(1 for r in recs if r["consistent_verdict"] == "INCONSISTENT")
    n_dec = c_m1 + c_m2

    # Raw order-averaged counts (2N individual judgments)
    raw_m1 = sum((1 if r["verdict_order_ab"] == "M1" else 0) + (1 if r["verdict_order_ba"] == "M1" else 0) for r in recs)
    raw_m2 = sum((1 if r["verdict_order_ab"] == "M2" else 0) + (1 if r["verdict_order_ba"] == "M2" else 0) for r in recs)
    raw_tie = sum((1 if r["verdict_order_ab"] == "TIE" else 0) + (1 if r["verdict_order_ba"] == "TIE" else 0) for r in recs)

    def _mean_key(k: str) -> float | None:
        vals = [float(r[k]) for r in recs if r.get(k) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    return {
        "n": n,
        "consistent_m1_wins": c_m1,
        "consistent_m2_wins": c_m2,
        "consistent_ties": c_tie,
        "inconsistent_position_flipped": c_inc,
        "position_consistency_rate": round((n - c_inc) / float(n), 4),
        "consistent_decisive_n": n_dec,
        "consistent_m1_win_rate_of_all": round(c_m1 / float(n), 4),
        "consistent_m2_win_rate_of_all": round(c_m2 / float(n), 4),
        "consistent_m1_win_rate_of_decisive": round(c_m1 / float(n_dec), 4) if n_dec > 0 else None,
        "binomial_p_two_sided_decisive": _exact_two_sided_binomial_p(c_m1, n_dec),
        "raw_2n_m1_win_rate": round(raw_m1 / float(2 * n), 4),
        "raw_2n_m2_win_rate": round(raw_m2 / float(2 * n), 4),
        "raw_2n_tie_rate": round(raw_tie / float(2 * n), 4),
        "parse_ok_rate": round(
            sum((1 if r.get("parse_ok_ab") else 0) + (1 if r.get("parse_ok_ba") else 0) for r in recs) / float(2 * n),
            4,
        ),
        "mean_subscores": {
            "m1_defect_removed": _mean_key("m1_defect_removed"),
            "m2_defect_removed": _mean_key("m2_defect_removed"),
            "m1_realism_seam": _mean_key("m1_realism_seam"),
            "m2_realism_seam": _mean_key("m2_realism_seam"),
            "m1_no_collateral": _mean_key("m1_no_collateral"),
            "m2_no_collateral": _mean_key("m2_no_collateral"),
        },
    }


def merge_all_results(phase1_merged_path: Path, phase2_shard_paths: Sequence[Path]) -> dict[str, Any]:
    """Merge Phase 1 multi-detector results + Phase 2 Qwen3.5-9B blind judge shards into final P0 JSON."""
    p1 = json.loads(Path(phase1_merged_path).read_text(encoding="utf-8"))
    all_recs: list[dict[str, Any]] = []
    judge_meta: dict[str, Any] = {}
    for sp in phase2_shard_paths:
        sd = json.loads(Path(sp).read_text(encoding="utf-8"))
        if not judge_meta:
            judge_meta = {
                "model_dir": sd.get("model_dir"),
                "attn_impl": sd.get("attn_impl"),
            }
        all_recs.extend(sd.get("records") or [])

    matchups_out: dict[str, Any] = {}
    for m_id, arm1, arm2, scope in VLM_MATCHUPS:
        m_recs = [r for r in all_recs if r["matchup_id"] == m_id]
        m_recs.sort(key=lambda r: (r["dataset"], int(r["idx"])))
        mv_recs = [r for r in m_recs if r["dataset"] == "mvtec_ad"]
        vi_recs = [r for r in m_recs if r["dataset"] == "visa"]
        entry: dict[str, Any] = {
            "arm1": arm1,
            "arm2": arm2,
            "scope": scope,
            "pooled": _summarize_vlm_records(m_recs),
            "mvtec_ad": _summarize_vlm_records(mv_recs),
            "visa": _summarize_vlm_records(vi_recs),
        }
        if m_id == "champion_auto_vs_base_auto":
            sh_all = [r for r in m_recs if r.get("subset_tag") == "shared_valid_box"]
            sh_mv = [r for r in mv_recs if r.get("subset_tag") == "shared_valid_box"]
            sh_vi = [r for r in vi_recs if r.get("subset_tag") == "shared_valid_box"]
            oc_all = [r for r in m_recs if r.get("subset_tag") == "only_champ_box"]
            entry["shared_valid_box_breakdown"] = {
                "pooled": _summarize_vlm_records(sh_all),
                "mvtec_ad": _summarize_vlm_records(sh_mv),
                "visa": _summarize_vlm_records(sh_vi),
            }
            entry["only_champ_box_breakdown"] = _summarize_vlm_records(oc_all)
        entry["per_sample_records"] = m_recs
        matchups_out[m_id] = entry

    return {
        "schema_version": "icml2027_p0_repair_hardening_v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "parity_check_vs_table8": p1.get("parity_check_vs_table8"),
        "checkpoints": p1.get("checkpoints"),
        "phase1_multi_detector": {
            "pooled_120": p1["pooled_120"],
            "datasets": p1["datasets"],
        },
        "phase2_vlm_judge": {
            "judge_meta": judge_meta,
            "matchups": matchups_out,
        },
    }


def _print_executive_summary(summary: Mapping[str, Any]) -> None:
    print("\n" + "=" * 88)
    print("ICML 2027 P0 REPAIR HARDENING — EXECUTIVE SUMMARY")
    print("=" * 88)
    print("\n[0] Table-8 Parity Check (DINOv2-L):")
    for ds, pc in (summary.get("parity_check_vs_table8") or {}).items():
        print(
            f"  {ds:10s}: ids_match={pc['ids_exact_match']} | champ_auto={pc['champion_auto_got_supp']:.2f}% "
            f"(ref {pc['champion_auto_ref_supp']:.2f}%, |Δ|={pc['champion_auto_abs_delta_pp']:.3f}pp)"
        )

    print("\n[1] Multi-Detector Pooled (N=120) Target Suppression (%) & Non-Target Retention (%):")
    p1_pool = summary["phase1_multi_detector"]["pooled_120"]["detectors"]
    header = f"  {'Arm':22s} | {'DINOv2-L Supp/Ret':20s} | {'PatchCore Supp/Ret':20s} | {'CLIP-L@336 Supp/Ret':20s}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for ak in ALL_7_ARMS:
        cols = []
        for dn in DETECTOR_NAMES:
            s = p1_pool[dn]["arm_summaries"][ak]
            cols.append(f"{s['mean_target_suppression_pct']:+6.2f}% / {s['mean_non_target_retention_pct']:5.1f}%")
        print(f"  {ak:22s} | {cols[0]:20s} | {cols[1]:20s} | {cols[2]:20s}")

    print("\n[2] Reciprocal Swap Paired Deltas (Pooled N=120, Target Suppression pp):")
    for pair_key in (
        "base_same_box_minus_base_auto",
        "champion_auto_minus_uniflow_on_base_box",
        "champion_auto_minus_base_same_box",
        "uniflow_on_base_box_minus_base_auto",
        "champion_auto_minus_champion_placebo",
        "champion_auto_minus_ref_copy_same_box",
    ):
        parts = []
        for dn in DETECTOR_NAMES:
            st = p1_pool[dn]["paired_all_samples"][pair_key]["target_suppression_pct"]
            parts.append(f"{dn[:4]}={st['mean_delta']:+.2f} (p={st['wilcoxon_p']:.2e})")
        print(f"  {pair_key:40s} | " + " | ".join(parts))

    print("\n[3] Position-Debiased Double-Blind Qwen3.5-9B VLM Judge (Pooled):")
    for m_id, m_d in summary["phase2_vlm_judge"]["matchups"].items():
        ps = m_d["pooled"]
        p_str = f"{ps['binomial_p_two_sided_decisive']:.2e}" if ps.get("binomial_p_two_sided_decisive") is not None else "n/a"
        wr_str = f"{100.0 * ps['consistent_m1_win_rate_of_decisive']:.1f}%" if ps.get("consistent_m1_win_rate_of_decisive") is not None else "n/a"
        print(
            f"  {m_id:38s} (N={ps['n']:3d}): Consist W/L/T/Inc={ps['consistent_m1_wins']}/{ps['consistent_m2_wins']}/"
            f"{ps['consistent_ties']}/{ps['inconsistent_position_flipped']} | Decisive WR={wr_str} (p={p_str})"
        )
        if "shared_valid_box_breakdown" in m_d:
            sh = m_d["shared_valid_box_breakdown"]["pooled"]
            sp_str = f"{sh['binomial_p_two_sided_decisive']:.2e}" if sh.get("binomial_p_two_sided_decisive") is not None else "n/a"
            swr_str = f"{100.0 * sh['consistent_m1_win_rate_of_decisive']:.1f}%" if sh.get("consistent_m1_win_rate_of_decisive") is not None else "n/a"
            print(
                f"    -> shared_valid_box (N={sh['n']:3d}): Consist W/L/T/Inc={sh['consistent_m1_wins']}/{sh['consistent_m2_wins']}/"
                f"{sh['consistent_ties']}/{sh['inconsistent_position_flipped']} | Decisive WR={swr_str} (p={sp_str})"
            )
    print("=" * 88 + "\n", flush=True)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        required=True,
        choices=("phase1_shard", "merge_phase1", "phase2_shard", "merge_all"),
    )
    p.add_argument("--allow-heldout-final", action="store_true")
    p.add_argument("--dataset", choices=("mvtec_ad", "visa"), default="mvtec_ad")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=4)
    p.add_argument("--mvtec-zip", type=Path, default=DEFAULT_MVTEC_ZIP)
    p.add_argument("--visa-zip", type=Path, default=DEFAULT_VISA_ZIP)
    p.add_argument("--locked-closed-loop-json", type=Path, default=None)
    p.add_argument("--closed-loop-dir", type=Path, default=DEFAULT_CLOSED_LOOP_DIR)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--sensenova-repo", type=Path, default=DEFAULT_SENSENOVA_REPO)
    p.add_argument("--champion-adapter", type=Path, default=DEFAULT_CHAMPION_ADAPTER)
    p.add_argument("--dinov2-path", type=Path, default=DEFAULT_DINOV2_PATH)
    p.add_argument("--wrn50-dir", type=Path, default=DEFAULT_WRN50_DIR)
    p.add_argument("--clip-path", type=Path, default=DEFAULT_CLIP_PATH)
    p.add_argument("--qwen35-dir", type=Path, default=DEFAULT_QWEN35_DIR)
    p.add_argument("--img-root", type=Path, default=DEFAULT_IMG_ROOT)
    p.add_argument("--ode-steps", type=int, default=20)
    p.add_argument("--cfg-scale", type=float, default=3.5)
    p.add_argument("--feather-px", type=int, default=4)
    p.add_argument("--eval-size", type=int, default=256)
    p.add_argument("--ruler-size", type=int, default=518)
    p.add_argument("--target-pixels", type=int, default=512 * 512)
    p.add_argument("--min-comp-area-px", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--judge-max-tokens", type=int, default=160)
    p.add_argument("--shard-jsons", nargs="+", type=Path, default=None)
    p.add_argument("--phase1-merged-json", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.mode == "phase1_shard":
        assert_heldout_final_allowed(bool(args.allow_heldout_final))
        payload = run_phase1_shard(args)
        atomic_write_json(args.out, payload)
        print(f"[eval_p0_repair_hardening] Saved Phase-1 shard -> {args.out} ({payload['elapsed_sec']}s)", flush=True)
        return 0

    if args.mode == "merge_phase1":
        if not args.shard_jsons:
            raise SystemExit("--shard-jsons is required for merge_phase1")
        payload = merge_phase1_shards(args.shard_jsons, closed_loop_dir=args.closed_loop_dir)
        atomic_write_json(args.out, payload)
        print(f"[eval_p0_repair_hardening] Merged Phase-1 -> {args.out}", flush=True)
        for ds, pc in (payload.get("parity_check_vs_table8") or {}).items():
            print(f"  Parity [{ds}]: {pc}", flush=True)
        return 0

    if args.mode == "phase2_shard":
        assert_heldout_final_allowed(bool(args.allow_heldout_final))
        payload = run_phase2_shard(args)
        atomic_write_json(args.out, payload)
        print(f"[eval_p0_repair_hardening] Saved Phase-2 shard -> {args.out} ({payload['elapsed_sec']}s)", flush=True)
        return 0

    if args.mode == "merge_all":
        if args.phase1_merged_json is None or not args.shard_jsons:
            raise SystemExit("--phase1-merged-json and --shard-jsons are required for merge_all")
        payload = merge_all_results(args.phase1_merged_json, args.shard_jsons)
        atomic_write_json(args.out, payload)
        _print_executive_summary(payload)
        print(f"[eval_p0_repair_hardening] Saved FINAL P0 summary -> {args.out}", flush=True)
        return 0

    raise SystemExit(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
