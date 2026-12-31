#!/usr/bin/env python3
"""Unified 5-Seed Synthesis & G1/G2/G3 Evaluation for Table 3 Baselines (MVTec U-13).

100% symmetric protocol with `tools/eval_p1_symmetric_5seed.py` (`UniFlow-IAD` + `AnomalyAny`),
covering the remaining 4 external Table 3 baselines on the exact locked `178a2eb` MVTec U-13 split
(13 categories including `transistor`, 519 test IDs,
`split_ids_sha256 = 09e653d3beea8418c4345e9ba10892740ddf6601e76ebd16d12b86161a4b2045`):

  - `Anomagic`       -> `anomagic_unclamped`, `anomagic_feathered_px4`
  - `FLUX.2-klein`   -> `flux2_klein_unclamped`, `flux2_klein_feathered_px4`
  - `BAGEL-7B-MoT`   -> `bagel_unclamped`, `bagel_feathered_px4`
  - `OmniGen2`       -> `omnigen2_unclamped`, `omnigen2_feathered_px4`

All 4 baselines reuse:
  - Their exact original Table 3 model loaders, prompt templates, inference steps, and hyperparams:
      * Anomagic: `eval_anomagic_gen_suite.py` (SD1.5 Realistic_Vision_V4.0_noVAE + sd-vae-ft-mse +
        UNet LoRA r=16 + IPAttnProcessor2_0 + fp32 SelfAttention + 6 zero-leakage Real-IAD exemplars,
        DPMSolverMultistep, 20 steps, strength=0.6, ip_scale=0.1, cfg=7.5, fp16)
      * FLUX.2-klein: `eval_flux2_klein_gen_suite.py` (`diffusers.Flux2KleinPipeline`, bf16,
        `image=[mask_pil, n_work]`, 512px, 50 steps, guidance_scale=4.0)
      * BAGEL-7B-MoT: `eval_bagel_gen_suite.py` (`BagelFixpointAdapter` + `InterleaveInferencer`,
        bf16, 512px, 28 timesteps, cfg_text_scale=4.0, cfg_img_scale=2.0, spatial region hint)
      * OmniGen2: `eval_omnigen2_gen_suite.py` (`OmniGen2Pipeline` explicit SDPA loader, bf16,
        512px, 50 steps, text_guidance_scale=5.0, image_guidance_scale=2.0, official negative prompt,
        spatial region hint, align_res=True)
  - The exact shared cache `rebuttal_hardening/p1_5seed/synth_cache/shared/` and `manifest.json`
    (reused directly if already verified; otherwise materialized identically and atomically).
  - The exact `soft_feather_composite(..., feather_px=4)` (`feather_mask_cosine`) from
    `tools/eval_p1_symmetric_5seed.py`, caching all 416 PNGs per arm atomically to
    `synth_cache/<arm>/<cat>/gen_{idx:03d}.png` with full resume-skip support.
  - The exact G1 (`evaluate_g1_mask_fidelity`), G2 (`FD-DINOv2`, `IC-Diversity`), and 5-seed G3
    (`ResNet18-UNet`, 256px, 30 epochs, seeds `42,43,44,45,46`) evaluator, writing to dedicated
    `eval_cats_baselines/` and `eval_shards_baselines/` directories so it can run concurrently
    with `eval_p1_symmetric_5seed.py` without any file collision.
  - Phase `merge` writes `p1_all_baselines_5seed_summary.json` and automatically reconciles with
    `p1_symmetric_5seed_summary.json` (if present) to emit the complete 13-arm Table 3 5-seed
    reconciliation and paired 13-category statistics vs `UniFlow-IAD`.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from iadu.fixpoint.train_s2_ddp import (  # noqa: E402
    make_mask_condition_pil,
    rasterize_binary_mask_hw,
)
from tools.eval_generation_suite import (  # noqa: E402
    DEFAULT_MMAD_DIR,
    _macro_average,
    _pil_to_01_tensor,
    assert_generation_target_allowed,
    compute_fd_dinov2,
    compute_ic_diversity,
    evaluate_g1_mask_fidelity,
    extract_multilayer_defect_features,
    load_heldout_category_samples,
    train_and_eval_downstream_unet,
)
from tools.eval_p1_symmetric_5seed import (  # noqa: E402
    ALL_5_ARMS as SYMMETRIC_5_ARMS,
    DEFAULT_ANOMALYANY_JSON,
    DEFAULT_DINOV2_PATH,
    DEFAULT_MODELS_DIR,
    DEFAULT_REF_IN_ODE_JSON,
    DEFAULT_RESNET_WEIGHTS,
    DEFAULT_WORK_ROOT,
    EXPECTED_MVTEC_U13_SPLIT_SHA256,
    EXPECTED_MVTEC_U13_TEST_IDS,
    G3_METRICS,
    MVTEC_U13,
    STAT_METRICS,
    _mean_std_dict,
    assign_categories_shard,
    atomic_save_png,
    atomic_write_json,
    compute_split_ids_sha256,
    count_split_test_ids,
    is_valid_png,
    load_heldout_member_ids,
    paired_bootstrap_wilcoxon,
    run_prepare_manifest as _sym_run_prepare_manifest,
    soft_feather_composite,
)

# ---------------------------------------------------------------------------
# Locked Baseline Arms & Offline Model Paths
# ---------------------------------------------------------------------------

ALL_8_BASELINE_ARMS: tuple[str, ...] = (
    "anomagic_unclamped",
    "anomagic_feathered_px4",
    "flux2_klein_unclamped",
    "flux2_klein_feathered_px4",
    "bagel_unclamped",
    "bagel_feathered_px4",
    "omnigen2_unclamped",
    "omnigen2_feathered_px4",
)

BASELINE_ARM_PAIRS: dict[str, tuple[str, str]] = {
    "anomagic": ("anomagic_unclamped", "anomagic_feathered_px4"),
    "flux2_klein": ("flux2_klein_unclamped", "flux2_klein_feathered_px4"),
    "bagel": ("bagel_unclamped", "bagel_feathered_px4"),
    "omnigen2": ("omnigen2_unclamped", "omnigen2_feathered_px4"),
}

_DATA_ROOT = Path("data")

DEFAULT_ANOMAGIC_SPACE_REPO = DEFAULT_MODELS_DIR / "ref_code" / "Anomagic_space"
DEFAULT_ANOMAGIC_MODEL_DIR = DEFAULT_MODELS_DIR / "external_sota" / "Anomagic"
DEFAULT_ANOMAGIC_BASE_SD_DIR = DEFAULT_MODELS_DIR / "external_sota" / "Realistic_Vision_V4.0_noVAE"

DEFAULT_FLUX2_MODEL_DIR = DEFAULT_MODELS_DIR / "black-forest-labs" / "FLUX.2-klein-base-4B"

DEFAULT_BAGEL_MODEL_DIR = DEFAULT_MODELS_DIR / "ByteDance-Seed" / "BAGEL-7B-MoT"
DEFAULT_BAGEL_REPO = DEFAULT_MODELS_DIR / "ref_code" / "Bagel"

DEFAULT_OMNIGEN2_MODEL_DIR = DEFAULT_MODELS_DIR / "external_sota" / "OmniGen2"
DEFAULT_OMNIGEN2_REPO = DEFAULT_MODELS_DIR / "ref_code" / "OmniGen2"

_RESULTS_ROOT = _DATA_ROOT / "work" / "final_paper_results"
DEFAULT_REF_ANOMAGIC_JSON = (
    _RESULTS_ROOT / "external_baselines" / "anomagic_pillar2" / "mvtec_u13_anomagic_aligned178a2eb.json"
)
DEFAULT_REF_FLUX2_JSON = (
    _RESULTS_ROOT / "pillar2_generation" / "flux2_klein_4b_gen_suite" / "mvtec_u13_flux2_klein_gen_suite.json"
)
DEFAULT_REF_BAGEL_JSON = (
    _RESULTS_ROOT / "pillar2_generation" / "bagel_7b_mot_gen_suite" / "mvtec_u13_bagel_gen_suite.json"
)
DEFAULT_REF_OMNIGEN2_JSON = (
    _RESULTS_ROOT / "pillar2_generation" / "omnigen2_gen_suite" / "mvtec_u13_omnigen2_gen_suite.json"
)

OMNIGEN2_OFFICIAL_NEGATIVE_PROMPT = (
    "(((deformed))), blurry, over saturation, bad anatomy, disfigured, poorly drawn face, "
    "mutation, mutated, (extra_limb), (ugly), (poorly drawn hands), fused fingers, messy drawing, "
    "broken legs censor, censored, censor_bar"
)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _mask_region_hint(mask_bool: np.ndarray) -> str:
    """Exact spatial region hint used by original Table 3 BAGEL & OmniGen2 scripts."""
    ys, xs = np.where(mask_bool)
    if ys.size == 0:
        return "center"
    h, w = mask_bool.shape
    cy = float(ys.mean()) / max(1, h)
    cx = float(xs.mean()) / max(1, w)
    row = "top" if cy < 1.0 / 3.0 else ("bottom" if cy > 2.0 / 3.0 else "middle")
    col = "left" if cx < 1.0 / 3.0 else ("right" if cx > 2.0 / 3.0 else "center")
    quad = "center" if (row == "middle" and col == "center") else f"{row}-{col}"
    x1, y1, x2, y2 = xs.min() / w, ys.min() / h, xs.max() / w, ys.max() / h
    return f"{quad} region (around [{x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f}])"


def _load_and_verify_manifest(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    cache_root = args.work_root / "synth_cache"
    manifest_path = cache_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. Run --phase prepare_manifest first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not args.categories:
        if manifest.get("split_ids_sha256") != EXPECTED_MVTEC_U13_SPLIT_SHA256:
            raise AssertionError(
                f"Manifest split_ids_sha256 mismatch: {manifest.get('split_ids_sha256')} "
                f"!= {EXPECTED_MVTEC_U13_SPLIT_SHA256}"
            )
        if int(manifest.get("total_test_ids", -1)) != EXPECTED_MVTEC_U13_TEST_IDS:
            raise AssertionError(
                f"Manifest total_test_ids mismatch: {manifest.get('total_test_ids')} "
                f"!= {EXPECTED_MVTEC_U13_TEST_IDS}"
            )
    return cache_root, manifest


def _is_existing_manifest_complete(args: argparse.Namespace) -> tuple[bool, str]:
    cache_root = args.work_root / "synth_cache"
    manifest_path = cache_root / "manifest.json"
    if not manifest_path.is_file():
        return False, "manifest.json missing"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"manifest unreadable: {exc}"

    all_cats = sorted(
        [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else list(MVTEC_U13)
    )
    if sorted(manifest.get("categories", [])) != all_cats:
        return False, "category list mismatch"
    if int(manifest.get("num_gen_per_cat", -1)) != int(args.num_gen_per_cat):
        return False, "num_gen_per_cat mismatch"
    if int(manifest.get("max_test_per_cat", -1)) != int(args.max_test_per_cat):
        return False, "max_test_per_cat mismatch"
    if int(manifest.get("feather_px", -1)) != int(args.feather_px):
        return False, "feather_px mismatch"
    if int(manifest.get("split_seed", -1)) != int(args.split_seed):
        return False, "split_seed mismatch"
    if all_cats == sorted(MVTEC_U13):
        if manifest.get("split_ids_sha256") != EXPECTED_MVTEC_U13_SPLIT_SHA256:
            return False, "split_ids_sha256 mismatch"
        if int(manifest.get("total_test_ids", -1)) != EXPECTED_MVTEC_U13_TEST_IDS:
            return False, "total_test_ids mismatch"

    tasks = manifest.get("tasks", [])
    expected_tasks = len(all_cats) * max(2, int(args.num_gen_per_cat))
    if len(tasks) != expected_tasks:
        return False, f"task count {len(tasks)} != {expected_tasks}"

    for cat in all_cats:
        if not (cache_root / "shared" / cat / "meta.json").is_file():
            return False, f"missing shared/{cat}/meta.json"
    for t in tasks:
        if not is_valid_png(cache_root / t["normal_rel"]):
            return False, f"invalid or missing {t['normal_rel']}"
        if not is_valid_png(cache_root / t["mask_rel"]):
            return False, f"invalid or missing {t['mask_rel']}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Baseline 1: Anomagic Wrapper (Verbatim from eval_anomagic_gen_suite.py)
# ---------------------------------------------------------------------------


class LocalAnomagicWrapper:
    """Offline local loader faithful to `yuxinjiang11/Anomagic` & `eval_anomagic_gen_suite.py`."""

    def __init__(
        self,
        anomagic_space_repo: Path,
        anomagic_model_dir: Path,
        base_sd_dir: Path,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        def _load_mod(name: str, path: Path):
            spec = importlib.util.spec_from_file_location(name, str(path))
            assert spec is not None and spec.loader is not None, f"Cannot load {path}"
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        from diffusers import (
            AutoencoderKL,
            DDIMScheduler,
            DPMSolverMultistepScheduler,
            StableDiffusionInpaintPipelineLegacy,
        )
        from peft import LoraConfig
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        ap_mod = _load_mod(
            "anomagic_attn_proc", anomagic_space_repo / "ip_adapter" / "attention_processor.py"
        )
        AttnProcessor = ap_mod.AttnProcessor2_0
        IPAttnProcessor = ap_mod.IPAttnProcessor2_0

        class ImageProjModel(nn.Module):
            def __init__(self, cross_attention_dim=1024, clip_embeddings_dim=1024, clip_extra_context_tokens=4):
                super().__init__()
                self.cross_attention_dim = cross_attention_dim
                self.clip_extra_context_tokens = clip_extra_context_tokens
                self.proj = nn.Linear(clip_embeddings_dim, clip_extra_context_tokens * cross_attention_dim)
                self.norm = nn.LayerNorm(cross_attention_dim)

            def forward(self, image_embeds):
                b = image_embeds.shape[0]
                out = self.proj(image_embeds).reshape(b, -1, self.cross_attention_dim)
                return self.norm(out)

        class SelfAttention(nn.Module):
            def __init__(self, in_channels, dev, dt=torch.float32):
                super().__init__()
                self.dtype = dt
                self.query = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1).to(dev, dtype=dt)
                self.key = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1).to(dev, dtype=dt)
                self.value = nn.Conv2d(in_channels, in_channels, kernel_size=1).to(dev, dtype=dt)
                self.gamma = nn.Parameter(torch.zeros(1, dtype=dt, device=dev))
                self.softmax = nn.Softmax(dim=-1)
                self.proj_out = nn.Linear(1280, 1024).to(dev, dtype=dt)

            def forward(self, x, mask=None):
                x = x.to(dtype=self.dtype).permute(0, 2, 1)
                bs, ch, hw = x.size()
                side = int(math.sqrt(hw))
                x = x.view(bs, ch, side, side)
                q = self.query(x).view(bs, -1, side * side).permute(0, 2, 1)
                k = self.key(x).view(bs, -1, side * side)
                v = self.value(x).view(bs, -1, side * side)
                scores = torch.bmm(q, k)
                if mask is not None:
                    m = nn.functional.interpolate(mask.to(dtype=self.dtype), size=(side, side), mode="nearest")
                    m = m.view(bs, 1, side * side)
                    scores = scores - (1.0 - m) * 1e6
                w = self.softmax(scores)
                out = torch.bmm(v, w.permute(0, 2, 1)).view(bs, ch, side, side)
                out = self.gamma * out + x
                out = out.view(bs, ch, side * side).permute(0, 2, 1)
                return self.proj_out(out)

        self.device = device
        self.dtype = dtype
        self.num_tokens = 4
        self._IPAttnProcessor = IPAttnProcessor

        vae_dir = (
            anomagic_model_dir
            / "models"
            / "sd-vae-ft-mse"
            / "snapshots"
            / "31f26fdeee1355a5c34592e401dd41e45d25a493"
        )
        if not vae_dir.is_dir():
            vae_dir = base_sd_dir / "vae"
        vae = AutoencoderKL.from_pretrained(str(vae_dir), torch_dtype=dtype).to(device)

        noise_scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            steps_offset=1,
        )
        self.pipe = StableDiffusionInpaintPipelineLegacy.from_pretrained(
            str(base_sd_dir),
            torch_dtype=dtype,
            scheduler=noise_scheduler,
            vae=vae,
            feature_extractor=None,
            safety_checker=None,
            low_cpu_mem_usage=True,
        ).to(device)
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.set_progress_bar_config(disable=True)

        # Install Anomagic IPAttnProcessor + UNet LoRA r=16
        unet = self.pipe.unet
        attn_procs = {}
        for name in unet.attn_processors.keys():
            cross_attention_dim = None if name.endswith("attn1.processor") else unet.config.cross_attention_dim
            if name.startswith("mid_block"):
                hidden_size = unet.config.block_out_channels[-1]
            elif name.startswith("up_blocks"):
                block_id = int(name[len("up_blocks.")])
                hidden_size = list(reversed(unet.config.block_out_channels))[block_id]
            elif name.startswith("down_blocks"):
                block_id = int(name[len("down_blocks.")])
                hidden_size = unet.config.block_out_channels[block_id]
            else:
                hidden_size = unet.config.cross_attention_dim
            if cross_attention_dim is None:
                attn_procs[name] = AttnProcessor()
            else:
                attn_procs[name] = IPAttnProcessor(
                    hidden_size=hidden_size,
                    cross_attention_dim=cross_attention_dim,
                    scale=1.0,
                    num_tokens=self.num_tokens,
                ).to(device, dtype=dtype)
        unet.set_attn_processor(attn_procs)
        for param in unet.parameters():
            param.requires_grad_(False)
        unet.add_adapter(
            LoraConfig(
                r=16,
                lora_alpha=16,
                init_lora_weights="gaussian",
                target_modules=["to_k", "to_q", "to_v", "to_out.0"],
            )
        )
        unet.to(device, dtype=dtype)

        # Load local CLIP image encoder (ViT-H/14, 1280 -> 1024)
        img_enc_dir = anomagic_model_dir / "models" / "image_encoder"
        self.image_encoder = (
            CLIPVisionModelWithProjection.from_pretrained(str(img_enc_dir), torch_dtype=dtype)
            .to(device)
            .eval()
        )
        self.clip_image_processor = CLIPImageProcessor()

        # SelfAttention + ImageProjModel
        self.attention_module = (
            SelfAttention(1280, device, dt=torch.float32).to(device, dtype=torch.float32).eval()
        )
        self.image_proj_model = (
            ImageProjModel(
                cross_attention_dim=unet.config.cross_attention_dim,
                clip_embeddings_dim=self.image_encoder.config.projection_dim,
                clip_extra_context_tokens=self.num_tokens,
            )
            .to(device, dtype=dtype)
            .eval()
        )

        # Load official Anomagic weights
        ip_sd = torch.load(str(anomagic_model_dir / "checkpoint" / "anomagic.bin"), map_location="cpu")
        att_sd = torch.load(
            str(anomagic_model_dir / "checkpoint" / "attention_module.bin"), map_location="cpu"
        )

        self.image_proj_model.load_state_dict(
            {k: v.to(dtype) for k, v in ip_sd["image_proj"].items()}, strict=True
        )
        ip_layers = nn.ModuleList(unet.attn_processors.values())
        ip_layers.load_state_dict(
            {k: v.to(dtype) for k, v in ip_sd["ip_adapter"].items()}, strict=True
        )
        if "unet" in ip_sd:
            missing, unexpected = unet.load_state_dict(
                {k: v.to(dtype) for k, v in ip_sd["unet"].items()}, strict=False
            )
            print(
                f"[Anomagic] Loaded UNet state: missing={len(missing)} unexpected={len(unexpected)}",
                flush=True,
            )
        att_weights = att_sd.get("att", att_sd)
        self.attention_module.load_state_dict(
            {k: v.to(dtype) for k, v in att_weights.items()}, strict=True
        )
        # Keep attention_module in fp32 so large_constant=1e6 never overflows fp16 (max 65504 -> 0*inf=NaN)
        self.attention_module = self.attention_module.float()
        self.attention_module.dtype = torch.float32

        # Load zero-leakage Real-IAD source exemplars
        ex_json = anomagic_model_dir / "source_exemplars" / "exemplars.json"
        ex_meta = json.loads(ex_json.read_text(encoding="utf-8"))
        self.exemplars: dict[str, tuple[Image.Image, Image.Image]] = {}
        for kind, info in ex_meta.items():
            self.exemplars[kind] = (
                Image.open(info["img"]).convert("RGB").resize((512, 512), Image.LANCZOS),
                Image.open(info["mask"]).convert("L").resize((512, 512), Image.NEAREST),
            )
        self._default_exemplar = next(iter(self.exemplars.values()))

    def _set_scale(self, scale: float) -> None:
        for proc in self.pipe.unet.attn_processors.values():
            if isinstance(proc, self._IPAttnProcessor):
                proc.scale = scale

    @torch.inference_mode()
    def _encode_long_text(self, text: str) -> torch.Tensor:
        tokenizer = self.pipe.tokenizer
        text_encoder = self.pipe.text_encoder
        max_len = tokenizer.model_max_length
        ids = tokenizer(
            text, padding="max_length", max_length=max_len, truncation=True, return_tensors="pt"
        ).input_ids.to(self.device)
        emb = text_encoder(input_ids=ids).last_hidden_state  # [1, 77, 768]
        return emb.mean(dim=1, keepdim=True).to(self.dtype)

    @torch.inference_mode()
    def _get_image_embeds(
        self, ref_pil: Image.Image, ref_mask_pil: Image.Image
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pv = (
            self.clip_image_processor(images=[ref_pil], return_tensors="pt")
            .pixel_values.to(self.device, dtype=self.dtype)
        )
        out = self.image_encoder(pv)
        last_hidden = out.last_hidden_state[:, :256, :].float()  # [1, 256, 1280]
        m64 = np.asarray(ref_mask_pil.resize((64, 64), Image.NEAREST).convert("L"), dtype=np.float32)
        m_t = torch.from_numpy((m64 > 127.0).astype(np.float32)).to(self.device).unsqueeze(0).unsqueeze(0)
        if m_t.sum() < 1.0:
            m_t = None
        img_emb = self.attention_module(last_hidden, m_t).to(self.dtype)  # [1, 256, 1024]
        img_prompt_embeds = self.image_proj_model(img_emb)
        uncond_embeds = self.image_proj_model(torch.zeros_like(img_emb))
        return img_prompt_embeds, uncond_embeds

    @torch.inference_mode()
    def generate(
        self,
        normal_pil: Image.Image,
        mask_bool: np.ndarray,
        prompt: str,
        defect_desc: str,
        *,
        num_steps: int = 20,
        strength: float = 0.6,
        ip_scale: float = 0.1,
        guidance_scale: float = 7.5,
        seed: int = 42,
    ) -> Image.Image:
        self._set_scale(ip_scale)
        ref_img, ref_mask = self.exemplars.get(defect_desc, self._default_exemplar)
        n512 = normal_pil.convert("RGB").resize((512, 512), Image.LANCZOS)
        m512 = (
            Image.fromarray((mask_bool.astype(np.uint8) * 255))
            .resize((512, 512), Image.NEAREST)
            .convert("L")
        )

        img_emb, uncond_img_emb = self._get_image_embeds(ref_img, ref_mask)
        txt_emb = self._encode_long_text(prompt)
        neg_emb = self._encode_long_text("monochrome, lowres, bad anatomy, worst quality, low quality")
        prompt_embeds = torch.cat([txt_emb, img_emb], dim=1)
        neg_prompt_embeds = torch.cat([neg_emb, uncond_img_emb], dim=1)

        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        res = self.pipe(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=neg_prompt_embeds,
            image=n512,
            mask_image=m512,
            strength=float(strength),
            guidance_scale=float(guidance_scale),
            num_inference_steps=int(num_steps),
            generator=gen,
        ).images[0]
        if res.size != normal_pil.size:
            res = res.resize(normal_pil.size, Image.LANCZOS)
        return res


# ---------------------------------------------------------------------------
# Baseline 2: FLUX.2-klein Wrapper (Verbatim from eval_flux2_klein_gen_suite.py)
# ---------------------------------------------------------------------------


class LocalFlux2KleinWrapper:
    """Official `diffusers.Flux2KleinPipeline` multi-reference defect editor."""

    def __init__(
        self,
        model_dir: Path,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        work_size: int = 512,
    ) -> None:
        from diffusers import Flux2KleinPipeline

        self.device = device
        self.dtype = dtype
        self.work_size = int(work_size)
        try:
            self.pipe = Flux2KleinPipeline.from_pretrained(str(model_dir), dtype=dtype).to(device)
        except TypeError:
            self.pipe = Flux2KleinPipeline.from_pretrained(str(model_dir), torch_dtype=dtype).to(device)
        self.pipe.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def generate(
        self,
        normal_pil: Image.Image,
        mask_bool: np.ndarray,
        prompt: str,
        *,
        num_steps: int = 50,
        guidance_scale: float = 4.0,
        seed: int = 42,
    ) -> Image.Image:
        work_sz = self.work_size
        n_work = normal_pil.convert("RGB").resize((work_sz, work_sz), Image.LANCZOS)
        mask_hw = rasterize_binary_mask_hw(mask_bool, work_sz, work_sz, device="cpu")
        mask_pil = make_mask_condition_pil(mask_hw[0, 0].numpy(), (work_sz, work_sz))

        gen_rng = torch.Generator(device=self.device).manual_seed(int(seed))
        # Exact official Flux2KleinPipeline multi-ref order aligned with DEFAULT_INJECT_PROMPT_TPL:
        # Image-1 = binary target mask, Image-2 = normal part
        raw_work = self.pipe(
            image=[mask_pil, n_work],
            prompt=prompt,
            height=work_sz,
            width=work_sz,
            num_inference_steps=int(num_steps),
            guidance_scale=float(guidance_scale),
            generator=gen_rng,
        ).images[0]
        if raw_work.size != normal_pil.size:
            return raw_work.resize(normal_pil.size, Image.LANCZOS)
        return raw_work


# ---------------------------------------------------------------------------
# Baseline 3: BAGEL-7B-MoT Wrapper (Verbatim from eval_bagel_gen_suite.py)
# ---------------------------------------------------------------------------


class LocalBagelWrapper:
    """Official ByteDance-Seed/BAGEL-7B-MoT native defect editor matching `eval_bagel_gen_suite.py`."""

    def __init__(
        self,
        model_dir: Path,
        bagel_repo: Path,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        edit_res: int = 512,
    ) -> None:
        try:
            from iadu.fixpoint.bagel_adapter import BagelFixpointAdapter
        except ImportError as exc:
            raise ImportError(
                "BAGEL baseline evaluation requires the optional external BAGEL adapter."
            ) from exc

        self.device = device
        self.edit_res = int(edit_res)
        self.adapter = BagelFixpointAdapter(
            model_dir=model_dir, bagel_repo=bagel_repo, device=device, dtype=dtype
        )
        m = self.adapter.model

        def _move(obj: Any) -> Any:
            if isinstance(obj, torch.Tensor):
                return obj.to(device)
            if isinstance(obj, dict):
                return {k: _move(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_move(v) for v in obj]
            if isinstance(obj, tuple):
                return tuple(_move(v) for v in obj)
            return obj

        for fn_name in ("prepare_start_tokens", "prepare_vae_latent_cfg"):
            if hasattr(m, fn_name):
                orig = getattr(m, fn_name)

                def _wrapped(*args: Any, _orig=orig, **kwargs: Any) -> Any:
                    return _move(_orig(*args, **kwargs))

                setattr(m, fn_name, _wrapped)

    @torch.no_grad()
    def generate(
        self,
        normal_pil: Image.Image,
        mask_bool: np.ndarray,
        base_prompt: str,
        *,
        num_timesteps: int = 28,
        cfg_text_scale: float = 4.0,
        cfg_img_scale: float = 2.0,
        seed: int = 42,
    ) -> Image.Image:
        inf = self.adapter.inferencer
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        q_512 = normal_pil.convert("RGB").resize((self.edit_res, self.edit_res), Image.LANCZOS)
        loc_hint = _mask_region_hint(mask_bool)
        prompt = (
            f"{base_prompt} Place the defect strictly in the {loc_hint}, "
            "keeping the rest of the image completely unchanged."
        )
        out_list = inf.interleave_inference(
            [q_512, prompt],
            think=False,
            understanding_output=False,
            num_timesteps=int(num_timesteps),
            cfg_text_scale=float(cfg_text_scale),
            cfg_img_scale=float(cfg_img_scale),
            image_shapes=(self.edit_res, self.edit_res),
        )
        edited = out_list[-1]
        if not isinstance(edited, Image.Image):
            edited = q_512
        if edited.size != normal_pil.size:
            edited = edited.resize(normal_pil.size, Image.LANCZOS)
        return edited


# ---------------------------------------------------------------------------
# Baseline 4: OmniGen2 Wrapper (Verbatim from eval_omnigen2_gen_suite.py)
# ---------------------------------------------------------------------------


class LocalOmniGen2Wrapper:
    """Official OmniGen2/OmniGen2 native defect editor matching `eval_omnigen2_gen_suite.py`."""

    def __init__(
        self,
        model_dir: Path,
        omnigen2_repo: Path,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        edit_res: int = 512,
    ) -> None:
        if str(omnigen2_repo) not in sys.path:
            sys.path.insert(0, str(omnigen2_repo))
        from diffusers.models.autoencoders import AutoencoderKL
        from omnigen2.models.transformers.transformer_omnigen2 import OmniGen2Transformer2DModel
        from omnigen2.pipelines.omnigen2.pipeline_omnigen2 import OmniGen2Pipeline
        from omnigen2.schedulers.scheduling_flow_match_euler_discrete import (
            FlowMatchEulerDiscreteScheduler,
        )
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.device = device
        self.dtype = dtype
        self.edit_res = int(edit_res)

        mllm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_dir / "mllm"),
            dtype=dtype,
            attn_implementation="sdpa",
        )
        processor = AutoProcessor.from_pretrained(str(model_dir / "mllm_processor"))
        transformer = OmniGen2Transformer2DModel.from_pretrained(
            str(model_dir),
            subfolder="transformer",
            torch_dtype=dtype,
        )
        vae = AutoencoderKL.from_pretrained(
            str(model_dir),
            subfolder="vae",
            torch_dtype=dtype,
        )
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            str(model_dir),
            subfolder="scheduler",
        )
        self.pipeline = OmniGen2Pipeline(
            transformer=transformer,
            vae=vae,
            scheduler=scheduler,
            mllm=mllm,
            processor=processor,
        ).to(device)
        self.pipeline.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def generate(
        self,
        normal_pil: Image.Image,
        mask_bool: np.ndarray,
        base_prompt: str,
        *,
        num_steps: int = 50,
        text_guidance_scale: float = 5.0,
        image_guidance_scale: float = 2.0,
        seed: int = 42,
    ) -> Image.Image:
        q_in = normal_pil.convert("RGB").resize((self.edit_res, self.edit_res), Image.LANCZOS)
        loc_hint = _mask_region_hint(mask_bool)
        prompt = (
            f"{base_prompt} Place the defect strictly in the {loc_hint}, "
            "keeping the rest of the image completely unchanged."
        )
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        res = self.pipeline(
            prompt=prompt,
            input_images=[q_in],
            width=self.edit_res,
            height=self.edit_res,
            max_pixels=self.edit_res * self.edit_res,
            max_input_image_side_length=self.edit_res,
            align_res=True,
            num_inference_steps=int(num_steps),
            max_sequence_length=1024,
            text_guidance_scale=float(text_guidance_scale),
            image_guidance_scale=float(image_guidance_scale),
            cfg_range=(0.0, 1.0),
            negative_prompt=OMNIGEN2_OFFICIAL_NEGATIVE_PROMPT,
            num_images_per_prompt=1,
            generator=gen,
            output_type="pil",
        )
        edited = res.images[0] if (res.images and isinstance(res.images[0], Image.Image)) else q_in
        if edited.size != normal_pil.size:
            edited = edited.resize(normal_pil.size, Image.LANCZOS)
        return edited


# ---------------------------------------------------------------------------
# Phase: check_paths (Offline Static Path Integrity Verification)
# ---------------------------------------------------------------------------


def run_check_paths(args: argparse.Namespace) -> int:
    checks: list[tuple[str, Path, str]] = [
        ("mmad_mvtec_zip", args.mmad_dir / "MVTec-AD.zip", "file"),
        ("dinov2_dir", args.dinov2_path, "dir"),
        ("resnet18_weights", args.resnet_weights, "file"),
        ("anomagic_space_repo", args.anomagic_space_repo / "ip_adapter" / "attention_processor.py", "file"),
        ("anomagic_ckpt_bin", args.anomagic_model_dir / "checkpoint" / "anomagic.bin", "file"),
        ("anomagic_attn_bin", args.anomagic_model_dir / "checkpoint" / "attention_module.bin", "file"),
        ("anomagic_image_encoder", args.anomagic_model_dir / "models" / "image_encoder", "dir"),
        ("anomagic_exemplars_json", args.anomagic_model_dir / "source_exemplars" / "exemplars.json", "file"),
        ("anomagic_base_sd_dir", args.anomagic_base_sd_dir / "model_index.json", "file"),
        ("flux2_model_index", args.flux2_model_dir / "model_index.json", "file"),
        ("flux2_transformer", args.flux2_model_dir / "transformer", "dir"),
        ("bagel_ema_safetensors", args.bagel_model_dir / "ema.safetensors", "file"),
        ("bagel_ae_safetensors", args.bagel_model_dir / "ae.safetensors", "file"),
        ("bagel_repo_inferencer", args.bagel_repo / "inferencer.py", "file"),
        ("omnigen2_mllm", args.omnigen2_model_dir / "mllm", "dir"),
        ("omnigen2_mllm_processor", args.omnigen2_model_dir / "mllm_processor", "dir"),
        ("omnigen2_transformer", args.omnigen2_model_dir / "transformer", "dir"),
        ("omnigen2_vae", args.omnigen2_model_dir / "vae", "dir"),
        ("omnigen2_scheduler", args.omnigen2_model_dir / "scheduler", "dir"),
        (
            "omnigen2_repo_pipeline",
            args.omnigen2_repo / "omnigen2" / "pipelines" / "omnigen2" / "pipeline_omnigen2.py",
            "file",
        ),
    ]
    report: dict[str, Any] = {"ok": True, "missing": [], "checked": {}}
    for name, path, kind in checks:
        exists = path.is_file() if kind == "file" else path.is_dir()
        non_empty = (path.stat().st_size > 0) if (exists and kind == "file") else exists
        report["checked"][name] = {"path": str(path), "kind": kind, "ok": bool(non_empty)}
        if not non_empty:
            report["ok"] = False
            report["missing"].append(f"{name}: {path}")

    # Verify all exemplar files listed inside Anomagic exemplars.json
    ex_json = args.anomagic_model_dir / "source_exemplars" / "exemplars.json"
    if ex_json.is_file():
        ex_meta = json.loads(ex_json.read_text(encoding="utf-8"))
        for kind_name, info in ex_meta.items():
            for field in ("img", "mask"):
                ep = Path(info[field])
                ok = ep.is_file() and ep.stat().st_size > 0
                report["checked"][f"anomagic_exemplar_{kind_name}_{field}"] = {
                    "path": str(ep),
                    "kind": "file",
                    "ok": bool(ok),
                }
                if not ok:
                    report["ok"] = False
                    report["missing"].append(f"anomagic_exemplar_{kind_name}_{field}: {ep}")

    # Also report optional Table 3 reference JSONs & symmetric summary presence
    optional_refs = {
        "ref_anomagic_json": args.ref_anomagic_json,
        "ref_flux2_json": args.ref_flux2_json,
        "ref_bagel_json": args.ref_bagel_json,
        "ref_omnigen2_json": args.ref_omnigen2_json,
        "symmetric_summary_json": args.symmetric_summary_json
        or (args.work_root / "p1_symmetric_5seed_summary.json"),
    }
    report["optional_refs"] = {k: {"path": str(v), "exists": v.is_file()} for k, v in optional_refs.items()}
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0 if report["ok"] else 1


# ---------------------------------------------------------------------------
# Phase 0: Reuse or Materialize Deterministic Manifest & Shared Cache
# ---------------------------------------------------------------------------


def run_prepare_manifest(args: argparse.Namespace) -> int:
    t0 = time.time()
    ok, reason = _is_existing_manifest_complete(args)
    cache_root = args.work_root / "synth_cache"
    manifest_path = cache_root / "manifest.json"
    if ok:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(
            json.dumps(
                {
                    "phase": "prepare_manifest",
                    "status": "REUSED_EXISTING",
                    "manifest": str(manifest_path),
                    "num_categories": manifest["num_categories"],
                    "total_test_ids": manifest["total_test_ids"],
                    "total_synth_tasks": manifest["total_synth_tasks"],
                    "split_ids_sha256": manifest["split_ids_sha256"],
                    "elapsed_s": round(time.time() - t0, 2),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    print(
        f"[prepare_manifest] Shared cache not reusable ({reason}); delegating to exact "
        f"eval_p1_symmetric_5seed.run_prepare_manifest ...",
        flush=True,
    )
    sym_args = argparse.Namespace(
        work_root=args.work_root,
        mmad_dir=args.mmad_dir,
        categories=args.categories,
        num_gen_per_cat=args.num_gen_per_cat,
        max_test_per_cat=args.max_test_per_cat,
        feather_px=args.feather_px,
        split_seed=args.split_seed,
        anomalyany_json=DEFAULT_ANOMALYANY_JSON,
        ref_in_ode_json=DEFAULT_REF_IN_ODE_JSON,
    )
    return _sym_run_prepare_manifest(sym_args)


# ---------------------------------------------------------------------------
# Phase 1-4: Uniform Image-Level Sharded Baseline Generation (8 Workers)
# ---------------------------------------------------------------------------


def _run_gen_baseline(args: argparse.Namespace, baseline_key: str) -> int:
    t0 = time.time()
    cache_root, manifest = _load_and_verify_manifest(args)
    arm_uncl, arm_feat = BASELINE_ARM_PAIRS[baseline_key]

    tasks = list(manifest["tasks"])
    w_idx = int(args.worker_idx)
    n_workers = int(args.num_workers)
    if n_workers < 1 or not (0 <= w_idx < n_workers):
        raise ValueError(f"Invalid worker_idx={w_idx} for num_workers={n_workers}")

    my_tasks = [t for t in tasks if int(t["global_idx"]) % n_workers == w_idx]
    pending: list[dict[str, Any]] = []
    skipped = 0
    for t in my_tasks:
        cat = str(t["category"])
        gi = int(t["gi"])
        p_uncl = cache_root / arm_uncl / cat / f"gen_{gi:03d}.png"
        p_feat = cache_root / arm_feat / cat / f"gen_{gi:03d}.png"
        if is_valid_png(p_uncl) and is_valid_png(p_feat):
            skipped += 1
        else:
            pending.append(t)

    tag = f"gen_{baseline_key} w={w_idx:02d}/{n_workers:02d}"
    print(
        f"[{tag}] assigned={len(my_tasks)} cached_skip={skipped} pending={len(pending)}",
        flush=True,
    )

    gen_times_s: list[float] = []
    if pending:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        t_load = time.time()
        if baseline_key == "anomagic":
            wrapper: Any = LocalAnomagicWrapper(
                args.anomagic_space_repo,
                args.anomagic_model_dir,
                args.anomagic_base_sd_dir,
                device=device,
                dtype=torch.float16 if device.startswith("cuda") else torch.float32,
            )
        elif baseline_key == "flux2_klein":
            wrapper = LocalFlux2KleinWrapper(
                args.flux2_model_dir,
                device=device,
                dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
                work_size=int(args.work_size),
            )
        elif baseline_key == "bagel":
            wrapper = LocalBagelWrapper(
                args.bagel_model_dir,
                args.bagel_repo,
                device=device,
                dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
                edit_res=int(args.work_size),
            )
        elif baseline_key == "omnigen2":
            wrapper = LocalOmniGen2Wrapper(
                args.omnigen2_model_dir,
                args.omnigen2_repo,
                device=device,
                dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
                edit_res=int(args.work_size),
            )
        else:
            raise ValueError(f"Unknown baseline_key: {baseline_key}")

        print(f"[{tag}] Loaded {baseline_key} on {device} in {time.time() - t_load:.1f}s", flush=True)

        for k_i, t in enumerate(pending, start=1):
            cat = str(t["category"])
            gi = int(t["gi"])
            p_uncl = cache_root / arm_uncl / cat / f"gen_{gi:03d}.png"
            p_feat = cache_root / arm_feat / cat / f"gen_{gi:03d}.png"

            n_pil = Image.open(cache_root / t["normal_rel"]).convert("RGB")
            m_bool = np.asarray(Image.open(cache_root / t["mask_rel"]).convert("L")) > 127
            prompt = str(t["prompt"])
            defect_desc = str(t["defect_desc"])
            ode_seed = int(t["ode_seed"])

            if is_valid_png(p_uncl):
                raw_pil = Image.open(p_uncl).convert("RGB")
            else:
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                tg0 = time.perf_counter()
                if baseline_key == "anomagic":
                    raw_pil = wrapper.generate(
                        n_pil,
                        m_bool,
                        prompt,
                        defect_desc,
                        num_steps=int(args.anomagic_steps),
                        strength=float(args.anomagic_strength),
                        ip_scale=float(args.anomagic_ip_scale),
                        guidance_scale=float(args.anomagic_guidance_scale),
                        seed=ode_seed,
                    )
                elif baseline_key == "flux2_klein":
                    raw_pil = wrapper.generate(
                        n_pil,
                        m_bool,
                        prompt,
                        num_steps=int(args.flux2_steps),
                        guidance_scale=float(args.flux2_guidance_scale),
                        seed=ode_seed,
                    )
                elif baseline_key == "bagel":
                    raw_pil = wrapper.generate(
                        n_pil,
                        m_bool,
                        prompt,
                        num_timesteps=int(args.bagel_steps),
                        cfg_text_scale=float(args.bagel_cfg_text_scale),
                        cfg_img_scale=float(args.bagel_cfg_img_scale),
                        seed=ode_seed,
                    )
                elif baseline_key == "omnigen2":
                    raw_pil = wrapper.generate(
                        n_pil,
                        m_bool,
                        prompt,
                        num_steps=int(args.omnigen2_steps),
                        text_guidance_scale=float(args.omnigen2_text_guidance_scale),
                        image_guidance_scale=float(args.omnigen2_image_guidance_scale),
                        seed=ode_seed,
                    )
                else:
                    raise ValueError(baseline_key)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                dt = time.perf_counter() - tg0
                gen_times_s.append(round(dt, 4))
                atomic_save_png(raw_pil, p_uncl)

            feat_pil = soft_feather_composite(n_pil, raw_pil, m_bool, feather_px=int(args.feather_px))
            atomic_save_png(feat_pil, p_feat)

            if k_i % 4 == 0 or k_i == len(pending):
                last_dt = gen_times_s[-1] if gen_times_s else 0.0
                print(
                    f"[{tag}] ({k_i}/{len(pending)}) {cat}/gen_{gi:03d} "
                    f"last={last_dt:.2f}s elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    timing_path = cache_root / "timings" / f"{baseline_key}_w{w_idx:02d}_of_{n_workers:02d}.json"
    atomic_write_json(
        timing_path,
        {
            "phase": f"gen_{baseline_key}",
            "baseline": baseline_key,
            "arms": [arm_uncl, arm_feat],
            "worker_idx": w_idx,
            "num_workers": n_workers,
            "assigned": len(my_tasks),
            "cached_skipped": skipped,
            "generated": len(gen_times_s),
            "gen_times_s": gen_times_s,
            "elapsed_s": round(time.time() - t0, 2),
        },
    )
    print(f"[{tag}] COMPLETE in {time.time() - t0:.1f}s", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Phase 5: 8-Arm x 5-Seed G1/G2/G3 Evaluation (8 GPUs, Collision-Free Cache)
# ---------------------------------------------------------------------------


def _resolve_eval_arms(args: argparse.Namespace) -> list[str]:
    if not args.arms:
        return list(ALL_8_BASELINE_ARMS)
    req = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in req if a not in ALL_8_BASELINE_ARMS]
    if unknown:
        raise ValueError(f"Unknown arm(s): {unknown}. Valid: {list(ALL_8_BASELINE_ARMS)}")
    return req


def run_eval_g123_5seed(args: argparse.Namespace) -> int:
    assert_generation_target_allowed("mvtec_ad", args.allow_heldout_final, args.mmad_dir)
    t0 = time.time()

    cache_root, manifest = _load_and_verify_manifest(args)
    eval_cat_dir = args.work_root / "eval_cats_baselines"
    eval_cat_dir.mkdir(parents=True, exist_ok=True)

    eval_arms = _resolve_eval_arms(args)
    all_cats = list(manifest["categories"])
    shard_cats = assign_categories_shard(all_cats, int(args.shard_idx), int(args.num_shards))
    g3_seeds = [int(s.strip()) for s in args.g3_seeds.split(",") if s.strip()]
    if not g3_seeds:
        raise ValueError("--g3-seeds must contain at least one seed")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    print(
        f"[eval_baselines_g123_5seed s={args.shard_idx}/{args.num_shards}] device={device} "
        f"cats={shard_cats} arms={len(eval_arms)} g3_seeds={g3_seeds}",
        flush=True,
    )

    cat_results: dict[str, dict[str, Any]] = {}
    pending_cats: list[str] = []
    for cat in shard_cats:
        cp = eval_cat_dir / f"{cat}.json"
        if cp.is_file():
            try:
                cached = json.loads(cp.read_text(encoding="utf-8"))
                if (
                    cached.get("g3_seeds") == g3_seeds
                    and sorted(cached.get("arms", [])) == sorted(eval_arms)
                    and cached.get("split_ids") == manifest["split_ids_per_category"][cat]
                ):
                    cat_results[cat] = cached
                    print(
                        f"[eval_baselines_g123_5seed s={args.shard_idx}] Resume hit for {cat} ({cp})",
                        flush=True,
                    )
                    continue
            except Exception:
                pass
        pending_cats.append(cat)

    if pending_cats:
        from iadu.fixpoint.radio_comparator import FrozenGeometricRuler

        ruler = FrozenGeometricRuler("dinov2", args.dinov2_path, device=device, dtype=dtype)
        by_cat, zstore = load_heldout_category_samples(
            args.mmad_dir, "mvtec_ad", allow_heldout_final=True, categories=pending_cats
        )
        member_ids_by_cat = load_heldout_member_ids(args.mmad_dir, "mvtec_ad", categories=pending_cats)

        try:
            for cat in sorted(pending_cats):
                tc = time.time()
                cat_meta = json.loads((cache_root / "shared" / cat / "meta.json").read_text(encoding="utf-8"))
                n_gen = int(cat_meta["num_gen_per_cat"])

                # Verify every arm x n_gen cached PNG exists before launching G1/G2/G3
                arm_pils: dict[str, list[Image.Image]] = {}
                for arm in eval_arms:
                    imgs: list[Image.Image] = []
                    for gi in range(n_gen):
                        p = cache_root / arm / cat / f"gen_{gi:03d}.png"
                        if not is_valid_png(p):
                            raise FileNotFoundError(f"Missing or corrupt cached image: {p}")
                        imgs.append(Image.open(p).convert("RGB"))
                    arm_pils[arm] = imgs

                base_normals = [
                    Image.open(cache_root / "shared" / cat / f"normal_{gi:03d}.png").convert("RGB")
                    for gi in range(n_gen)
                ]
                target_masks = [
                    np.asarray(Image.open(cache_root / "shared" / cat / f"mask_{gi:03d}.png").convert("L"))
                    > 127
                    for gi in range(n_gen)
                ]

                # Exact 178a2eb split & DINOv2 reference bank (bit-exact with eval_p1_symmetric_5seed.py)
                items = by_cat[cat]
                m_ids = member_ids_by_cat[cat]
                assert len(items) == len(m_ids), f"ID length mismatch for {cat}: {len(items)} != {len(m_ids)}"
                paired = list(zip(items, m_ids))
                train_normals = [s for s, _ in paired if s.split == "train" and s.label == 0]
                test_anoms_p = [(s, mid) for s, mid in paired if s.split == "test" and s.label == 1]
                test_normals_p = [(s, mid) for s, mid in paired if s.split == "test" and s.label == 0]

                rng = random.Random(f"gen-{cat}-{args.split_seed}")
                anoms_shuffled = list(test_anoms_p)
                rng.shuffle(anoms_shuffled)
                if len(anoms_shuffled) >= 4:
                    split_k = max(2, min(int(args.num_gen_per_cat), len(anoms_shuffled) // 2))
                    eval_anoms_p = anoms_shuffled[split_k:]
                else:
                    eval_anoms_p = anoms_shuffled
                if len(eval_anoms_p) > args.max_test_per_cat // 2:
                    eval_anoms_p = eval_anoms_p[: args.max_test_per_cat // 2]
                eval_norms_p = rng.sample(
                    test_normals_p,
                    min(len(test_normals_p), max(len(eval_anoms_p), args.max_test_per_cat // 2)),
                )

                split_ids_cat = {
                    "eval_anom_ids": [mid for _, mid in eval_anoms_p],
                    "eval_norm_ids": [mid for _, mid in eval_norms_p],
                }
                assert split_ids_cat == manifest["split_ids_per_category"][cat], (
                    f"Split ID mismatch for {cat} vs manifest!"
                )

                eval_anoms = [s for s, _ in eval_anoms_p]
                eval_norms = [s for s, _ in eval_norms_p]
                eval_test = eval_anoms + eval_norms
                eval_test_pils = [s.image_loader() for s in eval_test]
                eval_test_masks = [s.mask_loader(args.eval_size, args.eval_size) for s in eval_test]
                eval_test_labels = [int(s.label) for s in eval_test]

                ref_pick = rng.sample(train_normals, min(len(train_normals), 4))
                ref_tensors = torch.cat(
                    [_pil_to_01_tensor(s.image_loader(), args.ruler_size, device) for s in ref_pick],
                    dim=0,
                )
                ref_bank = ruler.encode_reference_bank(ref_tensors)

                real_anom_pils = [s.image_loader() for s in eval_anoms]
                real_anom_masks = [s.mask_loader(args.eval_size, args.eval_size) for s in eval_anoms]
                real_anom_feats = extract_multilayer_defect_features(
                    ruler, real_anom_pils, real_anom_masks, ruler_size=args.ruler_size
                )

                zero_masks_tr = [np.zeros((args.eval_size, args.eval_size), dtype=bool) for _ in range(n_gen)]
                g1_arms: dict[str, dict[str, float]] = {}
                g2_arms: dict[str, dict[str, float]] = {}
                g3_arms: dict[str, dict[str, dict[str, float]]] = {}

                for arm in eval_arms:
                    gen_list = arm_pils[arm]
                    g1_arms[arm] = evaluate_g1_mask_fidelity(
                        base_normals,
                        gen_list,
                        target_masks,
                        ruler=ruler,
                        ref_bank=ref_bank,
                        ruler_size=args.ruler_size,
                        eval_size=args.eval_size,
                    )
                    syn_feats = extract_multilayer_defect_features(
                        ruler, gen_list, target_masks, ruler_size=args.ruler_size
                    )
                    g2_arms[arm] = {
                        "fd_dinov2": compute_fd_dinov2(real_anom_feats, syn_feats),
                        "ic_diversity": compute_ic_diversity(syn_feats),
                    }
                    tr_imgs = list(base_normals) + list(gen_list)
                    tr_masks = zero_masks_tr + [m.astype(bool) for m in target_masks]
                    g3_arms[arm] = {}
                    for g3_sd in g3_seeds:
                        g3_arms[arm][str(g3_sd)] = train_and_eval_downstream_unet(
                            tr_imgs,
                            tr_masks,
                            eval_test_pils,
                            eval_test_masks,
                            eval_test_labels,
                            img_size=int(args.g3_img_size),
                            base_ch=int(args.unet_base_ch),
                            epochs=int(args.unet_epochs),
                            topk_frac=float(args.topk_frac),
                            backbone="resnet18_unet",
                            resnet_weights=args.resnet_weights,
                            device=device,
                            seed=int(g3_sd),
                        )

                cat_payload = {
                    "category": cat,
                    "arms": list(eval_arms),
                    "g3_seeds": g3_seeds,
                    "split_ids": split_ids_cat,
                    "g1": g1_arms,
                    "g2": g2_arms,
                    "g3_by_seed": g3_arms,
                    "elapsed_s": round(time.time() - tc, 2),
                }
                atomic_write_json(eval_cat_dir / f"{cat}.json", cat_payload)
                cat_results[cat] = cat_payload

                summary_arms = [
                    a
                    for a in (
                        "anomagic_feathered_px4",
                        "flux2_klein_feathered_px4",
                        "bagel_feathered_px4",
                        "omnigen2_feathered_px4",
                    )
                    if a in g1_arms
                ]
                print(
                    f"[eval_baselines_g123_5seed s={args.shard_idx}] cat={cat} ({cat_payload['elapsed_s']:.1f}s) | "
                    + " | ".join(
                        f"{arm}: psnr={g1_arms[arm]['outside_psnr_db']:.1f}, "
                        f"pAP5={np.mean([g3_arms[arm][str(sd)]['pixel_ap'] for sd in g3_seeds]):.3f}, "
                        f"PRO5={np.mean([g3_arms[arm][str(sd)]['aupro30'] for sd in g3_seeds]):.3f}"
                        for arm in summary_arms
                    ),
                    flush=True,
                )
        finally:
            zstore.close()

    shard_out = args.out or (
        args.work_root / "eval_shards_baselines" / f"shard_{args.shard_idx}_of_{args.num_shards}.json"
    )
    shard_payload = {
        "phase": "eval_g123_5seed",
        "shard_idx": int(args.shard_idx),
        "num_shards": int(args.num_shards),
        "categories": sorted(cat_results.keys()),
        "arms": list(eval_arms),
        "g3_seeds": g3_seeds,
        "elapsed_s": round(time.time() - t0, 2),
        "per_category": cat_results,
    }
    atomic_write_json(shard_out, shard_payload)
    print(
        f"[eval_baselines_g123_5seed s={args.shard_idx}] Saved {shard_out} ({shard_payload['elapsed_s']}s)",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Phase 6: Merge All 13 Categories + Table 3 Full Reconciliation vs UniFlow-IAD
# ---------------------------------------------------------------------------


def _build_combined_table3_reconciliation(
    *,
    sym_summary_path: Path,
    cats: list[str],
    g3_seeds: list[int],
    seed_strs: list[str],
    split_sha: str,
    baseline_arms: list[str],
    g1_summary: Mapping[str, Mapping[str, float]],
    g2_summary: Mapping[str, Mapping[str, float]],
    g3_5seed_summary: Mapping[str, Mapping[str, Any]],
    g3_per_seed_macro: Mapping[str, Mapping[str, Any]],
    g3_per_cat_5seed: Mapping[str, Mapping[str, Any]],
    g3_pc: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    if not sym_summary_path.is_file():
        return {
            "status": "pending_symmetric_summary",
            "symmetric_summary_path": str(sym_summary_path),
            "note": (
                "p1_symmetric_5seed_summary.json not found yet; re-run `--phase merge` once "
                "UniFlow-IAD + AnomalyAny 5-seed job finishes to populate all-13-arm paired statistics."
            ),
        }

    sym = json.loads(sym_summary_path.read_text(encoding="utf-8"))
    if sym.get("split_ids_sha256") != split_sha:
        return {
            "status": "mismatch_split_sha256",
            "symmetric_summary_path": str(sym_summary_path),
            "ours_split_sha256": split_sha,
            "symmetric_split_sha256": sym.get("split_ids_sha256"),
        }
    if sorted(sym.get("categories", [])) != cats:
        return {
            "status": "mismatch_categories",
            "symmetric_summary_path": str(sym_summary_path),
            "ours_categories": cats,
            "symmetric_categories": sorted(sym.get("categories", [])),
        }
    if [int(s) for s in sym.get("g3_seeds", [])] != g3_seeds:
        return {
            "status": "mismatch_g3_seeds",
            "symmetric_summary_path": str(sym_summary_path),
            "ours_g3_seeds": g3_seeds,
            "symmetric_g3_seeds": sym.get("g3_seeds"),
        }

    sym_arms = list(sym.get("arms", SYMMETRIC_5_ARMS))
    preferred_order = [
        # Unclamped regime (Table 3 top block)
        "uniflow_k1_unclamped",
        "anomagic_unclamped",
        "anomalyany_unclamped",
        "flux2_klein_unclamped",
        "bagel_unclamped",
        "omnigen2_unclamped",
        # Feathered px=4 regime (Table 3 bottom block)
        "uniflow_k1_in_ode",
        "uniflow_k1_posthoc_feathered",
        "anomagic_feathered_px4",
        "anomalyany_feathered_px4",
        "flux2_klein_feathered_px4",
        "bagel_feathered_px4",
        "omnigen2_feathered_px4",
    ]
    all_present = set(sym_arms) | set(baseline_arms)
    ordered_arms = [a for a in preferred_order if a in all_present] + [
        a for a in sorted(all_present) if a not in preferred_order
    ]

    comb_g1: dict[str, Any] = {}
    comb_g2: dict[str, Any] = {}
    comb_g3_5seed: dict[str, Any] = {}
    comb_g3_per_seed: dict[str, Any] = {}
    comb_g3_cat_5seed: dict[str, Any] = {}
    comb_g3_pc: dict[str, Any] = {}

    for a in sym_arms:
        comb_g1[a] = sym["g1_summary"][a]
        comb_g2[a] = sym["g2_summary"][a]
        comb_g3_5seed[a] = sym["g3_5seed_summary"][a]
        comb_g3_per_seed[a] = sym["g3_per_seed_macro"][a]
        comb_g3_cat_5seed[a] = sym["g3_per_category_5seed"][a]
        comb_g3_pc[a] = sym["g3_per_seed_per_category"][a]
    for a in baseline_arms:
        comb_g1[a] = dict(g1_summary[a])
        comb_g2[a] = dict(g2_summary[a])
        comb_g3_5seed[a] = g3_5seed_summary[a]
        comb_g3_per_seed[a] = g3_per_seed_macro[a]
        comb_g3_cat_5seed[a] = g3_per_cat_5seed[a]
        comb_g3_pc[a] = g3_pc[a]

    def _cat_vec_5seed(arm: str, mk: str) -> list[float]:
        return [float(comb_g3_cat_5seed[arm][c][mk]["mean"]) for c in cats]

    def _cat_vec_seed(arm: str, mk: str, ss: str) -> list[float]:
        return [float(comb_g3_pc[arm][ss][c][mk]) for c in cats]

    s0_str = seed_strs[0]
    paired_specs: list[tuple[str, str, str]] = []
    uncl_baselines = [
        a
        for a in (
            "anomagic_unclamped",
            "anomalyany_unclamped",
            "flux2_klein_unclamped",
            "bagel_unclamped",
            "omnigen2_unclamped",
        )
        if a in all_present
    ]
    feat_baselines = [
        a
        for a in (
            "anomagic_feathered_px4",
            "anomalyany_feathered_px4",
            "flux2_klein_feathered_px4",
            "bagel_feathered_px4",
            "omnigen2_feathered_px4",
        )
        if a in all_present
    ]
    if "uniflow_k1_unclamped" in all_present:
        for b in uncl_baselines:
            paired_specs.append((f"uniflow_k1_unclamped_minus_{b}", "uniflow_k1_unclamped", b))
    if "uniflow_k1_in_ode" in all_present:
        for b in feat_baselines:
            paired_specs.append((f"uniflow_k1_in_ode_minus_{b}", "uniflow_k1_in_ode", b))
    if "uniflow_k1_posthoc_feathered" in all_present:
        for b in feat_baselines:
            paired_specs.append(
                (f"uniflow_k1_posthoc_feathered_minus_{b}", "uniflow_k1_posthoc_feathered", b)
            )

    paired_5seed: dict[str, Any] = {}
    paired_seed42: dict[str, Any] = {}
    for label, arm_a, arm_b in paired_specs:
        paired_5seed[label] = {
            mk: paired_bootstrap_wilcoxon(
                _cat_vec_5seed(arm_a, mk),
                _cat_vec_5seed(arm_b, mk),
                categories=cats,
                n_bootstrap=4000,
                seed=42,
            )
            for mk in STAT_METRICS
        }
        paired_seed42[label] = {
            mk: paired_bootstrap_wilcoxon(
                _cat_vec_seed(arm_a, mk, s0_str),
                _cat_vec_seed(arm_b, mk, s0_str),
                categories=cats,
                n_bootstrap=4000,
                seed=42,
            )
            for mk in STAT_METRICS
        }

    return {
        "status": "complete_13arms" if len(ordered_arms) == 13 else f"complete_{len(ordered_arms)}arms",
        "symmetric_summary_path": str(sym_summary_path),
        "split_ids_sha256": split_sha,
        "categories": cats,
        "g3_seeds": g3_seeds,
        "arms_order": ordered_arms,
        "g1_summary": {a: comb_g1[a] for a in ordered_arms},
        "g2_summary": {a: comb_g2[a] for a in ordered_arms},
        "g3_5seed_summary": {a: comb_g3_5seed[a] for a in ordered_arms},
        "g3_per_seed_macro": {a: comb_g3_per_seed[a] for a in ordered_arms},
        "paired_vs_uniflow_protocol": (
            f"Symmetric paired across MVTec U-13 categories (n={len(cats)}), "
            f"4000 bootstrap resamples (seed=42), two-sided Wilcoxon (full float precision)"
        ),
        "paired_vs_uniflow_5seed_cat_mean": paired_5seed,
        "paired_vs_uniflow_seed42": paired_seed42,
    }


def run_merge(args: argparse.Namespace) -> int:
    cache_root = args.work_root / "synth_cache"
    eval_cat_dir = args.work_root / "eval_cats_baselines"
    out_path = args.out or (args.work_root / "p1_all_baselines_5seed_summary.json")
    sym_summary_path = args.symmetric_summary_json or (args.work_root / "p1_symmetric_5seed_summary.json")

    cat_payloads: dict[str, dict[str, Any]] = {}
    if args.merge_shards:
        files: list[Path] = []
        for pat in args.merge_shards:
            matches = sorted(glob.glob(pat, recursive=True))
            if not matches and Path(pat).is_file():
                matches = [pat]
            files.extend(Path(m) for m in matches)
        for fp in files:
            d = json.loads(fp.read_text(encoding="utf-8"))
            for cat, cdata in d.get("per_category", {}).items():
                cat_payloads[cat] = cdata
    else:
        for fp in sorted(eval_cat_dir.glob("*.json")):
            cdata = json.loads(fp.read_text(encoding="utf-8"))
            cat_payloads[cdata["category"]] = cdata

    if not cat_payloads:
        raise FileNotFoundError(f"No baseline category evaluation JSONs found under {eval_cat_dir}")

    cats = sorted(cat_payloads.keys())
    first_cat = next(iter(cat_payloads.values()))
    g3_seeds = [int(s) for s in first_cat["g3_seeds"]]
    seed_strs = [str(s) for s in g3_seeds]
    eval_arms = list(first_cat["arms"])

    g1_pc: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in eval_arms}
    g2_pc: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in eval_arms}
    g3_pc: dict[str, dict[str, dict[str, dict[str, float]]]] = {
        arm: {ss: {} for ss in seed_strs} for arm in eval_arms
    }
    split_ids_pc: dict[str, dict[str, list[str]]] = {}
    eval_elapsed_sum = 0.0

    for cat in cats:
        cd = cat_payloads[cat]
        assert [int(s) for s in cd["g3_seeds"]] == g3_seeds, f"Seed list mismatch on {cat}"
        assert list(cd["arms"]) == eval_arms, f"Arm list mismatch on {cat}"
        split_ids_pc[cat] = cd["split_ids"]
        eval_elapsed_sum += float(cd.get("elapsed_s", 0.0))
        for arm in eval_arms:
            g1_pc[arm][cat] = cd["g1"][arm]
            g2_pc[arm][cat] = cd["g2"][arm]
            for ss in seed_strs:
                g3_pc[arm][ss][cat] = cd["g3_by_seed"][arm][ss]

    total_test_ids = count_split_test_ids(split_ids_pc)
    split_sha = compute_split_ids_sha256(split_ids_pc)

    if not args.allow_partial_merge:
        if cats != sorted(MVTEC_U13):
            raise AssertionError(f"Category mismatch: got {cats} vs expected {sorted(MVTEC_U13)}")
        if total_test_ids != EXPECTED_MVTEC_U13_TEST_IDS:
            raise AssertionError(
                f"Test ID count mismatch: got {total_test_ids} vs {EXPECTED_MVTEC_U13_TEST_IDS}"
            )
        if split_sha != EXPECTED_MVTEC_U13_SPLIT_SHA256:
            raise AssertionError(
                f"split_ids_sha256 mismatch: got {split_sha} vs {EXPECTED_MVTEC_U13_SPLIT_SHA256}"
            )

    # Collect generation latency stats from timing files
    timings_by_baseline: dict[str, list[float]] = {k: [] for k in BASELINE_ARM_PAIRS}
    timings_dir = cache_root / "timings"
    if timings_dir.is_dir():
        for bkey in BASELINE_ARM_PAIRS:
            for tf in sorted(timings_dir.glob(f"{bkey}_w*.json")):
                td = json.loads(tf.read_text(encoding="utf-8"))
                timings_by_baseline[bkey].extend(td.get("gen_times_s", []))

    def _lat_stats(xs: Sequence[float]) -> dict[str, Any]:
        if not xs:
            return {"n": 0, "mean": None, "median": None, "std": None}
        arr = np.asarray(xs, dtype=np.float64)
        return {
            "n": int(arr.size),
            "mean": round(float(np.mean(arr)), 4),
            "median": round(float(np.median(arr)), 4),
            "std": round(float(np.std(arr)), 4),
        }

    # Aggregate G1, G2, and G3 5-seed summaries
    g1_summary = {arm: _macro_average(g1_pc[arm]) for arm in eval_arms}
    g2_summary = {arm: _macro_average(g2_pc[arm]) for arm in eval_arms}
    g3_per_seed_macro: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in eval_arms}
    g3_5seed_summary: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in eval_arms}
    g3_per_cat_5seed: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in eval_arms}

    for arm in eval_arms:
        for ss in seed_strs:
            g3_per_seed_macro[arm][ss] = _macro_average(g3_pc[arm][ss])
        for mk in G3_METRICS:
            vals = [g3_per_seed_macro[arm][ss][mk] for ss in seed_strs if mk in g3_per_seed_macro[arm][ss]]
            ms = _mean_std_dict(vals)
            ms["by_seed"] = {
                ss: round(float(g3_per_seed_macro[arm][ss][mk]), 6)
                for ss in seed_strs
                if mk in g3_per_seed_macro[arm][ss]
            }
            g3_5seed_summary[arm][mk] = ms

        for cat in cats:
            g3_per_cat_5seed[arm][cat] = {}
            for mk in G3_METRICS:
                cvals = [g3_pc[arm][ss][cat][mk] for ss in seed_strs if mk in g3_pc[arm][ss][cat]]
                ms = _mean_std_dict(cvals)
                ms["by_seed"] = {
                    ss: round(float(g3_pc[arm][ss][cat][mk]), 6)
                    for ss in seed_strs
                    if mk in g3_pc[arm][ss][cat]
                }
                g3_per_cat_5seed[arm][cat][mk] = ms

    # Within-baseline paired stats (feathered_px4 minus unclamped)
    s0_str = seed_strs[0]
    within_baseline_paired: dict[str, Any] = {
        "comparisons_5seed_cat_mean": {},
        "comparisons_seed42": {},
    }
    for bkey, (arm_u, arm_f) in BASELINE_ARM_PAIRS.items():
        if arm_u in eval_arms and arm_f in eval_arms:
            label = f"{arm_f}_minus_{arm_u}"
            within_baseline_paired["comparisons_5seed_cat_mean"][label] = {
                mk: paired_bootstrap_wilcoxon(
                    [float(g3_per_cat_5seed[arm_f][c][mk]["mean"]) for c in cats],
                    [float(g3_per_cat_5seed[arm_u][c][mk]["mean"]) for c in cats],
                    categories=cats,
                    n_bootstrap=4000,
                    seed=42,
                )
                for mk in STAT_METRICS
            }
            within_baseline_paired["comparisons_seed42"][label] = {
                mk: paired_bootstrap_wilcoxon(
                    [float(g3_pc[arm_f][s0_str][c][mk]) for c in cats],
                    [float(g3_pc[arm_u][s0_str][c][mk]) for c in cats],
                    categories=cats,
                    n_bootstrap=4000,
                    seed=42,
                )
                for mk in STAT_METRICS
            }

    # Table 3 Seed-42 & G1 Out-PSNR Parity Checks vs Original Reference JSONs
    ref_checks = [
        ("anomagic_unclamped_vs_table3", "anomagic_unclamped", args.ref_anomagic_json, "anomagic_unclamped"),
        (
            "anomagic_feathered_px4_vs_table3",
            "anomagic_feathered_px4",
            args.ref_anomagic_json,
            "anomagic_feathered_px4",
        ),
        ("flux2_klein_unclamped_vs_table3", "flux2_klein_unclamped", args.ref_flux2_json, "flux2_unclamped"),
        (
            "flux2_klein_feathered_px4_vs_table3",
            "flux2_klein_feathered_px4",
            args.ref_flux2_json,
            "flux2_feathered_px4",
        ),
        ("bagel_unclamped_vs_table3", "bagel_unclamped", args.ref_bagel_json, "bagel_unclamped"),
        ("bagel_feathered_px4_vs_table3", "bagel_feathered_px4", args.ref_bagel_json, "bagel_feathered_px4"),
        ("omnigen2_unclamped_vs_table3", "omnigen2_unclamped", args.ref_omnigen2_json, "omnigen2_unclamped"),
        (
            "omnigen2_feathered_px4_vs_table3",
            "omnigen2_feathered_px4",
            args.ref_omnigen2_json,
            "omnigen2_feathered_px4",
        ),
    ]
    table3_parity: dict[str, Any] = {}
    for label, our_arm, ref_path, ref_arm in ref_checks:
        if our_arm not in eval_arms or ref_path is None or not ref_path.is_file():
            continue
        ref_d = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_g1 = ref_d.get("g1_summary", {}).get(ref_arm, {})
        ref_g3 = ref_d.get("g3_summary", {}).get(ref_arm, {})
        our_g1 = g1_summary[our_arm]
        our_g3_s42 = g3_per_seed_macro[our_arm][s0_str]
        table3_parity[label] = {
            "reference_file": str(ref_path),
            "ref_split_sha256_match": (
                bool(ref_d.get("split_ids_sha256") == split_sha) if ref_d.get("split_ids_sha256") else None
            ),
            "g1_outside_psnr_db": {
                "ours": round(float(our_g1["outside_psnr_db"]), 4),
                "table3_ref": round(float(ref_g1["outside_psnr_db"]), 4) if "outside_psnr_db" in ref_g1 else None,
                "delta": (
                    round(float(our_g1["outside_psnr_db"]) - float(ref_g1["outside_psnr_db"]), 4)
                    if "outside_psnr_db" in ref_g1
                    else None
                ),
            },
            "g3_seed42_delta": {
                mk: round(float(our_g3_s42[mk]) - float(ref_g3[mk]), 6)
                for mk in ("pixel_auroc", "pixel_ap", "aupro30", "image_auroc", "pixel_f1max")
                if mk in our_g3_s42 and mk in ref_g3
            },
        }

    # Unified Table 3 Reconciliation with p1_symmetric_5seed_summary.json (if available)
    combined_recon = _build_combined_table3_reconciliation(
        sym_summary_path=sym_summary_path,
        cats=cats,
        g3_seeds=g3_seeds,
        seed_strs=seed_strs,
        split_sha=split_sha,
        baseline_arms=eval_arms,
        g1_summary=g1_summary,
        g2_summary=g2_summary,
        g3_5seed_summary=g3_5seed_summary,
        g3_per_seed_macro=g3_per_seed_macro,
        g3_per_cat_5seed=g3_per_cat_5seed,
        g3_pc=g3_pc,
    )

    report: dict[str, Any] = {
        "schema_version": "p1_all_baselines_5seed_v1",
        "experiment": "P1_table3_all_baselines_5seed_mvtec_u13",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "mvtec_ad",
        "subset": "mvtec_u13",
        "split_fix_commit": "178a2eb",
        "split_ids_sha256": split_sha,
        "total_test_ids": total_test_ids,
        "categories": cats,
        "num_categories": len(cats),
        "arms": eval_arms,
        "g3_seeds": g3_seeds,
        "g3_backbone": "resnet18_unet",
        "g3_img_size": int(args.g3_img_size),
        "unet_epochs": int(args.unet_epochs),
        "num_gen_per_cat": int(args.num_gen_per_cat),
        "max_test_per_cat": int(args.max_test_per_cat),
        "feather_px": int(args.feather_px),
        "baseline_configs": {
            "anomagic": {
                "num_steps": int(args.anomagic_steps),
                "strength": float(args.anomagic_strength),
                "ip_scale": float(args.anomagic_ip_scale),
                "guidance_scale": float(args.anomagic_guidance_scale),
                "work_size": 512,
                "dtype": "float16 (SelfAttention fp32)",
            },
            "flux2_klein": {
                "num_steps": int(args.flux2_steps),
                "guidance_scale": float(args.flux2_guidance_scale),
                "work_size": int(args.work_size),
                "dtype": "bfloat16",
            },
            "bagel": {
                "num_timesteps": int(args.bagel_steps),
                "cfg_text_scale": float(args.bagel_cfg_text_scale),
                "cfg_img_scale": float(args.bagel_cfg_img_scale),
                "work_size": int(args.work_size),
                "dtype": "bfloat16",
            },
            "omnigen2": {
                "num_steps": int(args.omnigen2_steps),
                "text_guidance_scale": float(args.omnigen2_text_guidance_scale),
                "image_guidance_scale": float(args.omnigen2_image_guidance_scale),
                "work_size": int(args.work_size),
                "dtype": "bfloat16",
            },
        },
        "synth_cache_dir": str(cache_root),
        "eval_elapsed_s_sum": round(eval_elapsed_sum, 2),
        "gen_latency_s": {k: _lat_stats(v) for k, v in timings_by_baseline.items()},
        "g1_summary": g1_summary,
        "g2_summary": g2_summary,
        "g3_5seed_summary": g3_5seed_summary,
        "g3_per_seed_macro": g3_per_seed_macro,
        "within_baseline_paired_statistics": within_baseline_paired,
        "table3_parity_check": table3_parity,
        "combined_table3_reconciliation": combined_recon,
        "g1_per_category": g1_pc,
        "g2_per_category": g2_pc,
        "g3_per_category_5seed": g3_per_cat_5seed,
        "g3_per_seed_per_category": g3_pc,
        "split_ids_per_category": split_ids_pc,
    }
    atomic_write_json(out_path, report)

    print(
        "=== P1 TABLE-3 BASELINES 5-SEED SUMMARY (MVTec U-13, seeds=" + ",".join(seed_strs) + ") ===",
        flush=True,
    )
    print(f"split_ids_sha256={split_sha} | total_test_ids={total_test_ids} | out={out_path}", flush=True)
    for arm in eval_arms:
        s = g3_5seed_summary[arm]
        g1 = g1_summary[arm]
        g2 = g2_summary[arm]
        print(
            f"  {arm:30s} | OutPSNR={g1['outside_psnr_db']:6.2f} | FD={g2['fd_dinov2']:.4f} | "
            f"P-AUROC={s['pixel_auroc']['mean']:.4f}±{s['pixel_auroc']['std']:.4f} | "
            f"P-AP={s['pixel_ap']['mean']:.4f}±{s['pixel_ap']['std']:.4f} | "
            f"PRO30={s['aupro30']['mean']:.4f}±{s['aupro30']['std']:.4f} | "
            f"I-AUROC={s['image_auroc']['mean']:.4f}±{s['image_auroc']['std']:.4f}",
            flush=True,
        )

    if str(combined_recon.get("status", "")).startswith("complete"):
        print(
            f"\n=== COMBINED TABLE 3 RECONCILIATION ({combined_recon['status']}) ===",
            flush=True,
        )
        for arm in combined_recon["arms_order"]:
            s = combined_recon["g3_5seed_summary"][arm]
            g1 = combined_recon["g1_summary"][arm]
            g2 = combined_recon["g2_summary"][arm]
            print(
                f"  {arm:30s} | OutPSNR={g1['outside_psnr_db']:6.2f} | FD={g2['fd_dinov2']:.4f} | "
                f"P-AUROC={s['pixel_auroc']['mean']:.4f}±{s['pixel_auroc']['std']:.4f} | "
                f"P-AP={s['pixel_ap']['mean']:.4f}±{s['pixel_ap']['std']:.4f} | "
                f"PRO30={s['aupro30']['mean']:.4f}±{s['aupro30']['std']:.4f} | "
                f"I-AUROC={s['image_auroc']['mean']:.4f}±{s['image_auroc']['std']:.4f}",
                flush=True,
            )
        print("\n--- Paired 13-Cat 5-Seed Deltas vs UniFlow-IAD ---", flush=True)
        for label, blk in combined_recon["paired_vs_uniflow_5seed_cat_mean"].items():
            st_pap = blk["pixel_ap"]
            st_pro = blk["aupro30"]
            st_iauc = blk["image_auroc"]
            print(
                f"  {label:56s} | ΔP-AP={st_pap['mean_delta']:+.4f} ({st_pap['wins_str']}, p={st_pap['wilcoxon_p']}) | "
                f"ΔPRO30={st_pro['mean_delta']:+.4f} ({st_pro['wins_str']}, p={st_pro['wilcoxon_p']}) | "
                f"ΔI-AUC={st_iauc['mean_delta']:+.4f} ({st_iauc['wins_str']}, p={st_iauc['wilcoxon_p']})",
                flush=True,
            )
    else:
        print(
            f"\n[Reconciliation] {combined_recon.get('status')}: {combined_recon.get('note', '')}",
            flush=True,
        )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--phase",
        choices=(
            "check_paths",
            "prepare_manifest",
            "gen_anomagic",
            "gen_flux2_klein",
            "gen_bagel",
            "gen_omnigen2",
            "eval_g123_5seed",
            "merge",
        ),
        required=True,
    )
    p.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    p.add_argument("--mmad-dir", type=Path, default=DEFAULT_MMAD_DIR)
    p.add_argument("--allow-heldout-final", action="store_true")
    p.add_argument("--categories", type=str, default=None, help="Optional comma-separated subset for smoke test")
    p.add_argument("--arms", type=str, default=None, help="Optional comma-separated arm subset for eval_g123_5seed")

    # Sharding
    p.add_argument("--worker-idx", type=int, default=0, help="Image-level worker index for gen_* phases (0..num_workers-1)")
    p.add_argument("--num-workers", type=int, default=8, help="Total workers for gen_* phases")
    p.add_argument("--shard-idx", type=int, default=0, help="Category shard index for eval_g123_5seed")
    p.add_argument("--num-shards", type=int, default=8, help="Total shards for eval_g123_5seed")

    # Offline Model & Repo Paths
    p.add_argument("--dinov2-path", type=Path, default=DEFAULT_DINOV2_PATH)
    p.add_argument("--resnet-weights", type=Path, default=DEFAULT_RESNET_WEIGHTS)
    p.add_argument("--anomagic-space-repo", type=Path, default=DEFAULT_ANOMAGIC_SPACE_REPO)
    p.add_argument("--anomagic-model-dir", type=Path, default=DEFAULT_ANOMAGIC_MODEL_DIR)
    p.add_argument("--anomagic-base-sd-dir", type=Path, default=DEFAULT_ANOMAGIC_BASE_SD_DIR)
    p.add_argument("--flux2-model-dir", type=Path, default=DEFAULT_FLUX2_MODEL_DIR)
    p.add_argument("--bagel-model-dir", type=Path, default=DEFAULT_BAGEL_MODEL_DIR)
    p.add_argument("--bagel-repo", type=Path, default=DEFAULT_BAGEL_REPO)
    p.add_argument("--omnigen2-model-dir", type=Path, default=DEFAULT_OMNIGEN2_MODEL_DIR)
    p.add_argument("--omnigen2-repo", type=Path, default=DEFAULT_OMNIGEN2_REPO)

    # Exact Original Table 3 Baseline Hyperparameters
    p.add_argument("--work-size", type=int, default=512)
    p.add_argument("--anomagic-steps", type=int, default=20)
    p.add_argument("--anomagic-strength", type=float, default=0.6)
    p.add_argument("--anomagic-ip-scale", type=float, default=0.1)
    p.add_argument("--anomagic-guidance-scale", type=float, default=7.5)
    p.add_argument("--flux2-steps", type=int, default=50)
    p.add_argument("--flux2-guidance-scale", type=float, default=4.0)
    p.add_argument("--bagel-steps", type=int, default=28)
    p.add_argument("--bagel-cfg-text-scale", type=float, default=4.0)
    p.add_argument("--bagel-cfg-img-scale", type=float, default=2.0)
    p.add_argument("--omnigen2-steps", type=int, default=50)
    p.add_argument("--omnigen2-text-guidance-scale", type=float, default=5.0)
    p.add_argument("--omnigen2-image-guidance-scale", type=float, default=2.0)

    # Locked Symmetric Protocol Hyperparameters
    p.add_argument("--num-gen-per-cat", type=int, default=32)
    p.add_argument("--max-test-per-cat", type=int, default=40)
    p.add_argument("--eval-size", type=int, default=256)
    p.add_argument("--ruler-size", type=int, default=518)
    p.add_argument("--g3-img-size", type=int, default=256)
    p.add_argument("--unet-epochs", type=int, default=30)
    p.add_argument("--unet-base-ch", type=int, default=32)
    p.add_argument("--feather-px", type=int, default=4)
    p.add_argument("--topk-frac", type=float, default=0.005)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--g3-seeds", type=str, default="42,43,44,45,46")

    # Reference & Merge Options
    p.add_argument("--ref-anomagic-json", type=Path, default=DEFAULT_REF_ANOMAGIC_JSON)
    p.add_argument("--ref-flux2-json", type=Path, default=DEFAULT_REF_FLUX2_JSON)
    p.add_argument("--ref-bagel-json", type=Path, default=DEFAULT_REF_BAGEL_JSON)
    p.add_argument("--ref-omnigen2-json", type=Path, default=DEFAULT_REF_OMNIGEN2_JSON)
    p.add_argument("--symmetric-summary-json", type=Path, default=None)
    p.add_argument("--merge-shards", type=str, nargs="+", default=None)
    p.add_argument("--allow-partial-merge", action="store_true", default=False)
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.phase == "check_paths":
        return run_check_paths(args)
    if args.phase == "prepare_manifest":
        return run_prepare_manifest(args)
    if args.phase == "gen_anomagic":
        return _run_gen_baseline(args, "anomagic")
    if args.phase == "gen_flux2_klein":
        return _run_gen_baseline(args, "flux2_klein")
    if args.phase == "gen_bagel":
        return _run_gen_baseline(args, "bagel")
    if args.phase == "gen_omnigen2":
        return _run_gen_baseline(args, "omnigen2")
    if args.phase == "eval_g123_5seed":
        return run_eval_g123_5seed(args)
    if args.phase == "merge":
        return run_merge(args)
    raise ValueError(f"Unknown phase: {args.phase}")


if __name__ == "__main__":
    raise SystemExit(main())
