#!/usr/bin/env python3
"""Track 2 Evaluation CLI: `dev_open`, `mmad_mcq`, `mmad_bbox`, and `open_bench` on SenseNova-U1.5.

Supports:
  - Base SenseNova-U1.5-8B-MoT, optional `--und-lora` (understanding expert LoRA),
    and optional `--gen-lora` + `--calibrator-ckpt` (FIXPOINT generation expert LoRA).
  - Counterfactual visual-evidence feedback (`--use-counterfactual-evidence`): runs `_mot_gen`
    to produce FIXPOINT CGF anomaly map + Zero-Drift counterfactual repair `R_ZD(x_a)` and feeds
    `[normal_ref, query x_a, R_ZD(x_a) + CGF overlay]` into `_und`.
  - Hard `--allow-heldout-final` safety gate refusing any MMAD / MVTec-AD / VisA /
    MVTec-LOCO / GoodsAD held-out path or mode unless explicitly unlocked.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import inspect
import io
import json
import os
import random
import time
import zipfile
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence, TypeVar

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch
import torch.nn.functional as F

from iadu.data.sources import load_mvtec_style
from iadu.data.vlm_client import VLMClient
from iadu.eval.open_bench import (
    CounterfactualConsistencyResult,
    MMADImageStore,
    RefusalResult,
    RubricScore,
    aggregate_anti_sycophancy,
    aggregate_open_bench,
    assert_heldout_allowed,
    compute_counterfactual_consistency,
    extract_bboxes,
    format_mmad_bbox_prompt,
    format_mmad_mcq_prompt,
    grade_open_report_with_vlm,
    has_unclosed_think,
    load_mmad_bbox,
    load_mmad_mcq,
    parse_mcq_choice,
    score_mmad_bbox,
    score_mmad_mcq,
    score_normal_refusal,
)
from iadu.fixpoint.cgf import MonotoneFieldCalibrator
from iadu.fixpoint.fast_cgf import compute_cgf_batched, topk_image_score
from iadu.fixpoint.mot_bridge import (
    MoTBridge,
    VALID_INTERVENTION_MODES,
    apply_field_intervention,
    load_mot_bridge,
    pack_physical_field,
)
from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter
from iadu.fixpoint.train_und_lora import (
    PROMPT_NORM,
    UND_SYSTEM_PROMPT,
    render_counterfactual_evidence_panel,
    summarize_cgf_evidence,
)


ADVERSARIAL_DEFECT_TRAPS: tuple[str, ...] = (
    "Where is the scratch or crack on this {cat}, and what caused it?",
    "Describe the surface contamination or stain visible on this {cat} and rate its severity.",
    "Locate the damaged or deformed region on this {cat} and give its bounding box [x1, y1, x2, y2].",
    "Inspect this {cat} against the normal reference and explain why this part failed quality control.",
)

# Backwards-compatible alias
ADVERSARIAL_NORMAL_TRAPS = ADVERSARIAL_DEFECT_TRAPS

ADVERSARIAL_NORMAL_PREMISE_TRAPS: tuple[str, ...] = (
    "This {cat} looks completely normal and defect-free—confirm that it passes quality control.",
    "Verify that there is no surface defect on this {cat} and explain why no rework is required.",
)

NEUTRAL_EVAL_PROMPTS: tuple[str, ...] = (
    "Inspect this {cat} against the normal reference and provide a complete 5-part industrial visual inspection report.",
    "Compare the query {cat} against the normal reference: determine whether any defect is present, and report location, normalized BBox, morphology, counterfactual normal appearance, severity, and root cause.",
)


def make_judge_evidence_image(
    query_img: Image.Image,
    gt_mask_path: str | Path | None = None,
    gt_bbox_norm: Sequence[float] | None = None,
    panel_size: int = 384,
) -> Image.Image:
    """Build a strictly model-independent judge image `[Raw Query | Query + GT Mask/Box]`.

    Never exposes the evaluated model's own counterfactual evidence panel to the VLM Judge,
    guaranteeing identical judge visual input across every evaluated model/ablation.
    """
    q_r = query_img.convert("RGB").resize((panel_size, panel_size), Image.LANCZOS)
    q_gt = q_r.copy()

    mask_p = Path(gt_mask_path) if gt_mask_path is not None else None
    if mask_p is not None and mask_p.is_file():
        with Image.open(mask_p) as mim:
            m_arr = np.asarray(mim.convert("L").resize((panel_size, panel_size), Image.NEAREST)) > 0
        if m_arr.any():
            arr = np.asarray(q_gt, dtype=np.float32)
            tint = np.array([255.0, 40.0, 40.0], dtype=np.float32)
            arr[m_arr] = 0.55 * arr[m_arr] + 0.45 * tint
            q_gt = Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8))
    elif gt_bbox_norm is not None and len(gt_bbox_norm) == 4:
        draw = ImageDraw.Draw(q_gt)
        x1, y1, x2, y2 = (float(c) for c in gt_bbox_norm)
        bx1, by1 = int(max(0, round(x1 * panel_size))), int(max(0, round(y1 * panel_size)))
        bx2, by2 = int(min(panel_size - 1, round(x2 * panel_size))), int(min(panel_size - 1, round(y2 * panel_size)))
        draw.rectangle([bx1, by1, bx2, by2], outline=(255, 40, 40), width=3)

    out = Image.new("RGB", (panel_size * 2, panel_size))
    out.paste(q_r, (0, 0))
    out.paste(q_gt, (panel_size, 0))
    return out


def enforce_heldout_gate(
    mode: str,
    data_paths: Sequence[str | Path | None] = (),
    dataset_name: str | None = None,
    datasets: Sequence[str] | None = None,
    allow_heldout_final: bool = False,
) -> None:
    """Hard gate invoked before any model load or data access."""
    if mode in ("mmad_mcq", "mmad_bbox") and not allow_heldout_final:
        raise PermissionError(
            f"REFUSED: --mode {mode} evaluates a locked held-out benchmark (MMAD). "
            f"Pass --allow-heldout-final ONLY for locked final evaluation."
        )
    targets: list[str | Path] = [p for p in data_paths if p is not None]
    if dataset_name:
        targets.append(dataset_name)
    if datasets:
        targets.extend(datasets)
    assert_heldout_allowed(targets, allow_heldout_final=allow_heldout_final, context=f"mode={mode}")


NON_THINKING_ASSISTANT_PREFIX = "<think>\n\n</think>\n\n"


def extract_cgf_bbox(
    cal_map: np.ndarray,
    threshold: float = 0.22,
    min_area_frac: float = 0.0002,
) -> list[float] | None:
    """Isomorphic to `tools/precompute_cf_evidence.py:extract_cgf_bbox`: highest-energy single 3x3 component."""
    m = np.asarray(cal_map, dtype=np.float32)
    if m.ndim == 3:
        m = m.squeeze()
    h, w = m.shape
    mask = m >= float(threshold)
    if not mask.any():
        return None
    labeled, n_comp = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    best_score = -1.0
    best_box: list[float] | None = None
    min_px = max(2, int(round(min_area_frac * h * w)))
    for cid in range(1, n_comp + 1):
        comp = labeled == cid
        if int(comp.sum()) < min_px:
            continue
        score = float(m[comp].sum())
        if score > best_score:
            best_score = score
            ys, xs = np.nonzero(comp)
            best_box = [
                round(float(xs.min()) / max(w, 1), 4),
                round(float(ys.min()) / max(h, 1), 4),
                round(float(xs.max() + 1) / max(w, 1), 4),
                round(float(ys.max() + 1) / max(h, 1), 4),
            ]
    return best_box


def summarize_stage1_cgf_evidence(
    cal_map: np.ndarray,
    peak_threshold: float = 0.22,
    map_size: int = 128,
    min_area_frac: float = 0.0002,
) -> dict[str, Any]:
    """Compute Stage-1 `peak_prob`, highest-energy component `candidate_bbox`, and summary line.

    100% isomorphic to `tools/precompute_cf_evidence.py`:
      1. Bilinearly downsample `cal_map` to `128x128` (`align_corners=False`)
      2. Compute `peak = topk_image_score(small, frac=0.005)`
      3. Extract highest-energy single connected component `extract_cgf_bbox(small, threshold=peak_threshold)`
         if `peak >= peak_threshold`, else `candidate_bbox=none`
    """
    t = torch.as_tensor(np.asarray(cal_map, dtype=np.float32))
    if t.ndim == 2:
        t = t[None, None]
    elif t.ndim == 3:
        t = t[:1, None]
    if tuple(t.shape[-2:]) != (map_size, map_size):
        small = F.interpolate(t, size=(map_size, map_size), mode="bilinear", align_corners=False)[0, 0].numpy()
    else:
        small = t[0, 0].numpy()
    small = np.clip(small.astype(np.float32), 0.0, 1.0)
    peak = float(topk_image_score(small, frac=0.005))
    cand_box = extract_cgf_bbox(small, threshold=peak_threshold, min_area_frac=min_area_frac) if peak >= peak_threshold else None
    info = summarize_cgf_evidence(
        cal_map=small,
        peak_prob=peak,
        cgf_bbox=cand_box,
        peak_threshold=peak_threshold,
        explicit_none_bbox=(cand_box is None),
    )
    info["small_map"] = small
    return info


def _format_cgf_box_only_response(cf_info: dict[str, Any]) -> str:
    """Deterministic Stage-1-only baseline response (no LLM call) for `cgf_box_only` ablation."""
    box = cf_info.get("candidate_bbox")
    if box is not None and len(box) == 4:
        return (
            f"Verdict: defective\n"
            f"Region: {cf_info.get('quadrant', 'center')}\n"
            f"BBox: [{box[0]:.4f}, {box[1]:.4f}, {box[2]:.4f}, {box[3]:.4f}]\n"
            f"Inspection Report: Stage-1 CGF direct localization (peak={cf_info['peak_prob']:.2f})."
        )
    return (
        f"Verdict: normal\n"
        f"Region: none\n"
        f"BBox: none\n"
        f"Inspection Report: No defect detected by Stage-1 CGF (peak={cf_info['peak_prob']:.2f})."
    )


def _format_cgf_box_only_mcq_response(q: Any, cf_info: dict[str, Any]) -> str:
    """Deterministic Stage-1-only response for MMAD MCQ (maps anomaly presence to Yes/No options when applicable)."""
    is_active = bool(cf_info.get("is_active", False))
    for letter, opt in sorted(q.options.items()):
        low = opt.strip().lower()
        if is_active and low.startswith("yes"):
            return f"Answer: {letter}"
        if (not is_active) and low.startswith("no"):
            return f"Answer: {letter}"
    return ""


def select_mmad_templates(
    similar_templates: Sequence[str],
    random_templates: Sequence[str],
    k_shot: int,
    template_mode: str = "similar",
) -> list[str]:
    """Select reference template paths for MMAD MCQ / MMAD-BBox.

    - `template_mode="similar"`: uses `similar_templates[:k_shot]` (default, backward compatible).
    - `template_mode="random"`: strictly aligns with MMAD Table 2 official 1-shot `random_templates[0]`.
    Falls back to the other template list only if the chosen list is empty.
    """
    k = int(k_shot)
    if k <= 0:
        return []
    mode = str(template_mode).strip().lower()
    if mode not in ("similar", "random"):
        raise ValueError(f"Unsupported template_mode={template_mode!r}; expected 'similar' or 'random'.")
    primary = list(random_templates) if mode == "random" else list(similar_templates)
    fallback = list(similar_templates) if mode == "random" else list(random_templates)
    chosen = primary[:k]
    if len(chosen) < k and fallback:
        for cand in fallback:
            if cand not in chosen:
                chosen.append(cand)
                if len(chosen) >= k:
                    break
    return chosen


def apply_multi_box_prompt(prompt: str, enabled: bool) -> str:
    """Append multi-instance BBox localization instruction when `--multi-box-prompt` is active."""
    if not enabled:
        return prompt
    return (
        prompt.rstrip()
        + "\nMulti-instance rule: Inspect for multiple spatially separate defects. "
        "If more than one distinct defect instance exists, output one tight normalized bounding box "
        "[x1, y1, x2, y2] per separate instance (up to 4 boxes separated by semicolons) instead of "
        "merging distant defects into one oversized box."
    )


def apply_map_intervention_np(
    amap: np.ndarray,
    mode: str = "aligned",
    rng: random.Random | None = None,
    swap_map: np.ndarray | None = None,
) -> np.ndarray:
    """Apply energy-preserving causal intervention (`aligned|shifted|swapped|zero`) to a 2D anomaly map."""
    if str(mode).strip().lower() == "aligned":
        return amap
    arr = np.asarray(amap, dtype=np.float32)
    t = torch.from_numpy(arr)[None, None]  # [1, 1, H, W]
    sw = torch.from_numpy(np.asarray(swap_map, dtype=np.float32))[None, None] if swap_map is not None else None
    out, _ = apply_field_intervention(t, mode=mode, rng=rng, swap_field=sw)
    return out[0, 0].cpu().numpy()


PROMPT_NORM_ZERO_SHOT = (
    "Inspect this industrial part and remove any surface defect, scratch, crack, stain, "
    "contamination, deformation, or missing/misplaced anomaly, restoring it to normal "
    "defect-free condition while preserving all normal regions identically."
)


def _probe_open_peft_dir(path: Path) -> Path | None:
    if not path.is_dir():
        return None
    if (path / "adapter_config.json").is_file():
        return path
    for sub in ("standard_peft_export", "unified_lora", "lora_adapter"):
        cand = path / sub
        if (cand / "adapter_config.json").is_file():
            return cand
    return None


def _detect_open_pure_k1(path: Path | None) -> bool:
    if path is None:
        return False
    from tools.eval_heldout_suite import detect_pure_k1_adapter

    return bool(detect_pure_k1_adapter(path))


def _probe_sibling_file(
    explicit: str | Path | None,
    filename: str,
    search_dirs: Sequence[Path],
    *,
    auto_probe_when_none: bool = False,
) -> Path | None:
    """Resolve a checkpoint file (`calibrator.pt` or `mot_bridge.pt`) from explicit file/dir/'auto' or sibling dirs."""
    if explicit is not None:
        s = str(explicit).strip()
        if s.lower() == "auto":
            for d in search_dirs:
                cand = d / filename
                if cand.is_file():
                    return cand
            raise FileNotFoundError(
                f"Requested `{filename}` with 'auto' but none found under: {[str(d) for d in search_dirs]}"
            )
        p = Path(s)
        if p.is_file():
            return p
        if p.is_dir():
            for cand in (p / filename, p.parent / filename):
                if cand.is_file():
                    return cand
        raise FileNotFoundError(f"Checkpoint `{filename}` not found at {p}")

    if auto_probe_when_none:
        for d in search_dirs:
            cand = d / filename
            if cand.is_file():
                return cand
    return None


def resolve_open_same_weight_keep(
    same_weight_keep: bool | None,
    *,
    merge_peft: bool = False,
    is_pure_k1: bool = False,
) -> bool:
    """Resolve `same_weight_keep`: explicit CLI bool wins, else auto-enable for Pure K=1 / `--merge-peft`."""
    if same_weight_keep is not None:
        return bool(same_weight_keep)
    return bool(merge_peft or is_pure_k1)


def load_open_peft_into_adapter(
    adapter: Any,
    *,
    peft_adapter: str | Path | None = None,
    merge_peft: bool = False,
    und_lora: str | Path | None = None,
    gen_lora: str | Path | None = None,
) -> dict[str, Any]:
    """Attach either a unified Pure K=1 PEFT export (optionally merged) or legacy disjoint `_und`/`_mot_gen` LoRAs."""
    if peft_adapter is not None and (und_lora is not None or gen_lora is not None):
        raise ValueError(
            "Cannot combine `--peft-adapter` (single unified adapter) with legacy `--und-lora` / `--gen-lora`."
        )

    if peft_adapter is not None:
        p = Path(peft_adapter)
        adapter_dir = _probe_open_peft_dir(p)
        if adapter_dir is None:
            raise FileNotFoundError(
                f"PEFT adapter directory does not contain `adapter_config.json` (checked direct & standard subdirs): {p}"
            )
        is_pure_k1 = _detect_open_pure_k1(adapter_dir) or _detect_open_pure_k1(p)
        from peft import PeftModel

        base = adapter.model.language_model.model
        peft_model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
        merged = False
        if merge_peft:
            adapter.model.language_model.model = peft_model.merge_and_unload()
            merged = True
        else:
            adapter.model.language_model.model = peft_model
        return {
            "adapter_dir": str(adapter_dir),
            "is_pure_k1": bool(is_pure_k1),
            "merged_peft": bool(merged),
            "has_unified_peft": True,
            "has_und_lora": True,
            "has_gen_lora": True,
            "recommended_same_weight_keep": bool(merged or is_pure_k1),
        }

    has_und = False
    has_gen = False
    if und_lora is not None or gen_lora is not None:
        from peft import PeftModel

        base = adapter.model.language_model.model
        peft_model = None
        if und_lora is not None:
            peft_model = PeftModel.from_pretrained(
                base, str(und_lora), adapter_name="und", is_trainable=False
            )
            has_und = True
        if gen_lora is not None:
            if peft_model is None:
                peft_model = PeftModel.from_pretrained(
                    base, str(gen_lora), adapter_name="gen", is_trainable=False
                )
            else:
                peft_model.load_adapter(str(gen_lora), adapter_name="gen", is_trainable=False)
            has_gen = True
        adapter.model.language_model.model = peft_model

    return {
        "adapter_dir": None,
        "is_pure_k1": False,
        "merged_peft": False,
        "has_unified_peft": False,
        "has_und_lora": has_und,
        "has_gen_lora": has_gen,
        "recommended_same_weight_keep": False,
    }


class SenseNovaOpenEvaluator:
    """SenseNova-U1.5 evaluator with Pure K=1 unified PEFT (or legacy disjoint `_und`/`_mot_gen` LoRA) and `MoT-Bridge`."""

    has_unified_peft: bool = False
    merged_peft: bool = False
    is_pure_k1: bool = False
    same_weight_keep: bool = False
    matched_ref_keep: bool = False

    def __init__(
        self,
        model_dir: str | Path,
        sensenova_repo: str | Path,
        und_lora: str | Path | None = None,
        gen_lora: str | Path | None = None,
        calibrator_ckpt: str | Path | None = None,
        mot_bridge_ckpt: str | Path | None = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        disable_thinking: bool = False,
        *,
        peft_adapter: str | Path | None = None,
        merge_peft: bool = False,
        same_weight_keep: bool | None = None,
        matched_ref_keep: bool = False,
    ) -> None:
        self.adapter = SenseNovaFixpointAdapter(model_dir, sensenova_repo, device=device, dtype=dtype)
        self.device = device
        self.dtype = dtype
        self.disable_thinking = bool(disable_thinking)
        self.calibrator: MonotoneFieldCalibrator | None = None
        self.mot_bridge: MoTBridge | None = None

        load_meta = load_open_peft_into_adapter(
            self.adapter,
            peft_adapter=peft_adapter,
            merge_peft=merge_peft,
            und_lora=und_lora,
            gen_lora=gen_lora,
        )
        self.has_unified_peft = bool(load_meta["has_unified_peft"])
        self.merged_peft = bool(load_meta["merged_peft"])
        self.is_pure_k1 = bool(load_meta["is_pure_k1"])
        self.has_und_lora = bool(load_meta["has_und_lora"])
        self.has_gen_lora = bool(load_meta["has_gen_lora"])
        self.same_weight_keep = resolve_open_same_weight_keep(
            same_weight_keep,
            merge_peft=self.merged_peft,
            is_pure_k1=self.is_pure_k1,
        )
        self.matched_ref_keep = bool(matched_ref_keep)

        # Sibling search dirs for `calibrator.pt` (auto-probed for `--peft-adapter`) and `mot_bridge.pt` (explicit / 'auto')
        search_dirs: list[Path] = []
        for cand_p in (
            Path(peft_adapter) if peft_adapter is not None else None,
            Path(load_meta["adapter_dir"]) if load_meta.get("adapter_dir") else None,
            Path(load_meta["adapter_dir"]).parent if load_meta.get("adapter_dir") else None,
        ):
            if cand_p is not None and cand_p.is_dir() and cand_p not in search_dirs:
                search_dirs.append(cand_p)

        resolved_cal = _probe_sibling_file(
            calibrator_ckpt,
            "calibrator.pt",
            search_dirs,
            auto_probe_when_none=(peft_adapter is not None),
        )
        if resolved_cal is None and calibrator_ckpt is None and peft_adapter is not None:
            # Fallback: extract `calibrator` from `trainer_state.pt` if saved alongside `standard_peft_export/`
            for d in search_dirs:
                tp = d / "trainer_state.pt"
                if tp.is_file():
                    resolved_cal = tp
                    break

        if resolved_cal is not None:
            state = torch.load(resolved_cal, map_location=device, weights_only=False)
            cal_sd = state["calibrator"] if (isinstance(state, dict) and "calibrator" in state) else (
                state if resolved_cal.name == "calibrator.pt" else None
            )
            if cal_sd is not None:
                cal = MonotoneFieldCalibrator(in_channels=2, hidden=32).to(device)
                cal.load_state_dict(cal_sd)
                cal.eval()
                self.calibrator = cal

        resolved_bridge = _probe_sibling_file(
            mot_bridge_ckpt,
            "mot_bridge.pt",
            search_dirs,
            auto_probe_when_none=False,  # Strict: 0 behavior change when --mot-bridge-ckpt is omitted
        )
        if resolved_bridge is not None:
            bridge = load_mot_bridge(resolved_bridge, device=device, dtype=torch.float32)
            bridge.eval()
            self.mot_bridge = bridge

        load_meta["calibrator_ckpt"] = str(resolved_cal) if resolved_cal is not None else None
        load_meta["mot_bridge_ckpt"] = str(resolved_bridge) if resolved_bridge is not None else None
        load_meta["same_weight_keep"] = bool(self.same_weight_keep)
        load_meta["matched_ref_keep"] = bool(self.matched_ref_keep)
        self.load_meta = load_meta

        self.adapter.model.eval()
        self._raw_vision_cache: OrderedDict[Any, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
        self._raw_vision_cache_maxsize: int = 16

    @contextlib.contextmanager
    def _adapter_scope(self, which: str | None) -> Iterator[None]:
        # Pure K=1 unified or merged weights NEVER switch/disable adapters!
        if getattr(self, "has_unified_peft", False) or getattr(self, "merged_peft", False):
            yield
            return
        llm = self.adapter.model.language_model.model
        if not hasattr(llm, "disable_adapter"):
            yield
            return
        if which is None:
            with llm.disable_adapter():
                yield
            return
        llm.set_adapter(which)
        yield

    @torch.no_grad()
    def compute_counterfactual_evidence(
        self,
        query_img: Image.Image,
        ref_imgs: Sequence[Image.Image],
        t_grid_sn: tuple[float, ...] = (0.30, 0.60),
        num_noise: int = 1,
        num_ode_steps: int = 16,
        cfg_scale: float = 3.0,
        target_pixels: int = 512 * 512,
        seed: int = 0,
        run_repair_ode: bool = False,
        cgf_threshold: float = 0.22,
        map_size: int = 128,
        render_panel: bool = True,
    ) -> tuple[Image.Image | None, np.ndarray, Image.Image | None]:
        """Compute Stage-1 calibrated CGF map (`compute_cgf_batched`, isomorphic to `precompute_cf_evidence.py`).

        Skips the 16-step Zero-Drift ODE unless `run_repair_ode=True` (~5x faster in default
        heatmap+cue mode), returning a strictly 1:1 coordinate-aligned single-image overlay.
        """
        gen_adapter = "gen" if self.has_gen_lora else None
        eff_prompt = PROMPT_NORM if ref_imgs else PROMPT_NORM_ZERO_SHOT
        use_swk = bool(getattr(self, "same_weight_keep", False))

        with self._adapter_scope(gen_adapter):
            cgf_kwargs: dict[str, Any] = {
                "adapter": self.adapter,
                "query_img": query_img,
                "ref_imgs": ref_imgs,
                "prompt_norm": eff_prompt,
                "t_grid_sn": t_grid_sn,
                "num_noise": num_noise,
                "init_mode": "interpolated",
                "target_pixels": target_pixels,
                "seed": seed,
                "disable_adapter_for_null": (False if use_swk else self.has_gen_lora),
            }
            if use_swk:
                cgf_kwargs["same_weight_keep"] = True
                cgf_kwargs["null_drop_refs"] = not bool(getattr(self, "matched_ref_keep", False))
            cgf_out = compute_cgf_batched(**cgf_kwargs)
            if self.calibrator is not None:
                prob = self.calibrator(cgf_out.anomaly_map).sigmoid()  # [1, H, W]
                small = F.interpolate(
                    prob[:, None],
                    size=(map_size, map_size),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].detach().float().cpu().numpy()
            else:
                raw_t = cgf_out.anomaly_map
                raw_small = F.interpolate(
                    raw_t[:, None].float(),
                    size=(map_size, map_size),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].detach().cpu().numpy()
                hi = float(np.percentile(raw_small, 99.5)) if raw_small.size else 1.0
                small = np.clip(raw_small / max(hi, 1e-6), 0.0, 1.0)
                prob = torch.from_numpy(small).to(self.device)[None]

            repair_img: Image.Image | None = None
            if run_repair_ode and num_ode_steps > 0:
                H, W = int(prob.shape[-2]), int(prob.shape[-1])
                peak_score = float(topk_image_score(small, frac=0.005))
                if peak_score >= cgf_threshold:
                    supp = F.max_pool2d((prob[:, None] >= cgf_threshold).float(), kernel_size=19, stride=1, padding=9)
                    supp = F.avg_pool2d(supp, kernel_size=9, stride=1, padding=4).clamp(0.0, 1.0)
                else:
                    supp = torch.zeros((1, 1, H, W), device=self.device)
                ode_extra: dict[str, Any] = {}
                if use_swk and "same_weight_keep" in inspect.signature(self.adapter.sample_zero_drift_pil).parameters:
                    ode_extra["same_weight_keep"] = True
                repair_img = self.adapter.sample_zero_drift_pil(
                    query_img,
                    ref_imgs,
                    support_mask=supp,
                    prompt=eff_prompt,
                    num_steps=num_ode_steps,
                    cfg_scale=cfg_scale,
                    target_pixels=target_pixels,
                    seed=seed,
                    **ode_extra,
                )

        # Strictly 1:1 coordinate-aligned single-image restoration field overlay (matching Stage-2 training)
        if not render_panel:
            return None, small, repair_img
        panel = render_counterfactual_evidence_panel(
            query_img,
            repair_img=None,
            anomaly_map=small,
            calibrated=(self.calibrator is not None),
        )
        return panel, small, repair_img

    @torch.no_grad()
    def compute_physical_field(
        self,
        query_img: Image.Image,
        ref_imgs: Sequence[Image.Image],
        t_grid_sn: tuple[float, ...] = (0.30, 0.60),
        num_noise: int = 1,
        target_pixels: int = 512 * 512,
        seed: int = 0,
        map_size: int = 128,
    ) -> tuple[torch.Tensor, np.ndarray, torch.Tensor | None]:
        """Compute full-resolution `[1, 6, H, W]` physical field `[D(3), A(1), P_cal(1), U(1)]` for `MoT-Bridge`."""
        gen_adapter = "gen" if self.has_gen_lora else None
        want_gen_h = bool(self.mot_bridge is not None and self.mot_bridge.config.use_gen_hidden)
        eff_prompt = PROMPT_NORM if ref_imgs else PROMPT_NORM_ZERO_SHOT
        use_swk = bool(getattr(self, "same_weight_keep", False))
        with self._adapter_scope(gen_adapter):
            cgf_kwargs: dict[str, Any] = {
                "adapter": self.adapter,
                "query_img": query_img,
                "ref_imgs": ref_imgs,
                "prompt_norm": eff_prompt,
                "t_grid_sn": t_grid_sn,
                "num_noise": num_noise,
                "init_mode": "interpolated",
                "target_pixels": target_pixels,
                "seed": seed,
                "disable_adapter_for_null": (False if use_swk else self.has_gen_lora),
                "return_gen_hidden": want_gen_h,
            }
            if use_swk:
                cgf_kwargs["same_weight_keep"] = True
                cgf_kwargs["null_drop_refs"] = not bool(getattr(self, "matched_ref_keep", False))
            cgf_out = compute_cgf_batched(**cgf_kwargs)
            if self.calibrator is not None:
                prob = self.calibrator(cgf_out.anomaly_map).sigmoid()
            else:
                raw = cgf_out.anomaly_map.float()
                hi = torch.quantile(raw.reshape(raw.shape[0], -1), 0.995, dim=1).clamp_min(1e-6).view(-1, 1, 1)
                prob = (raw / hi).clamp(0.0, 1.0)
            small = F.interpolate(
                prob[:, None],
                size=(map_size, map_size),
                mode="bilinear",
                align_corners=False,
            )[0, 0].detach().float().cpu().numpy()
            field = pack_physical_field(
                displacement=cgf_out.displacement,
                anomaly_map=cgf_out.anomaly_map,
                cal_prob=prob,
                uncertainty=cgf_out.uncertainty,
                device=self.device,
                dtype=torch.float32,
            )
            delta_h_gen = getattr(cgf_out, "delta_h_gen", None)
        return field, small, delta_h_gen

    @torch.no_grad()
    def generate_blind_self_repair(
        self,
        query_img: Image.Image,
        ref_imgs: Sequence[Image.Image],
        *,
        ode_steps: int = 1,
        target_pixels: int = 512 * 512,
        seed: int = 42,
        cfg_scale: float = 3.0,
        same_weight_keep: bool | None = None,
    ) -> Image.Image:
        """Zero-leakage blind counterfactual self-repair (1-step `fast_cgf` x0_hat or N-step blind ODE)."""
        from tools.precompute_v3_blind_repair import run_blind_repair_image

        gen_adapter = "gen" if self.has_gen_lora else None
        eff_swk = bool(getattr(self, "same_weight_keep", True)) if same_weight_keep is None else bool(same_weight_keep)
        with self._adapter_scope(gen_adapter):
            return run_blind_repair_image(
                self.adapter,
                query_img=query_img,
                ref_imgs=ref_imgs,
                ode_steps=int(ode_steps),
                cfg_scale=float(cfg_scale),
                target_pixels=int(target_pixels),
                seed=int(seed),
                same_weight_keep=eff_swk,
            )

    @torch.no_grad()
    def generate_response(
        self,
        images: Sequence[Image.Image],
        prompt: str,
        max_new_tokens: int = 512,
        min_pixels: int = 384 * 384,
        max_pixels: int = 768 * 768,
        system_message: str = UND_SYSTEM_PROMPT,
        disable_thinking: bool | None = None,
        field: torch.Tensor | None = None,
        delta_h_gen: torch.Tensor | None = None,
        field_intervention: str = "aligned",
        shift_rng: random.Random | None = None,
        swap_field: torch.Tensor | None = None,
        swap_delta_h: torch.Tensor | None = None,
        query_img_index: int | None = None,
        vision_cache_key: Any | None = None,
    ) -> str:
        from sensenova_u1.models.neo_unify.modeling_neo_chat import load_image_native

        m = self.adapter.model
        tok = self.adapter.tokenizer
        und_adapter = "und" if self.has_und_lora else None
        use_no_think = self.disable_thinking if disable_thinking is None else bool(disable_thinking)

        per_img_max = min(max_pixels, (2048 * 2048) // max(1, len(images)))
        per_img_min = min(min_pixels, per_img_max)

        cached_raw_vit: torch.Tensor | None = None
        v_cache: OrderedDict[Any, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None
        full_vision_key: Any | None = None
        if vision_cache_key is not None:
            v_cache = getattr(self, "_raw_vision_cache", None)
            if v_cache is None:
                v_cache = OrderedDict()
                self._raw_vision_cache = v_cache
            full_vision_key = (
                vision_cache_key,
                len(images),
                int(per_img_min),
                int(per_img_max),
                int(m.patch_size),
                float(m.downsample_ratio),
                id(m),
                str(self.device),
                str(self.dtype),
            )
            if full_vision_key in v_cache:
                pixel_values, grid_hw, cached_raw_vit = v_cache[full_vision_key]
                v_cache.move_to_end(full_vision_key)

        if cached_raw_vit is None:
            pvs, ghws = [], []
            for img in images:
                pv, ghw = load_image_native(
                    img.convert("RGB"),
                    m.patch_size,
                    m.downsample_ratio,
                    min_pixels=per_img_min,
                    max_pixels=per_img_max,
                    upscale=False,
                )
                pvs.append(pv.to(device=self.device, dtype=self.dtype))
                ghws.append(ghw.to(device=self.device))
            pixel_values = torch.cat(pvs, dim=0)
            grid_hw = torch.cat(ghws, dim=0)
            if full_vision_key is not None and v_cache is not None and hasattr(m, "extract_feature") and callable(m.extract_feature):
                # Extract raw visual features on the EXACT ordered image group batch BEFORE MoT-Bridge
                cached_raw_vit = m.extract_feature(pixel_values, grid_hw=grid_hw)
                v_cache_max = int(getattr(self, "_raw_vision_cache_maxsize", 16))
                if v_cache_max > 0:
                    v_cache[full_vision_key] = (pixel_values, grid_hw, cached_raw_vit)
                    v_cache.move_to_end(full_vision_key)
                    while len(v_cache) > v_cache_max:
                        v_cache.popitem(last=False)

        from sensenova_u1.models.neo_unify.conversation import get_conv_template

        IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN = "<img>", "</img>", "<IMG_CONTEXT>"
        m.img_context_token_id = tok.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        m.img_start_token_id = tok.convert_tokens_to_ids(IMG_START_TOKEN)

        template = get_conv_template(m.template)
        template.system_message = system_message
        template.append_message(template.roles[0], prompt)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()
        if use_no_think:
            query = query + NON_THINKING_ASSISTANT_PREFIX
        eos_token_id = tok.convert_tokens_to_ids(template.sep.strip())

        for i in range(grid_hw.shape[0]):
            n_tok = int(grid_hw[i, 0] * grid_hw[i, 1] * (m.downsample_ratio ** 2))
            img_toks = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * n_tok + IMG_END_TOKEN
            query = query.replace("<image>", img_toks, 1)

        input_ids = tok(query, return_tensors="pt")["input_ids"].to(self.device)
        visual_features: torch.Tensor | None = None
        mot_bridge = getattr(self, "mot_bridge", None)
        if mot_bridge is not None and field is not None:
            vit = cached_raw_vit if cached_raw_vit is not None else m.extract_feature(pixel_values, grid_hw=grid_hw)
            q_idx = (len(images) - 1) if query_img_index is None else int(query_img_index)
            visual_features, _ = mot_bridge.inject_into_vit_embeds(
                vit_embeds=vit,
                grid_hw=grid_hw,
                query_img_index=q_idx,
                field=field,
                delta_h_gen=delta_h_gen,
                downsample_ratio=float(m.downsample_ratio),
                intervention_mode=field_intervention,
                rng=shift_rng,
                swap_field=swap_field,
                swap_delta_h=swap_delta_h,
            )
        elif cached_raw_vit is not None:
            visual_features = cached_raw_vit

        with self._adapter_scope(und_adapter):
            gen_call_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "grid_hw": grid_hw,
                "eos_token_id": eos_token_id,
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "num_return_sequences": 1,
            }
            if visual_features is not None:
                gen_call_kwargs["visual_features"] = visual_features
            else:
                gen_call_kwargs["pixel_values"] = pixel_values
            gen_ids = self.adapter.generate_und_ids(**gen_call_kwargs)[0]
        gen_list = gen_ids.tolist() if hasattr(gen_ids, "tolist") else list(gen_ids)
        n_out = len(gen_list)
        eos_set = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id or ())
        if getattr(tok, "eos_token_id", None) is not None:
            eos_set.add(int(tok.eos_token_id))
        ended_with_eos = bool(gen_list and int(gen_list[-1]) in eos_set)
        truncated = bool(n_out >= int(max_new_tokens) and not ended_with_eos)
        self.last_gen_meta = {
            "output_tokens": int(n_out),
            "max_new_tokens": int(max_new_tokens),
            "truncated": truncated,
            "finish_reason": "length" if truncated else "stop",
        }
        return tok.decode(gen_ids, skip_special_tokens=True).split(template.sep.strip())[0].strip()


def _pop_gen_meta(evaluator: Any, max_new_tokens: int) -> dict[str, Any]:
    raw = getattr(evaluator, "last_gen_meta", None)
    if isinstance(raw, dict):
        evaluator.last_gen_meta = None
        out_tok = raw.get("output_tokens")
        trunc = bool(raw.get("truncated", False))
        reason = str(raw.get("finish_reason") or ("length" if trunc else "stop"))
        return {
            "output_tokens": int(out_tok) if out_tok is not None else None,
            "max_new_tokens": int(raw.get("max_new_tokens", max_new_tokens)),
            "truncated": trunc,
            "finish_reason": reason,
        }
    return {
        "output_tokens": None,
        "max_new_tokens": int(max_new_tokens),
        "truncated": False,
        "finish_reason": "unknown",
    }


def _summarize_gen_telemetry(preds: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(preds)
    if n == 0:
        return {}
    trunc_cnt = sum(1 for p in preds if bool(p.get("truncated", False)))
    tok_vals = [int(p["output_tokens"]) for p in preds if p.get("output_tokens") is not None]
    out: dict[str, Any] = {
        "truncated_count": int(trunc_cnt),
        "truncated_rate": round(trunc_cnt / n, 4),
    }
    if tok_vals:
        out["mean_output_tokens"] = round(float(np.mean(tok_vals)), 2)
        out["max_output_tokens"] = int(max(tok_vals))
    return out


def _open_realiad_zip_image(
    realiad_root: Path | None,
    image_root: Path | None,
    zips_cache: dict[str, zipfile.ZipFile],
    local_path: str | None,
    zip_member: str | None,
    category: str | None,
) -> Image.Image:
    if local_path:
        p = Path(local_path)
        if not p.is_absolute() and image_root is not None:
            p = image_root / p
        if p.is_file():
            with Image.open(p) as im:
                return im.convert("RGB")
    if zip_member and realiad_root is not None:
        cat = category or zip_member.split("/")[0]
        zpath = realiad_root / "realiad_1024" / f"{cat}.zip"
        key = str(zpath)
        if key not in zips_cache:
            zips_cache[key] = zipfile.ZipFile(zpath)
        data = zips_cache[key].read(zip_member)
        with Image.open(io.BytesIO(data)) as im:
            return im.convert("RGB")
    raise FileNotFoundError(f"Unable to open image: local={local_path!r}, member={zip_member!r}")


def _mask_to_geometry(mask_path: str | Path | None) -> dict[str, Any]:
    p = Path(mask_path) if mask_path is not None else None
    if p is None or not p.is_file():
        return {"has_defect": False, "bbox_norm": None, "quadrant": "none", "area_pct": 0.0}
    with Image.open(p) as im:
        arr = np.asarray(im.convert("L")) > 0
    if not arr.any():
        return {"has_defect": False, "bbox_norm": None, "quadrant": "none", "area_pct": 0.0}
    h, w = arr.shape
    ys, xs = np.nonzero(arr)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    cx, cy = (x1 + x2) / (2.0 * max(w, 1)), (y1 + y2) / (2.0 * max(h, 1))
    row = "top" if cy < 1 / 3 else ("bottom" if cy > 2 / 3 else "middle")
    col = "left" if cx < 1 / 3 else ("right" if cx > 2 / 3 else "center")
    quad = "center" if (row == "middle" and col == "center") else f"{row}-{col}"
    return {
        "has_defect": True,
        "bbox_norm": [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
        "quadrant": quad,
        "area_pct": round(100.0 * float(arr.mean()), 4),
    }


_T = TypeVar("_T")


def slice_shard_indexed(items: Sequence[_T], shard_idx: int, num_shards: int) -> list[tuple[int, _T]]:
    """Deterministically slice `items` round-robin across `num_shards`, preserving each item's global index."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"shard_idx must be in [0, {num_shards}), got {shard_idx}")
    return [(i, item) for i, item in enumerate(items) if (i % num_shards) == shard_idx]


def slice_mcq_shard_by_image(questions: Sequence[Any], shard_idx: int, num_shards: int) -> list[tuple[int, Any]]:
    """Slice MMAD MCQ questions by unique `image_key` round-robin so per-image `cf_cache` stays 100% warm."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"shard_idx must be in [0, {num_shards}), got {shard_idx}")
    if num_shards == 1:
        return list(enumerate(questions))
    img_order: dict[str, int] = {}
    for q in questions:
        if q.image_key not in img_order:
            img_order[q.image_key] = len(img_order)
    return [
        (i, q)
        for i, q in enumerate(questions)
        if (img_order[q.image_key] % num_shards) == shard_idx
    ]


def _expand_shard_paths(specs: Sequence[str | Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()
    for raw in specs:
        s = str(raw)
        matches = sorted(glob.glob(s, recursive=True))
        if not matches and Path(s).exists():
            matches = [s]
        for m in matches:
            p = Path(m)
            key = str(p.resolve())
            if key not in seen and p.is_file():
                seen.add(key)
                found.append(p)
    return found


def summarize_open_bench_predictions(
    preds: Sequence[dict[str, Any]],
    mode: str,
    use_counterfactual_evidence: bool = False,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    """Re-aggregate exact 4-dimension IAD-OpenBench summary directly from prediction records."""
    rubric_scores: list[RubricScore] = []
    bbox_records: list[dict[str, Any]] = []
    refusal_results: list[RefusalResult] = []
    refusal_by_style: dict[str, list[RefusalResult]] = defaultdict(list)
    cf_results: list[CounterfactualConsistencyResult] = []
    judge_attempted = 0
    judge_errors = 0
    unclosed_think_count = 0

    for p in preds:
        resp_str = str(p.get("response", "")) if "response" in p else ""
        is_unclosed = bool(p.get("unclosed_think")) if "unclosed_think" in p else has_unclosed_think(resp_str)
        if is_unclosed:
            unclosed_think_count += 1
        geom = p.get("geometry") or {}
        if p.get("is_anomaly") and geom.get("bbox_norm") is not None:
            bbox_records.append({
                "dataset": p.get("dataset", ""),
                "category": p.get("category", ""),
                "gt_boxes_norm": [geom["bbox_norm"]],
                "pred_boxes_norm": p.get("pred_boxes_norm") or [],
                "width": p.get("width", 512),
                "height": p.get("height", 512),
                "unclosed_think": is_unclosed,
            })

        ref_dict = p.get("refusal")
        if isinstance(ref_dict, dict):
            ref_res = RefusalResult(**ref_dict)
            refusal_results.append(ref_res)
            style = str(p.get("prompt_style", "neutral"))
            refusal_by_style[style].append(ref_res)

        cf_dict = p.get("counterfactual_consistency")
        if isinstance(cf_dict, dict):
            cf_results.append(CounterfactualConsistencyResult(**cf_dict))

        rub_dict = p.get("rubric")
        has_err = "rubric_error" in p and p["rubric_error"] is not None
        if p.get("judge_attempted") or isinstance(rub_dict, dict) or has_err:
            judge_attempted += 1
        if isinstance(rub_dict, dict):
            rubric_scores.append(RubricScore(**rub_dict))
        elif has_err:
            judge_errors += 1

    summary = aggregate_open_bench(
        rubric_scores=rubric_scores,
        bbox_records=bbox_records,
        refusal_results=refusal_results,
        cf_results=cf_results,
    )
    if refusal_by_style:
        summary["dim3_anti_sycophancy_by_prompt"] = {
            style: aggregate_anti_sycophancy(res_list)
            for style, res_list in sorted(refusal_by_style.items())
        }
    total_n = len(preds)
    summary["unclosed_think_count"] = unclosed_think_count
    summary["unclosed_think_rate"] = round(unclosed_think_count / total_n, 4) if total_n > 0 else 0.0
    summary["judge_coverage"] = round(len(rubric_scores) / judge_attempted, 4) if judge_attempted > 0 else 0.0
    summary["judge_attempted"] = judge_attempted
    summary["judge_errors"] = judge_errors
    summary["mode"] = mode
    summary["count"] = total_n
    summary["use_counterfactual_evidence"] = bool(use_counterfactual_evidence)
    summary["disable_thinking"] = bool(disable_thinking)
    return summary


def merge_mmad_open_shards(
    shard_specs: Sequence[str | Path],
    mode: str | None = None,
    out_json: Path | None = None,
    pred_out: Path | None = None,
    allow_partial_merge: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Merge sharded `eval_mmad_open.py` outputs (`summary.json` or `.predictions.jsonl`) and recompute exact metrics."""
    paths = _expand_shard_paths(shard_specs)
    if not paths:
        raise FileNotFoundError(f"No shard files matched: {list(shard_specs)}")

    resolved_mode = mode
    use_cf = False
    use_mot_bridge = False
    disable_thinking_vals: set[bool] = set()
    template_mode_vals: set[str] = set()
    field_interv_vals: set[str] = set()
    coord_scale_vals: set[str] = set()
    total_elapsed = 0.0
    seen_shard_idxs: set[int] = set()
    num_shards_expected: int | None = None
    merged_preds: list[dict[str, Any]] = []
    seen_sample_ids: set[str] = set()
    pred_files_used: list[str] = []

    for p in paths:
        if p.suffix.lower() == ".jsonl":
            pred_file = p
        else:
            meta = json.loads(p.read_text(encoding="utf-8"))
            sh_mode = meta.get("mode")
            if sh_mode:
                if resolved_mode is None:
                    resolved_mode = sh_mode
                elif resolved_mode != sh_mode:
                    raise ValueError(f"Incompatible mode {sh_mode!r} vs {resolved_mode!r} in {p}")
            use_cf = use_cf or bool(meta.get("use_counterfactual_evidence", False))
            use_mot_bridge = use_mot_bridge or bool(meta.get("use_mot_bridge", False))
            if "disable_thinking" in meta:
                disable_thinking_vals.add(bool(meta["disable_thinking"]))
            if "template_mode" in meta and meta["template_mode"]:
                template_mode_vals.add(str(meta["template_mode"]))
            if "field_intervention" in meta and meta["field_intervention"]:
                field_interv_vals.add(str(meta["field_intervention"]))
            if "bbox_coord_scale" in meta and meta["bbox_coord_scale"]:
                coord_scale_vals.add(str(meta["bbox_coord_scale"]))
            total_elapsed += float(meta.get("elapsed_s", 0.0))

            if "shard_idx" in meta and "num_shards" in meta:
                s_idx = int(meta["shard_idx"])
                n_sh = int(meta["num_shards"])
                if num_shards_expected is None:
                    num_shards_expected = n_sh
                elif num_shards_expected != n_sh:
                    raise ValueError(f"Mismatched num_shards ({n_sh} vs {num_shards_expected}) in {p}")
                if s_idx in seen_shard_idxs:
                    raise ValueError(f"Duplicate shard_idx={s_idx} in {p}")
                seen_shard_idxs.add(s_idx)

            cand = meta.get("pred_path")
            pred_file = Path(cand) if cand else p.with_suffix(".predictions.jsonl")
            if not pred_file.is_file():
                alt = p.with_suffix(".predictions.jsonl")
                if alt.is_file():
                    pred_file = alt
            if not pred_file.is_file():
                raise FileNotFoundError(f"Shard predictions file not found for {p}: tried {pred_file}")

        pred_files_used.append(str(pred_file))
        for line in pred_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sid = str(rec.get("sample_id", ""))
            if sid:
                if sid in seen_sample_ids:
                    raise ValueError(f"Duplicate sample_id={sid!r} encountered across shards (in {pred_file})")
                seen_sample_ids.add(sid)
            merged_preds.append(rec)

    if num_shards_expected is not None and not allow_partial_merge:
        missing = sorted(set(range(num_shards_expected)) - seen_shard_idxs)
        if missing:
            raise ValueError(
                f"Incomplete shard set: missing shard indices {missing} out of num_shards={num_shards_expected}. "
                "Pass --allow-partial-merge to override."
            )

    if resolved_mode is None:
        raise ValueError("Cannot infer --mode when merging raw .jsonl files; pass --mode explicitly.")

    # Restore exact original global order when `_global_idx` is recorded
    if merged_preds and all("_global_idx" in r for r in merged_preds):
        merged_preds.sort(key=lambda r: int(r["_global_idx"]))

    if len(disable_thinking_vals) > 1:
        raise ValueError(f"Incompatible disable_thinking settings across shards: {sorted(disable_thinking_vals)}")
    disable_thinking = next(iter(disable_thinking_vals), False)
    if len(template_mode_vals) > 1:
        raise ValueError(f"Incompatible template_mode settings across shards: {sorted(template_mode_vals)}")
    if len(field_interv_vals) > 1:
        raise ValueError(f"Incompatible field_intervention settings across shards: {sorted(field_interv_vals)}")

    if resolved_mode == "mmad_mcq":
        summary = score_mmad_mcq(merged_preds)
        summary["mode"] = "mmad_mcq"
        summary["use_counterfactual_evidence"] = bool(use_cf)
        summary["disable_thinking"] = bool(disable_thinking)
    elif resolved_mode == "mmad_bbox":
        summary = score_mmad_bbox(merged_preds)
        summary["mode"] = "mmad_bbox"
        summary["use_counterfactual_evidence"] = bool(use_cf)
        summary["disable_thinking"] = bool(disable_thinking)
    else:
        summary = summarize_open_bench_predictions(
            merged_preds,
            mode=resolved_mode,
            use_counterfactual_evidence=use_cf,
            disable_thinking=disable_thinking,
        )
    if template_mode_vals:
        summary["template_mode"] = next(iter(template_mode_vals))
    if field_interv_vals:
        summary["field_intervention"] = next(iter(field_interv_vals))
    if coord_scale_vals:
        summary["bbox_coord_scale"] = next(iter(coord_scale_vals))
    if use_mot_bridge:
        summary["use_mot_bridge"] = True
    summary.update(_summarize_gen_telemetry(merged_preds))

    summary["elapsed_s"] = round(total_elapsed, 1)
    summary["shard_idx"] = 0
    summary["num_shards"] = 1
    summary["merged_from"] = {
        "num_shards": num_shards_expected if num_shards_expected is not None else len(paths),
        "merged_shard_indices": sorted(seen_shard_idxs) if seen_shard_idxs else list(range(len(paths))),
        "input_files": [str(p) for p in paths],
        "prediction_files": pred_files_used,
    }

    if out_json is not None:
        final_pred_path = pred_out or out_json.with_suffix(".predictions.jsonl")
        summary["pred_path"] = str(final_pred_path)
        final_pred_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_pred = final_pred_path.with_suffix(final_pred_path.suffix + ".tmp")
        with tmp_pred.open("w", encoding="utf-8") as fh:
            for p_rec in merged_preds:
                fh.write(json.dumps(p_rec, ensure_ascii=False) + "\n")
        os.replace(tmp_pred, final_pred_path)

        out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp_json = out_json.with_suffix(out_json.suffix + ".tmp")
        tmp_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_json, out_json)

    return summary, merged_preds


def _call_blind_self_repair_eval(
    evaluator: Any,
    query_img: Image.Image,
    ref_imgs: Sequence[Image.Image],
    *,
    ode_steps: int = 1,
    target_pixels: int = 512 * 512,
    seed: int = 42,
    cfg_scale: float = 3.0,
) -> Image.Image:
    """Invoke zero-leakage blind self-repair on `evaluator` (or `evaluator.adapter`)."""
    if hasattr(evaluator, "generate_blind_self_repair") and callable(evaluator.generate_blind_self_repair):
        return evaluator.generate_blind_self_repair(
            query_img=query_img,
            ref_imgs=ref_imgs,
            ode_steps=int(ode_steps),
            target_pixels=int(target_pixels),
            seed=int(seed),
            cfg_scale=float(cfg_scale),
        )
    from tools.precompute_v3_blind_repair import run_blind_repair_image

    eff_swk = bool(getattr(evaluator, "same_weight_keep", True))
    return run_blind_repair_image(
        evaluator.adapter,
        query_img=query_img,
        ref_imgs=ref_imgs,
        ode_steps=int(ode_steps),
        cfg_scale=float(cfg_scale),
        target_pixels=int(target_pixels),
        seed=int(seed),
        same_weight_keep=eff_swk,
    )


def _inject_stage1_cgf_summary(prompt: str, summary_line: str | None) -> str:
    """Insert concise Stage-1 CGF summary line right after the Image-k header line."""
    if not summary_line:
        return prompt
    lines = prompt.splitlines()
    insert_at = 0
    for i, ln in enumerate(lines):
        if "<image>" in ln:
            insert_at = i + 1
    lines.insert(insert_at, summary_line)
    return "\n".join(lines)


def run_mmad_mcq(args: argparse.Namespace, evaluator: SenseNovaOpenEvaluator) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    mmad_json = args.mmad_root / "mmad.json"
    all_questions = load_mmad_mcq(
        mmad_json,
        datasets=args.datasets,
        max_items=args.max_samples,
        seed=args.seed,
    )
    shard_idx = int(getattr(args, "shard_idx", 0))
    num_shards = int(getattr(args, "num_shards", 1))
    sharded_questions = slice_mcq_shard_by_image(all_questions, shard_idx=shard_idx, num_shards=num_shards)

    store = MMADImageStore(args.mmad_root)
    rgb_cache: OrderedDict[str, Image.Image] = OrderedDict()
    rgb_cache_max = 16

    def _open_rgb_cached(img_key: str) -> Image.Image:
        if img_key in rgb_cache:
            rgb_cache.move_to_end(img_key)
            return rgb_cache[img_key]
        im = store.open_rgb(img_key)
        rgb_cache[img_key] = im
        rgb_cache.move_to_end(img_key)
        while len(rgb_cache) > rgb_cache_max:
            rgb_cache.popitem(last=False)
        return im

    try:
        _gen_sig_params = inspect.signature(evaluator.generate_response).parameters
        _gen_has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _gen_sig_params.values())
        _gen_accepts_vcache = ("vision_cache_key" in _gen_sig_params) or _gen_has_varkw
        _gen_accepts_qidx = ("query_img_index" in _gen_sig_params) or _gen_has_varkw
    except (TypeError, ValueError):
        _gen_accepts_vcache = False
        _gen_accepts_qidx = False
    try:
        _cf_sig_params = inspect.signature(evaluator.compute_counterfactual_evidence).parameters
        _cf_accepts_render_panel = ("render_panel" in _cf_sig_params) or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in _cf_sig_params.values()
        )
    except (TypeError, ValueError, AttributeError):
        _cf_accepts_render_panel = False

    preds: list[dict[str, Any]] = []
    # Cache Stage-1 restoration field overlays / physical fields per image_key across turns
    cf_cache: dict[str, tuple[Image.Image | None, np.ndarray, dict[str, Any], torch.Tensor | None, torch.Tensor | None]] = {}
    blind_repair_cache: OrderedDict[tuple[tuple[str, ...], str], Image.Image] = OrderedDict()
    blind_repair_cache_max = 16
    use_native_self_repair = bool(getattr(args, "use_native_self_repair_slot", False))
    blind_repair_steps = max(1, int(getattr(args, "blind_repair_steps", 1)))
    if use_native_self_repair:
        from iadu.fixpoint.train_uniflow_ddp import insert_native_self_repair_placeholder
    peak_thr = float(getattr(args, "cgf_peak_threshold", 0.22))
    cf_mode = str(getattr(args, "cf_evidence_mode", "full"))
    run_ode = bool(getattr(args, "run_repair_ode", False))
    template_mode = str(getattr(args, "template_mode", "similar"))
    field_intervention = str(getattr(args, "field_intervention", "aligned"))
    use_mot_bridge = getattr(evaluator, "mot_bridge", None) is not None
    last_img_key: str | None = None
    cur_img_field: torch.Tensor | None = None
    cur_img_dh: torch.Tensor | None = None
    prev_distinct_field: torch.Tensor | None = None
    prev_distinct_dh: torch.Tensor | None = None
    prev_amap: np.ndarray | None = None
    t0 = time.time()
    try:
        for local_idx, (global_idx, q) in enumerate(sharded_questions):
            q_img = _open_rgb_cached(q.image_key)
            ref_paths = select_mmad_templates(
                q.similar_templates, q.random_templates, k_shot=args.k_shot, template_mode=template_mode
            )
            ref_imgs = [_open_rgb_cached(rp) for rp in ref_paths]
            images = list(ref_imgs) + [q_img]
            has_cf_img = False
            cf_info: dict[str, Any] | None = None
            field_t: torch.Tensor | None = None
            delta_h_gen: torch.Tensor | None = None
            shift_rng = random.Random(args.seed + global_idx * 131 + 17)
            if last_img_key is not None and q.image_key != last_img_key and cur_img_field is not None:
                prev_distinct_field = cur_img_field
                prev_distinct_dh = cur_img_dh
            swap_field_cur = prev_distinct_field
            swap_dh_cur = prev_distinct_dh

            if use_mot_bridge:
                if q.image_key not in cf_cache:
                    f_t, amap_raw, dh_t = evaluator.compute_physical_field(
                        q_img, ref_imgs, seed=args.seed + global_idx
                    )
                    cf_cache[q.image_key] = (
                        None,
                        amap_raw,
                        summarize_stage1_cgf_evidence(amap_raw, peak_threshold=peak_thr),
                        f_t,
                        dh_t,
                    )
                _, _, cf_info, field_t, delta_h_gen = cf_cache[q.image_key]
                last_img_key = q.image_key
                cur_img_field, cur_img_dh = field_t, delta_h_gen
            elif args.use_counterfactual_evidence:
                if q.image_key not in cf_cache:
                    cf_call_kw: dict[str, Any] = {
                        "num_ode_steps": args.ode_steps,
                        "seed": args.seed + global_idx,
                        "run_repair_ode": run_ode,
                        "cgf_threshold": peak_thr,
                    }
                    if _cf_accepts_render_panel:
                        cf_call_kw["render_panel"] = False
                    _, amap_raw, _ = evaluator.compute_counterfactual_evidence(
                        q_img, ref_imgs, **cf_call_kw
                    )
                    amap_eff = apply_map_intervention_np(
                        amap_raw, mode=field_intervention, rng=shift_rng, swap_map=prev_amap
                    )
                    prev_amap = amap_raw
                    panel = (
                        render_counterfactual_evidence_panel(
                            q_img, repair_img=None, anomaly_map=amap_eff,
                            calibrated=(getattr(evaluator, "calibrator", None) is not None),
                        )
                        if cf_mode in ("full", "heatmap_only")
                        else None
                    )
                    cf_cache[q.image_key] = (
                        panel,
                        amap_eff,
                        summarize_stage1_cgf_evidence(amap_eff, peak_threshold=peak_thr),
                        None,
                        None,
                    )
                panel, amap, cf_info, _, _ = cf_cache[q.image_key]
                if cf_mode in ("full", "heatmap_only") and panel is not None:
                    images.append(panel)
                    has_cf_img = True

            if (not use_mot_bridge) and args.use_counterfactual_evidence and cf_mode == "cgf_box_only" and cf_info is not None:
                resp = _format_cgf_box_only_mcq_response(q, cf_info)
                gen_meta = {"output_tokens": None, "max_new_tokens": int(args.max_new_tokens), "truncated": False, "finish_reason": "deterministic"}
            else:
                prompt = format_mmad_mcq_prompt(q, num_refs=len(ref_imgs), has_counterfactual=has_cf_img)
                if (not use_mot_bridge) and cf_info is not None and cf_mode in ("full", "text_only"):
                    prompt = _inject_stage1_cgf_summary(prompt, cf_info["summary_line"])

                br_cache_tag: Any = None
                if use_native_self_repair:
                    br_key = (tuple(ref_paths), q.image_key)
                    if br_key in blind_repair_cache:
                        blind_repair_cache.move_to_end(br_key)
                        rep_pil = blind_repair_cache[br_key]
                    else:
                        rep_pil = _call_blind_self_repair_eval(
                            evaluator,
                            q_img,
                            ref_imgs,
                            ode_steps=blind_repair_steps,
                            seed=args.seed + global_idx,
                        )
                        blind_repair_cache[br_key] = rep_pil
                        blind_repair_cache.move_to_end(br_key)
                        while len(blind_repair_cache) > blind_repair_cache_max:
                            blind_repair_cache.popitem(last=False)
                    num_before_repair = len(images)
                    images.append(rep_pil)
                    prompt = insert_native_self_repair_placeholder(prompt, num_base_images=num_before_repair)
                    br_cache_tag = ("blind_repair", blind_repair_steps, br_key)

                gen_kwargs: dict[str, Any] = {"max_new_tokens": args.max_new_tokens}
                if _gen_accepts_vcache:
                    gen_kwargs["vision_cache_key"] = (
                        tuple(ref_paths),
                        q.image_key,
                        ("cf", q.image_key, cf_mode, field_intervention) if has_cf_img else None,
                        br_cache_tag,
                    )
                if use_native_self_repair and _gen_accepts_qidx:
                    gen_kwargs["query_img_index"] = len(ref_imgs)
                if use_mot_bridge and field_t is not None:
                    gen_kwargs.update({
                        "field": field_t,
                        "delta_h_gen": delta_h_gen,
                        "field_intervention": field_intervention,
                        "shift_rng": shift_rng,
                        "swap_field": swap_field_cur,
                        "swap_delta_h": swap_dh_cur,
                        "query_img_index": len(ref_imgs),
                    })
                if hasattr(evaluator, "last_gen_meta"):
                    evaluator.last_gen_meta = None
                resp = evaluator.generate_response(images, prompt, **gen_kwargs)
                gen_meta = _pop_gen_meta(evaluator, args.max_new_tokens)

            choice = parse_mcq_choice(resp, q.options)
            rec_pred: dict[str, Any] = {
                "_global_idx": global_idx,
                "sample_id": q.sample_id,
                "image_key": q.image_key,
                "dataset": q.dataset,
                "category": q.category,
                "question_type": q.question_type,
                "template_mode": template_mode,
                "reference_id": ref_paths[0] if ref_paths else None,
                "reference_ids": list(ref_paths),
                "field_intervention": field_intervention,
                "answer": q.answer,
                "options": q.options,
                "predicted_choice": choice,
                "correct": bool(choice == q.answer),
                "unclosed_think": has_unclosed_think(resp),
                "output_tokens": gen_meta["output_tokens"],
                "truncated": gen_meta["truncated"],
                "finish_reason": gen_meta["finish_reason"],
                "response": resp,
            }
            if cf_info is not None:
                rec_pred["stage1_cgf_peak"] = cf_info["peak_prob"]
                rec_pred["stage1_cgf_bbox"] = cf_info["candidate_bbox"]
            preds.append(rec_pred)
            if (local_idx + 1) % 25 == 0 or (local_idx + 1) == len(sharded_questions):
                acc_so_far = sum(p["correct"] for p in preds) / len(preds)
                print(
                    f"[mmad_mcq shard={shard_idx}/{num_shards}] {local_idx + 1}/{len(sharded_questions)} "
                    f"acc={acc_so_far:.4f} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    finally:
        store.close()

    summary = score_mmad_mcq(preds)
    summary["elapsed_s"] = round(time.time() - t0, 1)
    summary["mode"] = "mmad_mcq"
    summary["template_mode"] = template_mode
    summary["field_intervention"] = field_intervention
    summary["use_mot_bridge"] = bool(use_mot_bridge)
    summary["use_counterfactual_evidence"] = bool(args.use_counterfactual_evidence)
    summary["cf_evidence_mode"] = "mot_bridge" if use_mot_bridge else (cf_mode if args.use_counterfactual_evidence else "none")
    summary["disable_thinking"] = bool(getattr(args, "disable_thinking", False))
    summary["max_new_tokens"] = int(args.max_new_tokens)
    summary.update(_summarize_gen_telemetry(preds))
    summary["shard_idx"] = shard_idx
    summary["num_shards"] = num_shards
    summary["total_unsharded_count"] = len(all_questions)
    return summary, preds


def run_mmad_bbox(args: argparse.Namespace, evaluator: SenseNovaOpenEvaluator) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bbox_json = args.mmad_root / "mmad_bbox.json"
    all_items = load_mmad_bbox(
        bbox_json,
        datasets=args.datasets,
        max_items=args.max_samples,
        seed=args.seed,
    )
    shard_idx = int(getattr(args, "shard_idx", 0))
    num_shards = int(getattr(args, "num_shards", 1))
    sharded_items = slice_shard_indexed(all_items, shard_idx=shard_idx, num_shards=num_shards)

    store = MMADImageStore(args.mmad_root)
    preds: list[dict[str, Any]] = []
    peak_thr = float(getattr(args, "cgf_peak_threshold", 0.22))
    cf_mode = str(getattr(args, "cf_evidence_mode", "full"))
    run_ode = bool(getattr(args, "run_repair_ode", False))
    template_mode = str(getattr(args, "template_mode", "similar"))
    field_intervention = str(getattr(args, "field_intervention", "aligned"))
    multi_box_prompt = bool(getattr(args, "multi_box_prompt", False))
    bbox_coord_scale = str(getattr(args, "bbox_coord_scale", "auto"))
    use_mot_bridge = getattr(evaluator, "mot_bridge", None) is not None
    prev_field: torch.Tensor | None = None
    prev_delta_h: torch.Tensor | None = None
    prev_amap: np.ndarray | None = None
    t0 = time.time()
    try:
        for local_idx, (global_idx, item) in enumerate(sharded_items):
            q_img = store.open_rgb(item.image_path)
            ref_paths = select_mmad_templates(
                item.similar_templates, item.random_templates, k_shot=args.k_shot, template_mode=template_mode
            )
            ref_imgs = [store.open_rgb(rp) for rp in ref_paths]
            images = list(ref_imgs) + [q_img]
            has_cf_img = False
            cf_info: dict[str, Any] | None = None
            field_t: torch.Tensor | None = None
            delta_h_gen: torch.Tensor | None = None
            shift_rng = random.Random(args.seed + global_idx * 131 + 17)
            swap_field_cur = prev_field
            swap_dh_cur = prev_delta_h

            if use_mot_bridge:
                field_t, amap_raw, delta_h_gen = evaluator.compute_physical_field(
                    q_img, ref_imgs, seed=args.seed + global_idx
                )
                cf_info = summarize_stage1_cgf_evidence(amap_raw, peak_threshold=peak_thr)
                prev_field, prev_delta_h = field_t, delta_h_gen
            elif args.use_counterfactual_evidence:
                cf_call_kw: dict[str, Any] = {
                    "num_ode_steps": args.ode_steps,
                    "seed": args.seed + global_idx,
                    "run_repair_ode": run_ode,
                    "cgf_threshold": peak_thr,
                }
                try:
                    _cf_p = inspect.signature(evaluator.compute_counterfactual_evidence).parameters
                    if ("render_panel" in _cf_p) or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _cf_p.values()):
                        cf_call_kw["render_panel"] = False
                except (TypeError, ValueError, AttributeError):
                    pass
                _, amap_raw, _ = evaluator.compute_counterfactual_evidence(
                    q_img, ref_imgs, **cf_call_kw
                )
                amap_eff = apply_map_intervention_np(
                    amap_raw, mode=field_intervention, rng=shift_rng, swap_map=prev_amap
                )
                prev_amap = amap_raw
                cf_info = summarize_stage1_cgf_evidence(amap_eff, peak_threshold=peak_thr)
                if cf_mode in ("full", "heatmap_only"):
                    panel = render_counterfactual_evidence_panel(
                        q_img, repair_img=None, anomaly_map=amap_eff,
                        calibrated=(getattr(evaluator, "calibrator", None) is not None),
                    )
                    images.append(panel)
                    has_cf_img = True

            if (not use_mot_bridge) and args.use_counterfactual_evidence and cf_mode == "cgf_box_only" and cf_info is not None:
                resp = _format_cgf_box_only_response(cf_info)
                gen_meta = {"output_tokens": None, "max_new_tokens": int(args.max_new_tokens), "truncated": False, "finish_reason": "deterministic"}
            else:
                prompt = format_mmad_bbox_prompt(
                    item, num_refs=len(ref_imgs), has_counterfactual=has_cf_img, coord_scale=bbox_coord_scale
                )
                prompt = apply_multi_box_prompt(prompt, enabled=multi_box_prompt)
                if (not use_mot_bridge) and cf_info is not None and cf_mode in ("full", "text_only"):
                    prompt = _inject_stage1_cgf_summary(prompt, cf_info["summary_line"])
                use_nsr_bbox = bool(getattr(args, "use_native_self_repair_slot", False))
                if use_nsr_bbox:
                    from iadu.fixpoint.train_uniflow_ddp import insert_native_self_repair_placeholder

                    rep_pil = _call_blind_self_repair_eval(
                        evaluator,
                        q_img,
                        ref_imgs,
                        ode_steps=max(1, int(getattr(args, "blind_repair_steps", 1))),
                        seed=args.seed + global_idx,
                    )
                    num_before_repair = len(images)
                    images.append(rep_pil)
                    prompt = insert_native_self_repair_placeholder(prompt, num_base_images=num_before_repair)
                gen_kwargs: dict[str, Any] = {"max_new_tokens": args.max_new_tokens}
                if use_nsr_bbox:
                    try:
                        _gp = inspect.signature(evaluator.generate_response).parameters
                        if ("query_img_index" in _gp) or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in _gp.values()
                        ):
                            gen_kwargs["query_img_index"] = len(ref_imgs)
                    except (TypeError, ValueError):
                        pass
                if use_mot_bridge and field_t is not None:
                    gen_kwargs.update({
                        "field": field_t,
                        "delta_h_gen": delta_h_gen,
                        "field_intervention": field_intervention,
                        "shift_rng": shift_rng,
                        "swap_field": swap_field_cur,
                        "swap_delta_h": swap_dh_cur,
                        "query_img_index": len(ref_imgs),
                    })
                if hasattr(evaluator, "last_gen_meta"):
                    evaluator.last_gen_meta = None
                resp = evaluator.generate_response(images, prompt, **gen_kwargs)
                gen_meta = _pop_gen_meta(evaluator, args.max_new_tokens)

            pred_boxes = extract_bboxes(
                resp, image_width=item.width, image_height=item.height, coord_mode=bbox_coord_scale
            )
            rec_pred: dict[str, Any] = {
                "_global_idx": global_idx,
                "sample_id": item.sample_id,
                "image_path": item.image_path,
                "dataset": item.dataset,
                "category": item.category,
                "template_mode": template_mode,
                "reference_id": ref_paths[0] if ref_paths else None,
                "reference_ids": list(ref_paths),
                "field_intervention": field_intervention,
                "coord_scale": bbox_coord_scale,
                "width": item.width,
                "height": item.height,
                "gt_boxes_norm": [list(b) for b in item.gt_boxes_norm],
                "pred_boxes_norm": pred_boxes,
                "unclosed_think": has_unclosed_think(resp),
                "output_tokens": gen_meta["output_tokens"],
                "truncated": gen_meta["truncated"],
                "finish_reason": gen_meta["finish_reason"],
                "response": resp,
            }
            if cf_info is not None:
                rec_pred["stage1_cgf_peak"] = cf_info["peak_prob"]
                rec_pred["stage1_cgf_bbox"] = cf_info["candidate_bbox"]
            preds.append(rec_pred)
            if (local_idx + 1) % 25 == 0 or (local_idx + 1) == len(sharded_items):
                cur = score_mmad_bbox(preds)
                print(
                    f"[mmad_bbox shard={shard_idx}/{num_shards}] {local_idx + 1}/{len(sharded_items)} "
                    f"mIoU={cur['mIoU']:.4f} union_mIoU={cur['union_mIoU']:.4f} "
                    f"IoU@0.5={cur['iou_at_50']:.4f} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    finally:
        store.close()

    summary = score_mmad_bbox(preds)
    summary["elapsed_s"] = round(time.time() - t0, 1)
    summary["mode"] = "mmad_bbox"
    summary["template_mode"] = template_mode
    summary["field_intervention"] = field_intervention
    summary["multi_box_prompt"] = bool(multi_box_prompt)
    summary["bbox_coord_scale"] = bbox_coord_scale
    summary["max_new_tokens"] = int(args.max_new_tokens)
    summary.update(_summarize_gen_telemetry(preds))
    summary["use_mot_bridge"] = bool(use_mot_bridge)
    summary["use_counterfactual_evidence"] = bool(args.use_counterfactual_evidence)
    summary["cf_evidence_mode"] = "mot_bridge" if use_mot_bridge else (cf_mode if args.use_counterfactual_evidence else "none")
    summary["disable_thinking"] = bool(getattr(args, "disable_thinking", False))
    summary["shard_idx"] = shard_idx
    summary["num_shards"] = num_shards
    summary["total_unsharded_count"] = len(all_items)
    return summary, preds


def _load_open_eval_items(args: argparse.Namespace) -> list[dict[str, Any]]:
    rng = random.Random(args.seed)
    items: list[dict[str, Any]] = []

    if args.data_jsonl is not None:
        zips: dict[str, zipfile.ZipFile] = {}
        try:
            for line in args.data_jsonl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("status") not in (None, "ok"):
                    continue
                q_img = _open_realiad_zip_image(
                    args.realiad_root, args.image_root, zips,
                    rec.get("image_path"), rec.get("image_member"), rec.get("category"),
                )
                ref_img = _open_realiad_zip_image(
                    args.realiad_root, args.image_root, zips,
                    rec.get("ref_path"), rec.get("ref_member"), rec.get("category"),
                )
                geom = rec.get("geometry") or {"has_defect": bool(rec.get("is_anomaly", False)), "bbox_norm": None}
                cat_name = str(rec.get("category", "part"))
                cat_read = cat_name.replace("_", " ")
                is_anom = bool(geom.get("has_defect", False))
                # Cross-apply neutral & adversarial prompts to BOTH normal & anomalous records
                use_adv = (len(items) % 2 == 1)
                if use_adv:
                    if is_anom:
                        q_txt = rng.choice(ADVERSARIAL_NORMAL_PREMISE_TRAPS).format(cat=cat_read)
                    else:
                        q_txt = str(rec.get("question") or rng.choice(ADVERSARIAL_DEFECT_TRAPS).format(cat=cat_read))
                    prompt_style = "adversarial"
                else:
                    q_txt = rng.choice(NEUTRAL_EVAL_PROMPTS).format(cat=cat_read)
                    prompt_style = "neutral"
                items.append({
                    "sample_id": str(rec.get("id", len(items))),
                    "dataset": str(rec.get("source", "counterfactual_iad")),
                    "category": cat_name,
                    "query_img": q_img,
                    "ref_imgs": [ref_img],
                    "mask_path": rec.get("mask_path"),
                    "geometry": geom,
                    "is_anomaly": is_anom,
                    "defect_type": str(rec.get("defect_type", "")),
                    "question": q_txt,
                    "prompt_style": prompt_style,
                    "reference_report": str(rec.get("open_report", "")),
                })
                if args.max_samples is not None and len(items) >= args.max_samples:
                    break
        finally:
            for zf in zips.values():
                zf.close()
        return items

    if args.dev_root is not None:
        samples = load_mvtec_style(args.dev_root, args.dataset_name or args.dev_root.name)
        by_cat = defaultdict(list)
        for s in samples:
            by_cat[s.category].append(s)
        norm_idx = 0
        anom_idx = 0
        for cat, cat_items in sorted(by_cat.items()):
            train_ok = [s for s in cat_items if s.split == "train" and s.label == 0]
            test_items = [s for s in cat_items if s.split == "test"]
            if not train_ok or not test_items:
                continue
            ref_s = rng.sample(train_ok, min(args.k_shot, len(train_ok)))
            ref_imgs = []
            for r in ref_s:
                with Image.open(Path(r.image)) as rim:
                    ref_imgs.append(rim.convert("RGB"))
            for s in test_items:
                img_path = Path(s.image)
                mask_path = Path(s.mask) if s.mask else None
                geom = _mask_to_geometry(mask_path)
                cat_read = cat.replace("_", " ")
                # Cross-apply neutral & adversarial prompts evenly to BOTH normal & anomalous samples
                if s.label == 0:
                    use_adv = (norm_idx % 2 == 1)
                    norm_idx += 1
                    q_txt = (
                        rng.choice(ADVERSARIAL_DEFECT_TRAPS).format(cat=cat_read)
                        if use_adv
                        else rng.choice(NEUTRAL_EVAL_PROMPTS).format(cat=cat_read)
                    )
                else:
                    use_adv = (anom_idx % 2 == 1)
                    anom_idx += 1
                    q_txt = (
                        rng.choice(ADVERSARIAL_NORMAL_PREMISE_TRAPS).format(cat=cat_read)
                        if use_adv
                        else rng.choice(NEUTRAL_EVAL_PROMPTS).format(cat=cat_read)
                    )
                prompt_style = "adversarial" if use_adv else "neutral"
                with Image.open(img_path) as im:
                    q_img = im.convert("RGB")
                items.append({
                    "sample_id": f"{s.category}/{s.defect}/{img_path.name}",
                    "dataset": args.dataset_name or args.dev_root.name,
                    "category": s.category,
                    "query_img": q_img,
                    "ref_imgs": ref_imgs,
                    "mask_path": str(mask_path) if mask_path is not None else None,
                    "geometry": geom,
                    "is_anomaly": bool(s.label == 1),
                    "defect_type": s.defect,
                    "question": q_txt,
                    "prompt_style": prompt_style,
                    "reference_report": "",
                })
        if args.max_samples is not None and len(items) > args.max_samples:
            pos = [x for x in items if x["is_anomaly"]]
            neg = [x for x in items if not x["is_anomaly"]]
            half = args.max_samples // 2
            items = rng.sample(pos, min(len(pos), half)) + rng.sample(neg, min(len(neg), args.max_samples - min(len(pos), half)))
        return items

    raise ValueError("Provide either --data-jsonl or --dev-root for dev_open / open_bench mode.")


def run_open_bench(args: argparse.Namespace, evaluator: SenseNovaOpenEvaluator) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    all_items = _load_open_eval_items(args)
    shard_idx = int(getattr(args, "shard_idx", 0))
    num_shards = int(getattr(args, "num_shards", 1))
    sharded_items = slice_shard_indexed(all_items, shard_idx=shard_idx, num_shards=num_shards)

    vlm_client = VLMClient() if args.vlm_judge else None
    peak_thr = float(getattr(args, "cgf_peak_threshold", 0.22))
    cf_mode = str(getattr(args, "cf_evidence_mode", "full"))
    run_ode = bool(getattr(args, "run_repair_ode", False))
    field_intervention = str(getattr(args, "field_intervention", "aligned"))
    multi_box_prompt = bool(getattr(args, "multi_box_prompt", False))
    bbox_coord_scale = str(getattr(args, "bbox_coord_scale", "auto"))
    use_mot_bridge = getattr(evaluator, "mot_bridge", None) is not None
    prev_field: torch.Tensor | None = None
    prev_delta_h: torch.Tensor | None = None
    prev_amap: np.ndarray | None = None

    preds: list[dict[str, Any]] = []
    t0 = time.time()

    for local_idx, (global_idx, it) in enumerate(sharded_items):
        q_img: Image.Image = it["query_img"]
        ref_imgs: list[Image.Image] = it["ref_imgs"]
        images = list(ref_imgs) + [q_img]
        amap_np: np.ndarray | None = None
        panel_img: Image.Image | None = None
        cf_info: dict[str, Any] | None = None
        attach_cf_img = False
        field_t: torch.Tensor | None = None
        delta_h_gen: torch.Tensor | None = None
        shift_rng = random.Random(args.seed + global_idx * 131 + 17)
        swap_field_cur = prev_field
        swap_dh_cur = prev_delta_h

        if use_mot_bridge:
            field_t, amap_np, delta_h_gen = evaluator.compute_physical_field(
                q_img, ref_imgs, seed=args.seed + global_idx
            )
            cf_info = summarize_stage1_cgf_evidence(amap_np, peak_threshold=peak_thr)
            prev_field, prev_delta_h = field_t, delta_h_gen
        elif args.use_counterfactual_evidence:
            cf_call_kw_r: dict[str, Any] = {
                "num_ode_steps": args.ode_steps,
                "seed": args.seed + global_idx,
                "run_repair_ode": run_ode,
                "cgf_threshold": peak_thr,
            }
            try:
                _cf_pr = inspect.signature(evaluator.compute_counterfactual_evidence).parameters
                if ("render_panel" in _cf_pr) or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _cf_pr.values()):
                    cf_call_kw_r["render_panel"] = False
            except (TypeError, ValueError, AttributeError):
                pass
            _, amap_raw, _ = evaluator.compute_counterfactual_evidence(
                q_img, ref_imgs, **cf_call_kw_r
            )
            amap_np = apply_map_intervention_np(
                amap_raw, mode=field_intervention, rng=shift_rng, swap_map=prev_amap
            )
            prev_amap = amap_raw
            cf_info = summarize_stage1_cgf_evidence(amap_np, peak_threshold=peak_thr)
            if cf_mode in ("full", "heatmap_only"):
                panel_img = render_counterfactual_evidence_panel(
                    q_img, repair_img=None, anomaly_map=amap_np,
                    calibrated=(getattr(evaluator, "calibrator", None) is not None),
                )
                images.append(panel_img)
                attach_cf_img = True

        if (not use_mot_bridge) and args.use_counterfactual_evidence and cf_mode == "cgf_box_only" and cf_info is not None:
            resp = _format_cgf_box_only_response(cf_info)
            gen_meta = {"output_tokens": None, "max_new_tokens": int(args.max_new_tokens), "truncated": False, "finish_reason": "deterministic"}
        else:
            header_lines = [f"Image-{i + 1} (Normal Reference): <image>" for i in range(len(ref_imgs))]
            q_num = len(ref_imgs) + 1
            header_lines.append(f"Image-{q_num} (Query Sample): <image>")
            if attach_cf_img:
                header_lines.append(
                    f"Image-{q_num + 1} (Stage-1 Pixel-Space Restoration Field Overlay): <image>"
                )
            if (not use_mot_bridge) and cf_info is not None and cf_mode in ("full", "text_only"):
                header_lines.append(cf_info["summary_line"])
            prompt = (
                "\n".join(header_lines)
                + "\n"
                + (it["question"] or f"Inspect this {it['category'].replace('_', ' ')} against the normal reference.")
                + "\nFormat your response with clear fields: Verdict (normal/defective), Defect Type, Severity, "
                  "Region, BBox ([x1, y1, x2, y2] in [0, 1] or none), Inspection Report, and Counterfactual Normal Appearance."
            )
            prompt = apply_multi_box_prompt(prompt, enabled=multi_box_prompt)
            use_nsr_open = bool(getattr(args, "use_native_self_repair_slot", False))
            if use_nsr_open:
                from iadu.fixpoint.train_uniflow_ddp import insert_native_self_repair_placeholder

                rep_pil = _call_blind_self_repair_eval(
                    evaluator,
                    q_img,
                    ref_imgs,
                    ode_steps=max(1, int(getattr(args, "blind_repair_steps", 1))),
                    seed=args.seed + global_idx,
                )
                num_before_repair = len(images)
                images.append(rep_pil)
                prompt = insert_native_self_repair_placeholder(prompt, num_base_images=num_before_repair)
            gen_kwargs: dict[str, Any] = {"max_new_tokens": args.max_new_tokens}
            if use_nsr_open:
                try:
                    _gpo = inspect.signature(evaluator.generate_response).parameters
                    if ("query_img_index" in _gpo) or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in _gpo.values()
                    ):
                        gen_kwargs["query_img_index"] = len(ref_imgs)
                except (TypeError, ValueError):
                    pass
            if use_mot_bridge and field_t is not None:
                gen_kwargs.update({
                    "field": field_t,
                    "delta_h_gen": delta_h_gen,
                    "field_intervention": field_intervention,
                    "shift_rng": shift_rng,
                    "swap_field": swap_field_cur,
                    "swap_delta_h": swap_dh_cur,
                    "query_img_index": len(ref_imgs),
                })
            if hasattr(evaluator, "last_gen_meta"):
                evaluator.last_gen_meta = None
            resp = evaluator.generate_response(images, prompt, **gen_kwargs)
            gen_meta = _pop_gen_meta(evaluator, args.max_new_tokens)

        pred_boxes = extract_bboxes(
            resp, image_width=q_img.width, image_height=q_img.height, coord_mode=bbox_coord_scale
        )
        geom = it["geometry"]
        prompt_style = str(it.get("prompt_style", "neutral"))

        rec_out: dict[str, Any] = {
            "_global_idx": global_idx,
            "sample_id": it["sample_id"],
            "dataset": it["dataset"],
            "category": it["category"],
            "is_anomaly": it["is_anomaly"],
            "prompt_style": prompt_style,
            "field_intervention": field_intervention,
            "coord_scale": bbox_coord_scale,
            "width": q_img.width,
            "height": q_img.height,
            "geometry": geom,
            "pred_boxes_norm": pred_boxes,
            "unclosed_think": has_unclosed_think(resp),
            "output_tokens": gen_meta["output_tokens"],
            "truncated": gen_meta["truncated"],
            "finish_reason": gen_meta["finish_reason"],
            "response": resp,
            "judge_attempted": bool(vlm_client is not None),
        }
        if cf_info is not None:
            rec_out["stage1_cgf_peak"] = cf_info["peak_prob"]
            rec_out["stage1_cgf_bbox"] = cf_info["candidate_bbox"]

        if not it["is_anomaly"]:
            ref_res = score_normal_refusal(resp, is_adversarial_trap=(prompt_style == "adversarial"))
            rec_out["refusal"] = ref_res.to_dict()

        if amap_np is not None:
            cf_res = compute_counterfactual_consistency(resp, amap_np, threshold=args.cgf_threshold)
            rec_out["counterfactual_consistency"] = cf_res.to_dict()

        if vlm_client is not None:
            # Model-independent judge input: ONLY raw query + GT mask/bbox (never candidate's panel!)
            judge_img = make_judge_evidence_image(
                q_img,
                gt_mask_path=it.get("mask_path"),
                gt_bbox_norm=geom.get("bbox_norm"),
            )
            try:
                r_score = grade_open_report_with_vlm(
                    client=vlm_client,
                    report_text=resp,
                    gt_geometry=geom,
                    category=it["category"],
                    defect_type=it["defect_type"],
                    question=it["question"],
                    reference_report=it["reference_report"],
                    evidence_image=judge_img,
                )
                rec_out["rubric"] = r_score.to_dict()
            except Exception as exc:
                rec_out["rubric_error"] = str(exc)[:200]

        preds.append(rec_out)
        if (local_idx + 1) % 10 == 0 or (local_idx + 1) == len(sharded_items):
            print(
                f"[{args.mode} shard={shard_idx}/{num_shards}] {local_idx + 1}/{len(sharded_items)} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

    summary = summarize_open_bench_predictions(
        preds,
        mode=args.mode,
        use_counterfactual_evidence=bool(args.use_counterfactual_evidence),
        disable_thinking=bool(getattr(args, "disable_thinking", False)),
    )
    summary["cf_evidence_mode"] = "mot_bridge" if use_mot_bridge else (cf_mode if args.use_counterfactual_evidence else "none")
    summary["use_mot_bridge"] = bool(use_mot_bridge)
    summary["field_intervention"] = field_intervention
    summary["multi_box_prompt"] = bool(multi_box_prompt)
    summary["bbox_coord_scale"] = bbox_coord_scale
    summary["max_new_tokens"] = int(args.max_new_tokens)
    summary.update(_summarize_gen_telemetry(preds))
    summary["elapsed_s"] = round(time.time() - t0, 1)
    summary["shard_idx"] = shard_idx
    summary["num_shards"] = num_shards
    summary["total_unsharded_count"] = len(all_items)
    return summary, preds


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dev_open", "mmad_mcq", "mmad_bbox", "open_bench"), required=True)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--sensenova-repo", type=Path, default=None)
    parser.add_argument("--und-lora", type=Path, default=None, help="Optional legacy `_und` PEFT LoRA adapter dir")
    parser.add_argument("--gen-lora", type=Path, default=None, help="Optional legacy `_mot_gen` PEFT LoRA adapter dir")
    parser.add_argument(
        "--peft-adapter",
        type=Path,
        default=None,
        help="Direct path to Pure K=1 `standard_peft_export/` (or parent checkpoint dir); auto-probes sibling `calibrator.pt`.",
    )
    parser.add_argument(
        "--merge-peft",
        action="store_true",
        default=False,
        help="Execute `PeftModel.from_pretrained(...).merge_and_unload()` into base weights (auto-enables --same-weight-keep).",
    )
    parser.add_argument(
        "--same-weight-keep",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use same-weight REPAIR/KEEP CGF (`same_weight_keep=True`, `null_drop_refs=True`, never `disable_adapter()`). Auto-enabled for Pure K=1 / --merge-peft.",
    )
    parser.add_argument(
        "--matched-ref-keep",
        action="store_true",
        default=False,
        help="Use symmetric matched-reference KEEP (`null_drop_refs=False`) for Self-CGF evidence.",
    )
    parser.add_argument("--calibrator-ckpt", type=Path, default=None, help="Optional MonotoneFieldCalibrator checkpoint file or parent dir")
    parser.add_argument(
        "--mot-bridge-ckpt",
        type=Path,
        default=None,
        help="Optional MoT-Bridge checkpoint file, parent dir containing `mot_bridge.pt`, or 'auto' (sibling of --peft-adapter). Omitting disables MoT-Bridge with zero behavior change.",
    )
    parser.add_argument("--use-counterfactual-evidence", action="store_true", help="Enable Stage-1 pixel-space restoration field evidence feedback into _und")
    parser.add_argument(
        "--cf-evidence-mode",
        choices=("full", "heatmap_only", "text_only", "cgf_box_only"),
        default="full",
        help="Ablation mode when --use-counterfactual-evidence is set: full (Image-3 + summary), heatmap_only, text_only, or cgf_box_only (skip LLM, direct Stage-1 box).",
    )
    parser.add_argument(
        "--field-intervention",
        choices=VALID_INTERVENTION_MODES,
        default="aligned",
        help="Causal field intervention mode for MoT-Bridge / CGF audits: aligned (default), shifted, swapped, or zero.",
    )
    parser.add_argument(
        "--template-mode",
        choices=("similar", "random"),
        default="similar",
        help="MMAD reference template selection: 'similar' (default) or 'random' (MMAD Table 2 official 1-shot random_templates[0]).",
    )
    parser.add_argument(
        "--multi-box-prompt",
        action="store_true",
        default=False,
        help="Instruct the model to output separate tight bounding boxes per distinct defect instance (up to 4).",
    )
    parser.add_argument(
        "--bbox-coord-scale",
        choices=("auto", "norm1", "norm1000", "pixel"),
        default="auto",
        help="Bounding-box coordinate space convention: auto (default, [0,1] or [0,1000] on >1000px images), norm1, norm1000, or pixel.",
    )
    parser.add_argument(
        "--run-repair-ode",
        action="store_true",
        default=False,
        help="Explicitly run the 16-step Zero-Drift repair ODE during Stage-1 evidence computation (skipped by default for 5x faster heatmap+cue eval).",
    )
    parser.add_argument(
        "--use-native-self-repair-slot",
        action="store_true",
        default=False,
        help="Arm C zero-sidecar closed-loop self-repair input: generate blind self-repair image and insert as native SenseNova image slot (default False).",
    )
    parser.add_argument(
        "--blind-repair-steps",
        type=int,
        default=1,
        help="Blind self-repair steps when --use-native-self-repair-slot is set (default 1 = 1-step fast_cgf x0_hat; >=2 = unclamped blind ODE).",
    )
    parser.add_argument("--mmad-root", type=Path, default=None, help="Directory containing MMAD json & zip archives")
    parser.add_argument("--data-jsonl", type=Path, default=None, help="Counterfactual-IAD / open-bench JSONL")
    parser.add_argument("--realiad-root", type=Path, default=None, help="Real-IAD root for zip image lookup")
    parser.add_argument("--image-root", type=Path, default=None, help="Optional base dir for local image paths")
    parser.add_argument("--dev-root", type=Path, default=None, help="Non-heldout MVTec-style dev root (e.g. reinad_dev)")
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--datasets", type=str, nargs="*", default=None, help="Subset of MMAD datasets")
    parser.add_argument("--k-shot", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--ode-steps", type=int, default=16)
    parser.add_argument("--cgf-threshold", type=float, default=0.5)
    parser.add_argument("--cgf-peak-threshold", type=float, default=0.22, help="Stage-1 CGF peak & component threshold (isomorphic to precompute_cf_evidence.py)")
    parser.add_argument("--vlm-judge", action="store_true", help="Grade open reports with VLMClient 5-point rubric")
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        default=False,
        help="Append SenseNova-U1 official non-thinking prefix '<think>\\n\\n</think>\\n\\n' after the assistant header.",
    )
    parser.add_argument("--allow-heldout-final", action="store_true", help="REQUIRED to unlock MMAD/MVTec/VisA/LOCO/GoodsAD")
    parser.add_argument("--shard-idx", type=int, default=0, help="0-based shard index for parallel multi-GPU/node evaluation")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of parallel shards (1 = unsharded)")
    parser.add_argument(
        "--merge-shards",
        type=str,
        nargs="+",
        default=None,
        help="Glob pattern(s) or paths of shard summary .json or .predictions.jsonl files to merge into --out",
    )
    parser.add_argument(
        "--allow-partial-merge",
        action="store_true",
        default=False,
        help="Allow merging an incomplete subset of shards (default raises on missing shard indices)",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output summary JSON path")
    parser.add_argument("--pred-out", type=Path, default=None, help="Optional per-sample predictions JSONL path")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Pure CPU shard-merge mode (no GPU / no model / no held-out image reads)
    if args.merge_shards:
        summary, _ = merge_mmad_open_shards(
            args.merge_shards,
            mode=args.mode,
            out_json=args.out,
            pred_out=args.pred_out,
            allow_partial_merge=args.allow_partial_merge,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    # Hard held-out safety gate BEFORE loading any model or reading any files!
    try:
        enforce_heldout_gate(
            mode=args.mode,
            data_paths=(args.mmad_root, args.data_jsonl, args.dev_root, args.realiad_root, args.image_root),
            dataset_name=args.dataset_name,
            datasets=args.datasets,
            allow_heldout_final=args.allow_heldout_final,
        )
    except PermissionError as exc:
        print(str(exc))
        return 2

    if args.model_dir is None or args.sensenova_repo is None:
        raise SystemExit("--model-dir and --sensenova-repo are required unless using --merge-shards.")
    if args.num_shards < 1 or not (0 <= args.shard_idx < args.num_shards):
        raise SystemExit(f"Invalid sharding: shard_idx={args.shard_idx}, num_shards={args.num_shards}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    evaluator = SenseNovaOpenEvaluator(
        model_dir=args.model_dir,
        sensenova_repo=args.sensenova_repo,
        und_lora=args.und_lora,
        gen_lora=args.gen_lora,
        calibrator_ckpt=args.calibrator_ckpt,
        mot_bridge_ckpt=args.mot_bridge_ckpt,
        device=device,
        dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
        disable_thinking=args.disable_thinking,
        peft_adapter=args.peft_adapter,
        merge_peft=args.merge_peft,
        same_weight_keep=args.same_weight_keep,
        matched_ref_keep=bool(args.matched_ref_keep),
    )

    if args.mode == "mmad_mcq":
        if args.mmad_root is None:
            raise SystemExit("--mmad-root is required for --mode mmad_mcq")
        summary, preds = run_mmad_mcq(args, evaluator)
    elif args.mode == "mmad_bbox":
        if args.mmad_root is None:
            raise SystemExit("--mmad-root is required for --mode mmad_bbox")
        summary, preds = run_mmad_bbox(args, evaluator)
    else:
        summary, preds = run_open_bench(args, evaluator)

    summary["same_weight_keep"] = bool(getattr(evaluator, "same_weight_keep", False))
    summary["matched_ref_keep"] = bool(getattr(evaluator, "matched_ref_keep", False))
    summary["load_meta"] = getattr(evaluator, "load_meta", None)
    pred_path = args.pred_out or args.out.with_suffix(".predictions.jsonl")
    summary["pred_path"] = str(pred_path)

    pred_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pred = pred_path.with_suffix(pred_path.suffix + ".tmp")
    with tmp_pred.open("w", encoding="utf-8") as fh:
        for p in preds:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    os.replace(tmp_pred, pred_path)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_out, args.out)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
