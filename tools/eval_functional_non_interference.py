#!/usr/bin/env python3
"""Experiment C: Functional Non-Interference Audit (Stage 1 Arm B s300 vs Stage 2 UniFlow v3 Champion).

Quantifies the exact downstream functional drift induced by updating `_und lora_B` during
Stage 2 DAPO (with all 588 `_mot_gen` tensors and 294 `_und lora_A` tensors bit-exact frozen,
`max_abs_diff = 0.0`), specifically addressing the reviewer question about `_mot_gen` reading
`_und`-constructed conditioning and KEEP KV prefixes (`sensenova_adapter.py:568,787`).

Two strictly paired evaluation parts on the exact same reference banks, queries, masks,
prompts, and noise seeds (both weights loaded with `--merge-peft --same-weight-keep`, zero
`MoT-Bridge` sidecar, recording exact SHA-256 of each `adapter_model.safetensors`):

  Part 1 — Native CGF Detection Functional Drift (`MVTec-AD` 15 cats / 1,725 queries +
           `VisA` 12 cats / 2,162 queries, 4-shot seed=0):
    * Reuses `tools/eval_heldout_suite.py` scorers and metrics (`native_raw_cgf`, `cal_cgf`,
      `native_v2_hybrid768_plus_cgf`, `native_v3_pure_joint`, `fixpoint_global_fuse`,
      `fixpoint_coupled`, `fixpoint_v3_joint`), reporting exact `Δ(Champ - s300)` on
      `I-AUROC / P-AUROC / PRO30 / P-AP`.
    * Direct per-image numerical drift between Stage 1 and Stage 2 `native_raw_cgf` (and
      `cal_cgf`) pixel maps: `mean_map_l1`, `mean_map_cosine_sim`, `mean_img_score_spearman`
      (both category-macro and global across all queries).

  Part 2 — 20-Step Defect Injection (Synthesis) & Local Repair Output Drift
           (`MVTec U-13`, 5 samples/cat × 13 cats = 65 Synthesis + 65 Real-Anomaly Repair,
           identical normal/query, mask, prompt, and 20-step initial Gaussian noise seed):
    * Cross-stage pixel drift: `PSNR(s300_out, champ_out)`, `L1(s300_out, champ_out)`,
      `outside_PSNR(s300_out, champ_out)`, `inside_L1(s300_out, champ_out)`.
    * Paired quality deltas `Δ(Champ - s300)`: `Out-PSNR`, `In-L1`, `DINO_defect_jump`
      (synthesis) and `DINO_target_suppression_abs` / `DINO_target_suppression_pct` (repair).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from iadu.eval.seg_metrics import category_metrics  # noqa: E402
from iadu.fixpoint.fast_cgf import topk_image_score  # noqa: E402
from iadu.fixpoint.train_s2_ddp import DEFAULT_INJECT_PROMPT_TPL  # noqa: E402
from tools.eval_generation_suite import _mse_to_psnr, evaluate_g1_mask_fidelity  # noqa: E402
from tools.eval_heldout_suite import (  # noqa: E402
    DEFAULT_PROMPT_NORM,
    DEFAULT_W_UND_FUSION,
    FixpointCoupledScorer,
    ZipImageStore,
    _build_ruler,
    _compute_fewshot_und_fusion_arms,
    _macro_average,
    _pil_to_unit_tensor,
    assert_heldout_final_allowed,
    compute_category_metrics_dual,
    load_heldout_zip,
    load_peft_or_s1_checkpoint,
    sample_nested_references,
)

DEFAULT_MODEL_DIR = Path("models/sensenova/SenseNova-U1.5-8B-MoT")
DEFAULT_SENSENOVA_REPO = Path("models/ref_code/SenseNova-U1")
DEFAULT_DINOV2_PATH = Path("models/facebook/dinov2-large")
DEFAULT_MMAD_DIR = Path("data/datasets/MMAD")
DEFAULT_S1_ADAPTER = Path("work/stage1_sft/ckpt_step_001000/standard_peft_export")
DEFAULT_S2_ADAPTER = Path("checkpoints/uniflow_iad_stage2_lora")
DEFAULT_CALIBRATOR_CKPT = Path("checkpoints/cgf_calibrator/calibrator.pt")

MVTEC_U13_CATEGORIES: tuple[str, ...] = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "transistor",
    "wood",
)

PART1_METRICS: tuple[str, ...] = ("image_auroc", "pixel_auroc", "aupro30", "pixel_ap", "pixel_f1max")
PART1_VARIANTS: tuple[str, ...] = (
    "native_raw_cgf",
    "cal_cgf",
    "native_v2_hybrid768_plus_cgf",
    "native_v3_pure_joint",
    "fixpoint_global_fuse",
    "fixpoint_coupled",
    "fixpoint_v3_joint",
)


# ---------------------------------------------------------------------------
# Pure Numerical Helpers (Unit-Tested)
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_adapter_safetensors(adapter_dir: Path) -> Path:
    cand = adapter_dir / "adapter_model.safetensors"
    if cand.is_file():
        return cand
    sub = adapter_dir / "standard_peft_export" / "adapter_model.safetensors"
    if sub.is_file():
        return sub
    raise FileNotFoundError(f"adapter_model.safetensors not found under {adapter_dir}")


def compute_map_pair_drift(map_a: np.ndarray, map_b: np.ndarray) -> dict[str, float]:
    """Compute per-image direct numerical drift (L1 & cosine similarity) between two 2D anomaly maps."""
    a = np.asarray(map_a, dtype=np.float64).reshape(-1)
    b = np.asarray(map_b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Map shapes must match and be non-empty: {a.shape} vs {b.shape}")
    l1 = float(np.mean(np.abs(b - a)))
    max_abs = float(np.max(np.abs(b - a)))
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 and nb < 1e-12:
        cos = 1.0
    elif na < 1e-12 or nb < 1e-12:
        cos = 0.0
    else:
        cos = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return {"map_l1": l1, "map_max_abs": max_abs, "map_cosine_sim": cos}


def safe_spearman(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 2 or xa.shape != ya.shape:
        return float("nan")
    if np.allclose(xa, xa[0], atol=1e-12) and np.allclose(ya, ya[0], atol=1e-12):
        return 1.0
    if np.allclose(xa, xa[0], atol=1e-12) or np.allclose(ya, ya[0], atol=1e-12):
        return float("nan")
    rho, _ = spearmanr(xa, ya)
    return float(rho) if rho is not None and math.isfinite(float(rho)) else float("nan")


def compute_cross_stage_image_drift(
    img_s1: Image.Image,
    img_s2: Image.Image,
    mask_bin: np.ndarray,
    *,
    eval_size: int = 512,
) -> dict[str, float]:
    """Compute cross-stage pixel drift between Stage 1 and Stage 2 outputs on identical input & noise."""
    a = np.asarray(img_s1.convert("RGB").resize((eval_size, eval_size), Image.LANCZOS), dtype=np.float32) / 255.0
    b = np.asarray(img_s2.convert("RGB").resize((eval_size, eval_size), Image.LANCZOS), dtype=np.float32) / 255.0
    m = np.asarray(mask_bin) > 0.5
    if m.shape != (eval_size, eval_size):
        m = cv2.resize(m.astype(np.uint8), (eval_size, eval_size), interpolation=cv2.INTER_NEAREST) > 0
    bg = ~m

    diff = b - a
    full_mse = float(np.mean(diff ** 2))
    full_l1 = float(np.mean(np.abs(diff)))
    full_psnr = _mse_to_psnr(full_mse)
    if bg.any():
        out_mse = float(np.mean(diff[bg] ** 2))
        out_l1 = float(np.mean(np.abs(diff[bg])))
        out_psnr = _mse_to_psnr(out_mse)
    else:
        out_l1 = float("nan")
        out_psnr = float("nan")
    in_l1 = float(np.mean(np.abs(diff[m]))) if m.any() else float("nan")
    return {
        "cross_stage_psnr_db": round(full_psnr, 4),
        "cross_stage_l1": round(full_l1, 6),
        "cross_stage_outside_psnr_db": round(out_psnr, 4) if math.isfinite(out_psnr) else float("nan"),
        "cross_stage_outside_l1": round(out_l1, 6) if math.isfinite(out_l1) else float("nan"),
        "cross_stage_inside_l1": round(in_l1, 6) if math.isfinite(in_l1) else float("nan"),
    }


def compute_paired_delta_summary(
    s1_vals: Sequence[float],
    s2_vals: Sequence[float],
) -> dict[str, float]:
    """Paired summary for Stage 1 vs Stage 2 arrays (`delta = s2 - s1`)."""
    a = np.asarray([float(v) for v in s1_vals], dtype=np.float64)
    b = np.asarray([float(v) for v in s2_vals], dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    if not valid.any():
        return {
            "n": 0,
            "s1_mean": float("nan"),
            "s2_mean": float("nan"),
            "delta_mean": float("nan"),
            "delta_std": float("nan"),
            "delta_ci95_half": float("nan"),
        }
    av, bv = a[valid], b[valid]
    d = bv - av
    n = int(d.size)
    std = float(np.std(d, ddof=1)) if n > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "s1_mean": round(float(np.mean(av)), 6),
        "s2_mean": round(float(np.mean(bv)), 6),
        "delta_mean": round(float(np.mean(d)), 6),
        "delta_std": round(std, 6),
        "delta_ci95_half": round(ci95, 6),
    }


@torch.no_grad()
def evaluate_repair_quality(
    anom_pil: Image.Image,
    repaired_pil: Image.Image,
    mask_bin: np.ndarray,
    *,
    ruler: Any | None = None,
    ref_bank: Any | None = None,
    ruler_size: int = 518,
    eval_size: int = 256,
) -> dict[str, float]:
    """Compute repair Out-PSNR, In-L1, and DINO target anomaly suppression on a real anomalous query."""
    a = np.asarray(anom_pil.convert("RGB").resize((eval_size, eval_size), Image.LANCZOS), dtype=np.float32) / 255.0
    r = np.asarray(repaired_pil.convert("RGB").resize((eval_size, eval_size), Image.LANCZOS), dtype=np.float32) / 255.0
    m = np.asarray(mask_bin) > 0.5
    if m.shape != (eval_size, eval_size):
        m = cv2.resize(m.astype(np.uint8), (eval_size, eval_size), interpolation=cv2.INTER_NEAREST) > 0
    bg = ~m

    out_mse = float(np.mean((r[bg] - a[bg]) ** 2)) if bg.any() else 0.0
    out_psnr = _mse_to_psnr(out_mse)
    in_l1 = float(np.mean(np.abs(r[m] - a[m]))) if m.any() else 0.0
    out_l1 = float(np.mean(np.abs(r[bg] - a[bg]))) if bg.any() else 0.0

    s0_tgt = float("nan")
    s_rep_tgt = float("nan")
    supp_abs = float("nan")
    supp_pct = float("nan")
    dino_out_drift = float("nan")
    if ruler is not None and ref_bank is not None and m.any():
        dev = getattr(ruler, "device", "cpu")
        ta = _pil_to_unit_tensor(anom_pil, ruler_size, dev).unsqueeze(0)
        tr = _pil_to_unit_tensor(repaired_pil, ruler_size, dev).unsqueeze(0)
        amap_orig = ruler.compare_with_bank(ta, ref_bank).anomaly_map  # [1, Hp, Wp]
        amap_rep = ruler.compare_with_bank(tr, ref_bank).anomaly_map
        m_orig = F.interpolate(
            amap_orig.unsqueeze(1).float(), size=(eval_size, eval_size), mode="bilinear", align_corners=False
        )[0, 0].detach().cpu().numpy()
        m_rep = F.interpolate(
            amap_rep.unsqueeze(1).float(), size=(eval_size, eval_size), mode="bilinear", align_corners=False
        )[0, 0].detach().cpu().numpy()
        s0_tgt = float(np.mean(m_orig[m]))
        s_rep_tgt = float(np.mean(m_rep[m]))
        supp_abs = s0_tgt - s_rep_tgt
        supp_pct = 100.0 * supp_abs / max(s0_tgt, 1e-6)
        if bg.any():
            dino_out_drift = float(np.mean(np.abs(m_rep[bg] - m_orig[bg])))

    return {
        "outside_psnr_db": round(out_psnr, 4),
        "outside_l1": round(out_l1, 6),
        "inside_visual_l1": round(in_l1, 6),
        "dino_orig_inside": round(s0_tgt, 6) if math.isfinite(s0_tgt) else float("nan"),
        "dino_repaired_inside": round(s_rep_tgt, 6) if math.isfinite(s_rep_tgt) else float("nan"),
        "dino_target_suppression_abs": round(supp_abs, 6) if math.isfinite(supp_abs) else float("nan"),
        "dino_target_suppression_pct": round(supp_pct, 4) if math.isfinite(supp_pct) else float("nan"),
        "dino_outside_drift": round(dino_out_drift, 6) if math.isfinite(dino_out_drift) else float("nan"),
    }


def _select_evenly_spaced(items: Sequence[Any], n: int) -> list[Any]:
    if len(items) <= n:
        return list(items)
    idxs = np.linspace(0, len(items) - 1, num=n, dtype=int)
    return [items[int(i)] for i in idxs]


def _extract_defect_label_from_member(member: str) -> str:
    parts = Path(member).parts
    if len(parts) >= 2:
        raw = parts[-2].replace("_", " ").strip()
        if raw and raw.lower() not in ("good", "test", "train", "ground_truth"):
            return raw
    return "surface defect"


# ---------------------------------------------------------------------------
# Model Loading & Single-Stage Runner
# ---------------------------------------------------------------------------


def _load_shared_calibrator(cal_path: Path | None, device: str) -> tuple[Any, bool]:
    from iadu.fixpoint.cgf import MonotoneFieldCalibrator

    cal = MonotoneFieldCalibrator(in_channels=2, hidden=32).to(device)
    loaded = False
    if cal_path is not None and cal_path.is_file():
        state = torch.load(cal_path, map_location=device, weights_only=False)
        if isinstance(state, dict) and "calibrator" in state and state["calibrator"] is not None:
            cal.load_state_dict(state["calibrator"])
            loaded = True
        else:
            cal.load_state_dict(state)
            loaded = True
    cal.eval()
    return cal, loaded


def _build_merged_adapter(
    model_dir: Path,
    sensenova_repo: Path,
    peft_adapter: Path,
    device: str,
    dtype: torch.dtype,
) -> tuple[Any, dict[str, Any]]:
    from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter, patch_und_sdpa_attention

    adapter = SenseNovaFixpointAdapter(
        model_dir=model_dir,
        sensenova_repo=sensenova_repo,
        device=device,
        dtype=dtype,
    )
    _, load_meta = load_peft_or_s1_checkpoint(
        adapter,
        ckpt_dir=None,
        device=device,
        peft_adapter=peft_adapter,
        merge_peft=True,
        allow_untrained_base=False,
    )
    if hasattr(adapter, "model") and adapter.model is not None:
        patch_und_sdpa_attention(adapter.model)
    return adapter, load_meta


def _run_stage_on_assigned_categories(
    *,
    stage_name: str,
    adapter: Any,
    calibrator: Any,
    ruler: Any,
    assigned_tasks: Sequence[tuple[str, str, list[Any], list[Any]]],
    store: ZipImageStore,
    k_shot: int,
    seed: int,
    eval_size: int,
    ode_steps: int,
    cfg_scale: float,
    unclamped: bool,
    feather_px: int,
    part2_per_cat: int,
    run_part1: bool,
    run_part2: bool,
    device: str,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Run one loaded merged model (s300 OR Champion) across all assigned Part 1 & Part 2 tasks."""
    from iadu.fixpoint.radio_comparator import SenseNovaNativeRuler

    native_ruler = SenseNovaNativeRuler(
        adapter,
        feature_source="hybrid_shallow",
        pos_gamma=0.0,
        device=device,
        dtype=dtype,
    )
    scorer = FixpointCoupledScorer(
        adapter=adapter,
        calibrator=calibrator,
        ruler=ruler,
        prompt_norm=DEFAULT_PROMPT_NORM,
        eval_size=eval_size,
        same_weight_keep=True,
        fewshot_und_fusion=True,
        w_und_fusion=DEFAULT_W_UND_FUSION,
        native_ruler=native_ruler,
        native_ruler_size=768,
    )

    p1_out: dict[str, dict[str, Any]] = {}
    p2_synth_out: dict[str, list[dict[str, Any]]] = {}
    p2_repair_out: dict[str, list[dict[str, Any]]] = {}

    for ds_name, cat, train_normals, test_samples in assigned_tasks:
        key = f"{ds_name}::{cat}"
        ref_samples = sample_nested_references(
            train_normals,
            dataset=ds_name,
            category=cat,
            seed=seed,
            k_shot=k_shot,
        )
        ref_pils = [store.read_pil(s.zip_path, s.image_member, "RGB", cache=True) for s in ref_samples]
        cat_state = scorer.prepare_category(ref_pils)

        # ---- Part 1: Native CGF + DINOv2-L + `_und` ref log-odds ----
        if run_part1:
            t0 = time.time()
            n_q = len(test_samples)
            labels = np.array([int(s.label) for s in test_samples], dtype=np.int64)
            masks_list: list[np.ndarray] = []
            maps_by_var: dict[str, list[np.ndarray]] = {
                "raw_cgf": [],
                "cal_cgf": [],
                "native_v2_hybrid768_plus_cgf": [],
                "fixpoint_global_fuse": [],
                "fixpoint_coupled": [],
            }
            s_und_refs: list[float] = []

            for q_idx, s in enumerate(test_samples):
                q_pil = store.read_pil(s.zip_path, s.image_member, "RGB", cache=False)
                m_bin, _ = store.read_mask_and_width(s.zip_path, s.mask_members, eval_size)
                masks_list.append(m_bin)
                res_maps = scorer.score_query(q_pil, ref_pils, cat_state, query_idx=q_idx, seed=seed)
                for vn in maps_by_var:
                    maps_by_var[vn].append(np.asarray(res_maps[vn], dtype=np.float32))
                s_und_refs.append(float(scorer.last_query_aux.get("s_und_ref", 0.0)))

            masks_arr = np.stack(masks_list, axis=0)
            raw_arr = np.stack(maps_by_var["raw_cgf"], axis=0)
            cal_arr = np.stack(maps_by_var["cal_cgf"], axis=0)
            nat_arr = np.stack(maps_by_var["native_v2_hybrid768_plus_cgf"], axis=0)
            gf_arr = np.stack(maps_by_var["fixpoint_global_fuse"], axis=0)
            fc_arr = np.stack(maps_by_var["fixpoint_coupled"], axis=0)
            s_und_arr = np.asarray(s_und_refs, dtype=np.float32)

            v_metrics: dict[str, dict[str, float]] = {
                "native_raw_cgf": compute_category_metrics_dual(labels, masks_arr, raw_arr),
                "cal_cgf": compute_category_metrics_dual(labels, masks_arr, cal_arr),
                "native_v2_hybrid768_plus_cgf": compute_category_metrics_dual(labels, masks_arr, nat_arr),
                "fixpoint_global_fuse": compute_category_metrics_dual(labels, masks_arr, gf_arr),
                "fixpoint_coupled": compute_category_metrics_dual(labels, masks_arr, fc_arr),
            }
            und_arms, _, _, _ = _compute_fewshot_und_fusion_arms(
                labels,
                masks_arr,
                nat_arr,
                fc_arr,
                s_und_arr,
                w_und_fusion=DEFAULT_W_UND_FUSION,
            )
            v_metrics["native_v3_pure_joint"] = und_arms["native_v3_pure_joint"]
            v_metrics["fixpoint_v3_joint"] = und_arms["fixpoint_v3_joint"]

            p1_out[key] = {
                "dataset": ds_name,
                "category": cat,
                "n_queries": n_q,
                "metrics": v_metrics,
                # Keep compact float16 maps in RAM for paired per-image drift against other stage
                "raw_cgf_f16": raw_arr.astype(np.float16),
                "cal_cgf_f16": cal_arr.astype(np.float16),
                "raw_img_scores": np.asarray(topk_image_score(raw_arr, frac=0.005), dtype=np.float32),
                "cal_img_scores": np.asarray(topk_image_score(cal_arr, frac=0.005), dtype=np.float32),
                "s_und_ref": s_und_arr,
                "elapsed_s": round(time.time() - t0, 2),
            }
            print(
                f"[{stage_name} P1] {key} (n={n_q}, {p1_out[key]['elapsed_s']:.1f}s) | "
                f"raw_cgf I={v_metrics['native_raw_cgf']['image_auroc']:.4f} P={v_metrics['native_raw_cgf']['pixel_auroc']:.4f} | "
                f"v3_pure I={v_metrics['native_v3_pure_joint']['image_auroc']:.4f} | "
                f"gfuse I={v_metrics['fixpoint_global_fuse']['image_auroc']:.4f}",
                flush=True,
            )

        # ---- Part 2: MVTec U-13 20-step Synthesis (5/cat) + Repair (5/cat) ----
        if run_part2 and ds_name == "mvtec_ad" and cat in MVTEC_U13_CATEGORIES:
            t2 = time.time()
            main_bank = cat_state["main"] if isinstance(cat_state, dict) else cat_state
            test_normals = sorted([s for s in test_samples if int(s.label) == 0], key=lambda s: s.image_member)
            test_anoms = sorted(
                [s for s in test_samples if int(s.label) == 1 and bool(s.mask_members)],
                key=lambda s: s.image_member,
            )
            ref_members = {s.image_member for s in ref_samples}
            fallback_normals = [s for s in train_normals if s.image_member not in ref_members]
            normal_pool = test_normals if len(test_normals) >= part2_per_cat else (test_normals + fallback_normals)
            chosen_normals = _select_evenly_spaced(normal_pool, part2_per_cat)
            chosen_anoms = _select_evenly_spaced(test_anoms, part2_per_cat)

            cat_seed_base = 7000 + MVTEC_U13_CATEGORIES.index(cat) * 100
            synth_rows: list[dict[str, Any]] = []
            for idx, (n_s, a_s) in enumerate(zip(chosen_normals, chosen_anoms)):
                n_pil = store.read_pil(n_s.zip_path, n_s.image_member, "RGB", cache=False)
                m_bin, _ = store.read_mask_and_width(a_s.zip_path, a_s.mask_members, 512)
                defect_label = (a_s.defect.replace("_", " ").strip() if getattr(a_s, "defect", None) and a_s.defect != "good" else _extract_defect_label_from_member(a_s.image_member))
                prompt = DEFAULT_INJECT_PROMPT_TPL.format(defect_desc=defect_label, category=cat.replace("_", " "))
                sample_seed = cat_seed_base + idx
                gen_pil = adapter.sample_inject_pil(
                    normal_img=n_pil,
                    mask_np=m_bin.astype(np.float32),
                    prompt=prompt,
                    num_steps=ode_steps,
                    cfg_scale=cfg_scale,
                    target_pixels=512 * 512,
                    seed=sample_seed,
                    unclamped=unclamped,
                    feather_px=feather_px,
                    same_weight_keep=True,
                )
                g1 = evaluate_g1_mask_fidelity(
                    [n_pil],
                    [gen_pil],
                    [m_bin.astype(np.float32)],
                    ruler=ruler,
                    ref_bank=main_bank,
                    ruler_size=518,
                    eval_size=256,
                )
                synth_rows.append(
                    {
                        "sample_id": f"{cat}::synth_{idx:02d}",
                        "category": cat,
                        "normal_member": n_s.image_member,
                        "mask_source_member": a_s.image_member,
                        "defect_label": defect_label,
                        "seed": sample_seed,
                        "quality": {
                            "outside_psnr_db": g1["outside_psnr_db"],
                            "inside_visual_l1": round(float(g1["inside_visual_l1"]), 6),
                            "dino_defect_jump": round(float(g1["dino_defect_jump"]), 6),
                            "dino_outside_drift": round(float(g1["dino_outside_drift"]), 6),
                        },
                        "out_pil": gen_pil,
                        "mask_bin_512": m_bin.astype(bool),
                    }
                )
            p2_synth_out[cat] = synth_rows

            repair_rows: list[dict[str, Any]] = []
            for idx, a_s in enumerate(chosen_anoms):
                q_pil = store.read_pil(a_s.zip_path, a_s.image_member, "RGB", cache=False)
                m_bin, _ = store.read_mask_and_width(a_s.zip_path, a_s.mask_members, 512)
                supp = torch.from_numpy(m_bin.astype(np.float32))[None, None].to(device)
                sample_seed = cat_seed_base + 50 + idx
                rep_pil = adapter.sample_zero_drift_pil(
                    query_img=q_pil,
                    ref_imgs=ref_pils,
                    support_mask=supp,
                    prompt=DEFAULT_PROMPT_NORM,
                    num_steps=ode_steps,
                    cfg_scale=cfg_scale,
                    target_pixels=512 * 512,
                    seed=sample_seed,
                    unclamped=unclamped,
                    feather_px=feather_px,
                    same_weight_keep=True,
                )
                rq = evaluate_repair_quality(
                    q_pil,
                    rep_pil,
                    m_bin,
                    ruler=ruler,
                    ref_bank=main_bank,
                    ruler_size=518,
                    eval_size=256,
                )
                repair_rows.append(
                    {
                        "sample_id": f"{cat}::repair_{idx:02d}",
                        "category": cat,
                        "query_member": a_s.image_member,
                        "defect_label": _extract_defect_label_from_member(a_s.image_member),
                        "seed": sample_seed,
                        "quality": rq,
                        "out_pil": rep_pil,
                        "mask_bin_512": m_bin.astype(bool),
                    }
                )
            p2_repair_out[cat] = repair_rows
            print(
                f"[{stage_name} P2] mvtec_u13::{cat} (5 synth + 5 repair, {time.time() - t2:.1f}s) | "
                f"synth OutPSNR={np.mean([r['quality']['outside_psnr_db'] for r in synth_rows]):.2f}dB "
                f"jump={np.mean([r['quality']['dino_defect_jump'] for r in synth_rows]):+.4f} | "
                f"rep OutPSNR={np.mean([r['quality']['outside_psnr_db'] for r in repair_rows]):.2f}dB "
                f"supp={np.mean([r['quality']['dino_target_suppression_pct'] for r in repair_rows]):+.1f}%",
                flush=True,
            )

    return {
        "part1": p1_out,
        "part2_synth": p2_synth_out,
        "part2_repair": p2_repair_out,
    }


def _pair_stage_outputs(
    s1_res: Mapping[str, Any],
    s2_res: Mapping[str, Any],
) -> dict[str, Any]:
    """Combine Stage 1 and Stage 2 in-memory outputs into compact serializable paired shard payload."""
    p1_paired: dict[str, Any] = {}
    for key, r1 in s1_res["part1"].items():
        r2 = s2_res["part1"][key]
        raw1 = r1["raw_cgf_f16"].astype(np.float32)
        raw2 = r2["raw_cgf_f16"].astype(np.float32)
        cal1 = r1["cal_cgf_f16"].astype(np.float32)
        cal2 = r2["cal_cgf_f16"].astype(np.float32)

        raw_l1s, raw_maxs, raw_coss = [], [], []
        cal_l1s, cal_coss = [], []
        for i in range(raw1.shape[0]):
            dr = compute_map_pair_drift(raw1[i], raw2[i])
            raw_l1s.append(dr["map_l1"])
            raw_maxs.append(dr["map_max_abs"])
            raw_coss.append(dr["map_cosine_sim"])
            dc = compute_map_pair_drift(cal1[i], cal2[i])
            cal_l1s.append(dc["map_l1"])
            cal_coss.append(dc["map_cosine_sim"])

        raw_s1 = r1["raw_img_scores"].tolist()
        raw_s2 = r2["raw_img_scores"].tolist()
        cal_s1 = r1["cal_img_scores"].tolist()
        cal_s2 = r2["cal_img_scores"].tolist()
        und_l1 = float(np.mean(np.abs(r2["s_und_ref"] - r1["s_und_ref"])))

        deltas: dict[str, dict[str, float]] = {}
        for vn in PART1_VARIANTS:
            m1 = r1["metrics"][vn]
            m2 = r2["metrics"][vn]
            deltas[vn] = {mk: round(float(m2[mk]) - float(m1[mk]), 6) for mk in PART1_METRICS if mk in m1 and mk in m2}

        p1_paired[key] = {
            "dataset": r1["dataset"],
            "category": r1["category"],
            "n_queries": int(r1["n_queries"]),
            "s1_metrics": {vn: {mk: round(float(r1["metrics"][vn][mk]), 6) for mk in PART1_METRICS if mk in r1["metrics"][vn]} for vn in PART1_VARIANTS},
            "s2_metrics": {vn: {mk: round(float(r2["metrics"][vn][mk]), 6) for mk in PART1_METRICS if mk in r2["metrics"][vn]} for vn in PART1_VARIANTS},
            "delta_metrics": deltas,
            "raw_cgf_drift": {
                "mean_map_l1": round(float(np.mean(raw_l1s)), 6),
                "p95_map_l1": round(float(np.percentile(raw_l1s, 95)), 6),
                "max_map_abs": round(float(np.max(raw_maxs)), 6),
                "mean_map_cosine_sim": round(float(np.mean(raw_coss)), 6),
                "min_map_cosine_sim": round(float(np.min(raw_coss)), 6),
                "img_score_spearman": round(safe_spearman(raw_s1, raw_s2), 6),
            },
            "cal_cgf_drift": {
                "mean_map_l1": round(float(np.mean(cal_l1s)), 6),
                "mean_map_cosine_sim": round(float(np.mean(cal_coss)), 6),
                "img_score_spearman": round(safe_spearman(cal_s1, cal_s2), 6),
            },
            "und_ref_logodds_mean_abs_diff": round(und_l1, 6),
            # Per-query arrays for exact global aggregation across shards
            "per_query_raw_l1": [round(float(x), 6) for x in raw_l1s],
            "per_query_raw_cos": [round(float(x), 6) for x in raw_coss],
            "per_query_raw_score_s1": [round(float(x), 6) for x in raw_s1],
            "per_query_raw_score_s2": [round(float(x), 6) for x in raw_s2],
            "per_query_cal_l1": [round(float(x), 6) for x in cal_l1s],
            "per_query_cal_cos": [round(float(x), 6) for x in cal_coss],
            "per_query_cal_score_s1": [round(float(x), 6) for x in cal_s1],
            "per_query_cal_score_s2": [round(float(x), 6) for x in cal_s2],
        }

    p2_synth_paired: list[dict[str, Any]] = []
    for cat, rows1 in s1_res["part2_synth"].items():
        rows2 = s2_res["part2_synth"][cat]
        for a, b in zip(rows1, rows2):
            cd = compute_cross_stage_image_drift(a["out_pil"], b["out_pil"], a["mask_bin_512"], eval_size=512)
            p2_synth_paired.append(
                {
                    "sample_id": a["sample_id"],
                    "category": cat,
                    "normal_member": a["normal_member"],
                    "mask_source_member": a["mask_source_member"],
                    "defect_label": a["defect_label"],
                    "seed": a["seed"],
                    "cross_stage_drift": cd,
                    "s1_quality": a["quality"],
                    "s2_quality": b["quality"],
                    "delta_quality": {
                        k: round(float(b["quality"][k]) - float(a["quality"][k]), 6)
                        for k in a["quality"]
                        if math.isfinite(float(a["quality"][k])) and math.isfinite(float(b["quality"][k]))
                    },
                }
            )

    p2_repair_paired: list[dict[str, Any]] = []
    for cat, rows1 in s1_res["part2_repair"].items():
        rows2 = s2_res["part2_repair"][cat]
        for a, b in zip(rows1, rows2):
            cd = compute_cross_stage_image_drift(a["out_pil"], b["out_pil"], a["mask_bin_512"], eval_size=512)
            p2_repair_paired.append(
                {
                    "sample_id": a["sample_id"],
                    "category": cat,
                    "query_member": a["query_member"],
                    "defect_label": a["defect_label"],
                    "seed": a["seed"],
                    "cross_stage_drift": cd,
                    "s1_quality": a["quality"],
                    "s2_quality": b["quality"],
                    "delta_quality": {
                        k: round(float(b["quality"][k]) - float(a["quality"][k]), 6)
                        for k in a["quality"]
                        if math.isfinite(float(a["quality"][k])) and math.isfinite(float(b["quality"][k]))
                    },
                }
            )

    return {
        "part1_categories": p1_paired,
        "part2_synthesis_samples": p2_synth_paired,
        "part2_repair_samples": p2_repair_paired,
    }


# ---------------------------------------------------------------------------
# Shard Merger & Completeness Verifier (Unit-Tested)
# ---------------------------------------------------------------------------


def merge_functional_non_interference_shards(
    shard_payloads: Sequence[Mapping[str, Any]],
    *,
    expected_datasets: Sequence[str] = ("mvtec_ad", "visa"),
    expected_cat_counts: Mapping[str, int] | None = None,
    expected_u13_samples_per_cat: int | None = 5,
    require_complete: bool = True,
) -> dict[str, Any]:
    """Losslessly merge per-shard paired outputs and compute dataset macros & exact Δ(Champ - s300)."""
    if not shard_payloads:
        raise ValueError("No shard payloads provided")

    meta0 = shard_payloads[0].get("meta", {})
    all_p1: dict[str, dict[str, Any]] = {}
    all_synth: list[dict[str, Any]] = []
    all_repair: list[dict[str, Any]] = []

    for sp in shard_payloads:
        for k, v in sp.get("part1_categories", {}).items():
            if k in all_p1:
                raise ValueError(f"Duplicate Part 1 category across shards: {k}")
            all_p1[k] = dict(v)
        all_synth.extend(sp.get("part2_synthesis_samples", []))
        all_repair.extend(sp.get("part2_repair_samples", []))

    # Completeness checks
    by_ds: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for k, rec in all_p1.items():
        by_ds[str(rec["dataset"])][str(rec["category"])] = rec

    if require_complete and expected_cat_counts:
        for ds, exp_n in expected_cat_counts.items():
            got_n = len(by_ds.get(ds, {}))
            if got_n != exp_n:
                raise ValueError(f"Incomplete Part 1 dataset {ds}: expected {exp_n} categories, got {got_n}")
    if require_complete and expected_u13_samples_per_cat is not None and expected_u13_samples_per_cat > 0:
        exp_total = len(MVTEC_U13_CATEGORIES) * int(expected_u13_samples_per_cat)
        if len(all_synth) != exp_total:
            raise ValueError(f"Incomplete Part 2 synthesis: expected {exp_total}, got {len(all_synth)}")
        if len(all_repair) != exp_total:
            raise ValueError(f"Incomplete Part 2 repair: expected {exp_total}, got {len(all_repair)}")

    # Aggregate Part 1 by dataset
    part1_summary: dict[str, Any] = {}
    all_global_raw_l1, all_global_raw_cos, all_global_raw_s1, all_global_raw_s2 = [], [], [], []
    all_global_cal_l1, all_global_cal_cos, all_global_cal_s1, all_global_cal_s2 = [], [], [], []
    all_cat_spearman_raw: list[float] = []
    all_cat_spearman_cal: list[float] = []

    for ds in expected_datasets:
        cats_map = by_ds.get(ds, {})
        if not cats_map:
            continue
        n_queries = sum(int(r["n_queries"]) for r in cats_map.values())
        ds_variants: dict[str, Any] = {}
        for vn in PART1_VARIANTS:
            s1_per_cat = {c: r["s1_metrics"][vn] for c, r in cats_map.items()}
            s2_per_cat = {c: r["s2_metrics"][vn] for c, r in cats_map.items()}
            s1_mac = _macro_average(s1_per_cat)
            s2_mac = _macro_average(s2_per_cat)
            delta_mac = {mk: round(float(s2_mac[mk]) - float(s1_mac[mk]), 6) for mk in PART1_METRICS if mk in s1_mac}
            ds_variants[vn] = {
                "stage1_s300": {mk: round(float(s1_mac[mk]), 6) for mk in PART1_METRICS if mk in s1_mac},
                "stage2_champion": {mk: round(float(s2_mac[mk]), 6) for mk in PART1_METRICS if mk in s2_mac},
                "delta_champ_minus_s300": delta_mac,
            }

        ds_raw_l1 = [x for r in cats_map.values() for x in r["per_query_raw_l1"]]
        ds_raw_cos = [x for r in cats_map.values() for x in r["per_query_raw_cos"]]
        ds_raw_s1 = [x for r in cats_map.values() for x in r["per_query_raw_score_s1"]]
        ds_raw_s2 = [x for r in cats_map.values() for x in r["per_query_raw_score_s2"]]
        ds_cal_l1 = [x for r in cats_map.values() for x in r["per_query_cal_l1"]]
        ds_cal_cos = [x for r in cats_map.values() for x in r["per_query_cal_cos"]]
        ds_cal_s1 = [x for r in cats_map.values() for x in r["per_query_cal_score_s1"]]
        ds_cal_s2 = [x for r in cats_map.values() for x in r["per_query_cal_score_s2"]]
        ds_cat_sp_raw = [float(r["raw_cgf_drift"]["img_score_spearman"]) for r in cats_map.values() if math.isfinite(float(r["raw_cgf_drift"]["img_score_spearman"]))]
        ds_cat_sp_cal = [float(r["cal_cgf_drift"]["img_score_spearman"]) for r in cats_map.values() if math.isfinite(float(r["cal_cgf_drift"]["img_score_spearman"]))]

        all_global_raw_l1.extend(ds_raw_l1)
        all_global_raw_cos.extend(ds_raw_cos)
        all_global_raw_s1.extend(ds_raw_s1)
        all_global_raw_s2.extend(ds_raw_s2)
        all_global_cal_l1.extend(ds_cal_l1)
        all_global_cal_cos.extend(ds_cal_cos)
        all_global_cal_s1.extend(ds_cal_s1)
        all_global_cal_s2.extend(ds_cal_s2)
        all_cat_spearman_raw.extend(ds_cat_sp_raw)
        all_cat_spearman_cal.extend(ds_cat_sp_cal)

        per_cat_compact = {}
        for c in sorted(cats_map):
            r = cats_map[c]
            per_cat_compact[c] = {
                "n_queries": r["n_queries"],
                "s1_metrics": r["s1_metrics"],
                "s2_metrics": r["s2_metrics"],
                "delta_metrics": r["delta_metrics"],
                "raw_cgf_drift": r["raw_cgf_drift"],
                "cal_cgf_drift": r["cal_cgf_drift"],
                "und_ref_logodds_mean_abs_diff": r["und_ref_logodds_mean_abs_diff"],
            }

        part1_summary[ds] = {
            "num_categories": len(cats_map),
            "num_queries": n_queries,
            "variants_macro": ds_variants,
            "raw_cgf_numerical_drift": {
                "mean_map_l1": round(float(np.mean(ds_raw_l1)), 6),
                "p50_map_l1": round(float(np.percentile(ds_raw_l1, 50)), 6),
                "p95_map_l1": round(float(np.percentile(ds_raw_l1, 95)), 6),
                "mean_map_cosine_sim": round(float(np.mean(ds_raw_cos)), 6),
                "min_map_cosine_sim": round(float(np.min(ds_raw_cos)), 6),
                "mean_img_score_spearman": round(float(np.mean(ds_cat_sp_raw)), 6) if ds_cat_sp_raw else float("nan"),
                "global_img_score_spearman": round(safe_spearman(ds_raw_s1, ds_raw_s2), 6),
            },
            "cal_cgf_numerical_drift": {
                "mean_map_l1": round(float(np.mean(ds_cal_l1)), 6),
                "mean_map_cosine_sim": round(float(np.mean(ds_cal_cos)), 6),
                "mean_img_score_spearman": round(float(np.mean(ds_cat_sp_cal)), 6) if ds_cat_sp_cal else float("nan"),
                "global_img_score_spearman": round(safe_spearman(ds_cal_s1, ds_cal_s2), 6),
            },
            "mean_und_ref_logodds_abs_diff": round(
                float(np.mean([r["und_ref_logodds_mean_abs_diff"] for r in cats_map.values()])), 6
            ),
            "per_category": per_cat_compact,
        }

    part1_overall_drift = {}
    if all_global_raw_l1:
        part1_overall_drift = {
            "total_queries": len(all_global_raw_l1),
            "raw_cgf": {
                "mean_map_l1": round(float(np.mean(all_global_raw_l1)), 6),
                "p50_map_l1": round(float(np.percentile(all_global_raw_l1, 50)), 6),
                "p95_map_l1": round(float(np.percentile(all_global_raw_l1, 95)), 6),
                "mean_map_cosine_sim": round(float(np.mean(all_global_raw_cos)), 6),
                "mean_img_score_spearman": round(float(np.mean(all_cat_spearman_raw)), 6) if all_cat_spearman_raw else float("nan"),
                "global_img_score_spearman": round(safe_spearman(all_global_raw_s1, all_global_raw_s2), 6),
            },
            "cal_cgf": {
                "mean_map_l1": round(float(np.mean(all_global_cal_l1)), 6),
                "mean_map_cosine_sim": round(float(np.mean(all_global_cal_cos)), 6),
                "mean_img_score_spearman": round(float(np.mean(all_cat_spearman_cal)), 6) if all_cat_spearman_cal else float("nan"),
                "global_img_score_spearman": round(safe_spearman(all_global_cal_s1, all_global_cal_s2), 6),
            },
        }

    # Aggregate Part 2 Synthesis & Repair
    def _agg_part2(rows: Sequence[Mapping[str, Any]], quality_keys: Sequence[str]) -> dict[str, Any]:
        if not rows:
            return {"n": 0}
        rows_sorted = sorted(rows, key=lambda r: str(r["sample_id"]))
        drift_keys = (
            "cross_stage_psnr_db",
            "cross_stage_l1",
            "cross_stage_outside_psnr_db",
            "cross_stage_outside_l1",
            "cross_stage_inside_l1",
        )
        cross_drift: dict[str, Any] = {}
        for dk in drift_keys:
            vals = [float(r["cross_stage_drift"][dk]) for r in rows_sorted if math.isfinite(float(r["cross_stage_drift"][dk]))]
            if vals:
                cross_drift[dk] = {
                    "mean": round(float(np.mean(vals)), 6),
                    "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
                    "p50": round(float(np.percentile(vals, 50)), 6),
                    "min": round(float(np.min(vals)), 6),
                    "max": round(float(np.max(vals)), 6),
                }
        paired_q = {
            qk: compute_paired_delta_summary(
                [r["s1_quality"][qk] for r in rows_sorted],
                [r["s2_quality"][qk] for r in rows_sorted],
            )
            for qk in quality_keys
        }
        per_cat: dict[str, Any] = {}
        by_cat: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for r in rows_sorted:
            by_cat[str(r["category"])].append(r)
        for c in sorted(by_cat):
            cr = by_cat[c]
            per_cat[c] = {
                "n": len(cr),
                "cross_stage_psnr_db_mean": round(float(np.mean([r["cross_stage_drift"]["cross_stage_psnr_db"] for r in cr])), 4),
                "cross_stage_l1_mean": round(float(np.mean([r["cross_stage_drift"]["cross_stage_l1"] for r in cr])), 6),
                "cross_stage_outside_psnr_db_mean": round(float(np.mean([r["cross_stage_drift"]["cross_stage_outside_psnr_db"] for r in cr])), 4),
                "paired_quality": {
                    qk: compute_paired_delta_summary(
                        [r["s1_quality"][qk] for r in cr],
                        [r["s2_quality"][qk] for r in cr],
                    )
                    for qk in quality_keys
                },
            }
        return {
            "n": len(rows_sorted),
            "num_categories": len(by_cat),
            "cross_stage_pixel_drift": cross_drift,
            "paired_quality_deltas": paired_q,
            "per_category": per_cat,
            "per_sample": rows_sorted,
        }

    part2_summary = {
        "synthesis_mvtec_u13": _agg_part2(
            all_synth,
            ("outside_psnr_db", "inside_visual_l1", "dino_defect_jump", "dino_outside_drift"),
        ),
        "repair_mvtec_u13": _agg_part2(
            all_repair,
            ("outside_psnr_db", "inside_visual_l1", "dino_target_suppression_abs", "dino_target_suppression_pct", "dino_outside_drift"),
        ),
    }

    return {
        "schema_version": "functional_non_interference_v1",
        "meta": meta0,
        "merged_shards": len(shard_payloads),
        "part1_cgf_detection": {
            "overall_numerical_drift": part1_overall_drift,
            "by_dataset": part1_summary,
        },
        "part2_ode_generation_repair": part2_summary,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Experiment C: Functional Non-Interference Audit (Stage 1 Arm B s300 vs Stage 2 UniFlow v3 Champion)."
    )
    p.add_argument("--allow-heldout-final", action="store_true", help="REQUIRED to run held-out MVTec-AD / VisA audit.")
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--sensenova-repo", type=Path, default=DEFAULT_SENSENOVA_REPO)
    p.add_argument("--dinov2-path", type=Path, default=DEFAULT_DINOV2_PATH)
    p.add_argument("--mmad-dir", type=Path, default=DEFAULT_MMAD_DIR)
    p.add_argument("--s1-adapter", type=Path, default=DEFAULT_S1_ADAPTER)
    p.add_argument("--s2-adapter", type=Path, default=DEFAULT_S2_ADAPTER)
    p.add_argument("--calibrator-ckpt", type=Path, default=DEFAULT_CALIBRATOR_CKPT)
    p.add_argument("--datasets", nargs="+", default=["mvtec_ad", "visa"])
    p.add_argument("--k-shot", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-size", type=int, default=256)
    p.add_argument("--ode-steps", type=int, default=20)
    p.add_argument("--cfg-scale", type=float, default=3.5)
    p.add_argument("--unclamped", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--feather-px", type=int, default=4)
    p.add_argument("--part2-per-cat", type=int, default=5)
    p.add_argument("--skip-part1", action="store_true")
    p.add_argument("--skip-part2", action="store_true")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--merge-shards", nargs="+", type=Path, default=None)
    p.add_argument("--detail-out", type=Path, default=None, help="Optional full per-sample detail JSON on --merge-shards.")
    return p


def run_shard(args: argparse.Namespace) -> int:
    assert_heldout_final_allowed(bool(args.allow_heldout_final))
    t_start = time.time()

    s1_sf = resolve_adapter_safetensors(args.s1_adapter)
    s2_sf = resolve_adapter_safetensors(args.s2_adapter)
    s1_sha = sha256_file(s1_sf)
    s2_sha = sha256_file(s2_sf)

    # Load all categories deterministically and balance shards by descending query count
    ds_zip_map = {
        "mvtec_ad": "MVTec-AD.zip",
        "visa": "VisA.zip",
        "mvtec_loco": "MVTec-LOCO.zip",
        "goodsad": "GoodsAD.zip",
    }
    all_tasks: list[tuple[str, str, list[Any], list[Any]]] = []
    for ds_name in args.datasets:
        zp = args.mmad_dir / ds_zip_map.get(ds_name, f"{ds_name}.zip")
        samples = load_heldout_zip(zp, ds_name)
        by_cat: dict[str, list[Any]] = defaultdict(list)
        for s in samples:
            by_cat[s.category].append(s)
        for cat in sorted(by_cat):
            cat_s = by_cat[cat]
            train_n = sorted([x for x in cat_s if x.split == "train" and int(x.label) == 0], key=lambda x: x.image_member)
            test_s = sorted([x for x in cat_s if x.split == "test"], key=lambda x: x.image_member)
            all_tasks.append((ds_name, cat, train_n, test_s))

    # Deterministic LPT-like ordering (largest categories first, tie-broken by ds/cat)
    all_tasks.sort(key=lambda t: (-len(t[3]), t[0], t[1]))
    assigned = [t for i, t in enumerate(all_tasks) if (i % args.num_shards) == args.shard_idx]
    print(
        f"[SHARD {args.shard_idx}/{args.num_shards}] assigned {len(assigned)}/{len(all_tasks)} categories: "
        f"{[(t[0], t[1], len(t[3])) for t in assigned]}",
        flush=True,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    calibrator, cal_loaded = _load_shared_calibrator(args.calibrator_ckpt, device)
    ruler = _build_ruler("dinov2", args.dinov2_path, adapter=None, device=device, dtype=dtype)

    with ZipImageStore(pil_cache_maxsize=64) as store:
        # Stage 1 (Arm B s300)
        adapter_s1, meta_s1 = _build_merged_adapter(args.model_dir, args.sensenova_repo, args.s1_adapter, device, dtype)
        s1_res = _run_stage_on_assigned_categories(
            stage_name="stage1_s300",
            adapter=adapter_s1,
            calibrator=calibrator,
            ruler=ruler,
            assigned_tasks=assigned,
            store=store,
            k_shot=args.k_shot,
            seed=args.seed,
            eval_size=args.eval_size,
            ode_steps=args.ode_steps,
            cfg_scale=args.cfg_scale,
            unclamped=bool(args.unclamped),
            feather_px=int(args.feather_px),
            part2_per_cat=int(args.part2_per_cat),
            run_part1=not args.skip_part1,
            run_part2=not args.skip_part2,
            device=device,
            dtype=dtype,
        )
        del adapter_s1
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Stage 2 (UniFlow v3 Champion)
        adapter_s2, meta_s2 = _build_merged_adapter(args.model_dir, args.sensenova_repo, args.s2_adapter, device, dtype)
        s2_res = _run_stage_on_assigned_categories(
            stage_name="stage2_champion",
            adapter=adapter_s2,
            calibrator=calibrator,
            ruler=ruler,
            assigned_tasks=assigned,
            store=store,
            k_shot=args.k_shot,
            seed=args.seed,
            eval_size=args.eval_size,
            ode_steps=args.ode_steps,
            cfg_scale=args.cfg_scale,
            unclamped=bool(args.unclamped),
            feather_px=int(args.feather_px),
            part2_per_cat=int(args.part2_per_cat),
            run_part1=not args.skip_part1,
            run_part2=not args.skip_part2,
            device=device,
            dtype=dtype,
        )
        del adapter_s2
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    paired = _pair_stage_outputs(s1_res, s2_res)
    payload = {
        "meta": {
            "s1_adapter": str(args.s1_adapter),
            "s1_adapter_sha256": s1_sha,
            "s1_load_meta": meta_s1,
            "s2_adapter": str(args.s2_adapter),
            "s2_adapter_sha256": s2_sha,
            "s2_load_meta": meta_s2,
            "calibrator_ckpt": str(args.calibrator_ckpt) if cal_loaded else None,
            "calibrator_loaded": cal_loaded,
            "mot_bridge_ckpt": None,
            "same_weight_keep": True,
            "merge_peft": True,
            "disable_thinking": True,
            "datasets": list(args.datasets),
            "k_shot": int(args.k_shot),
            "seed": int(args.seed),
            "eval_size": int(args.eval_size),
            "ode_steps": int(args.ode_steps),
            "cfg_scale": float(args.cfg_scale),
            "unclamped": bool(args.unclamped),
            "feather_px": int(args.feather_px),
            "part2_per_cat": int(args.part2_per_cat),
        },
        "shard_idx": int(args.shard_idx),
        "num_shards": int(args.num_shards),
        "elapsed_s": round(time.time() - t_start, 2),
        **paired,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SHARD {args.shard_idx}/{args.num_shards}] DONE in {payload['elapsed_s']:.1f}s -> {args.out}", flush=True)
    return 0


def run_merge(args: argparse.Namespace) -> int:
    shards = [json.loads(p.read_text(encoding="utf-8")) for p in args.merge_shards]
    exp_counts: dict[str, int] = {}
    if not args.skip_part1:
        for ds in args.datasets:
            if ds == "mvtec_ad":
                exp_counts[ds] = 15
            elif ds == "visa":
                exp_counts[ds] = 12
    merged = merge_functional_non_interference_shards(
        shards,
        expected_datasets=args.datasets,
        expected_cat_counts=exp_counts if exp_counts else None,
        expected_u13_samples_per_cat=None if args.skip_part2 else int(args.part2_per_cat),
        require_complete=True,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Optionally write full detail (including per-sample lists) to --detail-out, keep compact summary in --out
    if args.detail_out is not None:
        args.detail_out.parent.mkdir(parents=True, exist_ok=True)
        args.detail_out.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
        compact = json.loads(json.dumps(merged))
        compact["part2_ode_generation_repair"]["synthesis_mvtec_u13"].pop("per_sample", None)
        compact["part2_ode_generation_repair"]["repair_mvtec_u13"].pop("per_sample", None)
        args.out.write_text(json.dumps(compact, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        args.out.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== FUNCTIONAL NON-INTERFERENCE SUMMARY (Stage 1 s300 vs Stage 2 Champion) ===")
    print("S1 SHA256:", merged["meta"].get("s1_adapter_sha256"))
    print("S2 SHA256:", merged["meta"].get("s2_adapter_sha256"))
    for ds, dv in merged["part1_cgf_detection"]["by_dataset"].items():
        print(f"\n[Part 1 | {ds}] cats={dv['num_categories']} queries={dv['num_queries']}")
        for vn in ("native_raw_cgf", "cal_cgf", "native_v3_pure_joint", "fixpoint_global_fuse"):
            if vn in dv["variants_macro"]:
                vm = dv["variants_macro"][vn]
                s1m, s2m, dm = vm["stage1_s300"], vm["stage2_champion"], vm["delta_champ_minus_s300"]
                pro_k = "aupro30" if "aupro30" in s1m else "pro30"
                pro_str = (
                    f"PRO={s1m[pro_k]:.4f}->{s2m[pro_k]:.4f} ({dm[pro_k]:+.4f}) | "
                    if pro_k in s1m and pro_k in s2m
                    else ""
                )
                print(
                    f"  {vn:24s}: I={s1m['image_auroc']:.4f}->{s2m['image_auroc']:.4f} ({dm['image_auroc']:+.4f}) | "
                    f"P={s1m['pixel_auroc']:.4f}->{s2m['pixel_auroc']:.4f} ({dm['pixel_auroc']:+.4f}) | "
                    f"{pro_str}"
                    f"AP={s1m['pixel_ap']:.4f}->{s2m['pixel_ap']:.4f} ({dm['pixel_ap']:+.4f})"
                )
        rd = dv["raw_cgf_numerical_drift"]
        print(
            f"  raw_cgf map drift: L1={rd['mean_map_l1']:.6f} (p95={rd['p95_map_l1']:.6f}) | "
            f"cos={rd['mean_map_cosine_sim']:.6f} | spearman(cat/glob)={rd['mean_img_score_spearman']:.6f}/{rd['global_img_score_spearman']:.6f}"
        )

    p2 = merged["part2_ode_generation_repair"]
    for task_k in ("synthesis_mvtec_u13", "repair_mvtec_u13"):
        tv = p2[task_k]
        if tv.get("n", 0) > 0:
            cd = tv["cross_stage_pixel_drift"]
            print(
                f"\n[Part 2 | {task_k}] n={tv['n']} | "
                f"PSNR(s1,s2)={cd['cross_stage_psnr_db']['mean']:.2f}dB | "
                f"L1(s1,s2)={cd['cross_stage_l1']['mean']:.5f} | "
                f"OutPSNR(s1,s2)={cd['cross_stage_outside_psnr_db']['mean']:.2f}dB"
            )
            for qk, qv in tv["paired_quality_deltas"].items():
                print(f"  {qk:30s}: s1={qv['s1_mean']:.4f} -> s2={qv['s2_mean']:.4f} | delta={qv['delta_mean']:+.4f} ± {qv['delta_ci95_half']:.4f}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.merge_shards:
        return run_merge(args)
    return run_shard(args)


if __name__ == "__main__":
    raise SystemExit(main())
