#!/usr/bin/env python3
"""Unified 5-Seed Synthesis & G1/G2/G3 Evaluation Pipeline for VisA All-12 (11 Arms).

Clean, resumable, 8-GPU sharded pipeline on the exact locked `178a2eb` VisA All-12 split:
  - 12 categories: `candle, capsules, cashew, chewinggum, fryum, macaroni1, macaroni2,
    pcb1, pcb2, pcb3, pcb4, pipe_fryum`
  - 480 test IDs (`20` anom + `20` normal per category)
  - STRICTLY asserted `split_ids_sha256 = 773b6165029d656402c0aa1ede8adb17274dc5a8a5703165ba6efe2c2bbad307`
  - 32 synthetic defects/category = 384 images/arm, `feather_px=4`
  - 11 total arms:
      * External baselines (4 x 2 = 8 arms, each `{unclamped, feathered_px4}` via `soft_feather_composite`):
          - `anomagic`    -> `anomagic_unclamped`, `anomagic_feathered_px4`
          - `flux2`       -> `flux2_klein_unclamped`, `flux2_klein_feathered_px4`
          - `bagel`       -> `bagel_unclamped`, `bagel_feathered_px4`
          - `omnigen2`    -> `omnigen2_unclamped`, `omnigen2_feathered_px4`
      * UniFlow-IAD Champion (`0a2b20e3...f26aad`, `--merge-peft`, `same_weight_keep=True`, 3 arms):
          - `uniflow`     -> `uniflow_k1_unclamped`, `uniflow_k1_posthoc_feathered`, `uniflow_k1_in_ode`
  - G1 (`Out-PSNR`, `Jump` = `dino_defect_jump`, etc.), G2 (`FD-DINOv2`, `IC-Diversity`),
    and 5-seed G3 (`ResNet18-UNet`, `256px`, `30 epochs`, seeds `42,43,44,45,46`).

Modes:
  - `--mode check_paths`
      Offline static check of VisA.zip, model dirs, Champion SHA-256, and reference JSONs.
  - `--mode prep_shared`
      Materialize `synth_cache_visa/{manifest.json,shared/}` (384 normals + masks + prompts)
      and strictly assert `split_ids_sha256` + `total_test_ids == 480`.
  - `--mode gen_arm --arm <uniflow|anomagic|flux2|bagel|omnigen2> --shard-idx i --num-shards 8`
      Uniform image-level sharding (384 / 8 = 48 imgs/GPU), atomic PNG caching, resume-skip.
  - `--mode eval_g3_shard --shard-idx i --num-shards 8 --allow-heldout-final`
      Near-uniform `(category, arm)` sharding across 8 GPUs (132 units -> 16-17 units/GPU)
      with atomic per-unit JSON caching (`eval_units/<cat>__<arm>.json`).
  - `--mode merge`
      Aggregates all 12 categories x 11 arms -> `visa_all12_5seed_summary.json` with exact
      5-seed `mean ± std`, paired 12-category 4000-bootstrap 95% CIs + full-precision two-sided
      Wilcoxon p-values, and seed-42 parity checks against existing VisA All-12 references.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import glob
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from iadu.fixpoint.train_s2_ddp import DEFAULT_INJECT_PROMPT_TPL  # noqa: E402
from tools.eval_generation_suite import (  # noqa: E402
    DEFAULT_MMAD_DIR,
    _macro_average,
    _pil_to_01_tensor,
    assert_generation_target_allowed,
    compute_fd_dinov2,
    compute_ic_diversity,
    evaluate_g1_mask_fidelity,
    extract_multilayer_defect_features,
    generate_procedural_target_mask,
    generate_sensenova_inject,
    load_gen_peft_adapter,
    load_heldout_category_samples,
    train_and_eval_downstream_unet,
)
from tools.eval_p1_baselines_5seed import (  # noqa: E402
    DEFAULT_ANOMAGIC_BASE_SD_DIR,
    DEFAULT_ANOMAGIC_MODEL_DIR,
    DEFAULT_ANOMAGIC_SPACE_REPO,
    DEFAULT_BAGEL_MODEL_DIR,
    DEFAULT_BAGEL_REPO,
    DEFAULT_FLUX2_MODEL_DIR,
    DEFAULT_OMNIGEN2_MODEL_DIR,
    DEFAULT_OMNIGEN2_REPO,
    LocalAnomagicWrapper,
    LocalBagelWrapper,
    LocalFlux2KleinWrapper,
    LocalOmniGen2Wrapper,
)
from tools.eval_p1_symmetric_5seed import (  # noqa: E402
    DEFAULT_DINOV2_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_PEFT_ADAPTER,
    DEFAULT_RESNET_WEIGHTS,
    DEFAULT_SENSENOVA_REPO,
    EXPECTED_CHAMPION_SHA256,
    G3_METRICS,
    STAT_METRICS,
    UNIFLOW_ARMS,
    _mean_std_dict,
    atomic_save_png,
    atomic_write_json,
    compute_split_ids_sha256,
    count_split_test_ids,
    is_valid_png,
    load_heldout_member_ids,
    paired_bootstrap_wilcoxon,
    soft_feather_composite,
)
from tools.eval_self_diagnosis_repair_closed_loop import compute_adapter_sha256  # noqa: E402

# ---------------------------------------------------------------------------
# Locked VisA All-12 Benchmark Constants & Defaults
# ---------------------------------------------------------------------------

VISA_ALL12: tuple[str, ...] = (
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
)
EXPECTED_VISA_ALL12_TEST_IDS = 480
EXPECTED_VISA_ALL12_SPLIT_SHA256 = "773b6165029d656402c0aa1ede8adb17274dc5a8a5703165ba6efe2c2bbad307"

EXTERNAL_ARM_PAIRS: dict[str, tuple[str, str]] = {
    "anomagic": ("anomagic_unclamped", "anomagic_feathered_px4"),
    "flux2": ("flux2_klein_unclamped", "flux2_klein_feathered_px4"),
    "bagel": ("bagel_unclamped", "bagel_feathered_px4"),
    "omnigen2": ("omnigen2_unclamped", "omnigen2_feathered_px4"),
}

ALL_11_ARMS: tuple[str, ...] = (
    # Unclamped regime (5 arms)
    "uniflow_k1_unclamped",
    "anomagic_unclamped",
    "flux2_klein_unclamped",
    "bagel_unclamped",
    "omnigen2_unclamped",
    # Feathered / In-ODE regime (6 arms)
    "uniflow_k1_in_ode",
    "uniflow_k1_posthoc_feathered",
    "anomagic_feathered_px4",
    "flux2_klein_feathered_px4",
    "bagel_feathered_px4",
    "omnigen2_feathered_px4",
)

_DATA_ROOT = Path("data")
_RESULTS_ROOT = _DATA_ROOT / "work" / "final_paper_results"

DEFAULT_WORK_ROOT = (
    _RESULTS_ROOT / "uniflow_iad_v3_champion" / "rebuttal_hardening" / "p1_visa_5seed"
)

# Existing VisA All-12 single-seed reference JSONs (optional parity checks)
DEFAULT_REF_VISA_UNIFLOW_IN_ODE = (
    _RESULTS_ROOT / "uniflow_iad_v3_champion" / "pillar2_generation" / "visa_all12_feathered_px4_k1.json"
)
DEFAULT_REF_VISA_UNIFLOW_UNCLAMPED = (
    _RESULTS_ROOT / "uniflow_iad_v3_champion" / "pillar2_generation" / "visa_all12_unclamped_k1.json"
)
DEFAULT_REF_VISA_ANOMAGIC = (
    _RESULTS_ROOT / "external_baselines" / "anomagic_pillar2" / "visa_all12_anomagic_aligned178a2eb.json"
)
DEFAULT_REF_VISA_FLUX2 = (
    _RESULTS_ROOT / "pillar2_generation" / "flux2_klein_4b_gen_suite" / "visa_all12_flux2_klein_gen_suite.json"
)
DEFAULT_REF_VISA_BAGEL = (
    _RESULTS_ROOT / "pillar2_generation" / "bagel_7b_mot_gen_suite" / "visa_all12_bagel_gen_suite.json"
)
DEFAULT_REF_VISA_OMNIGEN2 = (
    _RESULTS_ROOT / "pillar2_generation" / "omnigen2_gen_suite" / "visa_all12_omnigen2_gen_suite.json"
)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _normalize_arm_family(arm: str) -> str:
    low = arm.strip().lower()
    if low == "flux2_klein":
        return "flux2"
    if low not in ("uniflow", "anomagic", "flux2", "bagel", "omnigen2"):
        raise ValueError(
            f"Unsupported --arm={arm!r}; expected one of uniflow, anomagic, flux2, bagel, omnigen2"
        )
    return low


def _load_and_verify_visa_manifest(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    cache_root = args.work_root / "synth_cache_visa"
    manifest_path = cache_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"VisA manifest not found: {manifest_path}. Run `--mode prep_shared` first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not args.categories:
        got_sha = manifest.get("split_ids_sha256")
        if got_sha != EXPECTED_VISA_ALL12_SPLIT_SHA256:
            raise AssertionError(
                f"VisA manifest split_ids_sha256 mismatch: got {got_sha}, "
                f"expected {EXPECTED_VISA_ALL12_SPLIT_SHA256}"
            )
        got_n = int(manifest.get("total_test_ids", -1))
        if got_n != EXPECTED_VISA_ALL12_TEST_IDS:
            raise AssertionError(
                f"VisA manifest total_test_ids mismatch: got {got_n}, "
                f"expected {EXPECTED_VISA_ALL12_TEST_IDS}"
            )
        got_cats = sorted(manifest.get("categories", []))
        if got_cats != sorted(VISA_ALL12):
            raise AssertionError(
                f"VisA manifest categories mismatch: got {got_cats}, expected {sorted(VISA_ALL12)}"
            )
    return cache_root, manifest


def _resolve_active_categories(args: argparse.Namespace, manifest: Mapping[str, Any]) -> list[str]:
    manifest_cats = sorted(manifest["categories"])
    if not args.categories:
        return manifest_cats
    req = sorted({c.strip() for c in args.categories.split(",") if c.strip()})
    unknown = [c for c in req if c not in manifest_cats]
    if unknown:
        raise ValueError(f"Unknown VisA categories not in manifest: {unknown}. Available: {manifest_cats}")
    return req


def _resolve_eval_arms(args: argparse.Namespace) -> list[str]:
    if not args.arms:
        return list(ALL_11_ARMS)
    req = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in req if a not in ALL_11_ARMS]
    if unknown:
        raise ValueError(f"Unknown arm(s): {unknown}. Valid: {list(ALL_11_ARMS)}")
    return req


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


# ---------------------------------------------------------------------------
# Mode 0: Offline Static Path Integrity Verification (`check_paths`)
# ---------------------------------------------------------------------------


def run_check_paths(args: argparse.Namespace) -> int:
    checks: list[tuple[str, Path, str]] = [
        ("mmad_visa_zip", args.mmad_dir / "VisA.zip", "file"),
        ("dinov2_dir", args.dinov2_path, "dir"),
        ("resnet18_weights", args.resnet_weights, "file"),
        ("sensenova_model_dir", args.model_dir, "dir"),
        ("sensenova_repo", args.sensenova_repo / "src", "dir"),
        ("uniflow_peft_adapter", args.peft_adapter / "adapter_config.json", "file"),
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

    if args.peft_adapter.is_dir():
        try:
            sha = compute_adapter_sha256(args.peft_adapter)
            ok_sha = sha == EXPECTED_CHAMPION_SHA256
            report["champion_sha256"] = {
                "got": sha,
                "expected": EXPECTED_CHAMPION_SHA256,
                "ok": ok_sha,
            }
            if not ok_sha:
                report["ok"] = False
                report["missing"].append(f"champion_sha256 mismatch: {sha}")
        except Exception as exc:
            report["ok"] = False
            report["missing"].append(f"champion_sha256 error: {exc}")

    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0 if report["ok"] else 1


# ---------------------------------------------------------------------------
# Mode 1: Materialize Deterministic VisA All-12 Shared Cache (`prep_shared`)
# ---------------------------------------------------------------------------


def run_prep_shared(args: argparse.Namespace) -> int:
    t0 = time.time()
    all_cats = sorted(
        [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else list(VISA_ALL12)
    )
    cache_root = args.work_root / "synth_cache_visa"
    shared_root = cache_root / "shared"
    shared_root.mkdir(parents=True, exist_ok=True)

    by_cat, zstore = load_heldout_category_samples(
        args.mmad_dir, "visa", allow_heldout_final=True, categories=all_cats
    )
    member_ids_by_cat = load_heldout_member_ids(args.mmad_dir, "visa", categories=all_cats)

    split_ids_pc: dict[str, dict[str, list[str]]] = {}
    flat_tasks: list[dict[str, Any]] = []
    global_idx = 0

    try:
        for cat in all_cats:
            items = by_cat[cat]
            m_ids = member_ids_by_cat[cat]
            assert len(items) == len(m_ids), f"ID length mismatch for {cat}: {len(items)} != {len(m_ids)}"
            paired = list(zip(items, m_ids))

            train_normals_p = [(s, mid) for s, mid in paired if s.split == "train" and s.label == 0]
            test_anoms_p = [(s, mid) for s, mid in paired if s.split == "test" and s.label == 1]
            test_normals_p = [(s, mid) for s, mid in paired if s.split == "test" and s.label == 0]

            # Exact 178a2eb split & procedural mask RNG (bit-exact with eval_generation_suite.py)
            rng = random.Random(f"gen-{cat}-{args.split_seed}")
            np_seed = int.from_bytes(
                hashlib.blake2b(f"gen-{cat}-{args.split_seed}".encode("utf-8"), digest_size=4).digest(),
                "little",
            )
            np_rng = np.random.default_rng(np_seed)

            anoms_shuffled = list(test_anoms_p)
            rng.shuffle(anoms_shuffled)
            if len(anoms_shuffled) >= 4:
                split_k = max(2, min(int(args.num_gen_per_cat), len(anoms_shuffled) // 2))
                eval_anoms_p = anoms_shuffled[split_k:]
            else:
                eval_anoms_p = anoms_shuffled
            if len(eval_anoms_p) > int(args.max_test_per_cat) // 2:
                eval_anoms_p = eval_anoms_p[: int(args.max_test_per_cat) // 2]
            eval_norms_p = rng.sample(
                test_normals_p,
                min(len(test_normals_p), max(len(eval_anoms_p), int(args.max_test_per_cat) // 2)),
            )

            split_ids_pc[cat] = {
                "eval_anom_ids": [mid for _, mid in eval_anoms_p],
                "eval_norm_ids": [mid for _, mid in eval_norms_p],
            }

            # Consume rng identically to eval_generation_suite.py:1348 for DINOv2 reference bank
            ref_pick_p = rng.sample(train_normals_p, min(len(train_normals_p), 4))
            ref_member_ids = [mid for _, mid in ref_pick_p]

            cat_dir = shared_root / cat
            cat_dir.mkdir(parents=True, exist_ok=True)
            n_gen = max(2, int(args.num_gen_per_cat))
            cat_items: list[dict[str, Any]] = []

            for gi in range(n_gen):
                n_s, n_mid = train_normals_p[gi % len(train_normals_p)]
                n_pil = n_s.image_loader().convert("RGB")
                m_bool, defect_desc = generate_procedural_target_mask(n_pil, np_rng)
                prompt = DEFAULT_INJECT_PROMPT_TPL.format(
                    defect_desc=defect_desc, category=cat.replace("_", " ")
                )
                ode_seed = int(args.split_seed) * 1000 + gi

                norm_path = cat_dir / f"normal_{gi:03d}.png"
                mask_path = cat_dir / f"mask_{gi:03d}.png"
                if not is_valid_png(norm_path):
                    atomic_save_png(n_pil, norm_path)
                if not is_valid_png(mask_path):
                    m_pil = Image.fromarray((m_bool.astype(np.uint8) * 255), mode="L")
                    atomic_save_png(m_pil, mask_path)

                rec = {
                    "global_idx": global_idx,
                    "category": cat,
                    "gi": gi,
                    "normal_member": n_mid,
                    "defect_desc": defect_desc,
                    "prompt": prompt,
                    "ode_seed": ode_seed,
                    "img_size_wh": [int(n_pil.width), int(n_pil.height)],
                    "mask_area_px": int(m_bool.sum()),
                    "normal_rel": f"shared/{cat}/normal_{gi:03d}.png",
                    "mask_rel": f"shared/{cat}/mask_{gi:03d}.png",
                }
                cat_items.append(rec)
                flat_tasks.append(rec)
                global_idx += 1

            atomic_write_json(
                cat_dir / "meta.json",
                {
                    "category": cat,
                    "dataset": "visa",
                    "split_fix_commit": "178a2eb",
                    "split_seed": int(args.split_seed),
                    "num_gen_per_cat": n_gen,
                    "max_test_per_cat": int(args.max_test_per_cat),
                    "feather_px": int(args.feather_px),
                    "eval_anom_ids": split_ids_pc[cat]["eval_anom_ids"],
                    "eval_norm_ids": split_ids_pc[cat]["eval_norm_ids"],
                    "ref_member_ids": ref_member_ids,
                    "items": cat_items,
                },
            )
    finally:
        zstore.close()

    total_test_ids = count_split_test_ids(split_ids_pc)
    split_sha = compute_split_ids_sha256(split_ids_pc)

    if all_cats == sorted(VISA_ALL12):
        if total_test_ids != EXPECTED_VISA_ALL12_TEST_IDS:
            raise AssertionError(
                f"Expected {EXPECTED_VISA_ALL12_TEST_IDS} VisA All-12 test IDs, got {total_test_ids}"
            )
        if split_sha != EXPECTED_VISA_ALL12_SPLIT_SHA256:
            raise AssertionError(
                f"Expected VisA All-12 split_ids_sha256={EXPECTED_VISA_ALL12_SPLIT_SHA256}, "
                f"got {split_sha}"
            )
        if args.ref_anomagic_json.is_file():
            ref_aa = json.loads(args.ref_anomagic_json.read_text(encoding="utf-8"))
            if ref_aa.get("split_ids_sha256") and ref_aa.get("split_ids_sha256") != split_sha:
                raise AssertionError(
                    f"VisA split SHA mismatch vs {args.ref_anomagic_json}: "
                    f"{split_sha} != {ref_aa.get('split_ids_sha256')}"
                )

    manifest = {
        "schema_version": "p1_visa_all12_5seed_manifest_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "visa",
        "subset": "visa_all12",
        "split_fix_commit": "178a2eb",
        "split_ids_sha256": split_sha,
        "total_test_ids": total_test_ids,
        "categories": all_cats,
        "num_categories": len(all_cats),
        "num_gen_per_cat": int(args.num_gen_per_cat),
        "max_test_per_cat": int(args.max_test_per_cat),
        "feather_px": int(args.feather_px),
        "split_seed": int(args.split_seed),
        "total_synth_tasks": len(flat_tasks),
        "split_ids_per_category": split_ids_pc,
        "tasks": flat_tasks,
    }
    manifest_path = cache_root / "manifest.json"
    atomic_write_json(manifest_path, manifest)

    print(
        json.dumps(
            {
                "mode": "prep_shared",
                "status": "OK",
                "manifest": str(manifest_path),
                "num_categories": len(all_cats),
                "total_test_ids": total_test_ids,
                "total_synth_tasks": len(flat_tasks),
                "split_ids_sha256": split_sha,
                "elapsed_s": round(time.time() - t0, 2),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Mode 2: 8-GPU Uniform Image-Level Sharded Arm Generation (`gen_arm`)
# ---------------------------------------------------------------------------


def _run_gen_uniflow_visa(
    args: argparse.Namespace,
    cache_root: Path,
    my_tasks: list[dict[str, Any]],
) -> int:
    t0 = time.time()
    shard_idx = int(args.shard_idx)
    num_shards = int(args.num_shards)

    champ_sha = compute_adapter_sha256(args.peft_adapter)
    if (not getattr(args, "allow_custom_adapter", False)) and champ_sha != EXPECTED_CHAMPION_SHA256:
        raise AssertionError(
            f"Champion adapter SHA-256 mismatch: got {champ_sha}, expected {EXPECTED_CHAMPION_SHA256}"
        )

    pending: list[dict[str, Any]] = []
    skipped = 0
    for t in my_tasks:
        cat = str(t["category"])
        gi = int(t["gi"])
        paths = [cache_root / arm / cat / f"gen_{gi:03d}.png" for arm in UNIFLOW_ARMS]
        if all(is_valid_png(p) for p in paths):
            skipped += 1
        else:
            pending.append(t)

    tag = f"visa gen_arm=uniflow s={shard_idx:02d}/{num_shards:02d}"
    print(
        f"[{tag}] assigned={len(my_tasks)} cached_skip={skipped} pending={len(pending)} "
        f"champ_sha={champ_sha[:12]}",
        flush=True,
    )

    gen_times_in_ode: list[float] = []
    gen_times_unclamped: list[float] = []
    peft_load_meta: dict[str, Any] | None = None

    if pending:
        need_ode = any(
            (not is_valid_png(cache_root / "uniflow_k1_in_ode" / str(t["category"]) / f"gen_{int(t['gi']):03d}.png"))
            or (not is_valid_png(cache_root / "uniflow_k1_unclamped" / str(t["category"]) / f"gen_{int(t['gi']):03d}.png"))
            for t in pending
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        adapter = None
        if need_ode:
            from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter

            t_load = time.time()
            adapter = SenseNovaFixpointAdapter(
                args.model_dir, args.sensenova_repo, device=device, dtype=dtype
            )
            peft_load_meta = load_gen_peft_adapter(
                adapter, peft_adapter=args.peft_adapter, merge_peft=True
            )
            assert peft_load_meta["merged_peft"] is True, f"Expected merged_peft=True, got {peft_load_meta}"
            peft_load_meta["adapter_sha256"] = champ_sha
            print(f"[{tag}] Loaded UniFlow Champion on {device} in {time.time() - t_load:.1f}s", flush=True)

        for k_i, t in enumerate(pending, start=1):
            cat = str(t["category"])
            gi = int(t["gi"])
            p_in_ode = cache_root / "uniflow_k1_in_ode" / cat / f"gen_{gi:03d}.png"
            p_uncl = cache_root / "uniflow_k1_unclamped" / cat / f"gen_{gi:03d}.png"
            p_post = cache_root / "uniflow_k1_posthoc_feathered" / cat / f"gen_{gi:03d}.png"

            n_pil = Image.open(cache_root / t["normal_rel"]).convert("RGB")
            m_bool = np.asarray(Image.open(cache_root / t["mask_rel"]).convert("L")) > 127
            prompt = str(t["prompt"])
            ode_seed = int(t["ode_seed"])

            if not is_valid_png(p_in_ode):
                assert adapter is not None
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                tg0 = time.perf_counter()
                in_ode_pil = generate_sensenova_inject(
                    adapter,
                    n_pil,
                    m_bool,
                    prompt,
                    num_steps=int(args.num_ode_steps),
                    cfg_scale=float(args.cfg_scale),
                    target_pixels=int(args.target_pixels),
                    seed=ode_seed,
                    disable_adapter=False,
                    unclamped=False,
                    feather_px=int(args.feather_px),
                    same_weight_keep=True,
                )
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                gen_times_in_ode.append(round(time.perf_counter() - tg0, 4))
                atomic_save_png(in_ode_pil, p_in_ode)

            if not (is_valid_png(p_uncl) and is_valid_png(p_post)):
                if is_valid_png(p_uncl):
                    uncl_pil = Image.open(p_uncl).convert("RGB")
                else:
                    assert adapter is not None
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    tg1 = time.perf_counter()
                    uncl_pil = generate_sensenova_inject(
                        adapter,
                        n_pil,
                        m_bool,
                        prompt,
                        num_steps=int(args.num_ode_steps),
                        cfg_scale=float(args.cfg_scale),
                        target_pixels=int(args.target_pixels),
                        seed=ode_seed,
                        disable_adapter=False,
                        unclamped=True,
                        feather_px=int(args.feather_px),
                        same_weight_keep=True,
                    )
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    gen_times_unclamped.append(round(time.perf_counter() - tg1, 4))
                    atomic_save_png(uncl_pil, p_uncl)

                if not is_valid_png(p_post):
                    posthoc_pil = soft_feather_composite(
                        n_pil, uncl_pil, m_bool, feather_px=int(args.feather_px)
                    )
                    atomic_save_png(posthoc_pil, p_post)

            if k_i % 4 == 0 or k_i == len(pending):
                print(
                    f"[{tag}] ({k_i}/{len(pending)}) last={cat}/gen_{gi:03d} "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    timing_path = cache_root / "timings" / f"uniflow_s{shard_idx:02d}_of_{num_shards:02d}.json"
    atomic_write_json(
        timing_path,
        {
            "mode": "gen_arm",
            "arm_family": "uniflow",
            "arms": list(UNIFLOW_ARMS),
            "shard_idx": shard_idx,
            "num_shards": num_shards,
            "champion_sha256": champ_sha,
            "peft_load_meta": peft_load_meta,
            "assigned": len(my_tasks),
            "cached_skipped": skipped,
            "generated_in_ode": len(gen_times_in_ode),
            "generated_unclamped": len(gen_times_unclamped),
            "gen_times_in_ode_s": gen_times_in_ode,
            "gen_times_unclamped_s": gen_times_unclamped,
            "elapsed_s": round(time.time() - t0, 2),
        },
    )
    print(f"[{tag}] COMPLETE in {time.time() - t0:.1f}s", flush=True)
    return 0


def _run_gen_external_visa(
    args: argparse.Namespace,
    cache_root: Path,
    arm_family: str,
    my_tasks: list[dict[str, Any]],
) -> int:
    t0 = time.time()
    shard_idx = int(args.shard_idx)
    num_shards = int(args.num_shards)
    arm_uncl, arm_feat = EXTERNAL_ARM_PAIRS[arm_family]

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

    tag = f"visa gen_arm={arm_family} s={shard_idx:02d}/{num_shards:02d}"
    print(
        f"[{tag}] assigned={len(my_tasks)} cached_skip={skipped} pending={len(pending)}",
        flush=True,
    )

    gen_times_s: list[float] = []
    if pending:
        need_model = any(
            not is_valid_png(cache_root / arm_uncl / str(t["category"]) / f"gen_{int(t['gi']):03d}.png")
            for t in pending
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        wrapper: Any = None
        if need_model:
            t_load = time.time()
            if arm_family == "anomagic":
                wrapper = LocalAnomagicWrapper(
                    args.anomagic_space_repo,
                    args.anomagic_model_dir,
                    args.anomagic_base_sd_dir,
                    device=device,
                    dtype=torch.float16 if device.startswith("cuda") else torch.float32,
                )
            elif arm_family == "flux2":
                wrapper = LocalFlux2KleinWrapper(
                    args.flux2_model_dir,
                    device=device,
                    dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
                    work_size=int(args.work_size),
                )
            elif arm_family == "bagel":
                wrapper = LocalBagelWrapper(
                    args.bagel_model_dir,
                    args.bagel_repo,
                    device=device,
                    dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
                    edit_res=int(args.work_size),
                )
            elif arm_family == "omnigen2":
                wrapper = LocalOmniGen2Wrapper(
                    args.omnigen2_model_dir,
                    args.omnigen2_repo,
                    device=device,
                    dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
                    edit_res=int(args.work_size),
                )
            else:
                raise ValueError(f"Unknown external arm_family: {arm_family}")
            print(f"[{tag}] Loaded {arm_family} on {device} in {time.time() - t_load:.1f}s", flush=True)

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
                assert wrapper is not None
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                tg0 = time.perf_counter()
                if arm_family == "anomagic":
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
                elif arm_family == "flux2":
                    raw_pil = wrapper.generate(
                        n_pil,
                        m_bool,
                        prompt,
                        num_steps=int(args.flux2_steps),
                        guidance_scale=float(args.flux2_guidance_scale),
                        seed=ode_seed,
                    )
                elif arm_family == "bagel":
                    raw_pil = wrapper.generate(
                        n_pil,
                        m_bool,
                        prompt,
                        num_timesteps=int(args.bagel_steps),
                        cfg_text_scale=float(args.bagel_cfg_text_scale),
                        cfg_img_scale=float(args.bagel_cfg_img_scale),
                        seed=ode_seed,
                    )
                elif arm_family == "omnigen2":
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
                    raise ValueError(arm_family)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                dt = time.perf_counter() - tg0
                gen_times_s.append(round(dt, 4))
                atomic_save_png(raw_pil, p_uncl)

            if not is_valid_png(p_feat):
                feat_pil = soft_feather_composite(
                    n_pil, raw_pil, m_bool, feather_px=int(args.feather_px)
                )
                atomic_save_png(feat_pil, p_feat)

            if k_i % 4 == 0 or k_i == len(pending):
                last_dt = gen_times_s[-1] if gen_times_s else 0.0
                print(
                    f"[{tag}] ({k_i}/{len(pending)}) {cat}/gen_{gi:03d} "
                    f"last={last_dt:.2f}s elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    timing_path = cache_root / "timings" / f"{arm_family}_s{shard_idx:02d}_of_{num_shards:02d}.json"
    atomic_write_json(
        timing_path,
        {
            "mode": "gen_arm",
            "arm_family": arm_family,
            "arms": [arm_uncl, arm_feat],
            "shard_idx": shard_idx,
            "num_shards": num_shards,
            "assigned": len(my_tasks),
            "cached_skipped": skipped,
            "generated": len(gen_times_s),
            "gen_times_s": gen_times_s,
            "elapsed_s": round(time.time() - t0, 2),
        },
    )
    print(f"[{tag}] COMPLETE in {time.time() - t0:.1f}s", flush=True)
    return 0


def run_gen_arm(args: argparse.Namespace) -> int:
    if not args.arm:
        raise ValueError("--arm is required when --mode gen_arm")
    arm_family = _normalize_arm_family(args.arm)
    cache_root, manifest = _load_and_verify_visa_manifest(args)
    active_cats = set(_resolve_active_categories(args, manifest))

    shard_idx = int(args.shard_idx)
    num_shards = int(args.num_shards)
    if num_shards < 1 or not (0 <= shard_idx < num_shards):
        raise ValueError(f"Invalid shard_idx={shard_idx} for num_shards={num_shards}")

    all_tasks = [t for t in manifest["tasks"] if t["category"] in active_cats]
    my_tasks = [t for t in all_tasks if int(t["global_idx"]) % num_shards == shard_idx]

    if arm_family == "uniflow":
        return _run_gen_uniflow_visa(args, cache_root, my_tasks)
    return _run_gen_external_visa(args, cache_root, arm_family, my_tasks)


# ---------------------------------------------------------------------------
# Mode 3: 8-GPU `(cat, arm)`-Sharded 5-Seed G1 / G2 / G3 Eval (`eval_g3_shard`)
# ---------------------------------------------------------------------------


def run_eval_g3_shard(args: argparse.Namespace) -> int:
    assert_generation_target_allowed("visa", args.allow_heldout_final, args.mmad_dir)
    t0 = time.time()

    cache_root, manifest = _load_and_verify_visa_manifest(args)
    eval_units_dir = args.work_root / "eval_units"
    eval_units_dir.mkdir(parents=True, exist_ok=True)

    all_cats = _resolve_active_categories(args, manifest)
    eval_arms = _resolve_eval_arms(args)
    g3_seeds = [int(s.strip()) for s in args.g3_seeds.split(",") if s.strip()]
    if not g3_seeds:
        raise ValueError("--g3-seeds must contain at least one seed")

    shard_idx = int(args.shard_idx)
    num_shards = int(args.num_shards)
    if num_shards < 1 or not (0 <= shard_idx < num_shards):
        raise ValueError(f"Invalid shard_idx={shard_idx} for num_shards={num_shards}")

    # Deterministic (cat, arm) sharding -> 12 x 11 = 132 units -> 16-17 units/GPU
    all_units: list[tuple[str, str]] = [(cat, arm) for cat in all_cats for arm in eval_arms]
    my_units = [u for idx, u in enumerate(all_units) if (idx % num_shards) == shard_idx]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    tag = f"visa eval_g3 s={shard_idx:02d}/{num_shards:02d}"
    print(
        f"[{tag}] device={device} assigned_units={len(my_units)}/{len(all_units)} "
        f"cats={len(all_cats)} arms={len(eval_arms)} g3_seeds={g3_seeds}",
        flush=True,
    )

    unit_results: dict[str, dict[str, Any]] = {}
    pending_by_cat: dict[str, list[str]] = defaultdict(list)
    cached_hits = 0

    for cat, arm in my_units:
        unit_key = f"{cat}__{arm}"
        up = eval_units_dir / f"{unit_key}.json"
        if up.is_file():
            try:
                cached = json.loads(up.read_text(encoding="utf-8"))
                if (
                    cached.get("category") == cat
                    and cached.get("arm") == arm
                    and cached.get("g3_seeds") == g3_seeds
                    and cached.get("split_ids") == manifest["split_ids_per_category"][cat]
                ):
                    unit_results[unit_key] = cached
                    cached_hits += 1
                    continue
            except Exception:
                pass
        pending_by_cat[cat].append(arm)

    pending_total = sum(len(v) for v in pending_by_cat.values())
    print(f"[{tag}] resume_hits={cached_hits} pending_units={pending_total}", flush=True)

    if pending_by_cat:
        from iadu.fixpoint.radio_comparator import FrozenGeometricRuler

        ruler = FrozenGeometricRuler("dinov2", args.dinov2_path, device=device, dtype=dtype)
        pending_cats = sorted(pending_by_cat.keys())
        by_cat, zstore = load_heldout_category_samples(
            args.mmad_dir, "visa", allow_heldout_final=True, categories=pending_cats
        )
        member_ids_by_cat = load_heldout_member_ids(args.mmad_dir, "visa", categories=pending_cats)

        done_units = 0
        try:
            for cat in pending_cats:
                cat_arms = pending_by_cat[cat]
                cat_meta = json.loads(
                    (cache_root / "shared" / cat / "meta.json").read_text(encoding="utf-8")
                )
                n_gen = int(cat_meta["num_gen_per_cat"])

                # Verify all needed cached PNGs exist for this category's assigned arms
                arm_pils: dict[str, list[Image.Image]] = {}
                for arm in cat_arms:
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
                    np.asarray(
                        Image.open(cache_root / "shared" / cat / f"mask_{gi:03d}.png").convert("L")
                    )
                    > 127
                    for gi in range(n_gen)
                ]

                # Exact 178a2eb split & DINOv2 reference bank (loaded ONCE per category)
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
                if len(eval_anoms_p) > int(args.max_test_per_cat) // 2:
                    eval_anoms_p = eval_anoms_p[: int(args.max_test_per_cat) // 2]
                eval_norms_p = rng.sample(
                    test_normals_p,
                    min(len(test_normals_p), max(len(eval_anoms_p), int(args.max_test_per_cat) // 2)),
                )

                split_ids_cat = {
                    "eval_anom_ids": [mid for _, mid in eval_anoms_p],
                    "eval_norm_ids": [mid for _, mid in eval_norms_p],
                }
                assert split_ids_cat == manifest["split_ids_per_category"][cat], (
                    f"VisA split ID mismatch for {cat} vs manifest!"
                )

                eval_anoms = [s for s, _ in eval_anoms_p]
                eval_norms = [s for s, _ in eval_norms_p]
                eval_test = eval_anoms + eval_norms
                eval_test_pils = [s.image_loader() for s in eval_test]
                eval_test_masks = [s.mask_loader(int(args.eval_size), int(args.eval_size)) for s in eval_test]
                eval_test_labels = [int(s.label) for s in eval_test]

                ref_pick = rng.sample(train_normals, min(len(train_normals), 4))
                ref_tensors = torch.cat(
                    [_pil_to_01_tensor(s.image_loader(), int(args.ruler_size), device) for s in ref_pick],
                    dim=0,
                )
                ref_bank = ruler.encode_reference_bank(ref_tensors)

                real_anom_pils = [s.image_loader() for s in eval_anoms]
                real_anom_masks = [s.mask_loader(int(args.eval_size), int(args.eval_size)) for s in eval_anoms]
                real_anom_feats = extract_multilayer_defect_features(
                    ruler, real_anom_pils, real_anom_masks, ruler_size=int(args.ruler_size)
                )

                zero_masks_tr = [
                    np.zeros((int(args.eval_size), int(args.eval_size)), dtype=bool) for _ in range(n_gen)
                ]

                for arm in cat_arms:
                    tu = time.time()
                    gen_list = arm_pils[arm]
                    g1 = evaluate_g1_mask_fidelity(
                        base_normals,
                        gen_list,
                        target_masks,
                        ruler=ruler,
                        ref_bank=ref_bank,
                        ruler_size=int(args.ruler_size),
                        eval_size=int(args.eval_size),
                    )
                    syn_feats = extract_multilayer_defect_features(
                        ruler, gen_list, target_masks, ruler_size=int(args.ruler_size)
                    )
                    g2 = {
                        "fd_dinov2": compute_fd_dinov2(real_anom_feats, syn_feats),
                        "ic_diversity": compute_ic_diversity(syn_feats),
                    }
                    tr_imgs = list(base_normals) + list(gen_list)
                    tr_masks = zero_masks_tr + [m.astype(bool) for m in target_masks]
                    g3_by_seed: dict[str, dict[str, float]] = {}
                    for g3_sd in g3_seeds:
                        g3_by_seed[str(g3_sd)] = train_and_eval_downstream_unet(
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

                    unit_key = f"{cat}__{arm}"
                    unit_payload = {
                        "dataset": "visa",
                        "category": cat,
                        "arm": arm,
                        "g3_seeds": g3_seeds,
                        "split_ids": split_ids_cat,
                        "g1": g1,
                        "g2": g2,
                        "g3_by_seed": g3_by_seed,
                        "elapsed_s": round(time.time() - tu, 2),
                    }
                    atomic_write_json(eval_units_dir / f"{unit_key}.json", unit_payload)
                    unit_results[unit_key] = unit_payload
                    done_units += 1

                    pap5 = float(np.mean([g3_by_seed[str(sd)]["pixel_ap"] for sd in g3_seeds]))
                    pro5 = float(np.mean([g3_by_seed[str(sd)]["aupro30"] for sd in g3_seeds]))
                    iauc5 = float(np.mean([g3_by_seed[str(sd)]["image_auroc"] for sd in g3_seeds]))
                    print(
                        f"[{tag}] ({done_units}/{pending_total}) {cat}/{arm:28s} ({unit_payload['elapsed_s']:.1f}s) | "
                        f"OutPSNR={g1['outside_psnr_db']:5.1f} Jump={g1['dino_defect_jump']:+.3f} "
                        f"FD={g2['fd_dinov2']:.4f} pAP5={pap5:.3f} PRO5={pro5:.3f} I-AUC5={iauc5:.3f}",
                        flush=True,
                    )
        finally:
            zstore.close()

    shard_out = args.out or (
        args.work_root / "eval_shards" / f"shard_{shard_idx:02d}_of_{num_shards:02d}.json"
    )
    shard_payload = {
        "mode": "eval_g3_shard",
        "dataset": "visa",
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "num_units": len(unit_results),
        "arms": eval_arms,
        "g3_seeds": g3_seeds,
        "elapsed_s": round(time.time() - t0, 2),
        "units": unit_results,
    }
    atomic_write_json(shard_out, shard_payload)
    print(f"[{tag}] Saved {shard_out} ({shard_payload['elapsed_s']}s)", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Mode 4: Merge All 12 Categories x 11 Arms + Paired Statistics (`merge`)
# ---------------------------------------------------------------------------


def run_merge(args: argparse.Namespace) -> int:
    cache_root = args.work_root / "synth_cache_visa"
    eval_units_dir = args.work_root / "eval_units"
    out_path = args.out or (args.work_root / "visa_all12_5seed_summary.json")

    unit_payloads: dict[tuple[str, str], dict[str, Any]] = {}
    if args.merge_shards:
        files: list[Path] = []
        for pat in args.merge_shards:
            matches = sorted(glob.glob(pat, recursive=True))
            if not matches and Path(pat).is_file():
                matches = [pat]
            files.extend(Path(m) for m in matches)
        for fp in files:
            d = json.loads(fp.read_text(encoding="utf-8"))
            for udata in d.get("units", {}).values():
                unit_payloads[(str(udata["category"]), str(udata["arm"]))] = udata
    else:
        for fp in sorted(eval_units_dir.glob("*.json")):
            udata = json.loads(fp.read_text(encoding="utf-8"))
            unit_payloads[(str(udata["category"]), str(udata["arm"]))] = udata

    if not unit_payloads:
        raise FileNotFoundError(f"No evaluation unit JSONs found under {eval_units_dir}")

    cats = sorted({cat for cat, _ in unit_payloads})
    present_arms = {arm for _, arm in unit_payloads}
    arms = [a for a in ALL_11_ARMS if a in present_arms] + [
        a for a in sorted(present_arms) if a not in ALL_11_ARMS
    ]

    first_unit = next(iter(unit_payloads.values()))
    g3_seeds = [int(s) for s in first_unit["g3_seeds"]]
    seed_strs = [str(s) for s in g3_seeds]

    g1_pc: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in arms}
    g2_pc: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in arms}
    g3_pc: dict[str, dict[str, dict[str, dict[str, float]]]] = {
        arm: {ss: {} for ss in seed_strs} for arm in arms
    }
    split_ids_pc: dict[str, dict[str, list[str]]] = {}
    eval_elapsed_sum = 0.0
    missing_units: list[str] = []

    for cat in cats:
        for arm in arms:
            key = (cat, arm)
            if key not in unit_payloads:
                missing_units.append(f"{cat}__{arm}")
                continue
            ud = unit_payloads[key]
            assert [int(s) for s in ud["g3_seeds"]] == g3_seeds, f"Seed mismatch on {cat}/{arm}"
            if cat in split_ids_pc:
                assert split_ids_pc[cat] == ud["split_ids"], f"Split ID mismatch across arms on {cat}"
            else:
                split_ids_pc[cat] = ud["split_ids"]
            eval_elapsed_sum += float(ud.get("elapsed_s", 0.0))
            g1_pc[arm][cat] = ud["g1"]
            g2_pc[arm][cat] = ud["g2"]
            for ss in seed_strs:
                g3_pc[arm][ss][cat] = ud["g3_by_seed"][ss]

    total_test_ids = count_split_test_ids(split_ids_pc)
    split_sha = compute_split_ids_sha256(split_ids_pc)

    if not args.allow_partial_merge:
        if missing_units:
            raise AssertionError(
                f"Incomplete VisA evaluation grid ({len(missing_units)} missing units): "
                f"{missing_units[:10]}"
            )
        if cats != sorted(VISA_ALL12):
            raise AssertionError(f"VisA category mismatch: got {cats} vs expected {sorted(VISA_ALL12)}")
        if set(arms) != set(ALL_11_ARMS):
            raise AssertionError(
                f"VisA arm set mismatch: got {sorted(arms)} vs expected {sorted(ALL_11_ARMS)}"
            )
        if total_test_ids != EXPECTED_VISA_ALL12_TEST_IDS:
            raise AssertionError(
                f"VisA test ID count mismatch: got {total_test_ids} vs {EXPECTED_VISA_ALL12_TEST_IDS}"
            )
        if split_sha != EXPECTED_VISA_ALL12_SPLIT_SHA256:
            raise AssertionError(
                f"VisA split_ids_sha256 mismatch: got {split_sha} vs {EXPECTED_VISA_ALL12_SPLIT_SHA256}"
            )

    # Collect generation latency & Champion metadata from timing JSONs
    timings_dir = cache_root / "timings"
    gen_latency: dict[str, list[float]] = {
        "uniflow_in_ode": [],
        "uniflow_unclamped": [],
        "anomagic": [],
        "flux2": [],
        "bagel": [],
        "omnigen2": [],
    }
    peft_load_meta: dict[str, Any] | None = None
    if timings_dir.is_dir():
        for tf in sorted(timings_dir.glob("uniflow_s*.json")):
            td = json.loads(tf.read_text(encoding="utf-8"))
            gen_latency["uniflow_in_ode"].extend(td.get("gen_times_in_ode_s", []))
            gen_latency["uniflow_unclamped"].extend(td.get("gen_times_unclamped_s", []))
            if peft_load_meta is None and td.get("peft_load_meta"):
                peft_load_meta = td["peft_load_meta"]
        for fam in ("anomagic", "flux2", "bagel", "omnigen2"):
            for tf in sorted(timings_dir.glob(f"{fam}_s*.json")):
                td = json.loads(tf.read_text(encoding="utf-8"))
                gen_latency[fam].extend(td.get("gen_times_s", []))

    # Aggregate G1, G2, and 5-seed G3 summaries
    g1_summary = {arm: _macro_average(g1_pc[arm]) for arm in arms}
    g2_summary = {arm: _macro_average(g2_pc[arm]) for arm in arms}
    g3_per_seed_macro: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in arms}
    g3_5seed_summary: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in arms}
    g3_per_cat_5seed: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in arms}

    for arm in arms:
        arm_cats = sorted(g1_pc[arm].keys())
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

        for cat in arm_cats:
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

    # Paired 12-category statistics (5-seed per-category means + seed-42)
    s0_str = seed_strs[0]
    paired_specs: list[tuple[str, str, str]] = []
    uncl_baselines = [
        a
        for a in ("anomagic_unclamped", "flux2_klein_unclamped", "bagel_unclamped", "omnigen2_unclamped")
        if a in present_arms
    ]
    feat_baselines = [
        a
        for a in ("anomagic_feathered_px4", "flux2_klein_feathered_px4", "bagel_feathered_px4", "omnigen2_feathered_px4")
        if a in present_arms
    ]
    if "uniflow_k1_in_ode" in present_arms:
        for b in feat_baselines:
            paired_specs.append((f"uniflow_k1_in_ode_minus_{b}", "uniflow_k1_in_ode", b))
        if "uniflow_k1_posthoc_feathered" in present_arms:
            paired_specs.append(
                ("uniflow_k1_in_ode_minus_uniflow_k1_posthoc_feathered", "uniflow_k1_in_ode", "uniflow_k1_posthoc_feathered")
            )
        if "uniflow_k1_unclamped" in present_arms:
            paired_specs.append(
                ("uniflow_k1_in_ode_minus_uniflow_k1_unclamped", "uniflow_k1_in_ode", "uniflow_k1_unclamped")
            )
    if "uniflow_k1_posthoc_feathered" in present_arms:
        for b in feat_baselines:
            paired_specs.append((f"uniflow_k1_posthoc_feathered_minus_{b}", "uniflow_k1_posthoc_feathered", b))
        if "uniflow_k1_unclamped" in present_arms:
            paired_specs.append(
                ("uniflow_k1_posthoc_feathered_minus_uniflow_k1_unclamped", "uniflow_k1_posthoc_feathered", "uniflow_k1_unclamped")
            )
    if "uniflow_k1_unclamped" in present_arms:
        for b in uncl_baselines:
            paired_specs.append((f"uniflow_k1_unclamped_minus_{b}", "uniflow_k1_unclamped", b))
    for _, (arm_u, arm_f) in EXTERNAL_ARM_PAIRS.items():
        if arm_u in present_arms and arm_f in present_arms:
            paired_specs.append((f"{arm_f}_minus_{arm_u}", arm_f, arm_u))

    paired_stats: dict[str, Any] = {
        "protocol": (
            f"Symmetric paired across VisA All-12 categories (n={len(cats)}), "
            "4000 bootstrap resamples (seed=42), two-sided Wilcoxon (full float precision)"
        ),
        "categories": cats,
        "g3_seeds": g3_seeds,
        "comparisons_5seed_cat_mean": {},
        "comparisons_seed42": {},
    }
    for label, arm_a, arm_b in paired_specs:
        common_cats = sorted(set(g3_per_cat_5seed[arm_a].keys()) & set(g3_per_cat_5seed[arm_b].keys()))
        if not common_cats:
            continue
        paired_stats["comparisons_5seed_cat_mean"][label] = {
            mk: paired_bootstrap_wilcoxon(
                [float(g3_per_cat_5seed[arm_a][c][mk]["mean"]) for c in common_cats],
                [float(g3_per_cat_5seed[arm_b][c][mk]["mean"]) for c in common_cats],
                categories=common_cats,
                n_bootstrap=4000,
                seed=42,
            )
            for mk in STAT_METRICS
        }
        paired_stats["comparisons_seed42"][label] = {
            mk: paired_bootstrap_wilcoxon(
                [float(g3_pc[arm_a][s0_str][c][mk]) for c in common_cats],
                [float(g3_pc[arm_b][s0_str][c][mk]) for c in common_cats],
                categories=common_cats,
                n_bootstrap=4000,
                seed=42,
            )
            for mk in STAT_METRICS
        }

    # Optional seed-42 & G1 Out-PSNR parity checks vs existing VisA All-12 reference JSONs
    ref_checks = [
        ("uniflow_k1_in_ode_vs_ref", "uniflow_k1_in_ode", args.ref_uniflow_in_ode_json, "fixpoint_inject"),
        ("uniflow_k1_unclamped_vs_ref", "uniflow_k1_unclamped", args.ref_uniflow_unclamped_json, "fixpoint_inject"),
        ("anomagic_unclamped_vs_ref", "anomagic_unclamped", args.ref_anomagic_json, "anomagic_unclamped"),
        ("anomagic_feathered_px4_vs_ref", "anomagic_feathered_px4", args.ref_anomagic_json, "anomagic_feathered_px4"),
        ("flux2_klein_unclamped_vs_ref", "flux2_klein_unclamped", args.ref_flux2_json, "flux2_unclamped"),
        ("flux2_klein_feathered_px4_vs_ref", "flux2_klein_feathered_px4", args.ref_flux2_json, "flux2_feathered_px4"),
        ("bagel_unclamped_vs_ref", "bagel_unclamped", args.ref_bagel_json, "bagel_unclamped"),
        ("bagel_feathered_px4_vs_ref", "bagel_feathered_px4", args.ref_bagel_json, "bagel_feathered_px4"),
        ("omnigen2_unclamped_vs_ref", "omnigen2_unclamped", args.ref_omnigen2_json, "omnigen2_unclamped"),
        ("omnigen2_feathered_px4_vs_ref", "omnigen2_feathered_px4", args.ref_omnigen2_json, "omnigen2_feathered_px4"),
    ]
    ref_parity: dict[str, Any] = {}
    for label, our_arm, ref_path, ref_arm in ref_checks:
        if our_arm not in present_arms or ref_path is None or not ref_path.is_file():
            continue
        ref_d = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_g1 = ref_d.get("g1_summary", {}).get(ref_arm, {})
        ref_g3 = ref_d.get("g3_summary", {}).get(ref_arm, {})
        our_g1 = g1_summary[our_arm]
        our_g3_s42 = g3_per_seed_macro[our_arm][s0_str]
        ref_parity[label] = {
            "reference_file": str(ref_path),
            "ref_split_sha256_match": (
                bool(ref_d.get("split_ids_sha256") == split_sha) if ref_d.get("split_ids_sha256") else None
            ),
            "g1_outside_psnr_db": {
                "ours": round(float(our_g1["outside_psnr_db"]), 4),
                "ref": round(float(ref_g1["outside_psnr_db"]), 4) if "outside_psnr_db" in ref_g1 else None,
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

    report: dict[str, Any] = {
        "schema_version": "p1_visa_all12_5seed_v1",
        "experiment": "P1_visa_all12_5seed_11arms",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "visa",
        "subset": "visa_all12",
        "split_fix_commit": "178a2eb",
        "split_ids_sha256": split_sha,
        "total_test_ids": total_test_ids,
        "categories": cats,
        "num_categories": len(cats),
        "arms": arms,
        "num_arms": len(arms),
        "g3_seeds": g3_seeds,
        "g3_backbone": "resnet18_unet",
        "g3_img_size": int(args.g3_img_size),
        "unet_epochs": int(args.unet_epochs),
        "num_gen_per_cat": int(args.num_gen_per_cat),
        "max_test_per_cat": int(args.max_test_per_cat),
        "feather_px": int(args.feather_px),
        "champion_expected_sha256": EXPECTED_CHAMPION_SHA256,
        "peft_load_meta": peft_load_meta,
        "synth_cache_dir": str(cache_root),
        "eval_elapsed_s_sum": round(eval_elapsed_sum, 2),
        "gen_latency_s": {k: _lat_stats(v) for k, v in gen_latency.items()},
        "g1_summary": g1_summary,
        "g2_summary": g2_summary,
        "g3_5seed_summary": g3_5seed_summary,
        "g3_per_seed_macro": g3_per_seed_macro,
        "paired_statistics": paired_stats,
        "visa_ref_parity_check": ref_parity,
        "g1_per_category": g1_pc,
        "g2_per_category": g2_pc,
        "g3_per_category_5seed": g3_per_cat_5seed,
        "g3_per_seed_per_category": g3_pc,
        "split_ids_per_category": split_ids_pc,
    }
    atomic_write_json(out_path, report)

    print(
        "=== VISA ALL-12 5-SEED SUMMARY (11 ARMS, seeds=" + ",".join(seed_strs) + ") ===",
        flush=True,
    )
    print(f"split_ids_sha256={split_sha} | total_test_ids={total_test_ids} | out={out_path}", flush=True)
    for arm in arms:
        s = g3_5seed_summary[arm]
        g1 = g1_summary[arm]
        g2 = g2_summary[arm]
        print(
            f"  {arm:30s} | OutPSNR={g1['outside_psnr_db']:6.2f} | Jump={g1['dino_defect_jump']:+.4f} | "
            f"FD={g2['fd_dinov2']:.4f} | "
            f"P-AUROC={s['pixel_auroc']['mean']:.4f}±{s['pixel_auroc']['std']:.4f} | "
            f"P-AP={s['pixel_ap']['mean']:.4f}±{s['pixel_ap']['std']:.4f} | "
            f"PRO30={s['aupro30']['mean']:.4f}±{s['aupro30']['std']:.4f} | "
            f"I-AUROC={s['image_auroc']['mean']:.4f}±{s['image_auroc']['std']:.4f}",
            flush=True,
        )
    print("\n--- Paired 12-Cat 5-Seed Deltas (UniFlow-IAD vs Baselines) ---", flush=True)
    for label, blk in paired_stats["comparisons_5seed_cat_mean"].items():
        if not label.startswith("uniflow_"):
            continue
        st_pap = blk["pixel_ap"]
        st_pro = blk["aupro30"]
        st_iauc = blk["image_auroc"]
        print(
            f"  {label:56s} | ΔP-AP={st_pap['mean_delta']:+.4f} ({st_pap['wins_str']}, p={st_pap['wilcoxon_p']}) | "
            f"ΔPRO30={st_pro['mean_delta']:+.4f} ({st_pro['wins_str']}, p={st_pro['wilcoxon_p']}) | "
            f"ΔI-AUC={st_iauc['mean_delta']:+.4f} ({st_iauc['wins_str']}, p={st_iauc['wilcoxon_p']})",
            flush=True,
        )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=("check_paths", "prep_shared", "gen_arm", "eval_g3_shard", "merge"),
        required=True,
    )
    p.add_argument(
        "--arm",
        choices=("uniflow", "anomagic", "flux2", "flux2_klein", "bagel", "omnigen2"),
        default=None,
        help="Generator arm family for --mode gen_arm",
    )
    p.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    p.add_argument("--mmad-dir", type=Path, default=DEFAULT_MMAD_DIR)
    p.add_argument("--allow-heldout-final", action="store_true")
    p.add_argument("--categories", type=str, default=None, help="Optional comma-separated subset for smoke test")
    p.add_argument("--arms", type=str, default=None, help="Optional comma-separated arm subset for eval_g3_shard")

    # Sharding
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=8)

    # Offline model & repo paths
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--sensenova-repo", type=Path, default=DEFAULT_SENSENOVA_REPO)
    p.add_argument("--peft-adapter", type=Path, default=DEFAULT_PEFT_ADAPTER)
    p.add_argument("--allow-custom-adapter", action="store_true", default=False)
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

    # Generator hyperparameters (exact match to Table 3 / MVTec U-13 5-seed protocol)
    p.add_argument("--work-size", type=int, default=512)
    p.add_argument("--num-ode-steps", type=int, default=20)
    p.add_argument("--cfg-scale", type=float, default=3.5)
    p.add_argument("--target-pixels", type=int, default=512 * 512)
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

    # Locked 178a2eb VisA All-12 protocol hyperparameters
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

    # Reference parity & merge options
    p.add_argument("--ref-uniflow-in-ode-json", type=Path, default=DEFAULT_REF_VISA_UNIFLOW_IN_ODE)
    p.add_argument("--ref-uniflow-unclamped-json", type=Path, default=DEFAULT_REF_VISA_UNIFLOW_UNCLAMPED)
    p.add_argument("--ref-anomagic-json", type=Path, default=DEFAULT_REF_VISA_ANOMAGIC)
    p.add_argument("--ref-flux2-json", type=Path, default=DEFAULT_REF_VISA_FLUX2)
    p.add_argument("--ref-bagel-json", type=Path, default=DEFAULT_REF_VISA_BAGEL)
    p.add_argument("--ref-omnigen2-json", type=Path, default=DEFAULT_REF_VISA_OMNIGEN2)
    p.add_argument("--merge-shards", type=str, nargs="+", default=None)
    p.add_argument("--allow-partial-merge", action="store_true", default=False)
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "check_paths":
        return run_check_paths(args)
    if args.mode == "prep_shared":
        return run_prep_shared(args)
    if args.mode == "gen_arm":
        return run_gen_arm(args)
    if args.mode == "eval_g3_shard":
        return run_eval_g3_shard(args)
    if args.mode == "merge":
        return run_merge(args)
    raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
