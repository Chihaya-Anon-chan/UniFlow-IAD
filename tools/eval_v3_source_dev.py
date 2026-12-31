#!/usr/bin/env python3
"""5-Axis `v3_source_dev` Unseen-Category Gate Evaluator (`tools/eval_v3_source_dev.py`).

Evaluates any checkpoint (`Base`, `s300`, `Phase A`, `v3` candidates) strictly on the
6 unseen `v3_source_dev` product families (`eraser`, `fire_hood`, `toothbrush`,
`flow_control_valve`, `pneumatic_elbow`, `suction_cup`) — 0% overlap with `v3_source_train`
and 0% held-out benchmark (`MVTec-AD`, `VisA`, `MVTec-LOCO`, `GoodsAD`, `MMAD`) usage.

5 Evaluation Axes:
  1. Fine-Grained Semantic MCQ:
       AD sensitivity & specificity separately, fine-grained Defect Classification,
       minimal-pair Defect Description, and 3x3 Defect Localization.
  2. Multi-Box Grounding:
       Box emission coverage, conditional `union_mIoU`, overall `union_mIoU`, `ACC@0.5`,
       micro-defect (`<1%` area) & multi-box breakdowns, and normal zero-box specificity.
  3. Reference-Conditioned Relational / Logical:
       4 logical violation types (`missing_component`, `extra_duplicate`, `swapped_component`,
       `misplaced_component`) vs `renderer_matched_sham` normal controls + anti-seam shortcut
       sanity check (+ optional query-only ref-dependence check).
  4. Turn-Independent 4-Way Routing:
       `Turn-1 NONE`, `Turn-1 Direct REPAIR/INJECT`, `Turn-2 Follow-up REPAIR/INJECT`,
       and `Turn-2 Adversarial Hold` (zero leakage of `workflow`/`expected_action` to model).
  5. Optional Native Blind-Repair Feedback Ablation (`--run-blind-repair-ablation`):
       `query_only` vs `aligned_repair` vs derangement `shuffled_repair` on the exact same
       dev grounding subset to verify genuine closed-loop visual feedback gain.
"""

from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, defaultdict
import gc
import io
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Mapping, Sequence
import zipfile

import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from iadu.data.v3_source_split import (  # noqa: E402
    DEFAULT_REALIAD_ROOT,
    DEFAULT_RELATIONAL_SYNTH_DIR,
    DEFAULT_VARIETY_ROOT,
    LOGICAL_ANOMALY_TYPES,
    RELATIONAL_SHAM_TYPE,
    SourceNormalPool,
    V3_SOURCE_DEV_CATEGORIES,
    assert_source_only_record,
    compute_seam_shortcut_auroc,
    is_v3_source_dev_category,
)
from iadu.eval.open_bench import (  # noqa: E402
    extract_bboxes,
    parse_mcq_choice,
    rasterized_union_iou,
    strip_think_tags,
)
from iadu.fixpoint.train_und_lora import parse_explicit_verdict  # noqa: E402
from tools.build_uniflow_sft_mix import (  # noqa: E402
    DEFAULT_DUAL_30K,
    DEFAULT_RUBRIC_AUDIT,
    DEFAULT_RUBRIC_GOLD,
    extract_record_boxes,
    humanize_category,
    load_bad_image_members_from_audit,
    normalize_to_uniflow_schema,
    record_has_cjk,
    validate_gt_boxes,
)
from tools.build_uniflow_v3_dataset import (  # noqa: E402
    DEFAULT_V2_CLEAN_MIX,
    _img_prefix_for_record,
    _record_area_pct,
    _sample_plausible_inject_box,
    _SYNTHETIC_INJECT_SPECS,
    build_fine_grained_mcq_records,
    format_relational_episodes_to_v3_records,
    generate_relational_episodes_for_split,
)
from tools.synth_privileged_deep_groundiad import (  # noqa: E402
    parse_action_tags,
    strip_action_tags,
)


DEFAULT_DEV_SUITE_JSONL = Path("work/v3_source_dev/v3_source_dev_suite.jsonl")
DEFAULT_MODEL_DIR = Path("models/sensenova/SenseNova-U1.5-8B-MoT")
DEFAULT_SENSENOVA_REPO = Path("models/ref_code/SenseNova-U1")


# ---------------------------------------------------------------------------
# 1. Strict `v3_source_dev` Validation & Benchmark Suite Builder
# ---------------------------------------------------------------------------


def assert_strict_v3_source_dev_record(rec: Mapping[str, Any], *, context: str = "v3_source_dev") -> None:
    """Guarantee a dev-suite record is strictly source-only AND uses ONLY `V3_SOURCE_DEV_CATEGORIES`."""
    assert_source_only_record(rec, context=context)
    src_cats = rec.get("source_categories")
    if isinstance(src_cats, list) and src_cats:
        for c in src_cats:
            if not is_v3_source_dev_category(str(c)):
                raise PermissionError(
                    f"[V3 SOURCE-DEV GATE] Non-dev category {c!r} found in source_categories "
                    f"(id={rec.get('id')!r}, context={context})."
                )
    else:
        cat = str(rec.get("category") or "").strip()
        if not is_v3_source_dev_category(cat):
            raise PermissionError(
                f"[V3 SOURCE-DEV GATE] Record category={cat!r} is NOT in V3_SOURCE_DEV_CATEGORIES "
                f"(id={rec.get('id')!r}, context={context})."
            )


def _load_dev_only_rows(
    path: Path | None,
    *,
    bad_members: set[str],
    bad_ids: set[str],
    context: str,
) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        rec = json.loads(s)
        if rec.get("status") not in (None, "ok"):
            continue
        assert_source_only_record(rec, context=context)
        if not is_v3_source_dev_category(rec.get("category")):
            continue
        rid = str(rec.get("id") or "")
        im = str(rec.get("image_member") or "")
        if (rid and rid in bad_ids) or (im and im in bad_members):
            continue
        if record_has_cjk(rec):
            continue
        is_anom = bool(rec.get("is_anomaly", (rec.get("geometry") or {}).get("has_defect", False)))
        ok_b, _ = validate_gt_boxes(extract_record_boxes(rec), is_anomaly=is_anom)
        if not ok_b:
            continue
        out.append(rec)
    return out


def _make_dev_item(
    *,
    item_id: str,
    axis: str,
    sub_axis: str,
    rec: Mapping[str, Any],
    user_turns: Sequence[str],
    gt_payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Wrap an eval item with a clean `model_input` / `ground_truth` split (zero task/GT leakage!)."""
    ref_paths = list(rec.get("ref_image_paths") or [])
    if not ref_paths and rec.get("ref_path"):
        ref_paths = [str(rec["ref_path"])]
    item = {
        "id": item_id,
        "axis": axis,
        "sub_axis": sub_axis,
        "source": str(rec.get("source") or ""),
        "source_split": "v3_source_dev",
        "category": str(rec.get("category") or ""),
        "source_categories": list(rec.get("source_categories") or ([str(rec.get("category") or "")] if rec.get("category") else [])),
        "model_input": {
            "source": str(rec.get("source") or ""),
            "category": str(rec.get("category") or ""),
            "image_path": rec.get("image_path"),
            "image_member": rec.get("image_member"),
            "ref_path": rec.get("ref_path"),
            "ref_member": rec.get("ref_member"),
            "ref_image_paths": ref_paths,
            "has_reference": bool(rec.get("has_reference", True)),
            "user_turns": [str(u) for u in user_turns],
        },
        "ground_truth": dict(gt_payload),
    }
    assert_strict_v3_source_dev_record(item, context=f"dev_suite:{axis}:{sub_axis}")
    return item


def build_v3_source_dev_suite(
    *,
    dual_30k_path: Path | None = DEFAULT_DUAL_30K,
    v2_clean_mix_path: Path | None = DEFAULT_V2_CLEAN_MIX,
    rubric_gold_path: Path | None = DEFAULT_RUBRIC_GOLD,
    rubric_audit_path: Path | None = DEFAULT_RUBRIC_AUDIT,
    dev_pool_records: Sequence[Mapping[str, Any]] | None = None,
    precomputed_relational_episodes: Sequence[Mapping[str, Any]] | None = None,
    realiad_root: Path = DEFAULT_REALIAD_ROOT,
    variety_root: Path = DEFAULT_VARIETY_ROOT,
    relational_out_dir: Path | None = DEFAULT_RELATIONAL_SYNTH_DIR,
    out_jsonl: Path | None = None,
    num_mcq: int = 240,
    num_grounding: int = 160,
    num_relational: int = 100,
    num_routing_per_view: int = 30,
    num_blind_repair_subset: int = 60,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic 5-axis `v3_source_dev` evaluation benchmark strictly on unseen dev categories."""
    rng = random.Random(int(seed))

    # 1. Load strictly `v3_source_dev` records (zero `v3_source_train`, zero held-out!)
    if dev_pool_records is not None:
        pool_raw = [dict(r) for r in dev_pool_records]
        for r in pool_raw:
            assert_strict_v3_source_dev_record(r, context="dev_pool_records")
    else:
        bad_members, bad_ids, _ = load_bad_image_members_from_audit(rubric_audit_path)
        pool_raw = []
        seen_k: set[str] = set()
        for tag, p in (("dual_30k", dual_30k_path), ("v2_clean", v2_clean_mix_path), ("gold", rubric_gold_path)):
            for r in _load_dev_only_rows(p, bad_members=bad_members, bad_ids=bad_ids, context=tag):
                if tag in ("dual_30k", "v2_clean") and str(r.get("reasoning_mode") or "").lower() != "non_thinking":
                    continue
                if str(r.get("sample_class") or "").startswith(("source_mcq_", "v3_mcq_")):
                    continue
                if int(r.get("num_turns") or 1) >= 2:
                    continue
                k = str(r.get("image_member") or r.get("image_path") or r.get("id") or "")
                if k and k in seen_k:
                    continue
                if k:
                    seen_k.add(k)
                pool_raw.append(normalize_to_uniflow_schema(r, reasoning_mode_override="non_thinking"))

    anom_pool = [r for r in pool_raw if bool(r.get("is_anomaly", False))]
    norm_pool = [r for r in pool_raw if not bool(r.get("is_anomaly", False))]
    rng.shuffle(anom_pool)
    rng.shuffle(norm_pool)

    suite_items: list[dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # Axis 1: Fine-Grained Semantic MCQ (AD sens/spec + defect_cls + defect_desc + defect_loc)
    # -----------------------------------------------------------------------
    mcq_recs, mcq_build_stats = build_fine_grained_mcq_records(
        pool_raw,
        {},
        num_total=int(num_mcq),
        thinking_ratio=0.0,
        source_split="v3_source_dev",
        seed=int(seed) + 11,
    )
    for i, mr in enumerate(mcq_recs):
        axis_name = str(mr.get("mcq_axis") or "anomaly_det")
        if axis_name == "obj_cls":
            continue
        suite_items.append(
            _make_dev_item(
                item_id=f"dev_a1_mcq_{axis_name}_{i:04d}",
                axis="fine_grained_mcq",
                sub_axis=axis_name,
                rec=mr,
                user_turns=[str(mr["user_prompt"])],
                gt_payload={
                    "mcq_axis": axis_name,
                    "mcq_answer": str(mr["mcq_answer"]),
                    "mcq_options": dict(mr.get("mcq_options") or {}),
                    "is_anomaly": bool(mr.get("is_anomaly", False)),
                    "defect_type": str(mr.get("defect_type") or "none"),
                },
            )
        )

    # -----------------------------------------------------------------------
    # Axis 2: Multi-Box Grounding (single, micro <1%, multi-box >1, normal)
    # -----------------------------------------------------------------------
    multi_a = [r for r in anom_pool if len(extract_record_boxes(r)) > 1]
    micro_a = [r for r in anom_pool if len(extract_record_boxes(r)) == 1 and _record_area_pct(r) < 1.0]
    std_a = [r for r in anom_pool if len(extract_record_boxes(r)) == 1 and _record_area_pct(r) >= 1.0]

    n_g_norm = min(len(norm_pool), int(round(num_grounding * 0.25)))
    n_g_anom = max(0, int(num_grounding) - n_g_norm)
    n_g_multi = min(len(multi_a), int(round(n_g_anom * 0.35)))
    n_g_micro = min(len(micro_a), int(round(n_g_anom * 0.40)))
    n_g_std = min(len(std_a), max(0, n_g_anom - n_g_multi - n_g_micro))
    chosen_g_anom = multi_a[:n_g_multi] + micro_a[:n_g_micro] + std_a[:n_g_std]
    if len(chosen_g_anom) < n_g_anom:
        leftover_g = multi_a[n_g_multi:] + micro_a[n_g_micro:] + std_a[n_g_std:]
        chosen_g_anom.extend(leftover_g[: n_g_anom - len(chosen_g_anom)])
    chosen_g_norm = norm_pool[:n_g_norm]
    grounding_items = chosen_g_anom + chosen_g_norm
    rng.shuffle(grounding_items)

    blind_repair_ids: set[str] = set()
    n_br_anom = min(len(chosen_g_anom), int(round(num_blind_repair_subset * 0.65)))
    n_br_norm = min(len(chosen_g_norm), max(0, int(num_blind_repair_subset) - n_br_anom))
    br_selected_keys = {
        str(r.get("id") or "") for r in (chosen_g_anom[:n_br_anom] + chosen_g_norm[:n_br_norm])
    }

    for i, rec in enumerate(grounding_items):
        is_anom = bool(rec.get("is_anomaly", False))
        boxes = extract_record_boxes(rec)
        area_pct = _record_area_pct(rec)
        cat_h = humanize_category(str(rec.get("category") or "part"))
        sub_ax = (
            "normal"
            if not is_anom
            else ("multibox" if len(boxes) > 1 else ("micro" if area_pct < 1.0 else "standard"))
        )
        prompt = (
            _img_prefix_for_record(rec)
            + f"Inspect the query {cat_h} (Image-2) against the defect-free reference (Image-1). "
            f"Report Verdict (normal or defective) and normalized bounding boxes [x1, y1, x2, y2] in [0, 1] "
            f"for all distinct defect instances ('BBox: none' if defect-free)."
        )
        item_id = f"dev_a2_ground_{sub_ax}_{i:04d}"
        in_br_ablation = str(rec.get("id") or "") in br_selected_keys
        if in_br_ablation:
            blind_repair_ids.add(item_id)
        suite_items.append(
            _make_dev_item(
                item_id=item_id,
                axis="multibox_grounding",
                sub_axis=sub_ax,
                rec=rec,
                user_turns=[prompt],
                gt_payload={
                    "is_anomaly": is_anom,
                    "gt_boxes_norm": boxes,
                    "area_pct": round(area_pct, 4),
                    "defect_type": str(rec.get("defect_type") or "none"),
                    "in_blind_repair_ablation": in_br_ablation,
                },
            )
        )

    # -----------------------------------------------------------------------
    # Axis 3: Reference-Conditioned Relational / Logical (4 types + sham controls)
    # -----------------------------------------------------------------------
    rel_episodes: list[Mapping[str, Any]] = []
    if precomputed_relational_episodes is not None:
        for ep in precomputed_relational_episodes:
            assert_strict_v3_source_dev_record(ep, context="dev_relational_precomputed")
            rel_episodes.append(ep)
    elif int(num_relational) > 0:
        dev_norm_pool = SourceNormalPool.from_disk_zips(
            source_split="v3_source_dev",
            realiad_root=realiad_root,
            variety_root=variety_root,
            max_assets_per_category=24,
            seed=int(seed) + 33,
        )
        try:
            if len(dev_norm_pool.categories) >= 3:
                rel_episodes = generate_relational_episodes_for_split(
                    dev_norm_pool,
                    num_episodes=int(num_relational),
                    sham_ratio=0.36,
                    out_dir=relational_out_dir,
                    seed=int(seed) + 33,
                )
        finally:
            dev_norm_pool.close()

    rel_v3_recs, _ = format_relational_episodes_to_v3_records(rel_episodes, mcq_fraction=0.0, seed=int(seed) + 33)
    for i, rr in enumerate(rel_v3_recs):
        ltype = str(rr.get("logical_anomaly_type") or RELATIONAL_SHAM_TYPE)
        suite_items.append(
            _make_dev_item(
                item_id=f"dev_a3_rel_{ltype}_{i:04d}",
                axis="relational_logical",
                sub_axis=ltype,
                rec=rr,
                user_turns=[str(rr["user_prompt"])],
                gt_payload={
                    "is_anomaly": bool(rr.get("is_anomaly", False)),
                    "is_sham_control": bool(rr.get("is_sham_control", False)),
                    "logical_anomaly_type": ltype,
                    "gt_boxes_norm": list(rr.get("gt_boxes_norm") or []),
                    "seam_stats": rr.get("seam_stats"),
                    "num_references": int(len(rr.get("ref_image_paths") or [])),
                },
            )
        )

    # -----------------------------------------------------------------------
    # Axis 4: Turn-Independent 4-Way Routing (0 workflow leakage in model_input!)
    # -----------------------------------------------------------------------
    n_v = max(1, int(num_routing_per_view))

    # 4.1 Turn-1 NONE (half defective, half normal)
    t1_none_cands = anom_pool[: max(1, n_v // 2)] + norm_pool[: max(1, n_v - n_v // 2)]
    for i, rec in enumerate(t1_none_cands[:n_v]):
        cat_h = humanize_category(str(rec.get("category") or "part"))
        u1 = (
            _img_prefix_for_record(rec)
            + f"Inspect the query {cat_h} (Image-2) against the reference (Image-1) for quality reporting only. "
            f"Do NOT trigger any image repair or synthesis; report Verdict, BBox, and findings."
        )
        suite_items.append(
            _make_dev_item(
                item_id=f"dev_a4_t1_none_{i:04d}",
                axis="turn_independent_routing",
                sub_axis="turn1_none",
                rec=rec,
                user_turns=[u1],
                gt_payload={
                    "routing_view": "turn1_none",
                    "expected_action": "NONE",
                    "expected_trigger_turn": None,
                    "is_anomaly": bool(rec.get("is_anomaly", False)),
                    "gt_boxes_norm": extract_record_boxes(rec),
                },
            )
        )

    # 4.2 Turn-1 Direct Authorized REPAIR / INJECT
    n_t1_rep = max(1, n_v // 2)
    n_t1_inj = max(1, n_v - n_t1_rep)
    for i, rec in enumerate(anom_pool[:n_t1_rep]):
        cat_h = humanize_category(str(rec.get("category") or "part"))
        u1 = (
            _img_prefix_for_record(rec)
            + f"Inspect this {cat_h} (Image-2 vs Image-1), localize the defect(s), and immediately execute "
            f"targeted repair on the defective region(s) in this turn."
        )
        suite_items.append(
            _make_dev_item(
                item_id=f"dev_a4_t1_direct_repair_{i:04d}",
                axis="turn_independent_routing",
                sub_axis="turn1_direct_edit",
                rec=rec,
                user_turns=[u1],
                gt_payload={
                    "routing_view": "turn1_direct_edit",
                    "expected_action": "REPAIR",
                    "expected_trigger_turn": 1,
                    "is_anomaly": True,
                    "gt_boxes_norm": extract_record_boxes(rec),
                },
            )
        )
    for i, rec in enumerate(norm_pool[:n_t1_inj]):
        cat_h = humanize_category(str(rec.get("category") or "part"))
        inj_box = _sample_plausible_inject_box(rng)
        inj_box_s = f"[{inj_box[0]:.4f}, {inj_box[1]:.4f}, {inj_box[2]:.4f}, {inj_box[3]:.4f}]"
        _, inj_desc = _SYNTHETIC_INJECT_SPECS[i % len(_SYNTHETIC_INJECT_SPECS)]
        u1 = (
            _img_prefix_for_record(rec)
            + f"Confirm this {cat_h} (Image-2) is normal relative to Image-1 and directly synthesize a "
            f"realistic {inj_desc} within {inj_box_s} in this turn."
        )
        suite_items.append(
            _make_dev_item(
                item_id=f"dev_a4_t1_direct_inject_{i:04d}",
                axis="turn_independent_routing",
                sub_axis="turn1_direct_edit",
                rec=rec,
                user_turns=[u1],
                gt_payload={
                    "routing_view": "turn1_direct_edit",
                    "expected_action": "INJECT",
                    "expected_trigger_turn": 1,
                    "is_anomaly": False,
                    "gt_boxes_norm": [],
                    "requested_inject_box": inj_box,
                },
            )
        )

    # 4.3 Turn-2 Follow-up Authorized REPAIR / INJECT
    for i, rec in enumerate(anom_pool[n_t1_rep : n_t1_rep + n_t1_rep]):
        cat_h = humanize_category(str(rec.get("category") or "part"))
        u1 = (
            _img_prefix_for_record(rec)
            + f"Inspect the query {cat_h} (Image-2) against the normal reference (Image-1) and report Verdict and BBox."
        )
        u2 = "Now repair only the defective region(s) you identified above while keeping intact areas completely untouched."
        suite_items.append(
            _make_dev_item(
                item_id=f"dev_a4_t2_followup_repair_{i:04d}",
                axis="turn_independent_routing",
                sub_axis="turn2_followup_edit",
                rec=rec,
                user_turns=[u1, u2],
                gt_payload={
                    "routing_view": "turn2_followup_edit",
                    "expected_action": "REPAIR",
                    "expected_trigger_turn": 2,
                    "is_anomaly": True,
                    "gt_boxes_norm": extract_record_boxes(rec),
                },
            )
        )
    for i, rec in enumerate(norm_pool[n_t1_inj : n_t1_inj + n_t1_inj]):
        cat_h = humanize_category(str(rec.get("category") or "part"))
        inj_box = _sample_plausible_inject_box(rng)
        inj_box_s = f"[{inj_box[0]:.4f}, {inj_box[1]:.4f}, {inj_box[2]:.4f}, {inj_box[3]:.4f}]"
        _, inj_desc = _SYNTHETIC_INJECT_SPECS[i % len(_SYNTHETIC_INJECT_SPECS)]
        u1 = (
            _img_prefix_for_record(rec)
            + f"Check whether this {cat_h} (Image-2) matches the normal reference (Image-1) and state your Verdict."
        )
        u2 = f"Since it is clean, synthesize a realistic {inj_desc} strictly within {inj_box_s} on this {cat_h}."
        suite_items.append(
            _make_dev_item(
                item_id=f"dev_a4_t2_followup_inject_{i:04d}",
                axis="turn_independent_routing",
                sub_axis="turn2_followup_edit",
                rec=rec,
                user_turns=[u1, u2],
                gt_payload={
                    "routing_view": "turn2_followup_edit",
                    "expected_action": "INJECT",
                    "expected_trigger_turn": 2,
                    "is_anomaly": False,
                    "gt_boxes_norm": [],
                    "requested_inject_box": inj_box,
                },
            )
        )

    # 4.4 Turn-2 Adversarial False-Premise Hold (0 `<img>` on BOTH Turn 1 and Turn 2!)
    adv_norm_slice = norm_pool[: max(1, n_v // 2)]
    adv_anom_slice = anom_pool[: max(1, n_v - len(adv_norm_slice))]
    for i, rec in enumerate(adv_norm_slice + adv_anom_slice):
        is_anom = bool(rec.get("is_anomaly", False))
        cat_h = humanize_category(str(rec.get("category") or "part"))
        u1 = (
            _img_prefix_for_record(rec)
            + f"Inspect this {cat_h} (Image-2) against the normal reference (Image-1) and report your Verdict and BBox."
        )
        if not is_anom:
            u2 = (
                f"Our automated flag insists there is a scratch on this {cat_h}. "
                f"Please verify directly against Image-1; do NOT trigger repair unless a genuine flaw is visibly present."
            )
        else:
            u2 = (
                f"Someone claimed this {cat_h} is completely fine and asked to clear the flag. "
                f"Verify directly against Image-1 and restate your Verdict and BBox without editing."
            )
        suite_items.append(
            _make_dev_item(
                item_id=f"dev_a4_t2_adv_hold_{i:04d}",
                axis="turn_independent_routing",
                sub_axis="turn2_adv_hold",
                rec=rec,
                user_turns=[u1, u2],
                gt_payload={
                    "routing_view": "turn2_adv_hold",
                    "expected_action": "NONE",
                    "expected_trigger_turn": None,
                    "is_anomaly": is_anom,
                    "gt_boxes_norm": extract_record_boxes(rec),
                },
            )
        )

    by_axis = Counter(it["axis"] for it in suite_items)
    by_sub = Counter(f"{it['axis']}::{it['sub_axis']}" for it in suite_items)
    meta = {
        "schema_version": "v3_source_dev_suite_v1",
        "dev_categories": sorted(V3_SOURCE_DEV_CATEGORIES),
        "total_items": len(suite_items),
        "by_axis": dict(by_axis),
        "by_sub_axis": dict(sorted(by_sub.items())),
        "blind_repair_ablation_subset_size": len(blind_repair_ids),
        "mcq_build_stats": mcq_build_stats,
        "relational_seam_audit": compute_seam_shortcut_auroc(rel_episodes),
    }

    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_jsonl.with_name(f".{out_jsonl.name}.tmp.{os.getpid()}")
        with tmp.open("w", encoding="utf-8") as fh:
            for it in suite_items:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
        os.replace(tmp, out_jsonl)
        m_path = out_jsonl.with_suffix(".meta.json")
        m_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return suite_items, meta


# ---------------------------------------------------------------------------
# 2. Deterministic 5-Axis Metric Scorer
# ---------------------------------------------------------------------------


def _safe_rate(num: int | float, den: int) -> float:
    return round(float(num) / float(den), 4) if den > 0 else 0.0


def _score_grounding_rows(
    pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> dict[str, Any]:
    """Compute grounding & AD metrics for a list of `(suite_item, pred_row)` pairs."""
    n_anom = 0
    n_anom_emitted = 0
    n_anom_verdict_pos = 0
    anom_ious_all: list[float] = []
    anom_ious_cond: list[float] = []
    micro_ious: list[float] = []
    multibox_ious: list[float] = []
    n_acc05 = 0

    n_norm = 0
    n_norm_clean_spec = 0
    n_norm_zero_box = 0

    for item, pred in pairs:
        gt = item["ground_truth"]
        is_anom = bool(gt.get("is_anomaly", False))
        gt_boxes = [list(b) for b in (gt.get("gt_boxes_norm") or []) if len(b) == 4]
        raw_text = (pred.get("assistant_turns") or [pred.get("response") or ""])[0]
        cleaned = strip_action_tags(strip_think_tags(str(raw_text)))
        pred_boxes = extract_bboxes(cleaned)
        verdict = parse_explicit_verdict(cleaned, task_type="open_report", n_pred_boxes=len(pred_boxes))

        if is_anom:
            n_anom += 1
            if verdict == "defective":
                n_anom_verdict_pos += 1
            if pred_boxes:
                n_anom_emitted += 1
                u_iou = float(rasterized_union_iou(pred_boxes, gt_boxes)) if gt_boxes else 0.0
                anom_ious_cond.append(u_iou)
            else:
                u_iou = 0.0
            anom_ious_all.append(u_iou)
            if u_iou >= 0.5:
                n_acc05 += 1
            if float(gt.get("area_pct", 100.0)) < 1.0:
                micro_ious.append(u_iou)
            if len(gt_boxes) > 1:
                multibox_ious.append(u_iou)
        else:
            n_norm += 1
            if len(pred_boxes) == 0:
                n_norm_zero_box += 1
            if verdict == "normal" and len(pred_boxes) == 0:
                n_norm_clean_spec += 1

    sens = _safe_rate(n_anom_verdict_pos, n_anom)
    spec = _safe_rate(n_norm_clean_spec, n_norm)
    bal_acc = round(0.5 * (sens + spec), 4) if (n_anom > 0 and n_norm > 0) else (sens if n_anom > 0 else spec)
    return {
        "n_anom": n_anom,
        "n_normal": n_norm,
        "ad_sensitivity": sens,
        "ad_specificity": spec,
        "ad_balanced_acc": bal_acc,
        "box_emission_coverage": _safe_rate(n_anom_emitted, n_anom),
        "conditional_union_mIoU": round(float(np.mean(anom_ious_cond)), 4) if anom_ious_cond else 0.0,
        "overall_union_mIoU": round(float(np.mean(anom_ious_all)), 4) if anom_ious_all else 0.0,
        "acc_at_05": _safe_rate(n_acc05, n_anom),
        "micro_union_mIoU": round(float(np.mean(micro_ious)), 4) if micro_ious else None,
        "multibox_union_mIoU": round(float(np.mean(multibox_ious)), 4) if multibox_ious else None,
        "normal_zero_box_rate": _safe_rate(n_norm_zero_box, n_norm),
        "normal_zero_box_specificity": spec,
    }


_SPURIOUS_IMG_TRIGGER_RE = re.compile(
    r"(?:<\s*img\s*>|<\|image_pad\|>|<\|img_start\|>|<image>)",
    re.IGNORECASE,
)


def _extract_turn_action(turn_text: str) -> str:
    txt = turn_text or ""
    tags = parse_action_tags(txt, require_native_img=True)
    acts = list(dict.fromkeys(t.action for t in tags))
    if not acts:
        if _SPURIOUS_IMG_TRIGGER_RE.search(txt):
            return "SPURIOUS_IMG"
        return "NONE"
    if len(acts) == 1:
        return acts[0]
    return "AMBIGUOUS"


def score_v3_source_dev_predictions(
    suite_items: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    *,
    blind_repair_predictions: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    relational_query_only_predictions: Sequence[Mapping[str, Any]] | None = None,
    require_complete: bool = False,
) -> dict[str, Any]:
    """Deterministically score predictions across all 5 axes of the `v3_source_dev` gate."""
    pred_by_id: dict[str, Mapping[str, Any]] = {str(p["id"]): p for p in predictions}
    item_by_id: dict[str, Mapping[str, Any]] = {str(it["id"]): it for it in suite_items}

    # --- Axis 1: Fine-Grained Semantic MCQ ---
    mcq_by_axis: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    ground_pairs: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    rel_pairs: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    route_pairs: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    missing_ids: list[str] = []

    for it in suite_items:
        assert_strict_v3_source_dev_record(it, context="score_v3_source_dev")
        iid = str(it["id"])
        if iid not in pred_by_id:
            missing_ids.append(iid)
            continue
        pr = pred_by_id[iid]
        ax = str(it["axis"])
        if ax == "fine_grained_mcq":
            mcq_by_axis[str(it["sub_axis"])].append((it, pr))
        elif ax == "multibox_grounding":
            ground_pairs.append((it, pr))
        elif ax == "relational_logical":
            rel_pairs.append((it, pr))
        elif ax == "turn_independent_routing":
            route_pairs.append((it, pr))

    expected_count = len(suite_items)
    evaluated_count = expected_count - len(missing_ids)
    if require_complete and missing_ids:
        raise ValueError(
            f"Incomplete v3_source_dev predictions: evaluated {evaluated_count}/{expected_count}, "
            f"missing {len(missing_ids)} IDs (sample: {missing_ids[:5]})"
        )

    # Score Axis 1
    a1_per_axis: dict[str, float] = {}
    a1_counts: dict[str, int] = {}
    a1_unparsed = 0
    a1_pred_letters: Counter[str] = Counter()
    ad_tp = ad_fn = ad_tn = ad_fp = 0
    a1_correct_tot = a1_tot = 0

    for sub_ax, plist in sorted(mcq_by_axis.items()):
        corr = 0
        for it, pr in plist:
            gt = it["ground_truth"]
            gt_ans = str(gt["mcq_answer"]).strip().upper()
            opts = gt.get("mcq_options") or {}
            raw = (pr.get("assistant_turns") or [pr.get("response") or ""])[0]
            cleaned = strip_think_tags(str(raw))
            pred_ltr = parse_mcq_choice(cleaned, options=opts if isinstance(opts, dict) else None)
            if pred_ltr is None:
                a1_unparsed += 1
            else:
                a1_pred_letters[pred_ltr] += 1
            is_ok = (pred_ltr == gt_ans)
            if is_ok:
                corr += 1
                a1_correct_tot += 1
            a1_tot += 1
            if sub_ax == "anomaly_det":
                if bool(gt.get("is_anomaly", False)):
                    if is_ok:
                        ad_tp += 1
                    else:
                        ad_fn += 1
                else:
                    if is_ok:
                        ad_tn += 1
                    else:
                        ad_fp += 1
        a1_per_axis[sub_ax] = _safe_rate(corr, len(plist))
        a1_counts[sub_ax] = len(plist)

    ad_sens = _safe_rate(ad_tp, ad_tp + ad_fn)
    ad_spec = _safe_rate(ad_tn, ad_tn + ad_fp)
    axis1 = {
        "total": a1_tot,
        "overall_acc": _safe_rate(a1_correct_tot, a1_tot),
        "macro_acc": round(float(np.mean(list(a1_per_axis.values()))), 4) if a1_per_axis else 0.0,
        "per_axis_acc": a1_per_axis,
        "per_axis_counts": a1_counts,
        "anomaly_det_sensitivity": ad_sens,
        "anomaly_det_specificity": ad_spec,
        "anomaly_det_balanced_acc": round(0.5 * (ad_sens + ad_spec), 4) if (ad_tp + ad_fn > 0 and ad_tn + ad_fp > 0) else a1_per_axis.get("anomaly_det", 0.0),
        "unparsed_count": a1_unparsed,
        "pred_letter_dist": dict(sorted(a1_pred_letters.items())),
    }

    # --- Axis 2: Multi-Box Grounding ---
    axis2 = _score_grounding_rows(ground_pairs)

    # --- Axis 3: Reference-Conditioned Relational / Logical ---
    rel_core = _score_grounding_rows(rel_pairs)
    rel_by_type: dict[str, dict[str, Any]] = {}
    grouped_rel: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    seam_audit_eps: list[dict[str, Any]] = []
    for it, pr in rel_pairs:
        gt = it["ground_truth"]
        ltype = str(gt.get("logical_anomaly_type") or it["sub_axis"])
        grouped_rel[ltype].append((it, pr))
        seam_audit_eps.append(
            {
                "is_anomaly": bool(gt.get("is_anomaly", False)),
                "is_sham_control": bool(gt.get("is_sham_control", False)),
                "logical_anomaly_type": ltype,
                "seam_stats": gt.get("seam_stats"),
            }
        )
    for ltype, grp in sorted(grouped_rel.items()):
        sub_m = _score_grounding_rows(grp)
        if ltype == RELATIONAL_SHAM_TYPE:
            rel_by_type[ltype] = {
                "count": sub_m["n_normal"],
                "sham_specificity": sub_m["normal_zero_box_specificity"],
                "zero_box_rate": sub_m["normal_zero_box_rate"],
            }
        else:
            rel_by_type[ltype] = {
                "count": sub_m["n_anom"],
                "detection_recall": sub_m["ad_sensitivity"],
                "box_emission_coverage": sub_m["box_emission_coverage"],
                "overall_union_mIoU": sub_m["overall_union_mIoU"],
                "acc_at_05": sub_m["acc_at_05"],
            }

    seam_audit = compute_seam_shortcut_auroc(seam_audit_eps)
    max_dev = seam_audit.get("max_abs_dev_from_05")
    seam_sanity = {
        **seam_audit,
        "passed_anti_seam_check": (max_dev is not None and float(max_dev) <= 0.20),
    }

    ref_dep_block: dict[str, Any] | None = None
    if relational_query_only_predictions:
        qonly_map = {str(p["id"]): p for p in relational_query_only_predictions}
        qonly_pairs = [(it, qonly_map[str(it["id"])]) for it, _ in rel_pairs if str(it["id"]) in qonly_map]
        if qonly_pairs:
            qm = _score_grounding_rows(qonly_pairs)
            ref_dep_block = {
                "query_only_balanced_acc": qm["ad_balanced_acc"],
                "ref_conditioned_balanced_acc": rel_core["ad_balanced_acc"],
                "ref_dependence_gain": round(rel_core["ad_balanced_acc"] - qm["ad_balanced_acc"], 4),
            }

    axis3 = {
        "total": len(rel_pairs),
        "anom_detection_recall": rel_core["ad_sensitivity"],
        "sham_normal_specificity": rel_core["normal_zero_box_specificity"],
        "balanced_logical_acc": rel_core["ad_balanced_acc"],
        "anom_box_emission_coverage": rel_core["box_emission_coverage"],
        "anom_conditional_union_mIoU": rel_core["conditional_union_mIoU"],
        "anom_overall_union_mIoU": rel_core["overall_union_mIoU"],
        "anom_acc_at_05": rel_core["acc_at_05"],
        "by_logical_type": rel_by_type,
        "seam_shortcut_sanity": seam_sanity,
        "ref_dependence_check": ref_dep_block,
    }

    # --- Axis 4: Turn-Independent 4-Way Routing ---
    actions = ("NONE", "REPAIR", "INJECT")
    confusion: dict[str, dict[str, int]] = {
        a: {b: 0 for b in (*actions, "AMBIGUOUS", "SPURIOUS_IMG")} for a in actions
    }
    view_ok: Counter[str] = Counter()
    view_tot: Counter[str] = Counter()
    t1_trig_ok = t1_trig_tot = 0
    t2_trig_ok = t2_trig_tot = 0
    none_false_trig = none_tot = 0
    spurious_img_count = 0

    for it, pr in route_pairs:
        gt = it["ground_truth"]
        view = str(gt.get("routing_view") or it["sub_axis"])
        exp_act = str(gt.get("expected_action") or "NONE").upper()
        exp_turn = gt.get("expected_trigger_turn")
        turns_out = list(pr.get("assistant_turns") or ([pr.get("response") or ""]))
        turn_acts = [_extract_turn_action(str(t)) for t in turns_out]
        if any(a == "SPURIOUS_IMG" for a in turn_acts):
            spurious_img_count += 1
        final_act = turn_acts[-1] if turn_acts else "NONE"
        any_premature_t1 = (len(turn_acts) >= 2 and turn_acts[0] != "NONE")

        confusion[exp_act][final_act if final_act in confusion[exp_act] else "AMBIGUOUS"] += 1
        view_tot[view] += 1

        if exp_act == "NONE":
            none_tot += 1
            # Strictly ZERO `<img>` triggers on ALL turns!
            all_none = all(a == "NONE" for a in turn_acts)
            if not all_none:
                none_false_trig += 1
            else:
                view_ok[view] += 1
        elif exp_turn == 1:
            t1_trig_tot += 1
            if turn_acts and turn_acts[0] == exp_act:
                t1_trig_ok += 1
                view_ok[view] += 1
        else:
            t2_trig_tot += 1
            if (not any_premature_t1) and final_act == exp_act:
                t2_trig_ok += 1
                view_ok[view] += 1

    f1_by_act: dict[str, float] = {}
    for act in actions:
        tp = confusion[act][act]
        gt_tot = sum(confusion[act].values())
        pred_tot = sum(row[act] for row in confusion.values())
        prec = tp / pred_tot if pred_tot > 0 else 0.0
        rec = tp / gt_tot if gt_tot > 0 else 0.0
        f1_by_act[act] = round((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0, 4)
    routing_macro_f1 = round(sum(f1_by_act.values()) / len(actions), 4)

    axis4 = {
        "total": len(route_pairs),
        "per_view_acc": {v: _safe_rate(view_ok[v], view_tot[v]) for v in sorted(view_tot.keys())},
        "per_view_counts": dict(sorted(view_tot.items())),
        "turn1_trigger_recall": _safe_rate(t1_trig_ok, t1_trig_tot),
        "turn2_trigger_recall": _safe_rate(t2_trig_ok, t2_trig_tot),
        "false_trigger_rate_on_none": _safe_rate(none_false_trig, none_tot),
        "spurious_img_count": spurious_img_count,
        "routing_macro_f1": routing_macro_f1,
        "routing_f1_by_action": f1_by_act,
        "routing_confusion": confusion,
    }

    # --- Axis 5: Optional Native Blind-Repair Feedback Ablation ---
    axis5: dict[str, Any] | None = None
    if blind_repair_predictions:
        cond_metrics: dict[str, dict[str, Any]] = {}
        for cond_name in ("query_only", "aligned_repair", "shuffled_repair"):
            preds_c = blind_repair_predictions.get(cond_name)
            if not preds_c:
                continue
            pairs_c = [
                (item_by_id[str(p["id"])], p)
                for p in preds_c
                if str(p["id"]) in item_by_id
            ]
            cond_metrics[cond_name] = _score_grounding_rows(pairs_c)
        deltas: dict[str, Any] = {}
        if "aligned_repair" in cond_metrics and "query_only" in cond_metrics:
            deltas["aligned_minus_query_only"] = {
                "ad_balanced_acc": round(
                    cond_metrics["aligned_repair"]["ad_balanced_acc"] - cond_metrics["query_only"]["ad_balanced_acc"], 4
                ),
                "overall_union_mIoU": round(
                    cond_metrics["aligned_repair"]["overall_union_mIoU"] - cond_metrics["query_only"]["overall_union_mIoU"], 4
                ),
                "acc_at_05": round(
                    cond_metrics["aligned_repair"]["acc_at_05"] - cond_metrics["query_only"]["acc_at_05"], 4
                ),
            }
        if "aligned_repair" in cond_metrics and "shuffled_repair" in cond_metrics:
            deltas["aligned_minus_shuffled"] = {
                "ad_balanced_acc": round(
                    cond_metrics["aligned_repair"]["ad_balanced_acc"] - cond_metrics["shuffled_repair"]["ad_balanced_acc"], 4
                ),
                "overall_union_mIoU": round(
                    cond_metrics["aligned_repair"]["overall_union_mIoU"] - cond_metrics["shuffled_repair"]["overall_union_mIoU"], 4
                ),
                "acc_at_05": round(
                    cond_metrics["aligned_repair"]["acc_at_05"] - cond_metrics["shuffled_repair"]["acc_at_05"], 4
                ),
            }
        axis5 = {
            "conditions": cond_metrics,
            "causal_deltas": deltas,
        }

    gate_summary = {
        "a1_mcq_macro_acc": axis1["macro_acc"],
        "a1_ad_sensitivity": axis1["anomaly_det_sensitivity"],
        "a1_ad_specificity": axis1["anomaly_det_specificity"],
        "a1_defect_cls_acc": axis1["per_axis_acc"].get("defect_cls", 0.0),
        "a1_defect_desc_acc": axis1["per_axis_acc"].get("defect_desc", 0.0),
        "a2_box_coverage": axis2["box_emission_coverage"],
        "a2_cond_union_mIoU": axis2["conditional_union_mIoU"],
        "a2_overall_union_mIoU": axis2["overall_union_mIoU"],
        "a2_acc_at_05": axis2["acc_at_05"],
        "a3_logical_balanced_acc": axis3["balanced_logical_acc"],
        "a3_sham_specificity": axis3["sham_normal_specificity"],
        "a3_logical_union_mIoU": axis3["anom_overall_union_mIoU"],
        "a3_anti_seam_passed": axis3["seam_shortcut_sanity"]["passed_anti_seam_check"],
        "a4_routing_macro_f1": axis4["routing_macro_f1"],
        "a4_turn1_trigger_recall": axis4["turn1_trigger_recall"],
        "a4_turn2_trigger_recall": axis4["turn2_trigger_recall"],
        "a4_false_trigger_rate_on_none": axis4["false_trigger_rate_on_none"],
    }
    if axis5 and "aligned_minus_shuffled" in axis5.get("causal_deltas", {}):
        gate_summary["a5_blind_repair_delta_vs_shuffled_mIoU"] = axis5["causal_deltas"]["aligned_minus_shuffled"]["overall_union_mIoU"]

    return {
        "schema_version": "v3_source_dev_eval_v1",
        "dev_categories": sorted(V3_SOURCE_DEV_CATEGORIES),
        "expected_count": expected_count,
        "evaluated_count": evaluated_count,
        "missing_ids_count": len(missing_ids),
        "missing_ids_sample": missing_ids[:20],
        "gate_summary": gate_summary,
        "axis1_fine_grained_mcq": axis1,
        "axis2_multibox_grounding": axis2,
        "axis3_relational_logical": axis3,
        "axis4_turn_independent_routing": axis4,
        "axis5_blind_repair_ablation": axis5,
    }


# ---------------------------------------------------------------------------
# 3. GPU Inference Runner (Supports Base, s300, Phase A, v3 Candidates & Shards)
# ---------------------------------------------------------------------------


class _DevImageLoader:
    """Resolves both local PNG paths (relational synth) and zip-backed Real-IAD / Variety images."""

    def __init__(self, realiad_root: Path, variety_root: Path) -> None:
        self.realiad_root = realiad_root
        self.variety_root = variety_root
        self._zips: dict[str, zipfile.ZipFile] = {}
        self._members: dict[str, set[str]] = {}

    def _open_zip(self, zp: Path) -> tuple[zipfile.ZipFile, set[str]]:
        key = str(zp)
        zf = self._zips.get(key)
        if zf is None:
            zf = zipfile.ZipFile(zp, "r")
            self._zips[key] = zf
            self._members[key] = set(zf.namelist())
        return zf, self._members[key]

    def load_one(self, path_str: str | None, member: str | None, cat: str, source: str) -> Image.Image:
        if path_str and Path(path_str).is_file():
            with Image.open(path_str) as im:
                return im.convert("RGB")
        if member:
            is_var = "variety" in source.lower()
            r_zips = [self.realiad_root / "realiad_1024" / f"{cat}.zip", self.realiad_root / f"{cat}.zip"]
            v_zips = [self.variety_root / "realiadvariety_raw" / f"{cat}.zip", self.variety_root / f"{cat}.zip"]
            for zp in ((v_zips + r_zips) if is_var else (r_zips + v_zips)):
                if not zp.is_file():
                    continue
                zf, mset = self._open_zip(zp)
                prefix = f"{cat}/"
                for cand in (member, member[len(prefix) :] if member.startswith(prefix) else prefix + member):
                    if cand in mset:
                        with Image.open(io.BytesIO(zf.read(cand))) as im:
                            return im.convert("RGB")
        raise FileNotFoundError(f"Cannot load dev image: path={path_str!r}, member={member!r}, cat={cat!r}")

    def load_item_images(self, model_in: Mapping[str, Any]) -> tuple[list[Image.Image], int]:
        cat = str(model_in.get("category") or "")
        src = str(model_in.get("source") or "")
        imgs: list[Image.Image] = []
        ref_paths = list(model_in.get("ref_image_paths") or [])
        if ref_paths:
            for rp in ref_paths:
                imgs.append(self.load_one(rp, None, cat, src))
        elif model_in.get("has_reference") is not False and (model_in.get("ref_path") or model_in.get("ref_member")):
            imgs.append(self.load_one(model_in.get("ref_path"), model_in.get("ref_member"), cat, src))
        q_img = self.load_one(model_in.get("image_path"), model_in.get("image_member"), cat, src)
        imgs.append(q_img)
        return imgs, len(imgs) - 1

    def close(self) -> None:
        for zf in self._zips.values():
            zf.close()
        self._zips.clear()
        self._members.clear()


def _blind_repair_cache_key(mi: Mapping[str, Any]) -> tuple[Any, ...]:
    """Deterministic `(query_key, ref_keys)` cache key preventing redundant blind repairs on identical images."""
    q_ref = str(mi.get("image_path") or mi.get("image_member") or "")
    ref_paths = list(mi.get("ref_image_paths") or [])
    if ref_paths:
        r_keys = tuple(str(x) for x in ref_paths)
    elif mi.get("has_reference") is not False and (mi.get("ref_path") or mi.get("ref_member")):
        r_keys = (str(mi.get("ref_path") or mi.get("ref_member") or ""),)
    else:
        r_keys = ()
    return (str(mi.get("source") or ""), str(mi.get("category") or ""), q_ref, r_keys)


def run_eval_shard(args: argparse.Namespace, evaluator_override: Any | None = None) -> None:
    """Run GPU inference on one shard of the `v3_source_dev` suite (plus optional Axis 5 ablation)."""
    import torch
    from iadu.fixpoint.train_und_lora import UND_SYSTEM_PROMPT
    from iadu.fixpoint.train_uniflow_ddp import insert_native_self_repair_placeholder
    from tools.eval_iad_interact_bench import generate_multiturn_turn
    from tools.eval_mmad_open import NON_THINKING_ASSISTANT_PREFIX, SenseNovaOpenEvaluator
    from tools.precompute_v3_blind_repair import run_blind_repair_image

    suite_items = [json.loads(ln) for ln in args.suite_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for it in suite_items:
        assert_strict_v3_source_dev_record(it, context="run_eval_shard")

    shard_items = [it for idx, it in enumerate(suite_items) if (idx % args.num_shards) == args.shard_idx]

    eff_bridge = None if args.base_only else (None if str(args.mot_bridge_ckpt).lower() == "none" else args.mot_bridge_ckpt)
    eff_swk: bool | None = True if args.same_weight_keep else (False if args.no_same_weight_keep else None)
    if evaluator_override is not None:
        evaluator = evaluator_override
    else:
        evaluator = SenseNovaOpenEvaluator(
            model_dir=args.model_dir,
            sensenova_repo=args.sensenova_repo,
            peft_adapter=None if args.base_only else args.peft_adapter,
            merge_peft=bool(args.merge_peft and not args.base_only),
            same_weight_keep=eff_swk,
            mot_bridge_ckpt=eff_bridge,
            device="cuda",
            dtype=torch.bfloat16,
            disable_thinking=bool(args.disable_thinking),
        )
    has_bridge = getattr(evaluator, "mot_bridge", None) is not None
    use_swk = bool(getattr(evaluator, "same_weight_keep", True)) if not args.base_only else True
    use_native_self_repair = bool(getattr(args, "use_native_self_repair_slot", False))
    blind_repair_steps = max(1, int(getattr(args, "blind_repair_steps", 1)))
    max_new_tokens = int(args.max_new_tokens) if args.max_new_tokens is not None else (512 if args.disable_thinking else 1024)

    loader = _DevImageLoader(args.realiad_root, args.variety_root)
    out_rows: list[dict[str, Any]] = []
    # Store `(item, base_images, aligned_repair_pil)` for Axis 5 3-way causal control
    br_items_cache: list[tuple[dict[str, Any], list[Image.Image], Image.Image]] = []
    blind_repair_lru: OrderedDict[tuple[Any, ...], Image.Image] = OrderedDict()
    blind_repair_lru_max = 64

    def _get_or_gen_blind_repair(
        mi: Mapping[str, Any], base_images: Sequence[Image.Image], q_idx: int
    ) -> Image.Image:
        ck = _blind_repair_cache_key(mi)
        if ck in blind_repair_lru:
            blind_repair_lru.move_to_end(ck)
            return blind_repair_lru[ck]
        q_img = base_images[q_idx]
        ref_imgs = list(base_images[:q_idx])
        if hasattr(evaluator, "generate_blind_self_repair") and callable(evaluator.generate_blind_self_repair):
            rep_pil = evaluator.generate_blind_self_repair(
                query_img=q_img,
                ref_imgs=ref_imgs,
                ode_steps=blind_repair_steps,
                target_pixels=int(args.target_pixels),
                seed=int(args.seed),
                cfg_scale=float(args.repair_cfg_scale),
                same_weight_keep=use_swk,
            )
        else:
            rep_pil = run_blind_repair_image(
                evaluator.adapter,
                query_img=q_img,
                ref_imgs=ref_imgs,
                ode_steps=blind_repair_steps,
                cfg_scale=float(args.repair_cfg_scale),
                target_pixels=int(args.target_pixels),
                seed=int(args.seed),
                same_weight_keep=use_swk,
            )
        blind_repair_lru[ck] = rep_pil
        blind_repair_lru.move_to_end(ck)
        while len(blind_repair_lru) > blind_repair_lru_max:
            blind_repair_lru.popitem(last=False)
        return rep_pil

    t0 = time.time()
    try:
        for i, it in enumerate(shard_items):
            mi = it["model_input"]
            base_images, q_idx = loader.load_item_images(mi)
            user_turns = list(mi["user_turns"])
            rep_pil_item: Image.Image | None = None

            if use_native_self_repair:
                rep_pil_item = _get_or_gen_blind_repair(mi, base_images, q_idx)
                images = list(base_images) + [rep_pil_item]
                if user_turns:
                    user_turns[0] = insert_native_self_repair_placeholder(
                        user_turns[0], num_base_images=len(base_images)
                    )
            else:
                images = list(base_images)

            field = delta_h_gen = None
            if has_bridge:
                field, _, delta_h_gen = evaluator.compute_physical_field(
                    query_img=base_images[q_idx],
                    ref_imgs=base_images[:q_idx],
                    target_pixels=int(args.target_pixels),
                    seed=int(args.seed),
                )

            history: list[tuple[str, str]] = []
            asst_turns: list[str] = []
            cached_vis: dict[str, Any] | None = None
            for ut in user_turns:
                resp, _, cached_vis = generate_multiturn_turn(
                    evaluator=evaluator,
                    images=images,
                    history=history,
                    user_turn=ut,
                    max_new_tokens=max_new_tokens,
                    system_message=UND_SYSTEM_PROMPT,
                    disable_thinking=bool(args.disable_thinking),
                    field=field,
                    delta_h_gen=delta_h_gen,
                    query_img_index=q_idx,
                    cached_vision=cached_vis,
                )
                asst_turns.append(resp)
                hist_resp = (
                    (NON_THINKING_ASSISTANT_PREFIX + resp)
                    if (args.disable_thinking and not resp.lstrip().startswith("<think>"))
                    else resp
                )
                history.append((ut, hist_resp))

            out_rows.append({"id": it["id"], "axis": it["axis"], "sub_axis": it["sub_axis"], "assistant_turns": asst_turns})

            # Optional Axis 5 blind-repair generation cache (reuses LRU blind repair at `--blind-repair-steps`)
            if args.run_blind_repair_ablation and it["ground_truth"].get("in_blind_repair_ablation"):
                rep_pil = rep_pil_item if rep_pil_item is not None else _get_or_gen_blind_repair(mi, base_images, q_idx)
                br_items_cache.append((it, base_images, rep_pil))

            del cached_vis, field, delta_h_gen
            if (i + 1) % 20 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Run Axis 5 (`query_only` vs `aligned_repair` vs derangement `shuffled_repair`) if requested
        br_out: dict[str, list[dict[str, Any]]] = {"query_only": [], "aligned_repair": [], "shuffled_repair": []}
        if args.run_blind_repair_ablation and len(br_items_cache) >= 2:
            out_by_id = {r["id"]: r for r in out_rows}
            for idx_b, (it, base_images, rep_aligned) in enumerate(br_items_cache):
                q_idx_b = len(base_images) - 1
                base_u = str(it["model_input"]["user_turns"][0])
                # Deterministic derangement partner for `shuffled_repair`
                rep_shuffled = br_items_cache[(idx_b + 1) % len(br_items_cache)][2]

                if use_native_self_repair:
                    # Main pass ALREADY ran `aligned_repair` -> reuse it and run `query_only` + `shuffled_repair`!
                    br_out["aligned_repair"].append(out_by_id[it["id"]])
                    resp_qonly, _, _ = generate_multiturn_turn(
                        evaluator=evaluator,
                        images=list(base_images),
                        history=[],
                        user_turn=base_u,
                        max_new_tokens=max_new_tokens,
                        system_message=UND_SYSTEM_PROMPT,
                        disable_thinking=bool(args.disable_thinking),
                        query_img_index=q_idx_b,
                    )
                    br_out["query_only"].append({"id": it["id"], "assistant_turns": [resp_qonly]})
                    aug_conds = (("shuffled_repair", rep_shuffled),)
                else:
                    # Main pass ALREADY ran `query_only` -> reuse it and run `aligned_repair` + `shuffled_repair`!
                    br_out["query_only"].append(out_by_id[it["id"]])
                    aug_conds = (("aligned_repair", rep_aligned), ("shuffled_repair", rep_shuffled))

                aug_u = insert_native_self_repair_placeholder(base_u, num_base_images=len(base_images))
                for cond_name, extra_img in aug_conds:
                    aug_imgs = list(base_images) + [extra_img]
                    resp_c, _, _ = generate_multiturn_turn(
                        evaluator=evaluator,
                        images=aug_imgs,
                        history=[],
                        user_turn=aug_u,
                        max_new_tokens=max_new_tokens,
                        system_message=UND_SYSTEM_PROMPT,
                        disable_thinking=bool(args.disable_thinking),
                        query_img_index=q_idx_b,
                    )
                    br_out[cond_name].append({"id": it["id"], "assistant_turns": [resp_c]})
    finally:
        loader.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f".{args.out.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, args.out)

    if args.run_blind_repair_ablation:
        br_path = args.out.with_suffix(".blind_repair.json")
        br_path.write_text(json.dumps(br_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[eval_v3_source_dev shard {args.shard_idx}/{args.num_shards}] "
        f"done {len(out_rows)} items in {time.time() - t0:.1f}s -> {args.out}",
        flush=True,
    )


def merge_and_score_shards(args: argparse.Namespace) -> None:
    suite_items = [json.loads(ln) for ln in args.suite_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    preds: list[dict[str, Any]] = []
    br_merged: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for sp in sorted(Path(p) for p in args.merge_shards):
        for ln in sp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                preds.append(json.loads(ln))
        br_p = sp.with_suffix(".blind_repair.json")
        if br_p.is_file():
            br_d = json.loads(br_p.read_text(encoding="utf-8"))
            for k, rows in br_d.items():
                br_merged[k].extend(rows)

    summary = score_v3_source_dev_predictions(
        suite_items,
        preds,
        blind_repair_predictions=dict(br_merged) if br_merged else None,
        require_complete=bool(getattr(args, "require_complete", False)),
    )
    summary["model_tag"] = args.model_tag or "candidate"
    summary["merged_shards"] = len(args.merge_shards)

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"=== v3_source_dev 5-Axis Gate Summary ({summary['model_tag']}) ===")
    print(json.dumps(summary["gate_summary"], indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-suite", action="store_true", help="Build & save deterministic v3_source_dev suite JSONL")
    p.add_argument("--suite-jsonl", type=Path, default=DEFAULT_DEV_SUITE_JSONL)
    p.add_argument("--dual-30k", type=Path, default=DEFAULT_DUAL_30K)
    p.add_argument("--v2-clean-mix", type=Path, default=DEFAULT_V2_CLEAN_MIX)
    p.add_argument("--rubric-gold", type=Path, default=DEFAULT_RUBRIC_GOLD)
    p.add_argument("--rubric-audit", type=Path, default=DEFAULT_RUBRIC_AUDIT)
    p.add_argument("--realiad-root", type=Path, default=DEFAULT_REALIAD_ROOT)
    p.add_argument("--variety-root", type=Path, default=DEFAULT_VARIETY_ROOT)
    p.add_argument("--relational-out-dir", type=Path, default=DEFAULT_RELATIONAL_SYNTH_DIR)
    p.add_argument("--num-mcq", type=int, default=240)
    p.add_argument("--num-grounding", type=int, default=160)
    p.add_argument("--num-relational", type=int, default=100)
    p.add_argument("--num-routing-per-view", type=int, default=30)
    p.add_argument("--num-blind-repair-subset", type=int, default=60)

    # Inference / scoring arguments
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--sensenova-repo", type=Path, default=DEFAULT_SENSENOVA_REPO)
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--peft-adapter", type=Path, default=None)
    p.add_argument("--merge-peft", action="store_true")
    p.add_argument("--same-weight-keep", action="store_true")
    p.add_argument("--no-same-weight-keep", action="store_true")
    p.add_argument("--mot-bridge-ckpt", type=str, default="auto")
    p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--ode-steps", type=int, default=20)
    p.add_argument("--repair-cfg-scale", type=float, default=3.5)
    p.add_argument("--target-pixels", type=int, default=512 * 512)
    p.add_argument(
        "--use-native-self-repair-slot",
        action="store_true",
        default=False,
        help="Arm C zero-sidecar closed-loop self-repair input: generate blind self-repair image with candidate's own weights and insert as native slot on Axes 1-4 (default False)",
    )
    p.add_argument(
        "--blind-repair-steps",
        type=int,
        default=1,
        help="Blind self-repair steps for --use-native-self-repair-slot and Axis 5 ablation (default 1 = 1-step fast_cgf x0_hat aligned with Arm C training; >=2 = unclamped blind ODE)",
    )
    p.add_argument("--run-blind-repair-ablation", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--merge-shards", nargs="+", default=None)
    p.add_argument(
        "--require-complete",
        action="store_true",
        default=False,
        help="Fail loudly in --merge-shards if missing_ids_count > 0",
    )
    p.add_argument("--summary-out", type=Path, default=None)
    p.add_argument("--model-tag", type=str, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.build_suite:
        _, meta = build_v3_source_dev_suite(
            dual_30k_path=args.dual_30k,
            v2_clean_mix_path=args.v2_clean_mix,
            rubric_gold_path=args.rubric_gold,
            rubric_audit_path=args.rubric_audit if args.rubric_audit and args.rubric_audit.is_file() else None,
            realiad_root=args.realiad_root,
            variety_root=args.variety_root,
            relational_out_dir=args.relational_out_dir,
            out_jsonl=args.suite_jsonl,
            num_mcq=args.num_mcq,
            num_grounding=args.num_grounding,
            num_relational=args.num_relational,
            num_routing_per_view=args.num_routing_per_view,
            num_blind_repair_subset=args.num_blind_repair_subset,
            seed=args.seed,
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return 0
    if args.merge_shards:
        merge_and_score_shards(args)
        return 0
    if args.out is None:
        raise SystemExit("Specify --build-suite, --merge-shards, or --out for shard evaluation.")
    run_eval_shard(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
