"""Unit tests for tools/eval_v4_source_gate.py (pure CPU, mocked predictions)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tools.eval_v4_source_gate import (
    GateThresholds,
    compare_candidates,
    load_v4_source_dev_suite,
    main as gate_main,
    paired_cluster_bootstrap,
    render_comparison_markdown,
    run_worker_shard,
    score_v4_source_dev,
    _preparse_candidate,
)


# ---------------------------------------------------------------------------
# Synthetic `source_dev_v4`-Schema Fixture Builders (Strictly Dev Categories)
# ---------------------------------------------------------------------------

DEV_CATS = (
    "eraser",
    "fire_hood",
    "toothbrush",
    "flow_control_valve",
    "pneumatic_elbow",
    "suction_cup",
)


def _img_member(cat: str, is_anom: bool, idx: int) -> str:
    sub = "NG/HS" if is_anom else "OK"
    return f"{cat}/{sub}/S{idx:04d}/q_C1_img.jpg"


def _ref_member(cat: str, idx: int) -> str:
    return f"{cat}/OK/S{idx + 5000:04d}/r_C1_img.jpg"


def _make_fourway_group(
    group_id: str,
    axis: str,
    cat: str,
    base_idx: int,
    *,
    raw_axis_field: str | None = None,
) -> list[dict]:
    """Create a complete 4-image shared-option MCQ group covering A/B/C/D."""
    opts = {
        "A": "localized edge dent",
        "B": "linear surface scratch",
        "C": "missing corner chip",
        "D": "dark surface oil stain",
    }
    ax_val = raw_axis_field or axis
    ref_m = _ref_member(cat, base_idx)
    prompt = (
        "Image-1: <image>\nImage-2: <image>\n"
        f"Question ({ax_val}): Which option matches the query?\n"
        + "\n".join(f"{k}. {v}" for k, v in opts.items())
    )
    rows = []
    for offset, ans in enumerate("ABCD"):
        rows.append(
            {
                "id": f"{group_id}_{ans}",
                "axis": "fine_grained_mcq",
                "sub_axis": ax_val,
                "replay_task": ax_val,
                "task_bucket": "mcq",
                "mcq_axis": ax_val,
                "group_id": group_id,
                "group_size": 4,
                "replay_group_id": group_id,
                "replay_group_size": 4,
                "source": "Real-IAD",
                "source_split": "v3_source_dev",
                "category": cat,
                "source_categories": [cat],
                "model_input": {
                    "source": "Real-IAD",
                    "category": cat,
                    "image_path": None,
                    "image_member": _img_member(cat, True, base_idx + offset),
                    "ref_path": None,
                    "ref_member": ref_m,
                    "ref_image_paths": [],
                    "has_reference": True,
                    "user_turns": [prompt],
                },
                "ground_truth": {
                    "is_anomaly": True,
                    "defect_type": opts[ans],
                    "mcq_axis": ax_val,
                    "mcq_options": dict(opts),
                    "mcq_answer": ans,
                },
            }
        )
    return rows


def _make_standalone_mcq(item_id: str, axis: str, cat: str, idx: int, ans: str = "C") -> dict:
    opts = {"A": "top-left", "B": "top-right", "C": "bottom-left", "D": "bottom-right"}
    return {
        "id": item_id,
        "axis": "fine_grained_mcq",
        "sub_axis": axis,
        "replay_task": axis,
        "task_bucket": "mcq",
        "mcq_axis": axis,
        "group_id": None,
        "group_size": None,
        "source": "Real-IAD",
        "source_split": "v3_source_dev",
        "category": cat,
        "source_categories": [cat],
        "model_input": {
            "source": "Real-IAD",
            "category": cat,
            "image_path": None,
            "image_member": _img_member(cat, True, idx),
            "ref_path": None,
            "ref_member": _ref_member(cat, idx),
            "ref_image_paths": [],
            "has_reference": True,
            "user_turns": ["Image-1: <image>\nImage-2: <image>\nWhere is the defect?"],
        },
        "ground_truth": {
            "is_anomaly": True,
            "defect_type": "scratch",
            "mcq_axis": axis,
            "mcq_options": opts,
            "mcq_answer": ans,
        },
    }


def _make_swap_pair(pair_idx: int, *, is_anomaly: bool, cat: str | None = None, img_idx: int | None = None) -> list[dict]:
    c = cat or DEV_CATS[pair_idx % len(DEV_CATS)]
    u = img_idx if img_idx is not None else (1000 + pair_idx)
    spid = f"v4_dev_ad_pair_{pair_idx:04d}"
    im = _img_member(c, is_anomaly, u)
    rm = _ref_member(c, u)
    rows = []
    for order, (opt_a, opt_b) in (("AB", ("Yes", "No")), ("BA", ("No", "Yes"))):
        opts = {"A": opt_a, "B": opt_b}
        ans = ("A" if order == "AB" else "B") if is_anomaly else ("B" if order == "AB" else "A")
        rows.append(
            {
                "id": f"{spid}_{order}",
                "axis": "fine_grained_mcq",
                "sub_axis": "anomaly_det",
                "replay_task": "anomaly_det",
                "task_bucket": "mcq",
                "mcq_axis": "anomaly_det",
                "swap_pair_id": spid,
                "swap_order": order,
                "group_id": spid,
                "group_size": 2,
                "replay_group_id": spid,
                "replay_group_size": 2,
                "source": "Real-IAD",
                "source_split": "v3_source_dev",
                "category": c,
                "source_categories": [c],
                "model_input": {
                    "source": "Real-IAD",
                    "category": c,
                    "image_path": None,
                    "image_member": im,
                    "ref_path": None,
                    "ref_member": rm,
                    "ref_image_paths": [],
                    "has_reference": True,
                    "user_turns": [f"Image-1: <image>\nImage-2: <image>\nAnomaly?\nA. {opt_a}\nB. {opt_b}"],
                },
                "ground_truth": {
                    "is_anomaly": is_anomaly,
                    "defect_type": "scratch" if is_anomaly else "none",
                    "mcq_axis": "anomaly_det",
                    "mcq_options": opts,
                    "mcq_answer": ans,
                },
            }
        )
    return rows


def _make_grounding_item(
    idx: int,
    *,
    is_anomaly: bool,
    gt_boxes: list[list[float]] | None = None,
    area_pct: float = 1.5,
    cat: str | None = None,
    img_idx: int | None = None,
) -> dict:
    c = cat or DEV_CATS[idx % len(DEV_CATS)]
    u = img_idx if img_idx is not None else (2000 + idx)
    boxes = gt_boxes if gt_boxes is not None else ([[0.2, 0.2, 0.4, 0.4]] if is_anomaly else [])
    sa = "normal" if not is_anomaly else ("multibox" if len(boxes) > 1 else ("micro" if area_pct < 1.0 else "standard"))
    return {
        "id": f"dev_a2_ground_{sa}_{idx:04d}",
        "axis": "multibox_grounding",
        "sub_axis": sa,
        "task_bucket": "box",
        "source": "Real-IAD",
        "source_split": "v3_source_dev",
        "category": c,
        "source_categories": [c],
        "model_input": {
            "source": "Real-IAD",
            "category": c,
            "image_path": None,
            "image_member": _img_member(c, is_anomaly, u),
            "ref_path": None,
            "ref_member": _ref_member(c, u),
            "ref_image_paths": [],
            "has_reference": True,
            "user_turns": ["Image-1: <image>\nImage-2: <image>\nInspect and report Verdict and BBox."],
        },
        "ground_truth": {
            "is_anomaly": is_anomaly,
            "gt_boxes_norm": boxes,
            "area_pct": area_pct if is_anomaly else 0.0,
            "defect_type": "scratch" if is_anomaly else "none",
        },
    }


def _make_routing_item(
    idx: int,
    *,
    view: str,
    expected_action: str,
    is_anomaly: bool,
    cat: str | None = None,
    img_idx: int | None = None,
) -> dict:
    c = cat or DEV_CATS[idx % len(DEV_CATS)]
    u = img_idx if img_idx is not None else (3000 + idx)
    is_t2 = view.startswith("turn2_")
    turns = ["Image-1: <image>\nImage-2: <image>\nTurn 1 prompt."]
    if is_t2:
        turns.append("Turn 2 follow-up prompt.")
    exp_turn = None if expected_action == "NONE" else (2 if is_t2 else 1)
    return {
        "id": f"dev_a4_{view}_{expected_action.lower()}_{idx:04d}",
        "axis": "turn_independent_routing",
        "sub_axis": view,
        "task_bucket": "action",
        "source": "Real-IAD",
        "source_split": "v3_source_dev",
        "category": c,
        "source_categories": [c],
        "model_input": {
            "source": "Real-IAD",
            "category": c,
            "image_path": None,
            "image_member": _img_member(c, is_anomaly, u),
            "ref_path": None,
            "ref_member": _ref_member(c, u),
            "ref_image_paths": [],
            "has_reference": True,
            "user_turns": turns,
        },
        "ground_truth": {
            "routing_view": view,
            "expected_action": expected_action,
            "expected_trigger_turn": exp_turn,
            "is_anomaly": is_anomaly,
            "gt_boxes_norm": [[0.2, 0.2, 0.4, 0.4]] if is_anomaly else [],
        },
    }


def _make_logical_item(idx: int, *, ltype: str) -> dict:
    is_sham = (ltype == "renderer_matched_sham")
    return {
        "id": f"dev_a3_rel_{ltype}_{idx:04d}",
        "axis": "relational_logical",
        "sub_axis": ltype,
        "task_bucket": "logical",
        "source": "Real-IAD",
        "source_split": "v3_source_dev",
        "category": "relational_kit_2x2",
        "source_categories": ["eraser", "fire_hood", "toothbrush"],
        "model_input": {
            "source": "Real-IAD",
            "category": "relational_kit_2x2",
            "image_path": f"/tmp/fake_dev_rel_{idx:04d}.png",
            "image_member": None,
            "ref_path": None,
            "ref_member": None,
            "ref_image_paths": [f"/tmp/fake_dev_rel_ref_{idx:04d}.png"],
            "has_reference": True,
            "user_turns": ["Compare assembly against reference."],
        },
        "ground_truth": {
            "is_anomaly": not is_sham,
            "is_sham_control": is_sham,
            "logical_anomaly_type": ltype,
            "gt_boxes_norm": [] if is_sham else [[0.1, 0.1, 0.3, 0.3]],
        },
    }


def _perfect_prediction_for_item(it: dict) -> dict:
    ax = it["axis"]
    gt = it["ground_truth"]
    if ax == "fine_grained_mcq":
        turns = [f"Answer: {gt['mcq_answer']}"]
    elif ax == "multibox_grounding":
        if gt["is_anomaly"]:
            b_str = ", ".join(str(b) for b in gt["gt_boxes_norm"])
            turns = [f"Verdict: defective\nBBox: {b_str}"]
        else:
            turns = ["Verdict: normal\nBBox: none"]
    elif ax == "turn_independent_routing":
        act = gt["expected_action"]
        n_t = len(it["model_input"]["user_turns"])
        diag = "Verdict: defective\nBBox: [0.2, 0.2, 0.4, 0.4]" if gt["is_anomaly"] else "Verdict: normal\nBBox: none"
        if act == "NONE":
            turns = [diag] * n_t
        elif act == "REPAIR":
            tag = "[ACTION: REPAIR | region_id=1 | bbox=[0.2, 0.2, 0.4, 0.4]]\n<img>"
            turns = [tag] if n_t == 1 else [diag, tag]
        else:
            tag = '[ACTION: INJECT | bbox=[0.3, 0.3, 0.5, 0.5] | desc="scratch"]\n<img>'
            turns = [tag] if n_t == 1 else [diag, tag]
    elif ax == "relational_logical":
        if gt["is_anomaly"]:
            turns = ["Verdict: defective\nBBox: [0.1, 0.1, 0.3, 0.3]"]
        else:
            turns = ["Verdict: normal\nBBox: none"]
    else:
        raise ValueError(ax)
    return {"id": it["id"], "axis": it["axis"], "sub_axis": it["sub_axis"], "assistant_turns": turns}


def _build_full_mini_suite(
    *,
    n_anom_pairs: int = 10,
    n_norm_pairs: int = 10,
    n_ground_anom: int = 10,
    n_ground_norm: int = 8,
    n_repair: int = 10,
    n_inject: int = 10,
    n_none_def: int = 5,
    n_none_norm: int = 5,
    share_images_across_tasks: bool = False,
) -> list[dict]:
    items: list[dict] = []
    # 4-choice MCQ covering all 5 canonical axes (including raw aliases defect_cls / defect_desc)
    items.extend(_make_fourway_group("grp_analysis_0", "defect_analysis", "eraser", 10))
    items.extend(_make_fourway_group("grp_cls_0", "defect_classification", "fire_hood", 20, raw_axis_field="defect_cls"))
    items.extend(_make_fourway_group("grp_desc_0", "defect_description", "toothbrush", 30, raw_axis_field="defect_desc"))
    items.extend(_make_fourway_group("grp_struct_0", "object_structure_details", "suction_cup", 40))
    items.append(_make_standalone_mcq("mcq_loc_0", "defect_loc", "pneumatic_elbow", 50, ans="B"))
    items.append(_make_standalone_mcq("mcq_loc_1", "defect_loc", "flow_control_valve", 51, ans="D"))

    # Swap pairs
    for i in range(n_anom_pairs):
        items.extend(_make_swap_pair(i, is_anomaly=True, img_idx=1000 + i))
    for i in range(n_norm_pairs):
        items.extend(_make_swap_pair(n_anom_pairs + i, is_anomaly=False, img_idx=1500 + i))

    # Grounding (optionally reuse image_members from swap pairs to verify image_member clustering!)
    for i in range(n_ground_anom):
        img_u = (1000 + (i % n_anom_pairs)) if share_images_across_tasks else (2000 + i)
        cat = DEV_CATS[(i % n_anom_pairs) % len(DEV_CATS)] if share_images_across_tasks else None
        boxes = [[0.2, 0.2, 0.4, 0.4], [0.6, 0.6, 0.75, 0.75]] if i % 3 == 0 else [[0.2, 0.2, 0.4, 0.4]]
        area = 0.5 if i % 3 == 1 else 2.5
        items.append(_make_grounding_item(i, is_anomaly=True, gt_boxes=boxes, area_pct=area, cat=cat, img_idx=img_u))
    for i in range(n_ground_norm):
        img_u = (1500 + (i % n_norm_pairs)) if share_images_across_tasks else (2500 + i)
        cat = DEV_CATS[(n_anom_pairs + (i % n_norm_pairs)) % len(DEV_CATS)] if share_images_across_tasks else None
        items.append(_make_grounding_item(n_ground_anom + i, is_anomaly=False, cat=cat, img_idx=img_u))

    # Interactive Routing
    for i in range(n_repair):
        view = "turn1_direct_edit" if i % 2 == 0 else "turn2_followup_edit"
        items.append(_make_routing_item(i, view=view, expected_action="REPAIR", is_anomaly=True))
    for i in range(n_inject):
        view = "turn1_direct_edit" if i % 2 == 0 else "turn2_followup_edit"
        items.append(_make_routing_item(100 + i, view=view, expected_action="INJECT", is_anomaly=False))
    for i in range(n_none_def):
        view = "turn1_none" if i % 2 == 0 else "turn2_adv_hold"
        items.append(_make_routing_item(200 + i, view=view, expected_action="NONE", is_anomaly=True))
    for i in range(n_none_norm):
        view = "turn2_adv_hold" if i % 2 == 0 else "turn1_none"
        items.append(_make_routing_item(300 + i, view=view, expected_action="NONE", is_anomaly=False))

    # Relational / Logical
    items.append(_make_logical_item(0, ltype="missing_component"))
    items.append(_make_logical_item(1, ltype="extra_duplicate"))
    items.append(_make_logical_item(2, ltype="swapped_component"))
    items.append(_make_logical_item(3, ltype="misplaced_component"))
    items.append(_make_logical_item(4, ltype="renderer_matched_sham"))
    items.append(_make_logical_item(5, ltype="renderer_matched_sham"))
    return items


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestEvalV4SourceGate(unittest.TestCase):
    def test_ad_swap_pair_exact_arithmetic_positive_and_negative(self) -> None:
        # 10 anomaly pairs + 10 normal pairs
        suite = _build_full_mini_suite(n_anom_pairs=10, n_norm_pairs=10)
        preds = {it["id"]: _perfect_prediction_for_item(it) for it in suite}

        # Anomaly pairs 0..9:
        #   - Pair 0, 1: AB (Yes@A) wrong (answer B), BA (Yes@B) right (answer B) -> always_b=True, opposite_semantic=True
        #   - Pair 2: AB (Yes@A) right (A), BA (Yes@B) wrong (A) -> always_a=True, opposite_semantic=True
        #   => Yes@A = 8/10 = 0.80, Yes@B = 9/10 = 0.90, |B-A| = 0.10 (10.0 pp), sens = 17/20 = 0.85
        preds["v4_dev_ad_pair_0000_AB"]["assistant_turns"] = ["Answer: B"]
        preds["v4_dev_ad_pair_0001_AB"]["assistant_turns"] = ["Answer: B"]
        preds["v4_dev_ad_pair_0002_BA"]["assistant_turns"] = ["Answer: A"]

        # Normal pairs 10..19:
        #   - Pair 10: AB (No@B) right (B), BA (No@A) wrong (B) -> always_b=True, opposite_semantic=True
        #   - Pair 11: AB (No@B) wrong (A), BA (No@A) wrong (B) -> BOTH wrong, sem AB=yes, BA=yes -> consistent semantic!
        #   - Pair 12: AB (No@B) unparsed ("cannot tell"), BA (No@A) right (A) -> unparsed counts as inconsistent!
        #   => No@B (AB): 8/10 = 0.80 (pair 11 wrong, pair 12 unparsed)
        #   => No@A (BA): 8/10 = 0.80 (pair 10 wrong, pair 11 wrong)
        #   => |B-A| = 0.00 (0.0 pp), spec = 16/20 = 0.80
        preds["v4_dev_ad_pair_0010_BA"]["assistant_turns"] = ["Answer: B"]
        preds["v4_dev_ad_pair_0011_AB"]["assistant_turns"] = ["Answer: A"]
        preds["v4_dev_ad_pair_0011_BA"]["assistant_turns"] = ["Answer: B"]
        preds["v4_dev_ad_pair_0012_AB"]["assistant_turns"] = ["Unable to determine."]

        res = score_v4_source_dev(suite, list(preds.values()), require_complete=True)
        ad = res["ad_swap_audit"]

        self.assertEqual(ad["n_anom_pairs"], 10)
        self.assertEqual(ad["n_norm_pairs"], 10)
        self.assertAlmostEqual(ad["yes_at_a_recall"], 0.80, places=6)
        self.assertAlmostEqual(ad["yes_at_b_recall"], 0.90, places=6)
        self.assertAlmostEqual(ad["yes_order_gap"], 0.10, places=6)
        self.assertAlmostEqual(ad["yes_order_gap_pp"], 10.0, places=2)
        self.assertAlmostEqual(ad["sensitivity"], 0.85, places=6)

        self.assertAlmostEqual(ad["no_at_a_specificity"], 0.80, places=6)
        self.assertAlmostEqual(ad["no_at_b_specificity"], 0.80, places=6)
        self.assertAlmostEqual(ad["no_order_gap"], 0.0, places=6)
        self.assertAlmostEqual(ad["specificity"], 0.80, places=6)
        self.assertAlmostEqual(ad["balanced_acc"], 0.825, places=6)

        # Opposite semantic: pairs 0, 1, 2, 10 -> 4/20 = 0.20; unparsed pair 12 adds to inconsistent -> 5/20 = 0.25
        self.assertEqual(ad["opposite_semantic_pairs"], 4)
        self.assertEqual(ad["unparsed_pairs"], 1)
        self.assertEqual(ad["inconsistent_pairs"], 5)
        self.assertAlmostEqual(ad["strict_opposite_semantic_rate"], 0.20, places=6)
        self.assertAlmostEqual(ad["semantic_inconsistency_rate"], 0.25, places=6)

        # Always-B: pairs 0, 1 (anom) and pair 10 (norm)
        self.assertEqual(ad["always_b_anom_count"], 2)
        self.assertEqual(ad["always_b_norm_count"], 1)
        self.assertEqual(ad["always_b_total_count"], 3)
        self.assertEqual(ad["always_a_anom_count"], 1)

    def test_fixed_b_bias_and_single_class_cheat_detection(self) -> None:
        suite = _build_full_mini_suite(n_anom_pairs=8, n_norm_pairs=8)

        # 1. Fixed-B model (always outputs B on AD pairs)
        preds_fixed_b = {it["id"]: _perfect_prediction_for_item(it) for it in suite}
        for it in suite:
            if it.get("swap_pair_id"):
                preds_fixed_b[it["id"]]["assistant_turns"] = ["Answer: B"]
        res_b = score_v4_source_dev(suite, list(preds_fixed_b.values()), require_complete=True)
        ad_b = res_b["ad_swap_audit"]
        self.assertEqual(ad_b["always_b_anom_count"], 8)
        self.assertEqual(ad_b["always_b_norm_count"], 8)
        self.assertEqual(ad_b["always_b_total_count"], 16)
        self.assertAlmostEqual(ad_b["yes_at_a_recall"], 0.0)
        self.assertAlmostEqual(ad_b["yes_at_b_recall"], 1.0)
        self.assertAlmostEqual(ad_b["yes_order_gap"], 1.0)
        self.assertAlmostEqual(ad_b["no_at_a_specificity"], 0.0)
        self.assertAlmostEqual(ad_b["no_at_b_specificity"], 1.0)
        self.assertAlmostEqual(ad_b["no_order_gap"], 1.0)
        self.assertAlmostEqual(ad_b["semantic_inconsistency_rate"], 1.0)
        self.assertFalse(res_b["gates"]["checks"]["ad_yes_order_gap_le_3pp"]["passed"])
        self.assertFalse(res_b["gates"]["checks"]["ad_no_order_gap_le_3pp"]["passed"])
        self.assertFalse(res_b["gates"]["checks"]["ad_semantic_inconsistency_le_3pct"]["passed"])

        # 2. Always-Yes semantic cheat (AB -> A, BA -> B)
        preds_yes = {it["id"]: _perfect_prediction_for_item(it) for it in suite}
        for it in suite:
            if it.get("swap_pair_id"):
                ltr = "A" if it["swap_order"] == "AB" else "B"
                preds_yes[it["id"]]["assistant_turns"] = [f"Answer: {ltr}"]
        res_yes = score_v4_source_dev(suite, list(preds_yes.values()), require_complete=True)
        ad_y = res_yes["ad_swap_audit"]
        self.assertAlmostEqual(ad_y["yes_order_gap"], 0.0)
        self.assertAlmostEqual(ad_y["no_order_gap"], 0.0)
        self.assertAlmostEqual(ad_y["semantic_inconsistency_rate"], 0.0)
        self.assertAlmostEqual(ad_y["sensitivity"], 1.0)
        self.assertAlmostEqual(ad_y["specificity"], 0.0)
        self.assertAlmostEqual(ad_y["balanced_acc"], 0.5)
        self.assertTrue(ad_y["single_class_collapse_flag"])

    def test_four_choice_mcq_axes_canonicalization_and_group_all4_acc(self) -> None:
        suite = _build_full_mini_suite()
        preds = {it["id"]: _perfect_prediction_for_item(it) for it in suite}

        # Break 1 question in grp_cls_0 (raw axis "defect_cls" -> canonical "defect_classification")
        preds["grp_cls_0_C"]["assistant_turns"] = ["Answer: A"]
        # Break 2 questions in grp_struct_0 (object_structure_details)
        preds["grp_struct_0_A"]["assistant_turns"] = ["Answer: D"]
        preds["grp_struct_0_B"]["assistant_turns"] = ["Unparseable text"]
        # Break 1 standalone defect_loc question
        preds["mcq_loc_0"]["assistant_turns"] = ["Answer: A"]

        res = score_v4_source_dev(suite, list(preds.values()), require_complete=True)
        fc = res["four_choice_mcq"]

        # Total 4-choice = 4*4 + 2 = 18; wrong = 4 -> 14/18
        self.assertEqual(fc["total"], 18)
        self.assertEqual(fc["correct"], 14)
        self.assertAlmostEqual(fc["overall_acc"], round(14 / 18, 4), places=4)
        self.assertEqual(fc["unparsed_count"], 1)

        # Canonical axes populated properly
        self.assertAlmostEqual(fc["per_axis"]["defect_analysis"]["acc"], 1.0)
        self.assertAlmostEqual(fc["per_axis"]["defect_classification"]["acc"], 0.75)
        self.assertAlmostEqual(fc["per_axis"]["defect_description"]["acc"], 1.0)
        self.assertAlmostEqual(fc["per_axis"]["object_structure_details"]["acc"], 0.5)
        self.assertAlmostEqual(fc["per_axis"]["defect_loc"]["acc"], 0.5)

        # 4 complete 4-image groups: analysis & description all-4 right, cls & struct failed -> 2/4 = 0.50
        self.assertEqual(fc["num_4way_groups"], 4)
        self.assertEqual(fc["num_group_all4_correct"], 2)
        self.assertAlmostEqual(fc["group_all4_acc"], 0.5)
        self.assertAlmostEqual(fc["group_all4_by_axis"]["defect_classification"]["group_all4_acc"], 0.0)
        self.assertAlmostEqual(fc["group_all4_by_axis"]["defect_description"]["group_all4_acc"], 1.0)

    def test_grounding_redundant_boxes_and_routing_repair_valid_box_and_none_breakdown(self) -> None:
        suite = _build_full_mini_suite(
            n_ground_anom=4,
            n_ground_norm=4,
            n_repair=5,
            n_inject=4,
            n_none_def=3,
            n_none_norm=3,
        )
        preds = {it["id"]: _perfect_prediction_for_item(it) for it in suite}

        # Grounding redundant box test:
        # Anom item 1 (1 GT box) predicts 3 boxes -> 2 redundant boxes
        anom_g = [it for it in suite if it["axis"] == "multibox_grounding" and it["ground_truth"]["is_anomaly"]]
        norm_g = [it for it in suite if it["axis"] == "multibox_grounding" and not it["ground_truth"]["is_anomaly"]]
        preds[anom_g[1]["id"]]["assistant_turns"] = [
            "Verdict: defective\nBBox: [0.2, 0.2, 0.4, 0.4], [0.5, 0.5, 0.6, 0.6], [0.7, 0.7, 0.8, 0.8]"
        ]
        # Normal item 0 (0 GT box) predicts 2 false boxes -> 2 redundant boxes; normal_zero_box_rate = 3/4 = 0.75
        preds[norm_g[0]["id"]]["assistant_turns"] = [
            "Verdict: defective\nBBox: [0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4]"
        ]

        # Routing REPAIR valid-box test (5 REPAIR items):
        rep_items = [it for it in suite if it["axis"] == "turn_independent_routing" and it["ground_truth"]["expected_action"] == "REPAIR"]
        # rep 0: valid box (kept perfect)
        # rep 1: missing bbox parameter!
        n_t1 = len(rep_items[1]["model_input"]["user_turns"])
        preds[rep_items[1]["id"]]["assistant_turns"] = (
            ["Verdict: defective", "[ACTION: REPAIR | region_id=1]\n<img>"] if n_t1 == 2 else ["[ACTION: REPAIR | region_id=1]\n<img>"]
        )
        # rep 2: reversed coordinates x1 > x2 -> INVALID!
        n_t2 = len(rep_items[2]["model_input"]["user_turns"])
        preds[rep_items[2]["id"]]["assistant_turns"] = (
            ["Verdict: defective", "[ACTION: REPAIR | region_id=1 | bbox=[0.8, 0.2, 0.3, 0.5]]\n<img>"]
            if n_t2 == 2
            else ["[ACTION: REPAIR | region_id=1 | bbox=[0.8, 0.2, 0.3, 0.5]]\n<img>"]
        )
        # rep 3: out-of-range coordinates > 1.0 -> INVALID!
        n_t3 = len(rep_items[3]["model_input"]["user_turns"])
        preds[rep_items[3]["id"]]["assistant_turns"] = (
            ["Verdict: defective", "[ACTION: REPAIR | region_id=1 | bbox=[0.1, 0.2, 1.4, 0.5]]\n<img>"]
            if n_t3 == 2
            else ["[ACTION: REPAIR | region_id=1 | bbox=[0.1, 0.2, 1.4, 0.5]]\n<img>"]
        )
        # rep 4: zero-width degenerate box -> INVALID!
        n_t4 = len(rep_items[4]["model_input"]["user_turns"])
        preds[rep_items[4]["id"]]["assistant_turns"] = (
            ["Verdict: defective", "[ACTION: REPAIR | region_id=1 | bbox=[0.2, 0.2, 0.2, 0.5]]\n<img>"]
            if n_t4 == 2
            else ["[ACTION: REPAIR | region_id=1 | bbox=[0.2, 0.2, 0.2, 0.5]]\n<img>"]
        )

        # NONE false <img> trigger breakdown:
        # Defective diagnostic-only NONE item 0 triggers REPAIR <img>; normal hold NONE item 0 emits spurious <img> on turn 1
        none_def = [
            it for it in suite
            if it["axis"] == "turn_independent_routing"
            and it["ground_truth"]["expected_action"] == "NONE"
            and it["ground_truth"]["is_anomaly"]
        ]
        none_norm = [
            it for it in suite
            if it["axis"] == "turn_independent_routing"
            and it["ground_truth"]["expected_action"] == "NONE"
            and not it["ground_truth"]["is_anomaly"]
        ]
        preds[none_def[0]["id"]]["assistant_turns"][-1] = "[ACTION: REPAIR | region_id=1 | bbox=[0.2, 0.2, 0.4, 0.4]]\n<img>"
        preds[none_norm[0]["id"]]["assistant_turns"][0] = "Verdict: normal\n<img>"

        res = score_v4_source_dev(suite, list(preds.values()), require_complete=True)
        gr = res["grounding"]
        rt = res["interactive_routing"]

        # Grounding redundant box mean: (2 + 2) / 8 = 0.5; anom redundant = 2/4 = 0.5; norm false = 2/4 = 0.5
        self.assertAlmostEqual(gr["normal_zero_box_rate"], 0.75)
        self.assertAlmostEqual(gr["mean_redundant_boxes"], 0.5)
        self.assertAlmostEqual(gr["anom_mean_redundant_boxes"], 0.5)
        self.assertAlmostEqual(gr["norm_mean_false_boxes"], 0.5)

        # Routing REPAIR: all 5 fired REPAIR tag, but ONLY 1/5 (20%) has strictly valid normalized boxes!
        self.assertEqual(rt["repair_total"], 5)
        self.assertEqual(rt["repair_action_correct_count"], 5)
        self.assertEqual(rt["repair_valid_box_count"], 1)
        self.assertEqual(rt["repair_missing_or_invalid_box_count"], 4)
        self.assertAlmostEqual(rt["repair_valid_box_rate"], 0.2)
        self.assertFalse(res["gates"]["checks"]["routing_repair_valid_box_ge_90pct"]["passed"])

        # NONE false trigger count = 2 (1 defective diagnostic-only + 1 normal adversarial-hold)
        self.assertEqual(rt["none_false_img_trigger_count"], 2)
        self.assertEqual(rt["none_breakdown"]["defective_diagnostic_only"]["total"], 3)
        self.assertEqual(rt["none_breakdown"]["defective_diagnostic_only"]["false_img_trigger_count"], 1)
        self.assertEqual(rt["none_breakdown"]["normal_adversarial_hold"]["total"], 3)
        self.assertEqual(rt["none_breakdown"]["normal_adversarial_hold"]["false_img_trigger_count"], 1)
        self.assertFalse(res["gates"]["checks"]["routing_none_false_img_eq_0"]["passed"])

    def test_gate_exact_pass_fail_boundaries(self) -> None:
        # 100 anom pairs, 100 norm pairs, 100 grounding anom, 100 grounding norm, 20 repair, 20 inject, 20 none
        suite = _build_full_mini_suite(
            n_anom_pairs=100,
            n_norm_pairs=100,
            n_ground_anom=100,
            n_ground_norm=100,
            n_repair=20,
            n_inject=20,
            n_none_def=10,
            n_none_norm=10,
        )

        # Construct predictions sitting RIGHT ON all 8 PASS boundaries:
        # - AD Yes |B-A| = 3/100 = 0.03 (3 pairs: AB wrong, BA right)
        # - AD No  |B-A| = 3/100 = 0.03 (3 pairs: BA wrong, AB right)
        # - AD Semantic Inconsistency = 6/200 = 0.03 (EXACTLY 3.0%!)
        # - Grounding ACC@0.5 = 58/100 = 0.58 (EXACTLY 58%!)
        # - Grounding Normal Zero-Box = 75/100 = 0.75 (EXACTLY 75%!)
        # - Routing macro-F1 = 1.00 (>= 93%)
        # - REPAIR Valid-Box = 18/20 = 0.90 (EXACTLY 90%!)
        # - NONE False <img> = 0 (EXACTLY 0!)
        preds = {it["id"]: _perfect_prediction_for_item(it) for it in suite}
        for i in range(3):
            preds[f"v4_dev_ad_pair_{i:04d}_AB"]["assistant_turns"] = ["Answer: B"]
        for i in range(100, 103):
            preds[f"v4_dev_ad_pair_{i:04d}_BA"]["assistant_turns"] = ["Answer: B"]

        anom_g = [it for it in suite if it["axis"] == "multibox_grounding" and it["ground_truth"]["is_anomaly"]]
        for it in anom_g[58:]:
            preds[it["id"]]["assistant_turns"] = ["Verdict: normal\nBBox: none"]
        norm_g = [it for it in suite if it["axis"] == "multibox_grounding" and not it["ground_truth"]["is_anomaly"]]
        for it in norm_g[75:]:
            preds[it["id"]]["assistant_turns"] = ["Verdict: defective\nBBox: [0.1, 0.1, 0.2, 0.2]"]

        rep_items = [it for it in suite if it["axis"] == "turn_independent_routing" and it["ground_truth"]["expected_action"] == "REPAIR"]
        for it in rep_items[18:]:
            n_t = len(it["model_input"]["user_turns"])
            preds[it["id"]]["assistant_turns"] = (
                ["Verdict: defective", "[ACTION: REPAIR | region_id=1]\n<img>"] if n_t == 2 else ["[ACTION: REPAIR | region_id=1]\n<img>"]
            )

        res_pass = score_v4_source_dev(suite, list(preds.values()), require_complete=True)
        self.assertTrue(res_pass["gates"]["all_passed"], msg=f"Unexpected failures: {res_pass['gates']['failed_gates']}")
        self.assertEqual(res_pass["gates"]["num_passed"], 8)

        # Now nudge EACH gate just 1 item across the FAIL boundary and verify exact failure!
        # 1) AD Yes |B-A| = 4/100 = 0.04 & inconsistency = 7/200 = 0.035
        preds_f1 = {k: {**v, "assistant_turns": list(v["assistant_turns"])} for k, v in preds.items()}
        preds_f1["v4_dev_ad_pair_0003_AB"]["assistant_turns"] = ["Answer: B"]
        r1 = score_v4_source_dev(suite, list(preds_f1.values()), require_complete=True)
        self.assertFalse(r1["gates"]["all_passed"])
        self.assertFalse(r1["gates"]["checks"]["ad_yes_order_gap_le_3pp"]["passed"])
        self.assertFalse(r1["gates"]["checks"]["ad_semantic_inconsistency_le_3pct"]["passed"])

        # 2) Grounding ACC@0.5 = 57/100 = 0.57
        preds_f2 = {k: {**v, "assistant_turns": list(v["assistant_turns"])} for k, v in preds.items()}
        preds_f2[anom_g[57]["id"]]["assistant_turns"] = ["Verdict: normal\nBBox: none"]
        r2 = score_v4_source_dev(suite, list(preds_f2.values()), require_complete=True)
        self.assertFalse(r2["gates"]["checks"]["grounding_acc_at_05_ge_58pct"]["passed"])

        # 3) Normal zero-box = 74/100 = 0.74
        preds_f3 = {k: {**v, "assistant_turns": list(v["assistant_turns"])} for k, v in preds.items()}
        preds_f3[norm_g[74]["id"]]["assistant_turns"] = ["Verdict: defective\nBBox: [0.1, 0.1, 0.2, 0.2]"]
        r3 = score_v4_source_dev(suite, list(preds_f3.values()), require_complete=True)
        self.assertFalse(r3["gates"]["checks"]["grounding_normal_zero_box_ge_75pct"]["passed"])

        # 4) REPAIR valid box = 17/20 = 0.85
        preds_f4 = {k: {**v, "assistant_turns": list(v["assistant_turns"])} for k, v in preds.items()}
        n_t = len(rep_items[17]["model_input"]["user_turns"])
        preds_f4[rep_items[17]["id"]]["assistant_turns"] = (
            ["Verdict: defective", "[ACTION: REPAIR | region_id=1]\n<img>"] if n_t == 2 else ["[ACTION: REPAIR | region_id=1]\n<img>"]
        )
        r4 = score_v4_source_dev(suite, list(preds_f4.values()), require_complete=True)
        self.assertFalse(r4["gates"]["checks"]["routing_repair_valid_box_ge_90pct"]["passed"])

        # 5) Routing macro-F1 < 0.93 (break 5 INJECT actions -> INJECT recall=15/20, F1=0.857, macro-F1 < 0.93)
        preds_f5 = {k: {**v, "assistant_turns": list(v["assistant_turns"])} for k, v in preds.items()}
        inj_items = [it for it in suite if it["axis"] == "turn_independent_routing" and it["ground_truth"]["expected_action"] == "INJECT"]
        for it in inj_items[:5]:
            preds_f5[it["id"]]["assistant_turns"] = ["Verdict: normal\nBBox: none"] * len(it["model_input"]["user_turns"])
        r5 = score_v4_source_dev(suite, list(preds_f5.values()), require_complete=True)
        self.assertFalse(r5["gates"]["checks"]["routing_macro_f1_ge_93pct"]["passed"])

        # 6) NONE false <img> = 1
        preds_f6 = {k: {**v, "assistant_turns": list(v["assistant_turns"])} for k, v in preds.items()}
        none_items = [it for it in suite if it["axis"] == "turn_independent_routing" and it["ground_truth"]["expected_action"] == "NONE"]
        preds_f6[none_items[0]["id"]]["assistant_turns"][-1] = "Verdict: normal\n<img>"
        r6 = score_v4_source_dev(suite, list(preds_f6.values()), require_complete=True)
        self.assertFalse(r6["gates"]["checks"]["routing_none_false_img_eq_0"]["passed"])

    def test_compare_ranking_bootstrap_image_member_clustering_and_cli(self) -> None:
        # Share image_members across swap pairs & grounding to test clustering strictly by image_member!
        suite = _build_full_mini_suite(
            n_anom_pairs=20,
            n_norm_pairs=20,
            n_ground_anom=20,
            n_ground_norm=20,
            n_repair=10,
            n_inject=10,
            n_none_def=5,
            n_none_norm=5,
            share_images_across_tasks=True,
        )

        # Verify expected number of unique image_member/image_path clusters < total rows
        expected_clusters = {
            (it["model_input"].get("image_member") or it["model_input"].get("image_path") or it["id"])
            for it in suite
        }
        self.assertLess(len(expected_clusters), len(suite))

        def _clone_perfect() -> dict[str, dict]:
            return {it["id"]: _perfect_prediction_for_item(it) for it in suite}

        # Base: poor grounding (30% ACC@0.5) + moderate routing
        p_base = _clone_perfect()
        anom_g = [it for it in suite if it["axis"] == "multibox_grounding" and it["ground_truth"]["is_anomaly"]]
        for it in anom_g[6:]:
            p_base[it["id"]]["assistant_turns"] = ["Verdict: normal\nBBox: none"]

        # s300: strong grounding & routing, but severe fixed-B AD swap bias (100% inconsistency)
        p_s300 = _clone_perfect()
        for it in suite:
            if it.get("swap_pair_id"):
                p_s300[it["id"]]["assistant_turns"] = ["Answer: B"]

        # s64: passes ALL 8 gates, 80% grounding ACC@0.5
        p_s64 = _clone_perfect()
        for it in anom_g[16:]:
            p_s64[it["id"]]["assistant_turns"] = ["Verdict: normal\nBBox: none"]

        # s96: passes ALL 8 gates, 100% across the board -> should rank #1
        p_s96 = _clone_perfect()

        # s128: high accuracy everywhere EXCEPT 1 NONE false <img> trigger -> FAILS gate, MUST rank below s64!
        p_s128 = _clone_perfect()
        none_it = next(it for it in suite if it["axis"] == "turn_independent_routing" and it["ground_truth"]["expected_action"] == "NONE")
        p_s128[none_it["id"]]["assistant_turns"][-1] = "Verdict: normal\n<img>"

        comp = compare_candidates(
            suite,
            {
                "Base": list(p_base.values()),
                "s300": list(p_s300.values()),
                "s64": list(p_s64.values()),
                "s96": list(p_s96.values()),
                "s128": list(p_s128.values()),
            },
            n_bootstrap=300,
            seed=123,
            require_complete=True,
        )

        # Ranking & recommendation assertions
        self.assertEqual(comp["recommended_candidate"], "s96")
        ranked_names = [e["name"] for e in comp["ranking"]]
        self.assertEqual(ranked_names[0], "s96")
        self.assertEqual(ranked_names[1], "s64")
        # s128 failed 1 gate so it must rank below both all-pass candidates
        self.assertGreater(ranked_names.index("s128"), ranked_names.index("s64"))

        # Cluster bootstrap metadata & CI sanity
        self.assertEqual(comp["bootstrap_meta"]["cluster_key_field"], "image_member")
        self.assertEqual(comp["bootstrap_meta"]["n_clusters"], len(expected_clusters))
        self.assertEqual(comp["reference_s300"], "s300")
        self.assertEqual(comp["reference_base"], "Base")

        # s96 vs s300: AD semantic inconsistency delta == -1.0 with tight CI [-1.0, -1.0]
        inc_vs_s300 = comp["comparisons_vs_s300"]["s96"]["metrics"]["ad_semantic_inconsistency_rate"]
        self.assertAlmostEqual(inc_vs_s300["delta"], -1.0, places=6)
        self.assertAlmostEqual(inc_vs_s300["ci_low"], -1.0, places=6)
        self.assertAlmostEqual(inc_vs_s300["ci_high"], -1.0, places=6)

        # s96 vs Base: grounding ACC@0.5 delta == +0.70, CI lower bound > 0
        acc_vs_base = comp["comparisons_vs_base"]["s96"]["metrics"]["grounding_acc_at_05"]
        self.assertAlmostEqual(acc_vs_base["delta"], 0.70, places=6)
        self.assertGreater(acc_vs_base["ci_low"], 0.0)

        # Self-comparison bootstrap must give exact 0 delta & [0, 0] CI, and determinism across seeds
        parsed_96 = _preparse_candidate(suite, list(p_s96.values()), require_complete=True)
        self_boot = paired_cluster_bootstrap(parsed_96, parsed_96, n_bootstrap=200, seed=7)
        for m_info in self_boot["metrics"].values():
            if m_info["delta"] is not None:
                self.assertEqual(m_info["delta"], 0.0)
                self.assertEqual(m_info["ci_low"], 0.0)
                self.assertEqual(m_info["ci_high"], 0.0)

        # End-to-end CLI test for `--score-only` and `--compare`
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            suite_p = root / "source_dev_v4.jsonl"
            suite_p.write_text("".join(json.dumps(r) + "\n" for r in suite), encoding="utf-8")

            for name, pred_map in (("Base", p_base), ("s300", p_s300), ("s64", p_s64), ("s96", p_s96)):
                d = root / name
                d.mkdir()
                # Write as two shards to test automatic shard discovery in directory mode!
                rows = list(pred_map.values())
                (d / "shard_00.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[0::2]), encoding="utf-8")
                (d / "shard_01.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[1::2]), encoding="utf-8")

            # --score-only CLI
            rc_score = gate_main(
                [
                    "--suite-jsonl",
                    str(suite_p),
                    "--score-only",
                    "--output-dir",
                    str(root / "s96"),
                    "--model-tag",
                    "s96",
                ]
            )
            self.assertEqual(rc_score, 0)
            s96_summary = json.loads((root / "s96" / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(s96_summary["gates"]["all_passed"])
            self.assertTrue((root / "s96" / "summary.md").is_file())

            # --compare CLI
            out_json = root / "compare.json"
            out_md = root / "compare.md"
            rc_cmp = gate_main(
                [
                    "--suite-jsonl",
                    str(suite_p),
                    "--compare",
                    f"Base={root / 'Base'}",
                    f"s300={root / 's300'}",
                    f"s64={root / 's64'}",
                    f"s96={root / 's96'}",
                    "--n-bootstrap",
                    "200",
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ]
            )
            self.assertEqual(rc_cmp, 0)
            loaded_cmp = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded_cmp["recommended_candidate"], "s96")
            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("Source-Dev Gate PASS/FAIL Matrix", md_text)
            self.assertIn("Deltas vs s300", md_text)
            self.assertIn("Deltas vs Base", md_text)

    def test_sharded_worker_per_record_atomic_write_and_crash_resume(self) -> None:
        suite = _build_full_mini_suite(
            n_anom_pairs=4,
            n_norm_pairs=4,
            n_ground_anom=4,
            n_ground_norm=4,
            n_repair=4,
            n_inject=4,
            n_none_def=2,
            n_none_norm=2,
        )
        perfect_by_id = {it["id"]: _perfect_prediction_for_item(it) for it in suite}

        class _DummyLoader:
            def load_item_images(self, _mi):
                return ["fake_ref", "fake_query"], 1

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            suite_p = root / "source_dev_v4.jsonl"
            suite_p.write_text("".join(json.dumps(r) + "\n" for r in suite), encoding="utf-8")

            # Simulate crash on rank 0 after 3 items are atomically written
            shard0_items = suite[0::2]
            cursor = {"i": 0, "done_ids": []}

            def _gen_crash(**kwargs):
                if cursor["i"] >= 3:
                    raise RuntimeError("Simulated preemption after 3 items")
                it = shard0_items[cursor["i"]]
                t_idx = len(kwargs["history"])
                resp = perfect_by_id[it["id"]]["assistant_turns"][t_idx]
                if t_idx + 1 == len(it["model_input"]["user_turns"]):
                    cursor["done_ids"].append(it["id"])
                    cursor["i"] += 1
                return resp, None, None

            shard0 = root / "shard_00.jsonl"
            with self.assertRaises(RuntimeError):
                run_worker_shard(
                    suite_jsonl=suite_p,
                    shard_out=shard0,
                    rank=0,
                    world_size=2,
                    evaluator_override=object(),
                    image_loader_override=_DummyLoader(),
                    generate_fn_override=_gen_crash,
                )

            # Exactly 3 valid atomic lines persisted before crash
            persisted = [json.loads(l) for l in shard0.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual([r["id"] for r in persisted], [it["id"] for it in shard0_items[:3]])

            # Inject a truncated/corrupt tail line to simulate partial disk write
            with shard0.open("a", encoding="utf-8") as fh:
                fh.write('{"id": "corrupted_half_line", "assistant_turns": ["unterminated\n')

            # Resume rank 0: MUST skip the first 3 completed items and only generate remaining items!
            remaining_expected = shard0_items[3:]
            resumed_cursor = {"i": 0, "generated_ids": []}

            def _gen_resume(**kwargs):
                it = remaining_expected[resumed_cursor["i"]]
                t_idx = len(kwargs["history"])
                resp = perfect_by_id[it["id"]]["assistant_turns"][t_idx]
                if t_idx + 1 == len(it["model_input"]["user_turns"]):
                    resumed_cursor["generated_ids"].append(it["id"])
                    resumed_cursor["i"] += 1
                return resp, None, None

            out0 = run_worker_shard(
                suite_jsonl=suite_p,
                shard_out=shard0,
                rank=0,
                world_size=2,
                evaluator_override=object(),
                image_loader_override=_DummyLoader(),
                generate_fn_override=_gen_resume,
            )
            self.assertEqual(len(out0), len(shard0_items))
            self.assertEqual(resumed_cursor["generated_ids"], [it["id"] for it in remaining_expected])

            # Re-running completed shard 0 must do ZERO generations (and skip model load!)
            called_again = {"count": 0}

            def _gen_fail_if_called(**kwargs):
                called_again["count"] += 1
                raise AssertionError("Should not generate on completed shard")

            out0_cached = run_worker_shard(
                suite_jsonl=suite_p,
                shard_out=shard0,
                rank=0,
                world_size=2,
                evaluator_override=None,  # Proves model is NOT loaded when shard is complete!
                image_loader_override=_DummyLoader(),
                generate_fn_override=_gen_fail_if_called,
            )
            self.assertEqual(called_again["count"], 0)
            self.assertEqual(len(out0_cached), len(shard0_items))

            # Run rank 1 cleanly and verify combined score is 100% PASS
            shard1_items = suite[1::2]
            c1 = {"i": 0}

            def _gen_rank1(**kwargs):
                it = shard1_items[c1["i"]]
                t_idx = len(kwargs["history"])
                resp = perfect_by_id[it["id"]]["assistant_turns"][t_idx]
                if t_idx + 1 == len(it["model_input"]["user_turns"]):
                    c1["i"] += 1
                return resp, None, None

            shard1 = root / "shard_01.jsonl"
            out1 = run_worker_shard(
                suite_jsonl=suite_p,
                shard_out=shard1,
                rank=1,
                world_size=2,
                evaluator_override=object(),
                image_loader_override=_DummyLoader(),
                generate_fn_override=_gen_rank1,
            )
            res = score_v4_source_dev(suite, out0 + out1, require_complete=True)
            self.assertTrue(res["gates"]["all_passed"])
            self.assertAlmostEqual(res["relational_logical"]["balanced_logical_acc"], 1.0)
            self.assertAlmostEqual(res["relational_logical"]["anom_acc_at_05"], 1.0)

    def test_rejects_train_or_heldout_leakage(self) -> None:
        bad_row = _make_grounding_item(0, is_anomaly=True, cat="bottle_cap")  # train category, NOT dev!
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "leaky.jsonl"
            p.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
            with self.assertRaises(PermissionError):
                load_v4_source_dev_suite(p)


if __name__ == "__main__":
    unittest.main()
