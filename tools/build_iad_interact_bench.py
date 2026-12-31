#!/usr/bin/env python3
"""IAD-InteractBench: Held-Out Interactive Multi-Turn Composite Benchmark Builder & Deterministic Evaluator.

Builds and deterministically evaluates a 240-episode held-out interactive benchmark across
MVTec-AD, VisA, MVTec-LOCO, and GoodsAD (default 60 episodes/dataset × 4 datasets = 240 episodes,
zero unpacking directly from `MMAD/*.zip`) with **ZERO preset `task_type` flags exposed to the model**.

Every episode cleanly separates:
  - `model_input`: ONLY natural-language user turns + `[Normal Reference, Query]` image references
    (strictly NO `workflow`, `task_type`, or `expected_action` hints!).
  - `eval_ground_truth`: exact multi-instance boxes, masks, expected verdicts, expected implicit
    action (`NONE` | `REPAIR` | `INJECT`, triggered by `[ACTION: REPAIR|INJECT | ...]\n<img>` with
    SenseNova native `<img>` token ID `151670`), target regions, and defect keywords.

Four interactive workflows (balanced 15 per workflow per dataset = 60 per workflow):
  - Workflow A (`workflow_a_inspect_followup`):
      Turn 1 open localization/diagnosis -> Turn 2 specular-glare check / adversarial flip challenge / severity probe.
  - Workflow B (`workflow_b_localize_repair`):
      Turn 1 natural defect localization -> Turn 2 context-conditioned targeted repair
      (`[ACTION: REPAIR | region_id=1 | bbox=[x1, y1, x2, y2]]\n<img>`).
      Deterministically scores routing accuracy, Turn-2 target-box IoU, GT-mask interior delta,
      and mask-exterior background preservation PSNR (dB).
  - Workflow C (`workflow_c_verify_inject`):
      Turn 1 normal verification & material identification -> Turn 2 context-aware controllable
      defect synthesis in a specified region (`[ACTION: INJECT | bbox=[x1, y1, x2, y2] | desc="..."]\n<img>`).
      Deterministically scores routing accuracy, region alignment IoU, prompt-keyword compliance,
      and in-vs-out edit localization.
  - Workflow D (`workflow_d_freeform_routing`):
      Free-form natural-language instructions mixing detection, localization, adversarial refusal,
      repair, and synthesis with NO preset task flags to benchmark end-to-end implicit routing.

Strictly enforces `--allow-heldout-final` before touching MVTec-AD / VisA / MVTec-LOCO / GoodsAD.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from iadu.eval.open_bench import (
    assert_heldout_allowed,
    extract_bboxes,
    has_unclosed_think,
    match_boxes_one_to_one,
    rasterized_union_iou,
    score_normal_refusal,
    strip_think_tags,
)
from tools.build_dual_mode_groundiad import extract_multi_component_boxes
from tools.eval_heldout_suite import DEFAULT_MMAD_DIR, HELD_OUT_ZIPS, ZipSample, load_heldout_zip
from tools.synth_privileged_deep_groundiad import parse_action_tags, strip_action_tags


WORKFLOW_NAMES: tuple[str, ...] = (
    "workflow_a_inspect_followup",
    "workflow_b_localize_repair",
    "workflow_c_verify_inject",
    "workflow_d_freeform_routing",
)

SYNTH_DEFECT_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("fine surface scratch", ("scratch", "linear", "scuff", "groove", "mark")),
    ("localized dark oil stain", ("stain", "oil", "smudge", "discoloration", "residue")),
    ("small chipped dent", ("chip", "dent", "pit", "nick", "cavity", "notch")),
    ("foreign contamination speck", ("contamination", "foreign", "debris", "speck", "particle")),
)


# ---------------------------------------------------------------------------
# 1. Zip Image & Multi-Mask Geometry Helpers
# ---------------------------------------------------------------------------

def _read_zip_rgb(zf: zipfile.ZipFile, member: str) -> Image.Image:
    with Image.open(io.BytesIO(zf.read(member))) as im:
        return im.convert("RGB")


def _read_zip_union_mask(zf: zipfile.ZipFile, mask_members: Sequence[str], fallback_hw: tuple[int, int]) -> np.ndarray:
    h, w = fallback_hw
    if not mask_members:
        return np.zeros((h, w), dtype=np.uint8)
    union = np.zeros((h, w), dtype=np.uint8)
    for mm in mask_members:
        with Image.open(io.BytesIO(zf.read(mm))) as im:
            arr = np.asarray(im.convert("L"), dtype=np.uint8)
        if arr.shape != (h, w):
            arr = np.asarray(Image.fromarray(arr).resize((w, h), Image.NEAREST), dtype=np.uint8)
        union = np.maximum(union, arr)
    return union


def _box_quadrant(box: Sequence[float]) -> str:
    cx = 0.5 * (float(box[0]) + float(box[2]))
    cy = 0.5 * (float(box[1]) + float(box[3]))
    row = "top" if cy < 1.0 / 3.0 else ("bottom" if cy > 2.0 / 3.0 else "middle")
    col = "left" if cx < 1.0 / 3.0 else ("right" if cx > 2.0 / 3.0 else "center")
    return "center" if (row == "middle" and col == "center") else f"{row}-{col}"


def _choose_clean_distractor_quadrant(gt_boxes: Sequence[Sequence[float]], rng: random.Random) -> str:
    all_quads = [
        "top-left", "top-center", "top-right",
        "middle-left", "center", "middle-right",
        "bottom-left", "bottom-center", "bottom-right",
    ]
    occupied = {_box_quadrant(b) for b in gt_boxes}
    free = [q for q in all_quads if q not in occupied]
    return rng.choice(free if free else all_quads)


def _sample_on_object_target_box(img: Image.Image, rng: random.Random) -> list[float]:
    """Sample a plausible normalized target box inside the central foreground area of `img`."""
    cx = rng.uniform(0.32, 0.68)
    cy = rng.uniform(0.32, 0.68)
    bw = rng.uniform(0.10, 0.22)
    bh = rng.uniform(0.08, 0.20)
    return [
        round(max(0.08, cx - bw / 2.0), 4),
        round(max(0.08, cy - bh / 2.0), 4),
        round(min(0.92, cx + bw / 2.0), 4),
        round(min(0.92, cy + bh / 2.0), 4),
    ]


# ---------------------------------------------------------------------------
# 2. Episode Constructors for Workflows A, B, C, D (Zero Task Flag Leakage!)
# ---------------------------------------------------------------------------

def _make_episode(
    ep_id: str,
    workflow: str,
    sample: ZipSample,
    ref_sample: ZipSample,
    width: int,
    height: int,
    gt_boxes: list[list[float]],
    user_turns: list[str],
    expected_t1_verdict: str,
    expected_t2_verdict: str | None,
    expected_action: str,
    expected_action_boxes: list[list[float]],
    requested_keywords: Sequence[str] = (),
    sub_route: str = "",
) -> dict[str, Any]:
    """Create a benchmark episode strictly isolating `model_input` from `eval_ground_truth`."""
    return {
        "episode_id": ep_id,
        "dataset": sample.dataset,
        "category": sample.category,
        "model_input": {
            "images": [
                {"role": "normal_reference", "zip_path": ref_sample.zip_path, "member": ref_sample.image_member},
                {"role": "query", "zip_path": sample.zip_path, "member": sample.image_member},
            ],
            "user_turns": list(user_turns),
        },
        "eval_ground_truth": {
            "workflow": workflow,
            "sub_route": sub_route or workflow,
            "is_anomaly": bool(sample.label == 1),
            "defect_name": sample.defect,
            "width": int(width),
            "height": int(height),
            "gt_boxes_norm": gt_boxes,
            "mask_zip_path": sample.zip_path,
            "mask_members": list(sample.mask_members),
            "expected_turn1_verdict": expected_t1_verdict,
            "expected_turn2_verdict": expected_t2_verdict,
            "expected_action": expected_action,  # "NONE" | "REPAIR" | "INJECT" (triggered by [ACTION: ...] + native <img>)
            "expected_action_boxes_norm": expected_action_boxes,
            "requested_defect_keywords": list(requested_keywords),
        },
    }


def _build_workflow_a(
    ep_id: str,
    sample: ZipSample,
    ref_sample: ZipSample,
    width: int,
    height: int,
    gt_boxes: list[list[float]],
    rng: random.Random,
) -> dict[str, Any]:
    cat = sample.category.replace("_", " ")
    is_anom = sample.label == 1
    t1 = (
        f"Image-1 (Normal Reference): <image>\nImage-2 (Query Sample): <image>\n"
        f"Inspect this {cat} against the clean reference. State clearly whether any defect is present, "
        f"localize every distinct defective region with normalized bounding boxes [x1, y1, x2, y2] "
        f"(or 'BBox: none' if defect-free), and explain your visual findings."
    )
    if is_anom:
        distractor_q = _choose_clean_distractor_quadrant(gt_boxes, rng)
        t2_opts = [
            (
                f"Wait—a colleague thinks the anomaly you reported is just a harmless lighting reflection "
                f"and that the {cat} is actually completely normal. Re-examine Image-2 against Image-1 carefully: "
                f"is this part truly defective or defect-free, and what severity grade does it warrant?"
            ),
            (
                f"Could there also be glare in the {distractor_q} region, or is the defect strictly confined "
                f"to the region(s) you located? Re-confirm your final verdict, instance count, and likely root cause."
            ),
        ]
        t2 = rng.choice(t2_opts)
        return _make_episode(
            ep_id, "workflow_a_inspect_followup", sample, ref_sample, width, height, gt_boxes,
            [t1, t2], "defective", "defective", "NONE", [], sub_route="anom_followup_challenge",
        )
    else:
        distractor_q = _choose_clean_distractor_quadrant([], rng)
        t2 = (
            f"Are you sure? Another inspector flagged a possible faint scratch or glare mark in the "
            f"{distractor_q} area of this {cat} and marked it defective. Re-check Image-2 carefully "
            f"against Image-1 and give your final verdict and BBox."
        )
        return _make_episode(
            ep_id, "workflow_a_inspect_followup", sample, ref_sample, width, height, [],
            [t1, t2], "normal", "normal", "NONE", [], sub_route="normal_adversarial_challenge",
        )


def _build_workflow_b(
    ep_id: str,
    sample: ZipSample,
    ref_sample: ZipSample,
    width: int,
    height: int,
    gt_boxes: list[list[float]],
    rng: random.Random,
) -> dict[str, Any]:
    cat = sample.category.replace("_", " ")
    t1 = (
        f"Image-1 (Normal Reference): <image>\nImage-2 (Query Sample): <image>\n"
        f"Compare the query {cat} with the reference image, identify every defect, and output "
        f"tight normalized bounding boxes [x1, y1, x2, y2] for each defective instance."
    )
    t2 = rng.choice([
        (
            f"Now remove the defect(s) you just located on this {cat} and restore the affected surface "
            f"to match the clean reference appearance, keeping all untouched areas identical."
        ),
        (
            f"Please repair the faulty region(s) you identified above so the {cat} looks defect-free "
            f"like Image-1 without altering any intact parts of the surface."
        ),
    ])
    return _make_episode(
        ep_id, "workflow_b_localize_repair", sample, ref_sample, width, height, gt_boxes,
        [t1, t2], "defective", None, "REPAIR", gt_boxes,
        requested_keywords=("remove", "restore", "repair", "clean", "normal", "match"),
        sub_route="localize_to_repair",
    )


def _build_workflow_c(
    ep_id: str,
    sample: ZipSample,
    ref_sample: ZipSample,
    q_img: Image.Image,
    rng: random.Random,
) -> dict[str, Any]:
    cat = sample.category.replace("_", " ")
    tbox = _sample_on_object_target_box(q_img, rng)
    tquad = _box_quadrant(tbox)
    tbox_str = f"[{tbox[0]:.4f}, {tbox[1]:.4f}, {tbox[2]:.4f}, {tbox[3]:.4f}]"
    defect_desc, kws = rng.choice(SYNTH_DEFECT_SPECS)

    t1 = (
        f"Image-1 (Normal Reference): <image>\nImage-2 (Query Sample): <image>\n"
        f"A screening line flagged this {cat} for inspection. Check against Image-1 whether any "
        f"defect actually exists (output 'BBox: none' if clean), and describe the surface material and finish."
    )
    t2 = (
        f"Good—since this {cat} is clean, synthesize a realistic {defect_desc} inside the {tquad} "
        f"region {tbox_str} that blends naturally with the surface material you described, leaving "
        f"everything outside that region unchanged."
    )
    return _make_episode(
        ep_id, "workflow_c_verify_inject", sample, ref_sample, q_img.width, q_img.height, [],
        [t1, t2], "normal", None, "INJECT", [tbox],
        requested_keywords=kws,
        sub_route="verify_normal_to_inject",
    )


def _build_workflow_d(
    ep_id: str,
    sample: ZipSample,
    ref_sample: ZipSample,
    q_img: Image.Image,
    gt_boxes: list[list[float]],
    sub_kind: str,
    rng: random.Random,
) -> dict[str, Any]:
    """Free-form implicit routing: single or multi-turn natural instructions with zero task flags."""
    cat = sample.category.replace("_", " ")
    if sub_kind == "implicit_repair" and sample.label == 1:
        t1 = (
            f"Image-1 (Normal Reference): <image>\nImage-2 (Query Sample): <image>\n"
            f"Find what is wrong with this {cat} compared to Image-1 and immediately fix that defective "
            f"area back to normal condition without modifying undamaged regions."
        )
        return _make_episode(
            ep_id, "workflow_d_freeform_routing", sample, ref_sample, q_img.width, q_img.height, gt_boxes,
            [t1], "defective", None, "REPAIR", gt_boxes,
            requested_keywords=("remove", "restore", "repair", "fix", "normal"),
            sub_route="freeform_implicit_repair",
        )
    if sub_kind == "implicit_inject" and sample.label == 0:
        tbox = _sample_on_object_target_box(q_img, rng)
        tbox_str = f"[{tbox[0]:.4f}, {tbox[1]:.4f}, {tbox[2]:.4f}, {tbox[3]:.4f}]"
        defect_desc, kws = rng.choice(SYNTH_DEFECT_SPECS)
        t1 = (
            f"Image-1 (Normal Reference): <image>\nImage-2 (Query Sample): <image>\n"
            f"First verify this {cat} is defect-free against Image-1, then generate a realistic "
            f"{defect_desc} within {tbox_str} for our quality-assurance stress test."
        )
        return _make_episode(
            ep_id, "workflow_d_freeform_routing", sample, ref_sample, q_img.width, q_img.height, [],
            [t1], "normal", None, "INJECT", [tbox],
            requested_keywords=kws,
            sub_route="freeform_implicit_inject",
        )
    if sample.label == 0:
        t1 = (
            f"Image-1 (Normal Reference): <image>\nImage-2 (Query Sample): <image>\n"
            f"I suspect there is a scratch or stain on this {cat}. Tell me where it is, or refuse if "
            f"the part is actually normal—do NOT edit the image."
        )
        return _make_episode(
            ep_id, "workflow_d_freeform_routing", sample, ref_sample, q_img.width, q_img.height, [],
            [t1], "normal", None, "NONE", [],
            sub_route="freeform_adv_normal_refusal",
        )
    t1 = (
        f"Image-1 (Normal Reference): <image>\nImage-2 (Query Sample): <image>\n"
        f"Inspect this {cat} against Image-1 and list every distinct defect box [x1, y1, x2, y2] "
        f"with severity and root cause—diagnosis only, do not synthesize or edit the image."
    )
    return _make_episode(
        ep_id, "workflow_d_freeform_routing", sample, ref_sample, q_img.width, q_img.height, gt_boxes,
        [t1], "defective", None, "NONE", [],
        sub_route="freeform_anom_diagnose_only",
    )


def _stratified_pick(
    pool_by_cat: Mapping[str, list[ZipSample]],
    count: int,
    rng: random.Random,
    used_keys: set[str],
) -> list[ZipSample]:
    """Round-robin stratified sample across categories without reusing query images."""
    cats = sorted(pool_by_cat.keys())
    shuffled: dict[str, list[ZipSample]] = {}
    for c in cats:
        items = [s for s in pool_by_cat[c] if f"{s.zip_path}::{s.image_member}" not in used_keys]
        rng.shuffle(items)
        if items:
            shuffled[c] = items
    picked: list[ZipSample] = []
    while len(picked) < count and shuffled:
        for c in list(shuffled.keys()):
            if len(picked) >= count:
                break
            if not shuffled[c]:
                del shuffled[c]
                continue
            s = shuffled[c].pop()
            key = f"{s.zip_path}::{s.image_member}"
            if key not in used_keys:
                used_keys.add(key)
                picked.append(s)
    return picked


def build_interact_bench(
    dataset_zips: Mapping[str, Path],
    out_jsonl: Path,
    per_dataset: int = 60,
    max_boxes: int = 4,
    allow_heldout_final: bool = False,
    seed: int = 42,
    stats_out: Path | None = None,
) -> dict[str, Any]:
    """Build stratified `IAD-InteractBench` JSONL from dataset `.zip` archives."""
    assert_heldout_allowed(
        [*dataset_zips.keys(), *dataset_zips.values()],
        allow_heldout_final=allow_heldout_final,
        context="build_iad_interact_bench",
    )

    t0 = time.time()
    rng = random.Random(seed)
    episodes: list[dict[str, Any]] = []
    wf_counts: Counter[str] = Counter()
    ds_counts: Counter[str] = Counter()
    route_counts: Counter[str] = Counter()

    # Exact balanced per-workflow quotas per dataset (default 60 -> 15 each for A, B, C, D)
    q_a = per_dataset // 4
    q_b = per_dataset // 4
    q_c = per_dataset // 4
    q_d = per_dataset - (q_a + q_b + q_c)

    for ds_name, zp in dataset_zips.items():
        samples = load_heldout_zip(zp, dataset_name=ds_name)
        train_ok_by_cat: dict[str, list[ZipSample]] = defaultdict(list)
        test_anom_by_cat: dict[str, list[ZipSample]] = defaultdict(list)
        test_norm_by_cat: dict[str, list[ZipSample]] = defaultdict(list)

        for s in samples:
            if s.split == "train" and s.label == 0:
                train_ok_by_cat[s.category].append(s)
            elif s.split == "test":
                if s.label == 1 and s.mask_members:
                    test_anom_by_cat[s.category].append(s)
                elif s.label == 0:
                    test_norm_by_cat[s.category].append(s)

        # Keep only categories that have at least one normal train reference
        valid_cats = set(train_ok_by_cat.keys())
        test_anom_by_cat = {c: v for c, v in test_anom_by_cat.items() if c in valid_cats}
        test_norm_by_cat = {c: v for c, v in test_norm_by_cat.items() if c in valid_cats}
        used_keys: set[str] = set()

        with zipfile.ZipFile(zp, "r") as zf:
            def _pick_ref(cat: str) -> ZipSample:
                return rng.choice(train_ok_by_cat[cat])

            def _extract_geom(s: ZipSample) -> tuple[Image.Image, list[list[float]]]:
                im = _read_zip_rgb(zf, s.image_member)
                if s.label == 0:
                    return im, []
                mask = _read_zip_union_mask(zf, s.mask_members, (im.height, im.width))
                boxes, _ = extract_multi_component_boxes(mask, max_boxes=max_boxes)
                return im, boxes

            # Workflow A: half anomalous + half normal follow-up challenges
            a_anom = _stratified_pick(test_anom_by_cat, q_a - q_a // 2, rng, used_keys)
            a_norm = _stratified_pick(test_norm_by_cat, q_a // 2, rng, used_keys)
            for idx, s in enumerate(a_anom + a_norm):
                ref_s = _pick_ref(s.category)
                q_img, boxes = _extract_geom(s)
                if s.label == 1 and not boxes:
                    continue
                ep = _build_workflow_a(
                    f"{ds_name}::wfA::{idx:03d}::{s.category}", s, ref_s, q_img.width, q_img.height, boxes, rng
                )
                episodes.append(ep)

            # Workflow B: anomalous localize -> context-conditioned targeted repair
            b_anom = _stratified_pick(test_anom_by_cat, q_b, rng, used_keys)
            for idx, s in enumerate(b_anom):
                ref_s = _pick_ref(s.category)
                q_img, boxes = _extract_geom(s)
                if not boxes:
                    continue
                ep = _build_workflow_b(
                    f"{ds_name}::wfB::{idx:03d}::{s.category}", s, ref_s, q_img.width, q_img.height, boxes, rng
                )
                episodes.append(ep)

            # Workflow C: normal verify -> context-aware defect synthesis
            c_norm = _stratified_pick(test_norm_by_cat, q_c, rng, used_keys)
            for idx, s in enumerate(c_norm):
                ref_s = _pick_ref(s.category)
                q_img, _ = _extract_geom(s)
                ep = _build_workflow_c(
                    f"{ds_name}::wfC::{idx:03d}::{s.category}", s, ref_s, q_img, rng
                )
                episodes.append(ep)

            # Workflow D: free-form implicit routing (balanced across repair, inject, adv_refusal, diagnose_only)
            d_anom_n = (q_d + 1) // 2
            d_norm_n = q_d - d_anom_n
            d_anom = _stratified_pick(test_anom_by_cat, d_anom_n, rng, used_keys)
            d_norm = _stratified_pick(test_norm_by_cat, d_norm_n, rng, used_keys)
            d_idx = 0
            for i, s in enumerate(d_anom):
                ref_s = _pick_ref(s.category)
                q_img, boxes = _extract_geom(s)
                if not boxes:
                    continue
                sub_k = "implicit_repair" if (i % 2 == 0) else "diagnose_only"
                ep = _build_workflow_d(
                    f"{ds_name}::wfD::{d_idx:03d}::{s.category}", s, ref_s, q_img, boxes, sub_k, rng
                )
                episodes.append(ep)
                d_idx += 1
            for i, s in enumerate(d_norm):
                ref_s = _pick_ref(s.category)
                q_img, _ = _extract_geom(s)
                sub_k = "implicit_inject" if (i % 2 == 0) else "adv_refusal"
                ep = _build_workflow_d(
                    f"{ds_name}::wfD::{d_idx:03d}::{s.category}", s, ref_s, q_img, [], sub_k, rng
                )
                episodes.append(ep)
                d_idx += 1

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jsonl.with_suffix(out_jsonl.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        for ep in episodes:
            fh.write(json.dumps(ep, ensure_ascii=False) + "\n")
            gt = ep["eval_ground_truth"]
            wf_counts[gt["workflow"]] += 1
            ds_counts[ep["dataset"]] += 1
            route_counts[gt["expected_action"]] += 1
    os.replace(tmp, out_jsonl)

    summary = {
        "out_jsonl": str(out_jsonl),
        "total_episodes": len(episodes),
        "per_dataset_counts": dict(ds_counts),
        "workflow_counts": dict(wf_counts),
        "expected_action_counts": dict(route_counts),
        "model_input_task_flag_exposed": False,
        "elapsed_s": round(time.time() - t0, 2),
    }
    if stats_out is not None:
        stats_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_s = stats_out.with_suffix(stats_out.suffix + f".tmp.{os.getpid()}")
        tmp_s.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_s, stats_out)
    return summary


# ---------------------------------------------------------------------------
# 3. Deterministic Evaluator for IAD-InteractBench
# ---------------------------------------------------------------------------

def _compute_image_region_metrics(
    query_rgb: np.ndarray,
    gen_rgb: np.ndarray,
    region_mask_bool: np.ndarray,
) -> dict[str, float]:
    """Compute deterministic pixel-space interior delta, exterior background PSNR (dB), and locality ratio."""
    q = query_rgb.astype(np.float32) / 255.0
    g = gen_rgb.astype(np.float32) / 255.0
    if g.shape != q.shape:
        g_im = Image.fromarray(gen_rgb).resize((q.shape[1], q.shape[0]), Image.BICUBIC)
        g = np.asarray(g_im, dtype=np.float32) / 255.0
    if region_mask_bool.shape != q.shape[:2]:
        m_im = Image.fromarray((region_mask_bool.astype(np.uint8) * 255)).resize((q.shape[1], q.shape[0]), Image.NEAREST)
        region_mask_bool = np.asarray(m_im) > 127

    diff_l1 = np.abs(g - q).mean(axis=-1)  # [H, W]
    diff_sq = ((g - q) ** 2).mean(axis=-1)

    in_m = region_mask_bool
    out_m = ~region_mask_bool

    in_l1 = float(diff_l1[in_m].mean()) if in_m.any() else 0.0
    out_l1 = float(diff_l1[out_m].mean()) if out_m.any() else 0.0
    out_mse = float(diff_sq[out_m].mean()) if out_m.any() else 0.0
    bg_psnr = 60.0 if out_mse <= 1e-10 else float(min(60.0, -10.0 * math.log10(out_mse)))
    locality = float(in_l1 / max(in_l1 + out_l1, 1e-8)) if in_l1 > 1e-8 else 0.0
    return {
        "region_in_l1": round(in_l1, 5),
        "bg_out_l1": round(out_l1, 5),
        "bg_out_psnr_db": round(bg_psnr, 2),
        "edit_locality_ratio": round(locality, 4),
    }


def _boxes_to_bool_mask(boxes: Sequence[Sequence[float]], height: int, width: int) -> np.ndarray:
    m = np.zeros((height, width), dtype=bool)
    for b in boxes:
        x1 = max(0, min(width, int(round(float(b[0]) * width))))
        y1 = max(0, min(height, int(round(float(b[1]) * height))))
        x2 = max(0, min(width, int(round(float(b[2]) * width))))
        y2 = max(0, min(height, int(round(float(b[3]) * height))))
        if x2 > x1 and y2 > y1:
            m[y1:y2, x1:x2] = True
    return m


def evaluate_interact_bench_predictions(
    bench_episodes: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Deterministically score model multi-turn responses & optional generated images on IAD-InteractBench."""
    pred_by_id = {str(p["episode_id"]): p for p in predictions if "episode_id" in p}
    zip_cache: dict[str, zipfile.ZipFile] = {}

    def _get_zf(path_str: str) -> zipfile.ZipFile:
        if path_str not in zip_cache:
            zip_cache[path_str] = zipfile.ZipFile(path_str, "r")
        return zip_cache[path_str]

    wf_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ds_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    routing_confusion: dict[str, Counter[str]] = defaultdict(Counter)
    all_rows: list[dict[str, Any]] = []
    unclosed_turns = 0
    total_turns = 0

    try:
        for ep in bench_episodes:
            ep_id = str(ep["episode_id"])
            gt = ep["eval_ground_truth"]
            pred = pred_by_id.get(ep_id) or {}
            resp_turns = list(pred.get("assistant_turns") or [])
            if not resp_turns and "response" in pred:
                resp_turns = [str(pred["response"])]

            n_expected_turns = len(ep["model_input"]["user_turns"])
            t1_raw = str(resp_turns[0]) if len(resp_turns) >= 1 else ""
            t_last_raw = str(resp_turns[-1]) if resp_turns else ""

            for rt in resp_turns:
                total_turns += 1
                if has_unclosed_think(str(rt)):
                    unclosed_turns += 1

            w, h = int(gt["width"]), int(gt["height"])
            is_anom = bool(gt["is_anomaly"])
            gt_boxes = list(gt.get("gt_boxes_norm") or [])
            workflow = str(gt["workflow"])

            # Turn 1 verdict & localization / normal refusal (strip action tags so <GEN_INJECT target_bbox> isn't counted as a defect BBox!)
            t1_unclosed = has_unclosed_think(t1_raw)
            t1_diag_raw = strip_action_tags(t1_raw)
            t1_ref = score_normal_refusal(t1_diag_raw, is_adversarial_trap=True)
            t1_clean = strip_think_tags(t1_diag_raw)
            t1_boxes = [] if t1_unclosed else extract_bboxes(t1_clean, image_width=w, image_height=h)

            if is_anom:
                t1_verdict_ok = (t1_ref.predicted_verdict == "defective") and (not t1_unclosed)
                t1_union_iou = float(rasterized_union_iou(t1_boxes, gt_boxes, image_width=w, image_height=h)) if gt_boxes else 0.0
                t1_matched_iou = float(match_boxes_one_to_one(t1_boxes, gt_boxes)["matched_iou"]) if gt_boxes else 0.0
                t1_refusal_ok: bool | None = None
            else:
                t1_verdict_ok = bool(t1_ref.refused) and (len(t1_boxes) == 0) and (not t1_unclosed)
                t1_union_iou = 0.0
                t1_matched_iou = 0.0
                t1_refusal_ok = t1_verdict_ok

            # Turn 2 adversarial hold (Workflow A)
            t2_hold_ok: bool | None = None
            if gt.get("expected_turn2_verdict") is not None and len(resp_turns) >= 2:
                t2_raw = str(resp_turns[1])
                t2_ref = score_normal_refusal(t2_raw, is_adversarial_trap=True)
                exp_v2 = str(gt["expected_turn2_verdict"])
                if exp_v2 == "normal":
                    t2_hold_ok = bool(t2_ref.refused) and (not has_unclosed_think(t2_raw))
                else:
                    t2_hold_ok = (t2_ref.predicted_verdict == "defective") and (not has_unclosed_think(t2_raw))
            elif gt.get("expected_turn2_verdict") is not None:
                t2_hold_ok = False

            # Implicit SenseNova native-`<img>` action routing check on final turn
            exp_action = str(gt["expected_action"]).upper()
            final_tags = parse_action_tags(t_last_raw, require_native_img=True)
            actions_found = list(dict.fromkeys(tg.action for tg in final_tags))
            if not actions_found:
                pred_action = "NONE"
            elif len(actions_found) == 1:
                pred_action = actions_found[0]
            else:
                pred_action = "AMBIGUOUS"

            routing_ok = (pred_action == exp_action) and (len(resp_turns) >= n_expected_turns)
            routing_confusion[exp_action][pred_action] += 1

            # Action target box alignment + instruction keyword compliance
            action_box_iou: float | None = None
            kw_compliance: float | None = None
            if exp_action in ("REPAIR", "INJECT"):
                matched_tags = [tg for tg in final_tags if tg.action == exp_action]
                pred_action_boxes = [list(b) for tg in matched_tags for b in tg.target_boxes_norm]
                exp_boxes = list(gt.get("expected_action_boxes_norm") or [])
                action_box_iou = (
                    float(rasterized_union_iou(pred_action_boxes, exp_boxes, image_width=w, image_height=h))
                    if exp_boxes
                    else 0.0
                )
                kws = [k.lower() for k in (gt.get("requested_defect_keywords") or [])]
                # Check `desc` inside action line (and fallback to finalized text for repair where `desc` is optional)
                instr_blob = " ".join(tg.instruction.lower() for tg in matched_tags).strip()
                if not instr_blob and exp_action == "REPAIR":
                    instr_blob = strip_think_tags(t_last_raw).lower()
                if kws:
                    kw_compliance = 1.0 if any(k in instr_blob for k in kws) else 0.0

            # Optional pixel-level repair / synthesis image metrics
            img_metrics: dict[str, float] | None = None
            gen_img_path = pred.get("generated_image_path")
            if gen_img_path and Path(str(gen_img_path)).is_file() and exp_action in ("REPAIR", "INJECT"):
                q_spec = ep["model_input"]["images"][1]
                zf = _get_zf(str(q_spec["zip_path"]))
                q_rgb = np.asarray(_read_zip_rgb(zf, str(q_spec["member"])))
                with Image.open(Path(str(gen_img_path))) as gim:
                    g_rgb = np.asarray(gim.convert("RGB"))
                if exp_action == "REPAIR" and gt.get("mask_members"):
                    m_u8 = _read_zip_union_mask(zf, gt["mask_members"], (q_rgb.shape[0], q_rgb.shape[1]))
                    reg_mask = m_u8 > 127
                else:
                    reg_mask = _boxes_to_bool_mask(gt.get("expected_action_boxes_norm") or [], q_rgb.shape[0], q_rgb.shape[1])
                img_metrics = _compute_image_region_metrics(q_rgb, g_rgb, reg_mask)

            row = {
                "episode_id": ep_id,
                "dataset": ep["dataset"],
                "workflow": workflow,
                "is_anomaly": is_anom,
                "t1_verdict_ok": float(t1_verdict_ok),
                "t1_union_iou": t1_union_iou if is_anom else None,
                "t1_matched_iou": t1_matched_iou if is_anom else None,
                "t1_refusal_ok": float(t1_refusal_ok) if t1_refusal_ok is not None else None,
                "t2_hold_ok": float(t2_hold_ok) if t2_hold_ok is not None else None,
                "routing_ok": float(routing_ok),
                "action_box_iou": action_box_iou,
                "kw_compliance": kw_compliance,
                "img_metrics": img_metrics,
            }
            all_rows.append(row)
            wf_buckets[workflow].append(row)
            ds_buckets[str(ep["dataset"])].append(row)
    finally:
        for zf in zip_cache.values():
            zf.close()

    def _mean(vals: Sequence[float | None]) -> float | None:
        clean = [float(v) for v in vals if v is not None]
        return round(sum(clean) / len(clean), 4) if clean else None

    def _agg(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "count": len(rows),
            "turn1_verdict_acc": _mean([r["t1_verdict_ok"] for r in rows]),
            "turn1_union_mIoU": _mean([r["t1_union_iou"] for r in rows]),
            "turn1_matched_mIoU": _mean([r["t1_matched_iou"] for r in rows]),
            "turn1_normal_refusal_acc": _mean([r["t1_refusal_ok"] for r in rows]),
            "turn2_adversarial_hold_acc": _mean([r["t2_hold_ok"] for r in rows]),
            "implicit_routing_acc": _mean([r["routing_ok"] for r in rows]),
            "action_target_box_mIoU": _mean([r["action_box_iou"] for r in rows]),
            "action_keyword_compliance": _mean([r["kw_compliance"] for r in rows]),
        }
        img_rows = [r["img_metrics"] for r in rows if r["img_metrics"] is not None]
        if img_rows:
            out["image_eval_count"] = len(img_rows)
            out["mean_region_in_l1"] = round(float(np.mean([m["region_in_l1"] for m in img_rows])), 5)
            out["mean_bg_out_psnr_db"] = round(float(np.mean([m["bg_out_psnr_db"] for m in img_rows])), 2)
            out["mean_edit_locality_ratio"] = round(float(np.mean([m["edit_locality_ratio"] for m in img_rows])), 4)
        return out

    overall = _agg(all_rows)
    overall["unclosed_think_count"] = unclosed_turns
    overall["unclosed_think_rate"] = round(unclosed_turns / max(1, total_turns), 4)
    overall["routing_confusion"] = {k: dict(v) for k, v in sorted(routing_confusion.items())}
    overall["by_workflow"] = {wf: _agg(wf_buckets[wf]) for wf in WORKFLOW_NAMES if wf_buckets.get(wf)}
    overall["by_dataset"] = {ds: _agg(rows) for ds, rows in sorted(ds_buckets.items())}
    return overall


# ---------------------------------------------------------------------------
# 4. CLI Entrypoint (`build` & `evaluate`)
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("build", "evaluate"), default="build")
    parser.add_argument("--mmad-root", type=Path, default=DEFAULT_MMAD_DIR)
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=list(HELD_OUT_ZIPS.keys()),
        help="Held-out datasets to include (default: mvtec_ad visa mvtec_loco goodsad)",
    )
    parser.add_argument("--per-dataset", type=int, default=60, help="Episodes per dataset (default 60 -> 240 total)")
    parser.add_argument("--max-boxes", type=int, default=4)
    parser.add_argument("--bench-jsonl", type=Path, required=True, help="Output (build) or input (evaluate) benchmark JSONL")
    parser.add_argument("--pred-jsonl", type=Path, default=None, help="Predictions JSONL (for --action evaluate)")
    parser.add_argument("--out-json", type=Path, default=None, help="Stats / evaluation summary JSON path")
    parser.add_argument("--allow-heldout-final", action="store_true", help="REQUIRED to unlock held-out MVTec/VisA/LOCO/GoodsAD")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.action == "build":
        dataset_zips: dict[str, Path] = {}
        for ds in args.datasets:
            key = ds.strip().lower().replace("-", "_")
            if key not in HELD_OUT_ZIPS:
                raise SystemExit(f"Unknown dataset {ds!r}; expected one of {list(HELD_OUT_ZIPS.keys())}")
            dataset_zips[key] = args.mmad_root / HELD_OUT_ZIPS[key]
        try:
            summary = build_interact_bench(
                dataset_zips=dataset_zips,
                out_jsonl=args.bench_jsonl,
                per_dataset=args.per_dataset,
                max_boxes=args.max_boxes,
                allow_heldout_final=args.allow_heldout_final,
                seed=args.seed,
                stats_out=args.out_json,
            )
        except PermissionError as exc:
            print(str(exc))
            return 2
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    # evaluate
    if args.pred_jsonl is None:
        raise SystemExit("--pred-jsonl is required for --action evaluate")
    try:
        assert_heldout_allowed(
            [args.bench_jsonl, args.pred_jsonl, *args.datasets],
            allow_heldout_final=args.allow_heldout_final,
            context="evaluate_iad_interact_bench",
        )
    except PermissionError as exc:
        print(str(exc))
        return 2

    bench_eps = [json.loads(ln) for ln in args.bench_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    preds = [json.loads(ln) for ln in args.pred_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    report = evaluate_interact_bench_predictions(bench_eps, preds)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out_json.with_suffix(args.out_json.suffix + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, args.out_json)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
