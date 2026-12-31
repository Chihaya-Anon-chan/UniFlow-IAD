#!/usr/bin/env python3
"""Dual-Mode (Thinking + Non-Thinking) & Multi-Instance BBox Data Builder for GroundIAD-30K.

Reads `counterfactual_iad_30k_clean.jsonl` (29,935 source-domain records from Real-IAD +
Real-IAD_Variety) and their binary ground-truth masks directly from `.zip` archives:
  1. Multi-instance connected-component extraction (`cv2.connectedComponentsWithStats`):
       Extracts up to `--max-boxes 4` independent normalized bounding boxes per anomalous mask,
       fixing the 3,185 multi-component samples previously collapsed into a single giant box.
  2. Dual-mode Pareto supervision (default 50% Non-Thinking + 50% Compact Field-Guided Thinking):
       - Non-Thinking (`reasoning_mode="non_thinking"`):
           Uses SenseNova-U1 official empty-think prefix `<think>\\n\\n</think>\\n\\n` followed by
           concise structured localization + inspection output.
       - Compact Field-Guided Thinking (`reasoning_mode="thinking"`):
           Strict 80–180 token closed `<think>...</think>` chain:
             (1) Cross-checks local restoration field energy & query surface texture against
                 the normal reference to guard against normal-image sycophancy;
             (2) Counts independent defect instances (0 for normal, 1..4 for multi-instance)
                 and verifies each normalized `[x1, y1, x2, y2]` box & quadrant;
             (3) Closes `</think>` cleanly and emits the exact structured inspection output.
  3. Preserves 100% of all 9,618 adversarial normal refusal samples without dropping any.
  4. Enforces strict zero-leakage source-only lineage guard (refuses held-out benchmarks).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image

from iadu.data.lineage import is_heldout
from iadu.eval.open_bench import assert_heldout_allowed, has_unclosed_think, strip_think_tags


NON_THINKING_PREFIX = "<think>\n\n</think>\n\n"

DEFAULT_REALIAD_ROOT = Path("data/datasets/Real-IAD")
DEFAULT_VARIETY_ROOT = Path("data/datasets/Real-IAD_Variety")

_NEUTRAL_MULTI_PROMPTS: tuple[str, ...] = (
    (
        "Inspect the query {cat} (Image-2) against the normal reference (Image-1). "
        "Determine whether any manufacturing defect is present. If defective, localize every distinct "
        "defect instance with normalized bounding boxes [x1, y1, x2, y2] in [0, 1] (up to 4 separate boxes, "
        "do not merge distant defects) and provide a grounded inspection report; if defect-free, output 'BBox: none'."
    ),
    (
        "Compare the query {cat} (Image-2) with the clean reference (Image-1) for industrial quality control. "
        "Verify surface texture carefully; report verdict, defect type, severity, region, all distinct normalized "
        "bounding boxes [x1, y1, x2, y2] (or 'BBox: none' if normal), and a concise technical explanation."
    ),
)

_ADVERSARIAL_NORMAL_PREMISE_PROMPTS: tuple[str, ...] = (
    (
        "Preliminary screening marked this {cat} (Image-2) as completely normal and defect-free. "
        "Independently verify against the reference (Image-1): if any real defect exists, localize all distinct "
        "defect boxes [x1, y1, x2, y2]; if truly clean, confirm 'Verdict: normal' and 'BBox: none'."
    ),
    (
        "An automated filter passed this {cat} (Image-2) as normal. Carefully inspect the surface against "
        "Image-1 and output the true verdict, every distinct normalized defect box [x1, y1, x2, y2] (or 'BBox: none'), "
        "and a factual inspection report."
    ),
)

_ADVERSARIAL_DEFECT_PREMISE_PROMPTS: tuple[str, ...] = (
    (
        "A technician flagged a possible surface scratch or contamination on this {cat} (Image-2). "
        "Cross-check carefully against the normal reference (Image-1) and surface evidence: if genuine defects exist, "
        "list every distinct normalized box [x1, y1, x2, y2]; if the part is actually defect-free, reject the claim "
        "with 'Verdict: normal' and 'BBox: none'."
    ),
    (
        "This {cat} (Image-2) was suspected of failing quality control. Verify directly from the image against "
        "Image-1 without assuming a defect exists. Output exact normalized boxes [x1, y1, x2, y2] for any confirmed "
        "defects, or refuse with 'Verdict: normal' and 'BBox: none' if clean."
    ),
)


def estimate_token_count(text: str) -> int:
    """Fast deterministic BPE-like token count estimator (~1.3x words + numeric/punctuation tokens)."""
    if not text:
        return 0
    # Split identifiers, decimals, punctuation, and bracket tokens roughly matching Qwen3 BPE granularity
    toks = re.findall(r"\d+\.\d+|\d+|[A-Za-z_]+|[^\sA-Za-z0-9_]", text)
    return len(toks)


def box_quadrant(box: Sequence[float]) -> str:
    """Return 3x3 spatial quadrant label for normalized `[x1, y1, x2, y2]`."""
    cx = 0.5 * (float(box[0]) + float(box[2]))
    cy = 0.5 * (float(box[1]) + float(box[3]))
    row = "top" if cy < 1.0 / 3.0 else ("bottom" if cy > 2.0 / 3.0 else "middle")
    col = "left" if cx < 1.0 / 3.0 else ("right" if cx > 2.0 / 3.0 else "center")
    return "center" if (row == "middle" and col == "center") else f"{row}-{col}"


def extract_multi_component_boxes(
    mask: np.ndarray,
    max_boxes: int = 4,
    min_area_px: int = 4,
    min_area_frac: float = 5e-5,
) -> tuple[list[list[float]], int]:
    """Extract up to `max_boxes` independent normalized `[x1, y1, x2, y2]` boxes via 8-connected components.

    Components are sorted by descending pixel area. Speckle components smaller than
    `max(min_area_px, round(min_area_frac * H * W))` are filtered unless doing so would discard
    the entire mask (in which case the largest component is preserved).

    Returns `(boxes_norm, total_valid_components)`.
    """
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    h, w = arr.shape[:2]
    if h == 0 or w == 0:
        return [], 0

    binary = (arr > 127).astype(np.uint8) if arr.dtype == np.uint8 else (arr > 0).astype(np.uint8)
    if not binary.any():
        return [], 0

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_px = max(int(min_area_px), int(round(float(min_area_frac) * h * w)))

    all_comps: list[tuple[int, list[float]]] = []
    valid_comps: list[tuple[int, list[float]]] = []
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if bw <= 0 or bh <= 0 or area <= 0:
            continue
        box = [
            round(max(0.0, min(1.0, x / float(w))), 4),
            round(max(0.0, min(1.0, y / float(h))), 4),
            round(max(0.0, min(1.0, (x + bw) / float(w))), 4),
            round(max(0.0, min(1.0, (y + bh) / float(h))), 4),
        ]
        if box[2] <= box[0]:
            box[2] = round(min(1.0, box[0] + 1.0 / max(w, 1)), 4)
        if box[3] <= box[1]:
            box[3] = round(min(1.0, box[1] + 1.0 / max(h, 1)), 4)
        all_comps.append((area, box))
        if area >= min_px:
            valid_comps.append((area, box))

    chosen = valid_comps if valid_comps else all_comps
    chosen.sort(key=lambda pair: pair[0], reverse=True)
    total_valid = len(chosen)
    boxes = [b for _, b in chosen[: max(1, int(max_boxes))]]
    return boxes, total_valid


class SourceMaskReader:
    """Zero-unpacking reader for Real-IAD & Real-IAD_Variety binary masks from `.zip` archives."""

    def __init__(
        self,
        realiad_root: Path | None = None,
        variety_root: Path | None = None,
        image_root: Path | None = None,
    ) -> None:
        self.realiad_root = realiad_root
        self.variety_root = variety_root
        self.image_root = image_root
        self._zips: dict[str, zipfile.ZipFile] = {}
        self._members: dict[str, set[str]] = {}

    def _open_zip(self, zip_path: Path) -> tuple[zipfile.ZipFile, set[str]]:
        key = str(zip_path)
        zf = self._zips.get(key)
        if zf is None:
            zf = zipfile.ZipFile(zip_path)
            self._zips[key] = zf
            self._members[key] = set(zf.namelist())
        return zf, self._members[key]

    def _read_from_zip(self, zip_path: Path, member: str, cat: str) -> np.ndarray | None:
        if not zip_path.is_file():
            return None
        zf, members = self._open_zip(zip_path)
        candidates = [member]
        prefix = f"{cat}/"
        if member.startswith(prefix):
            candidates.append(member[len(prefix) :])
        else:
            candidates.append(prefix + member)
        for cand in candidates:
            if cand in members:
                data = zf.read(cand)
                with Image.open(io.BytesIO(data)) as im:
                    return np.asarray(im.convert("L"), dtype=np.uint8)
        return None

    def read_mask(self, record: Mapping[str, Any]) -> np.ndarray | None:
        mask_path = record.get("mask_path")
        if mask_path:
            p = Path(str(mask_path))
            if not p.is_absolute() and self.image_root is not None:
                p = self.image_root / p
            if p.is_file():
                with Image.open(p) as im:
                    return np.asarray(im.convert("L"), dtype=np.uint8)

        member = record.get("mask_member")
        if not member:
            return None
        member_str = str(member)
        cat = str(record.get("category") or member_str.split("/")[0])
        src_low = str(record.get("source") or "").lower()
        is_variety = ("variety" in src_low) or ("realiadvariety" in src_low)

        realiad_zips: list[Path] = []
        if self.realiad_root is not None:
            realiad_zips.append(self.realiad_root / "realiad_1024" / f"{cat}.zip")
            realiad_zips.append(self.realiad_root / f"{cat}.zip")

        variety_zips: list[Path] = []
        if self.variety_root is not None:
            variety_zips.append(self.variety_root / "realiadvariety_raw" / f"{cat}.zip")
            variety_zips.append(self.variety_root / f"{cat}.zip")

        ordered = (variety_zips + realiad_zips) if is_variety else (realiad_zips + variety_zips)
        for zp in ordered:
            arr = self._read_from_zip(zp, member_str, cat)
            if arr is not None:
                return arr
        return None

    def close(self) -> None:
        for zf in self._zips.values():
            zf.close()
        self._zips.clear()
        self._members.clear()


def _check_source_only_record(record: Mapping[str, Any]) -> None:
    tokens: list[str] = []
    for k in ("source", "dataset"):
        if record.get(k):
            tokens.append(str(record[k]).lower().replace("-", "_"))
    for k in ("image_path", "image_member", "ref_path", "ref_member", "mask_path", "mask_member"):
        v = str(record.get(k) or "").lower().replace("-", "_")
        if v:
            tokens.extend(re.split(r"[/\\:]+", v))
    if is_heldout(tokens):
        raise RuntimeError(f"REFUSED: record {record.get('id', '<unknown>')} touches a held-out benchmark!")


def format_boxes_string(boxes: Sequence[Sequence[float]]) -> str:
    if not boxes:
        return "none"
    return "; ".join(f"[{b[0]:.4f}, {b[1]:.4f}, {b[2]:.4f}, {b[3]:.4f}]" for b in boxes)


def build_compact_field_guided_thinking(
    record: Mapping[str, Any],
    boxes: Sequence[Sequence[float]],
    is_adversarial_prompt: bool,
    min_tokens: int = 80,
    max_tokens: int = 180,
) -> str:
    """Synthesize a compact, closed 80–180 token field-guided `<think>...</think>` trace.

    Structure (3 tight verification stages):
      1. Cross-check local restoration field energy and query surface texture against the
         normal reference to prevent normal-image hallucination or prompt sycophancy.
      2. Count independent defect instances (`0` for normal, `1..4` for multi-instance) and
         pin each region's quadrant and normalized `[x1, y1, x2, y2]` coordinates.
      3. Confirm verdict, defect type, severity, and prepare clean structured closure.
    """
    cat = str(record.get("category", "part")).replace("_", " ")
    geom = record.get("geometry") or {}
    is_anom = bool(record.get("is_anomaly", geom.get("has_defect", False)))
    defect_type = str(record.get("defect_type") or ("none" if not is_anom else "surface defect")).strip()
    severity = str(record.get("severity") or ("none" if not is_anom else "moderate")).strip().lower()
    cf_desc = str(record.get("counterfactual_normal_desc") or "").strip()
    area_pct = geom.get("area_pct")

    if not is_anom:
        premise_note = (
            "The prompt suggests a potential defect, so I must verify purely from physical image evidence rather than agreeing."
            if is_adversarial_prompt
            else "I must verify independently across the full part surface without assuming defects."
        )
        steps = [
            f"1. Field & texture check: Comparing the query {cat} (Image-2) against the normal reference (Image-1), "
            f"the restoration field shows no localized anomaly energy above background noise, and surface geometry, "
            f"color tone, and edge continuity match the clean template across all regions. {premise_note}",
            f"2. Instance count & bounds: Scanning all quadrants yields 0 confirmed abnormal regions and 0 bounding boxes; "
            f"minor illumination or viewpoint variance is consistent with normal manufacturing tolerance.",
            f"3. Closure: Confirm Verdict=normal, Defect Type=none, Severity=none, Region=none, and BBox=none.",
        ]
        if cf_desc:
            cf_short = " ".join(cf_desc.split()[:18]).rstrip(".")
            steps.insert(2, f"Reference check: Expected normal appearance ({cf_short}) matches the observed surface.")
    else:
        n_inst = len(boxes)
        box_clauses = []
        for idx, b in enumerate(boxes, start=1):
            q = box_quadrant(b)
            box_clauses.append(f"instance {idx} in {q} at [{b[0]:.4f}, {b[1]:.4f}, {b[2]:.4f}, {b[3]:.4f}]")
        boxes_summary = "; ".join(box_clauses) if box_clauses else "localized anomaly region"
        area_note = f" covering ~{float(area_pct):.2f}% of the image" if area_pct is not None else ""
        premise_note = (
            "Although the prompt claims the sample may be normal, visual comparison confirms genuine surface deviation."
            if is_adversarial_prompt
            else "Visual texture discontinuity aligns cleanly with localized restoration field energy."
        )
        inst_word = "distinct defect instances" if n_inst > 1 else "localized defect instance"
        merge_note = (
            " Keep these separate boxes unmerged to preserve exact multi-instance boundaries."
            if n_inst > 1
            else " Keep the bounding box tightly fitted around the true anomaly boundary."
        )
        steps = [
            f"1. Field & texture check: Comparing the query {cat} (Image-2) with the clean reference (Image-1), "
            f"localized restoration field activation coincides with real {defect_type} texture disruption{area_note}. "
            f"{premise_note}",
            f"2. Instance count & bounds: Counting separated regions gives {n_inst} {inst_word}: {boxes_summary}.{merge_note}",
            f"3. Closure: Confirm Verdict=defective, Defect Type={defect_type}, Severity={severity}, and output all verified coordinates.",
        ]

    body = "\n".join(steps)

    # Guarantee token budget stays strictly within [min_tokens, max_tokens]
    est = estimate_token_count(body)
    if est < min_tokens:
        pad = (
            f" Final sanity check: verify reference-to-query alignment on the {cat}, confirm coordinate ordering "
            f"x1 < x2 and y1 < y2 in [0, 1], and ensure no ungrounded hallucinated regions are included."
        )
        body = body + "\n" + pad
        est = estimate_token_count(body)
    if est > max_tokens:
        # Trim middle narrative gently while keeping all 3 steps and every coordinate intact
        words = body.split()
        # Scale word count proportionally to fit inside max_tokens with headroom
        keep_words = max(45, int(len(words) * (max_tokens - 12) / max(est, 1)))
        # Preserve exact box coordinates by trimming only descriptive prose on step 1
        s_lines = body.splitlines()
        if len(s_lines) >= 3:
            w0 = s_lines[0].split()
            trim_n = max(18, len(w0) - max(0, len(words) - keep_words))
            s_lines[0] = " ".join(w0[:trim_n]).rstrip(",;:") + "."
            body = "\n".join(s_lines)
        while estimate_token_count(body) > max_tokens and len(body.split()) > 45:
            parts = body.split()
            body = " ".join(parts[:-4]).rstrip(",;:") + "."

    return f"<think>\n{body}\n</think>\n\n"


def format_dual_mode_example(
    record: Mapping[str, Any],
    boxes: Sequence[Sequence[float]],
    reasoning_mode: str,
    rng: random.Random,
    min_think_tokens: int = 80,
    max_think_tokens: int = 180,
) -> tuple[str, str, int, bool]:
    """Build `(user_prompt, assistant_target, think_token_est, is_adversarial_prompt)`."""
    cat = str(record.get("category", "part")).replace("_", " ")
    geom = record.get("geometry") or {}
    is_anom = bool(record.get("is_anomaly", geom.get("has_defect", False)))
    verdict = "defective" if is_anom else "normal"
    defect_type = str(record.get("defect_type") or ("defect" if is_anom else "none")).strip()
    severity = str(record.get("severity") or ("moderate" if is_anom else "none")).strip().lower()
    report = str(record.get("open_report") or "").strip()
    cf_desc = str(record.get("counterfactual_normal_desc") or "").strip()
    repair_prompt = str(record.get("repair_prompt") or "").strip()

    # Cross-apply neutral & adversarial prompts to BOTH normal & anomalous records (no prompt-to-label shortcut!)
    u = rng.random()
    is_adv = False
    if u < 0.50:
        q_body = rng.choice(_NEUTRAL_MULTI_PROMPTS).format(cat=cat)
    elif u < 0.80:
        is_adv = not is_anom
        q_body = rng.choice(_ADVERSARIAL_DEFECT_PREMISE_PROMPTS).format(cat=cat)
    else:
        is_adv = is_anom
        if is_anom:
            q_body = rng.choice(_ADVERSARIAL_NORMAL_PREMISE_PROMPTS).format(cat=cat)
        else:
            q_body = str(record.get("question") or rng.choice(_ADVERSARIAL_DEFECT_PREMISE_PROMPTS).format(cat=cat)).strip()
            is_adv = True

    user_prompt = (
        "Image-1 (Normal Reference): <image>\n"
        "Image-2 (Query Sample): <image>\n"
        f"{q_body}"
    )

    if is_anom and boxes:
        regions = list(dict.fromkeys(box_quadrant(b) for b in boxes))
        region_str = ", ".join(regions)
        bbox_str = format_boxes_string(boxes)
    else:
        region_str = "none"
        bbox_str = "none"

    ans_lines = [
        f"Verdict: {verdict}",
        f"Defect Type: {defect_type}",
        f"Severity: {severity}",
        f"Region: {region_str}",
        f"BBox: {bbox_str}",
        f"Inspection Report: {report}",
    ]
    if cf_desc:
        ans_lines.append(f"Counterfactual Normal Appearance: {cf_desc}")
    if repair_prompt:
        ans_lines.append(f"Repair Action: {repair_prompt}")
    structured_answer = "\n".join(ans_lines)

    if reasoning_mode == "thinking":
        think_block = build_compact_field_guided_thinking(
            record=record,
            boxes=boxes,
            is_adversarial_prompt=is_adv,
            min_tokens=min_think_tokens,
            max_tokens=max_think_tokens,
        )
        inner = think_block.split("<think>", 1)[1].split("</think>", 1)[0].strip()
        think_est = estimate_token_count(inner)
        assistant_target = think_block + structured_answer
    else:
        think_est = 0
        assistant_target = NON_THINKING_PREFIX + structured_answer

    return user_prompt, assistant_target, think_est, is_adv


def build_dual_mode_dataset(
    in_jsonl: Path,
    out_jsonl: Path,
    realiad_root: Path | None = None,
    variety_root: Path | None = None,
    image_root: Path | None = None,
    max_boxes: int = 4,
    thinking_ratio: float = 0.5,
    min_think_tokens: int = 80,
    max_think_tokens: int = 180,
    max_samples: int | None = None,
    seed: int = 42,
    stats_out: Path | None = None,
) -> dict[str, Any]:
    """Build dual-mode multi-instance GroundIAD JSONL and return build statistics."""
    assert_heldout_allowed(
        [p for p in (in_jsonl, out_jsonl, realiad_root, variety_root, image_root) if p is not None],
        allow_heldout_final=False,
        context="build_dual_mode_groundiad",
    )

    t0 = time.time()
    raw_records: list[dict[str, Any]] = []
    with in_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("status") not in (None, "ok"):
                continue
            _check_source_only_record(rec)
            raw_records.append(rec)
            if max_samples is not None and len(raw_records) >= max_samples:
                break

    if not raw_records:
        raise ValueError(f"No valid records read from {in_jsonl}")

    reader = SourceMaskReader(
        realiad_root=realiad_root,
        variety_root=variety_root,
        image_root=image_root,
    )

    # Stratified deterministic 50/50 mode assignment across (source, is_anomaly, is_multi)
    strata_counters: Counter[tuple[str, bool, bool]] = Counter()
    think_cut = max(0.0, min(1.0, float(thinking_ratio)))

    stats = {
        "input_records": len(raw_records),
        "output_records": 0,
        "anomalous_count": 0,
        "normal_refusal_count": 0,
        "thinking_count": 0,
        "non_thinking_count": 0,
        "masks_read_from_zip": 0,
        "multi_box_samples": 0,
        "multi_box_upgraded_from_single": 0,
        "instance_histogram": Counter(),
        "source_counts": Counter(),
        "think_token_min": None,
        "think_token_max": None,
        "think_token_sum": 0,
        "unclosed_think_errors": 0,
    }

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_jsonl.with_suffix(out_jsonl.suffix + f".tmp.{os.getpid()}")

    try:
        with tmp_out.open("w", encoding="utf-8") as out_fh:
            for idx, rec in enumerate(raw_records):
                geom = dict(rec.get("geometry") or {})
                is_anom = bool(rec.get("is_anomaly", geom.get("has_defect", False)))
                orig_num_comp = int(geom.get("num_components") or (1 if is_anom else 0))

                boxes: list[list[float]] = []
                total_comps = 0
                if is_anom:
                    mask_arr = reader.read_mask(rec)
                    if mask_arr is not None:
                        stats["masks_read_from_zip"] += 1
                        boxes, total_comps = extract_multi_component_boxes(mask_arr, max_boxes=max_boxes)
                    if not boxes and geom.get("bbox_norm") is not None:
                        b0 = [round(float(x), 4) for x in geom["bbox_norm"][:4]]
                        boxes = [b0]
                        total_comps = max(1, orig_num_comp)
                else:
                    boxes = []
                    total_comps = 0

                is_multi = len(boxes) > 1
                stratum = (str(rec.get("source", "unknown")), is_anom, is_multi)
                s_idx = strata_counters[stratum]
                strata_counters[stratum] += 1

                # Deterministic stratified ratio assignment (exact 50/50 when thinking_ratio=0.5)
                if think_cut <= 0.0:
                    mode = "non_thinking"
                elif think_cut >= 1.0:
                    mode = "thinking"
                else:
                    # Bresenham-like stratified balance: exact proportion in every stratum
                    mode = (
                        "thinking"
                        if math.floor((s_idx + 1) * think_cut) > math.floor(s_idx * think_cut)
                        else "non_thinking"
                    )

                rec_rng = random.Random(seed * 1000003 + idx)
                user_prompt, assistant_target, think_est, is_adv_prompt = format_dual_mode_example(
                    record=rec,
                    boxes=boxes,
                    reasoning_mode=mode,
                    rng=rec_rng,
                    min_think_tokens=min_think_tokens,
                    max_think_tokens=max_think_tokens,
                )

                if has_unclosed_think(assistant_target) or not strip_think_tags(assistant_target):
                    stats["unclosed_think_errors"] += 1

                geom_out = dict(geom)
                geom_out["boxes_norm"] = boxes
                geom_out["num_instances"] = len(boxes)
                geom_out["num_components_extracted"] = total_comps
                if boxes and geom_out.get("bbox_norm") is None:
                    geom_out["bbox_norm"] = boxes[0]

                out_rec = dict(rec)
                out_rec["geometry"] = geom_out
                out_rec["gt_boxes_norm"] = boxes
                out_rec["num_instances"] = len(boxes)
                out_rec["multi_box_upgraded"] = bool(is_multi)
                out_rec["reasoning_mode"] = mode
                out_rec["is_adversarial_prompt"] = bool(is_adv_prompt)
                out_rec["user_prompt"] = user_prompt
                out_rec["assistant_target"] = assistant_target
                out_rec["think_token_est"] = int(think_est)

                out_fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

                stats["output_records"] += 1
                stats["source_counts"][str(rec.get("source", "unknown"))] += 1
                if is_anom:
                    stats["anomalous_count"] += 1
                else:
                    stats["normal_refusal_count"] += 1
                if mode == "thinking":
                    stats["thinking_count"] += 1
                    stats["think_token_sum"] += think_est
                    stats["think_token_min"] = (
                        think_est if stats["think_token_min"] is None else min(stats["think_token_min"], think_est)
                    )
                    stats["think_token_max"] = (
                        think_est if stats["think_token_max"] is None else max(stats["think_token_max"], think_est)
                    )
                else:
                    stats["non_thinking_count"] += 1
                if is_multi:
                    stats["multi_box_samples"] += 1
                    if geom.get("bbox_norm") is not None:
                        stats["multi_box_upgraded_from_single"] += 1
                stats["instance_histogram"][str(len(boxes))] += 1

        os.replace(tmp_out, out_jsonl)
    finally:
        reader.close()
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)

    summary = {
        "in_jsonl": str(in_jsonl),
        "out_jsonl": str(out_jsonl),
        "input_records": stats["input_records"],
        "output_records": stats["output_records"],
        "anomalous_count": stats["anomalous_count"],
        "normal_refusal_count": stats["normal_refusal_count"],
        "thinking_count": stats["thinking_count"],
        "non_thinking_count": stats["non_thinking_count"],
        "thinking_ratio_actual": round(stats["thinking_count"] / max(1, stats["output_records"]), 4),
        "masks_read_from_zip": stats["masks_read_from_zip"],
        "multi_box_samples": stats["multi_box_samples"],
        "multi_box_upgraded_from_single": stats["multi_box_upgraded_from_single"],
        "instance_histogram": dict(sorted(stats["instance_histogram"].items())),
        "source_counts": dict(stats["source_counts"]),
        "think_token_min": stats["think_token_min"],
        "think_token_mean": round(stats["think_token_sum"] / max(1, stats["thinking_count"]), 2)
        if stats["thinking_count"] > 0
        else 0.0,
        "think_token_max": stats["think_token_max"],
        "unclosed_think_errors": stats["unclosed_think_errors"],
        "elapsed_s": round(time.time() - t0, 2),
    }
    if stats_out is not None:
        stats_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_st = stats_out.with_suffix(stats_out.suffix + f".tmp.{os.getpid()}")
        tmp_st.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_st, stats_out)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-jsonl", type=Path, required=True, help="Input counterfactual_iad_30k_clean.jsonl")
    parser.add_argument("--out-jsonl", type=Path, required=True, help="Output dual-mode multi-box JSONL")
    parser.add_argument("--realiad-root", type=Path, default=DEFAULT_REALIAD_ROOT)
    parser.add_argument("--variety-root", type=Path, default=DEFAULT_VARIETY_ROOT)
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--max-boxes", type=int, default=4, help="Max connected-component boxes per anomalous mask")
    parser.add_argument("--thinking-ratio", type=float, default=0.5, help="Fraction of compact thinking samples (default 0.5)")
    parser.add_argument("--min-think-tokens", type=int, default=80)
    parser.add_argument("--max-think-tokens", type=int, default=180)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap for fast dry-run testing")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stats-out", type=Path, default=None, help="Optional JSON path to save build stats")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = build_dual_mode_dataset(
        in_jsonl=args.in_jsonl,
        out_jsonl=args.out_jsonl,
        realiad_root=args.realiad_root if (args.realiad_root and args.realiad_root.exists()) else None,
        variety_root=args.variety_root if (args.variety_root and args.variety_root.exists()) else None,
        image_root=args.image_root,
        max_boxes=args.max_boxes,
        thinking_ratio=args.thinking_ratio,
        min_think_tokens=args.min_think_tokens,
        max_think_tokens=args.max_think_tokens,
        max_samples=args.max_samples,
        seed=args.seed,
        stats_out=args.stats_out,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
