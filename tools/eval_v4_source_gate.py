#!/usr/bin/env python3
"""UniFlow-IAD v4 Clean `source_dev_v4` Multi-GPU Gate Evaluator & Model Selector.

Strictly evaluates and selects Path-2 Recovery SFT (`s64`/`s96`/`s128`) and
Stage-2 RL (`s4`/`s8`/`s12`) checkpoints on the isolated, zero-leakage
`source_dev_v4.jsonl` suite (6 unseen `V3_SOURCE_DEV_CATEGORIES` only).

Capabilities:
  1. 8-GPU sharded inference (`rank/world_size`) with direct non-thinking
     decoding, per-record atomic JSONL writes, and crash resume.
  2. Pure-CPU `--score-only` scoring implementing the full Source-Dev gate suite
     (`score_v4_source_dev`):
       - Clean 4-choice semantic MCQ (overall, per-axis, and 4-image group all-4 rate)
       - Same-image A/B dual-order AD bias audit (`Yes@A` vs `Yes@B`, `No@A` vs
         `No@B`, semantic inconsistency rate, fixed-B count, sens/spec)
       - Grounding (`ACC@0.5`, `Union mIoU`, normal zero-box rate, redundant box mean)
       - Interactive Routing (macro-F1, `REPAIR` valid-box rate, `INJECT` F1,
         `NONE` false `<img>` trigger rate, defective-NONE vs normal-hold-NONE)
       - Relational / Logical accuracy & localization metrics
  3. Multi-candidate comparison (`--compare Base=... s300=... s64=... ...`) with
     deltas vs `s300` and `Base`, `image_member`-clustered paired bootstrap 95% CIs,
     per-gate PASS/FAIL matrix, structured JSON, and concise Markdown table.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from iadu.data.v3_source_split import (  # noqa: E402
    RELATIONAL_SHAM_TYPE,
    V3_SOURCE_DEV_CATEGORIES,
)
from iadu.eval.open_bench import (  # noqa: E402
    extract_bboxes,
    parse_mcq_choice,
    rasterized_union_iou,
    strip_think_tags,
)
from iadu.fixpoint.train_und_lora import parse_explicit_verdict  # noqa: E402
from tools.eval_v3_source_dev import (  # noqa: E402
    _SPURIOUS_IMG_TRIGGER_RE,
    _extract_turn_action,
    assert_strict_v3_source_dev_record,
)

EVAL_FLAGS = ("--merge-peft", "--mot-bridge-ckpt", "none", "--disable-thinking")


def write_json(path: Path, value: dict[str, Any]) -> None:
    pending = path.with_name(f".{path.name}.tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def gpu_devices() -> list[str]:
    count = int(os.environ.get("NUM_GPUS", "8"))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = [device.strip() for device in visible.split(",")] if visible is not None else [str(i) for i in range(count)]
    if count < 1 or len(devices) < count or len(set(devices)) != len(devices) or any(not item or item == "-1" for item in devices):
        raise ValueError(f"NUM_GPUS={count} is incompatible with CUDA_VISIBLE_DEVICES={visible!r}")
    return devices[:count]


def file_revision(path: Path) -> dict[str, Any]:
    info = path.stat()
    return {"path": str(path.resolve()), "size": info.st_size, "mtime_ns": info.st_mtime_ns}
from tools.synth_privileged_deep_groundiad import (  # noqa: E402
    _ACTION_LINE_RE,
    ActionTag,
    _parse_pipe_params,
    parse_action_tags,
    strip_action_tags,
)


DEFAULT_DATA_ROOT = Path("data")

CANONICAL_MCQ_AXES: tuple[str, ...] = (
    "defect_analysis",
    "defect_classification",
    "defect_description",
    "object_structure_details",
    "defect_loc",
)

MCQ_AXIS_ALIASES: dict[str, str] = {
    "defect_analysis": "defect_analysis",
    "defect_cls": "defect_classification",
    "defect_classification": "defect_classification",
    "defect_desc": "defect_description",
    "defect_description": "defect_description",
    "object_structure_details": "object_structure_details",
    "defect_loc": "defect_loc",
}

ROUTING_ACTIONS: tuple[str, ...] = ("NONE", "REPAIR", "INJECT")
_GATE_EPS = 1e-12

_SIGNED_NUM = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
_STRICT_BRACKET_4_RE = re.compile(
    rf"(?:\[|\()\s*({_SIGNED_NUM})\s*,\s*({_SIGNED_NUM})\s*,\s*({_SIGNED_NUM})\s*,\s*({_SIGNED_NUM})\s*(?:\]|\))"
)


@dataclass(frozen=True)
class GateThresholds:
    """Source-Dev hard gate thresholds for `source_dev_v4` model selection."""

    max_yes_order_gap: float = 0.03
    max_no_order_gap: float = 0.03
    max_semantic_inconsistency_rate: float = 0.03
    min_grounding_acc_at_05: float = 0.58
    min_normal_zero_box_rate: float = 0.75
    min_routing_macro_f1: float = 0.93
    min_repair_valid_box_rate: float = 0.90
    max_none_false_img_trigger_count: int = 0


DEFAULT_GATE_THRESHOLDS = GateThresholds()


# ---------------------------------------------------------------------------
# 1. Atomic I/O, Suite Loading, and Prediction Loading / Validation
# ---------------------------------------------------------------------------


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically replace `path` via sibling temp file + fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Atomically serialize JSONL rows to `path` via temp file + fsync + replace."""
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    atomic_write_text(path, payload)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _prediction_row_matches_item(pred: Mapping[str, Any], item: Mapping[str, Any]) -> bool:
    if str(pred.get("id") or "") != str(item["id"]):
        return False
    turns = pred.get("assistant_turns")
    if turns is None and isinstance(pred.get("response"), str):
        turns = [pred["response"]]
    if not isinstance(turns, list):
        return False
    expected_turns = item.get("model_input", {}).get("user_turns") or []
    if len(turns) != len(expected_turns):
        return False
    if not all(isinstance(t, str) for t in turns):
        return False
    if "axis" in pred and pred["axis"] != item["axis"]:
        return False
    if "sub_axis" in pred and pred["sub_axis"] != item["sub_axis"]:
        return False
    return True


def load_partial_shard_jsonl(
    path: Path,
    expected_by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Load valid completed rows from a shard JSONL, discarding truncated/corrupt lines."""
    if not path.is_file():
        return [], 0
    valid_by_id: dict[str, dict[str, Any]] = {}
    corrupt_or_ignored = 0
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            s = raw_line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                corrupt_or_ignored += 1
                continue
            if not isinstance(obj, dict):
                corrupt_or_ignored += 1
                continue
            rid = str(obj.get("id") or "")
            ref = expected_by_id.get(rid)
            if ref is None or not _prediction_row_matches_item(obj, ref):
                corrupt_or_ignored += 1
                continue
            valid_by_id[rid] = obj
    # Preserve deterministic expected order
    ordered = [valid_by_id[rid] for rid in expected_by_id if rid in valid_by_id]
    return ordered, corrupt_or_ignored


def load_v4_source_dev_suite(path: Path) -> list[dict[str, Any]]:
    """Load and strictly validate a `source_dev_v4.jsonl` suite."""
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"Empty source_dev_v4 suite: {path}")
    ids = [str(r.get("id") or "") for r in rows]
    if any(not rid for rid in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Missing or duplicate IDs in source_dev_v4 suite: {path}")

    swap_pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        assert_strict_v3_source_dev_record(row, context="eval_v4_source_gate")
        mi = row.get("model_input")
        if not isinstance(mi, Mapping):
            raise ValueError(f"Missing model_input for {row['id']}")
        turns = mi.get("user_turns")
        if not isinstance(turns, list) or not turns or not all(isinstance(t, str) and t.strip() for t in turns):
            raise ValueError(f"Invalid model_input.user_turns for {row['id']}")
        if row.get("swap_pair_id"):
            swap_pairs[str(row["swap_pair_id"])].append(row)

    for spid, pair in swap_pairs.items():
        if len(pair) != 2:
            raise ValueError(f"Incomplete swap_pair_id={spid!r}: expected 2 rows, got {len(pair)}")
        orders = {str(r.get("swap_order") or "").upper() for r in pair}
        if orders != {"AB", "BA"}:
            raise ValueError(f"swap_pair_id={spid!r} must contain AB and BA orders; got {orders}")
    return rows


def load_predictions_from_path(path: Path) -> list[dict[str, Any]]:
    """Load predictions from either a single JSONL file or an eval directory."""
    resolved = path.resolve(strict=True)
    if resolved.is_file():
        return read_jsonl(resolved)
    if resolved.is_dir():
        merged = resolved / "predictions.jsonl"
        if merged.is_file():
            return read_jsonl(merged)
        shards = sorted(resolved.glob("shard_*.jsonl"))
        if not shards:
            raise FileNotFoundError(
                f"No predictions.jsonl or shard_*.jsonl found in directory: {resolved}"
            )
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for sp in shards:
            for row in read_jsonl(sp):
                rid = str(row.get("id") or "")
                if rid and rid not in seen:
                    seen.add(rid)
                    rows.append(row)
        return rows
    raise ValueError(f"Unsupported predictions path: {path}")


def validate_v4_predictions(
    predictions: Sequence[Mapping[str, Any]],
    suite_items: Sequence[Mapping[str, Any]],
    *,
    require_complete: bool = True,
) -> dict[str, Mapping[str, Any]]:
    """Validate prediction schema and return `{id: pred_row}` mapping."""
    expected_by_id = {str(it["id"]): it for it in suite_items}
    pred_by_id: dict[str, Mapping[str, Any]] = {}
    duplicates: list[str] = []
    extra: list[str] = []
    for pred in predictions:
        rid = str(pred.get("id") or "")
        if not rid:
            raise ValueError("Prediction row missing 'id'")
        if rid in pred_by_id:
            duplicates.append(rid)
            continue
        if rid not in expected_by_id:
            extra.append(rid)
            continue
        if not _prediction_row_matches_item(pred, expected_by_id[rid]):
            raise ValueError(f"Prediction schema mismatch for id={rid!r}")
        pred_by_id[rid] = pred

    if duplicates:
        raise ValueError(f"Duplicate prediction IDs ({len(duplicates)}): {duplicates[:5]}")
    if extra:
        raise ValueError(f"Unexpected prediction IDs not in suite ({len(extra)}): {extra[:5]}")
    missing = [rid for rid in expected_by_id if rid not in pred_by_id]
    if require_complete and missing:
        raise ValueError(
            f"Incomplete predictions: evaluated {len(pred_by_id)}/{len(expected_by_id)}, "
            f"missing {len(missing)} IDs (sample: {missing[:5]})"
        )
    return pred_by_id


# ---------------------------------------------------------------------------
# 2. Helpers: Canonical MCQ Axis, Box & Repair Tag Validation, Cluster Keys
# ---------------------------------------------------------------------------


def canonical_mcq_axis(item: Mapping[str, Any]) -> str:
    gt = item.get("ground_truth") or {}
    raw = str(
        gt.get("mcq_axis")
        or item.get("mcq_axis")
        or item.get("replay_task")
        or item.get("sub_axis")
        or "unknown"
    ).strip()
    return MCQ_AXIS_ALIASES.get(raw, raw)


def cluster_key_for_item(item: Mapping[str, Any]) -> str:
    """Cluster key for paired bootstrap: prioritize `image_member` -> `image_path` -> `id`."""
    mi = item.get("model_input") or {}
    im = str(mi.get("image_member") or item.get("image_member") or "").strip()
    if im:
        return im
    ip = str(mi.get("image_path") or item.get("image_path") or "").strip()
    if ip:
        return ip
    return str(item["id"])


def _safe_rate(num: int | float, den: int | float, digits: int = 4) -> float:
    return round(float(num) / float(den), digits) if den > 0 else 0.0


def _raw_turns(pred: Mapping[str, Any]) -> list[str]:
    turns = pred.get("assistant_turns")
    if isinstance(turns, list) and turns:
        return [str(t) for t in turns]
    return [str(pred.get("response") or "")]


def _extract_strict_valid_norm_boxes(raw_bbox_expr: str) -> tuple[bool, list[list[float]]]:
    """Validate that a REPAIR/INJECT `bbox=` parameter contains >=1 strictly valid `[0,1]` boxes.

    Rejects:
      - missing/empty bbox expression
      - negative coordinates or coordinates > 1.0
      - reversed coordinates (`x1 >= x2` or `y1 >= y2`)
      - degenerate zero-area boxes (`(x2 - x1) <= 1e-6` or `(y2 - y1) <= 1e-6`)
    """
    expr = str(raw_bbox_expr or "").strip()
    if not expr:
        return False, []
    matches = list(_STRICT_BRACKET_4_RE.finditer(expr))
    if not matches:
        return False, []
    boxes: list[list[float]] = []
    for m in matches:
        try:
            x1, y1, x2, y2 = (float(m.group(i)) for i in range(1, 5))
        except ValueError:
            return False, []
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return False, []
        if x1 < 0.0 or y1 < 0.0 or x2 > 1.0 or y2 > 1.0:
            return False, []
        if (x2 - x1) <= 1e-6 or (y2 - y1) <= 1e-6:
            return False, []
        boxes.append([round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)])
    return bool(boxes), boxes


def inspect_action_tag_boxes(turn_text: str, action_type: str) -> tuple[bool, list[list[float]]]:
    """Verify native-`<img>` tags of `action_type` exist and EVERY tag carries valid `[0, 1]` boxes."""
    tags: list[ActionTag] = [
        t for t in parse_action_tags(turn_text, require_native_img=True) if t.action == action_type
    ]
    if not tags:
        return False, []
    all_boxes: list[list[float]] = []
    for tag in tags:
        if not tag.target_boxes_norm:
            return False, []
        m = _ACTION_LINE_RE.search(tag.raw)
        if not m:
            return False, []
        params = _parse_pipe_params(m.group(2) or "")
        raw_bbox = params.get("bbox") or params.get("target_bbox") or ""
        ok, boxes = _extract_strict_valid_norm_boxes(raw_bbox)
        if not ok or not boxes:
            return False, []
        all_boxes.extend(boxes)
    return bool(all_boxes), all_boxes


def _turn_has_any_img_trigger(turn_text: str) -> bool:
    txt = turn_text or ""
    if parse_action_tags(txt, require_native_img=True):
        return True
    return bool(_SPURIOUS_IMG_TRIGGER_RE.search(txt))


def _resolve_yes_no_letters(item: Mapping[str, Any]) -> tuple[str, str]:
    """Determine `(yes_letter, no_letter)` for a binary AD swap-pair item."""
    gt = item["ground_truth"]
    is_anom = bool(gt.get("is_anomaly", False))
    gt_ans = str(gt.get("mcq_answer") or "").strip().upper()
    if gt_ans not in ("A", "B"):
        raise ValueError(f"Swap-pair item {item['id']} must have mcq_answer in {{A, B}}, got {gt_ans!r}")
    other = "B" if gt_ans == "A" else "A"
    if is_anom:
        yes_letter, no_letter = gt_ans, other
    else:
        no_letter, yes_letter = gt_ans, other
    return yes_letter, no_letter


# ---------------------------------------------------------------------------
# 3. Pre-Parsed Representation & Full Source-Dev Gate Scorer (`score_v4_source_dev`)
# ---------------------------------------------------------------------------


@dataclass
class _ParsedFourChoiceRow:
    item_id: str
    cluster_key: str
    axis: str
    group_id: str | None
    group_size: int | None
    pred_letter: str | None
    gt_letter: str
    correct: bool


@dataclass
class _ParsedSwapPair:
    swap_pair_id: str
    cluster_key: str
    is_anomaly: bool
    # `yes_at_a` corresponds to options A=Yes, B=No (`AB`); `yes_at_b` to A=No, B=Yes (`BA`).
    pred_letter_yes_at_a: str | None
    pred_letter_yes_at_b: str | None
    sem_yes_at_a: str  # "yes" | "no" | "unparsed"
    sem_yes_at_b: str  # "yes" | "no" | "unparsed"
    hit_yes_at_a: bool  # anomaly: A=Yes hit; normal: unused (False)
    hit_yes_at_b: bool  # anomaly: B=Yes hit; normal: unused (False)
    hit_no_at_a: bool   # normal: A=No (i.e. BA order) hit
    hit_no_at_b: bool   # normal: B=No (i.e. AB order) hit
    opposite_semantic: bool
    inconsistent_semantic: bool
    has_unparsed: bool
    always_b: bool
    always_a: bool
    both_correct: bool


@dataclass
class _ParsedGroundingRow:
    item_id: str
    cluster_key: str
    sub_axis: str
    is_anomaly: bool
    area_pct: float
    n_gt_boxes: int
    n_pred_boxes: int
    redundant_boxes: int
    verdict: str
    union_iou: float
    acc_at_05: bool
    emitted_box: bool
    normal_zero_box: bool
    normal_clean_spec: bool


@dataclass
class _ParsedRoutingRow:
    item_id: str
    cluster_key: str
    routing_view: str
    expected_action: str
    expected_trigger_turn: int | None
    is_anomaly: bool
    effective_pred_action: str
    turn_actions: tuple[str, ...]
    spurious_img: bool
    premature_t1: bool
    view_correct: bool
    none_false_img_trigger: bool
    verdict_correct: bool
    repair_action_correct: bool
    repair_valid_box: bool
    repair_box_iou: float | None
    inject_action_correct: bool
    inject_valid_box: bool


@dataclass
class _ParsedLogicalRow:
    item_id: str
    cluster_key: str
    logical_type: str
    is_anomaly: bool
    n_gt_boxes: int
    n_pred_boxes: int
    redundant_boxes: int
    verdict: str
    verdict_correct: bool
    union_iou: float
    acc_at_05: bool
    emitted_box: bool
    normal_zero_box: bool
    normal_clean_spec: bool


@dataclass
class _ParsedCandidate:
    expected_count: int
    evaluated_count: int
    missing_ids: list[str]
    four_choice_rows: list[_ParsedFourChoiceRow]
    swap_pairs: list[_ParsedSwapPair]
    grounding_rows: list[_ParsedGroundingRow]
    routing_rows: list[_ParsedRoutingRow]
    logical_rows: list[_ParsedLogicalRow]
    all_cluster_keys: list[str]


def _preparse_candidate(
    suite_items: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    *,
    require_complete: bool = False,
) -> _ParsedCandidate:
    for it in suite_items:
        assert_strict_v3_source_dev_record(it, context="score_v4_source_dev")
    pred_by_id = validate_v4_predictions(predictions, suite_items, require_complete=require_complete)

    missing_ids: list[str] = []
    four_choice_rows: list[_ParsedFourChoiceRow] = []
    swap_raw: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    grounding_rows: list[_ParsedGroundingRow] = []
    routing_rows: list[_ParsedRoutingRow] = []
    logical_rows: list[_ParsedLogicalRow] = []
    cluster_set: dict[str, None] = {}

    for it in suite_items:
        iid = str(it["id"])
        if iid not in pred_by_id:
            missing_ids.append(iid)
            continue
        pr = pred_by_id[iid]
        ck = cluster_key_for_item(it)
        cluster_set[ck] = None
        ax = str(it.get("axis") or "")
        tb = str(it.get("task_bucket") or "").lower()
        gt = it["ground_truth"]

        # 1. Swap-pair AD vs 4-choice semantic MCQ
        if it.get("swap_pair_id"):
            swap_raw[str(it["swap_pair_id"])].append((it, pr))
        elif ax == "fine_grained_mcq" or tb == "mcq":
            opts = gt.get("mcq_options") or {}
            gt_ans = str(gt["mcq_answer"]).strip().upper()
            raw = _raw_turns(pr)[0]
            cleaned = strip_think_tags(raw)
            pred_ltr = parse_mcq_choice(cleaned, options=opts if isinstance(opts, dict) else None)
            gid_raw = it.get("group_id") or it.get("replay_group_id")
            gsize_raw = it.get("group_size") or it.get("replay_group_size")
            four_choice_rows.append(
                _ParsedFourChoiceRow(
                    item_id=iid,
                    cluster_key=ck,
                    axis=canonical_mcq_axis(it),
                    group_id=str(gid_raw) if gid_raw else None,
                    group_size=int(gsize_raw) if gsize_raw is not None else None,
                    pred_letter=pred_ltr,
                    gt_letter=gt_ans,
                    correct=(pred_ltr == gt_ans),
                )
            )
        # 2. Grounding
        elif ax == "multibox_grounding" or tb == "box":
            is_anom = bool(gt.get("is_anomaly", False))
            gt_boxes = [list(b) for b in (gt.get("gt_boxes_norm") or []) if len(b) == 4]
            raw = _raw_turns(pr)[0]
            cleaned = strip_action_tags(strip_think_tags(raw))
            pred_boxes = extract_bboxes(cleaned)
            verdict = parse_explicit_verdict(cleaned, task_type="open_report", n_pred_boxes=len(pred_boxes))
            n_gt = len(gt_boxes)
            n_pred = len(pred_boxes)
            u_iou = float(rasterized_union_iou(pred_boxes, gt_boxes)) if (is_anom and pred_boxes and gt_boxes) else 0.0
            grounding_rows.append(
                _ParsedGroundingRow(
                    item_id=iid,
                    cluster_key=ck,
                    sub_axis=str(it.get("sub_axis") or ("normal" if not is_anom else "standard")),
                    is_anomaly=is_anom,
                    area_pct=float(gt.get("area_pct", 100.0)),
                    n_gt_boxes=n_gt,
                    n_pred_boxes=n_pred,
                    redundant_boxes=max(0, n_pred - n_gt),
                    verdict=verdict,
                    union_iou=u_iou,
                    acc_at_05=(u_iou >= 0.5) if is_anom else False,
                    emitted_box=(n_pred > 0),
                    normal_zero_box=(n_pred == 0) if not is_anom else False,
                    normal_clean_spec=(verdict == "normal" and n_pred == 0) if not is_anom else False,
                )
            )
        # 3. Interactive Routing
        elif ax == "turn_independent_routing" or tb == "action":
            view = str(gt.get("routing_view") or it.get("sub_axis") or "")
            exp_act = str(gt.get("expected_action") or "NONE").upper()
            exp_turn = gt.get("expected_trigger_turn")
            is_anom = bool(gt.get("is_anomaly", False))
            gt_boxes = [list(b) for b in (gt.get("gt_boxes_norm") or []) if len(b) == 4]
            turns_out = _raw_turns(pr)
            turn_acts = tuple(_extract_turn_action(t) for t in turns_out)
            spurious_img = any(a == "SPURIOUS_IMG" for a in turn_acts)
            premature_t1 = (len(turn_acts) >= 2 and turn_acts[0] != "NONE")

            # Any img trigger on any turn for NONE is a hard violation.
            any_img_trigger = any(_turn_has_any_img_trigger(t) for t in turns_out)
            none_false_img = (exp_act == "NONE") and (any_img_trigger or any(a != "NONE" for a in turn_acts))

            # Effective action for confusion matrix:
            # For NONE: if ANY turn fires a non-NONE action/spurious img, expose that violation!
            if exp_act == "NONE":
                non_none = [a for a in turn_acts if a != "NONE"]
                eff_pred = non_none[0] if non_none else ("SPURIOUS_IMG" if any_img_trigger else "NONE")
            else:
                eff_pred = turn_acts[-1] if turn_acts else "NONE"

            # Protocol view accuracy + trigger turn inspection
            trig_turn_idx = (int(exp_turn) - 1) if exp_turn is not None else (len(turns_out) - 1)
            trig_text = turns_out[trig_turn_idx] if (0 <= trig_turn_idx < len(turns_out)) else (turns_out[-1] if turns_out else "")
            if exp_act == "NONE":
                view_ok = not none_false_img
            elif exp_turn == 1:
                view_ok = bool(turn_acts and turn_acts[0] == exp_act)
            else:
                view_ok = (not premature_t1) and (eff_pred == exp_act)

            # Verdict accuracy on diagnostic text (useful for NONE defective vs normal hold breakdown)
            diag_text = strip_action_tags(strip_think_tags(turns_out[-1] if turns_out else ""))
            diag_boxes = extract_bboxes(diag_text)
            diag_verdict = parse_explicit_verdict(diag_text, task_type="open_report", n_pred_boxes=len(diag_boxes))
            verdict_ok = (diag_verdict == ("defective" if is_anom else "normal"))

            # REPAIR valid-box check
            repair_act_ok = (exp_act == "REPAIR") and view_ok
            repair_valid_box = False
            repair_box_iou: float | None = None
            if repair_act_ok:
                ok_boxes, r_boxes = inspect_action_tag_boxes(trig_text, "REPAIR")
                repair_valid_box = ok_boxes
                if ok_boxes and gt_boxes:
                    repair_box_iou = float(rasterized_union_iou(r_boxes, gt_boxes))

            # INJECT valid-box check
            inject_act_ok = (exp_act == "INJECT") and view_ok
            inject_valid_box = False
            if inject_act_ok:
                inject_valid_box, _ = inspect_action_tag_boxes(trig_text, "INJECT")

            routing_rows.append(
                _ParsedRoutingRow(
                    item_id=iid,
                    cluster_key=ck,
                    routing_view=view,
                    expected_action=exp_act,
                    expected_trigger_turn=int(exp_turn) if exp_turn is not None else None,
                    is_anomaly=is_anom,
                    effective_pred_action=eff_pred,
                    turn_actions=turn_acts,
                    spurious_img=spurious_img,
                    premature_t1=premature_t1,
                    view_correct=view_ok,
                    none_false_img_trigger=none_false_img,
                    verdict_correct=verdict_ok,
                    repair_action_correct=repair_act_ok,
                    repair_valid_box=repair_valid_box,
                    repair_box_iou=repair_box_iou,
                    inject_action_correct=inject_act_ok,
                    inject_valid_box=inject_valid_box,
                )
            )
        # 4. Relational / Logical
        elif ax == "relational_logical" or tb == "logical":
            is_anom = bool(gt.get("is_anomaly", False))
            ltype = str(gt.get("logical_anomaly_type") or it.get("sub_axis") or RELATIONAL_SHAM_TYPE)
            gt_boxes = [list(b) for b in (gt.get("gt_boxes_norm") or []) if len(b) == 4]
            raw = _raw_turns(pr)[0]
            cleaned = strip_action_tags(strip_think_tags(raw))
            pred_boxes = extract_bboxes(cleaned)
            verdict = parse_explicit_verdict(cleaned, task_type="open_report", n_pred_boxes=len(pred_boxes))
            n_gt = len(gt_boxes)
            n_pred = len(pred_boxes)
            u_iou = float(rasterized_union_iou(pred_boxes, gt_boxes)) if (is_anom and pred_boxes and gt_boxes) else 0.0
            verdict_ok = (verdict == "defective") if is_anom else (verdict == "normal" and n_pred == 0)
            logical_rows.append(
                _ParsedLogicalRow(
                    item_id=iid,
                    cluster_key=ck,
                    logical_type=ltype,
                    is_anomaly=is_anom,
                    n_gt_boxes=n_gt,
                    n_pred_boxes=n_pred,
                    redundant_boxes=max(0, n_pred - n_gt),
                    verdict=verdict,
                    verdict_correct=verdict_ok,
                    union_iou=u_iou,
                    acc_at_05=(u_iou >= 0.5) if is_anom else False,
                    emitted_box=(n_pred > 0),
                    normal_zero_box=(n_pred == 0) if not is_anom else False,
                    normal_clean_spec=(verdict == "normal" and n_pred == 0) if not is_anom else False,
                )
            )

    # Assemble swap pairs
    swap_pairs: list[_ParsedSwapPair] = []
    for spid in sorted(swap_raw.keys()):
        members = swap_raw[spid]
        if len(members) != 2:
            if require_complete:
                raise ValueError(f"Incomplete predictions for swap_pair_id={spid!r}: got {len(members)}/2")
            continue
        by_yes_pos: dict[str, tuple[Mapping[str, Any], Mapping[str, Any], str, str]] = {}
        for it, pr in members:
            yes_l, no_l = _resolve_yes_no_letters(it)
            by_yes_pos[yes_l] = (it, pr, yes_l, no_l)
        if set(by_yes_pos.keys()) != {"A", "B"}:
            raise ValueError(
                f"swap_pair_id={spid!r} must place Yes at A in one row and Yes at B in the other"
            )
        it_ya, pr_ya, yes_ya, no_ya = by_yes_pos["A"]  # AB: A=Yes, B=No
        it_yb, pr_yb, yes_yb, no_yb = by_yes_pos["B"]  # BA: A=No, B=Yes
        is_anom = bool(it_ya["ground_truth"].get("is_anomaly", False))
        if is_anom != bool(it_yb["ground_truth"].get("is_anomaly", False)):
            raise ValueError(f"swap_pair_id={spid!r} has conflicting is_anomaly labels")

        opts_ya = it_ya["ground_truth"].get("mcq_options") or {"A": "Yes", "B": "No"}
        opts_yb = it_yb["ground_truth"].get("mcq_options") or {"A": "No", "B": "Yes"}
        pred_ya = parse_mcq_choice(strip_think_tags(_raw_turns(pr_ya)[0]), options=opts_ya)
        pred_yb = parse_mcq_choice(strip_think_tags(_raw_turns(pr_yb)[0]), options=opts_yb)

        sem_ya = "yes" if pred_ya == yes_ya else ("no" if pred_ya == no_ya else "unparsed")
        sem_yb = "yes" if pred_yb == yes_yb else ("no" if pred_yb == no_yb else "unparsed")

        hit_yes_at_a = is_anom and (pred_ya == "A")
        hit_yes_at_b = is_anom and (pred_yb == "B")
        # Normal: No@A is BA order (`it_yb`, where A=No, B=Yes); No@B is AB order (`it_ya`, where A=Yes, B=No).
        hit_no_at_a = (not is_anom) and (pred_yb == "A")
        hit_no_at_b = (not is_anom) and (pred_ya == "B")

        opposite = {sem_ya, sem_yb} == {"yes", "no"}
        has_unparsed = (sem_ya == "unparsed") or (sem_yb == "unparsed")
        inconsistent = opposite or has_unparsed
        always_b = (pred_ya == "B") and (pred_yb == "B")
        always_a = (pred_ya == "A") and (pred_yb == "A")
        both_correct = (hit_yes_at_a and hit_yes_at_b) if is_anom else (hit_no_at_a and hit_no_at_b)

        swap_pairs.append(
            _ParsedSwapPair(
                swap_pair_id=spid,
                cluster_key=cluster_key_for_item(it_ya),
                is_anomaly=is_anom,
                pred_letter_yes_at_a=pred_ya,
                pred_letter_yes_at_b=pred_yb,
                sem_yes_at_a=sem_ya,
                sem_yes_at_b=sem_yb,
                hit_yes_at_a=hit_yes_at_a,
                hit_yes_at_b=hit_yes_at_b,
                hit_no_at_a=hit_no_at_a,
                hit_no_at_b=hit_no_at_b,
                opposite_semantic=opposite,
                inconsistent_semantic=inconsistent,
                has_unparsed=has_unparsed,
                always_b=always_b,
                always_a=always_a,
                both_correct=both_correct,
            )
        )

    return _ParsedCandidate(
        expected_count=len(suite_items),
        evaluated_count=len(suite_items) - len(missing_ids),
        missing_ids=missing_ids,
        four_choice_rows=four_choice_rows,
        swap_pairs=swap_pairs,
        grounding_rows=grounding_rows,
        routing_rows=routing_rows,
        logical_rows=logical_rows,
        all_cluster_keys=list(cluster_set.keys()),
    )


def _evaluate_gates(
    *,
    ad_audit: Mapping[str, Any],
    grounding: Mapping[str, Any],
    routing: Mapping[str, Any],
    thresholds: GateThresholds,
) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}

    def _add_check(
        name: str,
        *,
        metric: str,
        value: float | int,
        op: str,
        threshold: float | int,
        applicable: bool,
        display: str,
    ) -> None:
        if not applicable:
            passed = False
        elif op == "<=":
            passed = float(value) <= float(threshold) + _GATE_EPS
        elif op == ">=":
            passed = float(value) >= float(threshold) - _GATE_EPS
        elif op == "==":
            passed = int(value) == int(threshold)
        else:
            raise ValueError(f"Unsupported gate op: {op}")
        checks[name] = {
            "metric": metric,
            "value": value,
            "op": op,
            "threshold": threshold,
            "applicable": applicable,
            "passed": passed,
            "status": "PASS" if passed else ("N/A" if not applicable else "FAIL"),
            "display": display,
        }

    _add_check(
        "ad_yes_order_gap_le_3pp",
        metric="ad_swap_audit.yes_order_gap",
        value=ad_audit["yes_order_gap"],
        op="<=",
        threshold=thresholds.max_yes_order_gap,
        applicable=ad_audit["n_anom_pairs"] > 0,
        display=f"AD Yes |B-A| = {ad_audit['yes_order_gap_pp']:.2f} pp <= {thresholds.max_yes_order_gap * 100:.1f} pp",
    )
    _add_check(
        "ad_no_order_gap_le_3pp",
        metric="ad_swap_audit.no_order_gap",
        value=ad_audit["no_order_gap"],
        op="<=",
        threshold=thresholds.max_no_order_gap,
        applicable=ad_audit["n_norm_pairs"] > 0,
        display=f"AD No |B-A| = {ad_audit['no_order_gap_pp']:.2f} pp <= {thresholds.max_no_order_gap * 100:.1f} pp",
    )
    _add_check(
        "ad_semantic_inconsistency_le_3pct",
        metric="ad_swap_audit.semantic_inconsistency_rate",
        value=ad_audit["semantic_inconsistency_rate"],
        op="<=",
        threshold=thresholds.max_semantic_inconsistency_rate,
        applicable=ad_audit["total_pairs"] > 0,
        display=(
            f"AD Semantic Inconsistency = {ad_audit['semantic_inconsistency_rate'] * 100:.2f}% "
            f"<= {thresholds.max_semantic_inconsistency_rate * 100:.1f}%"
        ),
    )
    _add_check(
        "grounding_acc_at_05_ge_58pct",
        metric="grounding.acc_at_05",
        value=grounding["acc_at_05"],
        op=">=",
        threshold=thresholds.min_grounding_acc_at_05,
        applicable=grounding["n_anom"] > 0,
        display=(
            f"Grounding ACC@0.5 = {grounding['acc_at_05'] * 100:.2f}% "
            f">= {thresholds.min_grounding_acc_at_05 * 100:.1f}%"
        ),
    )
    _add_check(
        "grounding_normal_zero_box_ge_75pct",
        metric="grounding.normal_zero_box_rate",
        value=grounding["normal_zero_box_rate"],
        op=">=",
        threshold=thresholds.min_normal_zero_box_rate,
        applicable=grounding["n_normal"] > 0,
        display=(
            f"Normal Zero-Box Rate = {grounding['normal_zero_box_rate'] * 100:.2f}% "
            f">= {thresholds.min_normal_zero_box_rate * 100:.1f}%"
        ),
    )
    _add_check(
        "routing_macro_f1_ge_93pct",
        metric="interactive_routing.routing_macro_f1",
        value=routing["routing_macro_f1"],
        op=">=",
        threshold=thresholds.min_routing_macro_f1,
        applicable=routing["total"] > 0,
        display=(
            f"Routing macro-F1 = {routing['routing_macro_f1'] * 100:.2f}% "
            f">= {thresholds.min_routing_macro_f1 * 100:.1f}%"
        ),
    )
    _add_check(
        "routing_repair_valid_box_ge_90pct",
        metric="interactive_routing.repair_valid_box_rate",
        value=routing["repair_valid_box_rate"],
        op=">=",
        threshold=thresholds.min_repair_valid_box_rate,
        applicable=routing["repair_total"] > 0,
        display=(
            f"REPAIR Valid-Box Rate = {routing['repair_valid_box_rate'] * 100:.2f}% "
            f">= {thresholds.min_repair_valid_box_rate * 100:.1f}%"
        ),
    )
    _add_check(
        "routing_none_false_img_eq_0",
        metric="interactive_routing.none_false_img_trigger_count",
        value=routing["none_false_img_trigger_count"],
        op="==",
        threshold=thresholds.max_none_false_img_trigger_count,
        applicable=routing["none_total"] > 0,
        display=(
            f"NONE False <img> Triggers = {routing['none_false_img_trigger_count']} "
            f"== {thresholds.max_none_false_img_trigger_count}"
        ),
    )

    failed = [name for name, ck in checks.items() if not ck["passed"]]
    num_passed = sum(1 for ck in checks.values() if ck["passed"])
    return {
        "thresholds": asdict(thresholds),
        "checks": checks,
        "num_passed": num_passed,
        "num_total": len(checks),
        "all_passed": len(failed) == 0,
        "failed_gates": failed,
    }


def _score_from_parsed(
    parsed: _ParsedCandidate,
    *,
    thresholds: GateThresholds = DEFAULT_GATE_THRESHOLDS,
) -> dict[str, Any]:
    # --- 1. Clean 4-choice Semantic MCQ ---
    fc_rows = parsed.four_choice_rows
    by_axis_rows: dict[str, list[_ParsedFourChoiceRow]] = defaultdict(list)
    pred_dist: Counter[str] = Counter()
    unparsed_4c = 0
    groups_4: dict[str, list[_ParsedFourChoiceRow]] = defaultdict(list)

    for r in fc_rows:
        by_axis_rows[r.axis].append(r)
        if r.pred_letter is None:
            unparsed_4c += 1
        else:
            pred_dist[r.pred_letter] += 1
        if r.group_id and r.group_size == 4:
            groups_4[r.group_id].append(r)

    per_axis: dict[str, dict[str, Any]] = {}
    present_axis_accs: list[float] = []
    all_axes = list(CANONICAL_MCQ_AXES) + sorted(a for a in by_axis_rows if a not in CANONICAL_MCQ_AXES)
    for ax in all_axes:
        ax_rows = by_axis_rows.get(ax, [])
        if ax_rows:
            corr = sum(1 for x in ax_rows if x.correct)
            acc = _safe_rate(corr, len(ax_rows))
            present_axis_accs.append(acc)
            per_axis[ax] = {
                "total": len(ax_rows),
                "correct": corr,
                "acc": acc,
                "unparsed": sum(1 for x in ax_rows if x.pred_letter is None),
            }
        else:
            per_axis[ax] = {"total": 0, "correct": 0, "acc": None, "unparsed": 0}

    complete_4groups = {gid: ms for gid, ms in groups_4.items() if len(ms) == 4}
    grp_all4_by_axis: dict[str, list[bool]] = defaultdict(list)
    grp_all4_flags: list[bool] = []
    for gid, ms in sorted(complete_4groups.items()):
        ok4 = all(x.correct for x in ms)
        grp_all4_flags.append(ok4)
        grp_all4_by_axis[ms[0].axis].append(ok4)

    fc_corr = sum(1 for x in fc_rows if x.correct)
    four_choice_mcq = {
        "total": len(fc_rows),
        "correct": fc_corr,
        "overall_acc": _safe_rate(fc_corr, len(fc_rows)),
        "macro_axis_acc": round(float(np.mean(present_axis_accs)), 4) if present_axis_accs else 0.0,
        "unparsed_count": unparsed_4c,
        "pred_letter_dist": dict(sorted(pred_dist.items())),
        "per_axis": per_axis,
        "per_axis_acc": {ax: info["acc"] for ax, info in per_axis.items() if info["total"] > 0},
        "num_4way_groups": len(grp_all4_flags),
        "num_group_all4_correct": sum(grp_all4_flags),
        "group_all4_acc": _safe_rate(sum(grp_all4_flags), len(grp_all4_flags)) if grp_all4_flags else 0.0,
        "group_all4_by_axis": {
            ax: {
                "num_groups": len(vals),
                "num_all4_correct": sum(vals),
                "group_all4_acc": _safe_rate(sum(vals), len(vals)),
            }
            for ax, vals in sorted(grp_all4_by_axis.items())
        },
    }

    # --- 2. Same-Image A/B Swap-Pair Bias Audit ---
    sp_all = parsed.swap_pairs
    sp_anom = [p for p in sp_all if p.is_anomaly]
    sp_norm = [p for p in sp_all if not p.is_anomaly]
    n_pairs = len(sp_all)
    n_anom_p = len(sp_anom)
    n_norm_p = len(sp_norm)

    yes_a_hits = sum(1 for p in sp_anom if p.hit_yes_at_a)
    yes_b_hits = sum(1 for p in sp_anom if p.hit_yes_at_b)
    yes_a_rec = (yes_a_hits / n_anom_p) if n_anom_p > 0 else 0.0
    yes_b_rec = (yes_b_hits / n_anom_p) if n_anom_p > 0 else 0.0
    yes_gap = abs(yes_b_rec - yes_a_rec)

    no_a_hits = sum(1 for p in sp_norm if p.hit_no_at_a)
    no_b_hits = sum(1 for p in sp_norm if p.hit_no_at_b)
    no_a_spec = (no_a_hits / n_norm_p) if n_norm_p > 0 else 0.0
    no_b_spec = (no_b_hits / n_norm_p) if n_norm_p > 0 else 0.0
    no_gap = abs(no_b_spec - no_a_spec)

    opp_pairs = sum(1 for p in sp_all if p.opposite_semantic)
    inc_pairs = sum(1 for p in sp_all if p.inconsistent_semantic)
    inc_anom = sum(1 for p in sp_anom if p.inconsistent_semantic)
    inc_norm = sum(1 for p in sp_norm if p.inconsistent_semantic)
    unp_pairs = sum(1 for p in sp_all if p.has_unparsed)
    unp_rows = sum((1 if p.sem_yes_at_a == "unparsed" else 0) + (1 if p.sem_yes_at_b == "unparsed" else 0) for p in sp_all)

    always_b_anom = sum(1 for p in sp_anom if p.always_b)
    always_b_norm = sum(1 for p in sp_norm if p.always_b)
    always_b_tot = always_b_anom + always_b_norm
    always_a_anom = sum(1 for p in sp_anom if p.always_a)
    always_a_norm = sum(1 for p in sp_norm if p.always_a)
    always_a_tot = always_a_anom + always_a_norm
    both_ok = sum(1 for p in sp_all if p.both_correct)

    sens = ((yes_a_hits + yes_b_hits) / (2 * n_anom_p)) if n_anom_p > 0 else 0.0
    spec = ((no_a_hits + no_b_hits) / (2 * n_norm_p)) if n_norm_p > 0 else 0.0
    bal_acc = 0.5 * (sens + spec) if (n_anom_p > 0 and n_norm_p > 0) else (sens if n_anom_p > 0 else spec)
    min_ss = min(sens, spec) if (n_anom_p > 0 and n_norm_p > 0) else bal_acc
    single_class_collapse = bool((n_anom_p > 0 and n_norm_p > 0) and (sens < 0.05 or spec < 0.05))

    ad_swap_audit = {
        "total_pairs": n_pairs,
        "total_rows": 2 * n_pairs,
        "n_anom_pairs": n_anom_p,
        "n_norm_pairs": n_norm_p,
        "yes_at_a_hits": yes_a_hits,
        "yes_at_b_hits": yes_b_hits,
        "yes_at_a_recall": round(yes_a_rec, 6),
        "yes_at_b_recall": round(yes_b_rec, 6),
        "yes_order_gap": round(yes_gap, 6),
        "yes_order_gap_pp": round(yes_gap * 100.0, 2),
        "no_at_a_hits": no_a_hits,
        "no_at_b_hits": no_b_hits,
        "no_at_a_specificity": round(no_a_spec, 6),
        "no_at_b_specificity": round(no_b_spec, 6),
        "no_order_gap": round(no_gap, 6),
        "no_order_gap_pp": round(no_gap * 100.0, 2),
        "opposite_semantic_pairs": opp_pairs,
        "inconsistent_pairs": inc_pairs,
        "semantic_inconsistency_rate": round((inc_pairs / n_pairs) if n_pairs > 0 else 0.0, 6),
        "strict_opposite_semantic_rate": round((opp_pairs / n_pairs) if n_pairs > 0 else 0.0, 6),
        "anom_semantic_inconsistency_rate": round((inc_anom / n_anom_p) if n_anom_p > 0 else 0.0, 6),
        "norm_semantic_inconsistency_rate": round((inc_norm / n_norm_p) if n_norm_p > 0 else 0.0, 6),
        "unparsed_pairs": unp_pairs,
        "unparsed_rows": unp_rows,
        "always_b_anom_count": always_b_anom,
        "always_b_norm_count": always_b_norm,
        "always_b_total_count": always_b_tot,
        "always_b_rate": round((always_b_tot / n_pairs) if n_pairs > 0 else 0.0, 6),
        "always_a_anom_count": always_a_anom,
        "always_a_norm_count": always_a_norm,
        "always_a_total_count": always_a_tot,
        "always_a_rate": round((always_a_tot / n_pairs) if n_pairs > 0 else 0.0, 6),
        "both_correct_pair_count": both_ok,
        "both_correct_pair_rate": round((both_ok / n_pairs) if n_pairs > 0 else 0.0, 6),
        "sensitivity": round(sens, 6),
        "specificity": round(spec, 6),
        "balanced_acc": round(bal_acc, 6),
        "min_sens_spec": round(min_ss, 6),
        "single_class_collapse_flag": single_class_collapse,
    }

    # --- 3. Grounding ---
    g_rows = parsed.grounding_rows
    g_anom = [r for r in g_rows if r.is_anomaly]
    g_norm = [r for r in g_rows if not r.is_anomaly]
    g_anom_cond_ious = [r.union_iou for r in g_anom if r.emitted_box]
    g_micro_ious = [r.union_iou for r in g_anom if r.area_pct < 1.0]
    g_multi_ious = [r.union_iou for r in g_anom if r.n_gt_boxes > 1]
    g_std_ious = [r.union_iou for r in g_anom if r.n_gt_boxes == 1 and r.area_pct >= 1.0]

    g_sens = _safe_rate(sum(1 for r in g_anom if r.verdict == "defective"), len(g_anom))
    g_spec = _safe_rate(sum(1 for r in g_norm if r.normal_clean_spec), len(g_norm))
    g_bal = round(0.5 * (g_sens + g_spec), 4) if (g_anom and g_norm) else (g_sens if g_anom else g_spec)

    grounding = {
        "total": len(g_rows),
        "n_anom": len(g_anom),
        "n_normal": len(g_norm),
        "acc_at_05": round(sum(1 for r in g_anom if r.acc_at_05) / len(g_anom), 6) if g_anom else 0.0,
        "overall_union_mIoU": round(float(np.mean([r.union_iou for r in g_anom])), 6) if g_anom else 0.0,
        "conditional_union_mIoU": round(float(np.mean(g_anom_cond_ious)), 6) if g_anom_cond_ious else 0.0,
        "box_emission_coverage": _safe_rate(sum(1 for r in g_anom if r.emitted_box), len(g_anom)),
        "normal_zero_box_rate": round(sum(1 for r in g_norm if r.normal_zero_box) / len(g_norm), 6) if g_norm else 0.0,
        "normal_zero_box_specificity": g_spec,
        "mean_redundant_boxes": round(float(np.mean([r.redundant_boxes for r in g_rows])), 4) if g_rows else 0.0,
        "anom_mean_redundant_boxes": round(float(np.mean([r.redundant_boxes for r in g_anom])), 4) if g_anom else 0.0,
        "norm_mean_false_boxes": round(float(np.mean([r.n_pred_boxes for r in g_norm])), 4) if g_norm else 0.0,
        "anom_mean_pred_boxes": round(float(np.mean([r.n_pred_boxes for r in g_anom])), 4) if g_anom else 0.0,
        "anom_mean_gt_boxes": round(float(np.mean([r.n_gt_boxes for r in g_anom])), 4) if g_anom else 0.0,
        "micro_union_mIoU": round(float(np.mean(g_micro_ious)), 4) if g_micro_ious else None,
        "multibox_union_mIoU": round(float(np.mean(g_multi_ious)), 4) if g_multi_ious else None,
        "standard_union_mIoU": round(float(np.mean(g_std_ious)), 4) if g_std_ious else None,
        "ad_sensitivity": g_sens,
        "ad_specificity": g_spec,
        "ad_balanced_acc": g_bal,
    }

    # --- 4. Interactive Routing ---
    r_rows = parsed.routing_rows
    confusion: dict[str, dict[str, int]] = {
        a: {b: 0 for b in (*ROUTING_ACTIONS, "AMBIGUOUS", "SPURIOUS_IMG")} for a in ROUTING_ACTIONS
    }
    view_ok: Counter[str] = Counter()
    view_tot: Counter[str] = Counter()
    t1_ok = t1_tot = t2_ok = t2_tot = 0

    for r in r_rows:
        pred_col = r.effective_pred_action if r.effective_pred_action in confusion[r.expected_action] else "AMBIGUOUS"
        confusion[r.expected_action][pred_col] += 1
        view_tot[r.routing_view] += 1
        if r.view_correct:
            view_ok[r.routing_view] += 1
        if r.expected_action != "NONE":
            if r.expected_trigger_turn == 1:
                t1_tot += 1
                if r.view_correct:
                    t1_ok += 1
            else:
                t2_tot += 1
                if r.view_correct:
                    t2_ok += 1

    f1_by_act: dict[str, float] = {}
    prec_by_act: dict[str, float] = {}
    rec_by_act: dict[str, float] = {}
    for act in ROUTING_ACTIONS:
        tp = confusion[act][act]
        gt_tot = sum(confusion[act].values())
        pred_tot = sum(row[act] for row in confusion.values())
        prec = tp / pred_tot if pred_tot > 0 else 0.0
        rec = tp / gt_tot if gt_tot > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        prec_by_act[act] = round(prec, 6)
        rec_by_act[act] = round(rec, 6)
        f1_by_act[act] = round(f1, 6)
    routing_macro_f1 = round(sum(f1_by_act.values()) / len(ROUTING_ACTIONS), 6) if r_rows else 0.0

    repair_rows = [r for r in r_rows if r.expected_action == "REPAIR"]
    repair_act_ok = sum(1 for r in repair_rows if r.repair_action_correct)
    repair_valid_box_cnt = sum(1 for r in repair_rows if r.repair_valid_box)
    repair_ious = [r.repair_box_iou for r in repair_rows if r.repair_box_iou is not None]

    inject_rows = [r for r in r_rows if r.expected_action == "INJECT"]
    inject_valid_box_cnt = sum(1 for r in inject_rows if r.inject_valid_box)

    none_rows = [r for r in r_rows if r.expected_action == "NONE"]
    none_false_cnt = sum(1 for r in none_rows if r.none_false_img_trigger)

    def _summarize_none_subset(sub: Sequence[_ParsedRoutingRow]) -> dict[str, Any]:
        tot = len(sub)
        bad = sum(1 for x in sub if x.none_false_img_trigger)
        v_ok = sum(1 for x in sub if x.verdict_correct)
        return {
            "total": tot,
            "false_img_trigger_count": bad,
            "false_img_trigger_rate": round(bad / tot, 6) if tot > 0 else 0.0,
            "clean_hold_rate": round((tot - bad) / tot, 6) if tot > 0 else 0.0,
            "verdict_acc": _safe_rate(v_ok, tot),
        }

    none_defective = [r for r in none_rows if r.is_anomaly]
    none_normal = [r for r in none_rows if not r.is_anomaly]
    none_by_view_cls_buckets: dict[str, list[_ParsedRoutingRow]] = defaultdict(list)
    for r in none_rows:
        key = f"{r.routing_view}:{'defective' if r.is_anomaly else 'normal'}"
        none_by_view_cls_buckets[key].append(r)

    interactive_routing = {
        "total": len(r_rows),
        "routing_macro_f1": routing_macro_f1,
        "routing_f1_by_action": f1_by_act,
        "routing_precision_by_action": prec_by_act,
        "routing_recall_by_action": rec_by_act,
        "routing_confusion": confusion,
        "per_view_acc": {v: _safe_rate(view_ok[v], view_tot[v]) for v in sorted(view_tot)},
        "per_view_counts": dict(sorted(view_tot.items())),
        "turn1_trigger_recall": _safe_rate(t1_ok, t1_tot),
        "turn2_trigger_recall": _safe_rate(t2_ok, t2_tot),
        "repair_total": len(repair_rows),
        "repair_action_correct_count": repair_act_ok,
        "repair_action_recall": round(repair_act_ok / len(repair_rows), 6) if repair_rows else 0.0,
        "repair_valid_box_count": repair_valid_box_cnt,
        "repair_valid_box_rate": round(repair_valid_box_cnt / len(repair_rows), 6) if repair_rows else 0.0,
        "repair_missing_or_invalid_box_count": repair_act_ok - repair_valid_box_cnt,
        "repair_box_union_mIoU": round(float(np.mean(repair_ious)), 4) if repair_ious else None,
        "inject_total": len(inject_rows),
        "inject_f1": f1_by_act["INJECT"],
        "inject_precision": prec_by_act["INJECT"],
        "inject_recall": rec_by_act["INJECT"],
        "inject_valid_box_count": inject_valid_box_cnt,
        "inject_valid_box_rate": round(inject_valid_box_cnt / len(inject_rows), 6) if inject_rows else 0.0,
        "none_total": len(none_rows),
        "none_false_img_trigger_count": none_false_cnt,
        "none_false_img_trigger_rate": round(none_false_cnt / len(none_rows), 6) if none_rows else 0.0,
        "spurious_img_count": sum(1 for r in r_rows if r.spurious_img),
        "premature_turn1_trigger_count": sum(1 for r in r_rows if r.premature_t1),
        "none_breakdown": {
            "defective_diagnostic_only": _summarize_none_subset(none_defective),
            "normal_adversarial_hold": _summarize_none_subset(none_normal),
        },
        "none_by_view_and_class": {
            k: _summarize_none_subset(v) for k, v in sorted(none_by_view_cls_buckets.items())
        },
    }

    # --- 5. Relational / Logical ---
    l_rows = parsed.logical_rows
    l_anom = [r for r in l_rows if r.is_anomaly]
    l_norm = [r for r in l_rows if not r.is_anomaly]
    l_sens = _safe_rate(sum(1 for r in l_anom if r.verdict == "defective"), len(l_anom))
    l_spec = _safe_rate(sum(1 for r in l_norm if r.normal_clean_spec), len(l_norm))
    l_bal = round(0.5 * (l_sens + l_spec), 4) if (l_anom and l_norm) else (l_sens if l_anom else l_spec)
    l_cond_ious = [r.union_iou for r in l_anom if r.emitted_box]

    l_by_type_buckets: dict[str, list[_ParsedLogicalRow]] = defaultdict(list)
    for r in l_rows:
        l_by_type_buckets[r.logical_type].append(r)
    l_by_type: dict[str, dict[str, Any]] = {}
    for lt, grp in sorted(l_by_type_buckets.items()):
        if lt == RELATIONAL_SHAM_TYPE:
            l_by_type[lt] = {
                "count": len(grp),
                "sham_specificity": _safe_rate(sum(1 for x in grp if x.normal_clean_spec), len(grp)),
                "zero_box_rate": _safe_rate(sum(1 for x in grp if x.normal_zero_box), len(grp)),
            }
        else:
            l_by_type[lt] = {
                "count": len(grp),
                "detection_recall": _safe_rate(sum(1 for x in grp if x.verdict == "defective"), len(grp)),
                "box_emission_coverage": _safe_rate(sum(1 for x in grp if x.emitted_box), len(grp)),
                "overall_union_mIoU": round(float(np.mean([x.union_iou for x in grp])), 4),
                "acc_at_05": _safe_rate(sum(1 for x in grp if x.acc_at_05), len(grp)),
            }

    relational_logical = {
        "total": len(l_rows),
        "n_anom": len(l_anom),
        "n_sham_normal": len(l_norm),
        "overall_verdict_acc": _safe_rate(sum(1 for r in l_rows if r.verdict_correct), len(l_rows)),
        "anom_detection_recall": l_sens,
        "sham_normal_specificity": l_spec,
        "balanced_logical_acc": l_bal,
        "anom_box_emission_coverage": _safe_rate(sum(1 for r in l_anom if r.emitted_box), len(l_anom)),
        "anom_conditional_union_mIoU": round(float(np.mean(l_cond_ious)), 4) if l_cond_ious else 0.0,
        "anom_overall_union_mIoU": round(float(np.mean([r.union_iou for r in l_anom])), 4) if l_anom else 0.0,
        "anom_acc_at_05": _safe_rate(sum(1 for r in l_anom if r.acc_at_05), len(l_anom)),
        "mean_redundant_boxes": round(float(np.mean([r.redundant_boxes for r in l_rows])), 4) if l_rows else 0.0,
        "by_logical_type": l_by_type,
    }

    # --- 6. Hard Gate Checks ---
    gates = _evaluate_gates(
        ad_audit=ad_swap_audit,
        grounding=grounding,
        routing=interactive_routing,
        thresholds=thresholds,
    )

    # Composite tie-breaker score across the 4 primary source-dev axes (+ logical if present)
    comp_terms = [
        four_choice_mcq["overall_acc"],
        ad_swap_audit["balanced_acc"],
        grounding["acc_at_05"],
        interactive_routing["routing_macro_f1"],
    ]
    if relational_logical["total"] > 0:
        comp_terms.append(relational_logical["balanced_logical_acc"])
    composite_score = round(float(np.mean(comp_terms)), 6)

    gate_summary = {
        "all_gates_passed": gates["all_passed"],
        "gates_passed": f"{gates['num_passed']}/{gates['num_total']}",
        "composite_score": composite_score,
        "mcq_4way_overall_acc": four_choice_mcq["overall_acc"],
        "mcq_4way_group_all4_acc": four_choice_mcq["group_all4_acc"],
        "ad_yes_at_a_recall": ad_swap_audit["yes_at_a_recall"],
        "ad_yes_at_b_recall": ad_swap_audit["yes_at_b_recall"],
        "ad_yes_order_gap_pp": ad_swap_audit["yes_order_gap_pp"],
        "ad_no_at_a_specificity": ad_swap_audit["no_at_a_specificity"],
        "ad_no_at_b_specificity": ad_swap_audit["no_at_b_specificity"],
        "ad_no_order_gap_pp": ad_swap_audit["no_order_gap_pp"],
        "ad_semantic_inconsistency_rate": ad_swap_audit["semantic_inconsistency_rate"],
        "ad_always_b_total_count": ad_swap_audit["always_b_total_count"],
        "ad_sensitivity": ad_swap_audit["sensitivity"],
        "ad_specificity": ad_swap_audit["specificity"],
        "ad_balanced_acc": ad_swap_audit["balanced_acc"],
        "grounding_acc_at_05": grounding["acc_at_05"],
        "grounding_union_mIoU": grounding["overall_union_mIoU"],
        "grounding_normal_zero_box_rate": grounding["normal_zero_box_rate"],
        "grounding_mean_redundant_boxes": grounding["mean_redundant_boxes"],
        "routing_macro_f1": interactive_routing["routing_macro_f1"],
        "routing_repair_valid_box_rate": interactive_routing["repair_valid_box_rate"],
        "routing_inject_f1": interactive_routing["inject_f1"],
        "routing_none_false_img_trigger_count": interactive_routing["none_false_img_trigger_count"],
        "routing_none_false_img_trigger_rate": interactive_routing["none_false_img_trigger_rate"],
        "logical_balanced_acc": relational_logical["balanced_logical_acc"],
        "logical_acc_at_05": relational_logical["anom_acc_at_05"],
    }

    return {
        "schema_version": "v4_source_gate_eval_v1",
        "dev_categories": sorted(V3_SOURCE_DEV_CATEGORIES),
        "expected_count": parsed.expected_count,
        "evaluated_count": parsed.evaluated_count,
        "missing_ids_count": len(parsed.missing_ids),
        "missing_ids_sample": parsed.missing_ids[:20],
        "num_image_clusters": len(parsed.all_cluster_keys),
        "gate_summary": gate_summary,
        "gates": gates,
        "four_choice_mcq": four_choice_mcq,
        "ad_swap_audit": ad_swap_audit,
        "grounding": grounding,
        "interactive_routing": interactive_routing,
        "relational_logical": relational_logical,
    }


def score_v4_source_dev(
    suite_items: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    *,
    require_complete: bool = False,
    thresholds: GateThresholds = DEFAULT_GATE_THRESHOLDS,
) -> dict[str, Any]:
    """Deterministically score predictions on `source_dev_v4` with full Source-Dev gates."""
    parsed = _preparse_candidate(suite_items, predictions, require_complete=require_complete)
    return _score_from_parsed(parsed, thresholds=thresholds)


# ---------------------------------------------------------------------------
# 4. Multi-Candidate Selection & `image_member`-Clustered Paired Bootstrap
# ---------------------------------------------------------------------------


BOOTSTRAP_METRICS: tuple[str, ...] = (
    "mcq_4way_overall_acc",
    "ad_balanced_acc",
    "ad_yes_order_gap",
    "ad_no_order_gap",
    "ad_semantic_inconsistency_rate",
    "grounding_acc_at_05",
    "grounding_union_mIoU",
    "grounding_normal_zero_box_rate",
    "routing_macro_f1",
    "routing_repair_valid_box_rate",
    "routing_inject_f1",
    "routing_none_false_img_trigger_rate",
    "logical_balanced_acc",
)


def _build_cluster_stats_arrays(
    parsed: _ParsedCandidate,
    cluster_to_idx: Mapping[str, int],
) -> dict[str, np.ndarray]:
    """Aggregate exact additive sufficient statistics per `image_member` cluster."""
    c_num = len(cluster_to_idx)
    arr: dict[str, np.ndarray] = {
        # 4-choice MCQ
        "fc_n": np.zeros(c_num, dtype=np.float64),
        "fc_ok": np.zeros(c_num, dtype=np.float64),
        # Swap-pair AD (both AB and BA share the exact same image_member cluster!)
        "sp_anom_n": np.zeros(c_num, dtype=np.float64),
        "sp_yes_a": np.zeros(c_num, dtype=np.float64),
        "sp_yes_b": np.zeros(c_num, dtype=np.float64),
        "sp_norm_n": np.zeros(c_num, dtype=np.float64),
        "sp_no_a": np.zeros(c_num, dtype=np.float64),
        "sp_no_b": np.zeros(c_num, dtype=np.float64),
        "sp_tot_n": np.zeros(c_num, dtype=np.float64),
        "sp_inc": np.zeros(c_num, dtype=np.float64),
        # Grounding
        "g_anom_n": np.zeros(c_num, dtype=np.float64),
        "g_acc05": np.zeros(c_num, dtype=np.float64),
        "g_iou_sum": np.zeros(c_num, dtype=np.float64),
        "g_norm_n": np.zeros(c_num, dtype=np.float64),
        "g_norm_zbox": np.zeros(c_num, dtype=np.float64),
        # Routing
        "r_rep_n": np.zeros(c_num, dtype=np.float64),
        "r_rep_vbox": np.zeros(c_num, dtype=np.float64),
        "r_none_n": np.zeros(c_num, dtype=np.float64),
        "r_none_fimg": np.zeros(c_num, dtype=np.float64),
        # Routing 3x5 confusion counts flattened: [gt_idx (0..2), pred_idx (0..4)]
        "r_cm": np.zeros((c_num, 3, 5), dtype=np.float64),
        # Relational / Logical
        "l_anom_n": np.zeros(c_num, dtype=np.float64),
        "l_anom_ok": np.zeros(c_num, dtype=np.float64),
        "l_norm_n": np.zeros(c_num, dtype=np.float64),
        "l_norm_ok": np.zeros(c_num, dtype=np.float64),
    }

    for r in parsed.four_choice_rows:
        ci = cluster_to_idx[r.cluster_key]
        arr["fc_n"][ci] += 1.0
        arr["fc_ok"][ci] += 1.0 if r.correct else 0.0

    for p in parsed.swap_pairs:
        ci = cluster_to_idx[p.cluster_key]
        arr["sp_tot_n"][ci] += 1.0
        arr["sp_inc"][ci] += 1.0 if p.inconsistent_semantic else 0.0
        if p.is_anomaly:
            arr["sp_anom_n"][ci] += 1.0
            arr["sp_yes_a"][ci] += 1.0 if p.hit_yes_at_a else 0.0
            arr["sp_yes_b"][ci] += 1.0 if p.hit_yes_at_b else 0.0
        else:
            arr["sp_norm_n"][ci] += 1.0
            arr["sp_no_a"][ci] += 1.0 if p.hit_no_at_a else 0.0
            arr["sp_no_b"][ci] += 1.0 if p.hit_no_at_b else 0.0

    for r in parsed.grounding_rows:
        ci = cluster_to_idx[r.cluster_key]
        if r.is_anomaly:
            arr["g_anom_n"][ci] += 1.0
            arr["g_acc05"][ci] += 1.0 if r.acc_at_05 else 0.0
            arr["g_iou_sum"][ci] += r.union_iou
        else:
            arr["g_norm_n"][ci] += 1.0
            arr["g_norm_zbox"][ci] += 1.0 if r.normal_zero_box else 0.0

    act_to_row = {"NONE": 0, "REPAIR": 1, "INJECT": 2}
    pred_to_col = {"NONE": 0, "REPAIR": 1, "INJECT": 2, "AMBIGUOUS": 3, "SPURIOUS_IMG": 4}
    for r in parsed.routing_rows:
        ci = cluster_to_idx[r.cluster_key]
        gi = act_to_row[r.expected_action]
        pi = pred_to_col.get(r.effective_pred_action, 3)
        arr["r_cm"][ci, gi, pi] += 1.0
        if r.expected_action == "REPAIR":
            arr["r_rep_n"][ci] += 1.0
            arr["r_rep_vbox"][ci] += 1.0 if r.repair_valid_box else 0.0
        elif r.expected_action == "NONE":
            arr["r_none_n"][ci] += 1.0
            arr["r_none_fimg"][ci] += 1.0 if r.none_false_img_trigger else 0.0

    for r in parsed.logical_rows:
        ci = cluster_to_idx[r.cluster_key]
        if r.is_anomaly:
            arr["l_anom_n"][ci] += 1.0
            arr["l_anom_ok"][ci] += 1.0 if r.verdict == "defective" else 0.0
        else:
            arr["l_norm_n"][ci] += 1.0
            arr["l_norm_ok"][ci] += 1.0 if r.normal_clean_spec else 0.0

    return arr


def _compute_metrics_from_weights(
    stats: Mapping[str, np.ndarray],
    weights: np.ndarray,  # shape (B, C)
) -> dict[str, np.ndarray]:
    """Vectorized metric computation across `B` cluster-bootstrap draws."""

    def _div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        return np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)

    fc_ok = weights @ stats["fc_ok"]
    fc_n = weights @ stats["fc_n"]

    sp_anom_n = weights @ stats["sp_anom_n"]
    yes_a = _div(weights @ stats["sp_yes_a"], sp_anom_n)
    yes_b = _div(weights @ stats["sp_yes_b"], sp_anom_n)
    yes_gap = np.abs(yes_b - yes_a)
    ad_sens = 0.5 * (yes_a + yes_b)

    sp_norm_n = weights @ stats["sp_norm_n"]
    no_a = _div(weights @ stats["sp_no_a"], sp_norm_n)
    no_b = _div(weights @ stats["sp_no_b"], sp_norm_n)
    no_gap = np.abs(no_b - no_a)
    ad_spec = 0.5 * (no_a + no_b)
    ad_bal = np.where(
        (sp_anom_n > 0) & (sp_norm_n > 0),
        0.5 * (ad_sens + ad_spec),
        np.where(sp_anom_n > 0, ad_sens, ad_spec),
    )
    ad_inc = _div(weights @ stats["sp_inc"], weights @ stats["sp_tot_n"])

    g_anom_n = weights @ stats["g_anom_n"]
    g_acc05 = _div(weights @ stats["g_acc05"], g_anom_n)
    g_miou = _div(weights @ stats["g_iou_sum"], g_anom_n)
    g_nzbox = _div(weights @ stats["g_norm_zbox"], weights @ stats["g_norm_n"])

    # Routing confusion (B, 3, 5)
    cm = np.einsum("bc,cij->bij", weights, stats["r_cm"])
    f1s: list[np.ndarray] = []
    for k in range(3):
        tp = cm[:, k, k]
        gt_tot = cm[:, k, :].sum(axis=1)
        pred_tot = cm[:, :, k].sum(axis=1)
        prec = np.where(pred_tot > 0, tp / np.where(pred_tot > 0, pred_tot, 1.0), 0.0)
        rec = np.where(gt_tot > 0, tp / np.where(gt_tot > 0, gt_tot, 1.0), 0.0)
        denom = prec + rec
        f1s.append(np.where(denom > 0, 2.0 * prec * rec / np.where(denom > 0, denom, 1.0), 0.0))
    r_tot = cm.sum(axis=(1, 2))
    r_macro_f1 = np.where(r_tot > 0, (f1s[0] + f1s[1] + f1s[2]) / 3.0, np.nan)
    r_inject_f1 = np.where(r_tot > 0, f1s[2], np.nan)
    r_rep_vbox = _div(weights @ stats["r_rep_vbox"], weights @ stats["r_rep_n"])
    r_none_fimg = _div(weights @ stats["r_none_fimg"], weights @ stats["r_none_n"])

    l_anom_n = weights @ stats["l_anom_n"]
    l_norm_n = weights @ stats["l_norm_n"]
    l_sens = _div(weights @ stats["l_anom_ok"], l_anom_n)
    l_spec = _div(weights @ stats["l_norm_ok"], l_norm_n)
    l_bal = np.where(
        (l_anom_n > 0) & (l_norm_n > 0),
        0.5 * (l_sens + l_spec),
        np.where(l_anom_n > 0, l_sens, l_spec),
    )

    return {
        "mcq_4way_overall_acc": _div(fc_ok, fc_n),
        "ad_balanced_acc": ad_bal,
        "ad_yes_order_gap": yes_gap,
        "ad_no_order_gap": no_gap,
        "ad_semantic_inconsistency_rate": ad_inc,
        "grounding_acc_at_05": g_acc05,
        "grounding_union_mIoU": g_miou,
        "grounding_normal_zero_box_rate": g_nzbox,
        "routing_macro_f1": r_macro_f1,
        "routing_repair_valid_box_rate": r_rep_vbox,
        "routing_inject_f1": r_inject_f1,
        "routing_none_false_img_trigger_rate": r_none_fimg,
        "logical_balanced_acc": l_bal,
    }


def paired_cluster_bootstrap(
    parsed_cand: _ParsedCandidate,
    parsed_ref: _ParsedCandidate,
    *,
    n_bootstrap: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired bootstrap 95% CIs clustered by `image_member` (cand - ref)."""
    clusters = sorted(set(parsed_cand.all_cluster_keys) | set(parsed_ref.all_cluster_keys))
    n_clusters = len(clusters)
    if n_clusters == 0:
        return {"n_clusters": 0, "n_bootstrap": n_bootstrap, "seed": seed, "metrics": {}}
    c2i = {c: i for i, c in enumerate(clusters)}

    s_cand = _build_cluster_stats_arrays(parsed_cand, c2i)
    s_ref = _build_cluster_stats_arrays(parsed_ref, c2i)

    ones = np.ones((1, n_clusters), dtype=np.float64)
    pt_cand = _compute_metrics_from_weights(s_cand, ones)
    pt_ref = _compute_metrics_from_weights(s_ref, ones)

    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, n_clusters, size=(int(n_bootstrap), n_clusters))
    weights = np.zeros((int(n_bootstrap), n_clusters), dtype=np.float64)
    for b in range(int(n_bootstrap)):
        weights[b] = np.bincount(draws[b], minlength=n_clusters)

    boot_cand = _compute_metrics_from_weights(s_cand, weights)
    boot_ref = _compute_metrics_from_weights(s_ref, weights)

    out_metrics: dict[str, dict[str, float | None]] = {}
    for m in BOOTSTRAP_METRICS:
        vc = float(pt_cand[m][0])
        vr = float(pt_ref[m][0])
        if math.isnan(vc) or math.isnan(vr):
            out_metrics[m] = {
                "cand": None if math.isnan(vc) else round(vc, 6),
                "ref": None if math.isnan(vr) else round(vr, 6),
                "delta": None,
                "ci_low": None,
                "ci_high": None,
                "p_two_sided": None,
            }
            continue
        diffs = boot_cand[m] - boot_ref[m]
        valid_diffs = diffs[~np.isnan(diffs)]
        if len(valid_diffs) == 0:
            ci_lo = ci_hi = p_val = None
        else:
            ci_lo = round(float(np.percentile(valid_diffs, 2.5)), 6)
            ci_hi = round(float(np.percentile(valid_diffs, 97.5)), 6)
            p_le = float(np.mean(valid_diffs <= 0.0))
            p_ge = float(np.mean(valid_diffs >= 0.0))
            p_val = round(min(1.0, 2.0 * min(p_le, p_ge)), 6)
        out_metrics[m] = {
            "cand": round(vc, 6),
            "ref": round(vr, 6),
            "delta": round(vc - vr, 6),
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "p_two_sided": p_val,
        }
    return {
        "cluster_key_field": "image_member",
        "n_clusters": n_clusters,
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "metrics": out_metrics,
    }


def _detect_reference_name(names: Sequence[str], explicit: str | None, keyword: str) -> str | None:
    if explicit:
        if explicit not in names:
            raise ValueError(f"Explicit reference {explicit!r} not found in candidates {list(names)}")
        return explicit
    for n in names:
        if n.lower() == keyword:
            return n
    for n in names:
        if keyword in n.lower():
            return n
    return None


def compare_candidates(
    suite_items: Sequence[Mapping[str, Any]],
    candidate_predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    ref_s300: str | None = None,
    ref_base: str | None = None,
    n_bootstrap: int = 1000,
    seed: int = 2026,
    thresholds: GateThresholds = DEFAULT_GATE_THRESHOLDS,
    require_complete: bool = True,
) -> dict[str, Any]:
    """Evaluate, compare, rank, and run clustered paired bootstrap across multiple candidates."""
    if not candidate_predictions:
        raise ValueError("compare_candidates requires at least one candidate")

    names = list(candidate_predictions.keys())
    s300_name = _detect_reference_name(names, ref_s300, "s300")
    base_name = _detect_reference_name(names, ref_base, "base")

    parsed_map: dict[str, _ParsedCandidate] = {}
    scores_map: dict[str, dict[str, Any]] = {}
    for name, preds in candidate_predictions.items():
        parsed = _preparse_candidate(suite_items, preds, require_complete=require_complete)
        parsed_map[name] = parsed
        scores_map[name] = _score_from_parsed(parsed, thresholds=thresholds)

    # Rank candidates: all_gates_passed DESC -> num_gates_passed DESC -> composite_score DESC
    ranking_entries: list[dict[str, Any]] = []
    for name in names:
        sc = scores_map[name]
        ranking_entries.append(
            {
                "name": name,
                "all_gates_passed": bool(sc["gates"]["all_passed"]),
                "num_gates_passed": int(sc["gates"]["num_passed"]),
                "num_gates_total": int(sc["gates"]["num_total"]),
                "composite_score": float(sc["gate_summary"]["composite_score"]),
                "failed_gates": list(sc["gates"]["failed_gates"]),
            }
        )
    ranking_entries.sort(
        key=lambda e: (e["all_gates_passed"], e["num_gates_passed"], e["composite_score"]),
        reverse=True,
    )
    for rank_i, entry in enumerate(ranking_entries, start=1):
        entry["rank"] = rank_i

    recommended = ranking_entries[0]["name"] if ranking_entries and ranking_entries[0]["all_gates_passed"] else None

    vs_s300: dict[str, Any] = {}
    if s300_name is not None:
        for name in names:
            if name == s300_name:
                continue
            vs_s300[name] = paired_cluster_bootstrap(
                parsed_map[name],
                parsed_map[s300_name],
                n_bootstrap=n_bootstrap,
                seed=seed,
            )

    vs_base: dict[str, Any] = {}
    if base_name is not None:
        for name in names:
            if name == base_name:
                continue
            vs_base[name] = paired_cluster_bootstrap(
                parsed_map[name],
                parsed_map[base_name],
                n_bootstrap=n_bootstrap,
                seed=seed,
            )

    # Fallback pairwise comparison vs first candidate if neither s300 nor base is present
    vs_first: dict[str, Any] = {}
    if s300_name is None and base_name is None and len(names) >= 2:
        first_name = names[0]
        for name in names[1:]:
            vs_first[name] = paired_cluster_bootstrap(
                parsed_map[name],
                parsed_map[first_name],
                n_bootstrap=n_bootstrap,
                seed=seed,
            )

    first_parsed = parsed_map[names[0]]
    return {
        "schema_version": "v4_source_gate_comparison_v1",
        "suite_size": len(suite_items),
        "num_image_clusters": len(first_parsed.all_cluster_keys),
        "bootstrap_meta": {
            "cluster_key_field": "image_member",
            "n_clusters": len(first_parsed.all_cluster_keys),
            "n_bootstrap": int(n_bootstrap),
            "seed": int(seed),
        },
        "gate_thresholds": asdict(thresholds),
        "reference_s300": s300_name,
        "reference_base": base_name,
        "recommended_candidate": recommended,
        "ranking": ranking_entries,
        "candidates": scores_map,
        "comparisons_vs_s300": vs_s300,
        "comparisons_vs_base": vs_base,
        "comparisons_vs_first": vs_first,
    }


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.{digits}f}%"


def _fmt_delta_ci(entry: Mapping[str, float | None], *, scale: float = 100.0, unit: str = "pp") -> str:
    d = entry.get("delta")
    lo = entry.get("ci_low")
    hi = entry.get("ci_high")
    if d is None:
        return "N/A"
    if lo is None or hi is None:
        return f"{d * scale:+.2f} {unit}"
    return f"{d * scale:+.2f} [{lo * scale:+.2f}, {hi * scale:+.2f}]"


def render_single_summary_markdown(summary: Mapping[str, Any], *, model_tag: str = "candidate") -> str:
    """Render concise Markdown report for a single candidate evaluation."""
    gs = summary["gate_summary"]
    gates = summary["gates"]
    fc = summary["four_choice_mcq"]
    ad = summary["ad_swap_audit"]
    gr = summary["grounding"]
    rt = summary["interactive_routing"]
    lg = summary["relational_logical"]

    status_badge = "PASS" if gates["all_passed"] else f"FAIL ({gates['num_passed']}/{gates['num_total']})"
    lines = [
        f"# `source_dev_v4` Gate Report — `{model_tag}` ({status_badge})",
        "",
        f"- Evaluated: **{summary['evaluated_count']}/{summary['expected_count']}** "
        f"(clusters: `{summary['num_image_clusters']}`, composite: `{gs['composite_score']:.4f}`)",
        "",
        "## Source-Dev Gate Checklist",
        "",
        "| Gate | Status | Detail |",
        "| :--- | :---: | :--- |",
    ]
    for gname, ginfo in gates["checks"].items():
        lines.append(f"| `{gname}` | **{ginfo['status']}** | {ginfo['display']} |")

    lines.extend(
        [
            "",
            "## Axis Breakdown",
            "",
            f"- **4-Choice MCQ**: overall={_fmt_pct(fc['overall_acc'])}, "
            f"group_all4={_fmt_pct(fc['group_all4_acc'])} ({fc['num_group_all4_correct']}/{fc['num_4way_groups']}), "
            f"unparsed={fc['unparsed_count']}",
            "  - Per-axis: "
            + ", ".join(
                f"`{ax}`={_fmt_pct(info['acc'])} (n={info['total']})"
                for ax, info in fc["per_axis"].items()
                if info["total"] > 0
            ),
            f"- **Same-Image A/B AD Swap Audit** (pairs={ad['total_pairs']}): "
            f"Yes@A={_fmt_pct(ad['yes_at_a_recall'])}, Yes@B={_fmt_pct(ad['yes_at_b_recall'])}, "
            f"|B-A|={ad['yes_order_gap_pp']:.2f} pp; "
            f"No@A={_fmt_pct(ad['no_at_a_specificity'])}, No@B={_fmt_pct(ad['no_at_b_specificity'])}, "
            f"|B-A|={ad['no_order_gap_pp']:.2f} pp; "
            f"Inconsistency={_fmt_pct(ad['semantic_inconsistency_rate'])}; "
            f"Always-B={ad['always_b_total_count']} (anom={ad['always_b_anom_count']}, norm={ad['always_b_norm_count']}); "
            f"Sens={_fmt_pct(ad['sensitivity'])}, Spec={_fmt_pct(ad['specificity'])}, Bal={_fmt_pct(ad['balanced_acc'])}",
            f"- **Grounding** (anom={gr['n_anom']}, norm={gr['n_normal']}): "
            f"ACC@0.5={_fmt_pct(gr['acc_at_05'])}, Union mIoU={_fmt_pct(gr['overall_union_mIoU'])}, "
            f"Norm 0-Box={_fmt_pct(gr['normal_zero_box_rate'])}, Redundant Boxes={gr['mean_redundant_boxes']:.3f}",
            f"- **Interactive Routing** (n={rt['total']}): "
            f"Macro-F1={_fmt_pct(rt['routing_macro_f1'])}, "
            f"REPAIR Valid-Box={_fmt_pct(rt['repair_valid_box_rate'])} ({rt['repair_valid_box_count']}/{rt['repair_total']}), "
            f"INJECT F1={_fmt_pct(rt['inject_f1'])}, "
            f"NONE False `<img>`={rt['none_false_img_trigger_count']}/{rt['none_total']} "
            f"(defective-NONE={rt['none_breakdown']['defective_diagnostic_only']['false_img_trigger_count']}/"
            f"{rt['none_breakdown']['defective_diagnostic_only']['total']}, "
            f"normal-hold-NONE={rt['none_breakdown']['normal_adversarial_hold']['false_img_trigger_count']}/"
            f"{rt['none_breakdown']['normal_adversarial_hold']['total']})",
        ]
    )
    if lg["total"] > 0:
        lines.append(
            f"- **Relational / Logical** (n={lg['total']}): "
            f"Balanced Acc={_fmt_pct(lg['balanced_logical_acc'])} "
            f"(Rec={_fmt_pct(lg['anom_detection_recall'])}, Sham Spec={_fmt_pct(lg['sham_normal_specificity'])}), "
            f"ACC@0.5={_fmt_pct(lg['anom_acc_at_05'])}, Union mIoU={_fmt_pct(lg['anom_overall_union_mIoU'])}"
        )
    return "\n".join(lines) + "\n"


def render_comparison_markdown(comparison: Mapping[str, Any]) -> str:
    """Render concise multi-candidate comparison Markdown tables with CIs & PASS/FAIL gates."""
    ranking = comparison["ranking"]
    cands = comparison["candidates"]
    rec = comparison["recommended_candidate"]
    bm = comparison["bootstrap_meta"]

    lines = [
        "# UniFlow-IAD v4 `source_dev_v4` Model Selection Table",
        "",
        f"- Suite size: **{comparison['suite_size']}** | Image clusters (`{bm['cluster_key_field']}`): **{bm['n_clusters']}** "
        f"| Paired bootstrap: **{bm['n_bootstrap']}** (seed `{bm['seed']}`)",
        f"- Recommended candidate: **{f'`{rec}`' if rec else 'NONE (no candidate passed all hard gates)'}**",
        "",
        "## 1. Candidate Summary (Ranked)",
        "",
        "| Rank | Candidate | Gate | 4-MCQ | All4 | AD Bal | Yes \\|B-A\\| | No \\|B-A\\| | AD Inc | FixB | ACC@0.5 | mIoU | Norm0Box | RouteF1 | RepBox | InjF1 | NoneImg | LogicBal |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for entry in ranking:
        name = entry["name"]
        sc = cands[name]
        gs = sc["gate_summary"]
        gate_str = "PASS" if entry["all_gates_passed"] else f"FAIL({entry['num_gates_passed']}/{entry['num_gates_total']})"
        lg_str = _fmt_pct(gs["logical_balanced_acc"]) if sc["relational_logical"]["total"] > 0 else "—"
        lines.append(
            f"| {entry['rank']} | `{name}` | **{gate_str}** | "
            f"{_fmt_pct(gs['mcq_4way_overall_acc'])} | {_fmt_pct(gs['mcq_4way_group_all4_acc'])} | "
            f"{_fmt_pct(gs['ad_balanced_acc'])} | {gs['ad_yes_order_gap_pp']:.2f}pp | "
            f"{gs['ad_no_order_gap_pp']:.2f}pp | {_fmt_pct(gs['ad_semantic_inconsistency_rate'])} | "
            f"{gs['ad_always_b_total_count']} | {_fmt_pct(gs['grounding_acc_at_05'])} | "
            f"{_fmt_pct(gs['grounding_union_mIoU'])} | {_fmt_pct(gs['grounding_normal_zero_box_rate'])} | "
            f"{_fmt_pct(gs['routing_macro_f1'])} | {_fmt_pct(gs['routing_repair_valid_box_rate'])} | "
            f"{_fmt_pct(gs['routing_inject_f1'])} | {gs['routing_none_false_img_trigger_count']} | {lg_str} |"
        )

    # Gate matrix
    ordered_names = [e["name"] for e in ranking]
    gate_names = list(cands[ordered_names[0]]["gates"]["checks"].keys())
    lines.extend(
        [
            "",
            "## 2. Source-Dev Gate PASS/FAIL Matrix",
            "",
            "| Gate | " + " | ".join(f"`{n}`" for n in ordered_names) + " |",
            "| :--- | " + " | ".join(":---:" for _ in ordered_names) + " |",
        ]
    )
    for gname in gate_names:
        cells = [cands[n]["gates"]["checks"][gname]["status"] for n in ordered_names]
        lines.append(f"| `{gname}` | " + " | ".join(cells) + " |")

    # Delta + Cluster Bootstrap 95% CI tables
    key_ci_cols = (
        ("mcq_4way_overall_acc", "4-MCQ"),
        ("ad_balanced_acc", "AD Bal"),
        ("ad_yes_order_gap", r"Yes\|B-A\|"),
        ("ad_semantic_inconsistency_rate", "AD Inc"),
        ("grounding_acc_at_05", "ACC@0.5"),
        ("grounding_normal_zero_box_rate", "Norm0Box"),
        ("routing_macro_f1", "RouteF1"),
        ("routing_repair_valid_box_rate", "RepBox"),
    )

    def _append_delta_table(title: str, ref_name: str, comp_dict: Mapping[str, Any]) -> None:
        if not comp_dict:
            return
        lines.extend(
            [
                "",
                f"## {title} (vs `{ref_name}`, pp & 95% `image_member`-Cluster Bootstrap CI)",
                "",
                "| Candidate | " + " | ".join(lbl for _, lbl in key_ci_cols) + " |",
                "| :--- | " + " | ".join(":---:" for _ in key_ci_cols) + " |",
            ]
        )
        for name in ordered_names:
            if name not in comp_dict:
                continue
            m_map = comp_dict[name]["metrics"]
            vals = [_fmt_delta_ci(m_map[k], scale=100.0, unit="pp") for k, _ in key_ci_cols]
            lines.append(f"| `{name}` | " + " | ".join(vals) + " |")

    sec = 3
    if comparison.get("reference_s300") and comparison.get("comparisons_vs_s300"):
        _append_delta_table(f"{sec}. Deltas vs s300", comparison["reference_s300"], comparison["comparisons_vs_s300"])
        sec += 1
    if comparison.get("reference_base") and comparison.get("comparisons_vs_base"):
        _append_delta_table(f"{sec}. Deltas vs Base", comparison["reference_base"], comparison["comparisons_vs_base"])
        sec += 1
    if comparison.get("comparisons_vs_first"):
        first_ref = list(cands.keys())[0]
        _append_delta_table(f"{sec}. Deltas vs {first_ref}", first_ref, comparison["comparisons_vs_first"])

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 5. Sharded 8-GPU Inference & Per-Record Atomic Resume
# ---------------------------------------------------------------------------


def run_worker_shard(
    *,
    suite_jsonl: Path,
    shard_out: Path,
    rank: int,
    world_size: int,
    model_dir: Path | None = None,
    sensenova_repo: Path | None = None,
    realiad_root: Path | None = None,
    variety_root: Path | None = None,
    peft_adapter: Path | None = None,
    base_only: bool = False,
    merge_peft: bool = True,
    disable_thinking: bool = True,
    max_new_tokens: int | None = None,
    evaluator_override: Any | None = None,
    image_loader_override: Any | None = None,
    generate_fn_override: Any | None = None,
) -> list[dict[str, Any]]:
    """Run one `rank/world_size` shard with per-record atomic JSONL persistence & crash resume."""
    if world_size < 1 or rank < 0 or rank >= world_size:
        raise ValueError(f"Invalid shard rank/world_size: {rank}/{world_size}")

    suite_items = load_v4_source_dev_suite(suite_jsonl)
    shard_items = [it for idx, it in enumerate(suite_items) if (idx % world_size) == rank]
    expected_by_id = {str(it["id"]): it for it in shard_items}

    completed_rows, ignored_corrupt = load_partial_shard_jsonl(shard_out, expected_by_id)
    if ignored_corrupt > 0:
        # Clean out truncated/corrupt lines atomically before resuming
        atomic_write_jsonl(shard_out, completed_rows)

    completed_by_id: dict[str, dict[str, Any]] = {str(r["id"]): r for r in completed_rows}
    remaining_items = [it for it in shard_items if str(it["id"]) not in completed_by_id]

    if not remaining_items:
        # Ensure empty shard file exists if shard had 0 expected items
        if not shard_out.is_file():
            atomic_write_jsonl(shard_out, [])
        print(
            f"[eval_v4_source_gate rank {rank}/{world_size}] "
            f"already complete ({len(completed_rows)}/{len(shard_items)}); skipping model load",
            flush=True,
        )
        return [completed_by_id[str(it["id"])] for it in shard_items]

    # Lazy-import GPU / model dependencies only when inference is actually needed
    if evaluator_override is None or generate_fn_override is None:
        import torch
        from iadu.fixpoint.train_und_lora import UND_SYSTEM_PROMPT
        from tools.eval_iad_interact_bench import generate_multiturn_turn
        from tools.eval_mmad_open import NON_THINKING_ASSISTANT_PREFIX, SenseNovaOpenEvaluator
    else:
        torch = None  # type: ignore[assignment]
        UND_SYSTEM_PROMPT = ""
        NON_THINKING_ASSISTANT_PREFIX = "<think>\n\n</think>\n\n"
        generate_multiturn_turn = generate_fn_override

    if evaluator_override is not None:
        evaluator = evaluator_override
    else:
        if model_dir is None or sensenova_repo is None:
            raise ValueError("model_dir and sensenova_repo are required when evaluator_override is None")
        evaluator = SenseNovaOpenEvaluator(
            model_dir=model_dir,
            sensenova_repo=sensenova_repo,
            peft_adapter=None if base_only else peft_adapter,
            merge_peft=bool(merge_peft and not base_only),
            same_weight_keep=None,
            mot_bridge_ckpt=None,
            device="cuda",
            dtype=torch.bfloat16,
            disable_thinking=bool(disable_thinking),
        )

    if image_loader_override is not None:
        loader = image_loader_override
        should_close_loader = False
    else:
        from tools.eval_v3_source_dev import _DevImageLoader

        if realiad_root is None or variety_root is None:
            raise ValueError("realiad_root and variety_root are required when image_loader_override is None")
        loader = _DevImageLoader(realiad_root, variety_root)
        should_close_loader = True

    eff_max_new = int(max_new_tokens) if max_new_tokens is not None else (512 if disable_thinking else 1024)
    gen_fn = generate_fn_override or generate_multiturn_turn
    t0 = time.time()
    newly_done = 0

    try:
        for it in remaining_items:
            mi = it["model_input"]
            images, q_idx = loader.load_item_images(mi)
            user_turns = list(mi["user_turns"])
            history: list[tuple[str, str]] = []
            asst_turns: list[str] = []
            cached_vis: dict[str, Any] | None = None

            for ut in user_turns:
                resp, _, cached_vis = gen_fn(
                    evaluator=evaluator,
                    images=list(images),
                    history=history,
                    user_turn=ut,
                    max_new_tokens=eff_max_new,
                    system_message=UND_SYSTEM_PROMPT,
                    disable_thinking=bool(disable_thinking),
                    field=None,
                    delta_h_gen=None,
                    query_img_index=q_idx,
                    cached_vision=cached_vis,
                )
                asst_turns.append(str(resp))
                hist_resp = (
                    (NON_THINKING_ASSISTANT_PREFIX + str(resp))
                    if (disable_thinking and not str(resp).lstrip().startswith("<think>"))
                    else str(resp)
                )
                history.append((ut, hist_resp))

            pred_row = {
                "id": it["id"],
                "axis": it["axis"],
                "sub_axis": it["sub_axis"],
                "assistant_turns": asst_turns,
            }
            completed_by_id[str(it["id"])] = pred_row
            ordered_now = [completed_by_id[str(x["id"])] for x in shard_items if str(x["id"]) in completed_by_id]
            # Per-record atomic JSONL write guarantees zero partial lines on kill/crash
            atomic_write_jsonl(shard_out, ordered_now)

            newly_done += 1
            del cached_vis
            if newly_done % 20 == 0:
                gc.collect()
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        if should_close_loader and hasattr(loader, "close"):
            loader.close()

    final_rows = [completed_by_id[str(it["id"])] for it in shard_items]
    print(
        f"[eval_v4_source_gate rank {rank}/{world_size}] "
        f"done +{newly_done} (total {len(final_rows)}/{len(shard_items)}) in {time.time() - t0:.1f}s -> {shard_out}",
        flush=True,
    )
    return final_rows


def _resolve_model_and_assets(
    *,
    data_root: Path,
    model_dir: Path | None,
    sensenova_repo: Path | None,
    adapter: Path | None,
    base_only: bool,
) -> tuple[Path, Path, bool, tuple[Path, ...], list[str], str]:
    data = data_root.resolve()
    model = (
        model_dir.resolve()
        if model_dir is not None
        else Path(os.environ.get("IADU_REPLAY_MODEL", data / "models" / "sensenova" / "SenseNova-U1.5-8B-MoT")).resolve()
    )
    sensenova = (
        sensenova_repo.resolve()
        if sensenova_repo is not None
        else (data / "models" / "ref_code" / "SenseNova-U1").resolve()
    )
    if not (model / "config.json").is_file() or not (sensenova / "src" / "sensenova_u1").is_dir():
        raise FileNotFoundError(f"Expected local SenseNova model and code in {model} and {sensenova}")

    is_base = bool(base_only or adapter is None or str(adapter) == "-")
    if is_base:
        assets: tuple[Path, ...] = ()
        flags = ["--base-only", "--disable-thinking"]
        tag = "base"
    else:
        peft = adapter.resolve(strict=True)
        config = peft / "adapter_config.json"
        if not config.is_file():
            raise FileNotFoundError(f"Missing adapter_config.json in {peft}")
        weight_files = [
            p for name in ("adapter_model.safetensors", "adapter_model.bin") if (p := peft / name).is_file()
        ]
        if not weight_files:
            raise FileNotFoundError(f"No PEFT adapter weights in {peft}")
        assets = (config, *weight_files)
        flags = list(EVAL_FLAGS)
        tag = peft.parent.name if peft.name in ("peft", "adapter", "lora") else peft.name
    return model, sensenova, is_base, assets, flags, tag


def run_distributed_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Coordinate multi-GPU sharded inference with crash-safe resume and final scoring."""
    suite = args.suite_jsonl.resolve(strict=True)
    suite_items = load_v4_source_dev_suite(suite)
    output = args.output_dir.resolve()
    data = args.data_root.resolve()
    realiad_root = (args.realiad_root or (data / "datasets" / "Real-IAD")).resolve()
    variety_root = (args.variety_root or (data / "datasets" / "Real-IAD_Variety")).resolve()

    model, sensenova, is_base, assets, flags, default_tag = _resolve_model_and_assets(
        data_root=data,
        model_dir=args.model_dir,
        sensenova_repo=args.sensenova_repo,
        adapter=args.adapter,
        base_only=args.base_only,
    )
    model_tag = args.model_tag or default_tag

    if args.num_shards is not None:
        os.environ["NUM_GPUS"] = str(args.num_shards)
    devices = gpu_devices()
    world_size = len(devices)
    revisions = [file_revision(p) for p in (suite, *assets)]

    manifest = {
        "version": 1,
        "evaluator": "tools.eval_v4_source_gate",
        "data_root": str(data),
        "model_dir": str(model),
        "inputs": revisions,
        "world_size": world_size,
        "evaluation_flags": flags,
    }
    output.mkdir(parents=True, exist_ok=True)

    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output / "run.json"
        if manifest_path.exists():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing != manifest:
                raise ValueError(f"Output directory already belongs to a different eval run: {output}")
        else:
            if any(output.glob("shard_*.jsonl")) or (output / "summary.json").exists():
                raise ValueError(f"Output directory contains results without run.json manifest: {output}")
            write_json(manifest_path, manifest)

        with TemporaryDirectory(prefix=".eval-v4-peft-", dir=output) as temp:
            adapter_view = Path(temp) / "adapter"
            adapter_view.mkdir()
            for asset in assets:
                (adapter_view / asset.name).symlink_to(asset)

            jobs: list[tuple[int, Path, Path, subprocess.Popen]] = []
            shard_paths: list[Path] = []
            failures: list[str] = []

            try:
                for rank, device in enumerate(devices):
                    shard_items = suite_items[rank::world_size]
                    expected_by_id = {str(it["id"]): it for it in shard_items}
                    shard_path = output / f"shard_{rank:02d}.jsonl"
                    shard_paths.append(shard_path)

                    done_rows, _ = load_partial_shard_jsonl(shard_path, expected_by_id)
                    if len(done_rows) == len(shard_items):
                        if not shard_path.is_file():
                            atomic_write_jsonl(shard_path, [])
                        print(
                            f"[eval_v4_source_gate] reusing complete rank {rank} ({len(done_rows)} items)",
                            flush=True,
                        )
                        continue

                    log_path = output / f"shard_{rank:02d}.log"
                    cmd = [
                        sys.executable,
                        "-m",
                        "tools.eval_v4_source_gate",
                        "--worker",
                        "--rank",
                        str(rank),
                        "--world-size",
                        str(world_size),
                        "--suite-jsonl",
                        str(suite),
                        "--shard-out",
                        str(shard_path),
                        "--data-root",
                        str(data),
                        "--model-dir",
                        str(model),
                        "--sensenova-repo",
                        str(sensenova),
                        "--realiad-root",
                        str(realiad_root),
                        "--variety-root",
                        str(variety_root),
                    ]
                    if is_base:
                        cmd.append("--base-only")
                    else:
                        cmd.extend(["--adapter", str(adapter_view)])
                    if args.max_new_tokens is not None:
                        cmd.extend(["--max-new-tokens", str(args.max_new_tokens)])

                    with log_path.open("ab") as log_fh:
                        proc = subprocess.Popen(
                            cmd,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                            stdout=log_fh,
                            stderr=subprocess.STDOUT,
                            pass_fds=(lock.fileno(),),
                        )
                    jobs.append((rank, shard_path, log_path, proc))
                    print(
                        f"[eval_v4_source_gate] started rank {rank} on GPU {device} "
                        f"(resuming from {len(done_rows)}/{len(shard_items)}); log {log_path}",
                        flush=True,
                    )

                for rank, shard_path, log_path, proc in jobs:
                    rc = proc.wait()
                    if rc != 0:
                        failures.append(f"rank {rank} exited {rc} (see {log_path})")
            finally:
                for _, _, _, proc in jobs:
                    if proc.poll() is None:
                        proc.terminate()
                for _, _, _, proc in jobs:
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()

            if failures:
                raise RuntimeError("v4 source gate shard failures:\n" + "\n".join(failures))

        if [file_revision(p) for p in (suite, *assets)] != revisions:
            raise RuntimeError("Suite JSONL or PEFT adapter changed during evaluation")

        # Merge shards in suite order and write atomic predictions.jsonl + summary
        all_preds_by_id: dict[str, dict[str, Any]] = {}
        for sp in shard_paths:
            for row in read_jsonl(sp):
                all_preds_by_id[str(row["id"])] = row
        ordered_preds = [all_preds_by_id[str(it["id"])] for it in suite_items if str(it["id"]) in all_preds_by_id]
        atomic_write_jsonl(output / "predictions.jsonl", ordered_preds)

        summary = score_v4_source_dev(suite_items, ordered_preds, require_complete=True)
        summary["model_tag"] = model_tag
        summary["world_size"] = world_size
        write_json(output / "summary.json", summary)
        atomic_write_text(output / "summary.md", render_single_summary_markdown(summary, model_tag=model_tag))

    print(f"[eval_v4_source_gate] complete: {output / 'summary.json'}", flush=True)
    print(json.dumps(summary["gate_summary"], indent=2, ensure_ascii=False))
    return summary


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------


def _parse_compare_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"--compare entries must be NAME=PATH, got {spec!r}")
    name, raw_path = spec.split("=", 1)
    name = name.strip()
    if not name or not raw_path.strip():
        raise argparse.ArgumentTypeError(f"Invalid --compare entry: {spec!r}")
    return name, Path(raw_path.strip())


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite-jsonl", type=Path, required=True, help="Path to source_dev_v4.jsonl")

    # Modes
    p.add_argument("--score-only", action="store_true", help="Pure-CPU scoring on existing predictions")
    p.add_argument(
        "--compare",
        nargs="+",
        default=None,
        help="Multi-candidate comparison: NAME=PATH ... (e.g. Base=dir0 s300=dir1 s64=dir2)",
    )
    p.add_argument("--worker", action="store_true", help="Internal single-shard worker mode")

    # Model & distributed inference flags
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--model-dir", type=Path, default=None, help="Override local SenseNova model path (or IADU_REPLAY_MODEL)")
    p.add_argument("--sensenova-repo", type=Path, default=None)
    p.add_argument("--realiad-root", type=Path, default=None)
    p.add_argument("--variety-root", type=Path, default=None)
    p.add_argument(
        "--adapter",
        "--peft-adapter",
        dest="adapter",
        type=Path,
        default=None,
        help="PEFT adapter directory (or '-' / --base-only for unadapted base)",
    )
    p.add_argument("--base-only", action="store_true", help="Evaluate unadapted base model")
    p.add_argument("--num-shards", type=int, default=None, help="Number of GPU shards (default: NUM_GPUS env or 8)")
    p.add_argument("--rank", type=int, default=0, help="Worker shard rank")
    p.add_argument("--world-size", type=int, default=1, help="Worker world size")
    p.add_argument("--shard-out", type=Path, default=None, help="Worker shard output JSONL path")
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory for sharded eval / score-only")
    p.add_argument("--predictions", type=Path, default=None, help="Predictions JSONL or directory for --score-only")
    p.add_argument("--allow-incomplete", action="store_true", help="Allow partial predictions in --score-only / --compare")
    p.add_argument("--model-tag", type=str, default=None)

    # Compare / output options
    p.add_argument("--ref-s300", type=str, default=None, help="Candidate name to use as s300 reference")
    p.add_argument("--ref-base", type=str, default=None, help="Candidate name to use as Base reference")
    p.add_argument("--n-bootstrap", type=int, default=1000, help="Paired cluster bootstrap resamples")
    p.add_argument("--seed", type=int, default=2026, help="Random seed for bootstrap")
    p.add_argument("--out-json", type=Path, default=None, help="Structured JSON output path")
    p.add_argument("--out-md", type=Path, default=None, help="Markdown table/report output path")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    require_complete = not bool(args.allow_incomplete)

    if args.compare:
        suite_items = load_v4_source_dev_suite(args.suite_jsonl.resolve(strict=True))
        cand_preds: dict[str, list[dict[str, Any]]] = {}
        for spec in args.compare:
            name, path = _parse_compare_spec(spec)
            if name in cand_preds:
                raise ValueError(f"Duplicate candidate name in --compare: {name!r}")
            cand_preds[name] = load_predictions_from_path(path)

        comparison = compare_candidates(
            suite_items,
            cand_preds,
            ref_s300=args.ref_s300,
            ref_base=args.ref_base,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            require_complete=require_complete,
        )
        md = render_comparison_markdown(comparison)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.out_json, comparison)
        if args.out_md is not None:
            atomic_write_text(args.out_md, md)
        print(md, end="")
        return 0

    if args.score_only:
        suite_items = load_v4_source_dev_suite(args.suite_jsonl.resolve(strict=True))
        pred_source = args.predictions or args.output_dir
        if pred_source is None:
            raise SystemExit("--score-only requires --predictions or --output-dir")
        preds = load_predictions_from_path(pred_source)
        summary = score_v4_source_dev(suite_items, preds, require_complete=require_complete)
        tag = args.model_tag or pred_source.resolve().stem
        summary["model_tag"] = tag
        md = render_single_summary_markdown(summary, model_tag=tag)

        out_json = args.out_json or (args.output_dir / "summary.json" if args.output_dir else None)
        out_md = args.out_md or (args.output_dir / "summary.md" if args.output_dir else None)
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            write_json(out_json, summary)
        if out_md is not None:
            atomic_write_text(out_md, md)
        print(md, end="")
        return 0

    if args.worker:
        if args.shard_out is None:
            raise SystemExit("--worker requires --shard-out")
        data = args.data_root.resolve()
        model_dir = (
            args.model_dir.resolve()
            if args.model_dir is not None
            else Path(os.environ.get("IADU_REPLAY_MODEL", data / "models" / "sensenova" / "SenseNova-U1.5-8B-MoT")).resolve()
        )
        sensenova_repo = (
            args.sensenova_repo.resolve()
            if args.sensenova_repo is not None
            else (data / "models" / "ref_code" / "SenseNova-U1").resolve()
        )
        realiad_root = (args.realiad_root or (data / "datasets" / "Real-IAD")).resolve()
        variety_root = (args.variety_root or (data / "datasets" / "Real-IAD_Variety")).resolve()
        is_base = bool(args.base_only or args.adapter is None or str(args.adapter) == "-")
        run_worker_shard(
            suite_jsonl=args.suite_jsonl.resolve(strict=True),
            shard_out=args.shard_out.resolve(),
            rank=args.rank,
            world_size=args.world_size,
            model_dir=model_dir,
            sensenova_repo=sensenova_repo,
            realiad_root=realiad_root,
            variety_root=variety_root,
            peft_adapter=None if is_base else args.adapter.resolve(strict=True),
            base_only=is_base,
            merge_peft=not is_base,
            disable_thinking=True,
            max_new_tokens=args.max_new_tokens,
        )
        return 0

    if args.output_dir is None:
        raise SystemExit("Specify --output-dir for sharded evaluation, or --score-only / --compare")
    run_distributed_eval(args)
    return 0


def _stop_on_signal(signum: int, _frame: Any) -> None:
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop_on_signal)
    raise SystemExit(main())
