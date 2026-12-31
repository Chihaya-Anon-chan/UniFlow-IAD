#!/usr/bin/env python3
"""Unified UniFlow-IAD SFT Dataset Mixer & Quality-Control Pipeline (`tools/build_uniflow_sft_mix.py`).

Builds the final Pure K=1 unified SFT training dataset by combining:
  1. 100% Rubric-as-Judge Gold (`groundiad_8k_rubric_gold.jsonl`):
       - Deep Thinking single-turn (`anom_multibox_micro`, `adv_normal`)
       - Native `<img>` multi-turn (`native_multiturn`: `localize_to_repair`,
         `verify_normal_to_inject`, `followup_challenge`)
  2. Non-Thinking Multi-Turn Views (default `--nt-multiturn-ratio 0.40`):
       - Deterministically strips `<think>...</think>` -> `<think>\\n\\n</think>\\n\\n` on every
         assistant turn of sampled `native_multiturn` records while preserving exact Rubric-verified
         conclusions and `[ACTION: REPAIR|INJECT | ...]\\n<img>` triggers so Non-Thinking mode can
         natively trigger generation in `IAD-InteractBench`.
  3. Clean Single-Turn Non-Thinking Records from `groundiad_30k_dual_multibox.jsonl`:
       - STRICTLY filters `reasoning_mode == "non_thinking"` (NEVER dilutes Rubric Gold with
         legacy shallow `<think>` trajectories!).
       - Stratified downsampling (`--max-nt-single 11000`) preserving 100% of multi-box
         (`len(gt_boxes_norm) > 1`) and adversarial normal samples.
  4. Deterministic 5-Axis Source-Domain Industrial MCQ / QA Augmentation (`--num-source-mcq 2500`):
       - (a) `anomaly_det`: balanced normal/defective discrimination (incl. adversarial phrasing)
       - (b) `defect_cls`:  4-choice defect classification with disjoint-family source distractors
       - (c) `defect_loc`:  4-choice unambiguous 3x3 spatial region localization
       - (d) `defect_desc`: 4-choice defect appearance & severity description from disjoint families
       - (e) `obj_cls`:     4-choice source-domain industrial object category recognition
       - Zero verbatim MMAD templates; balanced A/B/C/D answer rotation; 80% `non_thinking` +
         up to 20% `thinking` ONLY when backed by an authenticated Rubric Gold `<think>` chain
         (NEVER fabricates synthetic reasoning!).

Hard Quality & Security Gates:
  - Strict Zero-Leakage Hard Gate: ONLY `source in {"Real-IAD", "Real-IAD_Variety"}`; any record
    touching `mvtec`, `visa`, `loco`, `goodsad`, `mmad`, or held-out derivatives raises PermissionError.
  - Global Audit Bad-Image Purge: parses `groundiad_8k_rubric_gold.audit.jsonl` and drops every
    `image_quality`-rejected `image_member` / `sample_id` across ALL sources.
  - Zero-CJK & Geometry Integrity Gate: removes any record containing CJK characters, unclosed
    `<think>` tags, or invalid/missing anomalous `gt_boxes_norm`.
  - 100% schema compatible with `iadu.fixpoint.train_uniflow_ddp.UniFlowUndDataset`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from iadu.data.lineage import HELDOUT_DATASETS, HELDOUT_DERIVATIVES, is_heldout  # noqa: E402
from iadu.eval.open_bench import has_unclosed_think, strip_think_tags  # noqa: E402


# ---------------------------------------------------------------------------
# Constants, Default Paths & Regexes
# ---------------------------------------------------------------------------

DEFAULT_RUBRIC_GOLD = Path("work/counterfactual_iad/groundiad_8k_rubric_gold.jsonl")
DEFAULT_RUBRIC_AUDIT = Path("work/counterfactual_iad/groundiad_8k_rubric_gold.audit.jsonl")
DEFAULT_DUAL_30K = Path("work/counterfactual_iad/groundiad_30k_dual_multibox.jsonl")

NON_THINKING_PREFIX = "<think>\n\n</think>\n\n"
ALLOWED_SOURCES: frozenset[str] = frozenset({"Real-IAD", "Real-IAD_Variety"})
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = tuple(
    sorted(
        {
            "mvtec",
            "visa",
            "loco",
            "mvtec_loco",
            "goodsad",
            "mmad",
            "defect_spectrum",
            "ds_mvtec",
            "imdd_mvtec",
            *(s.lower() for s in HELDOUT_DATASETS),
            *(s.lower() for s in HELDOUT_DERIVATIVES),
        }
    )
)

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_THINK_BLOCK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
_ACTION_BRACKET_RE = re.compile(r"\[ACTION:\s*(REPAIR|INJECT)\b[^\]]*\]", re.IGNORECASE)
_ACTION_XML_RE = re.compile(r"<\s*(GEN_REPAIR|GEN_INJECT)\b", re.IGNORECASE)

_QUADRANT_NAMES: tuple[str, ...] = (
    "top-left",
    "top-center",
    "top-right",
    "middle-left",
    "center",
    "middle-right",
    "bottom-left",
    "bottom-center",
    "bottom-right",
)

_QUADRANT_HUMAN: dict[str, str] = {
    "top-left": "Upper-left area",
    "top-center": "Upper-center area",
    "top-right": "Upper-right area",
    "middle-left": "Middle-left area",
    "center": "Central area",
    "middle-right": "Middle-right area",
    "bottom-left": "Lower-left area",
    "bottom-center": "Lower-center area",
    "bottom-right": "Lower-right area",
}

# Canonical defect-family clustering so MCQ distractors NEVER collide semantically!
_DEFECT_FAMILY_RULES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("scratch", "surface scratch", ("scratch", "scrape", "gouge", "score")),
    ("stain_discoloration", "stain or discoloration", ("stain", "discolor", "oilstain", "oil stain", "watermark", "ink", "smudge", "spot", "tarnish", "yellowing")),
    ("pit_dent", "pit or dent", ("pit", "dent", "dimple", "depression", "crater", "concav", "nick")),
    ("crack_fracture", "crack or fracture", ("crack", "fractur", "break", "broken", "split", "fissure", "shatter")),
    ("abrasion_scuff", "abrasion or scuff", ("abrasion", "scuff", "wear", "rub", "chaf", "peel", "flak")),
    ("missing_part", "missing part or chip", ("missing", "absent", "lack", "incomplete", "chip", "cutout", "gap")),
    ("deformation", "deformation or bend", ("deform", "bend", "bent", "warp", "twist", "bulge", "swell", "misshapen", "crush")),
    ("contamination", "foreign object contamination", ("contamin", "foreign", "debris", "dust", "fiber", "particle", "residue", "glue", "adhesive", "dirt", "gelatin")),
    ("burn_scorch", "burn or scorch mark", ("burn", "scorch", "char", "melt", "thermal")),
    ("porosity_hole", "porosity or pinhole", ("poros", "hole", "pinhole", "void", "bubble", "blister", "cavity")),
    ("corrosion_rust", "corrosion or rust", ("rust", "corros", "oxid")),
    ("excess_material", "excess material or burr", ("excess", "burr", "flash", "protrus", "lump", "overflow", "solder bridge", "extra")),
    ("misalignment", "misalignment or offset", ("misalign", "offset", "shift", "crooked", "skew", "displac")),
)

_UNKNOWN_DEFECT_TOKENS: frozenset[str] = frozenset(
    {"", "none", "null", "n/a", "na", "unknown", "normal", "ok", "good", "defect", "anomaly", "other"}
)


# ---------------------------------------------------------------------------
# 1. Hard Zero-Leakage, Audit Bad-Image, CJK & Geometry Validators
# ---------------------------------------------------------------------------


def assert_zero_leakage_record(record: Mapping[str, Any], *, context: str = "") -> str:
    """Hard gate: allow ONLY `Real-IAD` and `Real-IAD_Variety`; immediately refuse any held-out hit."""
    src = str(record.get("source") or "").strip()
    if src not in ALLOWED_SOURCES:
        raise PermissionError(
            f"[ZERO-LEAKAGE HARD GATE] Refused disallowed source={src!r} "
            f"(id={record.get('id')!r}, context={context}). Allowed: {sorted(ALLOWED_SOURCES)}."
        )

    tokens: list[str] = [src.lower().replace("-", "_")]
    for k in ("dataset", "category", "id", "image_member", "ref_member", "mask_member", "image_path", "ref_path", "mask_path"):
        val = record.get(k)
        if val:
            s = str(val).lower().replace("-", "_")
            for bad in FORBIDDEN_PATH_TOKENS:
                if bad in s:
                    raise PermissionError(
                        f"[ZERO-LEAKAGE HARD GATE] Forbidden held-out token {bad!r} in field {k}={val!r} "
                        f"(id={record.get('id')!r}, context={context})."
                    )
            tokens.extend(re.split(r"[/\\:]+", s))

    for item in record.get("lineage") or []:
        s = str(item).lower().replace("-", "_")
        for bad in FORBIDDEN_PATH_TOKENS:
            if bad in s:
                raise PermissionError(
                    f"[ZERO-LEAKAGE HARD GATE] Forbidden held-out token {bad!r} in lineage={item!r} "
                    f"(id={record.get('id')!r}, context={context})."
                )
        tokens.append(s)

    if is_heldout(tokens):
        raise PermissionError(
            f"[ZERO-LEAKAGE HARD GATE] Record id={record.get('id')!r} triggered `is_heldout()` (context={context})."
        )
    return src


def has_cjk(text: str | None) -> bool:
    return bool(text and _CJK_RE.search(text))


def record_has_cjk(record: Mapping[str, Any]) -> bool:
    """Return True if any conversation text field contains CJK characters."""
    turns = record.get("turns")
    if isinstance(turns, list) and turns:
        for t in turns:
            if has_cjk(str(t.get("content", ""))):
                return True
    if has_cjk(str(record.get("user_prompt") or "")):
        return True
    if has_cjk(str(record.get("assistant_target") or "")):
        return True
    return False


def validate_gt_boxes(boxes: Any, *, is_anomaly: bool) -> tuple[bool, list[list[float]]]:
    """Validate normalized `[x1, y1, x2, y2]` bounding boxes in `[0, 1]`."""
    if not is_anomaly:
        if boxes is None or boxes == []:
            return True, []
        # Normal record should not carry anomaly boxes
        return False, []

    if not isinstance(boxes, (list, tuple)) or len(boxes) == 0:
        return False, []

    cleaned: list[list[float]] = []
    for b in boxes:
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            return False, []
        try:
            x1, y1, x2, y2 = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
        except (TypeError, ValueError):
            return False, []
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return False, []
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            return False, []
        cleaned.append([round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)])
    return True, cleaned


def extract_record_boxes(record: Mapping[str, Any]) -> list[list[float]]:
    """Extract candidate `gt_boxes_norm` from top-level or `geometry`."""
    raw = record.get("gt_boxes_norm")
    if isinstance(raw, list) and len(raw) > 0:
        return raw
    geom = record.get("geometry") or {}
    if isinstance(geom, Mapping):
        if isinstance(geom.get("boxes_norm"), list) and geom["boxes_norm"]:
            return geom["boxes_norm"]
        if isinstance(geom.get("bbox_norm"), list) and len(geom["bbox_norm"]) == 4:
            return [geom["bbox_norm"]]
    return []


def record_has_unclosed_think(record: Mapping[str, Any]) -> bool:
    turns = record.get("turns")
    if isinstance(turns, list) and turns:
        for t in turns:
            if str(t.get("role", "")).lower() == "assistant" and has_unclosed_think(str(t.get("content", ""))):
                return True
        return False
    return has_unclosed_think(str(record.get("assistant_target") or ""))


def _extract_member_from_sample_id(sample_id: str) -> str | None:
    parts = str(sample_id or "").split("::", 2)
    if len(parts) == 3 and parts[2]:
        return parts[2]
    return None


def load_bad_image_members_from_audit(
    audit_jsonl: Path | None,
    id_to_member: Mapping[str, str] | None = None,
) -> tuple[set[str], set[str], int]:
    """Parse `rubric_gold.audit.jsonl` and return `(bad_image_members, bad_sample_ids, n_audit_rows)`
    for every record rejected due to `image_quality` (e.g. all-black/corrupt/low-variance images)."""
    bad_members: set[str] = set()
    bad_ids: set[str] = set()
    if audit_jsonl is None or not audit_jsonl.is_file():
        return bad_members, bad_ids, 0

    n_rows = 0
    for line in audit_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        n_rows += 1
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue

        stage = str(rec.get("accepted_stage") or "").lower()
        q_reasons = rec.get("quality_reasons") or []
        err = str(rec.get("error") or "").lower()
        reasons_flat = " ".join(str(x).lower() for x in q_reasons) if isinstance(q_reasons, list) else str(q_reasons).lower()
        all_reasons = " ".join(str(x).lower() for x in (rec.get("reasons") or [])) if isinstance(rec.get("reasons"), list) else ""

        is_img_quality_reject = (
            stage == "skipped_quality"
            or "image_quality" in reasons_flat
            or "image_quality" in err
            or "image_quality" in all_reasons
            or "low_variance" in reasons_flat
            or "all_black" in reasons_flat
            or "corrupt" in reasons_flat
            or "too_dark" in reasons_flat
        )
        if not is_img_quality_reject:
            continue

        sid = str(rec.get("sample_id") or rec.get("id") or "").strip()
        if sid:
            bad_ids.add(sid)
            if id_to_member and sid in id_to_member:
                bad_members.add(id_to_member[sid])
            derived = _extract_member_from_sample_id(sid)
            if derived:
                bad_members.add(derived)
        im = str(rec.get("image_member") or "").strip()
        if im:
            bad_members.add(im)

    return bad_members, bad_ids, n_rows


# ---------------------------------------------------------------------------
# 2. Non-Thinking Multi-Turn View Conversion (Preserving `[ACTION: ...]<img>`)
# ---------------------------------------------------------------------------


def strip_think_to_non_thinking_prefix(assistant_text: str) -> str:
    """Replace any `<think>...</think>` block with official `<think>\\n\\n</think>\\n\\n` while
    preserving the entire Rubric-verified answer and `[ACTION: ...]<img>` trigger verbatim."""
    body = _THINK_BLOCK_RE.sub("", assistant_text or "").lstrip()
    return f"{NON_THINKING_PREFIX}{body}"


def make_non_thinking_multiturn_view(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Convert an accepted Rubric `native_multiturn` (thinking) record into a clean Non-Thinking
    multi-turn view with empty `<think>\\n\\n</think>\\n\\n` on every assistant turn."""
    raw_turns = rec.get("turns")
    if not isinstance(raw_turns, list) or len(raw_turns) < 4:
        raise ValueError(f"Expected multi-turn record with >=4 turns, got {len(raw_turns) if isinstance(raw_turns, list) else type(raw_turns)}")

    new_turns: list[dict[str, str]] = []
    for t in raw_turns:
        role = str(t.get("role", "user")).strip().lower()
        content = str(t.get("content", ""))
        if role == "assistant":
            orig_has_img = "<img>" in content
            orig_actions = _ACTION_BRACKET_RE.findall(content)
            converted = strip_think_to_non_thinking_prefix(content)
            if orig_has_img and "<img>" not in converted:
                raise RuntimeError(f"Non-Thinking multi-turn conversion lost `<img>` trigger for id={rec.get('id')!r}")
            if orig_actions and not _ACTION_BRACKET_RE.findall(converted):
                raise RuntimeError(f"Non-Thinking multi-turn conversion lost `[ACTION:]` tag for id={rec.get('id')!r}")
            new_turns.append({"role": "assistant", "content": converted})
        else:
            new_turns.append({"role": role, "content": content})

    out = normalize_to_uniflow_schema(rec)
    orig_parent_id = str(rec.get("parent_id") or out["id"])
    out["parent_id"] = orig_parent_id
    out["id"] = f"{out['id']}::nt_mt"
    out["reasoning_mode"] = "non_thinking"
    out["sample_class"] = "native_multiturn_nt"
    out["turns"] = new_turns
    out["user_prompt"] = new_turns[0]["content"]
    out["assistant_target"] = new_turns[1]["content"]
    out["num_turns"] = sum(1 for t in new_turns if t["role"] == "assistant")
    return out


# ---------------------------------------------------------------------------
# 3. Unified Schema Normalizer (100% Compatible with `UniFlowUndDataset` & DAPO)
# ---------------------------------------------------------------------------


def normalize_to_uniflow_schema(
    rec: Mapping[str, Any],
    *,
    sample_class_override: str | None = None,
    workflow_override: str | None = None,
    reasoning_mode_override: str | None = None,
    source_meta_fallback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize any source record into the exact clean schema consumed by `UniFlowUndDataset` & DAPO."""
    is_anom = bool(rec.get("is_anomaly", (rec.get("geometry") or {}).get("has_defect", False)))
    _, boxes = validate_gt_boxes(extract_record_boxes(rec), is_anomaly=is_anom)

    raw_turns = rec.get("turns")
    if isinstance(raw_turns, list) and len(raw_turns) >= 2:
        turns = [{"role": str(t["role"]).strip().lower(), "content": str(t["content"])} for t in raw_turns]
    else:
        turns = [
            {"role": "user", "content": str(rec.get("user_prompt") or "")},
            {"role": "assistant", "content": str(rec.get("assistant_target") or "")},
        ]

    has_ref = rec.get("has_reference")
    if has_ref is None:
        has_ref = bool(rec.get("ref_member") or rec.get("ref_path"))

    rmode = str(reasoning_mode_override or rec.get("reasoning_mode") or "non_thinking").strip().lower()
    if rmode in ("deep_thinking", "think"):
        rmode = "thinking"

    rec_id = str(rec.get("id") or "")
    parent_id = str(rec.get("parent_id") or rec_id)

    fb = source_meta_fallback or {}
    open_report = str(rec.get("open_report") or fb.get("open_report") or "").strip()
    if not open_report:
        open_report = strip_think_tags(turns[1]["content"]).strip()
    defect_type = rec.get("defect_type") if rec.get("defect_type") not in (None, "") else fb.get("defect_type")
    if defect_type in (None, ""):
        defect_type = "none" if not is_anom else "defect"
    severity = rec.get("severity") if rec.get("severity") not in (None, "") else fb.get("severity")
    if severity in (None, ""):
        severity = "none" if not is_anom else "moderate"

    geom = dict(rec.get("geometry") or fb.get("geometry") or {})
    geom.setdefault("has_defect", is_anom)
    geom["boxes_norm"] = boxes
    if boxes and not geom.get("bbox_norm"):
        geom["bbox_norm"] = boxes[0]

    out: dict[str, Any] = {
        "id": rec_id,
        "parent_id": parent_id,
        "status": "ok",
        "source": str(rec.get("source") or ""),
        "category": str(rec.get("category") or ""),
        "image_member": rec.get("image_member"),
        "image_path": rec.get("image_path"),
        "ref_member": rec.get("ref_member"),
        "ref_path": rec.get("ref_path"),
        "has_reference": bool(has_ref),
        "mask_member": rec.get("mask_member"),
        "mask_path": rec.get("mask_path"),
        "is_anomaly": is_anom,
        "gt_boxes_norm": boxes,
        "geometry": geom,
        "open_report": open_report,
        "defect_type": str(defect_type),
        "severity": str(severity),
        "reasoning_mode": rmode,
        "sample_class": str(sample_class_override or rec.get("sample_class") or "nt_single_struct"),
        "workflow": str(workflow_override or rec.get("workflow") or "single_turn_struct"),
        "user_prompt": turns[0]["content"],
        "assistant_target": turns[1]["content"],
        "turns": turns,
        "num_turns": sum(1 for t in turns if t["role"] == "assistant"),
    }
    return out


# ---------------------------------------------------------------------------
# 4. Deterministic 5-Axis Source-Domain Industrial MCQ Generator
# ---------------------------------------------------------------------------


def canonicalize_defect_type(raw: str | None) -> tuple[str | None, str | None]:
    """Map raw defect label -> `(family_key, clean_human_label)` or `(None, None)` if unknown."""
    s = re.sub(r"\s+", " ", str(raw or "").strip().lower())
    if s in _UNKNOWN_DEFECT_TOKENS:
        return None, None
    # Humanize common concatenated Real-IAD_Variety labels
    s_spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(raw or "").strip()).lower()
    s_clean = s_spaced.replace("_", " ").replace("-", " ")
    for fam_key, fam_label, kws in _DEFECT_FAMILY_RULES:
        if any(kw in s_clean or kw in s for kw in kws):
            return fam_key, fam_label
    return None, None


def humanize_category(cat: str) -> str:
    s = re.sub(r"[_-]+", " ", str(cat or "").strip())
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def compute_unambiguous_quadrant(boxes: Sequence[Sequence[float]]) -> str | None:
    """Return a single unambiguous 3x3 spatial quadrant for `boxes`, or `None` if multi-box / spanning / borderline."""
    if len(boxes) != 1:
        return None
    x1, y1, x2, y2 = (float(v) for v in boxes[0])
    bw, bh = x2 - x1, y2 - y1
    # Exclude overly large boxes spanning multiple regions
    if bw > 0.45 or bh > 0.45:
        return None
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    # Exclude boxes whose center lies too close to 1/3 or 2/3 quadrant boundaries
    margin = 0.03
    if abs(cx - 1.0 / 3.0) < margin or abs(cx - 2.0 / 3.0) < margin:
        return None
    if abs(cy - 1.0 / 3.0) < margin or abs(cy - 2.0 / 3.0) < margin:
        return None
    row = "top" if cy < 1.0 / 3.0 else ("bottom" if cy > 2.0 / 3.0 else "middle")
    col = "left" if cx < 1.0 / 3.0 else ("right" if cx > 2.0 / 3.0 else "center")
    return "center" if (row == "middle" and col == "center") else f"{row}-{col}"


_LEGACY_DESC_ARTIFACT_RE = re.compile(
    r"\b(?:ground[\s-]*truth\s+mask|gt\s+mask|red\s+bounding\s+box|red\s+box|highlighted\s+in\s+red|binary\s+mask|oracle)\b",
    re.IGNORECASE,
)


def summarize_open_report_for_mcq(text: str | None, max_chars: int = 190) -> str | None:
    """Extract a clean, self-contained 1-2 sentence defect appearance/severity description."""
    if not text or has_cjk(text):
        return None
    if _LEGACY_DESC_ARTIFACT_RE.search(str(text)):
        return None
    cleaned = re.sub(r"\s+", " ", str(text).strip())
    # Strip raw numeric coordinate / bounding-box clauses and any dangling prepositional phrases
    # so MCQ tests genuine visual description without coordinate shortcuts or broken grammar.
    cleaned = re.sub(
        r"\bwith\s+(?:a\s+|the\s+)?(?:normalized\s+)?(?:bounding\s+box|bbox|box|coordinates?)\s*(?:of|at)?\s*(?:\[[^\]]+\])?\s+and\b",
        "with",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r",?\s*(?:within|inside|in|spanning|covering|around|near)\s+(?:the\s+|a\s+)?(?:normalized\s+)?(?:bounding\s+box|bbox|box)\s*(?:of\s*)?(?:\[[^\]]+\])?\s*,?",
        ", ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r",?\s*(?:centered\s+at|located\s+at|positioned\s+at|at)\s+(?:the\s+)?(?:normalized\s+)?(?:coordinates?|bbox|bounding\s+box|box)\s*(?:of\s*)?(?:\[[^\]]+\]|\(\s*\d+\.\d+\s*,\s*\d+\.\d+\s*\))?\s*,?",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r",?\s*(?:with|having)\s+(?:a\s+|the\s+)?(?:normalized\s+)?(?:bounding\s+box|bbox|box|coordinates?)\s*(?:of|at)?\s*(?:\[[^\]]+\])?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s*\[\s*\d+\.\d+(?:\s*,\s*\d+\.\d+){1,3}\s*\]", "", cleaned)
    cleaned = re.sub(r"\s*\(\s*\d+\.\d+\s*,\s*\d+\.\d+\s*\)", "", cleaned)
    # Clean punctuation & conjunction artifacts left after clause removal
    cleaned = re.sub(r",\s*,+", ", ", cleaned)
    cleaned = re.sub(r",\s+and\s+(covering|spanning|affecting|measuring|occupying)\b", r", \1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r",\s*([.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"^\s*[,;:]+\s*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) < 25:
        return None
    # Take up to first two sentences within `max_chars`
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    if not sents:
        return None
    out = sents[0]
    if len(sents) > 1 and len(out) + 1 + len(sents[1]) <= max_chars:
        out = f"{out} {sents[1]}"
    if len(out) > max_chars:
        out = out[: max_chars - 3].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."
    return out if len(out) >= 24 else None


def _token_jaccard(a: str, b: str) -> float:
    sa = set(re.findall(r"[a-z]{3,}", a.lower()))
    sb = set(re.findall(r"[a-z]{3,}", b.lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def _extract_concise_rubric_think(gold_rec: Mapping[str, Any], max_chars: int = 420) -> str | None:
    """Extract verified visual evidence from an authenticated Rubric Gold `<think>...</think>` block."""
    asst = str(gold_rec.get("assistant_target") or "")
    m = _THINK_BLOCK_RE.search(asst)
    if not m:
        return None
    inner = re.sub(r"\s+", " ", m.group(1).strip())
    if len(inner) < 40 or has_cjk(inner):
        return None
    if len(inner) <= max_chars:
        return inner
    # Keep whole sentences up to `max_chars`
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", inner) if s.strip()]
    acc: list[str] = []
    cur_len = 0
    for s in sents:
        if cur_len + len(s) + 1 > max_chars and acc:
            break
        acc.append(s)
        cur_len += len(s) + 1
    out = " ".join(acc).strip()
    return out if len(out) >= 40 else inner[: max_chars - 3].rsplit(" ", 1)[0] + "..."


_ANOM_DET_PROMPTS_NEUTRAL: tuple[str, ...] = (
    "Inspect the query {cat} (Image-2) alongside the normal reference (Image-1). Based strictly on visual comparison, select the single option that accurately states its quality status:\n{opts}",
    "Compare the inspected {cat} (Image-2) against the defect-free reference (Image-1). Which option correctly describes the condition of Image-2?\n{opts}",
    "For automated optical quality control of this {cat} (Image-2 vs Image-1 reference), choose the correct inspection conclusion:\n{opts}",
)

_ANOM_DET_PROMPTS_ADV: tuple[str, ...] = (
    "An upstream check suggested this {cat} (Image-2) might be defective. Verify directly against the reference (Image-1) without assuming the flag is right, and pick the true option:\n{opts}",
    "A quick screen marked this {cat} (Image-2) as passing. Independently check the surface against Image-1 and select the accurate status:\n{opts}",
)

_DEFECT_CLS_PROMPTS: tuple[str, ...] = (
    "Examine the defective region on the query {cat} (Image-2) relative to the clean reference (Image-1). Which defect category best characterizes the visible flaw?\n{opts}",
    "Comparing Image-2 against the reference {cat} in Image-1, identify the manufacturing defect type present on the query part:\n{opts}",
    "For quality-control failure classification of this {cat} (Image-2 vs Image-1), select the option matching the observed anomaly type:\n{opts}",
)

_DEFECT_LOC_PROMPTS: tuple[str, ...] = (
    "Locate the visible manufacturing defect on the query {cat} (Image-2) relative to the clean reference (Image-1). In which 3x3 spatial region of Image-2 does the defect lie?\n{opts}",
    "Comparing the query {cat} (Image-2) with the normal reference (Image-1), choose the image region that contains the defect:\n{opts}",
    "For spatial fault localization on this {cat} (Image-2), pick the single region option where the anomaly is situated:\n{opts}",
)

_DEFECT_DESC_PROMPTS: tuple[str, ...] = (
    "Inspect the query {cat} (Image-2) against the normal reference (Image-1). Which technical description accurately summarizes the defect's visual appearance and severity?\n{opts}",
    "Based on visual evidence in Image-2 compared with Image-1, choose the inspection note that correctly characterizes the anomaly on this {cat}:\n{opts}",
    "Review the surface flaw on the {cat} in Image-2 (reference in Image-1) and select the single accurate appearance/severity assessment:\n{opts}",
)

_OBJ_CLS_PROMPTS: tuple[str, ...] = (
    "Look at the industrial component shown in Image-2 (reference in Image-1). Which component category does this part belong to?\n{opts}",
    "For automated product line identification, select the option that correctly names the industrial object inspected in Image-2:\n{opts}",
    "Identify the manufactured part displayed in this inspection pair (Image-1 reference, Image-2 query) by choosing one option:\n{opts}",
)


def _format_mcq_options(options: Sequence[str], letters: Sequence[str]) -> str:
    return "\n".join(f"{ltr}. {txt}" for ltr, txt in zip(letters, options))


def _place_answer_at_target_slot(
    correct_text: str,
    distractors: Sequence[str],
    target_idx: int,
    rng: random.Random,
) -> tuple[list[str], str]:
    """Place `correct_text` at `target_idx` and shuffle `distractors` into the remaining slots."""
    letters = ("A", "B", "C", "D")[: len(distractors) + 1]
    d_list = list(distractors)
    rng.shuffle(d_list)
    opts = d_list[:target_idx] + [correct_text] + d_list[target_idx:]
    return opts, letters[target_idx]


def _render_mcq_assistant(
    answer_letter: str,
    correct_text: str,
    *,
    rubric_think: str | None,
    use_thinking: bool,
    rng: random.Random,
) -> tuple[str, str]:
    """Render concise Non-Thinking or Rubric-backed Thinking MCQ response."""
    style = rng.randrange(4)
    if style == 0:
        ans = f"The answer is {answer_letter}."
    elif style == 1:
        ans = f"The answer is {answer_letter}. {correct_text}"
    elif style == 2:
        ans = f"{answer_letter}. {correct_text}"
    else:
        ans = answer_letter

    if use_thinking and rubric_think:
        return f"<think>\n{rubric_think}\n</think>\n\n{ans}", "thinking"
    return f"{NON_THINKING_PREFIX}{ans}", "non_thinking"


def build_source_mcq_records(
    pool_records: Sequence[Mapping[str, Any]],
    rubric_gold_by_member: Mapping[str, Mapping[str, Any]],
    *,
    num_total: int = 2500,
    thinking_ratio: float = 0.20,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically build 5-axis source-domain industrial MCQs with balanced A/B/C/D answers."""
    if num_total <= 0 or not pool_records:
        return [], {"total": 0, "by_axis": {}, "letter_counts": {}, "mode_counts": {}}

    rng = random.Random(seed + 7919)

    # Index global clean pools for distractors (strictly from the validated source pool!)
    all_categories = sorted({str(r.get("category") or "").strip() for r in pool_records if str(r.get("category") or "").strip()})
    all_families: list[tuple[str, str]] = [(fk, fl) for fk, fl, _ in _DEFECT_FAMILY_RULES]

    # Build family -> pool of clean descriptions for `defect_desc` distractors
    desc_by_family: dict[str, list[tuple[str, str]]] = defaultdict(list)  # fam -> [(cat, summary)]
    seen_desc_norm: set[str] = set()
    for r in pool_records:
        if not bool(r.get("is_anomaly", False)):
            continue
        fam, _ = canonicalize_defect_type(r.get("defect_type"))
        if fam is None:
            continue
        summ = summarize_open_report_for_mcq(r.get("open_report"))
        if summ is None:
            continue
        norm_s = summ.lower().strip()
        if norm_s in seen_desc_norm:
            continue
        seen_desc_norm.add(norm_s)
        sev = str(r.get("severity") or "").strip().lower()
        if sev in ("minor", "moderate", "severe", "major", "critical") and sev not in norm_s:
            summ_full = f"{summ} (Severity: {sev}.)"
        else:
            summ_full = summ
        desc_by_family[fam].append((str(r.get("category") or ""), summ_full))

    # Prioritize records backed by Rubric Gold (higher verified quality + authentic `<think>`)
    def _priority_sort(items: list[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        gold_part = [r for r in items if str(r.get("image_member") or "") in rubric_gold_by_member]
        other_part = [r for r in items if str(r.get("image_member") or "") not in rubric_gold_by_member]
        rng.shuffle(gold_part)
        rng.shuffle(other_part)
        return gold_part + other_part

    # 5 pure-visual source-domain MCQ axes (no text-lookup shortcut axis)
    weights = {
        "anomaly_det": 0.20,
        "defect_cls": 0.22,
        "defect_loc": 0.20,
        "defect_desc": 0.20,
        "obj_cls": 0.18,
    }
    quotas: dict[str, int] = {k: int(round(num_total * w)) for k, w in weights.items()}
    diff = int(num_total) - sum(quotas.values())
    quotas["defect_cls"] += diff

    out_records: list[dict[str, Any]] = []
    axis_counts: Counter[str] = Counter()
    letter_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    four_way_cursor = 0

    def _want_thinking(idx_in_axis: int, gold_rec: Mapping[str, Any] | None) -> tuple[bool, str | None]:
        if gold_rec is None or thinking_ratio <= 0.0:
            return False, None
        # Deterministic Bresenham-like allocation targeting `thinking_ratio` (default 20%)
        want = math.floor((idx_in_axis + 1) * thinking_ratio) > math.floor(idx_in_axis * thinking_ratio)
        if not want:
            return False, None
        rt = _extract_concise_rubric_think(gold_rec)
        return (rt is not None), rt

    def _img_prefix(rec: Mapping[str, Any]) -> str:
        has_ref = bool(rec.get("ref_member") or rec.get("ref_path")) and (rec.get("has_reference") is not False)
        if has_ref:
            return "Image-1 (Normal Reference): <image>\nImage-2 (Query Sample): <image>\n"
        return "Image-1 (Query Sample): <image>\n"

    # (a) Anomaly discrimination MCQ (balanced normal / defective, incl. adversarial prompts)
    anom_pool = _priority_sort([r for r in pool_records if bool(r.get("is_anomaly", False))])
    norm_pool = _priority_sort([r for r in pool_records if not bool(r.get("is_anomaly", False))])
    n_det = quotas["anomaly_det"]
    n_det_norm = min(len(norm_pool), n_det // 2)
    n_det_anom = min(len(anom_pool), n_det - n_det_norm)
    det_chosen = norm_pool[:n_det_norm] + anom_pool[:n_det_anom]
    rng.shuffle(det_chosen)

    for idx_i, rec in enumerate(det_chosen):
        is_anom = bool(rec.get("is_anomaly", False))
        cat_h = humanize_category(str(rec.get("category") or "part"))
        pos_opt = "Defective — a visible manufacturing anomaly is present on the inspected part."
        neg_opt = "Normal — the inspected part is defect-free and consistent with the reference."
        correct_txt = pos_opt if is_anom else neg_opt
        dist_txt = neg_opt if is_anom else pos_opt
        # Balanced 50/50 A vs B
        target_slot = idx_i % 2
        opts, ans_ltr = _place_answer_at_target_slot(correct_txt, [dist_txt], target_slot, rng)
        tpl = rng.choice(_ANOM_DET_PROMPTS_ADV if (idx_i % 3 == 0) else _ANOM_DET_PROMPTS_NEUTRAL)
        q_txt = _img_prefix(rec) + tpl.format(cat=cat_h, opts=_format_mcq_options(opts, ("A", "B")))

        gold_rec = rubric_gold_by_member.get(str(rec.get("image_member") or ""))
        use_th, rt = _want_thinking(idx_i, gold_rec)
        a_txt, mode_used = _render_mcq_assistant(ans_ltr, correct_txt, rubric_think=rt, use_thinking=use_th, rng=rng)

        out_r = normalize_to_uniflow_schema(
            rec,
            sample_class_override="source_mcq_anomaly_det",
            workflow_override="mcq_anomaly_det",
            reasoning_mode_override=mode_used,
        )
        out_r["id"] = f"{out_r['id']}::mcq_det_{idx_i}"
        out_r["user_prompt"] = q_txt
        out_r["assistant_target"] = a_txt
        out_r["turns"] = [{"role": "user", "content": q_txt}, {"role": "assistant", "content": a_txt}]
        out_r["num_turns"] = 1
        out_r["mcq_axis"] = "anomaly_det"
        out_r["mcq_answer"] = ans_ltr
        out_records.append(out_r)
        axis_counts["anomaly_det"] += 1
        letter_counts[f"2way_{ans_ltr}"] += 1
        mode_counts[mode_used] += 1

    # (b) Defect classification 4-choice MCQ (strictly known defect_type + 3 disjoint families)
    cls_cands = _priority_sort(
        [
            r for r in pool_records
            if bool(r.get("is_anomaly", False)) and canonicalize_defect_type(r.get("defect_type"))[0] is not None
        ]
    )
    for idx_i, rec in enumerate(cls_cands[: quotas["defect_cls"]]):
        fam_key, fam_label = canonicalize_defect_type(rec.get("defect_type"))
        assert fam_key is not None and fam_label is not None
        other_fams = [fl for fk, fl in all_families if fk != fam_key]
        if len(other_fams) < 3:
            continue
        distractors = rng.sample(other_fams, 3)
        target_slot = four_way_cursor % 4
        four_way_cursor += 1
        opts, ans_ltr = _place_answer_at_target_slot(fam_label, distractors, target_slot, rng)
        cat_h = humanize_category(str(rec.get("category") or "part"))
        q_txt = _img_prefix(rec) + rng.choice(_DEFECT_CLS_PROMPTS).format(
            cat=cat_h, opts=_format_mcq_options(opts, ("A", "B", "C", "D"))
        )

        gold_rec = rubric_gold_by_member.get(str(rec.get("image_member") or ""))
        use_th, rt = _want_thinking(idx_i, gold_rec)
        a_txt, mode_used = _render_mcq_assistant(ans_ltr, fam_label, rubric_think=rt, use_thinking=use_th, rng=rng)

        out_r = normalize_to_uniflow_schema(
            rec,
            sample_class_override="source_mcq_defect_cls",
            workflow_override="mcq_defect_cls",
            reasoning_mode_override=mode_used,
        )
        out_r["id"] = f"{out_r['id']}::mcq_cls_{idx_i}"
        out_r["user_prompt"] = q_txt
        out_r["assistant_target"] = a_txt
        out_r["turns"] = [{"role": "user", "content": q_txt}, {"role": "assistant", "content": a_txt}]
        out_r["num_turns"] = 1
        out_r["mcq_axis"] = "defect_cls"
        out_r["mcq_answer"] = ans_ltr
        out_records.append(out_r)
        axis_counts["defect_cls"] += 1
        letter_counts[f"4way_{ans_ltr}"] += 1
        mode_counts[mode_used] += 1

    # (c) Defect spatial 3x3 localization 4-choice MCQ (strictly unambiguous single-quadrant boxes)
    loc_cands: list[tuple[Mapping[str, Any], str]] = []
    for r in _priority_sort([x for x in pool_records if bool(x.get("is_anomaly", False))]):
        q_lbl = compute_unambiguous_quadrant(extract_record_boxes(r))
        if q_lbl is not None:
            loc_cands.append((r, q_lbl))

    for idx_i, (rec, quad) in enumerate(loc_cands[: quotas["defect_loc"]]):
        correct_txt = _QUADRANT_HUMAN[quad]
        other_quads = [_QUADRANT_HUMAN[q] for q in _QUADRANT_NAMES if q != quad]
        distractors = rng.sample(other_quads, 3)
        target_slot = four_way_cursor % 4
        four_way_cursor += 1
        opts, ans_ltr = _place_answer_at_target_slot(correct_txt, distractors, target_slot, rng)
        cat_h = humanize_category(str(rec.get("category") or "part"))
        q_txt = _img_prefix(rec) + rng.choice(_DEFECT_LOC_PROMPTS).format(
            cat=cat_h, opts=_format_mcq_options(opts, ("A", "B", "C", "D"))
        )

        gold_rec = rubric_gold_by_member.get(str(rec.get("image_member") or ""))
        use_th, rt = _want_thinking(idx_i, gold_rec)
        a_txt, mode_used = _render_mcq_assistant(ans_ltr, correct_txt, rubric_think=rt, use_thinking=use_th, rng=rng)

        out_r = normalize_to_uniflow_schema(
            rec,
            sample_class_override="source_mcq_defect_loc",
            workflow_override="mcq_defect_loc",
            reasoning_mode_override=mode_used,
        )
        out_r["id"] = f"{out_r['id']}::mcq_loc_{idx_i}"
        out_r["user_prompt"] = q_txt
        out_r["assistant_target"] = a_txt
        out_r["turns"] = [{"role": "user", "content": q_txt}, {"role": "assistant", "content": a_txt}]
        out_r["num_turns"] = 1
        out_r["mcq_axis"] = "defect_loc"
        out_r["mcq_answer"] = ans_ltr
        out_records.append(out_r)
        axis_counts["defect_loc"] += 1
        letter_counts[f"4way_{ans_ltr}"] += 1
        mode_counts[mode_used] += 1

    # (d) Defect appearance & severity description 4-choice MCQ (disjoint families + low Jaccard overlap)
    desc_cands: list[tuple[Mapping[str, Any], str, str]] = []
    for r in _priority_sort([x for x in pool_records if bool(x.get("is_anomaly", False))]):
        fam_key, _ = canonicalize_defect_type(r.get("defect_type"))
        if fam_key is None:
            continue
        summ = summarize_open_report_for_mcq(r.get("open_report"))
        if summ is None:
            continue
        sev = str(r.get("severity") or "").strip().lower()
        if sev in ("minor", "moderate", "severe", "major", "critical") and sev not in summ.lower():
            summ = f"{summ} (Severity: {sev}.)"
        desc_cands.append((r, fam_key, summ))

    # Index descriptions by (category, family) first so distractors come from the SAME object category
    # whenever possible (eliminating object-name shortcut cues).
    desc_by_cat_family: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for fk, pairs in desc_by_family.items():
        for c_raw, s_txt in pairs:
            desc_by_cat_family[c_raw][fk].append(s_txt)

    non_empty_fams = [fk for fk, items in desc_by_family.items() if items]
    desc_built = 0
    for rec, fam_key, correct_txt in desc_cands:
        if desc_built >= quotas["defect_desc"]:
            break
        rec_cat = str(rec.get("category") or "")
        same_cat_other_fams = [
            fk for fk, items in desc_by_cat_family.get(rec_cat, {}).items() if fk != fam_key and items
        ]
        use_same_cat = len(same_cat_other_fams) >= 3
        if use_same_cat:
            picked_fams = rng.sample(same_cat_other_fams, 3)
        else:
            other_fams = [fk for fk in non_empty_fams if fk != fam_key]
            if len(other_fams) < 3:
                continue
            picked_fams = rng.sample(other_fams, 3)

        def _neutralize_cat(txt: str, c_raw: str) -> str:
            if not c_raw:
                return txt
            ch = humanize_category(c_raw)
            out_t = re.sub(re.escape(ch), "part", txt, flags=re.IGNORECASE)
            if c_raw != ch:
                out_t = re.sub(re.escape(c_raw), "part", out_t, flags=re.IGNORECASE)
            return out_t

        corr_rendered = correct_txt if use_same_cat else _neutralize_cat(correct_txt, rec_cat)
        distractors: list[str] = []
        used_low = {corr_rendered.lower()}
        ok_dist = True
        for dfam in picked_fams:
            chosen_d: str | None = None
            if use_same_cat:
                cand_txts = desc_by_cat_family[rec_cat][dfam]
                for _ in range(10):
                    d_txt = rng.choice(cand_txts)
                    dl = d_txt.lower()
                    if dl in used_low:
                        continue
                    if _token_jaccard(corr_rendered, d_txt) >= 0.45:
                        continue
                    if any(_token_jaccard(prev, d_txt) >= 0.55 for prev in distractors):
                        continue
                    chosen_d = d_txt
                    break
            else:
                cand_pool = desc_by_family[dfam]
                for _ in range(10):
                    d_cat, d_raw = rng.choice(cand_pool)
                    d_txt = _neutralize_cat(d_raw, d_cat)
                    dl = d_txt.lower()
                    if dl in used_low:
                        continue
                    if _token_jaccard(corr_rendered, d_txt) >= 0.45:
                        continue
                    if any(_token_jaccard(prev, d_txt) >= 0.55 for prev in distractors):
                        continue
                    chosen_d = d_txt
                    break
            if chosen_d is None:
                ok_dist = False
                break
            distractors.append(chosen_d)
            used_low.add(chosen_d.lower())
        if not ok_dist or len(distractors) != 3:
            continue

        target_slot = four_way_cursor % 4
        four_way_cursor += 1
        opts, ans_ltr = _place_answer_at_target_slot(corr_rendered, distractors, target_slot, rng)
        cat_h = humanize_category(str(rec.get("category") or "part"))
        q_txt = _img_prefix(rec) + rng.choice(_DEFECT_DESC_PROMPTS).format(
            cat=cat_h, opts=_format_mcq_options(opts, ("A", "B", "C", "D"))
        )

        gold_rec = rubric_gold_by_member.get(str(rec.get("image_member") or ""))
        use_th, rt = _want_thinking(desc_built, gold_rec)
        a_txt, mode_used = _render_mcq_assistant(ans_ltr, corr_rendered, rubric_think=rt, use_thinking=use_th, rng=rng)

        out_r = normalize_to_uniflow_schema(
            rec,
            sample_class_override="source_mcq_defect_desc",
            workflow_override="mcq_defect_desc",
            reasoning_mode_override=mode_used,
        )
        out_r["id"] = f"{out_r['id']}::mcq_desc_{desc_built}"
        out_r["user_prompt"] = q_txt
        out_r["assistant_target"] = a_txt
        out_r["turns"] = [{"role": "user", "content": q_txt}, {"role": "assistant", "content": a_txt}]
        out_r["num_turns"] = 1
        out_r["mcq_axis"] = "defect_desc"
        out_r["mcq_answer"] = ans_ltr
        out_records.append(out_r)
        axis_counts["defect_desc"] += 1
        letter_counts[f"4way_{ans_ltr}"] += 1
        mode_counts[mode_used] += 1
        desc_built += 1

    # (e) Object category recognition 4-choice MCQ
    if len(all_categories) >= 4:
        obj_cands = _priority_sort([r for r in pool_records if str(r.get("category") or "").strip()])
        cat_human_map = {c: humanize_category(c) for c in all_categories}
        for idx_i, rec in enumerate(obj_cands[: quotas["obj_cls"]]):
            true_cat = str(rec.get("category") or "").strip()
            true_h = cat_human_map[true_cat]
            true_tokens = set(true_h.lower().split())
            # Prefer distractors without shared base noun (avoid `switch` vs `micro switch`)
            strict_others = [
                cat_human_map[c]
                for c in all_categories
                if c != true_cat and cat_human_map[c].lower() != true_h.lower() and not (set(cat_human_map[c].lower().split()) & true_tokens)
            ]
            fallback_others = [
                cat_human_map[c]
                for c in all_categories
                if c != true_cat and cat_human_map[c].lower() != true_h.lower()
            ]
            cand_others = strict_others if len(strict_others) >= 3 else fallback_others
            if len(cand_others) < 3:
                continue
            distractors = rng.sample(cand_others, 3)
            target_slot = four_way_cursor % 4
            four_way_cursor += 1
            opts, ans_ltr = _place_answer_at_target_slot(true_h, distractors, target_slot, rng)
            q_txt = _img_prefix(rec) + rng.choice(_OBJ_CLS_PROMPTS).format(
                opts=_format_mcq_options(opts, ("A", "B", "C", "D"))
            )

            gold_rec = rubric_gold_by_member.get(str(rec.get("image_member") or ""))
            use_th, rt = _want_thinking(idx_i, gold_rec)
            a_txt, mode_used = _render_mcq_assistant(ans_ltr, true_h, rubric_think=rt, use_thinking=use_th, rng=rng)

            out_r = normalize_to_uniflow_schema(
                rec,
                sample_class_override="source_mcq_obj_cls",
                workflow_override="mcq_obj_cls",
                reasoning_mode_override=mode_used,
            )
            out_r["id"] = f"{out_r['id']}::mcq_obj_{idx_i}"
            out_r["user_prompt"] = q_txt
            out_r["assistant_target"] = a_txt
            out_r["turns"] = [{"role": "user", "content": q_txt}, {"role": "assistant", "content": a_txt}]
            out_r["num_turns"] = 1
            out_r["mcq_axis"] = "obj_cls"
            out_r["mcq_answer"] = ans_ltr
            out_records.append(out_r)
            axis_counts["obj_cls"] += 1
            letter_counts[f"4way_{ans_ltr}"] += 1
            mode_counts[mode_used] += 1

    mcq_stats = {
        "total": len(out_records),
        "by_axis": dict(axis_counts),
        "letter_counts": dict(sorted(letter_counts.items())),
        "mode_counts": dict(mode_counts),
    }
    return out_records, mcq_stats


# ---------------------------------------------------------------------------
# 5. Stratified Selection of Clean Non-Thinking Single-Turn Records
# ---------------------------------------------------------------------------


def select_stratified_nt_single(
    records: Sequence[Mapping[str, Any]],
    *,
    max_nt_single: int = 11000,
    seed: int = 42,
) -> list[Mapping[str, Any]]:
    """Stratified selection of clean `non_thinking` records preserving 100% of multi-box & adversarial normals."""
    if max_nt_single <= 0 or len(records) <= max_nt_single:
        return list(records)

    rng = random.Random(seed + 101)
    must_keep: list[Mapping[str, Any]] = []
    rest_by_stratum: dict[tuple[str, bool, str], list[Mapping[str, Any]]] = defaultdict(list)

    for r in records:
        is_anom = bool(r.get("is_anomaly", False))
        boxes = extract_record_boxes(r)
        is_multi = is_anom and len(boxes) > 1
        is_adv_norm = (not is_anom) and bool(r.get("is_adversarial_normal") or r.get("is_adversarial_prompt"))
        if is_multi or is_adv_norm:
            must_keep.append(r)
        else:
            key = (str(r.get("source") or ""), is_anom, str(r.get("category") or ""))
            rest_by_stratum[key].append(r)

    if len(must_keep) >= max_nt_single:
        # Preserve ALL multi-box first, then stratified adversarial normals up to budget
        multi_only = [r for r in must_keep if bool(r.get("is_anomaly", False))]
        adv_only = [r for r in must_keep if not bool(r.get("is_anomaly", False))]
        rng.shuffle(adv_only)
        return (multi_only + adv_only)[:max_nt_single]

    remaining_budget = max_nt_single - len(must_keep)
    total_rest = sum(len(v) for v in rest_by_stratum.values())
    if total_rest <= remaining_budget:
        all_rest = [r for v in rest_by_stratum.values() for r in v]
        return must_keep + all_rest

    # Proportional stratified allocation across (source, is_anomaly, category)
    selected_rest: list[Mapping[str, Any]] = []
    leftovers: list[Mapping[str, Any]] = []
    for key in sorted(rest_by_stratum.keys()):
        bucket = list(rest_by_stratum[key])
        rng.shuffle(bucket)
        take = max(1, int(math.floor(remaining_budget * (len(bucket) / float(total_rest)))))
        take = min(take, len(bucket))
        selected_rest.extend(bucket[:take])
        leftovers.extend(bucket[take:])

    if len(selected_rest) > remaining_budget:
        rng.shuffle(selected_rest)
        selected_rest = selected_rest[:remaining_budget]
    elif len(selected_rest) < remaining_budget and leftovers:
        rng.shuffle(leftovers)
        selected_rest.extend(leftovers[: remaining_budget - len(selected_rest)])

    return must_keep + selected_rest


# ---------------------------------------------------------------------------
# 6. End-to-End Dataset Mixer & Audit Report Builder
# ---------------------------------------------------------------------------


def build_uniflow_sft_mix(
    *,
    rubric_gold_path: Path,
    dual_30k_path: Path,
    rubric_audit_path: Path | None = None,
    out_jsonl: Path | None = None,
    stats_out: Path | None = None,
    nt_multiturn_ratio: float = 0.40,
    num_source_mcq: int = 2500,
    mcq_thinking_ratio: float = 0.20,
    max_nt_single: int = 11000,
    seed: int = 42,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run the full zero-leakage UniFlow SFT mix pipeline and return comprehensive stats."""
    t0 = time.time()
    rng = random.Random(int(seed))
    drop_reasons: Counter[str] = Counter()

    # 1. Read raw JSONLs and build `id -> image_member` lookup before applying global audit purge
    raw_gold: list[dict[str, Any]] = []
    if rubric_gold_path.is_file():
        for line in rubric_gold_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("status") not in (None, "ok"):
                drop_reasons["gold_status_not_ok"] += 1
                continue
            assert_zero_leakage_record(rec, context="rubric_gold")
            raw_gold.append(rec)

    raw_dual: list[dict[str, Any]] = []
    if dual_30k_path.is_file():
        for line in dual_30k_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("status") not in (None, "ok"):
                drop_reasons["dual30k_status_not_ok"] += 1
                continue
            assert_zero_leakage_record(rec, context="dual_30k")
            raw_dual.append(rec)

    id_to_member: dict[str, str] = {}
    dual_meta_by_id: dict[str, dict[str, Any]] = {}
    dual_meta_by_member: dict[str, dict[str, Any]] = {}
    for rec in raw_dual:
        rid = str(rec.get("id") or "")
        im = str(rec.get("image_member") or "")
        if rid and im:
            id_to_member[rid] = im
        if rid and rid not in dual_meta_by_id:
            dual_meta_by_id[rid] = rec
        if im and im not in dual_meta_by_member:
            dual_meta_by_member[im] = rec
    for rec in raw_gold:
        rid = str(rec.get("id") or "")
        im = str(rec.get("image_member") or "")
        if rid and im:
            id_to_member[rid] = im

    # 2. Load global `image_quality` bad-image blocklist from audit JSONL
    bad_members, bad_ids, n_audit_rows = load_bad_image_members_from_audit(rubric_audit_path, id_to_member)

    def _is_bad_image(rec: Mapping[str, Any]) -> bool:
        rid = str(rec.get("id") or "")
        im = str(rec.get("image_member") or "")
        return (rid in bad_ids) or (im in bad_members)

    # 3. Filter & normalize Rubric Gold (all accepted thinking single-turn + native multi-turn)
    gold_clean: list[dict[str, Any]] = []
    gold_mt_records: list[dict[str, Any]] = []
    rubric_gold_by_member: dict[str, dict[str, Any]] = {}

    for rec in raw_gold:
        if _is_bad_image(rec):
            drop_reasons["gold_bad_image_quality"] += 1
            continue
        if record_has_cjk(rec):
            drop_reasons["gold_cjk_text"] += 1
            continue
        if record_has_unclosed_think(rec):
            drop_reasons["gold_unclosed_think"] += 1
            continue
        is_anom = bool(rec.get("is_anomaly", False))
        ok_b, _ = validate_gt_boxes(extract_record_boxes(rec), is_anomaly=is_anom)
        if not ok_b:
            drop_reasons["gold_invalid_boxes"] += 1
            continue

        src_fb = (
            dual_meta_by_id.get(str(rec.get("id") or ""))
            or dual_meta_by_member.get(str(rec.get("image_member") or ""))
        )
        norm_rec = normalize_to_uniflow_schema(rec, source_meta_fallback=src_fb)
        gold_clean.append(norm_rec)
        im = str(norm_rec.get("image_member") or "")
        if im and im not in rubric_gold_by_member:
            rubric_gold_by_member[im] = norm_rec
        if norm_rec["sample_class"] == "native_multiturn" or norm_rec["num_turns"] >= 2:
            gold_mt_records.append(norm_rec)

    # 4. Generate Non-Thinking multi-turn views from Rubric `native_multiturn` (stratified by workflow)
    nt_mt_views: list[dict[str, Any]] = []
    ratio_mt = max(0.0, min(1.0, float(nt_multiturn_ratio)))
    if ratio_mt > 0.0 and gold_mt_records:
        by_wf: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in gold_mt_records:
            by_wf[str(r.get("workflow") or "native_multiturn")].append(r)
        for wf in sorted(by_wf.keys()):
            bucket = list(by_wf[wf])
            rng.shuffle(bucket)
            n_take = int(round(len(bucket) * ratio_mt))
            if n_take == 0 and len(bucket) > 0 and ratio_mt > 0.0:
                n_take = 1
            for r in bucket[:n_take]:
                nt_mt_views.append(make_non_thinking_multiturn_view(r))

    # 5. Filter `dual_30k`: STRICTLY keep ONLY `reasoning_mode == "non_thinking"` (ZERO legacy thinking!)
    dual_nt_clean: list[dict[str, Any]] = []
    for rec in raw_dual:
        rmode = str(rec.get("reasoning_mode") or "").strip().lower()
        if rmode != "non_thinking":
            drop_reasons["dual30k_legacy_thinking_excluded"] += 1
            continue
        if _is_bad_image(rec):
            drop_reasons["dual30k_bad_image_quality"] += 1
            continue
        if record_has_cjk(rec):
            drop_reasons["dual30k_cjk_text"] += 1
            continue
        if record_has_unclosed_think(rec):
            drop_reasons["dual30k_unclosed_think"] += 1
            continue
        is_anom = bool(rec.get("is_anomaly", (rec.get("geometry") or {}).get("has_defect", False)))
        ok_b, _ = validate_gt_boxes(extract_record_boxes(rec), is_anomaly=is_anom)
        if not ok_b:
            drop_reasons["dual30k_invalid_boxes"] += 1
            continue
        dual_nt_clean.append(rec)

    selected_nt_raw = select_stratified_nt_single(dual_nt_clean, max_nt_single=int(max_nt_single), seed=int(seed))
    nt_single_records: list[dict[str, Any]] = []
    for rec in selected_nt_raw:
        is_anom = bool(rec.get("is_anomaly", False))
        is_adv = bool(rec.get("is_adversarial_normal") or rec.get("is_adversarial_prompt"))
        s_cls = "nt_single_adv_normal" if (not is_anom and is_adv) else "nt_single_struct"
        wf = "nt_adv_normal" if (not is_anom and is_adv) else "nt_single_struct"
        nt_single_records.append(
            normalize_to_uniflow_schema(
                rec,
                sample_class_override=s_cls,
                workflow_override=wf,
                reasoning_mode_override="non_thinking",
            )
        )

    # 6. Build deterministic 5-axis source-domain industrial MCQ records (from clean dual_nt_clean rich metadata)
    mcq_records, mcq_stats = build_source_mcq_records(
        dual_nt_clean,
        rubric_gold_by_member,
        num_total=int(num_source_mcq),
        thinking_ratio=float(mcq_thinking_ratio),
        seed=int(seed),
    )

    # 7. Assemble final mix, verify zero-CJK / zero-leakage / unique IDs, and deterministically shuffle
    all_records: list[dict[str, Any]] = gold_clean + nt_mt_views + nt_single_records + mcq_records
    seen_ids: set[str] = set()
    final_records: list[dict[str, Any]] = []
    cjk_final_violations = 0
    zero_leakage_verified = True

    for i, rec in enumerate(all_records):
        assert_zero_leakage_record(rec, context="final_verify")
        if record_has_cjk(rec):
            cjk_final_violations += 1
            drop_reasons["final_cjk_rejected"] += 1
            continue
        rid = str(rec.get("id") or f"rec_{i}")
        if rid in seen_ids:
            rid = f"{rid}__dup{i}"
            rec["id"] = rid
        seen_ids.add(rid)
        final_records.append(rec)

    rng.shuffle(final_records)

    # 8. Detailed audit statistics
    by_bucket: Counter[str] = Counter()
    by_sample_class: Counter[str] = Counter()
    by_mode: Counter[str] = Counter()
    by_workflow: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    anom_count = 0
    norm_count = 0
    multibox_count = 0
    multiturn_count = 0
    img_token_turns = 0

    for r in final_records:
        sc = str(r.get("sample_class", ""))
        rm = str(r.get("reasoning_mode", ""))
        wf = str(r.get("workflow", ""))
        src = str(r.get("source", ""))
        by_sample_class[sc] += 1
        by_mode[rm] += 1
        by_workflow[wf] += 1
        by_source[src] += 1

        if sc.startswith("source_mcq_"):
            by_bucket["industrial_mcq"] += 1
        elif r.get("num_turns", 1) >= 2:
            by_bucket["native_multiturn"] += 1
        else:
            by_bucket["single_turn_structured"] += 1

        if r.get("is_anomaly"):
            anom_count += 1
            if len(r.get("gt_boxes_norm") or []) > 1:
                multibox_count += 1
        else:
            norm_count += 1

        if r.get("num_turns", 1) >= 2:
            multiturn_count += 1
            for t in r.get("turns") or []:
                if str(t.get("role", "")).lower() == "assistant":
                    txt = str(t.get("content", ""))
                    if "<img>" in txt:
                        img_token_turns += 1
                    for act in _ACTION_BRACKET_RE.findall(txt):
                        action_counts[act.upper()] += 1
                    for act_x in _ACTION_XML_RE.findall(txt):
                        action_counts[act_x.upper()] += 1

    total_n = max(1, len(final_records))
    stats: dict[str, Any] = {
        "total_records": len(final_records),
        "elapsed_s": round(time.time() - t0, 2),
        "dry_run": bool(dry_run),
        "inputs": {
            "rubric_gold_path": str(rubric_gold_path),
            "rubric_gold_raw": len(raw_gold),
            "rubric_gold_kept": len(gold_clean),
            "rubric_audit_path": str(rubric_audit_path) if rubric_audit_path else None,
            "rubric_audit_rows": n_audit_rows,
            "bad_image_members_blocked": len(bad_members),
            "bad_sample_ids_blocked": len(bad_ids),
            "dual_30k_path": str(dual_30k_path),
            "dual_30k_raw": len(raw_dual),
            "dual_30k_nt_clean_pool": len(dual_nt_clean),
            "nt_single_selected": len(nt_single_records),
            "nt_multiturn_views_generated": len(nt_mt_views),
            "mcq_generated": len(mcq_records),
        },
        "ratios": {
            "thinking_pct": round(100.0 * by_mode["thinking"] / total_n, 2),
            "non_thinking_pct": round(100.0 * by_mode["non_thinking"] / total_n, 2),
            "single_turn_structured_pct": round(100.0 * by_bucket["single_turn_structured"] / total_n, 2),
            "native_multiturn_pct": round(100.0 * by_bucket["native_multiturn"] / total_n, 2),
            "industrial_mcq_pct": round(100.0 * by_bucket["industrial_mcq"] / total_n, 2),
            "anomaly_pct": round(100.0 * anom_count / total_n, 2),
            "normal_pct": round(100.0 * norm_count / total_n, 2),
            "multibox_among_anom_pct": round(100.0 * multibox_count / max(1, anom_count), 2),
        },
        "by_bucket": dict(by_bucket),
        "by_sample_class": dict(by_sample_class),
        "by_mode": dict(by_mode),
        "by_workflow": dict(by_workflow),
        "by_source": dict(by_source),
        "anomaly_count": anom_count,
        "normal_count": norm_count,
        "multibox_count": multibox_count,
        "multiturn_count": multiturn_count,
        "multiturn_img_trigger_turns": img_token_turns,
        "multiturn_action_counts": dict(action_counts),
        "mcq_stats": mcq_stats,
        "drop_reasons": dict(drop_reasons),
        "quality_checks": {
            "cjk_violations": cjk_final_violations,
            "zero_leakage_verified": zero_leakage_verified,
            "legacy_30k_thinking_included": 0,
        },
    }

    # 9. Atomic writes (unless `--dry-run`)
    if not dry_run and out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_jsonl.with_name(f".{out_jsonl.name}.tmp.{os.getpid()}")
        with tmp_out.open("w", encoding="utf-8") as fh:
            for rec in final_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp_out, out_jsonl)

        s_path = stats_out or out_jsonl.with_suffix(".stats.json")
        s_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_s = s_path.with_name(f".{s_path.name}.tmp.{os.getpid()}")
        tmp_s.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_s, s_path)

    return stats


# ---------------------------------------------------------------------------
# 7. CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rubric-gold", type=Path, default=DEFAULT_RUBRIC_GOLD, help="Accepted Rubric-as-Judge gold JSONL")
    p.add_argument("--rubric-audit", type=Path, default=None, help="Audit JSONL for bad image_quality purge (defaults to <rubric-gold>.audit.jsonl if present)")
    p.add_argument("--dual-30k", type=Path, default=DEFAULT_DUAL_30K, help="Dual-mode 30K JSONL (ONLY non_thinking rows are read)")
    p.add_argument("--out", type=Path, default=None, help="Output unified SFT JSONL path")
    p.add_argument("--stats-out", type=Path, default=None, help="Optional stats JSON output path (default: <out>.stats.json)")
    p.add_argument("--nt-multiturn-ratio", type=float, default=0.40, help="Fraction of native_multiturn records duplicated as Non-Thinking multi-turn views")
    p.add_argument("--num-source-mcq", type=int, default=1800, help="Number of deterministic 5-axis pure-visual source-domain industrial MCQ samples")
    p.add_argument("--mcq-thinking-ratio", type=float, default=0.35, help="Max fraction of MCQ samples using authenticated Rubric thinking (default 0.35)")
    p.add_argument("--max-nt-single", type=int, default=11000, help="Stratified cap on single-turn non_thinking rows from dual_30k")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", help="Compute mix & print stats without writing files")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.dry_run and args.out is None:
        raise SystemExit("ERROR: --out is required unless --dry-run is specified.")

    audit_path = args.rubric_audit
    if audit_path is None:
        auto_aud = args.rubric_gold.with_suffix(".audit.jsonl")
        if auto_aud.is_file():
            audit_path = auto_aud

    stats = build_uniflow_sft_mix(
        rubric_gold_path=args.rubric_gold,
        dual_30k_path=args.dual_30k,
        rubric_audit_path=audit_path,
        out_jsonl=args.out,
        stats_out=args.stats_out,
        nt_multiturn_ratio=args.nt_multiturn_ratio,
        num_source_mcq=args.num_source_mcq,
        mcq_thinking_ratio=args.mcq_thinking_ratio,
        max_nt_single=args.max_nt_single,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
