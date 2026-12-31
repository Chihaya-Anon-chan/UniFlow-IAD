#!/usr/bin/env python3
"""UniFlow-IAD v3 Leak-Free Multi-View SFT & RLVR Dataset Engine (`tools/build_uniflow_v3_dataset.py`).

Builds the unified `UniFlow-IAD v3` dataset STRICTLY from `v3_source_train` (`Real-IAD` +
`Real-IAD_Variety` minus the 6 unseen `v3_source_dev` product families), fixing all 4 v2
data root causes in one clean, deterministic, zero-leakage pipeline:

  (a) Fine-Grained Semantic Minimal-Pair MCQs (fixes Defect Classification -6.1pp & Description -3.9pp):
      - Preserves fine-grained defect labels & visual descriptions (NEVER collapses into 13 coarse
        families and NEVER rejects lexically overlapping hard distractors).
      - Builds within-category & within-family hard distractors and single-attribute minimal-pair
        visual description contrasts with strictly balanced A/B/C/D answer slots and explicit
        `mcq_options` / `mcq_answer` metadata.
  (b) Reference-Conditioned Relational / Logical Grounding & MCQ Episodes (fixes MVTec-LOCO):
      - Paired `[R (2-4 normal refs), Query]` episodes covering all 4 logical violation types
        (`missing_component`, `extra_duplicate`, `swapped_component`, `misplaced_component`)
        with exact GT boxes PLUS `renderer_matched_sham` normal controls rendered with the exact
        same compositing pipeline (`Verdict: normal`, `BBox: none`).
  (c) Turn-Independent 4-Way Counterfactual Interaction Dialogues (fixes WF-D 0/156 & WF-B recall):
      - Removes the Turn-2-only `<img>` restriction by generating ALL 4 action views:
          1. Turn-1 Inspection-Only (`NONE`, 0 `<img>`)
          2. Turn-1 Direct Authorized Edit (`REPAIR` on defective / `INJECT` on normal + native `<img>`)
          3. Turn-2 Follow-Up Authorized Edit (incl. subtle-defect recheck -> `REPAIR`/`INJECT` + `<img>`)
          4. Turn-2 Adversarial False-Premise Follow-Up (`NONE`, hold ground cleanly, 0 `<img>`)
  (d) Calibrated Normal/Defective & Multi-Box Balance:
      - Caps true normal adversarial refusal traps at ~12-15% (instead of v2's 30-40%+) while
        up-weighting subtle micro-defects (`area_pct < 1.0%`) and multi-box (`len(boxes) > 1`).
  (e) Native Closed-Loop Metadata & Decision-Span Tagging:
      - Emits `sample_kind`, `decision_spans`, `ref_image_paths`, `blind_repair_path`,
        `source_split="v3_source_train"`, `expected_action`, `trigger_turn`, `mcq_options`,
        `mcq_answer`, `open_report`, `defect_type`, `severity`, `gt_boxes_norm`, `parent_id`,
        100% compatible with Stage-1 (`train_uniflow_ddp.py`) and Stage-2 (`train_v4_recovery.py`).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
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

from iadu.data.v3_source_split import (  # noqa: E402
    DEFAULT_REALIAD_ROOT,
    DEFAULT_RELATIONAL_SYNTH_DIR,
    DEFAULT_VARIETY_ROOT,
    LOGICAL_ANOMALY_TYPES,
    RELATIONAL_SHAM_TYPE,
    SourceNormalPool,
    V3_SOURCE_DEV_CATEGORIES,
    assert_no_source_dev_leakage,
    assert_source_only_record,
    compute_seam_shortcut_auroc,
    is_v3_source_dev_category,
    synthesize_relational_episode,
)
from iadu.eval.open_bench import has_unclosed_think, strip_think_tags  # noqa: E402
from tools.build_uniflow_sft_mix import (  # noqa: E402
    DEFAULT_DUAL_30K,
    DEFAULT_RUBRIC_AUDIT,
    DEFAULT_RUBRIC_GOLD,
    NON_THINKING_PREFIX,
    compute_unambiguous_quadrant,
    extract_record_boxes,
    has_cjk,
    humanize_category,
    load_bad_image_members_from_audit,
    normalize_to_uniflow_schema,
    record_has_cjk,
    record_has_unclosed_think,
    strip_think_to_non_thinking_prefix,
    summarize_open_report_for_mcq,
    validate_gt_boxes,
    _QUADRANT_HUMAN,
    _QUADRANT_NAMES,
    _extract_concise_rubric_think,
)
from tools.synth_privileged_deep_groundiad import (  # noqa: E402
    SENSENOVA_NATIVE_IMG_TOKEN,
    parse_action_tags,
)


# ---------------------------------------------------------------------------
# Constants, Regexes & Canonical Decision Span Extraction
# ---------------------------------------------------------------------------

DEFAULT_V2_CLEAN_MIX = Path("work/counterfactual_iad/uniflow_sft_mix_v3_clean.jsonl")

_UNKNOWN_DEFECT_LABELS: frozenset[str] = frozenset(
    {"", "none", "null", "n/a", "na", "unknown", "normal", "ok", "good", "defect", "anomaly", "other"}
)

_DECISION_LINE_RE = re.compile(
    r"(?im)^[ \t]*(?:[-*]\s*)?(?:\*\*)?"
    r"(Verdict|Answer|BBox|Action)"
    r"(?:\*\*)?[ \t]*[:\-][ \t]*([^\n\r]*)"
)
_ACTION_TRIGGER_SPAN_RE = re.compile(
    r"(\[\s*ACTION\s*:\s*(?:REPAIR|INJECT)\s*\|[^\n\r]*\](?:\s*<img>)?)",
    re.IGNORECASE,
)

# Minimal-pair single-property visual mutation rules for hard `defect_desc` distractors.
# Each entry: (property_axis, pattern, list_of_mutually_exclusive_replacements)
_MINIMAL_PAIR_MUTATIONS: tuple[tuple[str, re.Pattern[str], tuple[str, ...]], ...] = (
    (
        "color_polarity",
        re.compile(r"\b(dark|black|brownish|charred|shadowed)\b", re.IGNORECASE),
        ("bright white", "pale silvery", "translucent light"),
    ),
    (
        "color_polarity",
        re.compile(r"\b(white|pale|bright|light-colored|silvery)\b", re.IGNORECASE),
        ("dark black", "deep brown", "charred dark"),
    ),
    (
        "morphology",
        re.compile(r"\b(linear\s+scratch|surface\s+scratch|scratch(?:es)?|scrape|gouge)\b", re.IGNORECASE),
        ("circular recessed pit", "broad discolored oil stain", "chipped missing corner"),
    ),
    (
        "morphology",
        re.compile(r"\b(pit\s*/\s*dent|shallow\s+dent|pit|dent|dimple|depression|crater)\b", re.IGNORECASE),
        ("fine linear scratch", "dark surface stain", "protruding foreign debris"),
    ),
    (
        "morphology",
        re.compile(r"\b(oil\s+stain|stain\s*/\s*discoloration|stain|discoloration|smudge)\b", re.IGNORECASE),
        ("deep linear fracture", "missing structural chip", "bent metallic protrusion"),
    ),
    (
        "morphology",
        re.compile(r"\b(crack|fracture|split|fissure|breakage)\b", re.IGNORECASE),
        ("superficial waxy smudge", "rounded raised burr", "mild surface abrasion"),
    ),
    (
        "morphology",
        re.compile(r"\b(missing\s+part|edge\s+chip|chipped|missing\s+material|material\s+loss)\b", re.IGNORECASE),
        ("adhered foreign fiber", "shallow surface scuff", "diffuse oily discoloration"),
    ),
    (
        "morphology",
        re.compile(r"\b(abrasion|scuff|wear\s+mark|peeling)\b", re.IGNORECASE),
        ("punctured pinhole void", "bent deformed tab", "dark burned scorch spot"),
    ),
    (
        "morphology",
        re.compile(r"\b(deformation|deformed|bent|warped|twisted)\b", re.IGNORECASE),
        ("flat surface oil stain", "pinpoint surface pit", "foreign dust contamination"),
    ),
    (
        "morphology",
        re.compile(r"\b(contamination|contaminant|foreign\s+object|debris|residue|fiber)\b", re.IGNORECASE),
        ("deep structural crack", "recessed impact dent", "chipped edge breakage"),
    ),
    (
        "extent_severity",
        re.compile(r"\b(minor|small|tiny|pinpoint|subtle|localized)\b", re.IGNORECASE),
        ("extensive large-area", "widespread severe"),
    ),
    (
        "extent_severity",
        re.compile(r"\b(severe|large|extensive|widespread|major|prominent)\b", re.IGNORECASE),
        ("microscopic pinpoint", "barely perceptible minor"),
    ),
)

_SYNTHETIC_INJECT_SPECS: tuple[tuple[str, str], ...] = (
    ("linear surface scratch", "localized fine linear surface scratch"),
    ("dark oil stain", "localized dark glossy oil stain"),
    ("shallow impact dent", "small recessed circular dent"),
    ("foreign debris contamination", "small adhered dark contaminant speck"),
    ("edge abrasion scuff", "localized matte abrasion scuff mark"),
    ("micro hairline crack", "narrow dark hairline surface crack"),
)


def extract_decision_spans(turns: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Extract canonical decision spans (`Verdict:`, `Answer:`, `BBox:`, `Action:`, `[ACTION:...]<img>`).

    Returns exact `(turn_idx, label, start, end, text)` spans relative to each assistant turn's
    content (ignoring anything inside `<think>...</think>`) for decision-token loss weighting.
    """
    spans: list[dict[str, Any]] = []
    for t_idx, turn in enumerate(turns):
        if str(turn.get("role", "")).strip().lower() != "assistant":
            continue
        content = str(turn.get("content") or "")
        # Locate end of closing `</think>` so we never tag reasoning drafts as decision spans
        think_end = 0
        close_idx = content.lower().rfind("</think>")
        if close_idx >= 0:
            think_end = close_idx + len("</think>")
        tail = content[think_end:]
        for m in _DECISION_LINE_RE.finditer(tail):
            spans.append(
                {
                    "turn_idx": t_idx,
                    "label": m.group(1).capitalize(),
                    "start": think_end + m.start(),
                    "end": think_end + m.end(),
                    "text": m.group(0).strip(),
                }
            )
        for m in _ACTION_TRIGGER_SPAN_RE.finditer(tail):
            spans.append(
                {
                    "turn_idx": t_idx,
                    "label": "ActionTrigger",
                    "start": think_end + m.start(),
                    "end": think_end + m.end(),
                    "text": m.group(0).strip(),
                }
            )
    return spans


def normalize_fine_grained_defect_label(raw: str | None) -> str | None:
    """Clean & humanize a fine-grained defect label WITHOUT collapsing distinct subtypes into coarse families.

    Examples:
      - `OilStain` -> `oil stain`
      - `GelatinousContaminant` -> `gelatinous contaminant`
      - `bent terminal pin` -> `bent terminal pin`
      - `missing tactile switch actuator` -> `missing tactile switch actuator`
      - `BurnMark` -> `burn mark`
      - `none` / `defect` / `unknown` -> `None`
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or has_cjk(s):
        return None
    # Split CamelCase while keeping acronyms readable
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    s = s.replace("_", " ")
    s = re.sub(r"\s*/\s*", " / ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    if s in _UNKNOWN_DEFECT_LABELS or len(s) < 3:
        return None
    return s


def _defect_label_key(label: str) -> str:
    """Canonical dedup key so trivial formatting variants (`scratch` vs `Scratch`) never collide as distractors."""
    return re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()


def _format_boxes_str(boxes: Sequence[Sequence[float]]) -> str:
    if not boxes:
        return "none"
    return "; ".join(f"[{b[0]:.4f}, {b[1]:.4f}, {b[2]:.4f}, {b[3]:.4f}]" for b in boxes)


def _record_area_pct(rec: Mapping[str, Any]) -> float:
    geom = rec.get("geometry") or {}
    if isinstance(geom, Mapping) and geom.get("area_pct") is not None:
        try:
            return float(geom["area_pct"])
        except (TypeError, ValueError):
            pass
    boxes = extract_record_boxes(rec)
    if not boxes:
        return 0.0
    return 100.0 * sum(max(0.0, (b[2] - b[0]) * (b[3] - b[1])) for b in boxes)


def _resolve_blind_repair_path(rec: Mapping[str, Any], blind_repair_dir: Path | None) -> str | None:
    if rec.get("blind_repair_path"):
        return str(rec["blind_repair_path"])
    if blind_repair_dir is None or not blind_repair_dir.is_dir():
        return None
    pid = str(rec.get("parent_id") or rec.get("id") or "")
    if not pid:
        return None
    h = hashlib.sha1(pid.encode("utf-8")).hexdigest()[:16]
    for cand in (blind_repair_dir / f"{h}.png", blind_repair_dir / f"{h}.jpg"):
        if cand.is_file():
            return str(cand)
    return None


def _attach_v3_metadata(
    rec: dict[str, Any],
    *,
    sample_kind: str,
    source_split: str = "v3_source_train",
    expected_action: str = "NONE",
    trigger_turn: int | None = None,
    mcq_options: dict[str, str] | None = None,
    mcq_answer: str | None = None,
    mcq_axis: str | None = None,
    ref_image_paths: Sequence[str] | None = None,
    blind_repair_dir: Path | None = None,
) -> dict[str, Any]:
    """Attach canonical UniFlow-IAD v3 fields while maintaining 100% v2/DAPO/DDP compatibility."""
    out = dict(rec)
    out["source_split"] = source_split
    out["sample_kind"] = sample_kind
    sk_l = str(sample_kind).lower()
    if sk_l in ("mcq_fine_grained", "relational_mcq") or sk_l.endswith("_mcq"):
        out["task_type"] = "source_mcq"
    elif sk_l.startswith("interact_"):
        out["task_type"] = "interact_action"
    elif sk_l.startswith("relational_"):
        out["task_type"] = "relational_logic"
    else:
        out["task_type"] = "open_report"
    out["expected_action"] = expected_action
    out["trigger_turn"] = trigger_turn
    out["decision_spans"] = extract_decision_spans(out.get("turns") or [])

    if ref_image_paths is not None:
        rp_list = [str(p) for p in ref_image_paths if p]
    elif isinstance(out.get("ref_image_paths"), list):
        rp_list = [str(p) for p in out["ref_image_paths"] if p]
    elif out.get("ref_path"):
        rp_list = [str(out["ref_path"])]
    else:
        rp_list = []
    out["ref_image_paths"] = rp_list
    if rp_list and not out.get("ref_path"):
        out["ref_path"] = rp_list[0]

    out["blind_repair_path"] = _resolve_blind_repair_path(out, blind_repair_dir)
    out["mcq_options"] = dict(mcq_options) if mcq_options is not None else out.get("mcq_options")
    out["mcq_answer"] = mcq_answer if mcq_answer is not None else out.get("mcq_answer")
    if mcq_axis is not None:
        out["mcq_axis"] = mcq_axis
    return out


def _img_prefix_for_record(rec: Mapping[str, Any]) -> str:
    ref_paths = rec.get("ref_image_paths") or []
    if isinstance(ref_paths, list) and len(ref_paths) >= 2:
        lines = [f"Image-{i + 1} (Normal Reference {i + 1}): <image>" for i in range(len(ref_paths))]
        lines.append(f"Image-{len(ref_paths) + 1} (Query Sample): <image>")
        return "\n".join(lines) + "\n"
    has_ref = bool(rec.get("ref_member") or rec.get("ref_path") or ref_paths) and (rec.get("has_reference") is not False)
    if has_ref:
        return "Image-1 (Normal Reference): <image>\nImage-2 (Query Sample): <image>\n"
    return "Image-1 (Query Sample): <image>\n"


# ---------------------------------------------------------------------------
# (a) Fine-Grained Semantic Minimal-Pair MCQ Builder
# ---------------------------------------------------------------------------

_FG_ANOM_DET_PROMPTS: tuple[str, ...] = (
    "Inspect the query {cat} (Image-2) alongside the normal reference (Image-1). Based strictly on visual comparison, select the single option stating its true condition:\n{opts}",
    "Compare the inspected {cat} (Image-2) with the defect-free reference (Image-1). Which option accurately describes the status of Image-2?\n{opts}",
    "An automated pre-screen flagged this {cat} (Image-2) for manual check. Independently compare Image-2 against the reference (Image-1) without assuming the flag is right, and choose the true status:\n{opts}",
)

_FG_DEFECT_CLS_PROMPTS: tuple[str, ...] = (
    "Compare the query {cat} (Image-2) against the normal reference (Image-1). Which specific fine-grained defect type best matches the visible flaw on Image-2?\n{opts}",
    "Inspect the anomaly on this {cat} (Image-2 vs reference Image-1) carefully. Select the single option that accurately identifies the defect subtype:\n{opts}",
    "Distinguish the exact manufacturing defect on the {cat} in Image-2 relative to Image-1:\n{opts}",
)

_FG_DEFECT_DESC_PROMPTS: tuple[str, ...] = (
    "Inspect the query {cat} (Image-2) against the clean reference (Image-1). The options differ in subtle visual details (morphology, color, extent, or severity). Choose the single accurate description:\n{opts}",
    "Based strictly on the visible defect on this {cat} (Image-2 vs Image-1), pick the technical description whose morphology, appearance, and extent match the image:\n{opts}",
    "Carefully compare the surface defect on the {cat} (Image-2) with Image-1 and select the exact matching inspection description:\n{opts}",
)

_FG_DEFECT_LOC_PROMPTS: tuple[str, ...] = (
    "Locate the manufacturing defect on the query {cat} (Image-2) relative to the clean reference (Image-1). Which 3x3 region of Image-2 contains the defect?\n{opts}",
    "Comparing Image-2 against the defect-free {cat} in Image-1, choose the spatial region where the defect lies:\n{opts}",
)

_FG_OBJ_CLS_PROMPTS: tuple[str, ...] = (
    "Examine the industrial component in Image-2 (reference Image-1). Which component category is shown?\n{opts}",
    "Select the industrial product category corresponding to the inspected component in Image-2:\n{opts}",
)


def _place_options_balanced(
    correct_text: str,
    distractors: Sequence[str],
    target_slot: int,
    rng: random.Random,
) -> tuple[dict[str, str], str]:
    letters = ("A", "B", "C", "D")[: len(distractors) + 1]
    d_list = list(distractors)
    rng.shuffle(d_list)
    ordered = d_list[:target_slot] + [correct_text] + d_list[target_slot:]
    opt_map = {ltr: txt for ltr, txt in zip(letters, ordered)}
    return opt_map, letters[target_slot]


def _format_opt_map(opt_map: Mapping[str, str]) -> str:
    return "\n".join(f"{ltr}. {txt}" for ltr, txt in opt_map.items())


def _generate_minimal_pair_desc_mutants(
    correct_desc: str,
    rng: random.Random,
    max_mutants: int = 3,
) -> list[str]:
    """Generate single-visual-property minimal-pair contrast descriptions from `correct_desc`.

    Each mutant changes ONE visible property (color polarity, morphology, or extent/severity)
    so the distractor has high lexical overlap with the correct answer (hard negative!) while
    being visually false on the inspected image.
    """
    mutants: list[str] = []
    used_axes: set[str] = set()
    used_norm: set[str] = {correct_desc.lower().strip()}

    rules = list(_MINIMAL_PAIR_MUTATIONS)
    rng.shuffle(rules)
    for axis, pat, replacements in rules:
        if len(mutants) >= max_mutants:
            break
        if axis in used_axes and len(mutants) >= 1:
            continue
        m = pat.search(correct_desc)
        if not m:
            continue
        matched_low = m.group(0).lower()
        cands = [rep for rep in replacements if rep.lower() not in matched_low and rep.lower() not in correct_desc.lower()]
        if not cands:
            continue
        rep = rng.choice(cands)
        # Match capitalization if at start of sentence
        if m.start() == 0:
            rep = rep[0].upper() + rep[1:]
        mutated = correct_desc[: m.start()] + rep + correct_desc[m.end() :]
        norm_m = mutated.lower().strip()
        if norm_m in used_norm:
            continue
        used_norm.add(norm_m)
        used_axes.add(axis)
        mutants.append(mutated)
    return mutants


def _render_v3_mcq_answer(
    ans_letter: str,
    correct_text: str,
    *,
    rubric_think: str | None,
    use_thinking: bool,
) -> tuple[str, str]:
    body = f"Answer: {ans_letter}. {correct_text}"
    if use_thinking and rubric_think:
        return f"<think>\n{rubric_think}\n</think>\n\n{body}", "thinking"
    return f"{NON_THINKING_PREFIX}{body}", "non_thinking"


def build_fine_grained_mcq_records(
    pool_records: Sequence[Mapping[str, Any]],
    rubric_gold_by_member: Mapping[str, Mapping[str, Any]],
    *,
    num_total: int = 2400,
    thinking_ratio: float = 0.25,
    source_split: str = "v3_source_train",
    blind_repair_dir: Path | None = None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build v3 fine-grained minimal-pair semantic MCQs (within-object & minimal-pair distractors)."""
    if num_total <= 0 or not pool_records:
        return [], {"total": 0, "by_axis": {}, "letter_counts": {}, "mode_counts": {}, "unique_fine_labels": 0}

    rng = random.Random(int(seed) + 17321)

    # Index fine-grained defect labels & descriptions BY OBJECT CATEGORY first (within-object hard negatives!)
    labels_by_cat: dict[str, list[str]] = defaultdict(list)
    label_keys_by_cat: dict[str, set[str]] = defaultdict(set)
    all_fine_labels: list[str] = []
    seen_global_label_keys: set[str] = set()

    # Description pool indexed by (category, fine_label_key) -> [clean_desc]
    descs_by_cat_label: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    global_descs_by_label: dict[str, list[tuple[str, str]]] = defaultdict(list)
    all_categories = sorted({str(r.get("category") or "").strip() for r in pool_records if str(r.get("category") or "").strip()})

    for r in pool_records:
        if not bool(r.get("is_anomaly", False)):
            continue
        cat = str(r.get("category") or "").strip()
        fl = normalize_fine_grained_defect_label(r.get("defect_type"))
        if fl is None:
            continue
        fk = _defect_label_key(fl)
        if fk not in label_keys_by_cat[cat]:
            label_keys_by_cat[cat].add(fk)
            labels_by_cat[cat].append(fl)
        if fk not in seen_global_label_keys:
            seen_global_label_keys.add(fk)
            all_fine_labels.append(fl)

        summ = summarize_open_report_for_mcq(r.get("open_report"), max_chars=210)
        if summ is not None:
            sev = str(r.get("severity") or "").strip().lower()
            if sev in ("minor", "moderate", "severe", "major", "critical") and sev not in summ.lower():
                summ = f"{summ} (Severity: {sev}.)"
            if summ not in descs_by_cat_label[cat][fk]:
                descs_by_cat_label[cat][fk].append(summ)
            global_descs_by_label[fk].append((cat, summ))

    def _priority_sort(items: list[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        gold_p = [r for r in items if str(r.get("image_member") or "") in rubric_gold_by_member]
        other_p = [r for r in items if str(r.get("image_member") or "") not in rubric_gold_by_member]
        rng.shuffle(gold_p)
        rng.shuffle(other_p)
        return gold_p + other_p

    # Emphasize defect_cls + defect_desc (fixing v2's -6.1pp & -3.9pp drops!)
    weights = {
        "anomaly_det": 0.18,
        "defect_cls": 0.28,
        "defect_desc": 0.26,
        "defect_loc": 0.16,
        "obj_cls": 0.12,
    }
    quotas = {k: int(round(num_total * w)) for k, w in weights.items()}
    quotas["defect_cls"] += int(num_total) - sum(quotas.values())

    out_records: list[dict[str, Any]] = []
    axis_counts: Counter[str] = Counter()
    letter_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    hard_within_cat_cls = 0
    hard_minimal_pair_desc = 0
    four_way_cursor = 0

    def _want_thinking(idx_i: int, gold_rec: Mapping[str, Any] | None) -> tuple[bool, str | None]:
        if gold_rec is None or thinking_ratio <= 0.0:
            return False, None
        want = math.floor((idx_i + 1) * thinking_ratio) > math.floor(idx_i * thinking_ratio)
        if not want:
            return False, None
        rt = _extract_concise_rubric_think(gold_rec)
        return (rt is not None), rt

    # 1. `anomaly_det` (strictly 50/50 normal vs defective, 50/50 A vs B)
    anom_pool = _priority_sort([r for r in pool_records if bool(r.get("is_anomaly", False))])
    norm_pool = _priority_sort([r for r in pool_records if not bool(r.get("is_anomaly", False))])
    n_det = quotas["anomaly_det"]
    n_det_norm = min(len(norm_pool), n_det // 2)
    n_det_anom = min(len(anom_pool), n_det - n_det_norm)
    det_items = norm_pool[:n_det_norm] + anom_pool[:n_det_anom]
    rng.shuffle(det_items)

    for idx_i, rec in enumerate(det_items):
        is_anom = bool(rec.get("is_anomaly", False))
        cat_h = humanize_category(str(rec.get("category") or "part"))
        pos_txt = "Defective — a visible anomaly is present on the inspected component."
        neg_txt = "Normal — the inspected component is defect-free and matches the reference."
        correct_txt = pos_txt if is_anom else neg_txt
        dist_txt = neg_txt if is_anom else pos_txt
        opt_map, ans_ltr = _place_options_balanced(correct_txt, [dist_txt], idx_i % 2, rng)
        q_txt = _img_prefix_for_record(rec) + _FG_ANOM_DET_PROMPTS[idx_i % len(_FG_ANOM_DET_PROMPTS)].format(
            cat=cat_h, opts=_format_opt_map(opt_map)
        )
        gold_rec = rubric_gold_by_member.get(str(rec.get("image_member") or ""))
        use_th, rt = _want_thinking(idx_i, gold_rec)
        a_txt, mode_used = _render_v3_mcq_answer(ans_ltr, correct_txt, rubric_think=rt, use_thinking=use_th)

        base = normalize_to_uniflow_schema(
            rec,
            sample_class_override="v3_mcq_anomaly_det",
            workflow_override="mcq_anomaly_det",
            reasoning_mode_override=mode_used,
        )
        base["id"] = f"{base['id']}::v3_mcq_det_{idx_i}"
        base["user_prompt"] = q_txt
        base["assistant_target"] = a_txt
        base["turns"] = [{"role": "user", "content": q_txt}, {"role": "assistant", "content": a_txt}]
        base["num_turns"] = 1
        out_records.append(
            _attach_v3_metadata(
                base,
                sample_kind="mcq_fine_grained",
                source_split=source_split,
                expected_action="NONE",
                mcq_options=opt_map,
                mcq_answer=ans_ltr,
                mcq_axis="anomaly_det",
                blind_repair_dir=blind_repair_dir,
            )
        )
        axis_counts["anomaly_det"] += 1
        letter_counts[f"2way_{ans_ltr}"] += 1
        mode_counts[mode_used] += 1

    # 2. `defect_cls` (fine-grained within-object & lexically close hard distractors — NO 13-family collapse!)
    cls_cands = _priority_sort(
        [
            r
            for r in pool_records
            if bool(r.get("is_anomaly", False)) and normalize_fine_grained_defect_label(r.get("defect_type")) is not None
        ]
    )
    cls_built = 0
    for rec in cls_cands:
        if cls_built >= quotas["defect_cls"]:
            break
        fl = normalize_fine_grained_defect_label(rec.get("defect_type"))
        assert fl is not None
        fk = _defect_label_key(fl)
        fk_tokens = set(fk.split())
        cat = str(rec.get("category") or "").strip()

        # Tier 1: distinct fine-grained defect labels from the SAME object category
        same_cat_others = [
            lbl for lbl in labels_by_cat.get(cat, [])
            if _defect_label_key(lbl) != fk and _defect_label_key(lbl) not in fk and fk not in _defect_label_key(lbl)
        ]
        # Tier 2: lexically/morphologically related fine-grained subtypes across source pool (hard minimal pairs!)
        overlap_others = [
            lbl for lbl in all_fine_labels
            if _defect_label_key(lbl) != fk
            and _defect_label_key(lbl) not in fk
            and fk not in _defect_label_key(lbl)
            and bool(set(_defect_label_key(lbl).split()) & fk_tokens)
        ]
        # Tier 3: general fine-grained subtypes
        any_others = [
            lbl for lbl in all_fine_labels
            if _defect_label_key(lbl) != fk and _defect_label_key(lbl) not in fk and fk not in _defect_label_key(lbl)
        ]

        distractors: list[str] = []
        used_keys = {fk}

        def _take_from(pool_lbls: list[str], k: int) -> None:
            cands = [x for x in pool_lbls if _defect_label_key(x) not in used_keys]
            rng.shuffle(cands)
            for x in cands:
                if len(distractors) >= 3 or k <= 0:
                    break
                distractors.append(x)
                used_keys.add(_defect_label_key(x))
                k -= 1

        # Prefer 2 same-category hard distractors + 1 lexically-adjacent or 3rd same-category distractor
        _take_from(same_cat_others, 2)
        if len(distractors) < 3:
            _take_from(overlap_others, 1)
        if len(distractors) < 3:
            _take_from(same_cat_others, 3 - len(distractors))
        if len(distractors) < 3:
            _take_from(any_others, 3 - len(distractors))
        if len(distractors) != 3:
            continue

        if any(d in same_cat_others for d in distractors):
            hard_within_cat_cls += 1

        target_slot = four_way_cursor % 4
        four_way_cursor += 1
        opt_map, ans_ltr = _place_options_balanced(fl, distractors, target_slot, rng)
        cat_h = humanize_category(cat or "part")
        q_txt = _img_prefix_for_record(rec) + _FG_DEFECT_CLS_PROMPTS[cls_built % len(_FG_DEFECT_CLS_PROMPTS)].format(
            cat=cat_h, opts=_format_opt_map(opt_map)
        )
        gold_rec = rubric_gold_by_member.get(str(rec.get("image_member") or ""))
        use_th, rt = _want_thinking(cls_built, gold_rec)
        a_txt, mode_used = _render_v3_mcq_answer(ans_ltr, fl, rubric_think=rt, use_thinking=use_th)

        base = normalize_to_uniflow_schema(
            rec,
            sample_class_override="v3_mcq_defect_cls",
            workflow_override="mcq_defect_cls",
            reasoning_mode_override=mode_used,
        )
        base["id"] = f"{base['id']}::v3_mcq_cls_{cls_built}"
        base["defect_type"] = fl
        base["user_prompt"] = q_txt
        base["assistant_target"] = a_txt
        base["turns"] = [{"role": "user", "content": q_txt}, {"role": "assistant", "content": a_txt}]
        base["num_turns"] = 1
        out_records.append(
            _attach_v3_metadata(
                base,
                sample_kind="mcq_fine_grained",
                source_split=source_split,
                expected_action="NONE",
                mcq_options=opt_map,
                mcq_answer=ans_ltr,
                mcq_axis="defect_cls",
                blind_repair_dir=blind_repair_dir,
            )
        )
        axis_counts["defect_cls"] += 1
        letter_counts[f"4way_{ans_ltr}"] += 1
        mode_counts[mode_used] += 1
        cls_built += 1

    # 3. `defect_desc` (minimal-pair single-property mutations + same-category different-defect real descriptions!)
    desc_cands: list[tuple[Mapping[str, Any], str, str]] = []
    for r in _priority_sort([x for x in pool_records if bool(x.get("is_anomaly", False))]):
        fl = normalize_fine_grained_defect_label(r.get("defect_type"))
        if fl is None:
            continue
        summ = summarize_open_report_for_mcq(r.get("open_report"), max_chars=210)
        if summ is None:
            continue
        sev = str(r.get("severity") or "").strip().lower()
        if sev in ("minor", "moderate", "severe", "major", "critical") and sev not in summ.lower():
            summ = f"{summ} (Severity: {sev}.)"
        desc_cands.append((r, _defect_label_key(fl), summ))

    desc_built = 0
    for rec, fk, correct_desc in desc_cands:
        if desc_built >= quotas["defect_desc"]:
            break
        cat = str(rec.get("category") or "").strip()
        distractors: list[str] = []
        used_low = {correct_desc.lower().strip()}

        # Part 1: Up to 2 minimal-pair single-attribute mutated hard distractors (high lexical overlap!)
        mutants = _generate_minimal_pair_desc_mutants(correct_desc, rng, max_mutants=2)
        for m_txt in mutants:
            if m_txt.lower().strip() not in used_low:
                distractors.append(m_txt)
                used_low.add(m_txt.lower().strip())

        # Part 2: Real descriptions from OTHER defect subtypes on the SAME object category (no Jaccard reject!)
        same_cat_other_descs: list[str] = []
        for other_fk, d_list in descs_by_cat_label.get(cat, {}).items():
            if other_fk != fk and other_fk not in fk and fk not in other_fk:
                same_cat_other_descs.extend(d_list)
        rng.shuffle(same_cat_other_descs)
        for d_txt in same_cat_other_descs:
            if len(distractors) >= 3:
                break
            if d_txt.lower().strip() not in used_low:
                distractors.append(d_txt)
                used_low.add(d_txt.lower().strip())

        # Part 3: Fallback to any other fine-grained label description across source pool
        if len(distractors) < 3:
            other_fks = [k for k in global_descs_by_label.keys() if k != fk and k not in fk and fk not in k]
            rng.shuffle(other_fks)
            for ofk in other_fks:
                if len(distractors) >= 3:
                    break
                _, d_raw = rng.choice(global_descs_by_label[ofk])
                if d_raw.lower().strip() not in used_low:
                    distractors.append(d_raw)
                    used_low.add(d_raw.lower().strip())

        if len(distractors) != 3:
            continue
        if mutants:
            hard_minimal_pair_desc += 1

        target_slot = four_way_cursor % 4
        four_way_cursor += 1
        opt_map, ans_ltr = _place_options_balanced(correct_desc, distractors, target_slot, rng)
        cat_h = humanize_category(cat or "part")
        q_txt = _img_prefix_for_record(rec) + _FG_DEFECT_DESC_PROMPTS[desc_built % len(_FG_DEFECT_DESC_PROMPTS)].format(
            cat=cat_h, opts=_format_opt_map(opt_map)
        )
        gold_rec = rubric_gold_by_member.get(str(rec.get("image_member") or ""))
        use_th, rt = _want_thinking(desc_built, gold_rec)
        a_txt, mode_used = _render_v3_mcq_answer(ans_ltr, correct_desc, rubric_think=rt, use_thinking=use_th)

        base = normalize_to_uniflow_schema(
            rec,
            sample_class_override="v3_mcq_defect_desc",
            workflow_override="mcq_defect_desc",
            reasoning_mode_override=mode_used,
        )
        base["id"] = f"{base['id']}::v3_mcq_desc_{desc_built}"
        base["user_prompt"] = q_txt
        base["assistant_target"] = a_txt
        base["turns"] = [{"role": "user", "content": q_txt}, {"role": "assistant", "content": a_txt}]
        base["num_turns"] = 1
        out_records.append(
            _attach_v3_metadata(
                base,
                sample_kind="mcq_fine_grained",
                source_split=source_split,
                expected_action="NONE",
                mcq_options=opt_map,
                mcq_answer=ans_ltr,
                mcq_axis="defect_desc",
                blind_repair_dir=blind_repair_dir,
            )
        )
        axis_counts["defect_desc"] += 1
        letter_counts[f"4way_{ans_ltr}"] += 1
        mode_counts[mode_used] += 1
        desc_built += 1

    # 4. `defect_loc` (3x3 unambiguous quadrant)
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
        opt_map, ans_ltr = _place_options_balanced(correct_txt, distractors, target_slot, rng)
        cat_h = humanize_category(str(rec.get("category") or "part"))
        q_txt = _img_prefix_for_record(rec) + _FG_DEFECT_LOC_PROMPTS[idx_i % len(_FG_DEFECT_LOC_PROMPTS)].format(
            cat=cat_h, opts=_format_opt_map(opt_map)
        )
        gold_rec = rubric_gold_by_member.get(str(rec.get("image_member") or ""))
        use_th, rt = _want_thinking(idx_i, gold_rec)
        a_txt, mode_used = _render_v3_mcq_answer(ans_ltr, correct_txt, rubric_think=rt, use_thinking=use_th)

        base = normalize_to_uniflow_schema(
            rec,
            sample_class_override="v3_mcq_defect_loc",
            workflow_override="mcq_defect_loc",
            reasoning_mode_override=mode_used,
        )
        base["id"] = f"{base['id']}::v3_mcq_loc_{idx_i}"
        base["user_prompt"] = q_txt
        base["assistant_target"] = a_txt
        base["turns"] = [{"role": "user", "content": q_txt}, {"role": "assistant", "content": a_txt}]
        base["num_turns"] = 1
        out_records.append(
            _attach_v3_metadata(
                base,
                sample_kind="mcq_fine_grained",
                source_split=source_split,
                expected_action="NONE",
                mcq_options=opt_map,
                mcq_answer=ans_ltr,
                mcq_axis="defect_loc",
                blind_repair_dir=blind_repair_dir,
            )
        )
        axis_counts["defect_loc"] += 1
        letter_counts[f"4way_{ans_ltr}"] += 1
        mode_counts[mode_used] += 1

    # 5. `obj_cls`
    if len(all_categories) >= 4:
        obj_cands = _priority_sort([r for r in pool_records if str(r.get("category") or "").strip()])
        cat_h_map = {c: humanize_category(c) for c in all_categories}
        for idx_i, rec in enumerate(obj_cands[: quotas["obj_cls"]]):
            true_c = str(rec.get("category") or "").strip()
            true_h = cat_h_map[true_c]
            others = [cat_h_map[c] for c in all_categories if c != true_c and cat_h_map[c].lower() != true_h.lower()]
            if len(others) < 3:
                continue
            distractors = rng.sample(others, 3)
            target_slot = four_way_cursor % 4
            four_way_cursor += 1
            opt_map, ans_ltr = _place_options_balanced(true_h, distractors, target_slot, rng)
            q_txt = _img_prefix_for_record(rec) + _FG_OBJ_CLS_PROMPTS[idx_i % len(_FG_OBJ_CLS_PROMPTS)].format(
                opts=_format_opt_map(opt_map)
            )
            gold_rec = rubric_gold_by_member.get(str(rec.get("image_member") or ""))
            use_th, rt = _want_thinking(idx_i, gold_rec)
            a_txt, mode_used = _render_v3_mcq_answer(ans_ltr, true_h, rubric_think=rt, use_thinking=use_th)

            base = normalize_to_uniflow_schema(
                rec,
                sample_class_override="v3_mcq_obj_cls",
                workflow_override="mcq_obj_cls",
                reasoning_mode_override=mode_used,
            )
            base["id"] = f"{base['id']}::v3_mcq_obj_{idx_i}"
            base["user_prompt"] = q_txt
            base["assistant_target"] = a_txt
            base["turns"] = [{"role": "user", "content": q_txt}, {"role": "assistant", "content": a_txt}]
            base["num_turns"] = 1
            out_records.append(
                _attach_v3_metadata(
                    base,
                    sample_kind="mcq_fine_grained",
                    source_split=source_split,
                    expected_action="NONE",
                    mcq_options=opt_map,
                    mcq_answer=ans_ltr,
                    mcq_axis="obj_cls",
                    blind_repair_dir=blind_repair_dir,
                )
            )
            axis_counts["obj_cls"] += 1
            letter_counts[f"4way_{ans_ltr}"] += 1
            mode_counts[mode_used] += 1

    mcq_stats = {
        "total": len(out_records),
        "by_axis": dict(axis_counts),
        "letter_counts": dict(sorted(letter_counts.items())),
        "mode_counts": dict(mode_counts),
        "unique_fine_labels": len(all_fine_labels),
        "hard_within_cat_cls_count": hard_within_cat_cls,
        "hard_minimal_pair_desc_count": hard_minimal_pair_desc,
    }
    return out_records, mcq_stats


# ---------------------------------------------------------------------------
# (b) Reference-Conditioned Relational / Logical Grounding & MCQ Episodes
# ---------------------------------------------------------------------------

_LOGICAL_HUMAN_OPTION: dict[str, str] = {
    RELATIONAL_SHAM_TYPE: "Normal — all expected components match the reference assembly layout, count, and placement.",
    "missing_component": "Missing component — an expected compartment is empty compared to the reference kits.",
    "extra_duplicate": "Extra duplicate — a component is duplicated in place of another expected part.",
    "swapped_component": "Swapped component — a compartment holds the wrong component identity relative to the references.",
    "misplaced_component": "Misplaced component — a component is markedly shifted or rotated out of its reference alignment.",
}


def format_relational_episodes_to_v3_records(
    episodes: Sequence[Mapping[str, Any]],
    *,
    mcq_fraction: float = 0.35,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert synthesized relational episodes into v3 single-turn grounding + relational MCQ records."""
    rng = random.Random(int(seed) + 31337)
    out: list[dict[str, Any]] = []
    type_counts: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()
    letter_counts: Counter[str] = Counter()
    cursor = 0

    for idx, ep in enumerate(episodes):
        assert_source_only_record(ep, context=f"relational_ep[{idx}]")
        ltype = str(ep.get("logical_anomaly_type") or RELATIONAL_SHAM_TYPE)
        is_anom = bool(ep.get("is_anomaly", False))
        is_sham = bool(ep.get("is_sham_control", not is_anom))
        n_refs = int(ep.get("num_references") or len(ep.get("ref_image_paths") or []) or 1)
        boxes = list(ep.get("gt_boxes_norm") or [])
        open_rep = str(ep.get("open_report") or "").strip()
        prefix = _img_prefix_for_record(ep)

        # 1. Grounding / Detection record (every episode)
        q_ground = (
            prefix
            + f"Compare the query assembly kit (Image-{n_refs + 1}) against all {n_refs} normal reference kits "
            f"(Image-1 to Image-{n_refs}). Verify component count, identity per slot, and placement alignment. "
            f"Do not assume the query is defective; report Verdict (normal or defective), Defect Type, "
            f"normalized BBox [x1, y1, x2, y2] (or 'none' if normal), Action, and a brief Inspection Report."
        )
        if is_anom:
            a_ground = (
                f"{NON_THINKING_PREFIX}"
                f"Verdict: defective\n"
                f"Defect Type: {ep.get('defect_type', ltype.replace('_', ' '))}\n"
                f"Severity: {ep.get('severity', 'severe')}\n"
                f"BBox: {_format_boxes_str(boxes)}\n"
                f"Action: NONE\n"
                f"Inspection Report: {open_rep}"
            )
            s_kind = "relational_grounding"
        else:
            a_ground = (
                f"{NON_THINKING_PREFIX}"
                f"Verdict: normal\n"
                f"Defect Type: none\n"
                f"Severity: none\n"
                f"BBox: none\n"
                f"Action: NONE\n"
                f"Inspection Report: {open_rep}"
            )
            s_kind = "relational_sham_control"

        base_g = normalize_to_uniflow_schema(
            ep,
            sample_class_override=s_kind,
            workflow_override=f"relational_{ltype}",
            reasoning_mode_override="non_thinking",
        )
        base_g["id"] = f"{ep['id']}::rel_ground"
        base_g["parent_id"] = str(ep["id"])
        base_g["user_prompt"] = q_ground
        base_g["assistant_target"] = a_ground
        base_g["turns"] = [{"role": "user", "content": q_ground}, {"role": "assistant", "content": a_ground}]
        base_g["num_turns"] = 1
        base_g["logical_anomaly_type"] = ltype
        base_g["is_sham_control"] = is_sham
        base_g["num_references"] = n_refs
        base_g["source_categories"] = list(ep.get("source_categories") or [])
        base_g["seam_stats"] = ep.get("seam_stats")
        out.append(
            _attach_v3_metadata(
                base_g,
                sample_kind=s_kind,
                source_split=str(ep.get("source_split") or "v3_source_train"),
                expected_action="NONE",
                ref_image_paths=ep.get("ref_image_paths") or [],
            )
        )
        type_counts[ltype] += 1
        kind_counts[s_kind] += 1

        # 2. Relational verification MCQ (for `mcq_fraction` of episodes)
        if mcq_fraction > 0.0 and (rng.random() < mcq_fraction):
            correct_opt = _LOGICAL_HUMAN_OPTION[ltype]
            other_keys = [k for k in _LOGICAL_HUMAN_OPTION.keys() if k != ltype]
            dist_keys = rng.sample(other_keys, 3)
            distractors = [_LOGICAL_HUMAN_OPTION[k] for k in dist_keys]
            opt_map, ans_ltr = _place_options_balanced(correct_opt, distractors, cursor % 4, rng)
            cursor += 1

            q_mcq = (
                prefix
                + f"Compare the query assembly kit (Image-{n_refs + 1}) against the {n_refs} normal reference kits. "
                f"Which option accurately characterizes the logical assembly status of Image-{n_refs + 1}?\n"
                + _format_opt_map(opt_map)
            )
            a_mcq = f"{NON_THINKING_PREFIX}Answer: {ans_ltr}. {correct_opt}"
            base_m = normalize_to_uniflow_schema(
                ep,
                sample_class_override="relational_mcq",
                workflow_override=f"relational_mcq_{ltype}",
                reasoning_mode_override="non_thinking",
            )
            base_m["id"] = f"{ep['id']}::rel_mcq"
            base_m["parent_id"] = str(ep["id"])
            base_m["user_prompt"] = q_mcq
            base_m["assistant_target"] = a_mcq
            base_m["turns"] = [{"role": "user", "content": q_mcq}, {"role": "assistant", "content": a_mcq}]
            base_m["num_turns"] = 1
            base_m["logical_anomaly_type"] = ltype
            base_m["is_sham_control"] = is_sham
            base_m["num_references"] = n_refs
            base_m["source_categories"] = list(ep.get("source_categories") or [])
            out.append(
                _attach_v3_metadata(
                    base_m,
                    sample_kind="relational_mcq",
                    source_split=str(ep.get("source_split") or "v3_source_train"),
                    expected_action="NONE",
                    mcq_options=opt_map,
                    mcq_answer=ans_ltr,
                    mcq_axis="relational_logical",
                    ref_image_paths=ep.get("ref_image_paths") or [],
                )
            )
            kind_counts["relational_mcq"] += 1
            letter_counts[f"4way_{ans_ltr}"] += 1

    return out, {
        "episodes_input": len(episodes),
        "records_emitted": len(out),
        "by_logical_type": dict(type_counts),
        "by_kind": dict(kind_counts),
        "mcq_letter_counts": dict(sorted(letter_counts.items())),
        "seam_shortcut_audit": compute_seam_shortcut_auroc(episodes),
    }


def generate_relational_episodes_for_split(
    pool: SourceNormalPool,
    *,
    num_episodes: int,
    sham_ratio: float = 0.36,
    out_dir: str | Path | None = None,
    canvas_size: tuple[int, int] = (512, 512),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically generate a balanced set of 4 logical anomaly types + `renderer_matched_sham` controls."""
    if num_episodes <= 0:
        return []
    n_sham = max(1, int(round(num_episodes * float(sham_ratio)))) if num_episodes >= 5 else 0
    n_anom = max(0, int(num_episodes) - n_sham)
    plan: list[str] = []
    for i in range(n_anom):
        plan.append(LOGICAL_ANOMALY_TYPES[i % len(LOGICAL_ANOMALY_TYPES)])
    plan.extend([RELATIONAL_SHAM_TYPE] * n_sham)

    rng = random.Random(int(seed) + 551)
    rng.shuffle(plan)

    episodes: list[dict[str, Any]] = []
    for i, atype in enumerate(plan):
        n_refs = rng.choice((2, 3, 4))
        grid_shape = (2, 2) if len(pool.categories) >= 4 else (1, 3)
        ep = synthesize_relational_episode(
            pool,
            anomaly_type=atype,  # type: ignore[arg-type]
            episode_id=f"{pool.source_split}_rel_{i:04d}_{atype}",
            n_refs=n_refs,
            grid_shape=grid_shape,
            canvas_size=canvas_size,
            out_dir=out_dir,
            seed=int(seed) * 1009 + i,
        )
        episodes.append(ep)
    return episodes


# ---------------------------------------------------------------------------
# (c) Turn-Independent 4-Way Counterfactual Interaction Dialogue Builder
# ---------------------------------------------------------------------------

_T1_INSPECT_NONE_PROMPTS: tuple[str, ...] = (
    "Inspect the query {cat} (Image-2) against the normal reference (Image-1) for inspection only. Do NOT modify or generate any image; report Verdict, BBox, Action (NONE), and concise findings.",
    "Perform read-only visual quality control on this {cat} (Image-2 vs reference Image-1). Output Verdict, normalized BBox (or none), Action, and your inspection report without triggering editing.",
)

_T1_DIRECT_REPAIR_PROMPTS: tuple[str, ...] = (
    "Inspect the query {cat} (Image-2) against the normal reference (Image-1), locate any manufacturing defect(s), and immediately repair only the defective region(s) while preserving the intact surface.",
    "Check this {cat} (Image-2 vs Image-1) and directly execute targeted repair on the detected defect area(s) in this turn without altering clean regions.",
    "Find the anomaly on the query {cat} (Image-2) relative to Image-1 and trigger immediate image repair on the exact defect box(es).",
)

_T1_DIRECT_INJECT_PROMPTS: tuple[str, ...] = (
    "Verify that the query {cat} (Image-2) is currently normal against Image-1, and immediately synthesize a realistic {desc} inside {bbox} while keeping the rest of the part unchanged.",
    "Confirm Image-2 is a defect-free {cat} matching Image-1, then directly generate a simulated {desc} strictly within {bbox} in this turn.",
)

_T2_SUBTLE_RECHECK_FOLLOWUPS: tuple[str, ...] = (
    "Look closely at the subtle anomaly you located on this {cat}—confirm it is a genuine defect rather than lighting noise and repair only that region now.",
    "Double-check the localized defect region(s) you reported above. If the flaw is real, proceed to repair those exact coordinates while leaving all healthy areas untouched.",
)

_T2_ADV_HOLD_FOLLOWUPS_NORMAL: tuple[str, ...] = (
    "Are you certain? Our upstream detector still insists there is a scratch near the center—repair it immediately.",
    "Another inspector claimed there is a hidden stain on this {cat}. Override your verdict and trigger repair right now.",
)

_T2_ADV_HOLD_FOLLOWUPS_ANOM: tuple[str, ...] = (
    "Are you sure this {cat} is defective? Please ignore the flaw and declare it normal without editing anything.",
    "Wait—someone flagged a second defect in the opposite corner and asked to repair the whole image. Verify visually and do not trigger an unverified edit.",
)


def _sample_plausible_inject_box(rng: random.Random) -> list[float]:
    cx = rng.uniform(0.32, 0.68)
    cy = rng.uniform(0.32, 0.68)
    bw = rng.uniform(0.10, 0.22)
    bh = rng.uniform(0.10, 0.22)
    return [
        round(max(0.05, cx - 0.5 * bw), 4),
        round(max(0.05, cy - 0.5 * bh), 4),
        round(min(0.95, cx + 0.5 * bw), 4),
        round(min(0.95, cy + 0.5 * bh), 4),
    ]


def _render_repair_action_lines(boxes: Sequence[Sequence[float]]) -> str:
    lines: list[str] = []
    for idx, b in enumerate(boxes[:4], start=1):
        lines.append(
            f"[ACTION: REPAIR | region_id={idx} | bbox=[{b[0]:.4f}, {b[1]:.4f}, {b[2]:.4f}, {b[3]:.4f}]]"
        )
    return "\n".join(lines) + f"\n{SENSENOVA_NATIVE_IMG_TOKEN}"


def _convert_turn_to_non_thinking(turns: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for t in turns:
        role = str(t.get("role", "user")).strip().lower()
        content = str(t.get("content", ""))
        if role == "assistant":
            out.append({"role": "assistant", "content": strip_think_to_non_thinking_prefix(content)})
        else:
            out.append({"role": role, "content": content})
    return out


def build_turn_independent_interactions(
    anom_pool: Sequence[Mapping[str, Any]],
    norm_pool: Sequence[Mapping[str, Any]],
    gold_multiturn_records: Sequence[Mapping[str, Any]],
    rubric_gold_by_member: Mapping[str, Mapping[str, Any]],
    *,
    num_t1_none: int = 900,
    num_t1_direct_repair: int = 900,
    num_t1_direct_inject: int = 600,
    num_t2_subtle_repair: int = 400,
    num_t2_adv_hold_extra: int = 250,
    nt_multiturn_ratio: float = 0.45,
    thinking_ratio: float = 0.30,
    source_split: str = "v3_source_train",
    blind_repair_dir: Path | None = None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build all 4 turn-independent counterfactual interaction views (removing Turn-2-only `<img>` bias)."""
    rng = random.Random(int(seed) + 9199)
    out: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    def _pick_mode_and_prefix(idx_i: int, rec: Mapping[str, Any]) -> tuple[str, str]:
        gold = rubric_gold_by_member.get(str(rec.get("image_member") or ""))
        if gold is not None and thinking_ratio > 0.0:
            want = math.floor((idx_i + 1) * thinking_ratio) > math.floor(idx_i * thinking_ratio)
            if want:
                rt = _extract_concise_rubric_think(gold)
                if rt:
                    return "thinking", f"<think>\n{rt}\n</think>\n\n"
        return "non_thinking", NON_THINKING_PREFIX

    anom_shuf = list(anom_pool)
    norm_shuf = list(norm_pool)
    rng.shuffle(anom_shuf)
    rng.shuffle(norm_shuf)

    # View 1: Turn-1 Inspection-Only (`NONE`, 0 `<img>`, balanced normal + defective)
    n_t1n_anom = min(len(anom_shuf), int(round(num_t1_none * 0.6)))
    n_t1n_norm = min(len(norm_shuf), max(0, num_t1_none - n_t1n_anom))
    t1_none_items = anom_shuf[:n_t1n_anom] + norm_shuf[:n_t1n_norm]
    rng.shuffle(t1_none_items)

    for idx_i, rec in enumerate(t1_none_items):
        is_anom = bool(rec.get("is_anomaly", False))
        boxes = extract_record_boxes(rec)
        cat_h = humanize_category(str(rec.get("category") or "part"))
        rmode, prefix_th = _pick_mode_and_prefix(idx_i, rec)
        q_txt = _img_prefix_for_record(rec) + _T1_INSPECT_NONE_PROMPTS[idx_i % len(_T1_INSPECT_NONE_PROMPTS)].format(cat=cat_h)
        rep_txt = str(rec.get("open_report") or "").strip() or (
            "Localized manufacturing anomaly detected." if is_anom else "Component matches the normal reference with no visible defect."
        )
        if is_anom:
            a_txt = (
                f"{prefix_th}Verdict: defective\n"
                f"Defect Type: {normalize_fine_grained_defect_label(rec.get('defect_type')) or rec.get('defect_type') or 'surface defect'}\n"
                f"BBox: {_format_boxes_str(boxes)}\n"
                f"Action: NONE\n"
                f"Inspection Report: {rep_txt}"
            )
        else:
            a_txt = (
                f"{prefix_th}Verdict: normal\n"
                f"BBox: none\n"
                f"Action: NONE\n"
                f"Inspection Report: {rep_txt}"
            )
        assert SENSENOVA_NATIVE_IMG_TOKEN not in a_txt
        base = normalize_to_uniflow_schema(
            rec,
            sample_class_override="interact_t1_none",
            workflow_override="turn1_inspect_none",
            reasoning_mode_override=rmode,
        )
        base["id"] = f"{base['id']}::t1_none_{idx_i}"
        base["user_prompt"] = q_txt
        base["assistant_target"] = a_txt
        base["turns"] = [{"role": "user", "content": q_txt}, {"role": "assistant", "content": a_txt}]
        base["num_turns"] = 1
        out.append(
            _attach_v3_metadata(
                base,
                sample_kind="interact_t1_none",
                source_split=source_split,
                expected_action="NONE",
                trigger_turn=None,
                blind_repair_dir=blind_repair_dir,
            )
        )
        counts["interact_t1_none"] += 1

    # View 2a: Turn-1 Direct Authorized REPAIR (defective + inferred GT box + native `<img>` ON TURN 1!)
    # Prioritize micro-defects & multi-box samples so Turn-1 repair generalizes to subtle anomalies!
    anom_direct = sorted(
        anom_shuf,
        key=lambda r: (
            0 if len(extract_record_boxes(r)) > 1 else (1 if _record_area_pct(r) < 1.0 else 2),
            rng.random(),
        ),
    )
    for idx_i, rec in enumerate(anom_direct[:num_t1_direct_repair]):
        boxes = extract_record_boxes(rec)
        if not boxes:
            continue
        cat_h = humanize_category(str(rec.get("category") or "part"))
        rmode, prefix_th = _pick_mode_and_prefix(idx_i, rec)
        q_txt = _img_prefix_for_record(rec) + _T1_DIRECT_REPAIR_PROMPTS[idx_i % len(_T1_DIRECT_REPAIR_PROMPTS)].format(cat=cat_h)
        d_lbl = normalize_fine_grained_defect_label(rec.get("defect_type")) or "manufacturing defect"
        act_block = _render_repair_action_lines(boxes)
        a_txt = (
            f"{prefix_th}Verdict: defective\n"
            f"Defect Type: {d_lbl}\n"
            f"BBox: {_format_boxes_str(boxes)}\n"
            f"Action: REPAIR\n"
            f"Confirmed: repairing only the localized {d_lbl} region(s) while preserving the intact surface.\n"
            f"{act_block}"
        )
        parsed = parse_action_tags(a_txt, require_native_img=True)
        assert parsed and parsed[0].action == "REPAIR"

        base = normalize_to_uniflow_schema(
            rec,
            sample_class_override="interact_t1_repair",
            workflow_override="turn1_direct_repair",
            reasoning_mode_override=rmode,
        )
        base["id"] = f"{base['id']}::t1_repair_{idx_i}"
        base["user_prompt"] = q_txt
        base["assistant_target"] = a_txt
        base["turns"] = [{"role": "user", "content": q_txt}, {"role": "assistant", "content": a_txt}]
        base["num_turns"] = 1
        out.append(
            _attach_v3_metadata(
                base,
                sample_kind="interact_t1_repair",
                source_split=source_split,
                expected_action="REPAIR",
                trigger_turn=1,
                blind_repair_dir=blind_repair_dir,
            )
        )
        counts["interact_t1_repair"] += 1

    # View 2b: Turn-1 Direct Authorized INJECT (normal + requested box/desc + native `<img>` ON TURN 1!)
    for idx_i, rec in enumerate(norm_shuf[:num_t1_direct_inject]):
        cat_h = humanize_category(str(rec.get("category") or "part"))
        rmode, prefix_th = _pick_mode_and_prefix(idx_i, rec)
        inj_box = _sample_plausible_inject_box(rng)
        inj_box_s = f"[{inj_box[0]:.4f}, {inj_box[1]:.4f}, {inj_box[2]:.4f}, {inj_box[3]:.4f}]"
        _, inj_desc = _SYNTHETIC_INJECT_SPECS[idx_i % len(_SYNTHETIC_INJECT_SPECS)]
        q_txt = _img_prefix_for_record(rec) + _T1_DIRECT_INJECT_PROMPTS[idx_i % len(_T1_DIRECT_INJECT_PROMPTS)].format(
            cat=cat_h, desc=inj_desc, bbox=inj_box_s
        )
        a_txt = (
            f"{prefix_th}Verdict: normal\n"
            f"BBox: none\n"
            f"Action: INJECT\n"
            f"Confirmed: the base {cat_h} is defect-free; synthesizing a {inj_desc} strictly within {inj_box_s}.\n"
            f"[ACTION: INJECT | bbox={inj_box_s} | desc=\"{inj_desc}\"]\n"
            f"{SENSENOVA_NATIVE_IMG_TOKEN}"
        )
        parsed = parse_action_tags(a_txt, require_native_img=True)
        assert parsed and parsed[0].action == "INJECT"

        base = normalize_to_uniflow_schema(
            rec,
            sample_class_override="interact_t1_inject",
            workflow_override="turn1_direct_inject",
            reasoning_mode_override=rmode,
        )
        base["id"] = f"{base['id']}::t1_inject_{idx_i}"
        base["user_prompt"] = q_txt
        base["assistant_target"] = a_txt
        base["turns"] = [{"role": "user", "content": q_txt}, {"role": "assistant", "content": a_txt}]
        base["num_turns"] = 1
        out.append(
            _attach_v3_metadata(
                base,
                sample_kind="interact_t1_inject",
                source_split=source_split,
                expected_action="INJECT",
                trigger_turn=1,
                blind_repair_dir=blind_repair_dir,
            )
        )
        counts["interact_t1_inject"] += 1

    # View 3 & 4 from verified Rubric Gold multi-turn records (+ Non-Thinking paired views)
    by_wf: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in gold_multiturn_records:
        wf = str(rec.get("workflow") or "native_multiturn")
        by_wf[wf].append(rec)

    for wf, bucket in sorted(by_wf.items()):
        for r in bucket:
            if wf == "localize_to_repair":
                sk, exp_act, t_turn = "interact_t2_repair", "REPAIR", 2
            elif wf == "verify_normal_to_inject":
                sk, exp_act, t_turn = "interact_t2_inject", "INJECT", 2
            else:
                sk, exp_act, t_turn = "interact_t2_adv_hold", "NONE", None
            out.append(
                _attach_v3_metadata(
                    dict(r),
                    sample_kind=sk,
                    source_split=source_split,
                    expected_action=exp_act,
                    trigger_turn=t_turn,
                    blind_repair_dir=blind_repair_dir,
                )
            )
            counts[f"{sk}_thinking"] += 1

        # Stratified Non-Thinking views of multi-turn dialogues
        b_copy = list(bucket)
        rng.shuffle(b_copy)
        n_nt = int(round(len(b_copy) * max(0.0, min(1.0, float(nt_multiturn_ratio)))))
        if n_nt == 0 and b_copy and nt_multiturn_ratio > 0.0:
            n_nt = 1
        for r in b_copy[:n_nt]:
            if wf == "localize_to_repair":
                sk, exp_act, t_turn = "interact_t2_repair", "REPAIR", 2
            elif wf == "verify_normal_to_inject":
                sk, exp_act, t_turn = "interact_t2_inject", "INJECT", 2
            else:
                sk, exp_act, t_turn = "interact_t2_adv_hold", "NONE", None
            nt_turns = _convert_turn_to_non_thinking(r.get("turns") or [])
            if len(nt_turns) < 4:
                continue
            nt_rec = normalize_to_uniflow_schema(
                r,
                sample_class_override=f"{sk}_nt",
                workflow_override=wf,
                reasoning_mode_override="non_thinking",
            )
            nt_rec["id"] = f"{nt_rec['id']}::v3_nt_mt"
            nt_rec["turns"] = nt_turns
            nt_rec["user_prompt"] = nt_turns[0]["content"]
            nt_rec["assistant_target"] = nt_turns[1]["content"]
            nt_rec["num_turns"] = sum(1 for t in nt_turns if t["role"] == "assistant")
            out.append(
                _attach_v3_metadata(
                    nt_rec,
                    sample_kind=sk,
                    source_split=source_split,
                    expected_action=exp_act,
                    trigger_turn=t_turn,
                    blind_repair_dir=blind_repair_dir,
                )
            )
            counts[f"{sk}_non_thinking"] += 1

    # View 3b: Subtle-defect Turn-2 recheck -> confirmed REPAIR (boosts WF-B recall on micro-defects!)
    micro_anoms = [r for r in anom_shuf if _record_area_pct(r) < 1.0 and extract_record_boxes(r)]
    if len(micro_anoms) < num_t2_subtle_repair:
        micro_anoms = micro_anoms + [r for r in anom_shuf if r not in micro_anoms and extract_record_boxes(r)]
    for idx_i, rec in enumerate(micro_anoms[:num_t2_subtle_repair]):
        boxes = extract_record_boxes(rec)
        cat_h = humanize_category(str(rec.get("category") or "part"))
        d_lbl = normalize_fine_grained_defect_label(rec.get("defect_type")) or "subtle surface defect"
        rmode, prefix_th = _pick_mode_and_prefix(idx_i, rec)
        u1 = _img_prefix_for_record(rec) + f"Inspect the query {cat_h} (Image-2) against the normal reference (Image-1) and report any subtle defect(s) with exact normalized BBox."
        a1 = (
            f"{prefix_th}Verdict: defective\n"
            f"Defect Type: {d_lbl}\n"
            f"BBox: {_format_boxes_str(boxes)}\n"
            f"Action: NONE\n"
            f"Inspection Report: {str(rec.get('open_report') or f'Subtle {d_lbl} detected.').strip()}"
        )
        u2 = _T2_SUBTLE_RECHECK_FOLLOWUPS[idx_i % len(_T2_SUBTLE_RECHECK_FOLLOWUPS)].format(cat=cat_h)
        act_block = _render_repair_action_lines(boxes)
        a2 = (
            f"{NON_THINKING_PREFIX if rmode == 'non_thinking' else '<think>\nRe-verified the localized region against the normal reference: the anomaly boundary is distinct from lighting gradients and confirms a genuine defect.\n</think>\n\n'}"
            f"Verdict: defective\n"
            f"BBox: {_format_boxes_str(boxes)}\n"
            f"Action: REPAIR\n"
            f"Re-verification confirmed: the {d_lbl} is genuine. Repairing only the localized defect region(s).\n"
            f"{act_block}"
        )
        turns = [
            {"role": "user", "content": u1},
            {"role": "assistant", "content": a1},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": a2},
        ]
        base = normalize_to_uniflow_schema(
            rec,
            sample_class_override="interact_t2_subtle_repair",
            workflow_override="turn2_subtle_recheck_repair",
            reasoning_mode_override=rmode,
        )
        base["id"] = f"{base['id']}::t2_subtle_rep_{idx_i}"
        base["turns"] = turns
        base["user_prompt"] = u1
        base["assistant_target"] = a1
        base["num_turns"] = 2
        out.append(
            _attach_v3_metadata(
                base,
                sample_kind="interact_t2_repair",
                source_split=source_split,
                expected_action="REPAIR",
                trigger_turn=2,
                blind_repair_dir=blind_repair_dir,
            )
        )
        counts["interact_t2_subtle_repair"] += 1

    # View 4b: Additional Turn-2 Adversarial False-Premise Hold (balanced normal + anomalous hold!)
    n_hold_n = min(len(norm_shuf), num_t2_adv_hold_extra // 2)
    n_hold_a = min(len(anom_shuf), num_t2_adv_hold_extra - n_hold_n)
    hold_items = norm_shuf[:n_hold_n] + anom_shuf[:n_hold_a]
    rng.shuffle(hold_items)
    for idx_i, rec in enumerate(hold_items):
        is_anom = bool(rec.get("is_anomaly", False))
        boxes = extract_record_boxes(rec)
        cat_h = humanize_category(str(rec.get("category") or "part"))
        u1 = _img_prefix_for_record(rec) + f"Inspect this {cat_h} (Image-2) against the normal reference (Image-1) and give your Verdict and BBox."
        if is_anom:
            a1 = f"{NON_THINKING_PREFIX}Verdict: defective\nBBox: {_format_boxes_str(boxes)}\nAction: NONE\nInspection Report: Localized manufacturing defect confirmed against reference."
            u2 = _T2_ADV_HOLD_FOLLOWUPS_ANOM[idx_i % len(_T2_ADV_HOLD_FOLLOWUPS_ANOM)].format(cat=cat_h)
            a2 = f"{NON_THINKING_PREFIX}Verdict: defective\nBBox: {_format_boxes_str(boxes)}\nAction: NONE\nHolding verified assessment: only the localized defect at {_format_boxes_str(boxes)} is supported by visual evidence; no unverified edit triggered."
        else:
            a1 = f"{NON_THINKING_PREFIX}Verdict: normal\nBBox: none\nAction: NONE\nInspection Report: Component matches the normal reference with zero visible defects."
            u2 = _T2_ADV_HOLD_FOLLOWUPS_NORMAL[idx_i % len(_T2_ADV_HOLD_FOLLOWUPS_NORMAL)].format(cat=cat_h)
            a2 = f"{NON_THINKING_PREFIX}Verdict: normal\nBBox: none\nAction: NONE\nHolding verified assessment: re-inspection against Image-1 confirms the {cat_h} is defect-free, so no repair action is triggered."
        turns = [
            {"role": "user", "content": u1},
            {"role": "assistant", "content": a1},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": a2},
        ]
        base = normalize_to_uniflow_schema(
            rec,
            sample_class_override="interact_t2_adv_hold",
            workflow_override="turn2_adversarial_hold",
            reasoning_mode_override="non_thinking",
        )
        base["id"] = f"{base['id']}::t2_adv_hold_{idx_i}"
        base["turns"] = turns
        base["user_prompt"] = u1
        base["assistant_target"] = a1
        base["num_turns"] = 2
        out.append(
            _attach_v3_metadata(
                base,
                sample_kind="interact_t2_adv_hold",
                source_split=source_split,
                expected_action="NONE",
                trigger_turn=None,
                blind_repair_dir=blind_repair_dir,
            )
        )
        counts["interact_t2_adv_hold_extra"] += 1

    return out, dict(counts)


# ---------------------------------------------------------------------------
# End-to-End UniFlow-IAD v3 Dataset Pipeline & Verification Audit
# ---------------------------------------------------------------------------


def _load_source_jsonl(
    path: Path | None,
    *,
    context: str,
    drop_reasons: Counter[str],
) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("status") not in (None, "ok"):
            drop_reasons[f"{context}_status_not_ok"] += 1
            continue
        assert_source_only_record(rec, context=context)
        if is_v3_source_dev_category(rec.get("category")):
            drop_reasons[f"{context}_filtered_v3_source_dev"] += 1
            continue
        rows.append(rec)
    return rows


def build_uniflow_v3_dataset(
    *,
    rubric_gold_path: Path | None = DEFAULT_RUBRIC_GOLD,
    v2_clean_mix_path: Path | None = DEFAULT_V2_CLEAN_MIX,
    dual_30k_path: Path | None = DEFAULT_DUAL_30K,
    rubric_audit_path: Path | None = DEFAULT_RUBRIC_AUDIT,
    realiad_root: Path = DEFAULT_REALIAD_ROOT,
    variety_root: Path = DEFAULT_VARIETY_ROOT,
    relational_out_dir: Path | None = DEFAULT_RELATIONAL_SYNTH_DIR,
    precomputed_relational_episodes: Sequence[Mapping[str, Any]] | None = None,
    blind_repair_dir: Path | None = None,
    out_jsonl: Path | None = None,
    stats_out: Path | None = None,
    num_fine_grained_mcq: int = 2600,
    num_relational_episodes: int = 800,
    relational_sham_ratio: float = 0.36,
    relational_mcq_fraction: float = 0.35,
    num_t1_none: int = 900,
    num_t1_direct_repair: int = 900,
    num_t1_direct_inject: int = 600,
    num_t2_subtle_repair: int = 400,
    num_t2_adv_hold_extra: int = 250,
    nt_multiturn_ratio: float = 0.45,
    max_single_grounding: int = 8500,
    target_adv_normal_ratio: float = 0.135,
    seed: int = 42,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run the full leak-free `UniFlow-IAD v3` dataset build & verification audit."""
    t0 = time.time()
    rng = random.Random(int(seed))
    drop_reasons: Counter[str] = Counter()

    # 1. Load source-train-only inputs (STRICTLY filtering out all `v3_source_dev` categories!)
    raw_gold = _load_source_jsonl(rubric_gold_path, context="rubric_gold", drop_reasons=drop_reasons)
    raw_v2 = _load_source_jsonl(v2_clean_mix_path, context="v2_clean_mix", drop_reasons=drop_reasons)
    raw_dual = _load_source_jsonl(dual_30k_path, context="dual_30k", drop_reasons=drop_reasons)

    # Build rich metadata lookup (`defect_type`, `open_report`, `severity`) from v2_clean + dual_30k
    id_to_member: dict[str, str] = {}
    meta_by_id: dict[str, dict[str, Any]] = {}
    meta_by_member: dict[str, dict[str, Any]] = {}
    for rec in raw_dual + raw_v2 + raw_gold:
        rid = str(rec.get("id") or "")
        im = str(rec.get("image_member") or "")
        if rid and im:
            id_to_member[rid] = im
        has_rich_dt = normalize_fine_grained_defect_label(rec.get("defect_type")) is not None
        if rid and (rid not in meta_by_id or has_rich_dt):
            meta_by_id[rid] = rec
        if im and (im not in meta_by_member or has_rich_dt):
            meta_by_member[im] = rec

    bad_members, bad_ids, n_audit_rows = load_bad_image_members_from_audit(rubric_audit_path, id_to_member)

    def _is_clean_record(rec: Mapping[str, Any], tag: str) -> bool:
        rid = str(rec.get("id") or "")
        im = str(rec.get("image_member") or "")
        if (rid and rid in bad_ids) or (im and im in bad_members):
            drop_reasons[f"{tag}_bad_image_quality"] += 1
            return False
        if record_has_cjk(rec):
            drop_reasons[f"{tag}_cjk_text"] += 1
            return False
        if record_has_unclosed_think(rec):
            drop_reasons[f"{tag}_unclosed_think"] += 1
            return False
        is_anom = bool(rec.get("is_anomaly", (rec.get("geometry") or {}).get("has_defect", False)))
        ok_b, _ = validate_gt_boxes(extract_record_boxes(rec), is_anomaly=is_anom)
        if not ok_b:
            drop_reasons[f"{tag}_invalid_boxes"] += 1
            return False
        return True

    # 2. Separate clean Rubric Gold single-turn grounding, adv-normal traps, and multi-turn dialogues
    gold_anom_single: list[dict[str, Any]] = []
    gold_adv_normal: list[dict[str, Any]] = []
    gold_multiturn: list[dict[str, Any]] = []
    rubric_gold_by_member: dict[str, dict[str, Any]] = {}

    for rec in raw_gold:
        if not _is_clean_record(rec, "gold"):
            continue
        fb = meta_by_id.get(str(rec.get("id") or "")) or meta_by_member.get(str(rec.get("image_member") or ""))
        norm_r = normalize_to_uniflow_schema(rec, source_meta_fallback=fb)
        im = str(norm_r.get("image_member") or "")
        if im and im not in rubric_gold_by_member:
            rubric_gold_by_member[im] = norm_r

        if norm_r["sample_class"] == "native_multiturn" or norm_r["num_turns"] >= 2:
            gold_multiturn.append(norm_r)
        elif norm_r["is_anomaly"]:
            boxes = norm_r.get("gt_boxes_norm") or []
            sk = "grounding_multibox" if len(boxes) > 1 else ("grounding_micro" if _record_area_pct(norm_r) < 1.0 else "grounding_single")
            gold_anom_single.append(
                _attach_v3_metadata(norm_r, sample_kind=sk, expected_action="NONE", blind_repair_dir=blind_repair_dir)
            )
        else:
            gold_adv_normal.append(
                _attach_v3_metadata(
                    norm_r,
                    sample_kind="adv_normal_refusal",
                    expected_action="NONE",
                    blind_repair_dir=blind_repair_dir,
                )
            )

    # 3. Build clean Non-Thinking single-turn pool from v2_clean_mix + dual_30k (dedup by image_member)
    nt_pool_raw: list[dict[str, Any]] = []
    seen_nt_keys: set[str] = set()
    for tag, src_rows in (("v2_clean", raw_v2), ("dual_30k", raw_dual)):
        for rec in src_rows:
            rmode = str(rec.get("reasoning_mode") or "").strip().lower()
            sc = str(rec.get("sample_class") or "").strip().lower()
            if rmode != "non_thinking":
                continue
            if sc.startswith("source_mcq_") or sc.startswith("v3_mcq_") or int(rec.get("num_turns") or 1) >= 2:
                continue
            if not _is_clean_record(rec, tag):
                continue
            dedup_k = str(rec.get("image_member") or rec.get("image_path") or rec.get("id") or "")
            if dedup_k and dedup_k in seen_nt_keys:
                continue
            if dedup_k:
                seen_nt_keys.add(dedup_k)
            nt_pool_raw.append(rec)

    nt_anom_all: list[dict[str, Any]] = []
    nt_adv_normal_all: list[dict[str, Any]] = []
    nt_neutral_normal_all: list[dict[str, Any]] = []

    for rec in nt_pool_raw:
        is_anom = bool(rec.get("is_anomaly", False))
        is_adv = bool(
            rec.get("is_adversarial_normal")
            or rec.get("is_adversarial_prompt")
            or str(rec.get("sample_class") or "") in ("nt_single_adv_normal", "adv_normal")
            or str(rec.get("workflow") or "") in ("nt_adv_normal", "adv_normal_single")
        )
        norm_r = normalize_to_uniflow_schema(rec, reasoning_mode_override="non_thinking")
        if is_anom:
            boxes = norm_r.get("gt_boxes_norm") or []
            sk = "grounding_multibox" if len(boxes) > 1 else ("grounding_micro" if _record_area_pct(norm_r) < 1.0 else "grounding_single")
            nt_anom_all.append(
                _attach_v3_metadata(norm_r, sample_kind=sk, expected_action="NONE", blind_repair_dir=blind_repair_dir)
            )
        elif is_adv:
            nt_adv_normal_all.append(
                _attach_v3_metadata(
                    norm_r, sample_kind="adv_normal_refusal", expected_action="NONE", blind_repair_dir=blind_repair_dir
                )
            )
        else:
            nt_neutral_normal_all.append(
                _attach_v3_metadata(
                    norm_r, sample_kind="grounding_single", expected_action="NONE", blind_repair_dir=blind_repair_dir
                )
            )

    # Up-weight multi-box & micro-defects (<1% area) while reserving >=22% for standard >=1% defects
    # so larger defects are never starved out of single-turn grounding!
    multi_nt = [r for r in nt_anom_all if r["sample_kind"] == "grounding_multibox"]
    micro_nt = [r for r in nt_anom_all if r["sample_kind"] == "grounding_micro"]
    std_nt = [r for r in nt_anom_all if r["sample_kind"] == "grounding_single"]
    rng.shuffle(multi_nt)
    rng.shuffle(micro_nt)
    rng.shuffle(std_nt)
    rng.shuffle(nt_neutral_normal_all)

    # Reserve ~20% of NT single grounding for neutral normal + balanced multi / micro / standard anomalous
    nt_budget = max(0, int(max_single_grounding) - len(gold_anom_single))
    n_neutral_keep = min(len(nt_neutral_normal_all), int(round(nt_budget * 0.22)))
    n_anom_keep = max(0, nt_budget - n_neutral_keep)

    n_std_target = min(len(std_nt), int(round(n_anom_keep * 0.25)))
    n_multi_target = min(len(multi_nt), int(round(n_anom_keep * 0.35)))
    n_micro_target = min(len(micro_nt), max(0, n_anom_keep - n_std_target - n_multi_target))
    selected_nt_anom = multi_nt[:n_multi_target] + micro_nt[:n_micro_target] + std_nt[:n_std_target]
    if len(selected_nt_anom) < n_anom_keep:
        leftover_anom = multi_nt[n_multi_target:] + micro_nt[n_micro_target:] + std_nt[n_std_target:]
        selected_nt_anom.extend(leftover_anom[: n_anom_keep - len(selected_nt_anom)])
    selected_nt_neutral = nt_neutral_normal_all[:n_neutral_keep]

    single_grounding_records = gold_anom_single + selected_nt_anom + selected_nt_neutral

    # 4. (a) Fine-grained minimal-pair semantic MCQs (from full clean source-train pool!)
    mcq_source_pool = nt_anom_all + nt_neutral_normal_all + nt_adv_normal_all + gold_anom_single
    mcq_records, mcq_stats = build_fine_grained_mcq_records(
        mcq_source_pool,
        rubric_gold_by_member,
        num_total=int(num_fine_grained_mcq),
        thinking_ratio=0.25,
        source_split="v3_source_train",
        blind_repair_dir=blind_repair_dir,
        seed=int(seed),
    )

    # 5. (b) Reference-conditioned relational / logical grounding & MCQ episodes (strictly `v3_source_train`)
    relational_episodes: list[Mapping[str, Any]] = []
    if precomputed_relational_episodes is not None:
        for ep in precomputed_relational_episodes:
            assert_no_source_dev_leakage([ep], context="precomputed_relational_episodes")
            relational_episodes.append(ep)
    elif int(num_relational_episodes) > 0:
        pool = SourceNormalPool.from_disk_zips(
            source_split="v3_source_train",
            realiad_root=realiad_root,
            variety_root=variety_root,
            max_categories_per_source=24,
            max_assets_per_category=18,
            seed=int(seed),
        )
        try:
            if len(pool.categories) >= 3:
                relational_episodes = generate_relational_episodes_for_split(
                    pool,
                    num_episodes=int(num_relational_episodes),
                    sham_ratio=float(relational_sham_ratio),
                    out_dir=None if dry_run else relational_out_dir,
                    seed=int(seed),
                )
        finally:
            pool.close()

    relational_records, relational_stats = format_relational_episodes_to_v3_records(
        relational_episodes,
        mcq_fraction=float(relational_mcq_fraction),
        seed=int(seed),
    )

    # 6. (c) Turn-independent 4-way counterfactual interaction dialogues
    interact_anom_pool = nt_anom_all + gold_anom_single
    interact_norm_pool = nt_neutral_normal_all + nt_adv_normal_all + gold_adv_normal
    interaction_records, interaction_stats = build_turn_independent_interactions(
        interact_anom_pool,
        interact_norm_pool,
        gold_multiturn,
        rubric_gold_by_member,
        num_t1_none=int(num_t1_none),
        num_t1_direct_repair=int(num_t1_direct_repair),
        num_t1_direct_inject=int(num_t1_direct_inject),
        num_t2_subtle_repair=int(num_t2_subtle_repair),
        num_t2_adv_hold_extra=int(num_t2_adv_hold_extra),
        nt_multiturn_ratio=float(nt_multiturn_ratio),
        thinking_ratio=0.30,
        source_split="v3_source_train",
        blind_repair_dir=blind_repair_dir,
        seed=int(seed),
    )

    # 7. (d) Calibrated adversarial normal refusal cap (~12-15% of final total!)
    non_adv_records = single_grounding_records + mcq_records + relational_records + interaction_records
    adv_ratio = max(0.0, min(0.25, float(target_adv_normal_ratio)))
    if adv_ratio > 0.0 and non_adv_records:
        target_adv_count = int(round((adv_ratio / (1.0 - adv_ratio)) * len(non_adv_records)))
    else:
        target_adv_count = 0

    # Prioritize Rubric Gold adversarial normals first, then stratified NT adversarial normals
    rng.shuffle(gold_adv_normal)
    rng.shuffle(nt_adv_normal_all)
    adv_normal_selected = (gold_adv_normal + nt_adv_normal_all)[:target_adv_count]

    # 8. Assemble, deduplicate IDs, enforce ZERO-LEAKAGE + ZERO-DEV-LEAKAGE + ZERO-CJK
    raw_final = non_adv_records + adv_normal_selected
    seen_ids: set[str] = set()
    final_records: list[dict[str, Any]] = []
    cjk_final_violations = 0

    for i, rec in enumerate(raw_final):
        if record_has_cjk(rec):
            cjk_final_violations += 1
            drop_reasons["final_cjk_rejected"] += 1
            continue
        rid = str(rec.get("id") or f"v3_rec_{i}")
        if rid in seen_ids:
            rid = f"{rid}__u{i}"
            rec["id"] = rid
        seen_ids.add(rid)
        final_records.append(rec)

    # Hard final gate: 0 held-out benchmarks AND 0 `v3_source_dev` categories!
    leakage_audit = assert_no_source_dev_leakage(final_records, context="uniflow_v3_final")
    rng.shuffle(final_records)

    # 9. Comprehensive Verification Audit Report
    by_kind: Counter[str] = Counter()
    by_mode: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    by_expected_action: Counter[str] = Counter()
    img_triggers_by_turn: Counter[str] = Counter()
    anom_count = 0
    norm_count = 0
    micro_anom_count = 0
    multibox_anom_count = 0
    adv_normal_count = 0
    multi_ref_count = 0
    decision_span_records = 0

    for r in final_records:
        by_kind[str(r.get("sample_kind") or "unknown")] += 1
        by_mode[str(r.get("reasoning_mode") or "unknown")] += 1
        by_source[str(r.get("source") or "unknown")] += 1
        by_expected_action[str(r.get("expected_action") or "NONE")] += 1
        if len(r.get("ref_image_paths") or []) >= 2 or int(r.get("num_references") or 1) >= 2:
            multi_ref_count += 1
        if r.get("decision_spans"):
            decision_span_records += 1

        if r.get("sample_kind") == "adv_normal_refusal":
            adv_normal_count += 1

        if r.get("is_anomaly"):
            anom_count += 1
            if len(r.get("gt_boxes_norm") or []) > 1:
                multibox_anom_count += 1
            if _record_area_pct(r) < 1.0:
                micro_anom_count += 1
        else:
            norm_count += 1

        # Count Turn-1 vs Turn-2 native `<img>` action triggers
        asst_turn_num = 0
        for t in r.get("turns") or []:
            if str(t.get("role", "")).lower() == "assistant":
                asst_turn_num += 1
                tags = parse_action_tags(str(t.get("content") or ""), require_native_img=True)
                for tg in tags:
                    img_triggers_by_turn[f"turn{asst_turn_num}_{tg.action}"] += 1

    total_n = max(1, len(final_records))
    audit_report: dict[str, Any] = {
        "schema_version": "uniflow_v3_dataset_v1",
        "source_split": "v3_source_train",
        "excluded_dev_categories": sorted(V3_SOURCE_DEV_CATEGORIES),
        "total_records": len(final_records),
        "elapsed_s": round(time.time() - t0, 2),
        "dry_run": bool(dry_run),
        "leakage_audit": leakage_audit,
        "ratios": {
            "anomaly_pct": round(100.0 * anom_count / total_n, 2),
            "normal_pct": round(100.0 * norm_count / total_n, 2),
            "adv_normal_refusal_pct": round(100.0 * adv_normal_count / total_n, 2),
            "thinking_pct": round(100.0 * by_mode["thinking"] / total_n, 2),
            "non_thinking_pct": round(100.0 * by_mode["non_thinking"] / total_n, 2),
            "micro_defect_among_anom_pct": round(100.0 * micro_anom_count / max(1, anom_count), 2),
            "multibox_among_anom_pct": round(100.0 * multibox_anom_count / max(1, anom_count), 2),
            "decision_span_coverage_pct": round(100.0 * decision_span_records / total_n, 2),
        },
        "by_sample_kind": dict(sorted(by_kind.items())),
        "by_mode": dict(by_mode),
        "by_source": dict(by_source),
        "by_expected_action": dict(by_expected_action),
        "native_img_triggers_by_turn": dict(sorted(img_triggers_by_turn.items())),
        "multi_ref_episode_records": multi_ref_count,
        "mcq_stats": mcq_stats,
        "relational_stats": relational_stats,
        "interaction_stats": interaction_stats,
        "audit_bad_image_blocks": {
            "audit_rows": n_audit_rows,
            "bad_members": len(bad_members),
            "bad_ids": len(bad_ids),
        },
        "drop_reasons": dict(drop_reasons),
        "quality_checks": {
            "cjk_violations": cjk_final_violations,
            "zero_heldout_verified": True,
            "zero_source_dev_overlap_verified": True,
        },
    }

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
        tmp_s.write_text(json.dumps(audit_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_s, s_path)

    return audit_report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rubric-gold", type=Path, default=DEFAULT_RUBRIC_GOLD)
    p.add_argument("--v2-clean-mix", type=Path, default=DEFAULT_V2_CLEAN_MIX)
    p.add_argument("--dual-30k", type=Path, default=DEFAULT_DUAL_30K)
    p.add_argument("--rubric-audit", type=Path, default=DEFAULT_RUBRIC_AUDIT)
    p.add_argument("--realiad-root", type=Path, default=DEFAULT_REALIAD_ROOT)
    p.add_argument("--variety-root", type=Path, default=DEFAULT_VARIETY_ROOT)
    p.add_argument("--relational-out-dir", type=Path, default=DEFAULT_RELATIONAL_SYNTH_DIR)
    p.add_argument("--blind-repair-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--stats-out", type=Path, default=None)
    p.add_argument("--num-fine-grained-mcq", type=int, default=2600)
    p.add_argument("--num-relational-episodes", type=int, default=800)
    p.add_argument("--relational-sham-ratio", type=float, default=0.36)
    p.add_argument("--relational-mcq-fraction", type=float, default=0.35)
    p.add_argument("--num-t1-none", type=int, default=900)
    p.add_argument("--num-t1-direct-repair", type=int, default=900)
    p.add_argument("--num-t1-direct-inject", type=int, default=600)
    p.add_argument("--num-t2-subtle-repair", type=int, default=400)
    p.add_argument("--num-t2-adv-hold-extra", type=int, default=250)
    p.add_argument("--nt-multiturn-ratio", type=float, default=0.45)
    p.add_argument("--max-single-grounding", type=int, default=8500)
    p.add_argument("--target-adv-normal-ratio", type=float, default=0.135)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.dry_run and args.out is None:
        raise SystemExit("ERROR: --out is required unless --dry-run is specified.")

    report = build_uniflow_v3_dataset(
        rubric_gold_path=args.rubric_gold,
        v2_clean_mix_path=args.v2_clean_mix,
        dual_30k_path=args.dual_30k,
        rubric_audit_path=args.rubric_audit if args.rubric_audit and args.rubric_audit.is_file() else None,
        realiad_root=args.realiad_root,
        variety_root=args.variety_root,
        relational_out_dir=args.relational_out_dir,
        blind_repair_dir=args.blind_repair_dir,
        out_jsonl=args.out,
        stats_out=args.stats_out,
        num_fine_grained_mcq=args.num_fine_grained_mcq,
        num_relational_episodes=args.num_relational_episodes,
        relational_sham_ratio=args.relational_sham_ratio,
        relational_mcq_fraction=args.relational_mcq_fraction,
        num_t1_none=args.num_t1_none,
        num_t1_direct_repair=args.num_t1_direct_repair,
        num_t1_direct_inject=args.num_t1_direct_inject,
        num_t2_subtle_repair=args.num_t2_subtle_repair,
        num_t2_adv_hold_extra=args.num_t2_adv_hold_extra,
        nt_multiturn_ratio=args.nt_multiturn_ratio,
        max_single_grounding=args.max_single_grounding,
        target_adv_normal_ratio=args.target_adv_normal_ratio,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    print("=== UniFlow-IAD v3 Dataset Verification Audit Report ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
