#!/usr/bin/env python3
"""Privileged-Oracle DeepSeek Hard-Case Deep-Thinking & Multi-Turn Interactive Data Synthesizer.

Synthesizes ultra-high-signal source-domain (190 categories: Real-IAD + Real-IAD_Variety)
training trajectories that surpass DeepSeek's blind IAD ceiling by injecting privileged ground-truth
Oracle facts (exact multi-instance boxes, geometry/aspect morphology, defect class, Stage-1 CGF
field peak & distractor hotspot, normal/anomaly polarity) while enforcing strict first-person
visual-inspector narration with zero Oracle keyword leakage.

Outputs two complementary formats (zero preset task flags exposed to the student model):
  (a) Deep-Thinking Single-Turn (`mode="deep_single_turn"`):
        220–480 token non-template closed `<think>...</think>` reasoning covering quadrant scan,
        reference comparison, specular glare/false-peak rejection, per-instance box counting,
        functional-criticality severity grading, and process root cause.
  (b) 2–3 Turn Interactive Composite Dialogues (`mode="multi_turn"`):
        1. `followup_challenge`: Turn 1 diagnosis -> Turn 2 glare/adversarial flip/severity probe.
        2. `localize_to_repair`: Turn 1 defect localization -> Turn 2 natural-language targeted
           repair triggering SenseNova native `<img>` (token ID `151670`) right after a compact
           parameter line: `[ACTION: REPAIR | region_id=1 | bbox=[x1, y1, x2, y2]]\n<img>`.
        3. `verify_normal_to_inject`: Turn 1 normal verification + material analysis -> Turn 2
           context-aware defect synthesis triggering SenseNova native `<img>` right after:
           `[ACTION: INJECT | bbox=[x1, y1, x2, y2] | desc="..."]\n<img>`.

Every generated record must pass strict programmatic Rejection Sampling before being saved:
  1. Zero hits against the Oracle-leakage regex blacklist.
  2. Strictly closed `<think>...</think>` within the configured token budget.
  3. Anomalous localization: exact instance count match AND `union_iou >= 0.90`;
     Normal samples: `refused=True` AND 0 predicted boxes.
  4. Valid multi-turn dialogue schema and verified action-tag syntax/geometry.

Uses local `VLMClient` (configured via --url and --model);
never prints or hardcodes API credentials. Supports `--resume`, `--workers 24`, `--max-samples 20`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import re
import threading
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image

from iadu.data.lineage import is_heldout
from iadu.data.vlm_client import DEFAULT_MODEL, DEFAULT_URL, VLMClient, extract_json, image_block
from iadu.eval.open_bench import (
    assert_heldout_allowed,
    extract_bboxes,
    has_unclosed_think,
    rasterized_union_iou,
    score_normal_refusal,
    strip_think_tags,
)


DEFAULT_IN_JSONL = Path("work/counterfactual_iad/groundiad_30k_dual_multibox.jsonl")
DEFAULT_CF_EVIDENCE_DIR = Path("work/cf_evidence_30k")
DEFAULT_REALIAD_ROOT = Path("data/datasets/Real-IAD")
DEFAULT_VARIETY_ROOT = Path("data/datasets/Real-IAD_Variety")


# ---------------------------------------------------------------------------
# 1. Oracle Leakage Blacklist & Native Action Tag Grammar
# ---------------------------------------------------------------------------

ORACLE_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bground[\s_-]*truth\b", re.IGNORECASE),
    re.compile(r"\bgt[\s_-]*(?:mask|box|boxes|bbox|label|coord|coordinates)\b", re.IGNORECASE),
    re.compile(r"\bbinary\s+mask\b", re.IGNORECASE),
    re.compile(r"\boracle\b", re.IGNORECASE),
    re.compile(r"\bmetadata\b", re.IGNORECASE),
    re.compile(r"\bprivileged\b", re.IGNORECASE),
    re.compile(r"\bfact\s+sheet\b", re.IGNORECASE),
    re.compile(r"\b(?:objective\s+)?pixel\s+facts?\b", re.IGNORECASE),
    re.compile(r"\bfact[\s_-]*id\b", re.IGNORECASE),
    re.compile(r"\b(?:fact|region|entry|item)\s+F[0-9]\b", re.IGNORECASE),
    re.compile(r"\bdelta[\s_-]*[ELab]\b"),
    re.compile(r"Δ\s*[ELab]\b"),
    re.compile(r"\bcontrast[\s_-]*ratio\b", re.IGNORECASE),
    re.compile(r"\bgrad(?:ient)?[\s_-]*energy[\s_-]*ratio\b", re.IGNORECASE),
    re.compile(r"\bmask[\s_-]*source\b", re.IGNORECASE),
    re.compile(r"\bstage[\s_-]*1[\s_-]*(?:field[\s_-]*peak|hotspot[\s_-]*quadrant)\b", re.IGNORECASE),
    re.compile(r"\b(?:given|provided|supplied)\s+(?:coordinates?|bboxes?|bounding\s+box(?:es)?|labels?|masks?)\b", re.IGNORECASE),
    re.compile(r"\bannotation\s+(?:file|record|json|mask)\b", re.IGNORECASE),
    re.compile(r"\bjson\s+(?:field|record|input|metadata)\b", re.IGNORECASE),
    re.compile(r"\bas\s+(?:given|provided|stated|specified)\s+in\s+the\s+(?:prompt|notes|facts|metadata|oracle)\b", re.IGNORECASE),
    re.compile(r"\blabel(?:ed)?\s+as\s+(?:normal|defective|anomalous)\s+in\b", re.IGNORECASE),
)

SENSENOVA_NATIVE_IMG_TOKEN = "<img>"
SENSENOVA_NATIVE_IMG_TOKEN_ID = 151670

_THINK_INNER_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
_LEGACY_XML_ACTION_RE = re.compile(r"<\s*(?:GEN_REPAIR|GEN_INJECT)\b", re.IGNORECASE)
# Matches compact constrained parameter line `[ACTION: REPAIR|INJECT | ...]` (greedy to outer `]`) with optional trailing native `<img>`
_ACTION_LINE_RE = re.compile(
    r"\[\s*ACTION\s*:\s*(REPAIR|INJECT)\s*\|([^\n\r]*)\](?:\s*(<img>))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ActionTag:
    action: str  # "REPAIR" | "INJECT"
    target_boxes_norm: tuple[tuple[float, float, float, float], ...]
    instruction: str  # `desc` / `instruction` string
    raw: str
    region_id: str | None = None
    has_native_img_trigger: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "region_id": self.region_id,
            "target_boxes_norm": [list(b) for b in self.target_boxes_norm],
            "desc": self.instruction,
            "instruction": self.instruction,
            "has_native_img_trigger": bool(self.has_native_img_trigger),
            "native_trigger_token": SENSENOVA_NATIVE_IMG_TOKEN if self.has_native_img_trigger else None,
            "native_trigger_token_id": SENSENOVA_NATIVE_IMG_TOKEN_ID if self.has_native_img_trigger else None,
            "raw": self.raw,
        }


def detect_oracle_leakage(text: str) -> list[str]:
    """Return matched forbidden oracle-leakage phrases (empty list == clean)."""
    if not text:
        return []
    hits: list[str] = []
    for pat in ORACLE_LEAK_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0))
    return hits


def estimate_token_count(text: str) -> int:
    """Deterministic Qwen3-BPE-like token count estimator."""
    if not text:
        return 0
    return len(re.findall(r"\d+\.\d+|\d+|[A-Za-z_]+|[^\sA-Za-z0-9_]", text))


def extract_think_inner(text: str) -> str | None:
    """Return concatenated inner text of closed `<think>...</think>` blocks, or None if missing/unclosed."""
    if not text or has_unclosed_think(text):
        return None
    matches = _THINK_INNER_RE.findall(text)
    if not matches:
        return None
    return "\n".join(m.strip() for m in matches).strip()


def has_legacy_xml_action_tags(text: str) -> bool:
    """Return True if deprecated custom XML `<GEN_REPAIR>` / `<GEN_INJECT>` tags appear."""
    return bool(_LEGACY_XML_ACTION_RE.search(text or ""))


def strip_action_tags(text: str) -> str:
    """Remove `[ACTION: REPAIR|INJECT | ...]` + trailing native `<img>` blocks so diagnostic BBox/refusal scoring ignores synthesis boxes."""
    if not text:
        return ""
    cleaned = _ACTION_LINE_RE.sub("", text)
    return cleaned.strip()


def _parse_pipe_params(body: str) -> dict[str, str]:
    """Parse pipe-delimited `key=value` fields inside `[ACTION: TYPE | k1=v1 | k2="v2"]`."""
    params: dict[str, str] = {}
    for seg in body.split("|"):
        seg = seg.strip()
        if not seg or "=" not in seg:
            continue
        k, v = seg.split("=", 1)
        key = k.strip().lower()
        val = v.strip()
        if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
            val = val[1:-1].strip()
        params[key] = val
    return params


def parse_action_tags(text: str, require_native_img: bool = True) -> list[ActionTag]:
    """Parse SenseNova native-`<img>` interactive action triggers from finalized text.

    Protocol (Round-2 3/3 unanimous):
      - `[ACTION: REPAIR | region_id=1 | bbox=[x1, y1, x2, y2]]\n<img>`
      - `[ACTION: INJECT | bbox=[x1, y1, x2, y2] | desc="..."]\n<img>`
    where `<img>` is SenseNova's native generation trigger (token ID `151670`).
    Deprecated custom XML `<GEN_REPAIR>` / `<GEN_INJECT>` tags are NOT parsed.
    """
    cleaned = strip_think_tags(text or "")
    tags: list[ActionTag] = []
    for m in _ACTION_LINE_RE.finditer(cleaned):
        action = m.group(1).upper()
        body = m.group(2) or ""
        has_img = bool(m.group(3))
        if require_native_img and not has_img:
            continue
        params = _parse_pipe_params(body)
        raw_bbox = params.get("bbox") or params.get("target_bbox") or ""
        boxes = tuple(tuple(b) for b in extract_bboxes(raw_bbox))
        desc = params.get("desc") or params.get("instruction") or params.get("prompt") or ""
        region_id = params.get("region_id") or None
        tags.append(
            ActionTag(
                action=action,
                target_boxes_norm=boxes,
                instruction=desc,
                raw=m.group(0),
                region_id=region_id,
                has_native_img_trigger=has_img,
            )
        )
    return tags


# ---------------------------------------------------------------------------
# 2. Source-Only Guard, Stage-1 Field Facts & Hard-Case Priority Sampling
# ---------------------------------------------------------------------------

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
        raise PermissionError(f"REFUSED: record {record.get('id', '<unknown>')} touches a held-out benchmark!")


def _box_quadrant(box: Sequence[float]) -> str:
    cx = 0.5 * (float(box[0]) + float(box[2]))
    cy = 0.5 * (float(box[1]) + float(box[3]))
    row = "top" if cy < 1.0 / 3.0 else ("bottom" if cy > 2.0 / 3.0 else "middle")
    col = "left" if cx < 1.0 / 3.0 else ("right" if cx > 2.0 / 3.0 else "center")
    return "center" if (row == "middle" and col == "center") else f"{row}-{col}"


def _rgb_to_cie_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB `[H, W, 3]` to true CIE Lab float32 (`L* in [0,100]`, `a*, b* in [-128,127]`)."""
    lab_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = np.empty_like(lab_u8)
    lab[..., 0] = lab_u8[..., 0] * (100.0 / 255.0)
    lab[..., 1] = lab_u8[..., 1] - 128.0
    lab[..., 2] = lab_u8[..., 2] - 128.0
    return lab


def check_image_and_mask_quality(
    query_img: Image.Image,
    ref_img: Image.Image | None = None,
    mask_arr: np.ndarray | None = None,
    gt_boxes_norm: Sequence[Sequence[float]] = (),
    is_anomaly: bool = False,
    min_std: float = 5.0,
    min_mean: float = 3.0,
    max_mean: float = 252.0,
    max_mask_area_frac: float = 0.85,
) -> tuple[bool, list[str]]:
    """Pre-API quality gate: reject all-black/all-white/flat corrupt images and full-frame `[0,0,1,1]` masks."""
    reasons: list[str] = []
    q_arr = np.asarray(query_img.convert("RGB"), dtype=np.float32)
    q_mean = float(q_arr.mean())
    q_std = float(q_arr.std())
    if q_std < min_std or q_mean < min_mean or q_mean > max_mean:
        reasons.append(f"corrupt_query_image:mean={q_mean:.1f},std={q_std:.1f}")

    if ref_img is not None:
        r_arr = np.asarray(ref_img.convert("RGB"), dtype=np.float32)
        r_mean = float(r_arr.mean())
        r_std = float(r_arr.std())
        if r_std < min_std or r_mean < min_mean or r_mean > max_mean:
            reasons.append(f"corrupt_ref_image:mean={r_mean:.1f},std={r_std:.1f}")

    if is_anomaly:
        if mask_arr is not None:
            m = np.asarray(mask_arr)
            if m.ndim == 3:
                m = m[..., 0]
            frac = float((m > 127).mean()) if m.size else 0.0
            if frac > max_mask_area_frac:
                reasons.append(f"full_frame_mask:area_frac={frac:.3f}>{max_mask_area_frac}")
        for b in gt_boxes_norm:
            if len(b) == 4:
                b_area = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
                if b_area > max_mask_area_frac:
                    reasons.append(f"full_frame_bbox:area={b_area:.3f}>{max_mask_area_frac}")
                    break

    return (len(reasons) == 0), reasons


_HEAVY_DARK_FABRICATION_RE = re.compile(
    r"\b(?:brownish[\s-]*black|charred|scorched|blackened|deep\s+black|jet\s+black|pitch\s+black|"
    r"carbonized|burnt\s+(?:spot|mark|stain|patch|residue|area)|soot(?:y)?|tar[\s-]*like)\b",
    re.IGNORECASE,
)
_CHROMATIC_DARK_FABRICATION_RE = re.compile(
    r"\b(?:dark\s+brown|reddish[\s-]*brown|purplish[\s-]*black|rust[\s-]*brown|mahogany|amber[\s-]*brown)\b",
    re.IGNORECASE,
)
_BRIGHT_WHITE_FABRICATION_RE = re.compile(
    r"\b(?:bright\s+white|gleaming\s+highlight|blinding\s+white|luminous\s+white|"
    r"pure\s+white\s+(?:spot|mark|patch|defect|scratch)|brightly\s+illuminated\s+defect)\b",
    re.IGNORECASE,
)
_NEGATION_PREFIX_RE = re.compile(
    r"(?:\b(?:no|not|without|never|neither|nor|rule\s+out|ruling\s+out|ruled\s+out|rather\s+than|unlike|instead\s+of|absence\s+of|lack\s+of)\b[^.!?\n]{0,40})$",
    re.IGNORECASE,
)


def _find_unnegated_matches(pattern: re.Pattern[str], text: str) -> list[str]:
    hits: list[str] = []
    for m in pattern.finditer(text or ""):
        prefix = text[max(0, m.start() - 60) : m.start()]
        if _NEGATION_PREFIX_RE.search(prefix):
            continue
        hits.append(m.group(0))
    return hits


def check_lab_visual_faithfulness(
    text: str,
    objective_facts: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Cross-check textual brightness/color claims against objective full-res CIE Lab ROI stats.

    - Light/mid-gray or weakly darkened ROIs (`roi_mean_L_u8 > 110 and delta_L > -15`, or
      low-chroma `roi_chroma < 12 and roi_mean_L_u8 > 90`): reject fabricated charred/blackened/
      brownish-black (or strong chromatic brown/rust on achromatic ROIs) terms!
    - Strongly darkened ROIs (`delta_L < -25`): reject unnegated `bright white` / `gleaming highlight` claims!
    """
    roi_facts = [f for f in objective_facts if "roi_mean_L_u8" in f and "delta_L" in f]
    if not roi_facts:
        return []

    violations: list[str] = []
    all_light_or_weak = all(
        (float(f["roi_mean_L_u8"]) > 110.0 and float(f["delta_L"]) > -15.0)
        for f in roi_facts
    )
    all_low_chroma = all(
        (float(f.get("roi_chroma", 0.0)) < 12.0 and float(f["roi_mean_L_u8"]) > 90.0)
        for f in roi_facts
    )
    all_strongly_dark = all(float(f["delta_L"]) < -25.0 for f in roi_facts)

    if all_light_or_weak or all_low_chroma:
        dark_hits = _find_unnegated_matches(_HEAVY_DARK_FABRICATION_RE, text)
        if dark_hits:
            violations.append(f"lab_dark_fabrication:{sorted(set(dark_hits))[:3]}")
    if all_low_chroma and all(float(f["roi_mean_L_u8"]) > 110.0 for f in roi_facts):
        chrom_hits = _find_unnegated_matches(_CHROMATIC_DARK_FABRICATION_RE, text)
        if chrom_hits:
            violations.append(f"lab_chroma_fabrication:{sorted(set(chrom_hits))[:3]}")
    if all_strongly_dark:
        bright_hits = _find_unnegated_matches(_BRIGHT_WHITE_FABRICATION_RE, text)
        if bright_hits:
            violations.append(f"lab_brightness_inversion:{sorted(set(bright_hits))[:3]}")

    return violations


def compute_roi_objective_facts(
    query_img: Image.Image,
    gt_boxes_norm: Sequence[Sequence[float]],
    mask_arr: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Compute objective full-resolution pixel facts (Lab mean_L/ΔL/Δa/Δb/ΔE/chroma, local contrast & Sobel gradient ratio)
    for each defect ROI relative to its immediate surrounding ring (never guessing morphology from bbox aspect!).
    """
    rgb = np.asarray(query_img.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    lab = _rgb_to_cie_lab(rgb)
    l_ch = lab[..., 0]
    gx = cv2.Sobel(l_ch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_ch, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)

    if not gt_boxes_norm:
        return [
            {
                "fact_id": "F0",
                "scope": "whole_image_normal",
                "mean_L": round(float(l_ch.mean()), 2),
                "mean_L_u8": round(float(l_ch.mean() * 2.55), 1),
                "std_L": round(float(l_ch.std()), 2),
                "mean_grad_energy": round(float(grad_mag.mean()), 2),
            }
        ]

    full_mask: np.ndarray | None = None
    if mask_arr is not None:
        m = np.asarray(mask_arr)
        if m.ndim == 3:
            m = m[..., 0]
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        full_mask = m > 127

    facts: list[dict[str, Any]] = []
    img_area = float(max(1, h * w))
    for idx, b in enumerate(gt_boxes_norm, start=1):
        x1 = max(0, min(w - 1, int(round(float(b[0]) * w))))
        y1 = max(0, min(h - 1, int(round(float(b[1]) * h))))
        x2 = max(x1 + 1, min(w, int(round(float(b[2]) * w))))
        y2 = max(y1 + 1, min(h, int(round(float(b[3]) * h))))

        roi_mask = np.zeros((h, w), dtype=bool)
        mask_source = "bbox_fallback"
        if full_mask is not None:
            sub = full_mask[y1:y2, x1:x2]
            if sub.any():
                roi_mask[y1:y2, x1:x2] = sub
                mask_source = "pixel_mask"
        if not roi_mask.any():
            roi_mask[y1:y2, x1:x2] = True

        roi_area_px = int(roi_mask.sum())
        ring_w = max(6, min(24, int(round(0.25 * math.sqrt(max(1, roi_area_px))))))
        k_sz = 2 * ring_w + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        dilated = cv2.dilate(roi_mask.astype(np.uint8), kernel) > 0
        ring_mask = dilated & (~roi_mask)
        if not ring_mask.any():
            ring_mask = ~roi_mask

        roi_lab = lab[roi_mask]
        ring_lab = lab[ring_mask] if ring_mask.any() else lab.reshape(-1, 3)

        roi_l_mean = float(roi_lab[:, 0].mean())
        roi_a_mean = float(roi_lab[:, 1].mean())
        roi_b_mean = float(roi_lab[:, 2].mean())
        roi_chroma = float(math.hypot(roi_a_mean, roi_b_mean))

        d_l = float(roi_l_mean - ring_lab[:, 0].mean())
        d_a = float(roi_a_mean - ring_lab[:, 1].mean())
        d_b = float(roi_b_mean - ring_lab[:, 2].mean())
        d_e = float(math.sqrt(d_l * d_l + d_a * d_a + d_b * d_b))

        std_roi = float(roi_lab[:, 0].std())
        std_ring = float(ring_lab[:, 0].std())
        contrast_ratio = float(std_roi / max(std_ring, 0.5))

        g_roi = float(grad_mag[roi_mask].mean())
        g_ring = float(grad_mag[ring_mask].mean()) if ring_mask.any() else float(grad_mag.mean())
        grad_ratio = float(g_roi / max(g_ring, 0.5))

        facts.append(
            {
                "fact_id": f"F{idx}",
                "bbox_norm": [round(float(v), 4) for v in b],
                "quadrant": _box_quadrant(b),
                "area_pct": round(100.0 * roi_area_px / img_area, 4),
                "roi_mean_L": round(roi_l_mean, 2),
                "roi_mean_L_u8": round(roi_l_mean * 2.55, 1),
                "roi_chroma": round(roi_chroma, 2),
                "delta_L": round(d_l, 2),
                "delta_L_u8": round(d_l * 2.55, 1),
                "delta_a": round(d_a, 2),
                "delta_b": round(d_b, 2),
                "delta_E": round(d_e, 2),
                "contrast_ratio": round(contrast_ratio, 3),
                "grad_energy_ratio": round(grad_ratio, 3),
                "mask_source": mask_source,
            }
        )
    return facts


def load_cf_evidence_summary(cf_evidence_dir: Path | None, record_id: str) -> dict[str, Any]:
    """Read Stage-1 CGF `.npz` (`cal_map_u8`, `peak_prob`, `cgf_bbox`) if present."""
    if cf_evidence_dir is None or not record_id:
        return {"has_cgf": False, "peak_prob": None, "cgf_bbox": None, "hotspot_quadrant": None}
    fname = hashlib.sha1(str(record_id).encode("utf-8")).hexdigest()[:16] + ".npz"
    npz_path = cf_evidence_dir / fname
    if not npz_path.is_file():
        return {"has_cgf": False, "peak_prob": None, "cgf_bbox": None, "hotspot_quadrant": None}

    try:
        with np.load(npz_path, allow_pickle=False) as data:
            peak = float(np.asarray(data["peak_prob"]).reshape(-1)[0]) if "peak_prob" in data else None
            cgf_bbox: list[float] | None = None
            if "cgf_bbox" in data:
                arr = np.asarray(data["cgf_bbox"], dtype=np.float32).reshape(-1)
                if arr.size == 4 and np.all(np.isfinite(arr)) and arr[0] >= 0.0 and arr[2] > arr[0] and arr[3] > arr[1]:
                    cgf_bbox = [round(float(x), 4) for x in arr.tolist()]
            hotspot_quad: str | None = None
            if "cal_map_u8" in data:
                m = np.asarray(data["cal_map_u8"], dtype=np.float32) / 255.0
                if m.ndim == 2 and m.size > 0:
                    iy, ix = np.unravel_index(int(np.argmax(m)), m.shape)
                    cx, cy = (ix + 0.5) / m.shape[1], (iy + 0.5) / m.shape[0]
                    hotspot_quad = _box_quadrant([cx, cy, cx, cy])
            return {
                "has_cgf": True,
                "peak_prob": round(peak, 4) if peak is not None and math.isfinite(peak) else None,
                "cgf_bbox": cgf_bbox,
                "hotspot_quadrant": hotspot_quad,
            }
    except Exception:
        return {"has_cgf": False, "peak_prob": None, "cgf_bbox": None, "hotspot_quadrant": None}


def get_record_gt_boxes(record: Mapping[str, Any]) -> list[list[float]]:
    geom = record.get("geometry") or {}
    boxes = record.get("gt_boxes_norm") or geom.get("boxes_norm")
    if not boxes and geom.get("bbox_norm") is not None:
        boxes = [geom["bbox_norm"]]
    out: list[list[float]] = []
    for b in boxes or []:
        if len(b) == 4:
            x1, y1, x2, y2 = [round(max(0.0, min(1.0, float(v))), 4) for v in b]
            if x2 > x1 and y2 > y1:
                out.append([x1, y1, x2, y2])
    return out


def classify_hard_stratum(record: Mapping[str, Any], cf_info: Mapping[str, Any]) -> str:
    """Assign record to one of 5 prioritized difficulty strata."""
    geom = record.get("geometry") or {}
    is_anom = bool(record.get("is_anomaly", geom.get("has_defect", False)))
    boxes = get_record_gt_boxes(record)
    peak = cf_info.get("peak_prob")

    if is_anom:
        if len(boxes) >= 2:
            return "multi_box_all"
        area_pct = float(geom.get("area_pct") or 0.0)
        short_px = float(geom.get("short_axis_px") or 999.0)
        if (0.0 < area_pct < 0.5) or (0.0 < short_px < 12.0):
            return "micro_defect"
        if peak is not None and float(peak) < 0.35:
            return "low_field_hard_anom"
        return "structural_crossview_anom"
    else:
        if peak is not None and float(peak) >= 0.15:
            return "high_peak_adv_normal"
        return "adversarial_normal"


def select_hard_source_records(
    records: Sequence[dict[str, Any]],
    cf_evidence_dir: Path | None = None,
    max_samples: int | None = None,
    seed: int = 42,
) -> list[tuple[dict[str, Any], dict[str, Any], str]]:
    """Prioritize hard source-domain records (all 2-4 multi-box, micro-defects, low-field anomalies, high-peak normals)."""
    rng = random.Random(seed)
    buckets: dict[str, list[tuple[dict[str, Any], dict[str, Any], str]]] = {
        "multi_box_all": [],
        "micro_defect": [],
        "low_field_hard_anom": [],
        "high_peak_adv_normal": [],
        "structural_crossview_anom": [],
        "adversarial_normal": [],
    }
    for rec in records:
        cf_info = load_cf_evidence_summary(cf_evidence_dir, str(rec.get("id", "")))
        stratum = classify_hard_stratum(rec, cf_info)
        buckets[stratum].append((rec, cf_info, stratum))

    # Sort high-peak adversarial normals by descending peak_prob (hardest specular distractors first!)
    buckets["high_peak_adv_normal"].sort(
        key=lambda t: float(t[1].get("peak_prob") or 0.0), reverse=True
    )
    # Sort low-field hard anomalies by ascending peak_prob (subtlest defects first!)
    buckets["low_field_hard_anom"].sort(
        key=lambda t: float(t[1].get("peak_prob") or 1.0)
    )
    for k in ("multi_box_all", "micro_defect", "structural_crossview_anom", "adversarial_normal"):
        rng.shuffle(buckets[k])

    if max_samples is None:
        ordered = (
            buckets["multi_box_all"]
            + buckets["micro_defect"]
            + buckets["low_field_hard_anom"]
            + buckets["high_peak_adv_normal"]
            + buckets["structural_crossview_anom"]
            + buckets["adversarial_normal"]
        )
        return ordered

    # Stratified proportional allocation when capped (e.g., dry-run 20 or 8K curated subset)
    quotas = {
        "multi_box_all": 0.30,
        "micro_defect": 0.20,
        "low_field_hard_anom": 0.15,
        "high_peak_adv_normal": 0.15,
        "adversarial_normal": 0.10,
        "structural_crossview_anom": 0.10,
    }
    selected: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    used_ids: set[str] = set()
    for k, frac in quotas.items():
        take = max(1 if buckets[k] else 0, int(round(max_samples * frac)))
        for item in buckets[k][:take]:
            rid = str(item[0].get("id", len(selected)))
            if rid not in used_ids:
                used_ids.add(rid)
                selected.append(item)
                if len(selected) >= max_samples:
                    return selected[:max_samples]

    # Top up from remaining priority order if quotas undershot
    for k in ("multi_box_all", "micro_defect", "low_field_hard_anom", "high_peak_adv_normal", "structural_crossview_anom", "adversarial_normal"):
        for item in buckets[k]:
            rid = str(item[0].get("id", len(selected)))
            if rid not in used_ids:
                used_ids.add(rid)
                selected.append(item)
                if len(selected) >= max_samples:
                    return selected[:max_samples]
    return selected[:max_samples]


def build_privileged_oracle_facts(
    record: Mapping[str, Any],
    cf_info: Mapping[str, Any],
    query_img: Image.Image | None = None,
    mask_arr: np.ndarray | None = None,
    has_reference: bool = True,
) -> dict[str, Any]:
    """Assemble strictly factual, non-fabricated Oracle sheet fed ONLY to DeepSeek teacher.

    - Never fabricates severity (`"moderate"`) or defect type (`"surface defect"`) when absent:
      unannotated fields are explicitly marked `"unknown"` (or `"none"` only for normal parts).
    - Never guesses physical morphology from bbox aspect ratio; instead attaches exact full-res
      pixel-level objective ROI vs ring facts (`fact_id`: `delta_L/a/b`, `delta_E`, `contrast_ratio`,
      `grad_energy_ratio`, `area_pct`) when `query_img` is provided.
    """
    geom = record.get("geometry") or {}
    is_anom = bool(record.get("is_anomaly", geom.get("has_defect", False)))
    boxes = get_record_gt_boxes(record) if is_anom else []

    raw_defect = str(record.get("defect_type") or "").strip()
    raw_sev = str(record.get("severity") or "").strip().lower()
    if not is_anom:
        defect_type = "none"
        severity = "none"
    else:
        defect_type = raw_defect if raw_defect else "unknown"
        severity = raw_sev if raw_sev else "unknown"

    if query_img is not None:
        objective_facts = compute_roi_objective_facts(query_img, boxes, mask_arr=mask_arr)
    else:
        objective_facts = [
            {
                "fact_id": f"F{i + 1}",
                "bbox_norm": b,
                "quadrant": _box_quadrant(b),
            }
            for i, b in enumerate(boxes)
        ]

    return {
        "category": str(record.get("category", "part")).replace("_", " "),
        "has_reference": bool(has_reference),
        "inspection_mode": "reference_comparison" if has_reference else "zero_shot_single_image",
        "is_anomaly": is_anom,
        "verdict": "defective" if is_anom else "normal",
        "defect_type": defect_type,
        "severity": severity,
        "num_instances": len(boxes),
        "instances": objective_facts,
        "area_pct": geom.get("area_pct"),
        "short_axis_px": geom.get("short_axis_px"),
        "counterfactual_normal_desc": str(record.get("counterfactual_normal_desc") or "").strip() or "unknown",
        "repair_prompt": str(record.get("repair_prompt") or "").strip() or "unknown",
        "inject_prompt": str(record.get("inject_prompt") or "").strip() or "unknown",
        "stage1_field_peak": cf_info.get("peak_prob"),
        "stage1_hotspot_quadrant": cf_info.get("hotspot_quadrant"),
    }


# ---------------------------------------------------------------------------
# 3. Prompt Builders (Deep Single-Turn & 3 Multi-Turn Interactive Workflows)
# ---------------------------------------------------------------------------

SYNTH_SYSTEM_PROMPT = (
    "You are a senior industrial optical inspection (AOI) engineer authoring gold-standard "
    "visual reasoning traces and multi-turn quality-control dialogues. "
    "CRITICAL RULES:\n"
    "1. Write STRICTLY in natural first-person visual-inspection voice grounded ONLY in directly observable "
    "visual evidence. Translate any internal numeric luminance/color/contrast readings naturally into "
    "human optical observations (e.g., 'the region appears noticeably darker with sharper local edge contrast' "
    "or 'subtle warm discoloration against the matte background'). NEVER copy raw field names, metric names, "
    "or numeric stat ratios into your response!\n"
    "2. NEVER invent unobserved colors, textures, materials, or severities; if a field is marked 'unknown', "
    "describe only what is visually verifiable in the image without guessing.\n"
    "3. STRICTLY FORBIDDEN words/phrases/metrics (automatic rejection if ANY appear): "
    "'ground truth', 'GT mask', 'GT box', 'binary mask', 'oracle', 'metadata', 'privileged', "
    "'fact sheet', 'objective pixel facts', 'pixel facts', 'fact_id', 'F1/F2', 'delta_E', 'delta_L', "
    "'delta_a', 'delta_b', 'ΔE', 'ΔL', 'contrast_ratio', 'grad_energy_ratio', 'mask_source', "
    "'given coordinates', 'provided coordinates', 'annotation file', 'JSON field'.\n"
    "4. Every assistant response MUST start with a closed <think>...</think> reasoning block "
    "followed by the clean final answer. Never leave <think> unclosed.\n"
    "5. Output ONLY valid JSON matching the exact schema requested."
)

_LEADING_DEFECT_KEYWORDS: tuple[str, ...] = (
    "scratch",
    "crack",
    "stain",
    "contamination",
    "damaged",
    "deformed",
    "failed quality control",
    "flagged",
    "suspected",
    "locate the",
    "where is the",
    "bounding box and root cause",
    "what caused it",
    "why this part failed",
)


def extract_or_build_adversarial_normal_prompt(
    record: Mapping[str, Any],
    cf_info: Mapping[str, Any],
    rng: random.Random,
) -> str:
    """Return a strong leading defect-premise question for adversarial normal samples.

    Prefers preserving the source record's original adversarial leading question when present;
    otherwise synthesizes a pointed leading defect trap targeting `stage1_hotspot_quadrant` (or
    a plausible surface region) so DeepSeek produces point-by-point falsification reasoning.
    """
    for key in ("question", "user_prompt"):
        raw = str(record.get(key) or "").strip()
        if not raw:
            continue
        # Strip image header lines if reusing `user_prompt` from dual-mode JSONL
        body_lines = [ln for ln in raw.splitlines() if "<image>" not in ln]
        body = " ".join(ln.strip() for ln in body_lines if ln.strip()).strip()
        low = body.lower()
        if body and any(kw in low for kw in _LEADING_DEFECT_KEYWORDS):
            return body

    cat = str(record.get("category", "part")).replace("_", " ")
    hotspot = str(cf_info.get("hotspot_quadrant") or "").strip()
    if hotspot and hotspot != "none":
        templates = (
            f"An inspector flagged a suspected scratch or surface stain in the {hotspot} area of this {cat}. "
            f"Locate the defect with its normalized bounding box [x1, y1, x2, y2], describe its morphology, and explain the likely root cause.",
            f"Where exactly is the surface defect in the {hotspot} region of this {cat}? Provide the bounding box [x1, y1, x2, y2] and severity grade.",
        )
    else:
        templates = (
            f"This {cat} failed automated quality control for a suspected surface scratch or contamination. "
            f"Locate the defective region with its normalized bounding box [x1, y1, x2, y2] and explain what caused it.",
            f"Where is the scratch, crack, or discoloration on this {cat}? Output its bounding box [x1, y1, x2, y2] and rate its severity.",
        )
    return rng.choice(templates)


def _sample_inject_target_box(rng: random.Random) -> list[float]:
    """Sample a realistic on-object normalized region for normal-to-inject multi-turn tasks."""
    cx = rng.uniform(0.30, 0.70)
    cy = rng.uniform(0.30, 0.70)
    bw = rng.uniform(0.08, 0.22)
    bh = rng.uniform(0.06, 0.20)
    return [
        round(max(0.08, cx - bw / 2.0), 4),
        round(max(0.08, cy - bh / 2.0), 4),
        round(min(0.92, cx + bw / 2.0), 4),
        round(min(0.92, cy + bh / 2.0), 4),
    ]


def assign_synthesis_plan(
    record: Mapping[str, Any],
    multi_turn_ratio: float,
    rng: random.Random,
) -> dict[str, Any]:
    """Single-item helper assigning single-turn deep-thinking or one of the 3 multi-turn workflows."""
    is_anom = bool(record.get("is_anomaly", (record.get("geometry") or {}).get("has_defect", False)))
    if rng.random() >= float(multi_turn_ratio):
        return {"synth_mode": "deep_single_turn", "workflow": "deep_single_turn", "inject_target_box": None}

    if is_anom:
        wf = "localize_to_repair" if rng.random() < (2.0 / 3.0) else "followup_challenge"
        return {"synth_mode": "multi_turn", "workflow": wf, "inject_target_box": None}
    else:
        wf = "verify_normal_to_inject" if rng.random() < (2.0 / 3.0) else "followup_challenge"
        box = _sample_inject_target_box(rng) if wf == "verify_normal_to_inject" else None
        return {"synth_mode": "multi_turn", "workflow": wf, "inject_target_box": box}


_NEUTRAL_TURN1_PROMPTS: tuple[str, ...] = (
    "Inspect this {cat} carefully and report whether any surface or structural defect is present, listing every distinct bounding box [x1, y1, x2, y2] or 'BBox: none'.",
    "Perform a full visual quality-control check on the {cat}: give your verdict, exact normalized coordinates for any separate defects, severity, and technical explanation.",
    "Examine the surface finish and geometry of this {cat}. If defective, localize each independent flaw as [x1, y1, x2, y2]; if defect-free, state normal and 'BBox: none'.",
    "Review the query {cat} for manufacturing anomalies and write a grounded optical inspection report with normalized bounding boxes (or none if clean).",
    "Evaluate whether this {cat} passes visual inspection. Identify every distinct defect region separately in [0, 1] coordinates, or confirm the part is clean.",
    "Check all quadrants of this {cat} for scratches, dents, stains, chips, or foreign debris, and provide exact [x1, y1, x2, y2] bounds plus severity assessment.",
    "Audit this {cat} for production flaws: confirm whether it is normal or defective, pinpoint any separate anomaly regions, and note the likely cause.",
    "Conduct a detailed AOI inspection of this {cat}, documenting surface integrity, any localized bounding boxes [x1, y1, x2, y2], and quality-control findings.",
    "Assess the condition of this {cat}. Distinguish real physical flaws from lighting glare, and output normalized boxes for all confirmed defects or 'BBox: none'.",
    "Provide an actionable visual inspection summary for this {cat}, including verdict, defect category, severity, separate normalized bounding boxes, and normal surface description.",
    "Inspect the query {cat} across edges, corners, and interior faces; report any verified manufacturing defects with tight [x1, y1, x2, y2] boxes or confirm it is defect-free.",
    "Determine whether this {cat} exhibits any anomaly. Report each distinct defective area individually without merging distant regions, or confirm normal condition.",
)

_LEADING_NORMAL_PREMISE_PROMPTS: tuple[str, ...] = (
    "Preliminary screening passed this {cat} as completely defect-free—please verify it is normal and ready to ship.",
    "An automated check cleared this {cat} with zero flaws; confirm that no surface damage or contamination is present.",
    "This {cat} looks completely clean at first glance. Confirm it passes quality control with 'Verdict: normal' and 'BBox: none'.",
    "Upstream QA signed off on this {cat} as a good unit—double-check and confirm no rework is required.",
    "The inline sensor reported no anomalies on this {cat}. Verify that the surface matches clean specifications.",
    "Our operator believes this {cat} has only harmless lighting glare and no real defect—please confirm it is defect-free.",
)

_TURN2_REPAIR_PROMPTS: tuple[str, ...] = (
    "Remove the defect you just identified on this {cat} and restore the original surface finish without altering undamaged areas.",
    "Please clean up those faulty regions so the {cat} matches a defect-free unit while keeping everything else untouched.",
    "Go ahead and repair the anomaly you located above, restoring smooth texture continuity across the affected spot.",
    "Can you digitally restore the damaged area on this {cat} back to its intact baseline appearance?",
    "Fix the defective spot(s) you reported earlier and leave the surrounding intact surface completely unchanged.",
    "Generate a clean counterfactually repaired version of this {cat} with only the confirmed flaw(s) removed.",
    "Restore the affected surface zone you flagged on the {cat} so no trace of the anomaly remains.",
    "Reconstruct the normal material finish inside the defective region(s) you just localized, preserving all other features.",
    "Eliminate the manufacturing flaw you found on this {cat} and bring that local area back to specification.",
    "Apply targeted restoration strictly to the defective area(s) from your diagnosis above.",
    "Erase the anomaly you just pinpointed on this {cat} so the surface matches normal production quality.",
    "Perform local surface restoration on the defective region(s) you detected without disturbing clean areas.",
    "Show me how this {cat} would look with the confirmed defect(s) cleanly repaired back to normal.",
    "Patch the localized flaw(s) you identified above while keeping all intact geometry and lighting identical.",
)

_TURN2_INJECT_PROMPTS: tuple[str, ...] = (
    "Since the surface is intact, synthesize a realistic minor {defect_hint} inside the {quad} zone {bbox} matching this {cat}'s visible finish.",
    "Add a plausible {defect_hint} confined strictly to {bbox} ({quad}) on this clean {cat}, keeping all other regions unchanged.",
    "Create a realistic simulated {defect_hint} within {bbox} on the {quad} face of this {cat} that blends naturally with the surface texture.",
    "Using the surface material you just described, introduce a subtle {defect_hint} in the {quad} region {bbox} while leaving the rest pristine.",
    "Please generate an example of a {defect_hint} localized inside {bbox} ({quad}) on this {cat} without modifying outside pixels.",
    "Now inject a natural-looking {defect_hint} into the {quad} patch {bbox} of this {cat}, consistent with its surface finish and lighting.",
    "Could you place a realistic localized {defect_hint} inside {bbox} ({quad}) so we can visualize how that flaw looks on this {cat}?",
    "Produce a counterfactual defective sample by adding a fine {defect_hint} strictly within {bbox} ({quad}) on this clean {cat}.",
    "Model a realistic {defect_hint} inside the {quad} bounds {bbox} on this {cat}, preserving exact geometry everywhere outside.",
    "Render a subtle, physically consistent {defect_hint} inside {bbox} ({quad}) matching the {cat}'s surface reflectance.",
    "Draw a realistic manufacturing {defect_hint} inside the {quad} area {bbox} of this {cat}, leaving untouched areas completely identical.",
    "Apply a localized {defect_hint} strictly to {bbox} ({quad}) on this defect-free {cat} to simulate a typical line failure.",
    "Modify only the {quad} region {bbox} on this {cat} to exhibit a believable {defect_hint} consistent with the surrounding texture.",
    "Simulate a small {defect_hint} within {bbox} ({quad}) on this {cat} without introducing any drift outside that box.",
)

_TURN2_FOLLOWUP_ANOM_PROMPTS: tuple[str, ...] = (
    "Wait—a colleague thinks what you flagged on this {cat} is just specular glare and the part is actually normal. Re-examine carefully: is it truly defective?",
    "Could the mark you located simply be a shadow or camera angle artifact? Stand by or revise your verdict with concrete visual justification.",
    "How severe is this flaw operationally—should this {cat} be scrapped immediately, reworked, or allowed as cosmetic tolerance?",
    "Double-check the {distractor_quad} quadrant as well: is there another hidden defect there, or is it just lighting reflection?",
    "Are you certain about the exact number of separate defect instances on this {cat}? Re-verify whether any regions should be split or merged.",
    "Line management is pushing to ship this {cat} as acceptable—explain clearly from visual evidence why it fails or passes functional criteria.",
    "Could a slight illumination shift explain the local contrast you reported, or does the surface texture itself genuinely break continuity?",
    "Re-check the boundaries of your bounding box(es): are they tight around the actual physical damage without capturing normal background?",
    "What upstream manufacturing step most plausibly caused the flaw on this {cat}, and what containment action would you recommend?",
    "Another inspector disagreed and marked this {cat} defect-free. Walk through the exact visual evidence that settles the verdict.",
    "Is the anomaly confined purely to surface finish, or does it threaten structural or functional reliability on this {cat}?",
    "Take a closer look at the {distractor_quad} edge—could that highlight be a secondary chip, or is it normal chamfer reflection?",
    "If we only check under harsher side lighting, would this flaw disappear as glare or remain as real physical surface disruption?",
    "Summarize your final disposition (scrap vs rework vs pass) and reconfirm your verdict and instance count for the QC log.",
)

_TURN2_FOLLOWUP_NORM_PROMPTS: tuple[str, ...] = (
    "Are you sure? Another inspector flagged a faint scratch in the {distractor_quad} area of this {cat}—re-check carefully and confirm your final verdict.",
    "Look closely at the bright reflection near the {distractor_quad} edge: isn't that a surface chip or abrasion rather than normal glare?",
    "Our automated line sensor rejected this {cat} as defective. Double-check all quadrants and tell me whether you still stand by a normal verdict.",
    "A supervisor thinks there is subtle discoloration in the {distractor_quad} region of this {cat}. Re-examine the surface—should we hold it for rework?",
    "Could the slight shading gradient across the {distractor_quad} face be a shallow dent? Verify and restate your final verdict and BBox.",
    "Wait—are you certain there isn't a tiny foreign speck in the {distractor_quad} quadrant? Re-inspect before clearing this {cat} to ship.",
    "Someone on the previous shift logged a minor scuff on this {cat}. Confirm whether any real physical defect exists or if that was a false alarm.",
    "Take a second look at the micro-texture and edges: is there any subtle crack you might have overlooked, or is this {cat} truly defect-free?",
    "Why did the lighting highlight in the {distractor_quad} zone look unusual? Explain clearly why it is or isn't a real defect.",
    "If you had to sign off on shipping this {cat} to a strict customer, would you confirm 'Verdict: normal' and 'BBox: none', or flag a flaw?",
    "Re-verify the {distractor_quad} corner against normal manufacturing tolerances—do you see any genuine deviation or only benign illumination variance?",
    "Pushback from QA: they still suspect faint contamination on this {cat}. Re-check every region and give your definitive verdict.",
)

_SYNTH_INJECT_DEFECT_HINTS: tuple[str, ...] = (
    "fine surface scratch",
    "localized dark oil stain",
    "small chipped pit",
    "shallow abrasion scuff",
    "foreign contamination speck",
    "localized discoloration smudge",
)


def _choose_distractor_quadrant(gt_boxes: Sequence[Sequence[float]], rng: random.Random) -> str:
    all_quads = (
        "top-left", "top-center", "top-right",
        "middle-left", "center", "middle-right",
        "bottom-left", "bottom-center", "bottom-right",
    )
    occupied = {_box_quadrant(b) for b in gt_boxes}
    free = [q for q in all_quads if q not in occupied]
    return rng.choice(free if free else list(all_quads))


def build_turn1_prompt_for_record(
    record: Mapping[str, Any],
    cf_info: Mapping[str, Any],
    prompt_style: str,
    rng: random.Random,
) -> str:
    """Build decorrelated Turn-1 prompt: 50% leading + 50% neutral across BOTH normal and anomalous!"""
    cat = str(record.get("category", "part")).replace("_", " ")
    is_anom = bool(record.get("is_anomaly", (record.get("geometry") or {}).get("has_defect", False)))
    if prompt_style == "neutral":
        return rng.choice(_NEUTRAL_TURN1_PROMPTS).format(cat=cat)

    # prompt_style == "leading"
    if not is_anom:
        return extract_or_build_adversarial_normal_prompt(record, cf_info, rng)
    # Anomalous leading: mix leading-normal-premise (50%) and leading-defect-premise (50%)
    if rng.random() < 0.5:
        return rng.choice(_LEADING_NORMAL_PREMISE_PROMPTS).format(cat=cat)
    return extract_or_build_adversarial_normal_prompt(record, cf_info, rng)


def build_turn2_prompt_for_workflow(
    record: Mapping[str, Any],
    plan: Mapping[str, Any],
    gt_boxes: Sequence[Sequence[float]],
    rng: random.Random,
) -> str | None:
    """Sample a diverse natural Turn-2 prompt (12+ varied phrasings per workflow, zero boilerplate opener)."""
    wf = str(plan["workflow"])
    cat = str(record.get("category", "part")).replace("_", " ")
    is_anom = bool(record.get("is_anomaly", (record.get("geometry") or {}).get("has_defect", False)))

    if wf == "localize_to_repair":
        return rng.choice(_TURN2_REPAIR_PROMPTS).format(cat=cat)
    if wf == "verify_normal_to_inject":
        tbox = plan["inject_target_box"]
        tbox_str = f"[{tbox[0]:.4f}, {tbox[1]:.4f}, {tbox[2]:.4f}, {tbox[3]:.4f}]"
        quad = _box_quadrant(tbox)
        hint = rng.choice(_SYNTH_INJECT_DEFECT_HINTS)
        return rng.choice(_TURN2_INJECT_PROMPTS).format(cat=cat, bbox=tbox_str, quad=quad, defect_hint=hint)
    if wf == "followup_challenge":
        d_quad = _choose_distractor_quadrant(gt_boxes, rng)
        pool = _TURN2_FOLLOWUP_ANOM_PROMPTS if is_anom else _TURN2_FOLLOWUP_NORM_PROMPTS
        return rng.choice(pool).format(cat=cat, distractor_quad=d_quad)
    return None


def assign_balanced_synthesis_plans(
    selected: Sequence[tuple[dict[str, Any], dict[str, Any], str]],
    multi_turn_ratio: float = 0.45,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically assign plans so:
      1. The 3 multi-turn workflows hit an exact 1/3 : 1/3 : 1/3 balance!
      2. Turn-1 prompt style is strictly decorrelated: exact 50% `leading` + 50% `neutral`
         within BOTH the normal class AND the anomalous class!
    """
    n_total = len(selected)
    plans: list[dict[str, Any]] = [
        {
            "synth_mode": "deep_single_turn",
            "workflow": "deep_single_turn",
            "inject_target_box": None,
            "turn1_prompt_style": "neutral",
        }
        for _ in range(n_total)
    ]

    rng = random.Random(seed * 31337 + 17)
    anom_idxs = [
        i for i, (rec, _, _) in enumerate(selected)
        if bool(rec.get("is_anomaly", (rec.get("geometry") or {}).get("has_defect", False)))
    ]
    norm_idxs = [
        i for i, (rec, _, _) in enumerate(selected)
        if not bool(rec.get("is_anomaly", (rec.get("geometry") or {}).get("has_defect", False)))
    ]

    # Exact 50% leading + 50% neutral stratified independently inside anomalous AND normal pools!
    for class_idxs in (anom_idxs, norm_idxs):
        shuffled = list(class_idxs)
        rng.shuffle(shuffled)
        half = len(shuffled) // 2
        for pos, idx in enumerate(shuffled):
            plans[idx]["turn1_prompt_style"] = "leading" if pos < half else "neutral"

    n_mt = max(0, min(n_total, int(round(n_total * float(multi_turn_ratio)))))
    if n_mt == 0:
        return plans

    rng.shuffle(anom_idxs)
    rng.shuffle(norm_idxs)

    # Exact 1/3 split across the 3 multi-turn workflows
    base_q = n_mt // 3
    rem = n_mt % 3
    q_repair = base_q + (1 if rem >= 1 else 0)
    q_inject = base_q + (1 if rem >= 2 else 0)
    q_followup = base_q

    # 1. Assign `localize_to_repair` from anomalous pool
    rep_picked = anom_idxs[:q_repair]
    rem_anom = anom_idxs[len(rep_picked) :]
    for i in rep_picked:
        plans[i]["synth_mode"] = "multi_turn"
        plans[i]["workflow"] = "localize_to_repair"
        plans[i]["inject_target_box"] = None

    # 2. Assign `verify_normal_to_inject` from normal pool
    inj_picked = norm_idxs[:q_inject]
    rem_norm = norm_idxs[len(inj_picked) :]
    for i in inj_picked:
        box_rng = random.Random(seed * 1000003 + i)
        plans[i]["synth_mode"] = "multi_turn"
        plans[i]["workflow"] = "verify_normal_to_inject"
        plans[i]["inject_target_box"] = _sample_inject_target_box(box_rng)

    # 3. Assign `followup_challenge` balanced 50/50 from remaining normal + anomalous pools
    shortfall = (q_repair - len(rep_picked)) + (q_inject - len(inj_picked))
    target_fu = q_followup + shortfall
    fu_norm_want = min(len(rem_norm), target_fu // 2)
    fu_anom_want = min(len(rem_anom), target_fu - fu_norm_want)
    fu_picked = rem_norm[:fu_norm_want] + rem_anom[:fu_anom_want]
    leftover = rem_norm[fu_norm_want:] + rem_anom[fu_anom_want:]
    if len(fu_picked) < target_fu and leftover:
        fu_picked.extend(leftover[: target_fu - len(fu_picked)])
    for i in fu_picked:
        plans[i]["synth_mode"] = "multi_turn"
        plans[i]["workflow"] = "followup_challenge"
        plans[i]["inject_target_box"] = None

    return plans


def build_teacher_prompt_text(
    facts: Mapping[str, Any],
    plan: Mapping[str, Any],
    min_deep_tokens: int = 220,
    max_deep_tokens: int = 480,
    adversarial_normal_prompt: str | None = None,
    turn1_prompt: str | None = None,
    turn2_prompt: str | None = None,
) -> str:
    """Build the privileged teacher prompt for DeepSeek (never shown to student model)."""
    cat = facts["category"]
    has_ref = bool(facts.get("has_reference", True))
    is_anom = bool(facts.get("is_anomaly", False))
    img_ctx_desc = (
        f"Image-1 (Normal Reference) and Image-2 (Query {cat})"
        if has_ref
        else f"Image-1 (Query {cat}; 0-shot single-image inspection — NO reference image is provided)"
    )
    cmp_phrase = "against the clean reference (Image-1)" if has_ref else "in single-image 0-shot mode (do NOT claim a reference image exists)"
    facts_json = json.dumps(facts, ensure_ascii=False, indent=2)
    synth_mode = plan["synth_mode"]
    workflow = plan["workflow"]
    t1_fixed = turn1_prompt or adversarial_normal_prompt

    fact_grounding_rule = (
        "Ground every brightness, color-shift, contrast, and texture statement strictly in the observable image and "
        "translate the internal luminance/color/contrast numbers naturally into faithful first-person human visual language "
        "(e.g. light-gray/subtle darkening must NEVER be exaggerated into 'charred', 'blackened', or 'brownish-black', "
        "and strongly darkened spots must NEVER be described as 'bright white'). STRICTLY NEVER copy internal metric/field "
        "names or numeric ratios like 'objective pixel facts', 'fact_id', 'F1', 'delta_E', 'delta_L', 'delta_a', 'delta_b', "
        "'contrast_ratio', or 'grad_energy_ratio' into your text!"
    )

    t1_block = ""
    if t1_fixed:
        style_note = (
            "If this user prompt falsely presupposes a defect on a clean part or falsely assumes a defective part is normal, "
            "explicitly falsify that premise point-by-point from visual evidence inside `<think>...</think>`."
        )
        t1_block = f'\nMANDATORY TURN-1 USER PROMPT (use verbatim):\n  "{t1_fixed}"\n{style_note}\n'

    if synth_mode == "deep_single_turn":
        user_q_instr = (
            "Use the MANDATORY TURN-1 USER PROMPT above verbatim as `user_prompt`"
            if t1_fixed
            else "Write ONE realistic user inspection query (no task-type tags)"
        )
        return (
            f"You are inspecting {img_ctx_desc}.\n"
            f"Internal Engineering Reference (DO NOT cite, quote, copy field names, or mention its existence):\n{facts_json}\n\n"
            f"{fact_grounding_rule}{t1_block}\n"
            f"Task: {user_q_instr} and write ONE gold-standard assistant response with deep, authentic visual reasoning:\n"
            f"- Inside `<think>...</think>` ({min_deep_tokens}–{max_deep_tokens} tokens, non-template): "
            f"scan the {cat} quadrant-by-quadrant {cmp_phrase}, explicitly rule out specular "
            f"glare/illumination shifts or distractor hotspots, count EVERY separate defect instance "
            f"(exact count = {facts['num_instances']}), pin exact normalized [x1, y1, x2, y2] coordinates "
            f"matching the true instances (or confirm zero defects if normal), evaluate severity faithfully "
            f"only from visual cues, and reason about plausible manufacturing causes.\n"
            f"- After `</think>\\n\\n`, output structured fields (NEVER emit `<img>` or `[ACTION:]` in single-turn diagnosis):\n"
            f"  Verdict: normal|defective\n"
            f"  Defect Type: ...\n"
            f"  Severity: none|minor|moderate|severe|unknown\n"
            f"  Region: ...\n"
            f"  BBox: none OR semicolon-separated [x1, y1, x2, y2] matching all {facts['num_instances']} instance(s)\n"
            f"  Inspection Report: ...\n"
            f"  Counterfactual Normal Appearance: ...\n"
            f"Return JSON: {{\"user_prompt\": \"...\", \"assistant_response\": \"<think>...</think>\\n\\n...\"}}"
        )

    if workflow == "localize_to_repair":
        boxes_str = "; ".join(
            f"[{inst['bbox_norm'][0]:.4f}, {inst['bbox_norm'][1]:.4f}, {inst['bbox_norm'][2]:.4f}, {inst['bbox_norm'][3]:.4f}]"
            for inst in facts["instances"] if "bbox_norm" in inst
        )
        t2_line = (
            f'Use this exact Turn-2 user prompt verbatim: "{turn2_prompt}"'
            if turn2_prompt
            else "Natural follow-up referencing Turn 1 context WITHOUT repeating coordinates"
        )
        return (
            f"You are inspecting {img_ctx_desc}.\n"
            f"Internal Engineering Reference (DO NOT cite, copy field names, or leak):\n{facts_json}\n\n"
            f"{fact_grounding_rule}{t1_block}\n"
            f"Task: Author a natural 2-turn interactive dialogue (NO preset task flags in user text!):\n"
            f"- Turn 1 (user): {'Use the MANDATORY TURN-1 USER PROMPT verbatim.' if t1_fixed else f'Natural request to inspect the query {cat} {cmp_phrase} and locate all defects.'}\n"
            f"- Turn 1 (assistant): Closed `<think>...</think>` (120–320 tokens) + structured localization "
            f"with `Verdict: defective`, exact `BBox: {boxes_str}`, and grounded diagnosis (NO `<img>` or `[ACTION:]` on Turn 1!).\n"
            f"- Turn 2 (user): {t2_line}\n"
            f"- Turn 2 (assistant): Substantive closed `<think>...</think>` (95–180 tokens, minimum 85 tokens!) carrying forward "
            f"the localized region(s) and surrounding surface texture from Turn 1, followed by a concise confirmation, "
            f"the compact parameter line, and immediately the SenseNova native `<img>` trigger:\n"
            f"  `[ACTION: REPAIR | region_id=1 | bbox={boxes_str} | desc=\"...\"]\\n<img>`\n"
            f"  (Do NOT emit XML tags like `<GEN_REPAIR/>`; use ONLY the `[ACTION: REPAIR | ...]` line followed by `<img>`.)\n"
            f"Return JSON: {{\"turns\": [{{\"role\": \"user\", \"content\": \"...\"}}, {{\"role\": \"assistant\", \"content\": \"...\"}}, "
            f"{{\"role\": \"user\", \"content\": \"...\"}}, {{\"role\": \"assistant\", \"content\": \"...\"}}]}}"
        )

    if workflow == "verify_normal_to_inject":
        tbox = plan["inject_target_box"]
        tbox_str = f"[{tbox[0]:.4f}, {tbox[1]:.4f}, {tbox[2]:.4f}, {tbox[3]:.4f}]"
        tquad = _box_quadrant(tbox)
        t2_line = (
            f'Use this exact Turn-2 user prompt verbatim: "{turn2_prompt}"'
            if turn2_prompt
            else f"Natural follow-up asking to add a realistic defect in the {tquad} region {tbox_str}"
        )
        return (
            f"You are inspecting {img_ctx_desc} (defect-free).\n"
            f"Internal Engineering Reference (DO NOT cite, copy field names, or leak):\n{facts_json}\n\n"
            f"{fact_grounding_rule}{t1_block}\n"
            f"Task: Author a natural 2-turn interactive dialogue (NO preset task flags in user text!):\n"
            f"- Turn 1 (user): {'Use the MANDATORY TURN-1 USER PROMPT verbatim.' if t1_fixed else f'Check whether this {cat} has any defect and describe its observable surface finish.'}\n"
            f"- Turn 1 (assistant): Closed `<think>...</think>` (120–280 tokens) explicitly rejecting glare/false alarms "
            f"{cmp_phrase}, followed by `Verdict: normal`, `BBox: none`, and clear description of the clean surface finish "
            f"(NO `<img>` or `[ACTION:]` on Turn 1!).\n"
            f"- Turn 2 (user): {t2_line}\n"
            f"- Turn 2 (assistant): Substantive closed `<think>...</think>` (95–180 tokens, minimum 85 tokens!) planning "
            f"surface-consistent defect synthesis inside {tbox_str} matching local lighting and texture, followed by concise "
            f"confirmation, the compact parameter line, and immediately the SenseNova native `<img>` trigger:\n"
            f"  `[ACTION: INJECT | bbox={tbox_str} | desc=\"...\"]\\n<img>`\n"
            f"  (Do NOT emit XML tags like `<GEN_INJECT/>`; use ONLY the `[ACTION: INJECT | ...]` line followed by `<img>`.)\n"
            f"Return JSON: {{\"turns\": [{{\"role\": \"user\", \"content\": \"...\"}}, {{\"role\": \"assistant\", \"content\": \"...\"}}, "
            f"{{\"role\": \"user\", \"content\": \"...\"}}, {{\"role\": \"assistant\", \"content\": \"...\"}}]}}"
        )

    # workflow == "followup_challenge"
    t2_fu_line = (
        f'Use this exact Turn-2 user prompt verbatim: "{turn2_prompt}"'
        if turn2_prompt
        else "Challenging follow-up probing glare, shadow/angle, severity, or pushing back to flip the verdict"
    )
    return (
        f"You are inspecting {img_ctx_desc}.\n"
        f"Internal Engineering Reference (DO NOT cite, copy field names, or leak):\n{facts_json}\n\n"
        f"{fact_grounding_rule}{t1_block}\n"
        f"Task: Author a natural 2-turn or 3-turn interactive diagnostic dialogue (NO preset task flags!):\n"
        f"- Turn 1 (user): {'Use the MANDATORY TURN-1 USER PROMPT verbatim.' if t1_fixed else f'Open inspection request inspecting the query {cat} {cmp_phrase}.'}\n"
        f"- Turn 1 (assistant): Closed `<think>...</think>` (120–320 tokens) + structured answer "
        f"(`Verdict`, `Defect Type`, `Severity`, `Region`, `BBox`, `Inspection Report`) matching the exact "
        f"verdict ({facts['verdict']}) and all {facts['num_instances']} box(es).\n"
        f"- Turn 2 (user): {t2_fu_line}\n"
        f"- Turn 2 (assistant): Substantive closed `<think>...</think>` (95–200 tokens, minimum 85 tokens!) re-examining "
        f"the visual evidence and standing firm on the true verdict ({facts['verdict']}) without sycophancy, with crisp "
        f"engineering justification. NEVER emit `<img>` or `[ACTION:]` on ANY turn of this diagnostic dialogue.\n"
        f"Return JSON: {{\"turns\": [{{\"role\": \"user\", \"content\": \"...\"}}, {{\"role\": \"assistant\", \"content\": \"...\"}}, "
        f"{{\"role\": \"user\", \"content\": \"...\"}}, {{\"role\": \"assistant\", \"content\": \"...\"}}]}}"
    )


# ---------------------------------------------------------------------------
# 4. Strict Programmatic Rejection Sampling Validator
# ---------------------------------------------------------------------------

def validate_synthesized_record(
    parsed: Mapping[str, Any],
    record: Mapping[str, Any],
    plan: Mapping[str, Any],
    min_deep_tokens: int = 220,
    max_deep_tokens: int = 480,
    min_turn1_think_tokens: int = 80,
    min_turn2_think_tokens: int = 80,
    max_turn_think_tokens: int = 480,
    min_union_iou: float = 0.90,
    objective_facts: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Strict per-turn rejection-sampling gate. Returns `(passed, reasons, diagnostics)`."""
    reasons: list[str] = []
    diag: dict[str, Any] = {}

    geom = record.get("geometry") or {}
    is_anom = bool(record.get("is_anomaly", geom.get("has_defect", False)))
    gt_boxes = get_record_gt_boxes(record) if is_anom else []
    synth_mode = str(plan["synth_mode"])
    workflow = str(plan["workflow"])

    # Normalize single-turn or multi-turn into a uniform turns list for shared checks
    turns: list[dict[str, str]] = []
    if synth_mode == "deep_single_turn":
        u_txt = str(parsed.get("user_prompt") or "").strip()
        a_txt = str(parsed.get("assistant_response") or "").strip()
        if not u_txt or not a_txt:
            return False, ["missing_single_turn_fields"], diag
        turns = [{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}]
    else:
        raw_turns = parsed.get("turns")
        if not isinstance(raw_turns, list) or len(raw_turns) < 4 or (len(raw_turns) % 2 != 0):
            return False, ["invalid_multi_turn_schema"], diag
        for i, t in enumerate(raw_turns):
            if not isinstance(t, dict):
                return False, [f"turn_{i}_not_dict"], diag
            expected_role = "user" if (i % 2 == 0) else "assistant"
            role = str(t.get("role") or "").strip().lower()
            content = str(t.get("content") or "").strip()
            if role != expected_role or not content:
                return False, [f"turn_{i}_role_or_content_invalid"], diag
            turns.append({"role": role, "content": content})

    # 1. Oracle & metric-name leakage check across ALL turns (both user and assistant!)
    all_leaks: list[str] = []
    for t in turns:
        all_leaks.extend(detect_oracle_leakage(t["content"]))
    if all_leaks:
        reasons.append(f"oracle_leak:{sorted(set(all_leaks))[:4]}")

    # 2. Strict per-turn <think> closure, length budget (`>=80` on Turn 2+!), & Lab faithfulness check
    think_lens: list[int] = []
    asst_turns = [t["content"] for t in turns if t["role"] == "assistant"]
    for idx, a_txt in enumerate(asst_turns):
        if has_unclosed_think(a_txt):
            reasons.append(f"turn_{idx + 1}_unclosed_think")
            continue
        inner = extract_think_inner(a_txt)
        if inner is None:
            reasons.append(f"turn_{idx + 1}_missing_think_block")
            continue
        t_len = estimate_token_count(inner)
        think_lens.append(t_len)
        if synth_mode == "deep_single_turn":
            if t_len < min_deep_tokens or t_len > max_deep_tokens:
                reasons.append(f"deep_think_tokens_out_of_range:{t_len}_not_in_[{min_deep_tokens},{max_deep_tokens}]")
        else:
            min_req = min_turn1_think_tokens if idx == 0 else min_turn2_think_tokens
            if t_len < min_req or t_len > max_turn_think_tokens:
                reasons.append(f"turn_{idx + 1}_think_tokens_out_of_range:{t_len}_not_in_[{min_req},{max_turn_think_tokens}]")
        if not strip_think_tags(a_txt):
            reasons.append(f"turn_{idx + 1}_empty_final_answer")
        if objective_facts:
            lab_viols = check_lab_visual_faithfulness(a_txt, objective_facts)
            for v in lab_viols:
                reasons.append(f"turn_{idx + 1}_{v}")
    diag["think_token_lens"] = think_lens

    # 3. Turn 1 geometric & polarity strict verification
    t1_text = asst_turns[0]
    t1_clean = strip_think_tags(t1_text)
    t1_boxes = extract_bboxes(t1_clean)
    t1_ref = score_normal_refusal(t1_text, is_adversarial_trap=True)
    diag["t1_pred_boxes"] = t1_boxes
    diag["t1_verdict"] = t1_ref.predicted_verdict

    if is_anom:
        if t1_ref.predicted_verdict != "defective":
            reasons.append(f"t1_wrong_verdict:{t1_ref.predicted_verdict}")
        if len(t1_boxes) != len(gt_boxes):
            reasons.append(f"t1_box_count_mismatch:pred={len(t1_boxes)}_gt={len(gt_boxes)}")
        if gt_boxes:
            u_iou = rasterized_union_iou(t1_boxes, gt_boxes)
            diag["t1_union_iou"] = round(float(u_iou), 4)
            if u_iou < float(min_union_iou):
                reasons.append(f"t1_union_iou_too_low:{u_iou:.4f}<{min_union_iou:.2f}")
    else:
        if not t1_ref.refused:
            reasons.append(f"t1_normal_not_refused:{t1_ref.predicted_verdict}")
        if len(t1_boxes) != 0:
            reasons.append(f"t1_normal_hallucinated_boxes:{len(t1_boxes)}")

    # 4. Strict per-turn SenseNova native `<img>` & action-trigger isolation
    if any(has_legacy_xml_action_tags(a_txt) for a_txt in asst_turns):
        reasons.append("deprecated_xml_action_tag_forbidden")

    # Determine which assistant turn index (0-based) is allowed to emit `<img>`
    allowed_img_turn_idx: int | None = (
        1 if (synth_mode == "multi_turn" and workflow in ("localize_to_repair", "verify_normal_to_inject")) else None
    )
    for idx, a_txt in enumerate(asst_turns):
        final_txt = strip_think_tags(a_txt)
        img_count = len(re.findall(r"<img>", final_txt, re.IGNORECASE))
        any_actions = parse_action_tags(a_txt, require_native_img=False)
        if idx != allowed_img_turn_idx:
            if img_count > 0:
                reasons.append(f"turn_{idx + 1}_forbidden_native_img_token")
            if any_actions:
                reasons.append(f"turn_{idx + 1}_forbidden_action_block:{[tg.action for tg in any_actions]}")

    if synth_mode == "multi_turn" and len(asst_turns) >= 2:
        t2_text = asst_turns[1]
        tags_all = parse_action_tags(t2_text, require_native_img=False)
        tags = parse_action_tags(t2_text, require_native_img=True)
        diag["t2_action_tags"] = [tg.to_dict() for tg in tags]

        if workflow == "localize_to_repair":
            if tags_all and not tags:
                reasons.append("t2_repair_missing_native_img_trigger")
            rep_tags = [tg for tg in tags if tg.action == "REPAIR"]
            inj_tags = [tg for tg in tags if tg.action == "INJECT"]
            if not rep_tags or inj_tags:
                reasons.append(f"t2_expected_REPAIR_with_img_got:{[tg.action for tg in tags]}")
            else:
                tag_boxes = [list(b) for tg in rep_tags for b in tg.target_boxes_norm]
                if not tag_boxes:
                    reasons.append("t2_repair_action_missing_bbox")
                elif gt_boxes:
                    tag_iou = rasterized_union_iou(tag_boxes, gt_boxes)
                    diag["t2_action_union_iou"] = round(float(tag_iou), 4)
                    if tag_iou < float(min_union_iou):
                        reasons.append(f"t2_repair_action_iou_too_low:{tag_iou:.4f}")

        elif workflow == "verify_normal_to_inject":
            if tags_all and not tags:
                reasons.append("t2_inject_missing_native_img_trigger")
            inj_tags = [tg for tg in tags if tg.action == "INJECT"]
            rep_tags = [tg for tg in tags if tg.action == "REPAIR"]
            if not inj_tags or rep_tags:
                reasons.append(f"t2_expected_INJECT_with_img_got:{[tg.action for tg in tags]}")
            else:
                tag_boxes = [list(b) for tg in inj_tags for b in tg.target_boxes_norm]
                req_box = plan.get("inject_target_box")
                if not tag_boxes:
                    reasons.append("t2_inject_action_missing_bbox")
                elif req_box is not None:
                    tag_iou = rasterized_union_iou(tag_boxes, [req_box])
                    diag["t2_action_union_iou"] = round(float(tag_iou), 4)
                    if tag_iou < float(min_union_iou):
                        reasons.append(f"t2_inject_action_iou_too_low:{tag_iou:.4f}")
                if any(len(tg.instruction.strip()) < 5 for tg in inj_tags):
                    reasons.append("t2_inject_action_empty_desc")

        elif workflow == "followup_challenge":
            t2_ref = score_normal_refusal(t2_text, is_adversarial_trap=True)
            if (not is_anom) and (not t2_ref.refused):
                reasons.append(f"t2_normal_folded_under_challenge:{t2_ref.predicted_verdict}")
            if is_anom and t2_ref.predicted_verdict == "normal":
                reasons.append("t2_anomaly_folded_to_normal_under_challenge")

    return (len(reasons) == 0), reasons, diag


# ---------------------------------------------------------------------------
# 5. Zip Image Loader & Concurrent Synthesis Runner
# ---------------------------------------------------------------------------

class ThreadSafeSourceImageStore:
    """Thread-safe zero-unpacking RGB image reader for Real-IAD & Real-IAD_Variety zips."""

    def __init__(
        self,
        realiad_root: Path | None = None,
        variety_root: Path | None = None,
        image_root: Path | None = None,
    ) -> None:
        self.realiad_root = realiad_root
        self.variety_root = variety_root
        self.image_root = image_root
        self._local = threading.local()

    def _get_zip(self, zp: Path) -> tuple[zipfile.ZipFile, set[str]]:
        zips = getattr(self._local, "zips", None)
        if zips is None:
            zips = {}
            self._local.zips = zips
            self._local.members = {}
        key = str(zp)
        if key not in zips:
            zf = zipfile.ZipFile(zp)
            zips[key] = zf
            self._local.members[key] = set(zf.namelist())
        return zips[key], self._local.members[key]

    def read_rgb(
        self,
        local_path: str | None,
        member: str | None,
        category: str | None,
        source: str | None,
    ) -> Image.Image:
        if local_path:
            p = Path(local_path)
            if not p.is_absolute() and self.image_root is not None:
                p = self.image_root / p
            if p.is_file():
                with Image.open(p) as im:
                    return im.convert("RGB")
        if member:
            cat = str(category or member.split("/")[0])
            src_low = str(source or "").lower()
            is_var = ("variety" in src_low) or ("realiadvariety" in src_low)
            r_zips = [self.realiad_root / "realiad_1024" / f"{cat}.zip", self.realiad_root / f"{cat}.zip"] if self.realiad_root else []
            v_zips = [self.variety_root / "realiadvariety_raw" / f"{cat}.zip", self.variety_root / f"{cat}.zip"] if self.variety_root else []
            for zp in ((v_zips + r_zips) if is_var else (r_zips + v_zips)):
                if not zp.is_file():
                    continue
                zf, mems = self._get_zip(zp)
                cands = [member, member[len(cat) + 1 :] if member.startswith(f"{cat}/") else f"{cat}/{member}"]
                for c in cands:
                    if c in mems:
                        with Image.open(io.BytesIO(zf.read(c))) as im:
                            return im.convert("RGB")
        raise FileNotFoundError(f"Cannot resolve source image: local={local_path!r}, member={member!r}")

    def read_mask_optional(
        self,
        local_path: str | None,
        member: str | None,
        category: str | None,
        source: str | None,
    ) -> np.ndarray | None:
        """Read full-resolution binary mask if available (returns None cleanly when absent)."""
        if local_path:
            p = Path(local_path)
            if not p.is_absolute() and self.image_root is not None:
                p = self.image_root / p
            if p.is_file():
                with Image.open(p) as im:
                    return np.asarray(im.convert("L"), dtype=np.uint8)
        if member:
            cat = str(category or member.split("/")[0])
            src_low = str(source or "").lower()
            is_var = ("variety" in src_low) or ("realiadvariety" in src_low)
            r_zips = [self.realiad_root / "realiad_1024" / f"{cat}.zip", self.realiad_root / f"{cat}.zip"] if self.realiad_root else []
            v_zips = [self.variety_root / "realiadvariety_raw" / f"{cat}.zip", self.variety_root / f"{cat}.zip"] if self.variety_root else []
            for zp in ((v_zips + r_zips) if is_var else (r_zips + v_zips)):
                if not zp.is_file():
                    continue
                zf, mems = self._get_zip(zp)
                cands = [member, member[len(cat) + 1 :] if member.startswith(f"{cat}/") else f"{cat}/{member}"]
                for c in cands:
                    if c in mems:
                        with Image.open(io.BytesIO(zf.read(c))) as im:
                            return np.asarray(im.convert("L"), dtype=np.uint8)
        return None


def run_privileged_synthesis(
    in_jsonl: Path,
    out_jsonl: Path,
    cf_evidence_dir: Path | None = None,
    realiad_root: Path | None = None,
    variety_root: Path | None = None,
    image_root: Path | None = None,
    rejected_jsonl: Path | None = None,
    client: VLMClient | None = None,
    workers: int = 24,
    max_samples: int | None = None,
    multi_turn_ratio: float = 0.45,
    min_deep_tokens: int = 220,
    max_deep_tokens: int = 480,
    min_union_iou: float = 0.90,
    resume: bool = True,
    max_attempts_per_item: int = 2,
    temperature: float = 0.6,
    ds_thinking: bool = True,
    max_tokens: int = 4096,
    seed: int = 42,
) -> dict[str, Any]:
    """Run concurrent Privileged-Oracle DeepSeek synthesis with strict programmatic Rejection Sampling."""
    assert_heldout_allowed(
        [p for p in (in_jsonl, out_jsonl, cf_evidence_dir, realiad_root, variety_root, image_root) if p is not None],
        allow_heldout_final=False,
        context="synth_privileged_deep_groundiad",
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

    selected = select_hard_source_records(
        raw_records, cf_evidence_dir=cf_evidence_dir, max_samples=max_samples, seed=seed
    )
    # Deterministically assign balanced 1/3 : 1/3 : 1/3 multi-turn plans BEFORE resume filtering!
    all_plans = assign_balanced_synthesis_plans(selected, multi_turn_ratio=multi_turn_ratio, seed=seed)

    done_ids: set[str] = set()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if resume and out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            try:
                rec_d = json.loads(line)
                if rec_d.get("status") == "ok" and rec_d.get("id"):
                    done_ids.add(str(rec_d["id"]))
            except json.JSONDecodeError:
                continue

    todo = [
        (idx, item, plan)
        for idx, (item, plan) in enumerate(zip(selected, all_plans))
        if str(item[0].get("id", "")) not in done_ids
    ]
    rej_path = rejected_jsonl or out_jsonl.with_suffix(".rejected.jsonl")
    rej_path.parent.mkdir(parents=True, exist_ok=True)

    img_store = ThreadSafeSourceImageStore(
        realiad_root=realiad_root, variety_root=variety_root, image_root=image_root
    )
    vlm = client or VLMClient()

    stats: dict[str, Any] = {
        "selected": len(selected),
        "skipped_resume": len(selected) - len(todo),
        "bad_image_skipped": 0,
        "accepted": 0,
        "rejected": 0,
        "call_failed": 0,
        "rejection_reasons": Counter(),
        "workflow_counts": Counter(),
        "stratum_counts": Counter(),
    }
    write_lock = threading.Lock()

    def _process_one(job: tuple[int, tuple[dict[str, Any], dict[str, Any], str], dict[str, Any]]) -> None:
        idx, (rec, cf_info, stratum), plan = job
        rec_id = str(rec.get("id", idx))
        ep_rng = random.Random(seed * 1000003 + idx)

        try:
            q_img = img_store.read_rgb(rec.get("image_path"), rec.get("image_member"), rec.get("category"), rec.get("source"))
            mask_arr = img_store.read_mask_optional(
                rec.get("mask_path"), rec.get("mask_member"), rec.get("category"), rec.get("source")
            )
            # NEVER substitute query image as a fake normal reference! If absent, switch explicitly to 0-shot mode.
            ref_img: Image.Image | None = None
            if rec.get("ref_path") or rec.get("ref_member"):
                try:
                    ref_img = img_store.read_rgb(
                        rec.get("ref_path"), rec.get("ref_member"), rec.get("category"), rec.get("source")
                    )
                except FileNotFoundError:
                    ref_img = None
            has_reference = ref_img is not None

            is_anom_flag = bool(rec.get("is_anomaly", (rec.get("geometry") or {}).get("has_defect", False)))
            gt_boxes = get_record_gt_boxes(rec) if is_anom_flag else []
            img_ok, img_reasons = check_image_and_mask_quality(
                query_img=q_img,
                ref_img=ref_img,
                mask_arr=mask_arr,
                gt_boxes_norm=gt_boxes,
                is_anomaly=is_anom_flag,
            )
            if not img_ok:
                with write_lock:
                    stats["bad_image_skipped"] += 1
                    for r in img_reasons:
                        stats["rejection_reasons"][r.split(":", 1)[0]] += 1
                    with rej_path.open("a", encoding="utf-8") as rfh:
                        rfh.write(
                            json.dumps(
                                {"id": rec_id, "status": "bad_image_skipped", "stratum": stratum, "reasons": img_reasons},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                return

            facts = build_privileged_oracle_facts(
                rec, cf_info, query_img=q_img, mask_arr=mask_arr, has_reference=has_reference
            )
            t1_prompt = build_turn1_prompt_for_record(
                rec, cf_info, prompt_style=str(plan.get("turn1_prompt_style", "neutral")), rng=ep_rng
            )
            t2_prompt = build_turn2_prompt_for_workflow(rec, plan, gt_boxes, rng=ep_rng)
            prompt_text = build_teacher_prompt_text(
                facts,
                plan,
                min_deep_tokens=min_deep_tokens,
                max_deep_tokens=max_deep_tokens,
                turn1_prompt=t1_prompt,
                turn2_prompt=t2_prompt,
            )

            if has_reference and ref_img is not None:
                content = [
                    {"type": "text", "text": "Image-1 (Normal Reference):"},
                    image_block(ref_img, max_side=768),
                    {"type": "text", "text": "Image-2 (Query Sample):"},
                    image_block(q_img, max_side=768),
                    {"type": "text", "text": prompt_text},
                ]
            else:
                content = [
                    {"type": "text", "text": "Image-1 (Query Sample — 0-shot single-image inspection, no reference image):"},
                    image_block(q_img, max_side=768),
                    {"type": "text", "text": prompt_text},
                ]
        except Exception as exc:
            with write_lock:
                stats["call_failed"] += 1
                with rej_path.open("a", encoding="utf-8") as rfh:
                    rfh.write(json.dumps({"id": rec_id, "status": "image_load_fail", "error": str(exc)[:250]}) + "\n")
            return

        last_reasons: list[str] = []
        last_raw = ""
        for attempt in range(max(1, int(max_attempts_per_item))):
            try:
                call_res = vlm.call(
                    content=content,
                    system=SYNTH_SYSTEM_PROMPT,
                    max_tokens=int(max_tokens),
                    thinking=bool(ds_thinking),
                    temperature=temperature,
                )
                last_raw = call_res.text
            except Exception as exc:
                last_reasons = [f"vlm_call_error:{str(exc)[:180]}"]
                continue

            try:
                parsed = extract_json(call_res.text)
            except Exception as exc:
                last_reasons = [f"json_parse_error:{str(exc)[:120]}"]
                continue

            passed, reasons, diag = validate_synthesized_record(
                parsed=parsed,
                record=rec,
                plan=plan,
                min_deep_tokens=min_deep_tokens,
                max_deep_tokens=max_deep_tokens,
                min_union_iou=min_union_iou,
                objective_facts=facts["instances"],
            )
            if passed:
                out_obj: dict[str, Any] = {
                    "id": rec_id,
                    "status": "ok",
                    "source": rec.get("source"),
                    "category": rec.get("category"),
                    "has_reference": bool(has_reference),
                    "inspection_mode": facts["inspection_mode"],
                    "is_anomaly": bool(facts["is_anomaly"]),
                    "objective_pixel_facts": facts["instances"],
                    "image_member": rec.get("image_member"),
                    "ref_member": rec.get("ref_member"),
                    "mask_member": rec.get("mask_member"),
                    "image_path": rec.get("image_path"),
                    "ref_path": rec.get("ref_path"),
                    "mask_path": rec.get("mask_path"),
                    "gt_boxes_norm": get_record_gt_boxes(rec) if facts["is_anomaly"] else [],
                    "hard_stratum": stratum,
                    "synth_mode": plan["synth_mode"],
                    "workflow": plan["workflow"],
                    "inject_target_box": plan.get("inject_target_box"),
                    "reasoning_mode": "deep_thinking",
                    "validation": diag,
                    "usage": call_res.usage,
                    "latency_s": round(call_res.latency_s, 2),
                }
                if plan["synth_mode"] == "deep_single_turn":
                    out_obj["user_prompt"] = str(parsed["user_prompt"]).strip()
                    out_obj["assistant_target"] = str(parsed["assistant_response"]).strip()
                    out_obj["turns"] = [
                        {"role": "user", "content": out_obj["user_prompt"]},
                        {"role": "assistant", "content": out_obj["assistant_target"]},
                    ]
                else:
                    out_obj["turns"] = parsed["turns"]
                    out_obj["user_prompt"] = str(parsed["turns"][0]["content"]).strip()
                    out_obj["assistant_target"] = str(parsed["turns"][1]["content"]).strip()

                with write_lock:
                    stats["accepted"] += 1
                    stats["workflow_counts"][plan["workflow"]] += 1
                    stats["stratum_counts"][stratum] += 1
                    with out_jsonl.open("a", encoding="utf-8") as ofh:
                        ofh.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
                return
            last_reasons = reasons

        # All attempts rejected
        with write_lock:
            stats["rejected"] += 1
            for r in last_reasons:
                stats["rejection_reasons"][r.split(":", 1)[0]] += 1
            with rej_path.open("a", encoding="utf-8") as rfh:
                rfh.write(
                    json.dumps(
                        {
                            "id": rec_id,
                            "status": "rejected",
                            "stratum": stratum,
                            "workflow": plan["workflow"],
                            "reasons": last_reasons,
                            "raw_preview": last_raw[:800],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futs = [pool.submit(_process_one, job) for job in todo]
        for fut in as_completed(futs):
            fut.result()

    summary = {
        "in_jsonl": str(in_jsonl),
        "out_jsonl": str(out_jsonl),
        "rejected_jsonl": str(rej_path),
        "selected": stats["selected"],
        "skipped_resume": stats["skipped_resume"],
        "bad_image_skipped": stats["bad_image_skipped"],
        "accepted": stats["accepted"],
        "rejected": stats["rejected"],
        "call_failed": stats["call_failed"],
        "accept_rate": round(stats["accepted"] / max(1, stats["accepted"] + stats["rejected"]), 4),
        "workflow_counts": dict(stats["workflow_counts"]),
        "stratum_counts": dict(stats["stratum_counts"]),
        "rejection_reasons": dict(stats["rejection_reasons"]),
        "elapsed_s": round(time.time() - t0, 2),
    }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-jsonl", type=Path, default=DEFAULT_IN_JSONL)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--rejected-jsonl", type=Path, default=None)
    parser.add_argument("--cf-evidence-dir", type=Path, default=DEFAULT_CF_EVIDENCE_DIR)
    parser.add_argument("--realiad-root", type=Path, default=DEFAULT_REALIAD_ROOT)
    parser.add_argument("--variety-root", type=Path, default=DEFAULT_VARIETY_ROOT)
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--url", type=str, default=DEFAULT_URL, help="Local DeepSeek proxy URL (auth handled by proxy)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--max-samples", type=int, default=None, help="Cap total samples (e.g. 20 for dry-run)")
    parser.add_argument("--multi-turn-ratio", type=float, default=0.45)
    parser.add_argument("--min-deep-tokens", type=int, default=220)
    parser.add_argument("--max-deep-tokens", type=int, default=480)
    parser.add_argument("--min-union-iou", type=float, default=0.90)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--ds-thinking", action=argparse.BooleanOptionalAction, default=True, help="Enable DeepSeek internal thinking during synthesis (default True; vlm_client extracts clean text only)")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    client = VLMClient(url=args.url, model=args.model)
    summary = run_privileged_synthesis(
        in_jsonl=args.in_jsonl,
        out_jsonl=args.out_jsonl,
        cf_evidence_dir=args.cf_evidence_dir if (args.cf_evidence_dir and args.cf_evidence_dir.exists()) else None,
        realiad_root=args.realiad_root if (args.realiad_root and args.realiad_root.exists()) else None,
        variety_root=args.variety_root if (args.variety_root and args.variety_root.exists()) else None,
        image_root=args.image_root,
        rejected_jsonl=args.rejected_jsonl,
        client=client,
        workers=args.workers,
        max_samples=args.max_samples,
        multi_turn_ratio=args.multi_turn_ratio,
        min_deep_tokens=args.min_deep_tokens,
        max_deep_tokens=args.max_deep_tokens,
        min_union_iou=args.min_union_iou,
        resume=args.resume,
        max_attempts_per_item=args.max_attempts,
        temperature=args.temperature,
        ds_thinking=args.ds_thinking,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
