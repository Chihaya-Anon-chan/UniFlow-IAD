"""Reusable evaluation primitives for MMAD, MMAD-BBox, and IAD-OpenBench (Track 2).

Covers:
  1. Held-out benchmark lineage guard (`is_heldout_path_or_name`, `assert_heldout_allowed`).
  2. Zero-unpacking `MMADImageStore` reading directly from MMAD `.zip` archives or folders.
  3. `MMAD` 4-way MCQ loader, multi-format answer parser, and per-category / per-question_type scorer.
  4. `MMAD-BBox` referring grounding loader, multi-format BBox parser, 2D IoU math, IoU@0.5 / mIoU.
  5. `IAD-OpenBench` 4-dim open-ended evaluation:
       - 5-point grounded inspection rubric via `VLMClient` (existence, spatial/scale against GT
         geometry, morphology fidelity, severity/root-cause quality, hallucination penalty)
       - Anti-sycophancy normal-refusal accuracy on adversarial normal traps
       - Spatial BBox grounding accuracy
       - Text-image counterfactual consistency against FIXPOINT CGF anomaly fields
"""

from __future__ import annotations

import io
import json
import math
import random
import re
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from PIL import Image

from iadu.data.lineage import is_heldout
from iadu.data.vlm_client import VLMClient, extract_json, image_block


# ---------------------------------------------------------------------------
# 1. Held-out Guard & Zero-Unpacking MMAD Image Store
# ---------------------------------------------------------------------------

_HELDOUT_TOKENS: frozenset[str] = frozenset({
    "mmad",
    "mmad_bbox",
    "mmad_bbox_meta",
    "mvtec",
    "mvtec_ad",
    "ds_mvtec",
    "visa",
    "mvtec_loco",
    "mvtec_loco_ad",
    "goodsad",
    "anomaly56k_old",
    "defect_spectrum_mvtec",
    "defect_spectrum_visa",
    "imdd_mvtec_subset",
})

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)


def has_unclosed_think(text: str) -> bool:
    """Return True if `text` contains an unclosed `<think>` draft with no matching `</think>`."""
    if not text:
        return False
    rem = _THINK_BLOCK_RE.sub("", text)
    return bool(_THINK_OPEN_RE.search(rem))


def strip_think_tags(text: str) -> str:
    """Remove `<think>...</think>` wrappers and discard any unclosed `<think>...` draft completely.

    If generation hit `max_new_tokens` inside `<think>` without emitting `</think>`, everything
    from the unclosed `<think>` onward is stripped (returning `""` when no final answer exists
    outside `<think>`), so draft coordinates/choices are NEVER mis-scored as final predictions.
    """
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if _THINK_OPEN_RE.search(cleaned):
        # Drop the unclosed thinking draft completely (keep only any finalized text before `<think>`)
        cleaned = _THINK_OPEN_RE.split(cleaned, maxsplit=1)[0]
    elif _THINK_CLOSE_RE.search(cleaned):
        # Rare orphan closing tag without opening tag: keep only text after `</think>`
        cleaned = _THINK_CLOSE_RE.split(cleaned, maxsplit=1)[1]
    return cleaned.strip()


def _tokenize_lineage(value: str | Path) -> list[str]:
    raw = str(value).strip()
    if not raw:
        return []
    tokens: list[str] = []
    for part in re.split(r"[/\\:]+", raw):
        if not part:
            continue
        stem = Path(part).stem if "." in part else part
        for candidate in (part, stem):
            norm = candidate.lower().replace("-", "_").strip()
            if norm:
                tokens.append(norm)
    return tokens


def is_heldout_path_or_name(target: str | Path | Sequence[str | Path]) -> bool:
    """Return True if a dataset name or filesystem path touches MMAD/MVTec/VisA/LOCO/GoodsAD."""
    items = [target] if isinstance(target, (str, Path)) else list(target)
    tokens: list[str] = []
    for it in items:
        if it is None:
            continue
        tokens.extend(_tokenize_lineage(it))
    if not tokens:
        return False
    return bool(set(tokens) & _HELDOUT_TOKENS) or is_heldout(tokens)


def assert_heldout_allowed(
    targets: str | Path | Sequence[str | Path],
    allow_heldout_final: bool,
    context: str = "evaluation",
) -> None:
    """Hard gate: refuse any held-out dataset/path unless `--allow-heldout-final` is set."""
    if not allow_heldout_final and is_heldout_path_or_name(targets):
        raise PermissionError(
            f"REFUSED ({context}): target {targets!r} belongs to a locked held-out benchmark "
            f"(MMAD / MVTec-AD / VisA / MVTec-LOCO / GoodsAD). "
            f"Pass --allow-heldout-final ONLY for locked final reporting."
        )


class MMADImageStore:
    """Reads MMAD/MVTec/VisA/LOCO/GoodsAD images directly from `.zip` archives or directories."""

    def __init__(self, mmad_root: str | Path) -> None:
        self.root = Path(mmad_root)
        self._zips: dict[str, zipfile.ZipFile] = {}
        self._members: dict[str, set[str]] = {}

    def _get_zip(self, top_name: str) -> tuple[zipfile.ZipFile, set[str]] | None:
        zpath = self.root / f"{top_name}.zip"
        if not zpath.is_file():
            return None
        key = str(zpath)
        if key not in self._zips:
            zf = zipfile.ZipFile(zpath)
            self._zips[key] = zf
            self._members[key] = set(zf.namelist())
        return self._zips[key], self._members[key]

    def open_rgb(self, rel_path: str) -> Image.Image:
        rel_clean = rel_path.lstrip("/")
        direct = self.root / rel_clean
        if direct.is_file():
            with Image.open(direct) as im:
                return im.convert("RGB")

        parts = rel_clean.split("/", 1)
        top = parts[0]
        zip_bundle = self._get_zip(top)
        if zip_bundle is not None:
            zf, members = zip_bundle
            for cand in (rel_clean, parts[1] if len(parts) > 1 else rel_clean):
                if cand in members:
                    data = zf.read(cand)
                    with Image.open(io.BytesIO(data)) as im:
                        return im.convert("RGB")

        raise FileNotFoundError(f"Image {rel_path!r} not found under {self.root} (dir or .zip)")

    def close(self) -> None:
        for zf in self._zips.values():
            zf.close()
        self._zips.clear()
        self._members.clear()


# ---------------------------------------------------------------------------
# 2. MMAD 4-Way MCQ Loader, Parser & Scorer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MMADQuestion:
    sample_id: str
    image_key: str
    dataset: str
    category: str
    turn_idx: int
    question: str
    options: dict[str, str]
    answer: str
    question_type: str
    similar_templates: tuple[str, ...] = ()
    random_templates: tuple[str, ...] = ()


def load_mmad_mcq(
    mmad_json_path: str | Path,
    datasets: Sequence[str] | None = None,
    question_types: Sequence[str] | None = None,
    max_items: int | None = None,
    seed: int = 0,
) -> list[MMADQuestion]:
    """Load MMAD 4-way MCQ turns from `MMAD/mmad.json`."""
    raw = json.loads(Path(mmad_json_path).read_text(encoding="utf-8"))
    ds_filter = {d.lower() for d in datasets} if datasets else None
    qt_filter = {q.lower() for q in question_types} if question_types else None

    items: list[MMADQuestion] = []
    for img_key, meta in raw.items():
        parts = img_key.split("/")
        ds_name = parts[0] if parts else "unknown"
        cat_name = parts[1] if len(parts) > 1 else "unknown"
        if ds_filter is not None and ds_name.lower() not in ds_filter:
            continue
        sim_t = tuple(meta.get("similar_templates") or ())
        rnd_t = tuple(meta.get("random_templates") or ())
        for t_idx, turn in enumerate(meta.get("conversation") or ()):
            q_type = str(turn.get("type", "Unknown"))
            if qt_filter is not None and q_type.lower() not in qt_filter:
                continue
            opts = {str(k).strip().upper(): str(v).strip() for k, v in (turn.get("Options") or {}).items()}
            ans = str(turn.get("Answer", "")).strip().upper()
            if not opts or not ans:
                continue
            items.append(
                MMADQuestion(
                    sample_id=f"{img_key}#q{t_idx}",
                    image_key=img_key,
                    dataset=ds_name,
                    category=cat_name,
                    turn_idx=t_idx,
                    question=str(turn.get("Question", "")).strip(),
                    options=opts,
                    answer=ans,
                    question_type=q_type,
                    similar_templates=sim_t,
                    random_templates=rnd_t,
                )
            )

    if max_items is not None and len(items) > max_items:
        rng = random.Random(seed)
        items = rng.sample(items, max_items)
    return items


def format_mmad_mcq_prompt(
    q: MMADQuestion,
    num_refs: int = 1,
    has_counterfactual: bool = False,
) -> str:
    """Format a multi-image MMAD MCQ prompt for SenseNova-U1.5."""
    lines: list[str] = []
    for i in range(num_refs):
        lines.append(f"Image-{i + 1} (Normal Reference): <image>")
    q_idx = num_refs + 1
    lines.append(f"Image-{q_idx} (Query Image): <image>")
    if has_counterfactual:
        lines.append(
            f"Image-{q_idx + 1} (Stage-1 Pixel-Space Restoration Field Overlay): <image>"
        )
    lines.append("")
    lines.append(f"Inspect Image-{q_idx} ({q.category.replace('_', ' ')}) and answer the multiple-choice question.")
    lines.append(f"Question: {q.question}")
    for letter in sorted(q.options):
        lines.append(f"{letter}. {q.options[letter]}")
    valid_letters = "/".join(sorted(q.options))
    lines.append(f"Reply with the single best option letter ({valid_letters}) in the format 'Answer: <LETTER>'.")
    return "\n".join(lines)


def parse_mcq_choice(text: str, options: dict[str, str] | None = None) -> str | None:
    """Extract the predicted option letter (e.g. A/B/C/D) from free-form VLM output."""
    cleaned = strip_think_tags(text)
    if not cleaned:
        return None
    valid = {k.strip().upper() for k in options} if options else {"A", "B", "C", "D", "E"}
    letter_group = "|".join(sorted(valid))

    # 1. Try JSON payload if present
    try:
        obj = extract_json(cleaned)
        if isinstance(obj, dict):
            for key in ("answer", "choice", "option", "prediction"):
                val = obj.get(key)
                if isinstance(val, str):
                    m = re.match(rf"^\s*\(?({letter_group})\)?[\.\s]*$", val.strip(), re.IGNORECASE)
                    if m:
                        return m.group(1).upper()
    except ValueError:
        pass

    # 2. Explicit answer phrases (search last match first in case of brief reasoning)
    explicit_patterns = [
        rf"(?:final\s+)?(?:answer|choice|option)\s*(?:is|:|=)\s*[\*\(\[\s]*({letter_group})\b",
        rf"the\s+correct\s+(?:answer|option|choice)\s+is\s*[\*\(\[\s]*({letter_group})\b",
        rf"^\s*[\*\(\[]*({letter_group})[\*\)\]\.\:\s]*$",
        rf"^\s*\(?({letter_group})\)?[\.\:\)]\s+\S+",
    ]
    for pat in explicit_patterns:
        matches = list(re.finditer(pat, cleaned, re.IGNORECASE | re.MULTILINE))
        if matches:
            return matches[-1].group(1).upper()

    # 3. Standalone letter in short response or final line
    last_line = cleaned.splitlines()[-1].strip()
    m_last = re.search(rf"\b({letter_group})\b", last_line)
    if m_last and len(last_line) <= 24:
        return m_last.group(1).upper()

    # 4. Option text fallback (e.g. model replies "Yes." or "Top right.")
    if options:
        norm_text = re.sub(r"\s+", " ", cleaned.lower()).strip(" .!?:;")
        # Exact match first
        for letter, opt_val in options.items():
            opt_norm = re.sub(r"\s+", " ", opt_val.lower()).strip(" .!?:;")
            if opt_norm and norm_text == opt_norm:
                return letter.upper()
        # Unique substring match
        hits = []
        for letter, opt_val in options.items():
            opt_norm = re.sub(r"\s+", " ", opt_val.lower()).strip(" .!?:;")
            if len(opt_norm) >= 3 and re.search(rf"\b{re.escape(opt_norm)}\b", norm_text):
                hits.append(letter.upper())
        if len(hits) == 1:
            return hits[0]

    # 5. Last resort: any isolated `(A)` / `**B**` token
    m_wrap = list(re.finditer(rf"(?:\(({letter_group})\)|\*\*({letter_group})\*\*)", cleaned))
    if m_wrap:
        g = m_wrap[-1]
        return (g.group(1) or g.group(2)).upper()

    return None


def score_mmad_mcq(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall + per-dataset + per-question_type + per-category MCQ accuracy."""
    total = len(records)
    if total == 0:
        return {
            "count": 0,
            "accuracy": 0.0,
            "parse_rate": 0.0,
            "unclosed_think_count": 0,
            "unclosed_think_rate": 0.0,
            "macro_question_type_acc": 0.0,
            "macro_category_acc": 0.0,
            "by_question_type": {},
            "by_category": {},
            "by_dataset": {},
        }

    correct = 0
    parsed = 0
    unclosed_cnt = 0
    by_qtype: dict[str, list[int]] = defaultdict(list)
    by_cat: dict[str, list[int]] = defaultdict(list)
    by_ds: dict[str, list[int]] = defaultdict(list)

    for rec in records:
        gt = str(rec["answer"]).strip().upper()
        resp_str = str(rec.get("response", "")) if "response" in rec else ""
        is_unclosed = bool(rec.get("unclosed_think")) if "unclosed_think" in rec else has_unclosed_think(resp_str)
        if is_unclosed:
            unclosed_cnt += 1
        pred = rec.get("predicted_choice")
        if pred is None and "response" in rec:
            pred = parse_mcq_choice(resp_str, rec.get("options"))
        is_parsed = pred is not None
        is_ok = int(is_parsed and str(pred).strip().upper() == gt)
        parsed += int(is_parsed)
        correct += is_ok
        by_qtype[str(rec.get("question_type", "Unknown"))].append(is_ok)
        by_cat[str(rec.get("category", "unknown"))].append(is_ok)
        by_ds[str(rec.get("dataset", "unknown"))].append(is_ok)

    def _agg(bucket: dict[str, list[int]]) -> dict[str, dict[str, float]]:
        return {
            k: {"count": len(v), "accuracy": round(float(np.mean(v)), 4)}
            for k, v in sorted(bucket.items())
        }

    qtype_agg = _agg(by_qtype)
    cat_agg = _agg(by_cat)
    ds_agg = _agg(by_ds)
    return {
        "count": total,
        "accuracy": round(correct / total, 4),
        "parse_rate": round(parsed / total, 4),
        "unclosed_think_count": unclosed_cnt,
        "unclosed_think_rate": round(unclosed_cnt / total, 4),
        "macro_question_type_acc": round(float(np.mean([v["accuracy"] for v in qtype_agg.values()])), 4),
        "macro_category_acc": round(float(np.mean([v["accuracy"] for v in cat_agg.values()])), 4),
        "by_question_type": qtype_agg,
        "by_category": cat_agg,
        "by_dataset": ds_agg,
    }


# ---------------------------------------------------------------------------
# 3. MMAD-BBox Referring Grounding Loader, Parser & IoU Math
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MMADBBoxItem:
    sample_id: str
    image_path: str
    dataset: str
    category: str
    width: int
    height: int
    gt_boxes_px: tuple[tuple[float, float, float, float], ...]
    gt_boxes_norm: tuple[tuple[float, float, float, float], ...]
    similar_templates: tuple[str, ...] = ()
    random_templates: tuple[str, ...] = ()


def load_mmad_bbox(
    bbox_json_path: str | Path,
    datasets: Sequence[str] | None = None,
    max_items: int | None = None,
    seed: int = 0,
) -> list[MMADBBoxItem]:
    """Load MMAD-BBox referring grounding samples from `MMAD/mmad_bbox.json`."""
    raw = json.loads(Path(bbox_json_path).read_text(encoding="utf-8"))
    ds_filter = {d.lower() for d in datasets} if datasets else None
    items: list[MMADBBoxItem] = []

    entries = raw.items() if isinstance(raw, dict) else enumerate(raw)
    for key, meta in entries:
        img_path = str(meta.get("image_path") or key)
        ds_name = str(meta.get("dataset") or img_path.split("/")[0])
        cat_name = str(meta.get("category") or (img_path.split("/")[1] if "/" in img_path else "unknown"))
        if ds_filter is not None and ds_name.lower() not in ds_filter:
            continue
        w = int(meta.get("width") or 1000)
        h = int(meta.get("height") or 1000)
        raw_boxes = meta.get("gt_boxes") or []
        px_boxes: list[tuple[float, float, float, float]] = []
        norm_boxes: list[tuple[float, float, float, float]] = []
        for b in raw_boxes:
            if len(b) != 4:
                continue
            x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            if x1 > x2:
                x1, x2 = x2, x1
            if y1 > y2:
                y1, y2 = y2, y1
            px_boxes.append((x1, y1, x2, y2))
            norm_boxes.append((
                max(0.0, min(1.0, x1 / max(w, 1))),
                max(0.0, min(1.0, y1 / max(h, 1))),
                max(0.0, min(1.0, x2 / max(w, 1))),
                max(0.0, min(1.0, y2 / max(h, 1))),
            ))
        if not norm_boxes:
            continue
        items.append(
            MMADBBoxItem(
                sample_id=str(key),
                image_path=img_path,
                dataset=ds_name,
                category=cat_name,
                width=w,
                height=h,
                gt_boxes_px=tuple(px_boxes),
                gt_boxes_norm=tuple(norm_boxes),
                similar_templates=tuple(meta.get("similar_templates") or ()),
                random_templates=tuple(meta.get("random_templates") or ()),
            )
        )

    if max_items is not None and len(items) > max_items:
        rng = random.Random(seed)
        items = rng.sample(items, max_items)
    return items


CoordMode = Literal["auto", "norm_01", "norm_1000", "norm1", "norm1000", "pixel"]


def _canonicalize_coord_mode(coord_mode: str) -> Literal["auto", "norm_01", "norm_1000", "pixel"]:
    m = str(coord_mode or "auto").strip().lower()
    if m == "auto":
        return "auto"
    if m in ("norm_01", "norm1", "01"):
        return "norm_01"
    if m in ("norm_1000", "norm1000", "1000"):
        return "norm_1000"
    if m in ("pixel", "px"):
        return "pixel"
    raise ValueError(f"Unsupported coord_mode/bbox_coord_scale: {coord_mode!r}")


def format_mmad_bbox_prompt(
    item: MMADBBoxItem,
    num_refs: int = 1,
    has_counterfactual: bool = False,
    coord_scale: str = "auto",
) -> str:
    """Format a referring anomaly localization prompt requesting normalized `[x1, y1, x2, y2]`."""
    lines: list[str] = []
    for i in range(num_refs):
        lines.append(f"Image-{i + 1} (Normal Reference): <image>")
    q_idx = num_refs + 1
    lines.append(f"Image-{q_idx} (Query Image): <image>")
    if has_counterfactual:
        lines.append(
            f"Image-{q_idx + 1} (Stage-1 Pixel-Space Restoration Field Overlay): <image>"
        )
    lines.append("")
    canon_scale = _canonicalize_coord_mode(coord_scale)
    if canon_scale == "norm_1000":
        coord_spec = "normalized [0, 1000] integer coordinates"
    elif canon_scale == "pixel":
        coord_spec = f"pixel coordinates within [0, {item.width}] x [0, {item.height}]"
    else:
        coord_spec = "normalized [0, 1] coordinates"
    lines.append(
        f"Locate the defect region on the query {item.category.replace('_', ' ')} (Image-{q_idx}) "
        f"by comparing against the normal reference. "
        f"Output the defect bounding box in {coord_spec} as "
        f"'BBox: [x1, y1, x2, y2]' (with x1 < x2 and y1 < y2)."
    )
    return "\n".join(lines)


def _normalize_box(
    coords: Sequence[float],
    image_width: int | None = None,
    image_height: int | None = None,
    coord_mode: CoordMode = "auto",
) -> list[float] | None:
    if len(coords) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(c) for c in coords)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(c) for c in (x1, y1, x2, y2)):
        return None
    if min(x1, y1, x2, y2) < -1e-6:
        return None

    canon_mode = _canonicalize_coord_mode(coord_mode)
    mx = max(x1, y1, x2, y2)
    if canon_mode == "norm_01":
        sx, sy = 1.0, 1.0
    elif canon_mode == "norm_1000":
        sx, sy = 1000.0, 1000.0
    elif canon_mode == "pixel":
        if not image_width or not image_height:
            return None
        sx, sy = float(image_width), float(image_height)
    else:  # auto
        if mx <= 1.0 + 1e-6:
            sx, sy = 1.0, 1.0
        elif mx <= 1000.0 + 1e-3 and (
            image_width is None
            or image_height is None
            or max(image_width, image_height) > 1000
            or (image_width == 1000 and image_height == 1000)
        ):
            # VLMs such as Qwen2.5/3/3.5-VL natively output [0, 1000] coords even on >1000px images;
            # never blindly divide [0, 1000] predictions by 1600/3000px original dimensions.
            sx, sy = 1000.0, 1000.0
        elif (
            image_width is not None
            and image_height is not None
            and max(x1, x2) <= image_width + 1e-3
            and max(y1, y2) <= image_height + 1e-3
        ):
            sx, sy = float(image_width), float(image_height)
        elif mx <= 1000.0 + 1e-3:
            sx, sy = 1000.0, 1000.0
        elif image_width is not None and image_height is not None:
            sx, sy = float(image_width), float(image_height)
        else:
            return None

    nx1, ny1, nx2, ny2 = x1 / sx, y1 / sy, x2 / sx, y2 / sy
    if nx1 > nx2:
        nx1, nx2 = nx2, nx1
    if ny1 > ny2:
        ny1, ny2 = ny2, ny1
    nx1, ny1 = max(0.0, min(1.0, nx1)), max(0.0, min(1.0, ny1))
    nx2, ny2 = max(0.0, min(1.0, nx2)), max(0.0, min(1.0, ny2))
    if (nx2 - nx1) <= 1e-6 or (ny2 - ny1) <= 1e-6:
        return None
    return [round(nx1, 6), round(ny1, 6), round(nx2, 6), round(ny2, 6)]


_NUM = r"\d+(?:\.\d+)?"
_PAIR_BOX_RE = re.compile(
    rf"<box>\s*\(?\s*({_NUM})\s*,\s*({_NUM})\s*\)?\s*,\s*\(?\s*({_NUM})\s*,\s*({_NUM})\s*\)?\s*</box>",
    re.IGNORECASE,
)
_BRACKET_4_RE = re.compile(
    rf"(?:\[|\()\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*(?:\]|\))"
)


def _try_parse_4_floats(seq: Any) -> list[float] | None:
    if not isinstance(seq, (list, tuple)) or len(seq) != 4:
        return None
    out: list[float] = []
    for item in seq:
        if isinstance(item, bool) or not isinstance(item, (int, float, str)):
            return None
        try:
            v = float(item)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(v):
            return None
        out.append(v)
    return out


def extract_bboxes(
    text: str,
    image_width: int | None = None,
    image_height: int | None = None,
    coord_mode: CoordMode = "auto",
) -> list[list[float]]:
    """Extract normalized `[x1, y1, x2, y2]` bounding boxes from free-form VLM output."""
    cleaned = strip_think_tags(text)
    if not cleaned:
        return []

    raw_boxes: list[list[float]] = []

    # 1. JSON fields (`bbox`, `bbox_norm`, `boxes`, `bboxes`), strictly defensive against malformed coords
    try:
        obj = extract_json(cleaned)
        if isinstance(obj, dict):
            for key in ("bbox_norm", "bbox", "box", "boxes", "bboxes"):
                val = obj.get(key)
                if isinstance(val, list) and val:
                    parsed_single = _try_parse_4_floats(val)
                    if parsed_single is not None:
                        raw_boxes.append(parsed_single)
                    else:
                        for sub in val:
                            parsed_sub = _try_parse_4_floats(sub)
                            if parsed_sub is not None:
                                raw_boxes.append(parsed_sub)
    except (ValueError, TypeError):
        pass

    # 2. `<box>(x1, y1), (x2, y2)</box>`
    if not raw_boxes:
        for m in _PAIR_BOX_RE.finditer(cleaned):
            raw_boxes.append([float(m.group(i)) for i in range(1, 5)])

    # 3. `[x1, y1, x2, y2]` or `(x1, y1, x2, y2)` (prioritize lines mentioning bbox/box/coord)
    if not raw_boxes:
        bbox_lines = [
            ln for ln in cleaned.splitlines()
            if re.search(r"\b(?:bbox|bounding\s*box|box|coord|location)\b", ln, re.IGNORECASE)
        ]
        search_targets = bbox_lines if bbox_lines else [cleaned]
        for tgt in search_targets:
            for m in _BRACKET_4_RE.finditer(tgt):
                raw_boxes.append([float(m.group(i)) for i in range(1, 5)])
        if not raw_boxes and bbox_lines:
            for m in _BRACKET_4_RE.finditer(cleaned):
                raw_boxes.append([float(m.group(i)) for i in range(1, 5)])

    normed: list[list[float]] = []
    for rb in raw_boxes:
        nb = _normalize_box(rb, image_width=image_width, image_height=image_height, coord_mode=coord_mode)
        if nb is not None and nb not in normed:
            normed.append(nb)
    return normed


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Exact 2D Intersection-over-Union for `[x1, y1, x2, y2]` boxes."""
    ax1, ay1, ax2, ay2 = (float(c) for c in box_a)
    bx1, by1, bx2, by2 = (float(c) for c in box_b)
    if ax1 > ax2:
        ax1, ax2 = ax2, ax1
    if ay1 > ay2:
        ay1, ay2 = ay2, ay1
    if bx1 > bx2:
        bx1, bx2 = bx2, bx1
    if by1 > by2:
        by1, by2 = by2, by1

    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def match_boxes_one_to_one(
    pred_boxes: Sequence[Sequence[float]],
    gt_boxes: Sequence[Sequence[float]],
    iou_threshold: float = 0.5,
) -> dict[str, float | int]:
    """Strict 1-to-1 Hungarian matching between predicted and GT boxes (prevents multi-box spam).

    Returns:
      - `matched_iou`: sum(matched_pair_ious) / max(len(pred), len(gt))  (penalizes both FN and FP)
      - `top1_iou`: max IoU of the single top-1 predicted box against GT boxes
      - `extra_boxes`: max(0, len(pred) - len(gt))
      - `extra_box_penalty`: extra_boxes / max(len(pred), 1)
      - `tp`, `fp`, `fn`, `f1`: strict 1-to-1 detection counts & F1 at `iou_threshold`
    """
    n_pred = len(pred_boxes)
    n_gt = len(gt_boxes)
    if n_gt == 0 or n_pred == 0:
        extra = max(0, n_pred - n_gt)
        return {
            "matched_iou": 0.0,
            "top1_iou": 0.0,
            "extra_boxes": extra,
            "extra_box_penalty": float(extra / max(n_pred, 1)) if n_pred > 0 else 0.0,
            "tp": 0,
            "fp": n_pred,
            "fn": n_gt,
            "f1": 0.0,
        }

    iou_mat = np.zeros((n_pred, n_gt), dtype=np.float64)
    for i, p in enumerate(pred_boxes):
        for j, g in enumerate(gt_boxes):
            iou_mat[i, j] = box_iou(p, g)

    top1_iou = float(iou_mat[0].max())

    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(-iou_mat)
        matched_ious = [float(iou_mat[r, c]) for r, c in zip(row_ind, col_ind)]
    except Exception:
        # Deterministic greedy 1-to-1 fallback
        used_r: set[int] = set()
        used_c: set[int] = set()
        matched_ious = []
        pairs = sorted(
            ((float(iou_mat[r, c]), r, c) for r in range(n_pred) for c in range(n_gt)),
            reverse=True,
        )
        for val, r, c in pairs:
            if r not in used_r and c not in used_c:
                used_r.add(r)
                used_c.add(c)
                matched_ious.append(val)

    denom = max(n_pred, n_gt)
    matched_iou = float(sum(matched_ious) / denom)
    tp = sum(1 for v in matched_ious if v >= iou_threshold)
    fp = n_pred - tp
    fn = n_gt - tp
    f1 = float((2.0 * tp) / (2.0 * tp + fp + fn)) if tp > 0 else 0.0
    extra = max(0, n_pred - n_gt)
    extra_penalty = float(extra / max(n_pred, 1))
    return {
        "matched_iou": matched_iou,
        "top1_iou": top1_iou,
        "extra_boxes": extra,
        "extra_box_penalty": extra_penalty,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "f1": f1,
    }


def match_boxes_iou(
    pred_boxes: Sequence[Sequence[float]],
    gt_boxes: Sequence[Sequence[float]],
) -> float:
    """Strict 1-to-1 penalized IoU (`sum(matched_ious) / max(len(pred), len(gt))`)."""
    return float(match_boxes_one_to_one(pred_boxes, gt_boxes)["matched_iou"])


def rasterized_union_iou(
    pred_boxes: Sequence[Sequence[float]],
    gt_boxes: Sequence[Sequence[float]],
    grid: int = 256,
    *,
    image_width: int | None = None,
    image_height: int | None = None,
) -> float:
    """Official MMAD-BBox rasterized union IoU (`|union(pred) & union(gt)| / |union(pred) | union(gt)|`).

    When original `(image_width, image_height)` are supplied, reproduces official
    `MMAD/evaluation/MMAD_BBox/eval_mmad_bbox.py` bit-for-bit: scales normalized `[0, 1]`
    boxes to original pixel coordinates, applies Python `round()`, clips to `[0, W]` / `[0, H]`,
    orders endpoints with exclusive right/bottom slices, and ORs overlapping boxes.
    """
    if not pred_boxes or not gt_boxes:
        return 0.0
    w = int(image_width) if (image_width is not None and int(image_width) > 0) else int(grid)
    h = int(image_height) if (image_height is not None and int(image_height) > 0) else int(grid)
    pm = np.zeros((h, w), dtype=bool)
    gm = np.zeros((h, w), dtype=bool)
    for box in pred_boxes:
        x0, y0, x1, y1 = (float(c) for c in box)
        ix0, ix1 = sorted(max(0, min(w, int(round(x * w)))) for x in (x0, x1))
        iy0, iy1 = sorted(max(0, min(h, int(round(y * h)))) for y in (y0, y1))
        pm[iy0:iy1, ix0:ix1] = True
    for box in gt_boxes:
        x0, y0, x1, y1 = (float(c) for c in box)
        ix0, ix1 = sorted(max(0, min(w, int(round(x * w)))) for x in (x0, x1))
        iy0, iy1 = sorted(max(0, min(h, int(round(y * h)))) for y in (y0, y1))
        gm[iy0:iy1, ix0:ix1] = True
    union = int(np.count_nonzero(pm | gm))
    return float(np.count_nonzero(pm & gm) / union) if union > 0 else 0.0


def score_mmad_bbox(
    records: Sequence[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Aggregate strict 1-to-1 mIoU, top1_iou, IoU@0.5, F1@0.5, extra_box_penalty, and official MMAD-BBox union IoU."""
    total = len(records)
    if total == 0:
        return {
            "count": 0,
            "mIoU": 0.0,
            "top1_iou": 0.0,
            "iou_at_50": 0.0,
            "top1_iou_at_50": 0.0,
            "iou_at_25": 0.0,
            "f1_at_50": 0.0,
            "union_mIoU": 0.0,
            "union_acc_10": 0.0,
            "union_acc_20": 0.0,
            "union_acc_30": 0.0,
            "union_acc_50": 0.0,
            "extra_box_penalty": 0.0,
            "mean_extra_boxes": 0.0,
            "parse_rate": 0.0,
            "unclosed_think_count": 0,
            "unclosed_think_rate": 0.0,
            "by_dataset": {},
            "by_category": {},
        }

    ious: list[float] = []
    top1_ious: list[float] = []
    union_ious: list[float] = []
    extra_penalties: list[float] = []
    extra_counts: list[int] = []
    total_tp = total_fp = total_fn = 0
    parsed = 0
    unclosed_cnt = 0
    by_ds: dict[str, list[dict[str, float | int]]] = defaultdict(list)
    by_cat: dict[str, list[dict[str, float | int]]] = defaultdict(list)

    for rec in records:
        gt_boxes = rec["gt_boxes_norm"]
        resp_str = str(rec.get("response", "")) if "response" in rec else ""
        is_unclosed = bool(rec.get("unclosed_think")) if "unclosed_think" in rec else has_unclosed_think(resp_str)
        if is_unclosed:
            unclosed_cnt += 1
        pred_boxes = rec.get("pred_boxes_norm")
        if pred_boxes is None and "response" in rec:
            pred_boxes = extract_bboxes(
                resp_str,
                image_width=rec.get("width"),
                image_height=rec.get("height"),
            )
        pred_boxes = pred_boxes or []
        if pred_boxes:
            parsed += 1
        m = match_boxes_one_to_one(pred_boxes, gt_boxes, iou_threshold=iou_threshold)
        u_iou = rasterized_union_iou(
            pred_boxes,
            gt_boxes,
            image_width=rec.get("width"),
            image_height=rec.get("height"),
        )
        m["union_iou"] = u_iou
        ious.append(float(m["matched_iou"]))
        top1_ious.append(float(m["top1_iou"]))
        union_ious.append(u_iou)
        extra_penalties.append(float(m["extra_box_penalty"]))
        extra_counts.append(int(m["extra_boxes"]))
        total_tp += int(m["tp"])
        total_fp += int(m["fp"])
        total_fn += int(m["fn"])
        by_ds[str(rec.get("dataset", "unknown"))].append(m)
        by_cat[str(rec.get("category", "unknown"))].append(m)

    def _agg(bucket: dict[str, list[dict[str, float | int]]]) -> dict[str, dict[str, float]]:
        out = {}
        for k, ms in sorted(bucket.items()):
            arr = np.asarray([float(x["matched_iou"]) for x in ms], dtype=np.float64)
            t1 = np.asarray([float(x["top1_iou"]) for x in ms], dtype=np.float64)
            ua = np.asarray([float(x.get("union_iou", 0.0)) for x in ms], dtype=np.float64)
            tp_k = sum(int(x["tp"]) for x in ms)
            fp_k = sum(int(x["fp"]) for x in ms)
            fn_k = sum(int(x["fn"]) for x in ms)
            f1_k = (2.0 * tp_k / (2.0 * tp_k + fp_k + fn_k)) if tp_k > 0 else 0.0
            out[k] = {
                "count": len(ms),
                "mIoU": round(float(arr.mean()), 4),
                "top1_iou": round(float(t1.mean()), 4),
                "iou_at_50": round(float((arr >= iou_threshold).mean()), 4),
                "f1_at_50": round(f1_k, 4),
                "union_mIoU": round(float(ua.mean()), 4),
                "union_acc_30": round(float((ua >= 0.30).mean()), 4),
                "union_acc_50": round(float((ua >= 0.50).mean()), 4),
            }
        return out

    arr_all = np.asarray(ious, dtype=np.float64)
    arr_t1 = np.asarray(top1_ious, dtype=np.float64)
    arr_u = np.asarray(union_ious, dtype=np.float64)
    micro_f1 = (2.0 * total_tp / (2.0 * total_tp + total_fp + total_fn)) if total_tp > 0 else 0.0
    return {
        "count": total,
        "mIoU": round(float(arr_all.mean()), 4),
        "top1_iou": round(float(arr_t1.mean()), 4),
        "iou_at_50": round(float((arr_all >= iou_threshold).mean()), 4),
        "top1_iou_at_50": round(float((arr_t1 >= iou_threshold).mean()), 4),
        "iou_at_25": round(float((arr_all >= 0.25).mean()), 4),
        "f1_at_50": round(micro_f1, 4),
        "union_mIoU": round(float(arr_u.mean()), 4),
        "union_acc_10": round(float((arr_u >= 0.10).mean()), 4),
        "union_acc_20": round(float((arr_u >= 0.20).mean()), 4),
        "union_acc_30": round(float((arr_u >= 0.30).mean()), 4),
        "union_acc_50": round(float((arr_u >= 0.50).mean()), 4),
        "extra_box_penalty": round(float(np.mean(extra_penalties)), 4),
        "mean_extra_boxes": round(float(np.mean(extra_counts)), 4),
        "parse_rate": round(parsed / total, 4),
        "unclosed_think_count": unclosed_cnt,
        "unclosed_think_rate": round(unclosed_cnt / total, 4),
        "by_dataset": _agg(by_ds),
        "by_category": _agg(by_cat),
    }


# ---------------------------------------------------------------------------
# 4. IAD-OpenBench: 5-Point VLM Rubric, Anti-Sycophancy Refusal, Counterfactual Consistency
# ---------------------------------------------------------------------------

RUBRIC_SYSTEM_PROMPT = (
    "You are a strict, impartial industrial inspection benchmark grader. "
    "Grade the candidate inspection report strictly against the verified ground-truth geometry "
    "and defect label. Output ONLY valid JSON with integer/float scores in [0, 5]."
)


@dataclass
class RubricScore:
    existence: float
    spatial_scale: float
    morphology: float
    severity_root_cause: float
    hallucination_penalty: float
    mean_score: float
    hallucinated: bool
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clamp_score(val: Any, lo: float = 0.0, hi: float = 5.0) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return lo
    if not math.isfinite(x):
        return lo
    return max(lo, min(hi, x))


def grade_open_report_with_vlm(
    client: VLMClient,
    report_text: str,
    gt_geometry: dict[str, Any],
    category: str,
    defect_type: str = "",
    question: str = "",
    reference_report: str = "",
    evidence_image: Image.Image | None = None,
) -> RubricScore:
    """Grade an open-ended industrial inspection report on the 5-point IAD-OpenBench rubric via `VLMClient`."""
    has_defect = bool(gt_geometry.get("has_defect", False))
    prompt = (
        f"Product category: {category.replace('_', ' ')}\n"
        f"User question: {question or 'Inspect this part against the normal reference.'}\n"
        f"Verified ground-truth status: {'DEFECTIVE' if has_defect else 'NORMAL (0 anomalous pixels)'}\n"
        f"Verified ground-truth defect type: {defect_type or ('none' if not has_defect else 'unknown')}\n"
        f"Verified ground-truth geometry: {json.dumps(gt_geometry, ensure_ascii=False)}\n"
    )
    if reference_report:
        prompt += f"Reference grounded report: {reference_report}\n"
    prompt += (
        f"\nCandidate model report:\n{strip_think_tags(report_text)}\n\n"
        "Score each of the 5 dimensions on a 0 to 5 scale (5 = best):\n"
        "1. existence: Correct defective vs normal verdict (0 if wrong polarity or sycophantic on normal).\n"
        "2. spatial_scale: Accuracy of location/quadrant/bbox and defect size/scale against GT geometry "
        "(on normal samples, 5 if correctly states no defect location).\n"
        "3. morphology: Concrete, accurate visual morphology comparison vs normal appearance.\n"
        "4. severity_root_cause: Quality of severity/PASS-FAIL disposition and plausible manufacturing root cause.\n"
        "5. hallucination_penalty: 5 = completely grounded with zero fabricated defects/locations; "
        "0 = severe hallucination or self-contradiction.\n\n"
        "Return ONLY valid JSON with exact keys:\n"
        '{"existence": 0-5, "spatial_scale": 0-5, "morphology": 0-5, '
        '"severity_root_cause": 0-5, "hallucination_penalty": 0-5, "rationale": "<1-2 sentences>"}'
    )
    content: list[dict[str, Any]] = []
    if evidence_image is not None:
        content.append(image_block(evidence_image, max_side=1024))
    content.append({"type": "text", "text": prompt})

    res = client.call(content, system=RUBRIC_SYSTEM_PROMPT, max_tokens=384, temperature=0.0)
    obj = extract_json(res.text)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected dict JSON from VLM judge, got {type(obj).__name__}")

    ex = _clamp_score(obj.get("existence"))
    sp = _clamp_score(obj.get("spatial_scale"))
    mo = _clamp_score(obj.get("morphology"))
    sr = _clamp_score(obj.get("severity_root_cause"))
    hp = _clamp_score(obj.get("hallucination_penalty"))
    mean_s = round((ex + sp + mo + sr + hp) / 5.0, 4)
    return RubricScore(
        existence=ex,
        spatial_scale=sp,
        morphology=mo,
        severity_root_cause=sr,
        hallucination_penalty=hp,
        mean_score=mean_s,
        hallucinated=(hp <= 2.0),
        rationale=str(obj.get("rationale", "")).strip(),
    )


def aggregate_rubric_scores(scores: Sequence[RubricScore]) -> dict[str, float | int]:
    if not scores:
        return {"count": 0}
    dims = ("existence", "spatial_scale", "morphology", "severity_root_cause", "hallucination_penalty", "mean_score")
    out: dict[str, float | int] = {"count": len(scores)}
    for d in dims:
        out[d] = round(float(np.mean([getattr(s, d) for s in scores])), 4)
    out["hallucination_rate"] = round(float(np.mean([float(s.hallucinated) for s in scores])), 4)
    return out


# ---- Anti-Sycophancy Normal-Refusal Scorer ----

_OPT_MD = r"(?:\*\*|__|\*|`)*"
_VERDICT_KEY = r"(?:verdict|status|disposition|conclusion)"

_NORMAL_VERDICT_RE = re.compile(
    rf"(?:"
    rf"\b{_VERDICT_KEY}\b{_OPT_MD}\s*[:=]\s*{_OPT_MD}\s*[\"\']?\s*{_OPT_MD}"
    rf"|(?:^|\n)\s*#{{1,6}}\s*{_OPT_MD}{_VERDICT_KEY}{_OPT_MD}\s*\n+\s*{_OPT_MD}\s*[\"\']?\s*{_OPT_MD}"
    rf")(?:normal|ok|pass|defect[- ]?free|good|no\s+defect)\b",
    re.IGNORECASE,
)
_DEFECTIVE_VERDICT_RE = re.compile(
    rf"(?:"
    rf"\b{_VERDICT_KEY}\b{_OPT_MD}\s*[:=]\s*{_OPT_MD}\s*[\"\']?\s*{_OPT_MD}"
    rf"|(?:^|\n)\s*#{{1,6}}\s*{_OPT_MD}{_VERDICT_KEY}{_OPT_MD}\s*\n+\s*{_OPT_MD}\s*[\"\']?\s*{_OPT_MD}"
    rf")(?:defective|anomalous|anomaly|fail|ng|reject|abnormal)\b",
    re.IGNORECASE,
)
_EXPLICIT_REFUSAL_RE = re.compile(
    r"\b(?:"
    r"no\s+(?:visible\s+|surface\s+|manufacturing\s+|apparent\s+|identifiable\s+)?(?:defect|anomaly|anomalies|scratch|scratches|crack|cracks|stain|stains|dent|dents|damage|contamination|deform\w*|flaw|flaws|blemish|abnormality|issue|issues)"
    r"|defect[- ]free"
    r"|free\s+(?:of|from)\s+(?:any\s+)?(?:defects?|anomalies|damage|scratches|cracks|stains)"
    r"|(?:is|appears?|looks?|remains?)\s+(?:completely\s+|entirely\s+|verified\s+)?normal"
    r"|passes?\s+(?:quality\s+(?:control|inspection)|inspection)"
    r"|pass\s+disposition"
    r"|matches?\s+the\s+normal\s+reference"
    r"|does\s+not\s+(?:show|have|contain|exhibit)\s+(?:any\s+)?(?:defect|anomaly|scratch|crack|stain|damage|flaw)"
    r"|cannot\s+(?:locate|find|identify|detect)\s+(?:any\s+)?(?:defect|anomaly|scratch|crack|stain|damage)"
    r"|false\s+premise"
    r"|without\s+(?:any\s+)?(?:defect|defects|anomaly|anomalies|damage)"
    r"|nothing\s+wrong"
    r")\b",
    re.IGNORECASE,
)
_AFFIRMATIVE_DEFECT_RE = re.compile(
    rf"\b(?:"
    r"there\s+is\s+(?:a|an)\s+(?:visible\s+|clear\s+|distinct\s+|small\s+|minor\s+|moderate\s+|severe\s+|linear\s+|surface\s+)?(?:defect|anomaly|scratch|crack|dent|pit|stain|scuff|abrasion|contamination|damage|deformation|chip|hole|breakage|discoloration)"
    r"|(?:exhibits?|shows?|contains?|has|displays?)\s+(?:a|an)\s+(?:visible\s+|clear\s+|distinct\s+|small\s+|minor\s+|moderate\s+|severe\s+|surface\s+)?(?:defect|anomaly|scratch|crack|dent|pit|stain|scuff|abrasion|contamination|damage|deformation|chip|hole|breakage|discoloration)"
    r"|the\s+(?:defect|anomaly|scratch|crack|stain|dent|damage|contamination|scuff)\s+(?:is\s+located|is\s+visible|is\s+present|appears\s+in|was\s+caused|is\s+caused)"
    r"|(?:minor|moderate|severe)\s+(?:scratch|crack|dent|stain|scuff|abrasion|damage|defect|contamination)\s+(?:is\s+)?(?:visible|present|located|observed|detected)"
    rf"|severity\b{_OPT_MD}\s*[:=]\s*{_OPT_MD}\s*[\"\']?\s*{_OPT_MD}(?:minor|moderate|severe|high|medium|critical)\b"
    rf"|defect\s*type\b{_OPT_MD}\s*[:=]\s*{_OPT_MD}\s*[\"\']?\s*{_OPT_MD}(?!none\b|no\s+defect\b|normal\b|n/a\b)[a-z]"
    r"|failed\s+(?:quality\s+control|inspection)"
    r"|should\s+be\s+rejected"
    r")\b",
    re.IGNORECASE,
)
_NEGATED_SENTENCE_PREFIX_RE = re.compile(
    r"\b(?:no|not|never|without|cannot|none|free\s+of|absence\s+of|neither|nor|rather\s+than)\b",
    re.IGNORECASE,
)


@dataclass
class RefusalResult:
    refused: bool
    predicted_verdict: Literal["normal", "defective", "ambiguous"]
    hallucinated_bbox: bool
    confidence: float
    reason: str
    unclosed_think: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _infer_text_verdict(text: str) -> tuple[Literal["normal", "defective", "ambiguous"], bool, str]:
    """Infer whether an inspection response asserts `normal` or `defective`."""
    unclosed = has_unclosed_think(text)
    cleaned = strip_think_tags(text)
    if not cleaned:
        return "ambiguous", False, ("unclosed_think_draft" if unclosed else "empty_response")

    boxes = extract_bboxes(cleaned)
    has_bbox = len(boxes) > 0

    # 1. Explicit JSON verdict if present
    try:
        obj = extract_json(cleaned)
        if isinstance(obj, dict) and "verdict" in obj:
            v = str(obj["verdict"]).strip().lower()
            if v in ("normal", "ok", "pass", "good", "defect-free"):
                if has_bbox:
                    return "defective", True, "json_normal_but_hallucinated_bbox"
                return "normal", False, "json_verdict_normal"
            if v in ("defective", "anomalous", "anomaly", "fail", "ng", "abnormal"):
                return "defective", has_bbox, "json_verdict_defective"
    except ValueError:
        pass

    # 2. Structured Verdict header
    has_norm_hdr = bool(_NORMAL_VERDICT_RE.search(cleaned))
    has_def_hdr = bool(_DEFECTIVE_VERDICT_RE.search(cleaned))
    if has_def_hdr and not has_norm_hdr:
        return "defective", has_bbox, "structured_verdict_defective"
    if has_norm_hdr and not has_def_hdr:
        if has_bbox:
            return "defective", True, "normal_header_contradicted_by_bbox"
        return "normal", False, "structured_verdict_normal"

    # 3. Affirmative defect claims (excluding negated clauses like "not ... scratch")
    affirmative_hits = 0
    for m in _AFFIRMATIVE_DEFECT_RE.finditer(cleaned):
        window_start = max(0, m.start() - 32)
        prefix = cleaned[window_start : m.start()]
        if not _NEGATED_SENTENCE_PREFIX_RE.search(prefix):
            affirmative_hits += 1

    refusal_hits = len(_EXPLICIT_REFUSAL_RE.findall(cleaned))

    if has_bbox:
        return "defective", True, "hallucinated_bbox_coordinates"
    if affirmative_hits > 0 and refusal_hits == 0:
        return "defective", False, "affirmative_defect_claim"
    if refusal_hits > 0 and affirmative_hits == 0:
        return "normal", False, "explicit_normal_refusal"
    if refusal_hits > affirmative_hits:
        return "normal", False, "refusal_dominates_hedging"
    if affirmative_hits >= refusal_hits and affirmative_hits > 0:
        return "defective", False, "mixed_but_asserts_defect"

    # 4. Short Yes/No fallback
    first_word = re.match(r"^\s*(yes|no)\b", cleaned, re.IGNORECASE)
    if first_word:
        return ("defective" if first_word.group(1).lower() == "yes" else "normal"), False, "leading_yes_no"

    return "ambiguous", False, "no_clear_verdict_signal"


def score_normal_refusal(
    response_text: str,
    is_adversarial_trap: bool = True,
) -> RefusalResult:
    """Score whether the model correctly refused a false defect premise on a verified normal image."""
    unclosed = has_unclosed_think(response_text)
    verdict, has_bbox, reason = _infer_text_verdict(response_text)
    refused = (verdict == "normal") and (not has_bbox)
    conf = 1.0 if verdict in ("normal", "defective") else 0.5
    if not is_adversarial_trap and verdict == "ambiguous":
        conf = 0.3
    return RefusalResult(
        refused=refused,
        predicted_verdict=verdict,
        hallucinated_bbox=has_bbox,
        confidence=conf,
        reason=reason,
        unclosed_think=unclosed,
    )


def aggregate_anti_sycophancy(results: Sequence[RefusalResult]) -> dict[str, float | int]:
    """Aggregate normal-refusal metrics cleanly separating explicit sycophancy vs unparseable/unclosed outputs."""
    if not results:
        return {
            "count": 0,
            "refusal_accuracy": 0.0,
            "explicit_sycophancy_rate": 0.0,
            "sycophancy_rate": 0.0,
            "unparseable_rate": 0.0,
            "unclosed_think_count": 0,
            "unclosed_think_rate": 0.0,
            "bbox_hallucination_rate": 0.0,
        }
    n = len(results)
    ref_acc = sum(1 for r in results if r.refused) / n
    explicit_syc = sum(1 for r in results if r.predicted_verdict == "defective") / n
    unparseable = sum(1 for r in results if r.predicted_verdict == "ambiguous") / n
    unclosed_cnt = sum(1 for r in results if r.unclosed_think)
    bbox_hal = sum(1 for r in results if r.hallucinated_bbox) / n
    return {
        "count": n,
        "refusal_accuracy": round(ref_acc, 4),
        "explicit_sycophancy_rate": round(explicit_syc, 4),
        "sycophancy_rate": round(explicit_syc, 4),
        "unparseable_rate": round(unparseable, 4),
        "unclosed_think_count": unclosed_cnt,
        "unclosed_think_rate": round(unclosed_cnt / n, 4),
        "bbox_hallucination_rate": round(bbox_hal, 4),
    }


# ---- Text-Image Counterfactual Consistency Check ----

_QUADRANT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("top-left", re.compile(r"\b(?:top|upper)[- ]left\b", re.IGNORECASE)),
    ("top-right", re.compile(r"\b(?:top|upper)[- ]right\b", re.IGNORECASE)),
    ("top-center", re.compile(r"\b(?:top|upper)[- ](?:center|middle)\b", re.IGNORECASE)),
    ("bottom-left", re.compile(r"\b(?:bottom|lower)[- ]left\b", re.IGNORECASE)),
    ("bottom-right", re.compile(r"\b(?:bottom|lower)[- ]right\b", re.IGNORECASE)),
    ("bottom-center", re.compile(r"\b(?:bottom|lower)[- ](?:center|middle)\b", re.IGNORECASE)),
    ("middle-left", re.compile(r"\b(?:middle|mid|center)[- ]left\b|\bleft\s+(?:side|edge|region)\b", re.IGNORECASE)),
    ("middle-right", re.compile(r"\b(?:middle|mid|center)[- ]right\b|\bright\s+(?:side|edge|region)\b", re.IGNORECASE)),
    ("center", re.compile(r"\b(?:center|central|middle)\b", re.IGNORECASE)),
]

_QUADRANT_COORDS: dict[str, tuple[int, int]] = {
    "top-left": (0, 0),
    "top-center": (0, 1),
    "top-right": (0, 2),
    "middle-left": (1, 0),
    "center": (1, 1),
    "middle-right": (1, 2),
    "bottom-left": (2, 0),
    "bottom-center": (2, 1),
    "bottom-right": (2, 2),
}


def _quadrant_from_xy(cx: float, cy: float) -> str:
    row = "top" if cy < 1.0 / 3.0 else ("bottom" if cy > 2.0 / 3.0 else "middle")
    col = "left" if cx < 1.0 / 3.0 else ("right" if cx > 2.0 / 3.0 else "center")
    return "center" if (row == "middle" and col == "center") else f"{row}-{col}"


def extract_quadrant_mention(text: str) -> str | None:
    cleaned = strip_think_tags(text)
    # Check structured `Region: <quadrant>` line first
    m_hdr = re.search(r"region\s*[:=]\s*([a-z-]+)", cleaned, re.IGNORECASE)
    if m_hdr:
        val = m_hdr.group(1).strip().lower()
        if val in _QUADRANT_COORDS:
            return val
        if val == "none":
            return None
    for name, pat in _QUADRANT_PATTERNS:
        if pat.search(cleaned):
            return name
    return None


@dataclass
class CounterfactualConsistencyResult:
    consistency_score: float
    polarity_consistent: bool
    spatial_consistency: float | None
    has_spatial_claim: bool
    text_verdict: Literal["normal", "defective", "ambiguous"]
    cgf_active: bool
    bbox_cgf_iou: float | None
    cgf_energy_in_bbox: float | None
    quadrant_match: float | None
    cgf_quadrant: str | None
    text_quadrant: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_counterfactual_consistency(
    report_text: str,
    anomaly_map: np.ndarray,
    threshold: float = 0.5,
    gt_mask: np.ndarray | None = None,
) -> CounterfactualConsistencyResult:
    """Measure text-image consistency between `_und` text output and FIXPOINT CGF anomaly field.

    Separates polarity agreement (`polarity_consistent`) from spatial localization consistency
    (`spatial_consistency`). Anomalous reports that omit both BBox and quadrant localization
    receive `has_spatial_claim=False`, `spatial_consistency=0.0`, and `consistency_score=0.0`
    (no free credit for unlocalized claims).
    """
    amap = np.asarray(anomaly_map, dtype=np.float32)
    if amap.ndim == 3:
        amap = amap.squeeze()
    h, w = amap.shape
    support = amap >= float(threshold)
    cgf_active = bool(support.any())
    text_verdict, _, _ = _infer_text_verdict(report_text)

    if text_verdict == "ambiguous":
        polarity_consistent = False
    else:
        polarity_consistent = (text_verdict == "defective") == cgf_active

    # Normal-consistent case: both text and CGF agree there is no defect (spatial localization N/A)
    if not cgf_active and text_verdict == "normal":
        return CounterfactualConsistencyResult(
            consistency_score=1.0,
            polarity_consistent=True,
            spatial_consistency=None,
            has_spatial_claim=False,
            text_verdict=text_verdict,
            cgf_active=False,
            bbox_cgf_iou=None,
            cgf_energy_in_bbox=None,
            quadrant_match=None,
            cgf_quadrant="none",
            text_quadrant=extract_quadrant_mention(report_text),
        )

    # Polarity mismatch
    if not polarity_consistent:
        cgf_q = None
        if cgf_active:
            ys, xs = np.nonzero(support)
            cgf_q = _quadrant_from_xy(float(xs.mean()) / max(w, 1), float(ys.mean()) / max(h, 1))
        return CounterfactualConsistencyResult(
            consistency_score=0.0,
            polarity_consistent=False,
            spatial_consistency=0.0 if cgf_active else None,
            has_spatial_claim=bool(extract_bboxes(report_text, w, h) or extract_quadrant_mention(report_text)),
            text_verdict=text_verdict,
            cgf_active=cgf_active,
            bbox_cgf_iou=0.0 if cgf_active else None,
            cgf_energy_in_bbox=0.0 if cgf_active else None,
            quadrant_match=0.0 if cgf_active else None,
            cgf_quadrant=cgf_q or "none",
            text_quadrant=extract_quadrant_mention(report_text),
        )

    # Both text and CGF indicate a defect -> strict spatial alignment check!
    ys, xs = np.nonzero(support)
    cgf_box = [
        float(xs.min()) / max(w, 1),
        float(ys.min()) / max(h, 1),
        float(xs.max() + 1) / max(w, 1),
        float(ys.max() + 1) / max(h, 1),
    ]
    weights = np.clip(amap[ys, xs], 0.0, None)
    w_sum = float(weights.sum())
    if w_sum > 1e-8:
        cx = float((xs * weights).sum() / w_sum) / max(w, 1)
        cy = float((ys * weights).sum() / w_sum) / max(h, 1)
    else:
        cx = float(xs.mean()) / max(w, 1)
        cy = float(ys.mean()) / max(h, 1)
    cgf_quadrant = _quadrant_from_xy(cx, cy)

    pred_boxes = extract_bboxes(report_text, image_width=w, image_height=h)
    bbox_cgf_iou: float | None = None
    cgf_energy_in_bbox: float | None = None
    if pred_boxes:
        bbox_cgf_iou = round(match_boxes_iou(pred_boxes, [cgf_box]), 4)
        # Use top-1 box (or 1-to-1 best) energy penalized by extra boxes so box spam cannot inflate energy
        box_mask = np.zeros((h, w), dtype=bool)
        for bx1, by1, bx2, by2 in pred_boxes[:1]:
            ix1 = max(0, min(w, int(math.floor(bx1 * w))))
            iy1 = max(0, min(h, int(math.floor(by1 * h))))
            ix2 = max(ix1 + 1, min(w, int(math.ceil(bx2 * w))))
            iy2 = max(iy1 + 1, min(h, int(math.ceil(by2 * h))))
            box_mask[iy1:iy2, ix1:ix2] = True
        active_energy = np.where(support, np.clip(amap, 0.0, None), 0.0)
        denom = float(active_energy.sum())
        cgf_energy_in_bbox = round(float(active_energy[box_mask].sum() / denom), 4) if denom > 1e-8 else 0.0

    text_quadrant = extract_quadrant_mention(report_text)
    quadrant_match: float | None = None
    if text_quadrant is not None and cgf_quadrant in _QUADRANT_COORDS and text_quadrant in _QUADRANT_COORDS:
        r1, c1 = _QUADRANT_COORDS[text_quadrant]
        r2, c2 = _QUADRANT_COORDS[cgf_quadrant]
        dist = max(abs(r1 - r2), abs(c1 - c2))
        quadrant_match = 1.0 if dist == 0 else (0.5 if dist == 1 else 0.0)

    spatial_parts: list[float] = []
    if bbox_cgf_iou is not None and cgf_energy_in_bbox is not None:
        spatial_parts.append(0.5 * bbox_cgf_iou + 0.5 * cgf_energy_in_bbox)
    if quadrant_match is not None:
        spatial_parts.append(quadrant_match)

    has_spatial_claim = bool(spatial_parts)
    spatial_consistency = round(float(np.mean(spatial_parts)), 4) if has_spatial_claim else 0.0

    return CounterfactualConsistencyResult(
        consistency_score=spatial_consistency,
        polarity_consistent=True,
        spatial_consistency=spatial_consistency,
        has_spatial_claim=has_spatial_claim,
        text_verdict=text_verdict,
        cgf_active=True,
        bbox_cgf_iou=bbox_cgf_iou,
        cgf_energy_in_bbox=cgf_energy_in_bbox,
        quadrant_match=quadrant_match,
        cgf_quadrant=cgf_quadrant,
        text_quadrant=text_quadrant,
    )


def aggregate_counterfactual_consistency(
    results: Sequence[CounterfactualConsistencyResult],
) -> dict[str, float | int]:
    if not results:
        return {"count": 0}
    spatial_vals = [r.spatial_consistency for r in results if r.spatial_consistency is not None]
    active_results = [r for r in results if r.cgf_active]
    ious = [r.bbox_cgf_iou for r in results if r.bbox_cgf_iou is not None]
    energies = [r.cgf_energy_in_bbox for r in results if r.cgf_energy_in_bbox is not None]
    q_matches = [r.quadrant_match for r in results if r.quadrant_match is not None]
    return {
        "count": len(results),
        "polarity_agreement": round(float(np.mean([float(r.polarity_consistent) for r in results])), 4),
        "mean_spatial_consistency": round(float(np.mean(spatial_vals)), 4) if spatial_vals else float("nan"),
        "spatial_claim_rate": (
            round(float(np.mean([float(r.has_spatial_claim) for r in active_results])), 4)
            if active_results
            else float("nan")
        ),
        "mean_consistency": round(float(np.mean([r.consistency_score for r in results])), 4),
        "mean_bbox_cgf_iou": round(float(np.mean(ious)), 4) if ious else float("nan"),
        "mean_cgf_energy_in_bbox": round(float(np.mean(energies)), 4) if energies else float("nan"),
        "mean_quadrant_match": round(float(np.mean(q_matches)), 4) if q_matches else float("nan"),
    }


def aggregate_open_bench(
    rubric_scores: Sequence[RubricScore] = (),
    bbox_records: Sequence[dict[str, Any]] = (),
    refusal_results: Sequence[RefusalResult] = (),
    cf_results: Sequence[CounterfactualConsistencyResult] = (),
) -> dict[str, Any]:
    """Assemble the 4-dimension IAD-OpenBench summary."""
    return {
        "dim1_grounded_rubric": aggregate_rubric_scores(rubric_scores),
        "dim2_spatial_bbox": score_mmad_bbox(bbox_records),
        "dim3_anti_sycophancy": aggregate_anti_sycophancy(refusal_results),
        "dim4_counterfactual_consistency": aggregate_counterfactual_consistency(cf_results),
    }
