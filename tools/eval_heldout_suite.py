#!/usr/bin/env python3
"""Unified LOCKED final evaluation CLI over held-out MMAD benchmark zips (zero unpacking).

Evaluates directly on `MMAD/{MVTec-AD,VisA,MVTec-LOCO,GoodsAD}.zip` without extracting
any files to shared storage, and strictly REFUSES to run unless `--allow-heldout-final` is
explicitly passed.

Supported modes:
  - `nn_dinov2`:        Frozen DINOv2-L multi-layer patch NN (k-shot bank, or non-local self-patch for 0-shot)
  - `sensenova_cgf`:    SenseNova-U1.5 `_mot_gen` LoRA + `MonotoneFieldCalibrator` CGF (0/1/2/4-shot)
  - `fixpoint_coupled`: Full FIXPOINT coupling (SenseNova-U1.5 `_mot_gen` LoRA +
                        `MonotoneFieldCalibrator` + DINOv2-L + `+D` causal intervention coupling)

Reports per-category metrics, macro summary (mean ± std across seeds), and defect
short-axis width-bucketed metrics (`<4px`, `4-10px`, `10-24px`, `>=24px`) via
`iadu.eval.seg_metrics.category_metrics` and `iadu.eval.bucket_eval.evaluate_by_defect_width`.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import inspect
import io
import json
import math
import os
import random
import sys
import time
import zipfile
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

# Ensure repo root is importable when invoked as `python tools/eval_heldout_suite.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from iadu.eval.bucket_eval import defect_short_axis_px, evaluate_by_defect_width  # noqa: E402
from iadu.eval.seg_metrics import category_metrics, image_metrics  # noqa: E402
from iadu.fixpoint.fast_cgf import compute_cgf_batched, topk_image_score  # noqa: E402
from iadu.fixpoint.sensenova_adapter import lm_supports_logits_to_keep  # noqa: E402

IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
NORMAL_DIR_NAMES: frozenset[str] = frozenset({"good", "ok", "normal"})

HELD_OUT_ZIPS: dict[str, str] = {
    "mvtec_ad": "MVTec-AD.zip",
    "visa": "VisA.zip",
    "mvtec_loco": "MVTec-LOCO.zip",
    "goodsad": "GoodsAD.zip",
}

DEFAULT_MMAD_DIR = Path("data/datasets/MMAD")
DEFAULT_PROMPT_NORM = (
    "Remove any industrial surface defect on the last image and restore it to normal "
    "condition matching the reference images, preserving everything else identically."
)
DEFAULT_PROMPT_NORM_ZERO_SHOT = (
    "Inspect this industrial part and remove any surface defect, scratch, crack, stain, "
    "contamination, deformation, or missing/misplaced anomaly, restoring it to normal "
    "defect-free condition while preserving all normal regions identically."
)
DEFAULT_ZERO_SHOT_UND_SYSTEM = (
    "You are a precise industrial visual quality inspection specialist. "
    "Evaluate the image strictly from visual evidence."
)
DEFAULT_ZERO_SHOT_UND_PROMPT = (
    "<image>\nInspect this industrial part carefully for any surface, structural, or logical defect. "
    "Answer with a single word: 'defective' or 'normal'."
)
DEFAULT_REF_UND_VERDICT_PREFIX = "<think>\n\n</think>\n\nVerdict: "
DEFAULT_W_UND_FUSION = 0.50
_HELDOUT_LEAK_TOKENS: tuple[str, ...] = (
    "mvtec",
    "visa",
    "loco",
    "goodsad",
    "mmad",
)


# ---------------------------------------------------------------------------
# Hard Held-Out Lock Guard
# ---------------------------------------------------------------------------

def assert_heldout_final_allowed(allow_heldout_final: bool) -> None:
    """Strictly refuse held-out evaluation unless `--allow-heldout-final` is explicitly set."""
    if not allow_heldout_final:
        raise PermissionError(
            "REFUSED: Held-out benchmark suite (MVTec-AD / VisA / MVTec-LOCO / GoodsAD) is LOCKED. "
            "Never evaluate held-out benchmarks during development or hyperparameter tuning. "
            "Pass `--allow-heldout-final` explicitly ONLY for the final locked paper evaluation."
        )


# ---------------------------------------------------------------------------
# Zero-Unpacking Zip Dataset Parser & Image/Mask Reader
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ZipSample:
    dataset: str
    category: str
    split: str                      # "train" | "test" | "validation"
    zip_path: str
    image_member: str
    label: int                      # 0 normal, 1 anomalous
    mask_members: tuple[str, ...]   # empty for normal; 1+ for anomalous (supports MVTec-LOCO multi-mask)
    defect: str                     # "good" for normal


def _is_junk_member(name: str) -> bool:
    norm = name.replace("\\", "/")
    if not norm or norm.endswith("/"):
        return True
    parts = norm.split("/")
    if any(seg == "__MACOSX" for seg in parts):
        return True
    base = parts[-1]
    return base.startswith("._") or base == ".DS_Store"


def _strip_mask_suffix(stem: str) -> str:
    low = stem.lower()
    if low.endswith("_mask"):
        return stem[:-5]
    if low.endswith("-mask"):
        return stem[:-5]
    return stem


def _parse_classic_visa_zip(
    zf: zipfile.ZipFile,
    zip_path: Path,
    csv_member: str,
    dataset_name: str,
    categories: set[str] | None,
) -> list[ZipSample]:
    """Parse classic VisA zip containing `[prefix/]split_csv/1cls.csv`."""
    all_members = set(zf.namelist())
    norm_csv = csv_member.replace("\\", "/")
    # prefix before `split_csv/1cls.csv`
    idx = norm_csv.rfind("split_csv/")
    prefix = norm_csv[:idx] if idx > 0 else ""

    text = zf.read(csv_member).decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    samples: list[ZipSample] = []
    for row in reader:
        cat = (row.get("object") or "").strip()
        if not cat or (categories is not None and cat not in categories):
            continue
        split = (row.get("split") or "").strip().lower()
        lbl_str = (row.get("label") or "").strip().lower()
        label = 0 if lbl_str in NORMAL_DIR_NAMES else 1
        img_rel = (row.get("image") or "").strip().lstrip("/")
        img_mem = f"{prefix}{img_rel}"
        if img_mem not in all_members:
            continue
        mask_rel = (row.get("mask") or "").strip().lstrip("/")
        mask_members: tuple[str, ...] = ()
        if label == 1 and mask_rel:
            m_mem = f"{prefix}{mask_rel}"
            if m_mem in all_members:
                mask_members = (m_mem,)
        samples.append(
            ZipSample(
                dataset=dataset_name,
                category=cat,
                split=split,
                zip_path=str(zip_path),
                image_member=img_mem,
                label=label,
                mask_members=mask_members,
                defect="good" if label == 0 else "anomaly",
            )
        )
    return samples


def load_heldout_zip(
    zip_path: str | Path,
    dataset_name: str | None = None,
    categories: Sequence[str] | None = None,
) -> list[ZipSample]:
    """Parse MVTec-AD, VisA (MMAD MVTec-style or classic 1cls.csv), MVTec-LOCO, or GoodsAD directly from `.zip`."""
    zp = Path(zip_path)
    ds_name = dataset_name or zp.stem.lower().replace("-", "_")
    cat_filter = set(categories) if categories is not None else None

    with zipfile.ZipFile(zp, "r") as zf:
        raw_names = [n for n in zf.namelist() if not _is_junk_member(n)]

        # Check for classic VisA split_csv/1cls.csv layout first
        visa_csvs = [
            n for n in raw_names
            if n.replace("\\", "/").lower().endswith("split_csv/1cls.csv")
        ]
        if visa_csvs:
            return _parse_classic_visa_zip(zf, zp, sorted(visa_csvs)[0], ds_name, cat_filter)

    # MVTec-style layout (covers MMAD MVTec-AD.zip, VisA.zip, MVTec-LOCO.zip, GoodsAD.zip, & flat zips):
    #   [prefix/]<category>/train/<defect>/<img_file>
    #   [prefix/]<category>/validation/<defect>/<img_file>
    #   [prefix/]<category>/test/<defect>/<img_file>
    #   [prefix/]<category>/ground_truth/<defect>/<mask_file>            (MVTec-AD, VisA, GoodsAD)
    #   [prefix/]<category>/ground_truth/<defect>/<img_stem>/<mask>.png  (MVTec-LOCO multi-mask)
    single_masks: dict[tuple[str, str, str, str], str] = {}
    loco_masks: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)
    image_entries: list[tuple[str, str, str, str, str, str]] = []  # (prefix, cat, split, defect, stem, member)

    for member in sorted(raw_names):
        norm = member.replace("\\", "/")
        parts = [p for p in norm.split("/") if p]
        if len(parts) < 4:
            continue
        ext = os.path.splitext(parts[-1])[1].lower()
        if ext not in IMAGE_EXTS:
            continue

        # Check ground_truth mask patterns first
        gt_idx = -1
        for idx in range(1, len(parts) - 2):
            if parts[idx].lower() == "ground_truth":
                gt_idx = idx
                break
        if gt_idx >= 1:
            prefix = "/".join(parts[:gt_idx - 1])
            cat = parts[gt_idx - 1]
            defect = parts[gt_idx + 1]
            rem = len(parts) - (gt_idx + 2)
            if rem == 1:
                # Single mask file: ground_truth/<defect>/<stem>[_mask].png
                stem = os.path.splitext(parts[-1])[0]
                base_stem = _strip_mask_suffix(stem)
                single_masks[(prefix, cat, defect, stem)] = member
                single_masks.setdefault((prefix, cat, defect, base_stem), member)
            elif rem == 2:
                # MVTec-LOCO multi-mask folder: ground_truth/<defect>/<img_stem>/<idx>.png
                img_stem = parts[gt_idx + 2]
                loco_masks[(prefix, cat, defect, img_stem)].append(member)
            continue

        # Check train / test / validation image pattern: [prefix/]<cat>/<split>/<defect>/<file>
        split_idx = len(parts) - 3
        split = parts[split_idx].lower()
        if split in ("train", "test", "validation") and split_idx >= 1:
            prefix = "/".join(parts[:split_idx - 1])
            cat = parts[split_idx - 1]
            if cat_filter is not None and cat not in cat_filter:
                continue
            defect = parts[split_idx + 1]
            stem = os.path.splitext(parts[-1])[0]
            image_entries.append((prefix, cat, split, defect, stem, member))

    samples: list[ZipSample] = []
    for prefix, cat, split, defect, stem, member in image_entries:
        is_normal = defect.lower() in NORMAL_DIR_NAMES
        if is_normal:
            samples.append(
                ZipSample(
                    dataset=ds_name,
                    category=cat,
                    split=split,
                    zip_path=str(zp),
                    image_member=member,
                    label=0,
                    mask_members=(),
                    defect="good",
                )
            )
            continue

        # Anomalous sample: resolve multi-mask directory first, then single mask file
        multi = loco_masks.get((prefix, cat, defect, stem))
        if multi:
            mask_tuple = tuple(sorted(multi))
        else:
            single = (
                single_masks.get((prefix, cat, defect, f"{stem}_mask"))
                or single_masks.get((prefix, cat, defect, stem))
            )
            mask_tuple = (single,) if single is not None else ()

        samples.append(
            ZipSample(
                dataset=ds_name,
                category=cat,
                split=split,
                zip_path=str(zp),
                image_member=member,
                label=1,
                mask_members=mask_tuple,
                defect=defect,
            )
        )

    return samples


class ZipImageStore:
    """Zero-unpacking per-archive ZipFile handle cache + bounded LRU decoded-PIL cache for shared references."""

    def __init__(self, pil_cache_maxsize: int = 64) -> None:
        self._zips: dict[str, zipfile.ZipFile] = {}
        self._pil_cache: OrderedDict[tuple[str, str, str], Image.Image] = OrderedDict()
        self._pil_cache_maxsize: int = max(0, int(pil_cache_maxsize))

    def _get(self, zip_path: str) -> zipfile.ZipFile:
        zf = self._zips.get(zip_path)
        if zf is None:
            zf = zipfile.ZipFile(zip_path, "r")
            self._zips[zip_path] = zf
        return zf

    def read_pil(self, zip_path: str, member: str, mode: str = "RGB", *, cache: bool = False) -> Image.Image:
        key = (zip_path, member, mode)
        if cache and self._pil_cache_maxsize > 0 and key in self._pil_cache:
            self._pil_cache.move_to_end(key)
            return self._pil_cache[key]
        raw = self._get(zip_path).read(member)
        with Image.open(io.BytesIO(raw)) as im:
            out = im.convert(mode)
        if cache and self._pil_cache_maxsize > 0:
            try:
                out._cache_key = key  # type: ignore[attr-defined]
            except Exception:
                pass
            self._pil_cache[key] = out
            self._pil_cache.move_to_end(key)
            while len(self._pil_cache) > self._pil_cache_maxsize:
                self._pil_cache.popitem(last=False)
        return out

    def read_image_tensor(self, zip_path: str, member: str, size: int) -> torch.Tensor:
        pil = self.read_pil(zip_path, member, mode="RGB")
        resized = pil.resize((size, size), Image.BICUBIC)
        arr = np.array(resized, copy=True)
        return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0

    def read_mask_and_width(
        self,
        zip_path: str,
        mask_members: Sequence[str],
        eval_size: int,
    ) -> tuple[np.ndarray, float]:
        """Union one or more mask PNGs at original resolution, compute short-axis width, then resize."""
        if not mask_members:
            return np.zeros((eval_size, eval_size), dtype=bool), 0.0

        union_orig: np.ndarray | None = None
        for m in mask_members:
            arr = np.asarray(self.read_pil(zip_path, m, mode="L")) > 0
            if union_orig is None:
                union_orig = arr
            else:
                if arr.shape != union_orig.shape:
                    resized = np.asarray(
                        Image.fromarray(arr.astype(np.uint8) * 255).resize(
                            (union_orig.shape[1], union_orig.shape[0]), Image.NEAREST
                        )
                    ) > 0
                    union_orig = union_orig | resized
                else:
                    union_orig = union_orig | arr

        assert union_orig is not None
        width_px = defect_short_axis_px(union_orig) if union_orig.any() else 0.0
        resized_eval = (
            np.asarray(
                Image.fromarray(union_orig.astype(np.uint8) * 255).resize(
                    (eval_size, eval_size), Image.NEAREST
                )
            )
            > 0
        )
        return resized_eval, float(width_px)

    def close(self) -> None:
        for zf in self._zips.values():
            zf.close()
        self._zips.clear()
        self._pil_cache.clear()

    def __enter__(self) -> "ZipImageStore":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Scorer Interface & Implementations (`nn_dinov2`, `sensenova_cgf`, `fixpoint_coupled`)
# ---------------------------------------------------------------------------

class AnomalyScorer(Protocol):
    primary_variant: str
    variant_names: tuple[str, ...]

    def prepare_category(self, ref_pils: list[Image.Image]) -> Any: ...

    def score_query(
        self,
        query_pil: Image.Image,
        ref_pils: list[Image.Image],
        cat_state: Any,
        query_idx: int,
        seed: int,
    ) -> dict[str, np.ndarray]: ...


def _pil_to_unit_tensor(img: Image.Image, size: int, device: str) -> torch.Tensor:
    resized = img.convert("RGB").resize((size, size), Image.BICUBIC)
    arr = np.array(resized, copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).float().to(device) / 255.0


@torch.no_grad()
def _ruler_self_patch_compare(ruler: Any, query_images: torch.Tensor, excl_radius: int = 2, topk: int = 3):
    """Zero-shot non-local self-patch comparison when K=0 references are available (multi-scale safe)."""
    from iadu.fixpoint.radio_comparator import GeometricResidual

    q_grids = ruler.extract_patch_grid(query_images)
    b = q_grids[0].shape[0]
    device = q_grids[0].device
    target_hp = max(int(g.shape[2]) for g in q_grids)
    target_wp = max(int(g.shape[3]) for g in q_grids)
    score_acc = torch.zeros((b, target_hp, target_wp), device=device, dtype=torch.float32)
    mask_cache: dict[tuple[int, int], torch.Tensor] = {}
    last_q = last_m = None

    for q_grid in q_grids:
        _, d, hp, wp = q_grid.shape
        p = hp * wp
        if (hp, wp) not in mask_cache:
            ys = torch.arange(hp, device=device)
            xs = torch.arange(wp, device=device)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            cy = gy.reshape(p, 1)
            cx = gx.reshape(p, 1)
            local = (cy - cy.T).abs().le(excl_radius) & (cx - cx.T).abs().le(excl_radius)
            if local.all():
                local = torch.eye(p, dtype=torch.bool, device=device)
            mask_cache[(hp, wp)] = local
        local = mask_cache[(hp, wp)]
        eff_k = max(1, min(topk, p - int(local[0].sum().item())))

        q_flat = q_grid.permute(0, 2, 3, 1).reshape(b, p, d)  # [B, P, D]
        sim = torch.bmm(q_flat, q_flat.transpose(1, 2))       # [B, P, P]
        sim = sim.masked_fill(local.unsqueeze(0), -1e9)
        vals, idx = sim.topk(k=eff_k, dim=-1)                 # [B, P, K]
        weights = vals.softmax(dim=-1)
        max_sim = (vals * weights).sum(dim=-1)                # [B, P]
        # Gather matched patches per batch element
        matched_list = []
        for bi in range(b):
            gathered = q_flat[bi][idx[bi]]                    # [P, K, D]
            matched_list.append((gathered * weights[bi].unsqueeze(-1)).sum(dim=-2))
        matched = torch.stack(matched_list, dim=0)            # [B, P, D]
        layer_map = (1.0 - max_sim).view(b, hp, wp).float()
        if (hp, wp) != (target_hp, target_wp):
            layer_map = F.interpolate(
                layer_map[:, None], size=(target_hp, target_wp), mode="bilinear", align_corners=False
            )[:, 0]
        score_acc = score_acc + layer_map
        last_q = q_grid
        last_m = matched.permute(0, 2, 1).reshape(b, d, hp, wp)

    assert last_q is not None and last_m is not None
    return GeometricResidual(
        anomaly_map=score_acc / len(q_grids),
        residual=last_q - last_m,
        matched_ref=last_m,
        query_feat=last_q,
    )


def _upsample_2d(t2d: torch.Tensor, eval_size: int) -> np.ndarray:
    return (
        F.interpolate(t2d[:, None].float(), size=(eval_size, eval_size), mode="bilinear", align_corners=False)[0, 0]
        .cpu()
        .numpy()
    )


def _apply_gaussian_smooth(amap: np.ndarray, sigma: float = 0.0) -> np.ndarray:
    """Apply optional 2D Gaussian smoothing (AnomalyDINO / PatchCore standard); no-op when sigma <= 0."""
    if float(sigma) <= 0.0:
        return amap
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(np.asarray(amap, dtype=np.float32), sigma=float(sigma)).astype(np.float32)


def validate_checkpoint_dir(ckpt_dir: Path | None, allow_untrained_base: bool = False) -> tuple[Path | None, Path | None]:
    """Strictly verify checkpoint dir & required artifacts (`calibrator.pt`, `lora_adapter/`).

    Refuses silent fallback to an untrained base model unless `allow_untrained_base=True`.
    """
    if ckpt_dir is None:
        if not allow_untrained_base:
            raise ValueError(
                "REFUSED: --ckpt-dir is required for `sensenova_cgf` / `fixpoint_coupled`. "
                "Pass --allow-untrained-base explicitly if you intentionally want an untrained base model."
            )
        return None, None
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {ckpt_dir}")
    cal_path = ckpt_dir / "calibrator.pt"
    if not cal_path.is_file():
        raise FileNotFoundError(
            f"Missing required calibrator checkpoint: {cal_path} (refusing silent fallback to untrained calibrator)."
        )
    lora_dir = ckpt_dir / "lora_adapter"
    if not lora_dir.is_dir():
        raise FileNotFoundError(
            f"Missing required LoRA adapter directory: {lora_dir} (refusing silent fallback to base generator)."
        )
    return cal_path, lora_dir


def _probe_peft_adapter_dir(path: Path) -> Path | None:
    """Resolve an adapter directory from either a direct PEFT export or a UniFlow/S1 checkpoint parent."""
    if not path.is_dir():
        return None
    if (path / "adapter_config.json").is_file():
        return path
    for sub in ("standard_peft_export", "unified_lora", "lora_adapter"):
        cand = path / sub
        if (cand / "adapter_config.json").is_file():
            return cand
    return None


def detect_pure_k1_adapter(path: Path | None) -> bool:
    """Return True if `path` (or its resolved adapter dir/meta) represents a Pure K=1 unified PEFT export."""
    if path is None:
        return False
    p = Path(path)
    low_name = p.name.lower()
    if low_name in ("standard_peft_export", "unified_lora") or "pure_k1" in str(p).lower():
        return True
    for meta_cand in (p / "meta.json", p / "standard_peft_export" / "meta.json", p.parent / "meta.json"):
        if meta_cand.is_file():
            try:
                meta = json.loads(meta_cand.read_text(encoding="utf-8"))
                gen_arch = str(meta.get("gen_arch") or meta.get("arch") or "").lower()
                if "pure_k1" in gen_arch or bool(meta.get("single_permanent_adapter")) or bool(meta.get("standard_peft_export")):
                    return True
            except Exception:
                pass
    cfg_cand = p / "adapter_config.json"
    if cfg_cand.is_file():
        try:
            cfg = json.loads(cfg_cand.read_text(encoding="utf-8"))
            mods = cfg.get("target_modules") or []
            if isinstance(mods, list):
                has_gen = any("_mot_gen" in str(m) for m in mods)
                has_und = any(
                    str(m) in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
                    or ("_mot_gen" not in str(m) and any(tok in str(m) for tok in ("q_proj", "k_proj", "v_proj", "o_proj")))
                    for m in mods
                )
                if has_gen and has_und:
                    return True
        except Exception:
            pass
    return False


def _probe_calibrator_source(ckpt_dir: Path | None, peft_adapter: Path | None) -> tuple[Path | None, str]:
    """Locate calibrator weights (`calibrator.pt` or `trainer_state.pt`) near `ckpt_dir` / `peft_adapter`."""
    search_dirs: list[Path] = []
    for p in (ckpt_dir, peft_adapter, peft_adapter.parent if peft_adapter is not None else None):
        if p is not None and p.is_dir() and p not in search_dirs:
            search_dirs.append(p)
    for d in search_dirs:
        cp = d / "calibrator.pt"
        if cp.is_file():
            return cp, "calibrator_pt"
    for d in search_dirs:
        tp = d / "trainer_state.pt"
        if tp.is_file():
            return tp, "trainer_state_pt"
    return None, "none"


def resolve_uniflow_checkpoint(
    ckpt_dir: Path | None = None,
    peft_adapter: Path | None = None,
    allow_untrained_base: bool = False,
) -> dict[str, Any]:
    """Validate and resolve either a Pure K=1 PEFT export (`--peft-adapter` / `--ckpt-dir`) or legacy S1/S2 ckpt."""
    if peft_adapter is not None:
        adapter_dir = _probe_peft_adapter_dir(peft_adapter)
        if adapter_dir is None:
            raise FileNotFoundError(
                f"PEFT adapter directory does not contain `adapter_config.json` (checked direct & standard subdirs): {peft_adapter}"
            )
        cal_path, cal_kind = _probe_calibrator_source(ckpt_dir, adapter_dir)
        is_pure_k1 = detect_pure_k1_adapter(adapter_dir) or detect_pure_k1_adapter(peft_adapter)
        return {
            "adapter_dir": adapter_dir,
            "cal_path": cal_path,
            "cal_kind": cal_kind,
            "is_pure_k1": is_pure_k1,
        }

    if ckpt_dir is not None and ckpt_dir.is_dir():
        # Auto-detect UniFlow Pure K=1 checkpoint layout (standard_peft_export / unified_lora / direct PEFT)
        uniflow_direct = (ckpt_dir / "adapter_config.json").is_file()
        uniflow_sub = None
        for sub in ("standard_peft_export", "unified_lora"):
            if (ckpt_dir / sub / "adapter_config.json").is_file():
                uniflow_sub = ckpt_dir / sub
                break
        if uniflow_direct or uniflow_sub is not None:
            adapter_dir = ckpt_dir if uniflow_direct else uniflow_sub
            assert adapter_dir is not None
            cal_path, cal_kind = _probe_calibrator_source(ckpt_dir, adapter_dir)
            return {
                "adapter_dir": adapter_dir,
                "cal_path": cal_path,
                "cal_kind": cal_kind,
                "is_pure_k1": True,
            }

    # Fallback to strict legacy S1/S2 checkpoint validation (`calibrator.pt` + `lora_adapter/`)
    cal_path, lora_dir = validate_checkpoint_dir(ckpt_dir, allow_untrained_base=allow_untrained_base)
    return {
        "adapter_dir": lora_dir,
        "cal_path": cal_path,
        "cal_kind": "calibrator_pt" if cal_path is not None else "none",
        "is_pure_k1": False,
    }


def load_peft_or_s1_checkpoint(
    adapter: Any,
    ckpt_dir: Path | None,
    device: str,
    *,
    peft_adapter: Path | None = None,
    merge_peft: bool = False,
    allow_untrained_base: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Load legacy S1/S2 LoRA or Pure K=1 `standard_peft_export`, optionally running `merge_and_unload()`."""
    from iadu.fixpoint.cgf import MonotoneFieldCalibrator

    resolved = resolve_uniflow_checkpoint(
        ckpt_dir=ckpt_dir,
        peft_adapter=peft_adapter,
        allow_untrained_base=allow_untrained_base,
    )
    adapter_dir: Path | None = resolved["adapter_dir"]
    cal_path: Path | None = resolved["cal_path"]
    cal_kind: str = str(resolved["cal_kind"])
    is_pure_k1: bool = bool(resolved["is_pure_k1"])

    cal = MonotoneFieldCalibrator(in_channels=2, hidden=32).to(device)
    calibrator_loaded = False
    if cal_path is not None:
        state = torch.load(cal_path, map_location=device, weights_only=False)
        if isinstance(state, dict) and "calibrator" in state and state["calibrator"] is not None:
            cal.load_state_dict(state["calibrator"])
            calibrator_loaded = True
        elif cal_kind == "calibrator_pt":
            cal.load_state_dict(state)
            calibrator_loaded = True

    merged = False
    if adapter_dir is not None:
        from peft import PeftModel

        peft_model = PeftModel.from_pretrained(
            adapter.model.language_model.model,
            str(adapter_dir),
            is_trainable=False,
        )
        if merge_peft:
            adapter.model.language_model.model = peft_model.merge_and_unload()
            merged = True
        else:
            adapter.model.language_model.model = peft_model

    adapter.model.eval()
    cal.eval()
    try:
        adapter._weight_revision = int(getattr(adapter, "_weight_revision", 0)) + 1
    except Exception:
        pass

    load_meta = {
        "adapter_dir": str(adapter_dir) if adapter_dir is not None else None,
        "cal_path": str(cal_path) if cal_path is not None else None,
        "calibrator_loaded": calibrator_loaded,
        "is_pure_k1": is_pure_k1,
        "merged_peft": merged,
        "recommended_same_weight_keep": bool(merged or is_pure_k1),
    }
    return cal, load_meta


def _load_s1_checkpoint(
    adapter: Any,
    ckpt_dir: Path | None,
    device: str,
    allow_untrained_base: bool = False,
):
    cal, _ = load_peft_or_s1_checkpoint(
        adapter,
        ckpt_dir,
        device,
        peft_adapter=None,
        merge_peft=False,
        allow_untrained_base=allow_untrained_base,
    )
    return cal


# ---------------------------------------------------------------------------
# Zero-Shot Same-Weight `_und` Log-Odds Readout & 3-Param Source-Domain Calibration
# ---------------------------------------------------------------------------

def _stable_sigmoid_np(x: np.ndarray | float) -> np.ndarray | float:
    is_scalar = np.ndim(x) == 0
    arr = np.asarray(x, dtype=np.float64)
    out = np.where(arr >= 0.0, 1.0 / (1.0 + np.exp(-np.clip(arr, -60.0, 60.0))), np.exp(np.clip(arr, -60.0, 60.0)) / (1.0 + np.exp(np.clip(arr, -60.0, 60.0))))
    return float(out) if is_scalar else out.astype(np.float64)


def _assert_source_domain_calibrator(fit_source: str | None) -> None:
    """Strictly refuse calibrators fit on held-out benchmarks (zero-leakage guard)."""
    if not fit_source:
        return
    low = str(fit_source).lower()
    for tok in _HELDOUT_LEAK_TOKENS:
        if tok in low:
            raise ValueError(
                f"ZERO-LEAKAGE VIOLATION: Joint calibrator fit_source={fit_source!r} references held-out token {tok!r}. "
                "3-parameter joint calibration MUST be fit strictly on source-domain Real-IAD via product-family holdout."
            )


@dataclass(frozen=True)
class JointLogitCalibrator:
    """3-parameter logistic calibrator `sigma(bias + w_v * v + w_s * s)` fit strictly on source domain."""

    bias: float = 0.0
    w_v: float = 1.0
    w_s: float = 0.1
    fit_source: str = "default_prior"
    leave_out_protocol: str = "none"
    cv_summary: dict[str, Any] | None = None

    def predict_logit(
        self,
        v: np.ndarray | float,
        s: np.ndarray | float,
    ) -> np.ndarray | float:
        is_scalar = np.ndim(v) == 0 and np.ndim(s) == 0
        z = float(self.bias) + float(self.w_v) * np.asarray(v, dtype=np.float64) + float(self.w_s) * np.asarray(s, dtype=np.float64)
        return float(z) if is_scalar else z.astype(np.float64)

    def predict_prob(
        self,
        v: np.ndarray | float,
        s: np.ndarray | float,
    ) -> np.ndarray | float:
        return _stable_sigmoid_np(self.predict_logit(v, s))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "bias": float(self.bias),
            "w_v": float(self.w_v),
            "w_s": float(self.w_s),
            "fit_source": str(self.fit_source),
            "leave_out_protocol": str(self.leave_out_protocol),
        }
        if self.cv_summary is not None:
            out["cv_summary"] = self.cv_summary
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "JointLogitCalibrator":
        fit_source = str(payload.get("fit_source") or payload.get("source") or "real_iad_source")
        _assert_source_domain_calibrator(fit_source)
        raw_b = float(payload["bias"] if "bias" in payload else payload.get("b", 0.0))
        raw_wv = float(payload["w_v"])
        raw_ws = float(payload["w_s"])
        # If standardized stats are present, fold them cleanly into exact 3-param (bias, w_v, w_s)
        v_mean = float(payload.get("v_mean", 0.0))
        v_std = max(float(payload.get("v_std", 1.0)), 1e-8)
        s_mean = float(payload.get("s_mean", 0.0))
        s_std = max(float(payload.get("s_std", 1.0)), 1e-8)
        eff_wv = raw_wv / v_std
        eff_ws = raw_ws / s_std
        eff_b = raw_b - eff_wv * v_mean - eff_ws * s_mean
        return cls(
            bias=float(eff_b),
            w_v=float(eff_wv),
            w_s=float(eff_ws),
            fit_source=fit_source,
            leave_out_protocol=str(payload.get("leave_out_protocol") or "group_kfold_product_family"),
            cv_summary=payload.get("cv_summary"),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "JointLogitCalibrator":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Joint calibration JSON not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data)


def _fit_logistic_3param(
    v: np.ndarray,
    s: np.ndarray,
    y: np.ndarray,
    *,
    l2_reg: float = 1e-2,
    enforce_nonneg_weights: bool = True,
    max_iter: int = 200,
) -> tuple[float, float, float]:
    """Fit exact 3-parameter logistic regression `sigma(b + w_v * v + w_s * s)` with optional `w_v, w_s >= 0`."""
    v_arr = np.asarray(v, dtype=np.float64).reshape(-1)
    s_arr = np.asarray(s, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    n = len(y_arr)
    if n < 2:
        return 0.0, 1.0, 0.1

    v_mean, v_std = float(v_arr.mean()), max(float(v_arr.std()), 1e-6)
    s_mean, s_std = float(s_arr.mean()), max(float(s_arr.std()), 1e-6)
    vn = (v_arr - v_mean) / v_std
    sn = (s_arr - s_mean) / s_std
    X = np.stack([np.ones(n, dtype=np.float64), vn, sn], axis=1)  # [N, 3]

    # Balanced class weights prevent severe skew when normal/anomaly counts differ across source families
    n_pos = float((y_arr > 0.5).sum())
    n_neg = float(n - n_pos)
    if n_pos > 0 and n_neg > 0:
        sample_w = np.where(y_arr > 0.5, 0.5 * n / n_pos, 0.5 * n / n_neg)
    else:
        sample_w = np.ones(n, dtype=np.float64)

    theta = np.array([0.0, 0.5, 0.5], dtype=np.float64)
    reg_vec = np.array([0.0, float(l2_reg), float(l2_reg)], dtype=np.float64)

    def _loss(th: np.ndarray) -> float:
        z = np.clip(X @ th, -40.0, 40.0)
        nll = np.mean(sample_w * (np.logaddexp(0.0, z) - y_arr * z))
        return float(nll + 0.5 * np.sum(reg_vec * (th ** 2)))

    for _ in range(max_iter):
        z = np.clip(X @ theta, -40.0, 40.0)
        p = _stable_sigmoid_np(z)
        err = sample_w * (p - y_arr)
        grad = (X.T @ err) / float(n) + reg_vec * theta
        w_hess = sample_w * np.clip(p * (1.0 - p), 1e-6, 0.25)
        H = (X.T * w_hess) @ X / float(n) + np.diag(reg_vec + 1e-6)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = grad * 0.1

        cur_loss = _loss(theta)
        alpha = 1.0
        accepted = False
        while alpha >= 1e-4:
            cand = theta - alpha * step
            if enforce_nonneg_weights:
                cand[1] = max(0.0, cand[1])
                cand[2] = max(0.0, cand[2])
            if _loss(cand) <= cur_loss + 1e-12:
                if float(np.max(np.abs(cand - theta))) < 1e-8:
                    theta = cand
                    accepted = True
                    break
                theta = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted or float(np.max(np.abs(alpha * step))) < 1e-7:
            break

    eff_wv = float(theta[1] / v_std)
    eff_ws = float(theta[2] / s_std)
    eff_b = float(theta[0] - eff_wv * v_mean - eff_ws * s_mean)
    if enforce_nonneg_weights:
        eff_wv = max(0.0, eff_wv)
        eff_ws = max(0.0, eff_ws)
    return eff_b, eff_wv, eff_ws


def fit_joint_calibrator_lopo(
    records: Sequence[Mapping[str, Any]],
    *,
    fit_source: str = "Real-IAD",
    l2_reg: float = 1e-2,
    enforce_nonneg_weights: bool = True,
) -> JointLogitCalibrator:
    """Fit 3-parameter `JointLogitCalibrator` strictly on source-domain records with Leave-One-Product-Family-Out CV."""
    _assert_source_domain_calibrator(fit_source)
    if len(records) < 4:
        raise ValueError(f"Need at least 4 source-domain records to fit joint calibrator, got {len(records)}")

    for rec in records:
        src = rec.get("source")
        if src is not None:
            _assert_source_domain_calibrator(str(src))

    labels = np.array([int(r["label"]) for r in records], dtype=np.uint8)
    v_vals = np.array([float(r["v_dpure"]) for r in records], dtype=np.float64)
    s_vals = np.array([float(r["s_und"]) for r in records], dtype=np.float64)
    families = [str(r.get("family") or r.get("product_family") or r.get("category") or "unknown") for r in records]
    uniq_fams = sorted(set(families))

    oof_v = np.zeros_like(v_vals)
    oof_s = np.zeros_like(s_vals)
    oof_joint = np.zeros_like(v_vals)
    per_family_cv: dict[str, dict[str, Any]] = {}

    if len(uniq_fams) >= 2:
        for fam in uniq_fams:
            val_mask = np.array([f == fam for f in families], dtype=bool)
            tr_mask = ~val_mask
            b_f, wv_f, ws_f = _fit_logistic_3param(
                v_vals[tr_mask],
                s_vals[tr_mask],
                labels[tr_mask],
                l2_reg=l2_reg,
                enforce_nonneg_weights=enforce_nonneg_weights,
            )
            cal_f = JointLogitCalibrator(bias=b_f, w_v=wv_f, w_s=ws_f, fit_source=fit_source)
            jp = np.asarray(cal_f.predict_prob(v_vals[val_mask], s_vals[val_mask]), dtype=np.float64)
            oof_v[val_mask] = v_vals[val_mask]
            oof_s[val_mask] = s_vals[val_mask]
            oof_joint[val_mask] = jp
            y_val = labels[val_mask]
            if len(np.unique(y_val)) >= 2:
                per_family_cv[fam] = {
                    "num_samples": int(val_mask.sum()),
                    "bias": b_f,
                    "w_v": wv_f,
                    "w_s": ws_f,
                    "d_pure_only": image_metrics(y_val, v_vals[val_mask]),
                    "_und_only": image_metrics(y_val, s_vals[val_mask]),
                    "joint_d_pure_plus_und": image_metrics(y_val, jp),
                }

    b_all, wv_all, ws_all = _fit_logistic_3param(
        v_vals,
        s_vals,
        labels,
        l2_reg=l2_reg,
        enforce_nonneg_weights=enforce_nonneg_weights,
    )
    cv_summary: dict[str, Any] = {
        "num_records": int(len(records)),
        "num_families": int(len(uniq_fams)),
        "enforce_nonneg_weights": bool(enforce_nonneg_weights),
        "l2_reg": float(l2_reg),
        "per_family_lopo": per_family_cv,
    }
    if len(uniq_fams) >= 2 and len(np.unique(labels)) >= 2:
        cv_summary["oof_pooled"] = {
            "d_pure_only": image_metrics(labels, oof_v),
            "_und_only": image_metrics(labels, oof_s),
            "joint_d_pure_plus_und": image_metrics(labels, oof_joint),
        }
        if per_family_cv:
            cv_summary["lopo_macro"] = {
                arm: _macro_average({fam: info[arm] for fam, info in per_family_cv.items()})
                for arm in ("d_pure_only", "_und_only", "joint_d_pure_plus_und")
            }

    return JointLogitCalibrator(
        bias=b_all,
        w_v=wv_all,
        w_s=ws_all,
        fit_source=fit_source,
        leave_out_protocol="leave_one_product_family_out" if len(uniq_fams) >= 2 else "single_group_fit",
        cv_summary=cv_summary,
    )


def _resolve_binary_first_token_ids(
    tokenizer: Any,
    pos_word: str = "defective",
    neg_word: str = "normal",
) -> tuple[list[int], list[int]]:
    """Collect disjoint first-token IDs for positive (`defective`) and negative (`normal`) variants."""
    def _variants(w: str) -> list[str]:
        base = w.strip()
        cands = [base, base.capitalize(), f" {base}", f" {base.capitalize()}"]
        out: list[str] = []
        for c in cands:
            if c not in out:
                out.append(c)
        return out

    pos_ids: list[int] = []
    for txt in _variants(pos_word):
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if ids and int(ids[0]) not in pos_ids:
            pos_ids.append(int(ids[0]))

    neg_ids: list[int] = []
    for txt in _variants(neg_word):
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if ids and int(ids[0]) not in neg_ids:
            neg_ids.append(int(ids[0]))

    overlap = set(pos_ids) & set(neg_ids)
    if overlap:
        pos_ids = [i for i in pos_ids if i not in overlap]
        neg_ids = [i for i in neg_ids if i not in overlap]
    if not pos_ids or not neg_ids:
        raise ValueError(f"Failed to resolve disjoint first-token IDs for pos={pos_word!r} vs neg={neg_word!r}")
    return pos_ids, neg_ids


@torch.no_grad()
def compute_und_binary_log_odds(
    adapter: Any,
    query_pil: Image.Image,
    *,
    prompt: str = DEFAULT_ZERO_SHOT_UND_PROMPT,
    system_message: str = DEFAULT_ZERO_SHOT_UND_SYSTEM,
    pos_word: str = "defective",
    neg_word: str = "normal",
    min_pixels: int = 384 * 384,
    max_pixels: int = 512 * 512,
    IMG_START_TOKEN: str = "<img>",
    IMG_END_TOKEN: str = "</img>",
    IMG_CONTEXT_TOKEN: str = "<IMG_CONTEXT>",
) -> float:
    """Zero-shot same-weight `_und` first-token log-odds `log P("defective") - log P("normal")` on `query_pil`.

    Uses strictly the single image `query_pil` and the same loaded SenseNova model weights (0 external encoders).
    Supports lightweight custom `adapter.score_und_binary_log_odds(query_pil, prompt=...)` hooks for mocks.
    """
    if hasattr(adapter, "score_und_binary_log_odds") and callable(adapter.score_und_binary_log_odds):
        return float(adapter.score_und_binary_log_odds(query_pil, prompt=prompt))

    from sensenova_u1.models.neo_unify.conversation import get_conv_template
    from sensenova_u1.models.neo_unify.modeling_neo_chat import load_image_native
    from sensenova_u1.models.neo_unify.modeling_qwen3 import create_block_causal_mask

    m = adapter.model
    tok = adapter.tokenizer
    device = adapter.device
    dtype = adapter.dtype

    pos_ids, neg_ids = _resolve_binary_first_token_ids(tok, pos_word=pos_word, neg_word=neg_word)

    img_ctx_id = tok.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    img_start_id = tok.convert_tokens_to_ids(IMG_START_TOKEN)
    m.img_context_token_id = img_ctx_id
    m.img_start_token_id = img_start_id

    pixel_values, grid_hw = load_image_native(
        query_pil.convert("RGB"),
        m.patch_size,
        m.downsample_ratio,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        upscale=False,
    )
    pixel_values = pixel_values.to(device=device, dtype=dtype)
    grid_hw = grid_hw.to(device=device)

    template = get_conv_template(m.template)
    template.system_message = system_message
    template.append_message(template.roles[0], prompt)
    template.append_message(template.roles[1], None)
    prompt_str = template.get_prompt()

    n_tok = int(grid_hw[0, 0] * grid_hw[0, 1] * (m.downsample_ratio ** 2))
    img_toks = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * n_tok + IMG_END_TOKEN
    prompt_str = prompt_str.replace("<image>", img_toks, 1)

    input_ids = tok(prompt_str, return_tensors="pt")["input_ids"].to(device)
    indexes = m.get_thw_indexes(input_ids[0], grid_hw)
    attention_mask = {"full_attention": create_block_causal_mask(indexes[0]).to(device=device, dtype=dtype)}

    vit_embeds = m.extract_feature(pixel_values, grid_hw=grid_hw)
    embeds = m.language_model.get_input_embeddings()(input_ids).detach().clone()
    B, N, C = embeds.shape
    flat_embeds = embeds.reshape(B * N, C)
    selected = input_ids.reshape(B * N) == img_ctx_id
    if int(selected.sum().item()) != vit_embeds.reshape(-1, C).shape[0]:
        raise RuntimeError(
            f"Image token mismatch in `_und` log-odds readout: {int(selected.sum().item())} slots vs {vit_embeds.reshape(-1, C).shape[0]} features"
        )
    flat_embeds[selected] = vit_embeds.reshape(-1, C).to(device=device, dtype=flat_embeds.dtype)
    embeds = flat_embeds.reshape(B, N, C)

    lm_kwargs: dict[str, Any] = {
        "inputs_embeds": embeds,
        "indexes": indexes,
        "attention_mask": attention_mask,
        "use_cache": False,
        "return_dict": True,
    }
    if lm_supports_logits_to_keep(m.language_model):
        lm_kwargs["logits_to_keep"] = 1
    outputs = m.language_model(**lm_kwargs)
    last_logits = outputs.logits[0, -1, :].float()
    log_probs = F.log_softmax(last_logits, dim=-1)
    pos_idx = torch.tensor(pos_ids, device=log_probs.device, dtype=torch.long)
    neg_idx = torch.tensor(neg_ids, device=log_probs.device, dtype=torch.long)
    lp_pos = torch.logsumexp(log_probs[pos_idx], dim=0)
    lp_neg = torch.logsumexp(log_probs[neg_idx], dim=0)
    return float((lp_pos - lp_neg).item())


def _build_reference_und_prompt(
    num_refs: int,
    *,
    has_repair: bool = False,
    prompt: str | None = None,
) -> str:
    """Build dataset-agnostic native multi-image prompt for k=0,1,2,4 references (+ optional blind repair)."""
    k = max(0, int(num_refs))
    total_imgs = k + 1 + (1 if has_repair else 0)
    if k == 0 and not has_repair:
        if prompt is not None and prompt.count("<image>") >= 1:
            return prompt
        return DEFAULT_ZERO_SHOT_UND_PROMPT if prompt is None else f"<image>\n{prompt}"

    header_lines = [f"Image-{i + 1} (Normal Reference {i + 1}): <image>" for i in range(k)]
    q_slot = k + 1
    header_lines.append(f"Image-{q_slot} (Query Sample): <image>")
    if has_repair:
        header_lines.append(f"Image-{q_slot + 1} (Blind Counterfactual Self-Repair): <image>")
    header = "\n".join(header_lines)

    if prompt is not None:
        if prompt.count("<image>") == total_imgs:
            return prompt
        return f"{header}\n{prompt}"

    ref_clause = "the Normal Reference image(s)" if k > 0 else "normal defect-free expectations"
    rep_clause = f" and Image-{q_slot + 1} (Blind Counterfactual Self-Repair)" if has_repair else ""
    body = (
        f"Compare Image-{q_slot} (Query Sample) against {ref_clause}{rep_clause} carefully for any "
        f"surface, structural, or logical defect (including missing, extra, misplaced, or wrong-count "
        f"components). Answer with a single word: 'defective' or 'normal'."
    )
    return f"{header}\n{body}"


def _pil_cache_identity(img: Image.Image) -> Any:
    """Collision-free, GC-safe cache identity for a decoded PIL image."""
    src_key = getattr(img, "_cache_key", None)
    if src_key is not None:
        return ("src", src_key, img.size, img.mode)
    return ("bytes", img.size, img.mode, hashlib.blake2b(img.tobytes(), digest_size=16).hexdigest())


def _model_revision_key(adapter_or_model: Any, load_meta: Mapping[str, Any] | None = None) -> Any:
    """Cache revision key invalidated whenever model weights or merged/loaded adapters change."""
    meta_sig = tuple(sorted((str(k), str(v)) for k, v in (load_meta or {}).items()))
    return (
        id(adapter_or_model),
        id(getattr(adapter_or_model, "model", None)),
        int(getattr(adapter_or_model, "_weight_revision", 0)),
        meta_sig,
    )


@torch.no_grad()
def compute_und_reference_verdict_logodds(
    model: Any,
    query_pil: Image.Image,
    ref_pils: Sequence[Image.Image] = (),
    repair_pil: Image.Image | None = None,
    *,
    tokenizer: Any | None = None,
    prompt: str | None = None,
    system_message: str = DEFAULT_ZERO_SHOT_UND_SYSTEM,
    verdict_prefix: str = DEFAULT_REF_UND_VERDICT_PREFIX,
    pos_word: str = "defective",
    neg_word: str = "normal",
    min_pixels: int = 384 * 384,
    max_pixels: int = 512 * 512,
    IMG_START_TOKEN: str = "<img>",
    IMG_END_TOKEN: str = "</img>",
    IMG_CONTEXT_TOKEN: str = "<IMG_CONTEXT>",
    ref_prep_cache: OrderedDict[Any, list[tuple[torch.Tensor, torch.Tensor]]] | None = None,
    ref_prep_cache_maxsize: int = 16,
) -> float:
    """Unified Reference-Conditioned `_und` Anomaly Log-Odds Scorer (`k = 0, 1, 2, 4` refs + optional repair).

    Passes `[ref_1..ref_k, query]` (and optionally `blind_repair`) through SenseNova's native
    multi-image chat template in a SINGLE deterministic forward pass (zero decoding overhead)
    and returns calibrated log-odds `log P("defective") - log P("normal")` at the verdict token position.
    """
    refs = list(ref_pils or ())
    prompt_text = _build_reference_und_prompt(
        len(refs), has_repair=(repair_pil is not None), prompt=prompt
    )

    if hasattr(model, "score_und_reference_verdict_logodds") and callable(model.score_und_reference_verdict_logodds):
        return float(
            model.score_und_reference_verdict_logodds(
                query_pil, refs, repair_pil=repair_pil, prompt=prompt_text
            )
        )
    if (
        hasattr(model, "score_und_binary_log_odds")
        and callable(model.score_und_binary_log_odds)
        and getattr(model, "model", None) is None
    ):
        return float(model.score_und_binary_log_odds(query_pil, prompt=prompt_text))

    from sensenova_u1.models.neo_unify.conversation import get_conv_template
    from sensenova_u1.models.neo_unify.modeling_neo_chat import load_image_native
    from sensenova_u1.models.neo_unify.modeling_qwen3 import create_block_causal_mask

    m = model.model if (hasattr(model, "model") and model.model is not None) else model
    tok = tokenizer if tokenizer is not None else getattr(model, "tokenizer", None)
    if tok is None:
        raise ValueError("Tokenizer is required for compute_und_reference_verdict_logodds.")
    device = getattr(model, "device", None)
    dtype = getattr(model, "dtype", None)
    if device is None or dtype is None:
        first_param = next(m.parameters())
        device = device if device is not None else first_param.device
        dtype = dtype if dtype is not None else first_param.dtype

    pos_ids, neg_ids = _resolve_binary_first_token_ids(tok, pos_word=pos_word, neg_word=neg_word)

    img_ctx_id = tok.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    img_start_id = tok.convert_tokens_to_ids(IMG_START_TOKEN)
    m.img_context_token_id = img_ctx_id
    m.img_start_token_id = img_start_id

    all_pils: list[Image.Image] = [*refs, query_pil]
    if repair_pil is not None:
        all_pils.append(repair_pil)

    per_img_max = min(int(max_pixels), (2048 * 2048) // max(1, len(all_pils)))
    per_img_min = min(int(min_pixels), per_img_max)
    pv_list: list[torch.Tensor] = []
    ghw_list: list[torch.Tensor] = []

    # Cache per-reference `load_image_native` preprocessing across queries sharing `refs`,
    # while STILL passing the exact ordered `[refs, query(, repair)]` batch into `extract_feature`.
    if refs and ref_prep_cache is not None and int(ref_prep_cache_maxsize) > 0:
        ref_key = (
            tuple(_pil_cache_identity(im) for im in refs),
            int(per_img_min),
            int(per_img_max),
            int(m.patch_size),
            float(m.downsample_ratio),
            str(device),
            str(dtype),
        )
        if ref_key in ref_prep_cache:
            cached_ref_pairs = ref_prep_cache[ref_key]
            ref_prep_cache.move_to_end(ref_key)
        else:
            cached_ref_pairs = []
            for r_im in refs:
                pv_r, ghw_r = load_image_native(
                    r_im.convert("RGB"),
                    m.patch_size,
                    m.downsample_ratio,
                    min_pixels=per_img_min,
                    max_pixels=per_img_max,
                    upscale=False,
                )
                cached_ref_pairs.append((pv_r.to(device=device, dtype=dtype), ghw_r.to(device=device)))
            ref_prep_cache[ref_key] = cached_ref_pairs
            ref_prep_cache.move_to_end(ref_key)
            while len(ref_prep_cache) > int(ref_prep_cache_maxsize):
                ref_prep_cache.popitem(last=False)
        for pv_r, ghw_r in cached_ref_pairs:
            pv_list.append(pv_r)
            ghw_list.append(ghw_r)
        tail_pils = [query_pil] + ([repair_pil] if repair_pil is not None else [])
    else:
        tail_pils = all_pils

    for im in tail_pils:
        pv, ghw = load_image_native(
            im.convert("RGB"),
            m.patch_size,
            m.downsample_ratio,
            min_pixels=per_img_min,
            max_pixels=per_img_max,
            upscale=False,
        )
        pv_list.append(pv.to(device=device, dtype=dtype))
        ghw_list.append(ghw.to(device=device))
    pixel_values = torch.cat(pv_list, dim=0)
    grid_hw = torch.cat(ghw_list, dim=0)

    template = get_conv_template(m.template)
    template.system_message = system_message
    template.append_message(template.roles[0], prompt_text)
    template.append_message(template.roles[1], None)
    prompt_str = template.get_prompt()
    if verdict_prefix:
        prompt_str = prompt_str + str(verdict_prefix)

    for i in range(int(grid_hw.shape[0])):
        n_tok = int(grid_hw[i, 0] * grid_hw[i, 1] * (m.downsample_ratio ** 2))
        img_toks = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * n_tok + IMG_END_TOKEN
        prompt_str = prompt_str.replace("<image>", img_toks, 1)

    input_ids = tok(prompt_str, return_tensors="pt")["input_ids"].to(device)
    indexes = m.get_thw_indexes(input_ids[0], grid_hw)
    attention_mask = {"full_attention": create_block_causal_mask(indexes[0]).to(device=device, dtype=dtype)}

    vit_embeds = m.extract_feature(pixel_values, grid_hw=grid_hw)
    embeds = m.language_model.get_input_embeddings()(input_ids).detach().clone()
    B, N, C = embeds.shape
    flat_embeds = embeds.reshape(B * N, C)
    selected = input_ids.reshape(B * N) == img_ctx_id
    if int(selected.sum().item()) != vit_embeds.reshape(-1, C).shape[0]:
        raise RuntimeError(
            f"Image token mismatch in reference `_und` log-odds readout: "
            f"{int(selected.sum().item())} slots vs {vit_embeds.reshape(-1, C).shape[0]} features"
        )
    flat_embeds[selected] = vit_embeds.reshape(-1, C).to(device=device, dtype=flat_embeds.dtype)
    embeds = flat_embeds.reshape(B, N, C)

    lm_kwargs: dict[str, Any] = {
        "inputs_embeds": embeds,
        "indexes": indexes,
        "attention_mask": attention_mask,
        "use_cache": False,
        "return_dict": True,
    }
    if lm_supports_logits_to_keep(m.language_model):
        lm_kwargs["logits_to_keep"] = 1
    outputs = m.language_model(**lm_kwargs)
    last_logits = outputs.logits[0, -1, :].float()
    log_probs = F.log_softmax(last_logits, dim=-1)
    pos_idx = torch.tensor(pos_ids, device=log_probs.device, dtype=torch.long)
    neg_idx = torch.tensor(neg_ids, device=log_probs.device, dtype=torch.long)
    lp_pos = torch.logsumexp(log_probs[pos_idx], dim=0)
    lp_neg = torch.logsumexp(log_probs[neg_idx], dim=0)
    return float((lp_pos - lp_neg).item())


@torch.no_grad()
def _compute_sensenova_cgf(
    adapter: Any,
    calibrator: Any,
    q_pil: Image.Image,
    ref_pils: list[Image.Image],
    prompt_norm: str,
    t_grid_sn: tuple[float, ...],
    num_noise: int,
    target_pixels: int,
    seed_val: int,
    topk_frac: float = 0.005,
    *,
    same_weight_keep: bool = False,
    null_drop_refs: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (amp [1,H,W], disp [1,3,H,W], cal_prob [1,H,W]) via batched FP32 `compute_cgf_batched`."""
    eff_prompt = (
        DEFAULT_PROMPT_NORM_ZERO_SHOT
        if (not ref_pils and prompt_norm == DEFAULT_PROMPT_NORM)
        else prompt_norm
    )
    cgf_kwargs: dict[str, Any] = {
        "query_img": q_pil,
        "ref_imgs": ref_pils,
        "prompt_norm": eff_prompt,
        "t_grid_sn": t_grid_sn,
        "num_noise": num_noise,
        "init_mode": "interpolated",
        "target_pixels": target_pixels,
        "seed": seed_val,
        "topk_frac": topk_frac,
        "disable_adapter_for_null": (False if same_weight_keep else True),
    }
    if same_weight_keep:
        cgf_kwargs["same_weight_keep"] = True
        cgf_kwargs["null_drop_refs"] = True if null_drop_refs is None else bool(null_drop_refs)
    elif null_drop_refs is not None:
        cgf_kwargs["null_drop_refs"] = bool(null_drop_refs)

    cgf = compute_cgf_batched(adapter, **cgf_kwargs)
    amp = cgf.anomaly_map
    disp = cgf.displacement
    cal_prob = calibrator(amp).sigmoid()
    return amp, disp, cal_prob


class DINOv2NNScorer:
    primary_variant = "nn_dinov2"
    variant_names = ("nn_dinov2",)

    def __init__(
        self,
        ruler: Any,
        ruler_size: int = 518,
        eval_size: int = 256,
        topk: int = 1,
        smooth_sigma: float = 0.0,
    ) -> None:
        self.ruler = ruler
        self.ruler_size = ruler_size
        self.eval_size = eval_size
        self.topk = topk
        self.smooth_sigma = float(smooth_sigma)
        self._ref_bank_cache: OrderedDict[Any, Any] = OrderedDict()
        self._ref_bank_cache_maxsize: int = 16

    @torch.no_grad()
    def prepare_category(self, ref_pils: list[Image.Image]) -> Any:
        if not ref_pils:
            return None
        cache_key = (
            id(self.ruler),
            int(getattr(self.ruler, "_weight_revision", 0)),
            tuple(_pil_cache_identity(im) for im in ref_pils),
            int(self.ruler_size),
        )
        if self._ref_bank_cache_maxsize > 0 and cache_key in self._ref_bank_cache:
            self._ref_bank_cache.move_to_end(cache_key)
            return self._ref_bank_cache[cache_key]
        ref_t = torch.stack([_pil_to_unit_tensor(im, self.ruler_size, self.ruler.device) for im in ref_pils])
        bank = self.ruler.encode_reference_bank(ref_t)
        if self._ref_bank_cache_maxsize > 0:
            self._ref_bank_cache[cache_key] = bank
            self._ref_bank_cache.move_to_end(cache_key)
            while len(self._ref_bank_cache) > self._ref_bank_cache_maxsize:
                self._ref_bank_cache.popitem(last=False)
        return bank

    @torch.no_grad()
    def score_query(
        self,
        query_pil: Image.Image,
        ref_pils: list[Image.Image],
        cat_state: Any,
        query_idx: int,
        seed: int,
    ) -> dict[str, np.ndarray]:
        x_q = _pil_to_unit_tensor(query_pil, self.ruler_size, self.ruler.device).unsqueeze(0)
        if cat_state is not None:
            r0 = self.ruler.compare_with_bank(x_q, cat_state, topk=self.topk)
        else:
            r0 = _ruler_self_patch_compare(self.ruler, x_q)
        return {"nn_dinov2": _apply_gaussian_smooth(_upsample_2d(r0.anomaly_map, self.eval_size), self.smooth_sigma)}


class SenseNovaCGFScorer:
    primary_variant = "sensenova_cgf"
    variant_names = ("sensenova_cgf", "raw_cgf")
    dpure_variant = "raw_cgf"

    def __init__(
        self,
        adapter: Any,
        calibrator: Any,
        prompt_norm: str = DEFAULT_PROMPT_NORM,
        t_grid_sn: tuple[float, ...] = (0.25, 0.45, 0.65),
        num_noise: int = 2,
        target_pixels: int = 512 * 512,
        eval_size: int = 256,
        smooth_sigma: float = 0.0,
        *,
        same_weight_keep: bool = False,
        null_drop_refs: bool | None = None,
        zero_shot_und_fusion: bool = False,
        fewshot_und_fusion: bool = False,
        w_und_fusion: float = DEFAULT_W_UND_FUSION,
        joint_calibrator: JointLogitCalibrator | None = None,
        und_prompt: str = DEFAULT_ZERO_SHOT_UND_PROMPT,
    ) -> None:
        self.adapter = adapter
        self.calibrator = calibrator
        self.prompt_norm = prompt_norm
        self.t_grid_sn = t_grid_sn
        self.num_noise = num_noise
        self.target_pixels = target_pixels
        self.eval_size = eval_size
        self.smooth_sigma = float(smooth_sigma)
        self.same_weight_keep = bool(same_weight_keep)
        self.null_drop_refs = None if null_drop_refs is None else bool(null_drop_refs)
        self.zero_shot_und_fusion = bool(zero_shot_und_fusion)
        self.fewshot_und_fusion = bool(fewshot_und_fusion)
        self.w_und_fusion = float(w_und_fusion)
        self.joint_calibrator = joint_calibrator if joint_calibrator is not None else JointLogitCalibrator()
        self.und_prompt = und_prompt
        self.last_query_aux: dict[str, Any] = {}
        self._und_ref_prep_cache: OrderedDict[Any, list[tuple[torch.Tensor, torch.Tensor]]] = OrderedDict()

    def prepare_category(self, ref_pils: list[Image.Image]) -> Any:
        return None

    @torch.no_grad()
    def score_query(
        self,
        query_pil: Image.Image,
        ref_pils: list[Image.Image],
        cat_state: Any,
        query_idx: int,
        seed: int,
    ) -> dict[str, np.ndarray]:
        self.last_query_aux = {}
        amp, _, cal_prob = _compute_sensenova_cgf(
            self.adapter,
            self.calibrator,
            query_pil,
            ref_pils,
            self.prompt_norm,
            self.t_grid_sn,
            self.num_noise,
            self.target_pixels,
            seed_val=seed * 100000 + query_idx,
            same_weight_keep=self.same_weight_keep,
            null_drop_refs=self.null_drop_refs,
        )
        if self.zero_shot_und_fusion and not ref_pils:
            s_und = compute_und_binary_log_odds(
                self.adapter,
                query_pil,
                prompt=self.und_prompt,
            )
            self.last_query_aux["s_und"] = float(s_und)
        if self.fewshot_und_fusion:
            s_und_ref = compute_und_reference_verdict_logodds(
                self.adapter,
                query_pil,
                ref_pils,
                repair_pil=None,
                ref_prep_cache=self._und_ref_prep_cache,
            )
            self.last_query_aux["s_und_ref"] = float(s_und_ref)
        return {
            "sensenova_cgf": _apply_gaussian_smooth(_upsample_2d(cal_prob, self.eval_size), self.smooth_sigma),
            "raw_cgf": _apply_gaussian_smooth(_upsample_2d(amp, self.eval_size), self.smooth_sigma),
        }


class FixpointCoupledScorer:
    """SenseNova-U1.5 `_mot_gen` LoRA + MonotoneFieldCalibrator + Geometric Ruler + `+D` causal intervention coupling."""

    primary_variant = "fixpoint_coupled"
    variant_names = ("fixpoint_coupled", "cal_cgf", "raw_cgf", "ruler_nn", "fixpoint_global_fuse")
    dpure_variant = "raw_cgf"

    def __init__(
        self,
        adapter: Any,
        calibrator: Any,
        ruler: Any,
        prompt_norm: str = DEFAULT_PROMPT_NORM,
        t_grid_sn: tuple[float, ...] = (0.25, 0.45, 0.65),
        num_noise: int = 2,
        target_pixels: int = 512 * 512,
        ruler_size: int = 518,
        eval_size: int = 256,
        eta: float = 0.50,
        w_cal: float = 0.50,
        w_nn: float = 0.40,
        w_pos: float = 0.50,
        smooth_sigma: float = 0.0,
        *,
        same_weight_keep: bool = False,
        null_drop_refs: bool | None = None,
        zero_shot_und_fusion: bool = False,
        fewshot_und_fusion: bool = False,
        w_und_fusion: float = DEFAULT_W_UND_FUSION,
        joint_calibrator: JointLogitCalibrator | None = None,
        und_prompt: str = DEFAULT_ZERO_SHOT_UND_PROMPT,
        native_ruler: Any | None = None,
        native_ruler_size: int = 768,
        w_native: float = 0.50,
        w_cgf_native: float = 0.50,
    ) -> None:
        self.adapter = adapter
        self.calibrator = calibrator
        self.ruler = ruler
        self.prompt_norm = prompt_norm
        self.t_grid_sn = t_grid_sn
        self.num_noise = num_noise
        self.target_pixels = target_pixels
        self.ruler_size = ruler_size
        self.eval_size = eval_size
        self.eta = eta
        self.w_cal = w_cal
        self.w_nn = w_nn
        self.w_pos = w_pos
        self.smooth_sigma = float(smooth_sigma)
        self.same_weight_keep = bool(same_weight_keep)
        self.null_drop_refs = None if null_drop_refs is None else bool(null_drop_refs)
        self.zero_shot_und_fusion = bool(zero_shot_und_fusion)
        self.fewshot_und_fusion = bool(fewshot_und_fusion)
        self.w_und_fusion = float(w_und_fusion)
        self.joint_calibrator = joint_calibrator if joint_calibrator is not None else JointLogitCalibrator()
        self.und_prompt = und_prompt
        self.native_ruler = native_ruler
        self.native_ruler_size = int(native_ruler_size)
        self.w_native = float(w_native)
        self.w_cgf_native = float(w_cgf_native)
        if self.native_ruler is not None:
            self.variant_names = (
                "fixpoint_coupled",
                "cal_cgf",
                "raw_cgf",
                "native_v2_hybrid768",
                "native_v2_hybrid768_plus_cgf",
                "ruler_nn",
                "fixpoint_global_fuse",
            )
        self.last_query_aux: dict[str, Any] = {}
        self._ref_bank_cache: OrderedDict[Any, Any] = OrderedDict()
        self._ref_bank_cache_maxsize: int = 16
        self._und_ref_prep_cache: OrderedDict[Any, list[tuple[torch.Tensor, torch.Tensor]]] = OrderedDict()

    @torch.no_grad()
    def prepare_category(self, ref_pils: list[Image.Image]) -> Any:
        if not ref_pils:
            return None
        model_rev = _model_revision_key(self.adapter, getattr(self, "load_meta", None))
        cache_key = (
            model_rev,
            id(self.ruler),
            id(self.native_ruler),
            tuple(_pil_cache_identity(im) for im in ref_pils),
            int(self.ruler_size),
            int(self.native_ruler_size),
        )
        if self._ref_bank_cache_maxsize > 0 and cache_key in self._ref_bank_cache:
            self._ref_bank_cache.move_to_end(cache_key)
            return self._ref_bank_cache[cache_key]
        ref_t = torch.stack([_pil_to_unit_tensor(im, self.ruler_size, self.ruler.device) for im in ref_pils])
        main_bank = self.ruler.encode_reference_bank(ref_t)
        if self.native_ruler is None:
            out_state: Any = main_bank
        else:
            nat_dev = getattr(self.native_ruler, "device", self.ruler.device)
            ref_nat = torch.stack([_pil_to_unit_tensor(im, self.native_ruler_size, nat_dev) for im in ref_pils])
            nat_bank = self.native_ruler.encode_reference_bank(ref_nat)
            out_state = {"main": main_bank, "native": nat_bank}
        if self._ref_bank_cache_maxsize > 0:
            self._ref_bank_cache[cache_key] = out_state
            self._ref_bank_cache.move_to_end(cache_key)
            while len(self._ref_bank_cache) > self._ref_bank_cache_maxsize:
                self._ref_bank_cache.popitem(last=False)
        return out_state

    @torch.no_grad()
    def score_query(
        self,
        query_pil: Image.Image,
        ref_pils: list[Image.Image],
        cat_state: Any,
        query_idx: int,
        seed: int,
    ) -> dict[str, np.ndarray]:
        self.last_query_aux = {}
        amp, disp, cal_prob = _compute_sensenova_cgf(
            self.adapter,
            self.calibrator,
            query_pil,
            ref_pils,
            self.prompt_norm,
            self.t_grid_sn,
            self.num_noise,
            self.target_pixels,
            seed_val=seed * 100000 + query_idx,
            same_weight_keep=self.same_weight_keep,
            null_drop_refs=self.null_drop_refs,
        )
        if self.zero_shot_und_fusion and not ref_pils:
            s_und = compute_und_binary_log_odds(
                self.adapter,
                query_pil,
                prompt=self.und_prompt,
            )
            self.last_query_aux["s_und"] = float(s_und)
        if self.fewshot_und_fusion:
            s_und_ref = compute_und_reference_verdict_logodds(
                self.adapter,
                query_pil,
                ref_pils,
                repair_pil=None,
                ref_prep_cache=self._und_ref_prep_cache,
            )
            self.last_query_aux["s_und_ref"] = float(s_und_ref)
        main_state = cat_state["main"] if isinstance(cat_state, dict) else cat_state
        x_q = _pil_to_unit_tensor(query_pil, self.ruler_size, self.ruler.device).unsqueeze(0)
        if main_state is not None:
            r0 = self.ruler.compare_with_bank(x_q, main_state)
        else:
            r0 = _ruler_self_patch_compare(self.ruler, x_q)

        fixed_ref = r0.matched_ref
        e0 = (r0.query_feat - fixed_ref).pow(2).sum(dim=1)
        d_pix = 0.5 * F.interpolate(disp, size=(self.ruler_size, self.ruler_size), mode="bilinear", align_corners=False)
        q_pos = self.ruler.extract_patch_grid((x_q + self.eta * d_pix).clamp(0.0, 1.0))[-1]
        s_pos = e0 - (q_pos - fixed_ref).pow(2).sum(dim=1)

        m_raw = _apply_gaussian_smooth(_upsample_2d(amp, self.eval_size), self.smooth_sigma)
        m_cal = _apply_gaussian_smooth(_upsample_2d(cal_prob, self.eval_size), self.smooth_sigma)
        m_nn = _apply_gaussian_smooth(_upsample_2d(r0.anomaly_map, self.eval_size), self.smooth_sigma)
        m_pos = _apply_gaussian_smooth(_upsample_2d(s_pos, self.eval_size), self.smooth_sigma)

        base_fuse = self.w_cal * m_cal + self.w_nn * (m_nn / 0.5)
        out: dict[str, np.ndarray] = {
            "raw_cgf": m_raw,
            "cal_cgf": m_cal,
            "ruler_nn": m_nn,
            # Matched ablation control arm: identical (w_cal, w_nn) with w_pos = 0.0
            "fixpoint_global_fuse": base_fuse,
            "fixpoint_coupled": base_fuse + self.w_pos * np.maximum(m_pos, 0.0),
        }
        if self.native_ruler is not None:
            nat_state = cat_state["native"] if isinstance(cat_state, dict) else None
            nat_dev = getattr(self.native_ruler, "device", self.ruler.device)
            x_q_nat = _pil_to_unit_tensor(query_pil, self.native_ruler_size, nat_dev).unsqueeze(0)
            if nat_state is not None:
                rn = self.native_ruler.compare_with_bank(x_q_nat, nat_state)
            else:
                rn = _ruler_self_patch_compare(self.native_ruler, x_q_nat)
            m_nat = _apply_gaussian_smooth(_upsample_2d(rn.anomaly_map, self.eval_size), self.smooth_sigma)
            out["native_v2_hybrid768"] = m_nat
            out["native_v2_hybrid768_plus_cgf"] = (
                self.w_native * (m_nat / 0.5) + self.w_cgf_native * m_cal
            ).astype(np.float32)
        return out


# ---------------------------------------------------------------------------
# Unified Evaluation Loop (Zip-Direct, Nested K-Shot, Dual Image Score, LOCO Split)
# ---------------------------------------------------------------------------

LOCO_SUBTYPES: tuple[str, str] = ("logical_anomalies", "structural_anomalies")


def _macro_average(per_cat: dict[str, dict[str, float]]) -> dict[str, float]:
    keys = sorted({mk for m in per_cat.values() for mk in m})
    out: dict[str, float] = {}
    for k in keys:
        vals = [m[k] for m in per_cat.values() if k in m and np.isfinite(m[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def _aggregate_seed_macros(
    per_seed_macros: Sequence[dict[str, dict[str, float]]],
    variants: Sequence[str],
) -> dict[str, dict[str, dict[str, float]]]:
    seed_summary: dict[str, dict[str, dict[str, float]]] = {}
    for v in variants:
        all_keys = sorted({mk for sm in per_seed_macros for mk in sm.get(v, {})})
        seed_summary[v] = {}
        for mk in all_keys:
            vals = [
                sm[v][mk]
                for sm in per_seed_macros
                if mk in sm.get(v, {}) and np.isfinite(sm[v][mk])
            ]
            if vals:
                seed_summary[v][mk] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }
    return seed_summary


def sample_nested_references(
    train_good: Sequence[ZipSample],
    dataset: str,
    category: str,
    seed: int,
    k_shot: int,
) -> list[ZipSample]:
    """Deterministically draw strictly nested k-shot references (`1-shot ⊂ 2-shot ⊂ 4-shot`).

    Shuffles a sorted copy of `train_good` using RNG seeded ONLY by `(dataset, category, seed)`
    (independent of `k_shot`) and returns `[:k_shot]`.
    """
    if k_shot <= 0 or not train_good:
        return []
    ordered = sorted(train_good, key=lambda s: s.image_member)
    rng = random.Random(f"{dataset}-{category}-{seed}")
    rng.shuffle(ordered)
    return ordered[: min(k_shot, len(ordered))]


def compute_category_metrics_dual(
    labels: np.ndarray,
    masks: np.ndarray,
    maps: np.ndarray,
    topk_frac: float = 0.005,
) -> dict[str, float]:
    """Compute category metrics with BOTH top-q% mean (primary, matching S2) and max image scoring."""
    topk_scores = np.asarray(topk_image_score(maps, frac=topk_frac), dtype=np.float32)
    max_scores = maps.reshape(len(maps), -1).max(axis=1).astype(np.float32)
    out = category_metrics(labels, masks, maps, image_scores=topk_scores)
    max_m = image_metrics(labels, max_scores)
    out["image_auroc_max"] = max_m["image_auroc"]
    out["image_ap_max"] = max_m["image_ap"]
    out["image_f1max_max"] = max_m["image_f1max"]
    return out


ZERO_SHOT_FUSION_ARMS: tuple[str, str, str] = (
    "d_pure_only",
    "_und_only",
    "joint_d_pure_plus_und",
)

FEWSHOT_UND_FUSION_ARMS: tuple[str, str, str] = (
    "und_ref_only",
    "native_v3_pure_joint",
    "fixpoint_v3_joint",
)


def _compute_fewshot_und_fusion_arms(
    labels: np.ndarray,
    masks_arr: np.ndarray,
    native_maps: np.ndarray,
    fixpoint_maps: np.ndarray,
    s_und_ref_scores: np.ndarray,
    *,
    w_und_fusion: float = DEFAULT_W_UND_FUSION,
    topk_frac: float = 0.005,
) -> tuple[dict[str, dict[str, float]], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the 3 unified v3 reference-conditioned `_und` fusion arms with ONE fixed universal weight.

    - `und_ref_only`: pure single-model 8B VLM `_und` reference-conditioned log-odds scalar (image metrics only).
    - `native_v3_pure_joint`: pure single-model `NativeRuler + CGF + w_und * sigmoid(s_und_ref)` (ZERO external encoder!).
    - `fixpoint_v3_joint`: `+ DINOv2-L + CGF + w_und * sigmoid(s_und_ref)`.
    Pixel localization metrics remain 100% pure on untouched visual maps.
    """
    s_arr = np.asarray(s_und_ref_scores, dtype=np.float64)
    p_und = np.asarray(_stable_sigmoid_np(s_arr), dtype=np.float64)
    v_native = np.asarray(topk_image_score(native_maps, frac=topk_frac), dtype=np.float64)
    v_fp = np.asarray(topk_image_score(fixpoint_maps, frac=topk_frac), dtype=np.float64)

    native_joint = v_native + float(w_und_fusion) * p_und
    fp_joint = v_fp + float(w_und_fusion) * p_und

    arm_und = image_metrics(labels, s_arr.astype(np.float32))
    arm_native = category_metrics(labels, masks_arr, native_maps, image_scores=native_joint.astype(np.float32))
    arm_fp = category_metrics(labels, masks_arr, fixpoint_maps, image_scores=fp_joint.astype(np.float32))
    arms = {
        "und_ref_only": arm_und,
        "native_v3_pure_joint": arm_native,
        "fixpoint_v3_joint": arm_fp,
    }
    return arms, p_und, native_joint, fp_joint


def _compute_zero_shot_fusion_arms(
    labels: np.ndarray,
    masks_arr: np.ndarray,
    dpure_maps: np.ndarray,
    s_und_scores: np.ndarray,
    calibrator: JointLogitCalibrator,
    topk_frac: float = 0.005,
) -> tuple[dict[str, dict[str, float]], np.ndarray, np.ndarray]:
    """Evaluate the 3 strictly-separated zero-shot arms without polluting pixel localization maps.

    - `d_pure_only`: pure `d_pure` pixel maps + `topk_image_score(d_pure)` scalar `v`.
    - `_und_only`: pure `_und` first-token log-odds scalar `s` (image-level metrics only).
    - `joint_d_pure_plus_und`: 3-param logistic image score `sigma(b + w_v * v + w_s * s)`, while
      pixel-level localization metrics (`pixel_auroc`, `pixel_ap`, `pixel_f1max`, `pro30`) remain
      100% pure `d_pure` pixel maps (never mixed with the global image scalar `s`!).
    """
    v_scores = np.asarray(topk_image_score(dpure_maps, frac=topk_frac), dtype=np.float64)
    s_arr = np.asarray(s_und_scores, dtype=np.float64)
    joint_scores = np.asarray(calibrator.predict_prob(v_scores, s_arr), dtype=np.float64)

    arm_dpure = compute_category_metrics_dual(labels, masks_arr, dpure_maps, topk_frac=topk_frac)
    arm_und = image_metrics(labels, s_arr.astype(np.float32))
    # Pixel localization strictly evaluated on untouched `dpure_maps`!
    arm_joint = category_metrics(labels, masks_arr, dpure_maps, image_scores=joint_scores.astype(np.float32))
    arms = {
        "d_pure_only": arm_dpure,
        "_und_only": arm_und,
        "joint_d_pure_plus_und": arm_joint,
    }
    return arms, v_scores, joint_scores


def evaluate_zip_dataset(
    samples: list[ZipSample],
    scorer: AnomalyScorer,
    k_shot: int,
    seeds: Sequence[int] = (0,),
    eval_size: int = 256,
    max_test_per_cat: int | None = None,
    store: ZipImageStore | None = None,
    topk_frac: float = 0.005,
    allow_missing_masks: bool = False,
    collect_arrays_out: dict[tuple[str, str], dict[str, Any]] | None = None,
    force_loco_split: bool = False,
    skip_width_buckets: bool = False,
) -> dict:
    """Evaluate a zip-direct dataset across categories and seeds with width-bucketed reporting."""
    by_cat: dict[str, list[ZipSample]] = defaultdict(list)
    for s in samples:
        by_cat[s.category].append(s)

    variants = scorer.variant_names
    dpure_variant = getattr(scorer, "dpure_variant", "raw_cgf" if "raw_cgf" in variants else scorer.primary_variant)
    joint_cal = getattr(scorer, "joint_calibrator", None)
    if not isinstance(joint_cal, JointLogitCalibrator):
        joint_cal = JointLogitCalibrator()
    per_seed_out: dict[str, dict] = {}
    own_store = store is None
    active_store = store if store is not None else ZipImageStore()

    has_loco_subtypes = force_loco_split or any(
        s.split == "test" and s.defect in LOCO_SUBTYPES for s in samples
    )
    any_zero_shot_fusion = False
    any_fewshot_und_fusion = False
    w_und_fusion = float(getattr(scorer, "w_und_fusion", DEFAULT_W_UND_FUSION))
    native_base_variant_used: str | None = None
    fixpoint_base_variant_used: str | None = None

    try:
        for seed in seeds:
            per_cat: dict[str, dict[str, dict[str, float]]] = {v: {} for v in variants}
            loco_per_cat: dict[str, dict[str, dict[str, dict[str, float]]]] = {
                sub: {v: {} for v in variants} for sub in LOCO_SUBTYPES
            }
            fusion_per_cat: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in ZERO_SHOT_FUSION_ARMS}
            per_image_records_by_cat: dict[str, list[dict[str, Any]]] = {}
            fs_fusion_per_cat: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in FEWSHOT_UND_FUSION_ARMS}
            fs_loco_per_cat: dict[str, dict[str, dict[str, dict[str, float]]]] = {
                sub: {arm: {} for arm in FEWSHOT_UND_FUSION_ARMS} for sub in LOCO_SUBTYPES
            }
            fs_per_image_by_cat: dict[str, list[dict[str, Any]]] = {}
            all_masks: list[np.ndarray] = []
            all_widths: list[float] = []
            all_maps: dict[str, list[np.ndarray]] = {v: [] for v in variants}
            cat_counts: dict[str, dict[str, Any]] = {}
            missing_masks: list[dict[str, str]] = []

            for cat, items in sorted(by_cat.items()):
                train_good = [s for s in items if s.split == "train" and s.label == 0]
                test_all = [s for s in items if s.split == "test"]
                if not test_all:
                    continue

                if k_shot > 0:
                    if not train_good:
                        continue
                    ref_samples = sample_nested_references(
                        train_good, dataset=items[0].dataset, category=cat, seed=seed, k_shot=k_shot
                    )
                    eff_k = len(ref_samples)
                    ref_pils = [
                        active_store.read_pil(s.zip_path, s.image_member, "RGB", cache=True)
                        for s in ref_samples
                    ]
                else:
                    ref_samples = []
                    eff_k = 0
                    ref_pils = []

                test_sel = test_all
                if max_test_per_cat is not None and len(test_sel) > max_test_per_cat:
                    rng_test = random.Random(f"{items[0].dataset}-{cat}-test-{seed}")
                    pos = [s for s in test_sel if s.label == 1]
                    neg = [s for s in test_sel if s.label == 0]
                    half = max_test_per_cat // 2
                    n_pos = min(len(pos), half)
                    n_neg = min(len(neg), max_test_per_cat - n_pos)
                    test_sel = rng_test.sample(pos, n_pos) + rng_test.sample(neg, n_neg)

                cat_t0 = time.perf_counter()
                cat_state = scorer.prepare_category(ref_pils)
                cat_maps: dict[str, list[np.ndarray]] = {v: [] for v in variants}
                cat_s_und: list[float] = []
                cat_s_und_ref: list[float] = []
                masks_list: list[np.ndarray] = []
                widths_list: list[float] = []

                for idx, s in enumerate(test_sel):
                    if s.label == 1 and not s.mask_members:
                        rec = {
                            "category": s.category,
                            "image_member": s.image_member,
                            "defect": s.defect,
                        }
                        missing_masks.append(rec)
                        if not allow_missing_masks:
                            raise FileNotFoundError(
                                f"Missing ground-truth mask for anomalous sample {s.zip_path}::{s.image_member} "
                                f"(category={s.category}, defect={s.defect}). "
                                "Refusing to silently zero-fill; pass --allow-missing-masks to record and continue."
                            )
                    q_pil = active_store.read_pil(s.zip_path, s.image_member, "RGB")
                    scored = scorer.score_query(q_pil, ref_pils, cat_state, query_idx=idx, seed=seed)
                    for v in variants:
                        cat_maps[v].append(scored[v].astype(np.float32))
                    aux = getattr(scorer, "last_query_aux", None)
                    if isinstance(aux, dict):
                        if "s_und" in aux and aux["s_und"] is not None:
                            cat_s_und.append(float(aux["s_und"]))
                        if "s_und_ref" in aux and aux["s_und_ref"] is not None:
                            cat_s_und_ref.append(float(aux["s_und_ref"]))
                    m_eval, w_px = active_store.read_mask_and_width(s.zip_path, s.mask_members, eval_size)
                    masks_list.append(m_eval)
                    widths_list.append(w_px)

                cat_infer_dt = time.perf_counter() - cat_t0
                print(
                    f"[eval_heldout] {items[0].dataset} k={k_shot} seed={seed} cat={cat} "
                    f"infer={len(test_sel)} imgs in {cat_infer_dt:.1f}s ({cat_infer_dt / max(1, len(test_sel)):.2f}s/img)",
                    flush=True,
                )

                labels = np.array([s.label for s in test_sel], dtype=np.uint8)
                defects = [s.defect for s in test_sel]
                masks_arr = np.stack(masks_list, axis=0)
                all_masks.append(masks_arr)
                all_widths.extend(widths_list)
                cat_counts[cat] = {
                    "effective_k_shot": eff_k,
                    "ref_members": [r.image_member for r in ref_samples],
                    "num_test": len(test_sel),
                    "num_anomalous": int(labels.sum()),
                    "num_normal": int((labels == 0).sum()),
                }
                cat_variant_arrays: dict[str, np.ndarray] = {}
                for v in variants:
                    arr = np.stack(cat_maps[v], axis=0)
                    cat_variant_arrays[v] = arr
                    per_cat[v][cat] = compute_category_metrics_dual(labels, masks_arr, arr, topk_frac=topk_frac)
                    all_maps[v].append(arr)

                    if has_loco_subtypes:
                        for sub in LOCO_SUBTYPES:
                            sub_idx = np.array(
                                [i for i, (lb, df) in enumerate(zip(labels.tolist(), defects)) if lb == 0 or df == sub],
                                dtype=np.int64,
                            )
                            if sub_idx.size > 0 and (labels[sub_idx] == 1).any():
                                loco_per_cat[sub][v][cat] = compute_category_metrics_dual(
                                    labels[sub_idx],
                                    masks_arr[sub_idx],
                                    arr[sub_idx],
                                    topk_frac=topk_frac,
                                )

                if k_shot == 0 and len(cat_s_und) == len(test_sel):
                    any_zero_shot_fusion = True
                    dpure_arr = cat_variant_arrays[dpure_variant]
                    s_und_arr = np.asarray(cat_s_und, dtype=np.float64)
                    arms_cat, v_scores, joint_scores = _compute_zero_shot_fusion_arms(
                        labels,
                        masks_arr,
                        dpure_arr,
                        s_und_arr,
                        joint_cal,
                        topk_frac=topk_frac,
                    )
                    for arm in ZERO_SHOT_FUSION_ARMS:
                        fusion_per_cat[arm][cat] = arms_cat[arm]
                    per_image_records_by_cat[cat] = [
                        {
                            "image_member": s.image_member,
                            "label": int(s.label),
                            "defect": s.defect,
                            "v_dpure": float(v_scores[i]),
                            "s_und": float(s_und_arr[i]),
                            "joint_prob": float(joint_scores[i]),
                        }
                        for i, s in enumerate(test_sel)
                    ]

                if len(cat_s_und_ref) == len(test_sel):
                    any_fewshot_und_fusion = True
                    if "native_v2_hybrid768_plus_cgf" in cat_variant_arrays:
                        native_var = "native_v2_hybrid768_plus_cgf"
                    elif getattr(scorer, "ruler_kind", None) == "sensenova_native" and "fixpoint_coupled" in cat_variant_arrays:
                        native_var = "fixpoint_coupled"
                    elif "cal_cgf" in cat_variant_arrays:
                        native_var = "cal_cgf"
                    elif "sensenova_cgf" in cat_variant_arrays:
                        native_var = "sensenova_cgf"
                    else:
                        native_var = scorer.primary_variant
                    fp_var = "fixpoint_coupled" if "fixpoint_coupled" in cat_variant_arrays else scorer.primary_variant
                    native_base_variant_used = native_var
                    fixpoint_base_variant_used = fp_var

                    native_arr = cat_variant_arrays[native_var]
                    fp_arr = cat_variant_arrays[fp_var]
                    s_ref_arr = np.asarray(cat_s_und_ref, dtype=np.float64)
                    fs_arms_cat, p_und_arr, nat_joint_arr, fp_joint_arr = _compute_fewshot_und_fusion_arms(
                        labels,
                        masks_arr,
                        native_arr,
                        fp_arr,
                        s_ref_arr,
                        w_und_fusion=w_und_fusion,
                        topk_frac=topk_frac,
                    )
                    for arm in FEWSHOT_UND_FUSION_ARMS:
                        fs_fusion_per_cat[arm][cat] = fs_arms_cat[arm]
                    if has_loco_subtypes:
                        for sub in LOCO_SUBTYPES:
                            sub_idx = np.array(
                                [i for i, (lb, df) in enumerate(zip(labels.tolist(), defects)) if lb == 0 or df == sub],
                                dtype=np.int64,
                            )
                            if sub_idx.size > 0 and (labels[sub_idx] == 1).any():
                                sub_arms, _, _, _ = _compute_fewshot_und_fusion_arms(
                                    labels[sub_idx],
                                    masks_arr[sub_idx],
                                    native_arr[sub_idx],
                                    fp_arr[sub_idx],
                                    s_ref_arr[sub_idx],
                                    w_und_fusion=w_und_fusion,
                                    topk_frac=topk_frac,
                                )
                                for arm in FEWSHOT_UND_FUSION_ARMS:
                                    fs_loco_per_cat[sub][arm][cat] = sub_arms[arm]
                    cat_variant_img_scores = {
                        v: np.asarray(topk_image_score(arr, frac=topk_frac), dtype=np.float64)
                        for v, arr in cat_variant_arrays.items()
                    }
                    fs_per_image_by_cat[cat] = [
                        {
                            "image_member": s.image_member,
                            "label": int(s.label),
                            "defect": s.defect,
                            "s_und_ref": float(s_ref_arr[i]),
                            "p_und_ref": float(p_und_arr[i]),
                            "native_v3_pure_joint_score": float(nat_joint_arr[i]),
                            "fixpoint_v3_joint_score": float(fp_joint_arr[i]),
                            "variant_scores": {
                                v: float(sc_arr[i]) for v, sc_arr in cat_variant_img_scores.items()
                            },
                        }
                        for i, s in enumerate(test_sel)
                    ]

                if collect_arrays_out is not None:
                    collect_arrays_out[(str(seed), cat)] = {
                        "masks": masks_arr.astype(np.uint8),
                        "widths": np.asarray(widths_list, dtype=np.float64),
                        "maps": cat_variant_arrays,
                    }

            macro_summary: dict[str, dict[str, float]] = {}
            width_buckets: dict[str, dict[str, dict[str, float]]] = {}
            if all_masks:
                masks_cat = np.concatenate(all_masks, axis=0) if not skip_width_buckets else None
                for v in variants:
                    macro_summary[v] = _macro_average(per_cat[v])
                    if not skip_width_buckets and masks_cat is not None:
                        width_buckets[v] = evaluate_by_defect_width(
                            masks_cat, np.concatenate(all_maps[v], axis=0), all_widths
                        )

            seed_entry: dict[str, Any] = {
                "category_counts": cat_counts,
                "missing_masks_count": len(missing_masks),
                "missing_masks": missing_masks,
                "macro_summary": macro_summary,
                "width_buckets": width_buckets,
                "per_category": per_cat,
            }
            if per_image_records_by_cat:
                seed_entry["zero_shot_fusion_arms"] = {
                    "calibrator": joint_cal.to_dict(),
                    "dpure_variant": dpure_variant,
                    "macro_summary": {
                        arm: _macro_average(fusion_per_cat[arm]) for arm in ZERO_SHOT_FUSION_ARMS
                    },
                    "per_category": fusion_per_cat,
                    "per_image_scores": per_image_records_by_cat,
                }
            if fs_per_image_by_cat:
                fs_entry: dict[str, Any] = {
                    "w_und_fusion": float(w_und_fusion),
                    "native_base_variant": native_base_variant_used,
                    "fixpoint_base_variant": fixpoint_base_variant_used,
                    "macro_summary": {
                        arm: _macro_average(fs_fusion_per_cat[arm]) for arm in FEWSHOT_UND_FUSION_ARMS
                    },
                    "per_category": fs_fusion_per_cat,
                    "per_image_scores": fs_per_image_by_cat,
                }
                if has_loco_subtypes:
                    fs_entry["loco_split"] = {
                        sub: {
                            "macro_summary": {
                                arm: _macro_average(fs_loco_per_cat[sub][arm]) for arm in FEWSHOT_UND_FUSION_ARMS
                            },
                            "per_category": fs_loco_per_cat[sub],
                        }
                        for sub in LOCO_SUBTYPES
                    }
                seed_entry["fewshot_und_fusion_arms"] = fs_entry
            if has_loco_subtypes:
                seed_entry["loco_split"] = {
                    sub: {
                        "macro_summary": {v: _macro_average(loco_per_cat[sub][v]) for v in variants},
                        "per_category": loco_per_cat[sub],
                    }
                    for sub in LOCO_SUBTYPES
                }
            per_seed_out[str(seed)] = seed_entry
    finally:
        if own_store:
            active_store.close()

    seed_summary = _aggregate_seed_macros(
        [s_res["macro_summary"] for s_res in per_seed_out.values()],
        variants,
    )

    out: dict[str, Any] = {
        "k_shot": k_shot,
        "seeds": list(seeds),
        "primary_variant": scorer.primary_variant,
        "variant_names": list(variants),
        "image_score_primary": f"topk_{topk_frac}",
        "image_score_secondary": "max",
        "macro_summary": seed_summary,
        "per_seed": per_seed_out,
    }
    if any_zero_shot_fusion:
        out["zero_shot_fusion_summary"] = {
            "calibrator": joint_cal.to_dict(),
            "dpure_variant": dpure_variant,
            "arms": _aggregate_seed_macros(
                [
                    s_res["zero_shot_fusion_arms"]["macro_summary"]
                    for s_res in per_seed_out.values()
                    if "zero_shot_fusion_arms" in s_res
                ],
                ZERO_SHOT_FUSION_ARMS,
            ),
        }
    if any_fewshot_und_fusion:
        fs_summary: dict[str, Any] = {
            "w_und_fusion": float(w_und_fusion),
            "native_base_variant": native_base_variant_used,
            "fixpoint_base_variant": fixpoint_base_variant_used,
            "arms": _aggregate_seed_macros(
                [
                    s_res["fewshot_und_fusion_arms"]["macro_summary"]
                    for s_res in per_seed_out.values()
                    if "fewshot_und_fusion_arms" in s_res
                ],
                FEWSHOT_UND_FUSION_ARMS,
            ),
        }
        if has_loco_subtypes:
            fs_summary["loco_split_summary"] = {
                sub: _aggregate_seed_macros(
                    [
                        s_res["fewshot_und_fusion_arms"]["loco_split"][sub]["macro_summary"]
                        for s_res in per_seed_out.values()
                        if "fewshot_und_fusion_arms" in s_res and "loco_split" in s_res["fewshot_und_fusion_arms"]
                    ],
                    FEWSHOT_UND_FUSION_ARMS,
                )
                for sub in LOCO_SUBTYPES
            }
        out["fewshot_und_fusion_summary"] = fs_summary
    if has_loco_subtypes:
        out["loco_split_summary"] = {
            sub: _aggregate_seed_macros(
                [s_res["loco_split"][sub]["macro_summary"] for s_res in per_seed_out.values()],
                variants,
            )
            for sub in LOCO_SUBTYPES
        }
    return out


# ---------------------------------------------------------------------------
# Multi-Node / Multi-GPU Lossless `(dataset, category)` Sharding + Exact Merge
# ---------------------------------------------------------------------------

def assign_dataset_category_shard(
    dataset_categories: Sequence[tuple[str, str]],
    shard_idx: int,
    num_shards: int,
) -> list[tuple[str, str]]:
    """Deterministically partition `(dataset, category)` pairs round-robin across `num_shards`."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"shard_idx must be in [0, {num_shards}), got {shard_idx}")
    ordered = sorted(set(dataset_categories))
    return [pair for i, pair in enumerate(ordered) if (i % num_shards) == shard_idx]


def expand_shard_paths(specs: Sequence[str | Path]) -> list[Path]:
    """Expand glob patterns or explicit paths into a deduplicated sorted list of existing Paths."""
    found: list[Path] = []
    seen: set[str] = set()
    for raw in specs:
        s = str(raw)
        matches = sorted(glob.glob(s, recursive=True))
        if not matches and Path(s).exists():
            matches = [s]
        for m in matches:
            p = Path(m)
            key = str(p.resolve())
            if key not in seen and p.is_file():
                seen.add(key)
                found.append(p)
    return found


def _compute_suite_macro(
    results_by_dataset: dict[str, dict[str, dict[str, Any]]],
    k_shots: Sequence[int],
    primary_variant: str,
) -> dict[str, dict[str, float]]:
    suite_macro: dict[str, dict[str, float]] = {}
    for k in k_shots:
        k_key = f"{k}shot"
        metric_names = sorted(
            {
                mk
                for ds_res in results_by_dataset.values()
                if k_key in ds_res
                for mk in ds_res[k_key]["macro_summary"].get(primary_variant, {})
            }
        )
        suite_macro[k_key] = {}
        for mk in metric_names:
            vals = [
                ds_res[k_key]["macro_summary"][primary_variant][mk]["mean"]
                for ds_res in results_by_dataset.values()
                if k_key in ds_res
                and mk in ds_res[k_key]["macro_summary"].get(primary_variant, {})
                and np.isfinite(ds_res[k_key]["macro_summary"][primary_variant][mk]["mean"])
            ]
            if vals:
                suite_macro[k_key][mk] = float(np.mean(vals))
    return suite_macro


def _save_shard_arrays_npz(
    arrays_store: dict[tuple[str, str, str, str], dict[str, Any]],
    npz_path: Path,
) -> None:
    payload: dict[str, np.ndarray] = {}
    for (ds, k_key, seed_str, cat), data in sorted(arrays_store.items()):
        prefix = f"{ds}__{k_key}__{seed_str}__{cat}"
        payload[f"{prefix}__masks"] = np.asarray(data["masks"], dtype=np.uint8)
        payload[f"{prefix}__widths"] = np.asarray(data["widths"], dtype=np.float64)
        for v, arr in sorted(data["maps"].items()):
            payload[f"{prefix}__map__{v}"] = np.asarray(arr, dtype=np.float32)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = npz_path.with_name(npz_path.stem + ".tmp.npz")
    np.savez_compressed(tmp_npz, **payload)
    os.replace(tmp_npz, npz_path)


def run_heldout_suite(
    zip_paths: dict[str, Path],
    scorer: AnomalyScorer,
    mode: str,
    k_shots: Sequence[int],
    seeds: Sequence[int],
    eval_size: int = 256,
    categories: Sequence[str] | None = None,
    max_test_per_cat: int | None = None,
    topk_frac: float = 0.005,
    allow_missing_masks: bool = False,
    shard_idx: int = 0,
    num_shards: int = 1,
    out_path: Path | None = None,
    config_extra: dict[str, Any] | None = None,
    skip_width_buckets: bool = False,
) -> dict[str, Any]:
    """Run (optionally sharded) held-out benchmark suite and save JSON + shard `.arrays.npz`."""
    t0 = time.time()
    all_samples: dict[str, list[ZipSample]] = {}
    all_dc_pairs: list[tuple[str, str]] = []
    ds_has_loco: dict[str, bool] = {}

    for ds, zp in zip_paths.items():
        samples = load_heldout_zip(zp, dataset_name=ds, categories=categories)
        all_samples[ds] = samples
        ds_has_loco[ds] = any(s.split == "test" and s.defect in LOCO_SUBTYPES for s in samples)
        for cat in sorted({s.category for s in samples}):
            all_dc_pairs.append((ds, cat))

    assigned_pairs = assign_dataset_category_shard(all_dc_pairs, shard_idx=shard_idx, num_shards=num_shards)
    assigned_by_ds: dict[str, set[str]] = defaultdict(set)
    for ds, cat in assigned_pairs:
        assigned_by_ds[ds].add(cat)

    collect_for_shard = (num_shards > 1) and (not skip_width_buckets)
    shard_arrays_store: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    results_by_dataset: dict[str, dict[str, dict[str, Any]]] = {}

    with ZipImageStore() as store:
        for ds in zip_paths:
            owned_cats = assigned_by_ds.get(ds, set())
            ds_samples = [s for s in all_samples[ds] if s.category in owned_cats]
            results_by_dataset[ds] = {}
            for k in k_shots:
                k_key = f"{k}shot"
                local_arrays: dict[tuple[str, str], dict[str, Any]] | None = {} if collect_for_shard else None
                res = evaluate_zip_dataset(
                    samples=ds_samples,
                    scorer=scorer,
                    k_shot=k,
                    seeds=seeds,
                    eval_size=eval_size,
                    max_test_per_cat=max_test_per_cat,
                    store=store,
                    topk_frac=topk_frac,
                    allow_missing_masks=allow_missing_masks,
                    collect_arrays_out=local_arrays,
                    force_loco_split=ds_has_loco[ds],
                    skip_width_buckets=skip_width_buckets,
                )
                results_by_dataset[ds][k_key] = res
                if local_arrays is not None:
                    for (seed_str, cat), data in local_arrays.items():
                        shard_arrays_store[(ds, k_key, seed_str, cat)] = data

    prim = scorer.primary_variant
    suite_macro = _compute_suite_macro(results_by_dataset, k_shots, prim)

    shard_arrays_path: str | None = None
    if collect_for_shard and out_path is not None:
        npz_path = out_path.with_suffix(".arrays.npz")
        _save_shard_arrays_npz(shard_arrays_store, npz_path)
        shard_arrays_path = str(npz_path)

    cfg = dict(config_extra or {})
    cfg.update({
        "eval_size": eval_size,
        "topk_frac": topk_frac,
        "allow_missing_masks": bool(allow_missing_masks),
        "shard_idx": int(shard_idx),
        "num_shards": int(num_shards),
    })

    report: dict[str, Any] = {
        "suite_version": "1.2",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.time() - t0, 1),
        "mode": mode,
        "primary_variant": prim,
        "variant_names": list(scorer.variant_names),
        "image_score_primary": f"topk_{topk_frac}",
        "image_score_secondary": "max",
        "datasets": list(zip_paths.keys()),
        "k_shots": list(k_shots),
        "seeds": list(seeds),
        "shard": {
            "shard_idx": int(shard_idx),
            "num_shards": int(num_shards),
            "assigned_pairs": [[ds, cat] for ds, cat in assigned_pairs],
            "shard_arrays_path": shard_arrays_path,
        },
        "config": cfg,
        "suite_macro_summary": suite_macro,
        "results": results_by_dataset,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        os.replace(tmp_path, out_path)
    return report


def merge_heldout_shards(
    shard_specs: Sequence[str | Path],
    out_path: Path | None = None,
    allow_partial_merge: bool = False,
) -> dict[str, Any]:
    """Losslessly merge sharded `eval_heldout_suite.py` JSON outputs (+ `.arrays.npz` sidecars).

    Produces `macro_summary`, `per_category`, `loco_split_summary`, `width_buckets`, and
    `suite_macro_summary` strictly identical to an unsharded single-GPU full run.
    """
    paths = expand_shard_paths(shard_specs)
    if not paths:
        raise FileNotFoundError(f"No shard JSON files matched: {list(shard_specs)}")

    shards: list[tuple[Path, dict[str, Any]]] = []
    for p in paths:
        shards.append((p, json.loads(p.read_text(encoding="utf-8"))))

    ref_path, ref = shards[0]
    mode = ref["mode"]
    prim = ref["primary_variant"]
    variants = list(ref.get("variant_names") or [prim])
    k_shots = list(ref["k_shots"])
    seeds = list(ref["seeds"])
    datasets = list(ref["datasets"])
    num_shards_expected = int((ref.get("shard") or {}).get("num_shards", len(shards)))

    seen_shard_idxs: set[int] = set()
    loaded_npzs: list[tuple[Path, Any]] = []

    try:
        for p, sh in shards:
            if sh["mode"] != mode or sh["primary_variant"] != prim:
                raise ValueError(f"Incompatible shard mode/variant in {p} vs {ref_path}")
            if list(sh["k_shots"]) != k_shots or list(sh["seeds"]) != seeds:
                raise ValueError(f"Incompatible k_shots/seeds in {p} vs {ref_path}")
            sh_meta = sh.get("shard") or {}
            s_idx = int(sh_meta.get("shard_idx", len(seen_shard_idxs)))
            n_sh = int(sh_meta.get("num_shards", num_shards_expected))
            if n_sh != num_shards_expected:
                raise ValueError(f"Mismatched num_shards ({n_sh} vs {num_shards_expected}) in {p}")
            if s_idx in seen_shard_idxs:
                raise ValueError(f"Duplicate shard_idx={s_idx} encountered in {p}")
            seen_shard_idxs.add(s_idx)

            npz_cand = sh_meta.get("shard_arrays_path")
            npz_p = Path(npz_cand) if npz_cand else p.with_suffix(".arrays.npz")
            if not npz_p.is_file():
                alt_p = p.with_suffix(".arrays.npz")
                if alt_p.is_file():
                    npz_p = alt_p
            if npz_p.is_file():
                loaded_npzs.append((p, np.load(npz_p)))

        if not allow_partial_merge:
            expected_set = set(range(num_shards_expected))
            missing = sorted(expected_set - seen_shard_idxs)
            if missing:
                raise ValueError(
                    f"Incomplete shard set: missing shard indices {missing} out of num_shards={num_shards_expected}. "
                    "Pass --allow-partial-merge to override."
                )

        # Build fast lookup from array key -> ndarray across all loaded shard .npz files
        arr_lookup: dict[str, np.ndarray] = {}
        for _, npz_obj in loaded_npzs:
            for k_name in npz_obj.files:
                if k_name in arr_lookup:
                    raise ValueError(f"Duplicate array entry {k_name!r} across shard .npz files")
                arr_lookup[k_name] = npz_obj[k_name]

        merged_results: dict[str, dict[str, dict[str, Any]]] = {}
        width_buckets_exact = True

        for ds in datasets:
            merged_results[ds] = {}
            for k in k_shots:
                k_key = f"{k}shot"
                # Determine variants & whether LOCO split or zero-shot fusion exists across any shard
                ds_variants = list(variants)
                has_loco = False
                has_zs_fusion = False
                zs_cal_meta: dict[str, Any] | None = None
                zs_dpure_var: str | None = None
                has_fs_fusion = False
                fs_w_und: float | None = None
                fs_native_var: str | None = None
                fs_fp_var: str | None = None
                for _, sh in shards:
                    ds_k = sh.get("results", {}).get(ds, {}).get(k_key, {})
                    if ds_k.get("variant_names"):
                        ds_variants = list(ds_k["variant_names"])
                    if "loco_split_summary" in ds_k:
                        has_loco = True
                    if "zero_shot_fusion_summary" in ds_k:
                        has_zs_fusion = True
                        zs_cal_meta = ds_k["zero_shot_fusion_summary"].get("calibrator")
                        zs_dpure_var = ds_k["zero_shot_fusion_summary"].get("dpure_variant")
                    if "fewshot_und_fusion_summary" in ds_k:
                        has_fs_fusion = True
                        fs_w_und = ds_k["fewshot_und_fusion_summary"].get("w_und_fusion")
                        fs_native_var = ds_k["fewshot_und_fusion_summary"].get("native_base_variant")
                        fs_fp_var = ds_k["fewshot_und_fusion_summary"].get("fixpoint_base_variant")

                per_seed_merged: dict[str, dict[str, Any]] = {}
                for seed in seeds:
                    seed_str = str(seed)
                    merged_per_cat: dict[str, dict[str, dict[str, float]]] = {v: {} for v in ds_variants}
                    merged_cat_counts: dict[str, dict[str, Any]] = {}
                    merged_missing: list[dict[str, str]] = []
                    merged_loco_per_cat: dict[str, dict[str, dict[str, dict[str, float]]]] = {
                        sub: {v: {} for v in ds_variants} for sub in LOCO_SUBTYPES
                    }
                    merged_fusion_per_cat: dict[str, dict[str, dict[str, float]]] = {
                        arm: {} for arm in ZERO_SHOT_FUSION_ARMS
                    }
                    merged_fusion_per_image: dict[str, list[dict[str, Any]]] = {}
                    merged_fs_per_cat: dict[str, dict[str, dict[str, float]]] = {
                        arm: {} for arm in FEWSHOT_UND_FUSION_ARMS
                    }
                    merged_fs_loco_per_cat: dict[str, dict[str, dict[str, dict[str, float]]]] = {
                        sub: {arm: {} for arm in FEWSHOT_UND_FUSION_ARMS} for sub in LOCO_SUBTYPES
                    }
                    merged_fs_per_image: dict[str, list[dict[str, Any]]] = {}

                    for p, sh in shards:
                        s_entry = sh.get("results", {}).get(ds, {}).get(k_key, {}).get("per_seed", {}).get(seed_str)
                        if not s_entry:
                            continue
                        for cat, c_info in s_entry.get("category_counts", {}).items():
                            if cat in merged_cat_counts:
                                raise ValueError(f"Duplicate category {ds}/{cat} across shards (in {p})")
                            merged_cat_counts[cat] = c_info
                        merged_missing.extend(s_entry.get("missing_masks", []))
                        for v in ds_variants:
                            for cat, metrics in s_entry.get("per_category", {}).get(v, {}).items():
                                merged_per_cat[v][cat] = metrics
                        if has_loco and "loco_split" in s_entry:
                            for sub in LOCO_SUBTYPES:
                                sub_pc = s_entry["loco_split"].get(sub, {}).get("per_category", {})
                                for v in ds_variants:
                                    for cat, metrics in sub_pc.get(v, {}).items():
                                        merged_loco_per_cat[sub][v][cat] = metrics
                        if "zero_shot_fusion_arms" in s_entry:
                            has_zs_fusion = True
                            zfa = s_entry["zero_shot_fusion_arms"]
                            if zs_cal_meta is None:
                                zs_cal_meta = zfa.get("calibrator")
                            if zs_dpure_var is None:
                                zs_dpure_var = zfa.get("dpure_variant")
                            for arm in ZERO_SHOT_FUSION_ARMS:
                                for cat, metrics in zfa.get("per_category", {}).get(arm, {}).items():
                                    merged_fusion_per_cat[arm][cat] = metrics
                            for cat, recs in zfa.get("per_image_scores", {}).items():
                                merged_fusion_per_image[cat] = recs
                        if "fewshot_und_fusion_arms" in s_entry:
                            has_fs_fusion = True
                            ffa = s_entry["fewshot_und_fusion_arms"]
                            if fs_w_und is None:
                                fs_w_und = ffa.get("w_und_fusion")
                            if fs_native_var is None:
                                fs_native_var = ffa.get("native_base_variant")
                            if fs_fp_var is None:
                                fs_fp_var = ffa.get("fixpoint_base_variant")
                            for arm in FEWSHOT_UND_FUSION_ARMS:
                                for cat, metrics in ffa.get("per_category", {}).get(arm, {}).items():
                                    merged_fs_per_cat[arm][cat] = metrics
                            for cat, recs in ffa.get("per_image_scores", {}).items():
                                merged_fs_per_image[cat] = recs
                            if has_loco and "loco_split" in ffa:
                                for sub in LOCO_SUBTYPES:
                                    sub_pc = ffa["loco_split"].get(sub, {}).get("per_category", {})
                                    for arm in FEWSHOT_UND_FUSION_ARMS:
                                        for cat, metrics in sub_pc.get(arm, {}).items():
                                            merged_fs_loco_per_cat[sub][arm][cat] = metrics

                    # Sort all category dicts deterministically to match unsharded run
                    sorted_cats = sorted(merged_cat_counts.keys())
                    merged_cat_counts = {c: merged_cat_counts[c] for c in sorted_cats}
                    for v in ds_variants:
                        merged_per_cat[v] = {c: merged_per_cat[v][c] for c in sorted(merged_per_cat[v].keys())}

                    macro_summary: dict[str, dict[str, float]] = {}
                    width_buckets: dict[str, dict[str, dict[str, float]]] = {}
                    if sorted_cats:
                        for v in ds_variants:
                            macro_summary[v] = _macro_average(merged_per_cat[v])

                        # Exact width_buckets recomputation from concatenated category arrays in sorted order
                        all_have_arrays = all(
                            f"{ds}__{k_key}__{seed_str}__{c}__masks" in arr_lookup for c in sorted_cats
                        )
                        if all_have_arrays:
                            masks_cat = np.concatenate(
                                [arr_lookup[f"{ds}__{k_key}__{seed_str}__{c}__masks"].astype(bool) for c in sorted_cats],
                                axis=0,
                            )
                            widths_cat = np.concatenate(
                                [arr_lookup[f"{ds}__{k_key}__{seed_str}__{c}__widths"] for c in sorted_cats],
                                axis=0,
                            )
                            for v in ds_variants:
                                maps_cat = np.concatenate(
                                    [arr_lookup[f"{ds}__{k_key}__{seed_str}__{c}__map__{v}"] for c in sorted_cats],
                                    axis=0,
                                )
                                width_buckets[v] = evaluate_by_defect_width(masks_cat, maps_cat, widths_cat)
                        else:
                            width_buckets_exact = False

                    seed_entry_m: dict[str, Any] = {
                        "category_counts": merged_cat_counts,
                        "missing_masks_count": len(merged_missing),
                        "missing_masks": merged_missing,
                        "macro_summary": macro_summary,
                        "width_buckets": width_buckets,
                        "per_category": merged_per_cat,
                    }
                    if merged_fusion_per_image:
                        seed_entry_m["zero_shot_fusion_arms"] = {
                            "calibrator": zs_cal_meta,
                            "dpure_variant": zs_dpure_var,
                            "macro_summary": {
                                arm: _macro_average(merged_fusion_per_cat[arm]) for arm in ZERO_SHOT_FUSION_ARMS
                            },
                            "per_category": {
                                arm: {c: merged_fusion_per_cat[arm][c] for c in sorted(merged_fusion_per_cat[arm])}
                                for arm in ZERO_SHOT_FUSION_ARMS
                            },
                            "per_image_scores": {
                                c: merged_fusion_per_image[c] for c in sorted(merged_fusion_per_image)
                            },
                        }
                    if merged_fs_per_image:
                        fs_entry_m: dict[str, Any] = {
                            "w_und_fusion": fs_w_und,
                            "native_base_variant": fs_native_var,
                            "fixpoint_base_variant": fs_fp_var,
                            "macro_summary": {
                                arm: _macro_average(merged_fs_per_cat[arm]) for arm in FEWSHOT_UND_FUSION_ARMS
                            },
                            "per_category": {
                                arm: {c: merged_fs_per_cat[arm][c] for c in sorted(merged_fs_per_cat[arm])}
                                for arm in FEWSHOT_UND_FUSION_ARMS
                            },
                            "per_image_scores": {
                                c: merged_fs_per_image[c] for c in sorted(merged_fs_per_image)
                            },
                        }
                        if has_loco:
                            fs_entry_m["loco_split"] = {
                                sub: {
                                    "macro_summary": {
                                        arm: _macro_average(merged_fs_loco_per_cat[sub][arm])
                                        for arm in FEWSHOT_UND_FUSION_ARMS
                                    },
                                    "per_category": {
                                        arm: {
                                            c: merged_fs_loco_per_cat[sub][arm][c]
                                            for c in sorted(merged_fs_loco_per_cat[sub][arm])
                                        }
                                        for arm in FEWSHOT_UND_FUSION_ARMS
                                    },
                                }
                                for sub in LOCO_SUBTYPES
                            }
                        seed_entry_m["fewshot_und_fusion_arms"] = fs_entry_m
                    if has_loco:
                        seed_entry_m["loco_split"] = {
                            sub: {
                                "macro_summary": {
                                    v: _macro_average(merged_loco_per_cat[sub][v]) for v in ds_variants
                                },
                                "per_category": {
                                    v: {c: merged_loco_per_cat[sub][v][c] for c in sorted(merged_loco_per_cat[sub][v])}
                                    for v in ds_variants
                                },
                            }
                            for sub in LOCO_SUBTYPES
                        }
                    per_seed_merged[seed_str] = seed_entry_m

                seed_summary = _aggregate_seed_macros(
                    [s_res["macro_summary"] for s_res in per_seed_merged.values()],
                    ds_variants,
                )
                ds_k_out: dict[str, Any] = {
                    "k_shot": k,
                    "seeds": list(seeds),
                    "primary_variant": prim,
                    "variant_names": ds_variants,
                    "image_score_primary": ref.get("image_score_primary", "topk_0.005"),
                    "image_score_secondary": ref.get("image_score_secondary", "max"),
                    "macro_summary": seed_summary,
                    "per_seed": per_seed_merged,
                }
                if has_zs_fusion:
                    ds_k_out["zero_shot_fusion_summary"] = {
                        "calibrator": zs_cal_meta,
                        "dpure_variant": zs_dpure_var,
                        "arms": _aggregate_seed_macros(
                            [
                                s_res["zero_shot_fusion_arms"]["macro_summary"]
                                for s_res in per_seed_merged.values()
                                if "zero_shot_fusion_arms" in s_res
                            ],
                            ZERO_SHOT_FUSION_ARMS,
                        ),
                    }
                if has_fs_fusion:
                    fs_sum_m: dict[str, Any] = {
                        "w_und_fusion": fs_w_und,
                        "native_base_variant": fs_native_var,
                        "fixpoint_base_variant": fs_fp_var,
                        "arms": _aggregate_seed_macros(
                            [
                                s_res["fewshot_und_fusion_arms"]["macro_summary"]
                                for s_res in per_seed_merged.values()
                                if "fewshot_und_fusion_arms" in s_res
                            ],
                            FEWSHOT_UND_FUSION_ARMS,
                        ),
                    }
                    if has_loco:
                        fs_sum_m["loco_split_summary"] = {
                            sub: _aggregate_seed_macros(
                                [
                                    s_res["fewshot_und_fusion_arms"]["loco_split"][sub]["macro_summary"]
                                    for s_res in per_seed_merged.values()
                                    if "fewshot_und_fusion_arms" in s_res
                                    and "loco_split" in s_res["fewshot_und_fusion_arms"]
                                ],
                                FEWSHOT_UND_FUSION_ARMS,
                            )
                            for sub in LOCO_SUBTYPES
                        }
                    ds_k_out["fewshot_und_fusion_summary"] = fs_sum_m
                if has_loco:
                    ds_k_out["loco_split_summary"] = {
                        sub: _aggregate_seed_macros(
                            [s_res["loco_split"][sub]["macro_summary"] for s_res in per_seed_merged.values()],
                            ds_variants,
                        )
                        for sub in LOCO_SUBTYPES
                    }
                merged_results[ds][k_key] = ds_k_out
    finally:
        for _, npz_obj in loaded_npzs:
            npz_obj.close()

    suite_macro = _compute_suite_macro(merged_results, k_shots, prim)
    merged_report: dict[str, Any] = {
        "suite_version": "1.2",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(sum(float(sh.get("elapsed_s", 0.0)) for _, sh in shards), 1),
        "mode": mode,
        "primary_variant": prim,
        "variant_names": variants,
        "image_score_primary": ref.get("image_score_primary", "topk_0.005"),
        "image_score_secondary": ref.get("image_score_secondary", "max"),
        "datasets": datasets,
        "k_shots": k_shots,
        "seeds": seeds,
        "merged_from": {
            "num_shards": num_shards_expected,
            "merged_shard_indices": sorted(seen_shard_idxs),
            "shard_files": [str(p) for p in paths],
            "width_buckets_exact": width_buckets_exact,
        },
        "config": dict(ref.get("config") or {}),
        "suite_macro_summary": suite_macro,
        "results": merged_results,
    }
    merged_report["config"]["shard_idx"] = 0
    merged_report["config"]["num_shards"] = 1

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(merged_report, indent=2, ensure_ascii=False))
        os.replace(tmp_path, out_path)
    return merged_report


def _build_ruler(
    ruler_kind: str,
    ruler_path: Path | None,
    *,
    adapter: Any | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    native_feature_source: str = "lm_layers",
    native_pos_gamma: float = 0.0,
) -> Any:
    """Build geometric ruler (`dinov2`, `radio`, or zero-extra-weight `sensenova_native`)."""
    from iadu.fixpoint.radio_comparator import FrozenGeometricRuler, SenseNovaNativeRuler

    kind = ruler_kind.lower()
    if kind == "sensenova_native":
        if adapter is None:
            raise SystemExit("SenseNova adapter (`--model-dir` & `--sensenova-repo`) is required for `--ruler-kind sensenova_native`.")
        return SenseNovaNativeRuler(
            adapter,
            feature_source=native_feature_source,
            pos_gamma=native_pos_gamma,
            device=device,
            dtype=dtype,
        )
    if ruler_path is None:
        raise SystemExit(f"`--ruler-path` (or `--dinov2-path`) is required for `--ruler-kind {kind}`.")
    return FrozenGeometricRuler(kind, ruler_path, device=device, dtype=dtype)


def _resolve_effective_same_weight_keep(
    same_weight_keep_arg: bool | None,
    *,
    load_meta: Mapping[str, Any] | None = None,
    merge_peft: bool = False,
) -> bool:
    """Resolve `same_weight_keep`: explicit CLI flag wins, otherwise auto-enable for Pure K=1 / merged PEFT."""
    if same_weight_keep_arg is not None:
        return bool(same_weight_keep_arg)
    if merge_peft:
        return True
    if load_meta is not None and bool(load_meta.get("recommended_same_weight_keep", False)):
        return True
    return False


def _build_scorer(args: argparse.Namespace, device: str) -> AnomalyScorer:
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    t_grid = tuple(float(x) for x in args.t_grid_sn)
    ruler_kind = getattr(args, "ruler_kind", "dinov2")
    ruler_path = getattr(args, "ruler_path", None) or getattr(args, "dinov2_path", None)
    smooth_sigma = float(getattr(args, "smooth_sigma", 0.0))
    peft_adapter = getattr(args, "peft_adapter", None)
    merge_peft = bool(getattr(args, "merge_peft", False))
    same_weight_keep_arg = getattr(args, "same_weight_keep", None)
    matched_ref_keep = bool(getattr(args, "matched_ref_keep", False))
    eff_null_drop_refs = False if matched_ref_keep else None
    zero_shot_und_fusion = bool(getattr(args, "zero_shot_und_fusion", False))
    fewshot_und_fusion = bool(getattr(args, "fewshot_und_fusion", False))
    w_und_fusion = float(getattr(args, "w_und_fusion", DEFAULT_W_UND_FUSION))
    joint_calib_json = getattr(args, "joint_calib_json", None)
    und_prompt = getattr(args, "und_prompt", DEFAULT_ZERO_SHOT_UND_PROMPT)

    joint_cal = JointLogitCalibrator.from_json(joint_calib_json) if joint_calib_json is not None else JointLogitCalibrator()

    if args.mode == "nn_dinov2":
        adapter = None
        if ruler_kind == "sensenova_native":
            if args.model_dir is None or args.sensenova_repo is None:
                raise SystemExit("--model-dir and --sensenova-repo are required for mode=nn_dinov2 with --ruler-kind sensenova_native")
            from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter

            adapter = SenseNovaFixpointAdapter(args.model_dir, args.sensenova_repo, device=device, dtype=dtype)
        ruler = _build_ruler(ruler_kind, ruler_path, adapter=adapter, device=device, dtype=dtype)
        return DINOv2NNScorer(
            ruler,
            ruler_size=args.ruler_size,
            eval_size=args.eval_size,
            topk=args.nn_topk,
            smooth_sigma=smooth_sigma,
        )

    if args.mode == "sensenova_cgf":
        # Fail fast on checkpoint / PEFT validation before loading 8B model weights
        resolve_uniflow_checkpoint(
            ckpt_dir=args.ckpt_dir,
            peft_adapter=peft_adapter,
            allow_untrained_base=args.allow_untrained_base,
        )
        if args.model_dir is None or args.sensenova_repo is None:
            raise SystemExit("--model-dir and --sensenova-repo are required for mode=sensenova_cgf")
        from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter, patch_und_sdpa_attention

        adapter = SenseNovaFixpointAdapter(args.model_dir, args.sensenova_repo, device=device, dtype=dtype)
        cal, load_meta = load_peft_or_s1_checkpoint(
            adapter,
            args.ckpt_dir,
            device,
            peft_adapter=peft_adapter,
            merge_peft=merge_peft,
            allow_untrained_base=args.allow_untrained_base,
        )
        if hasattr(adapter, "model") and adapter.model is not None:
            patch_und_sdpa_attention(adapter.model)
        eff_swk = _resolve_effective_same_weight_keep(
            same_weight_keep_arg, load_meta=load_meta, merge_peft=merge_peft
        )
        scorer = SenseNovaCGFScorer(
            adapter,
            cal,
            prompt_norm=args.prompt_norm,
            t_grid_sn=t_grid,
            num_noise=args.num_noise,
            target_pixels=args.target_pixels,
            eval_size=args.eval_size,
            smooth_sigma=smooth_sigma,
            same_weight_keep=eff_swk,
            null_drop_refs=eff_null_drop_refs,
            zero_shot_und_fusion=zero_shot_und_fusion,
            fewshot_und_fusion=fewshot_und_fusion,
            w_und_fusion=w_und_fusion,
            joint_calibrator=joint_cal,
            und_prompt=und_prompt,
        )
        scorer.load_meta = load_meta
        return scorer

    if args.mode == "fixpoint_coupled":
        # Fail fast on checkpoint / PEFT validation before loading 8B model weights
        resolve_uniflow_checkpoint(
            ckpt_dir=args.ckpt_dir,
            peft_adapter=peft_adapter,
            allow_untrained_base=args.allow_untrained_base,
        )
        if args.model_dir is None or args.sensenova_repo is None:
            raise SystemExit("--model-dir and --sensenova-repo are required for mode=fixpoint_coupled")
        if ruler_kind != "sensenova_native" and ruler_path is None:
            raise SystemExit(f"--ruler-path (or --dinov2-path) is required for mode=fixpoint_coupled with --ruler-kind {ruler_kind}")
        from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter, patch_und_sdpa_attention

        adapter = SenseNovaFixpointAdapter(args.model_dir, args.sensenova_repo, device=device, dtype=dtype)
        cal, load_meta = load_peft_or_s1_checkpoint(
            adapter,
            args.ckpt_dir,
            device,
            peft_adapter=peft_adapter,
            merge_peft=merge_peft,
            allow_untrained_base=args.allow_untrained_base,
        )
        if hasattr(adapter, "model") and adapter.model is not None:
            patch_und_sdpa_attention(adapter.model)
        eff_swk = _resolve_effective_same_weight_keep(
            same_weight_keep_arg, load_meta=load_meta, merge_peft=merge_peft
        )
        native_feature_source = str(getattr(args, "native_feature_source", "lm_layers"))
        native_pos_gamma = float(getattr(args, "native_pos_gamma", 0.0))
        dual_native_v2 = bool(getattr(args, "dual_native_v2", False))
        native_ruler_size = int(getattr(args, "native_ruler_size", 768))
        ruler = _build_ruler(
            ruler_kind,
            ruler_path,
            adapter=adapter,
            device=device,
            dtype=dtype,
            native_feature_source=native_feature_source,
            native_pos_gamma=native_pos_gamma,
        )
        native_ruler = None
        if dual_native_v2 and ruler_kind != "sensenova_native":
            from iadu.fixpoint.radio_comparator import SenseNovaNativeRuler

            native_ruler = SenseNovaNativeRuler(
                adapter,
                feature_source="hybrid_shallow",
                pos_gamma=native_pos_gamma,
                device=device,
                dtype=dtype,
            )
        scorer = FixpointCoupledScorer(
            adapter,
            cal,
            ruler,
            prompt_norm=args.prompt_norm,
            t_grid_sn=t_grid,
            num_noise=args.num_noise,
            target_pixels=args.target_pixels,
            ruler_size=args.ruler_size,
            eval_size=args.eval_size,
            eta=args.eta,
            w_cal=args.w_cal,
            w_nn=args.w_nn,
            w_pos=args.w_pos,
            smooth_sigma=smooth_sigma,
            same_weight_keep=eff_swk,
            null_drop_refs=eff_null_drop_refs,
            zero_shot_und_fusion=zero_shot_und_fusion,
            fewshot_und_fusion=fewshot_und_fusion,
            w_und_fusion=w_und_fusion,
            joint_calibrator=joint_cal,
            und_prompt=und_prompt,
            native_ruler=native_ruler,
            native_ruler_size=native_ruler_size,
        )
        scorer.ruler_kind = ruler_kind
        scorer.load_meta = load_meta
        return scorer

    raise SystemExit(f"Unsupported mode: {args.mode}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-heldout-final",
        action="store_true",
        default=False,
        help="REQUIRED safety lock to permit final evaluation on locked held-out benchmarks.",
    )
    parser.add_argument(
        "--allow-untrained-base",
        action="store_true",
        default=False,
        help="Explicit opt-in to evaluate untrained SenseNova base without --ckpt-dir.",
    )
    parser.add_argument(
        "--allow-missing-masks",
        action="store_true",
        default=False,
        help="Record missing ground-truth masks on anomalous samples instead of raising FileNotFoundError.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("nn_dinov2", "sensenova_cgf", "fixpoint_coupled"),
        default="fixpoint_coupled",
    )
    parser.add_argument(
        "--mmad-dir",
        type=Path,
        default=DEFAULT_MMAD_DIR,
        help="Directory containing MVTec-AD.zip, VisA.zip, MVTec-LOCO.zip, GoodsAD.zip.",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        choices=tuple(HELD_OUT_ZIPS.keys()),
        default=list(HELD_OUT_ZIPS.keys()),
        help="Subset of held-out benchmarks to evaluate (default: all 4).",
    )
    parser.add_argument(
        "--k-shots",
        type=int,
        nargs="+",
        choices=(0, 1, 2, 4),
        default=[1],
        help="K-shot settings to evaluate (choices: 0 1 2 4; strictly nested 1 ⊂ 2 ⊂ 4).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--categories", type=str, nargs="*", default=None)
    parser.add_argument("--max-test-per-cat", type=int, default=None)

    # Model / checkpoint paths
    parser.add_argument("--model-dir", type=Path, default=None, help="SenseNova-U1.5-8B-MoT directory.")
    parser.add_argument("--sensenova-repo", type=Path, default=None, help="OpenSenseNova/SenseNova-U1 repo dir.")
    parser.add_argument(
        "--ruler-kind",
        type=str,
        choices=("dinov2", "radio", "sensenova_native"),
        default="dinov2",
        help="Geometric ruler backbone: external dinov2/radio or zero-extra-weight sensenova_native.",
    )
    parser.add_argument("--ruler-path", type=Path, default=None, help="Path to geometric ruler weights (DINOv2-L or C-RADIOv4-H).")
    parser.add_argument("--dinov2-path", type=Path, default=None, help="Legacy alias for --ruler-path (DINOv2-L directory).")
    parser.add_argument(
        "--native-feature-source",
        type=str,
        choices=("lm_layers", "premerge_vit", "hybrid_shallow"),
        default="lm_layers",
        help="Feature source for `--ruler-kind sensenova_native`.",
    )
    parser.add_argument("--native-pos-gamma", type=float, default=0.0, help="Optional positional prior gamma for SenseNovaNativeRuler.")
    parser.add_argument(
        "--dual-native-v2",
        action="store_true",
        default=False,
        help="In mode=fixpoint_coupled with an external ruler, also compute zero-extra-weight SenseNovaNativeRuler(hybrid_shallow) + native_v2_hybrid768_plus_cgf in the same CGF pass.",
    )
    parser.add_argument("--native-ruler-size", type=int, default=768, help="Input resolution for dual native v2 ruler (default: 768).")
    parser.add_argument("--ckpt-dir", type=Path, default=None, help="FIXPOINT S1/S2 or UniFlow checkpoint dir (calibrator.pt / trainer_state.pt / standard_peft_export / lora_adapter).")
    parser.add_argument(
        "--peft-adapter",
        type=Path,
        default=None,
        help="Direct path to Pure K=1 standard PEFT export dir (e.g. standard_peft_export/) or parent checkpoint dir.",
    )
    parser.add_argument(
        "--merge-peft",
        action="store_true",
        default=False,
        help="Execute `PeftModel.from_pretrained(...).merge_and_unload()` into base weights (auto-enables --same-weight-keep).",
    )
    parser.add_argument(
        "--same-weight-keep",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use same-weight REPAIR/KEEP CGF (`same_weight_keep=True`, never `disable_adapter()`). Auto-enabled for Pure K=1 / --merge-peft.",
    )
    parser.add_argument(
        "--matched-ref-keep",
        action="store_true",
        default=False,
        help="Keep identical reference images on the KEEP branch (`null_drop_refs=False`) for exact train-test symmetry with matched-ref Stage-1 checkpoints.",
    )
    parser.add_argument(
        "--zero-shot-und-fusion",
        action="store_true",
        default=False,
        help="In 0-shot mode, read same-weight `_und` first-token log-odds `log P(defective) - log P(normal)` and report 3 arms (`d_pure_only`, `_und_only`, `joint_d_pure_plus_und`) while keeping pixel maps 100%% pure `d_pure`.",
    )
    parser.add_argument(
        "--fewshot-und-fusion",
        action="store_true",
        default=False,
        help="v3 unified reference-conditioned `_und` log-odds scorer for k=0,1,2,4; reports `und_ref_only`, `native_v3_pure_joint`, and `fixpoint_v3_joint` using ONE fixed universal fusion weight.",
    )
    parser.add_argument(
        "--w-und-fusion",
        type=float,
        default=DEFAULT_W_UND_FUSION,
        help="Single fixed universal fusion weight on `sigmoid(s_und_ref)` for `native_v3_pure_joint` and `fixpoint_v3_joint` (default: 0.50; never tuned per dataset).",
    )
    parser.add_argument(
        "--joint-calib-json",
        type=Path,
        default=None,
        help="Path to 3-parameter logistic calibrator JSON `sigma(b + w_v*v + w_s*s)` fit strictly on source-domain Real-IAD via product-family holdout.",
    )
    parser.add_argument(
        "--und-prompt",
        type=str,
        default=DEFAULT_ZERO_SHOT_UND_PROMPT,
        help="Fixed binary diagnostic prompt for zero-shot same-weight `_und` log-odds readout.",
    )

    # Method hyperparameters (locked defaults matching S1/S2 protocol)
    parser.add_argument("--prompt-norm", type=str, default=DEFAULT_PROMPT_NORM)
    parser.add_argument("--t-grid-sn", type=float, nargs="+", default=[0.25, 0.45, 0.65])
    parser.add_argument("--num-noise", type=int, default=2)
    parser.add_argument("--target-pixels", type=int, default=512 * 512)
    parser.add_argument("--ruler-size", type=int, default=518)
    parser.add_argument("--eval-size", type=int, default=256)
    parser.add_argument("--smooth-sigma", type=float, default=0.0, help="Optional Gaussian smoothing sigma on anomaly maps (e.g. 4.0; 0.0 disables).")
    parser.add_argument("--topk-frac", type=float, default=0.005, help="Top-q%% pixel fraction for primary image score.")
    parser.add_argument("--nn-topk", type=int, default=1)
    parser.add_argument("--eta", type=float, default=0.50)
    parser.add_argument("--w-cal", type=float, default=0.50)
    parser.add_argument("--w-nn", type=float, default=0.40)
    parser.add_argument("--w-pos", type=float, default=0.50)

    # Multi-GPU / multi-node lossless sharding + merge
    parser.add_argument("--shard-idx", type=int, default=0, help="0-based shard index across (dataset, category) pairs.")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of parallel shards (1 = unsharded).")
    parser.add_argument(
        "--merge-shards",
        type=str,
        nargs="+",
        default=None,
        help="Glob pattern(s) or paths of shard JSON outputs to merge losslessly into --out.",
    )
    parser.add_argument(
        "--allow-partial-merge",
        action="store_true",
        default=False,
        help="Allow merging an incomplete subset of shards (default raises on missing shard indices).",
    )
    parser.add_argument(
        "--skip-width-buckets",
        action="store_true",
        default=False,
        help="Skip width-bucket curves and shard .arrays.npz saving (for fast seed=1,2 3-seed aggregation).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output JSON report path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _tnt = os.environ.get("TORCH_NUM_THREADS")
    if _tnt:
        try:
            torch.set_num_threads(max(1, int(_tnt)))
        except Exception:
            pass
    parser = build_parser()
    args = parser.parse_args(argv)

    # Pure post-processing merge mode (no GPU / no model / no held-out zip reads)
    if args.merge_shards:
        if args.out is None:
            raise SystemExit("--out is required when using --merge-shards.")
        merged = merge_heldout_shards(
            args.merge_shards,
            out_path=args.out,
            allow_partial_merge=args.allow_partial_merge,
        )
        print(
            json.dumps(
                {
                    "merged_shards": merged["merged_from"]["merged_shard_indices"],
                    "width_buckets_exact": merged["merged_from"]["width_buckets_exact"],
                    "mode": merged["mode"],
                    "suite_macro_summary": merged["suite_macro_summary"],
                    "out": str(args.out),
                },
                indent=2,
            )
        )
        return 0

    # HARD LOCK: refuse immediately before touching any model or benchmark zip!
    try:
        assert_heldout_final_allowed(args.allow_heldout_final)
    except PermissionError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.out is None:
        raise SystemExit("--out is required when running held-out evaluation.")
    if args.num_shards < 1 or not (0 <= args.shard_idx < args.num_shards):
        raise SystemExit(f"Invalid sharding: shard_idx={args.shard_idx}, num_shards={args.num_shards}")

    # Verify all requested benchmark zips exist before loading heavy models
    zip_paths: dict[str, Path] = {}
    for ds in args.datasets:
        zp = args.mmad_dir / HELD_OUT_ZIPS[ds]
        if not zp.is_file():
            raise SystemExit(f"Held-out archive not found: {zp}")
        zip_paths[ds] = zp

    device = "cuda" if torch.cuda.is_available() else "cpu"
    scorer = _build_scorer(args, device=device)

    report = run_heldout_suite(
        zip_paths=zip_paths,
        scorer=scorer,
        mode=args.mode,
        k_shots=args.k_shots,
        seeds=args.seeds,
        eval_size=args.eval_size,
        categories=args.categories,
        max_test_per_cat=args.max_test_per_cat,
        topk_frac=args.topk_frac,
        allow_missing_masks=args.allow_missing_masks,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        out_path=args.out,
        skip_width_buckets=bool(args.skip_width_buckets),
        config_extra={
            "mmad_dir": str(args.mmad_dir),
            "ckpt_dir": str(args.ckpt_dir) if args.ckpt_dir else None,
            "peft_adapter": str(args.peft_adapter) if args.peft_adapter else None,
            "merge_peft": bool(args.merge_peft),
            "same_weight_keep": bool(getattr(scorer, "same_weight_keep", False)),
            "matched_ref_keep": bool(getattr(args, "matched_ref_keep", False)),
            "null_drop_refs": getattr(scorer, "null_drop_refs", None),
            "zero_shot_und_fusion": bool(args.zero_shot_und_fusion),
            "fewshot_und_fusion": bool(args.fewshot_und_fusion),
            "w_und_fusion": float(args.w_und_fusion),
            "joint_calib_json": str(args.joint_calib_json) if args.joint_calib_json else None,
            "load_meta": getattr(scorer, "load_meta", None),
            "allow_untrained_base": bool(args.allow_untrained_base),
            "ruler_kind": args.ruler_kind,
            "ruler_path": str(args.ruler_path or args.dinov2_path) if (args.ruler_path or args.dinov2_path) else None,
            "ruler_size": args.ruler_size,
            "smooth_sigma": float(args.smooth_sigma),
            "target_pixels": args.target_pixels,
            "t_grid_sn": list(args.t_grid_sn),
            "num_noise": args.num_noise,
            "eta": args.eta,
            "w_cal": args.w_cal,
            "w_nn": args.w_nn,
            "w_pos": args.w_pos,
        },
    )
    print(
        json.dumps(
            {
                "mode": args.mode,
                "shard": f"{args.shard_idx}/{args.num_shards}",
                "suite_macro_summary": report["suite_macro_summary"],
                "out": str(args.out),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
