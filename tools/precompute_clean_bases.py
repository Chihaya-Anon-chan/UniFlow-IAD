#!/usr/bin/env python3
"""Offline Zero-Drift Self-Repaired Clean Base Generator (`tools/precompute_clean_bases.py`).

Replaces OpenCV `INPAINT_TELEA` blurry-patch shortcuts with artifact-free counterfactual normal
bases `x_hat_n` synthesized by a locked Stage-1/S2 repair checkpoint (default:
`repair_v2_r64/ckpt_step_000200`) using 12-step Zero-Drift ODE repair with raised-cosine
soft-feathered trajectory projection (`feather_px=4`).

Key guarantees:
  1. Strict Source-Domain Zero-Leakage Guard: ONLY accepts `Real-IAD` and `Real-IAD_Variety`
     records; immediately refuses any held-out dataset/derivative (`MVTec AD`, `VisA`,
     `MVTec LOCO`, `GoodsAD`, `MMAD`, etc.) before loading weights or running inference.
  2. Multi-GPU Parallel Sharding (`--shard-idx` / `--num-shards`, e.g. 16 GPUs) with
     shard-invariant per-sample seeds and lock-free per-shard manifests + `--merge-manifests`.
  3. Crash-Safe Resumption (`--resume`): atomic temp-file PNG writes + manifest verification
     (skips only entries whose image file already exists and is non-empty).
  4. Quantitative Repair Audit: logs `out_psnr` (outside GT mask), `far_out_psnr` (outside
     the `feather_px` transition band), `in_mask_l1` (inside GT mask L1 edit magnitude),
     and full source provenance to `manifest.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import io
import json
import math
import os
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch
from PIL import Image

from iadu.data.lineage import HELDOUT_DATASETS, HELDOUT_DERIVATIVES, is_heldout

# ---------------------------------------------------------------------------
# Defaults & Constants
# ---------------------------------------------------------------------------

DEFAULT_IN_JSONL = Path("work/counterfactual_iad/groundiad_30k_dual_multibox.jsonl")
DEFAULT_CKPT_DIR = Path("checkpoints/uniflow_iad_stage2_lora")
DEFAULT_REALIAD_ROOT = Path("data/datasets/Real-IAD")
DEFAULT_VARIETY_ROOT = Path("data/datasets/Real-IAD_Variety")

ALLOWED_SOURCES: frozenset[str] = frozenset(
    {
        "real-iad",
        "realiad",
        "real_iad",
        "real-iad_variety",
        "real-iad-variety",
        "realiad_variety",
        "realiadvariety",
    }
)

_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = tuple(
    sorted(
        {
            "mvtec",
            "visa",
            "mvtec_loco",
            "goodsad",
            "mmad",
            "defect_spectrum",
            "anomaly56k_old",
            "ds_mvtec",
            "imdd_mvtec",
            *(s.lower() for s in HELDOUT_DATASETS),
            *(s.lower() for s in HELDOUT_DERIVATIVES),
        }
    )
)

DEFAULT_REPAIR_PROMPT_TPL = (
    "Restore the defective region of this {category} to match the defect-free normal appearance, "
    "keeping all normal background and undamaged areas completely unchanged."
)


# ---------------------------------------------------------------------------
# 1. Strict Source-Domain Zero-Leakage Guard
# ---------------------------------------------------------------------------


def _canonical_source(source: Any) -> str:
    return re.sub(r"\s+", "_", str(source or "").strip().lower())


def assert_source_record_allowed(record: Mapping[str, Any], *, row_idx: int | None = None) -> str:
    """Enforce strict Real-IAD / Real-IAD_Variety source-domain lock on a JSONL record.

    Raises `PermissionError` if `source` is not in `ALLOWED_SOURCES`, or if `lineage` or
    any path/id field references a held-out benchmark or derivative.
    """
    loc = f" (row {row_idx})" if row_idx is not None else ""
    src_raw = record.get("source") if record.get("source") is not None else record.get("dataset")
    src_canon = _canonical_source(src_raw)
    if src_canon not in ALLOWED_SOURCES:
        raise PermissionError(
            f"[ZERO-LEAKAGE LOCK] Refused non-source-domain record{loc}: source={src_raw!r}. "
            f"Only Real-IAD / Real-IAD_Variety are allowed for clean-base precomputation."
        )

    lineage = record.get("lineage")
    if isinstance(lineage, (list, tuple)) and lineage:
        if is_heldout(list(lineage)):
            raise PermissionError(
                f"[ZERO-LEAKAGE LOCK] Refused record{loc} with held-out lineage={lineage!r}."
            )

    fields_to_scan = (
        "id",
        "sample_id",
        "source",
        "dataset",
        "category",
        "image_member",
        "image_path",
        "mask_member",
        "mask_path",
        "ref_member",
        "ref_path",
    )
    for key in fields_to_scan:
        val = record.get(key)
        if not val:
            continue
        low = str(val).lower()
        for tok in _FORBIDDEN_SUBSTRINGS:
            if tok in low:
                raise PermissionError(
                    f"[ZERO-LEAKAGE LOCK] Refused record{loc}: field {key}={val!r} matches "
                    f"forbidden held-out token {tok!r}."
                )

    return src_canon


def extract_sample_id(record: Mapping[str, Any]) -> str:
    sid = str(record.get("id") or record.get("sample_id") or "").strip()
    if sid:
        return sid
    src = _canonical_source(record.get("source") or record.get("dataset") or "unknown")
    cat = str(record.get("category") or "object").strip()
    img_ref = str(record.get("image_member") or record.get("image_path") or "").strip()
    if not img_ref:
        raise ValueError(f"Record missing both `id` and image reference: {dict(record)}")
    return f"{src}::{cat}::{img_ref}"


def load_source_anomaly_records(in_jsonl: Path) -> list[dict[str, Any]]:
    """Load and validate all anomaly records from `in_jsonl` with strict zero-leakage auditing."""
    if not in_jsonl.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {in_jsonl}")

    anomalies: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with in_jsonl.open("r", encoding="utf-8") as fh:
        for row_idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            # Audit EVERY row in the input JSONL so mixed/contaminated inputs fail immediately
            assert_source_record_allowed(rec, row_idx=row_idx)

            is_anom = bool(rec.get("is_anomaly")) or (rec.get("label") == 1)
            if not is_anom:
                continue
            if not (rec.get("mask_member") or rec.get("mask_path")):
                continue

            sid = extract_sample_id(rec)
            if sid in seen_ids:
                continue
            seen_ids.add(sid)
            rec = dict(rec)
            rec["_sample_id"] = sid
            anomalies.append(rec)

    return anomalies


# ---------------------------------------------------------------------------
# 2. Zero-Unpacking Source Image & Mask Reader
# ---------------------------------------------------------------------------


class SourceZipImageStore:
    """Zero-unpacking RGB & GT-mask reader for Real-IAD / Real-IAD_Variety zips and local files."""

    def __init__(
        self,
        realiad_root: Path | None = None,
        variety_root: Path | None = None,
        image_root: Path | None = None,
    ) -> None:
        self.realiad_root = Path(realiad_root) if realiad_root is not None else None
        self.variety_root = Path(variety_root) if variety_root is not None else None
        self.image_root = Path(image_root) if image_root is not None else None
        self._zips: dict[str, zipfile.ZipFile] = {}
        self._members: dict[str, set[str]] = {}

    def close(self) -> None:
        for zf in self._zips.values():
            try:
                zf.close()
            except Exception:
                pass
        self._zips.clear()
        self._members.clear()

    def __enter__(self) -> "SourceZipImageStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _open_zip(self, zp: Path) -> tuple[zipfile.ZipFile, set[str]]:
        key = str(zp)
        if key not in self._zips:
            zf = zipfile.ZipFile(zp, "r")
            self._zips[key] = zf
            self._members[key] = set(zf.namelist())
        return self._zips[key], self._members[key]

    def _candidate_zips(self, category: str, source: str | None) -> list[Path]:
        src_low = _canonical_source(source)
        is_var = "variety" in src_low
        r_zips = (
            [self.realiad_root / "realiad_1024" / f"{category}.zip", self.realiad_root / f"{category}.zip"]
            if self.realiad_root is not None
            else []
        )
        v_zips = (
            [self.variety_root / "realiadvariety_raw" / f"{category}.zip", self.variety_root / f"{category}.zip"]
            if self.variety_root is not None
            else []
        )
        return (v_zips + r_zips) if is_var else (r_zips + v_zips)

    def _read_bytes(
        self,
        local_path: str | None,
        member: str | None,
        category: str | None,
        source: str | None,
    ) -> bytes:
        if local_path:
            p = Path(local_path)
            if not p.is_absolute() and self.image_root is not None:
                p = self.image_root / p
            if p.is_file():
                return p.read_bytes()

        if member:
            cat = str(category or member.split("/")[0])
            cands = [member]
            if member.startswith(f"{cat}/"):
                cands.append(member[len(cat) + 1 :])
            else:
                cands.append(f"{cat}/{member}")
            for zp in self._candidate_zips(cat, source):
                if not zp.is_file():
                    continue
                zf, mems = self._open_zip(zp)
                for cand in cands:
                    if cand in mems:
                        return zf.read(cand)

        raise FileNotFoundError(
            f"Cannot resolve source asset: local_path={local_path!r}, member={member!r}, "
            f"category={category!r}, source={source!r}"
        )

    def read_rgb(
        self,
        local_path: str | None,
        member: str | None,
        category: str | None,
        source: str | None,
    ) -> Image.Image:
        raw = self._read_bytes(local_path, member, category, source)
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")

    def read_mask(
        self,
        local_path: str | None,
        member: str | None,
        category: str | None,
        source: str | None,
    ) -> np.ndarray:
        raw = self._read_bytes(local_path, member, category, source)
        with Image.open(io.BytesIO(raw)) as im:
            return (np.asarray(im.convert("L"), dtype=np.uint8) > 0)

    def read_rgb_optional(
        self,
        local_path: str | None,
        member: str | None,
        category: str | None,
        source: str | None,
    ) -> Image.Image | None:
        if not local_path and not member:
            return None
        try:
            return self.read_rgb(local_path, member, category, source)
        except FileNotFoundError:
            return None


# ---------------------------------------------------------------------------
# 3. Deterministic Output Paths, Metrics & Repair Execution
# ---------------------------------------------------------------------------


def clean_base_relpath(
    sample_id: str,
    *,
    layout: str = "hash",
    source: str | None = None,
    image_member: str | None = None,
    ext: str = "png",
) -> Path:
    """Compute deterministic relative path under `--out-dir` for a repaired clean base."""
    ext_clean = ext.lstrip(".").lower()
    if ext_clean not in ("png", "jpg", "jpeg", "webp"):
        raise ValueError(f"Unsupported image extension: {ext!r}")

    if layout == "hash":
        digest = hashlib.sha1(sample_id.encode("utf-8")).hexdigest()
        return Path("images") / digest[:2] / f"{digest[:24]}.{ext_clean}"

    if layout == "relative":
        src_slug = re.sub(r"[^a-z0-9_-]+", "_", _canonical_source(source) or "source")
        rel_src = str(image_member or "").strip().lstrip("/")
        if rel_src:
            parts = [re.sub(r"[^a-zA-Z0-9._-]+", "_", p) for p in Path(rel_src).parts if p not in ("", ".", "..")]
            if parts:
                rel = Path(*parts).with_suffix(f".{ext_clean}")
                return Path("images") / src_slug / rel
        digest = hashlib.sha1(sample_id.encode("utf-8")).hexdigest()
        return Path("images") / src_slug / f"{digest[:24]}.{ext_clean}"

    raise ValueError(f"Unsupported path layout={layout!r}; expected 'hash' or 'relative'")


def deterministic_sample_seed(base_seed: int, sample_id: str) -> int:
    """Shard-invariant deterministic 31-bit seed from `(base_seed, sample_id)`."""
    digest = hashlib.blake2b(f"{int(base_seed)}::{sample_id}".encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def compute_repair_metrics(
    orig_pil: Image.Image,
    repaired_pil: Image.Image,
    mask_bool: np.ndarray,
    *,
    feather_px: int = 4,
) -> dict[str, float]:
    """Compute outside-mask PSNR, far-outside PSNR (beyond feather band), and inside-mask L1."""
    W, H = repaired_pil.size
    orig_resized = orig_pil.convert("RGB").resize((W, H), Image.LANCZOS) if orig_pil.size != (W, H) else orig_pil.convert("RGB")
    orig_np = np.asarray(orig_resized, dtype=np.float32) / 255.0
    rep_np = np.asarray(repaired_pil.convert("RGB"), dtype=np.float32) / 255.0

    m = (np.asarray(mask_bool) > 0.5).astype(np.uint8)
    if m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    m_bool = m > 0
    out_bool = ~m_bool

    diff = np.abs(rep_np - orig_np)
    sq_diff = (rep_np - orig_np) ** 2

    def _mse_to_psnr(mse: float) -> float:
        return float(-10.0 * math.log10(max(float(mse), 1e-10))) if math.isfinite(mse) else float("nan")

    out_psnr = _mse_to_psnr(float(sq_diff[out_bool].mean())) if out_bool.any() else float("nan")

    if int(feather_px) > 0 and m_bool.any():
        dist = cv2.distanceTransform((~m_bool).astype(np.uint8), cv2.DIST_L2, 5)
        far_out = dist > float(feather_px)
    else:
        far_out = out_bool
    far_out_psnr = _mse_to_psnr(float(sq_diff[far_out].mean())) if far_out.any() else float("nan")

    in_mask_l1 = float(diff[m_bool].mean()) if m_bool.any() else 0.0
    mask_area_frac = float(m_bool.mean())

    return {
        "out_psnr": round(out_psnr, 4),
        "far_out_psnr": round(far_out_psnr, 4),
        "in_mask_l1": round(in_mask_l1, 6),
        "mask_area_frac": round(mask_area_frac, 6),
    }


def _save_image_atomic(img: Image.Image, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    fmt = "PNG" if dst.suffix.lower() == ".png" else ("JPEG" if dst.suffix.lower() in (".jpg", ".jpeg") else None)
    try:
        img.save(tmp, format=fmt)
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def shard_manifest_path(out_dir: Path, shard_idx: int, num_shards: int) -> Path:
    if int(num_shards) <= 1:
        return out_dir / "manifest.jsonl"
    return out_dir / f"manifest_shard_{int(shard_idx):03d}_of_{int(num_shards):03d}.jsonl"


def _load_completed_manifest(paths: Sequence[Path]) -> dict[str, dict[str, Any]]:
    """Load already-finished manifest records whose saved clean base image exists and is non-empty."""
    done: dict[str, dict[str, Any]] = {}
    for p in paths:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = str(entry.get("sample_id") or "")
                img_path = entry.get("clean_base_path")
                if sid and img_path and Path(img_path).is_file() and Path(img_path).stat().st_size > 0:
                    done[sid] = entry
    return done


def merge_shard_manifests(out_dir: Path, *, num_shards: int | None = None) -> dict[str, Any]:
    """Deterministically merge `manifest_shard_*.jsonl` into `out_dir/manifest.jsonl`."""
    out_dir = Path(out_dir)
    if num_shards is not None and int(num_shards) > 1:
        shard_paths = [shard_manifest_path(out_dir, i, int(num_shards)) for i in range(int(num_shards))]
        missing = [str(p) for p in shard_paths if not p.is_file()]
    else:
        shard_paths = sorted(out_dir.glob("manifest_shard_*_of_*.jsonl"))
        missing = []

    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for sp in shard_paths:
        if not sp.is_file():
            continue
        with sp.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                sid = str(entry["sample_id"])
                if sid not in merged:
                    order.append(sid)
                merged[sid] = entry

    order.sort()
    dst = out_dir / "manifest.jsonl"
    tmp = dst.with_name(f".manifest.jsonl.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        for sid in order:
            fh.write(json.dumps(merged[sid], ensure_ascii=False) + "\n")
    os.replace(tmp, dst)

    return {
        "manifest_path": str(dst),
        "num_shard_files": sum(1 for p in shard_paths if p.is_file()),
        "missing_shards": missing,
        "total_records": len(order),
    }


def _call_zero_drift_repair(
    adapter: Any,
    query_img: Image.Image,
    ref_imgs: Sequence[Image.Image],
    mask_bool: np.ndarray,
    prompt: str,
    *,
    num_steps: int,
    cfg_scale: float,
    target_pixels: int,
    seed: int,
    feather_px: int,
    same_weight_keep: bool,
) -> Image.Image:
    """Invoke `adapter.sample_zero_drift_pil` with exact binary GT mask & `feather_px`."""
    if hasattr(adapter, "_resolve_size"):
        size_wh = adapter._resolve_size(query_img, target_pixels=target_pixels)
        W, H = int(size_wh[0]), int(size_wh[1])
    else:
        W, H = query_img.size

    m_u8 = (np.asarray(mask_bool) > 0.5).astype(np.uint8)
    if m_u8.shape != (H, W):
        m_u8 = cv2.resize(m_u8, (W, H), interpolation=cv2.INTER_NEAREST)
    dev = getattr(adapter, "device", "cpu")
    supp_mask = torch.from_numpy((m_u8 > 0).astype(np.float32))[None, None].to(dev)

    sig = inspect.signature(adapter.sample_zero_drift_pil)
    kwargs: dict[str, Any] = {
        "num_steps": int(num_steps),
        "cfg_scale": float(cfg_scale),
        "target_pixels": int(target_pixels),
        "seed": int(seed),
    }
    if "disable_adapter_for_null" in sig.parameters:
        kwargs["disable_adapter_for_null"] = not bool(same_weight_keep)
    if "unclamped" in sig.parameters:
        kwargs["unclamped"] = False
    if "feather_px" in sig.parameters:
        kwargs["feather_px"] = int(feather_px)
    if "same_weight_keep" in sig.parameters:
        kwargs["same_weight_keep"] = bool(same_weight_keep)

    return adapter.sample_zero_drift_pil(
        query_img,
        list(ref_imgs),
        supp_mask,
        prompt,
        **kwargs,
    )


def precompute_clean_bases(
    records: Sequence[Mapping[str, Any]],
    *,
    adapter: Any,
    store: SourceZipImageStore,
    out_dir: Path,
    shard_idx: int = 0,
    num_shards: int = 1,
    resume: bool = True,
    num_steps: int = 12,
    feather_px: int = 4,
    cfg_scale: float = 3.5,
    target_pixels: int = 512 * 512,
    same_weight_keep: bool = False,
    use_generic_prompt: bool = False,
    path_layout: str = "hash",
    ext: str = "png",
    preserve_orig_size: bool = False,
    max_samples: int | None = None,
    seed: int = 42,
    log_every: int = 25,
) -> dict[str, Any]:
    """Run sharded, resumable Zero-Drift ODE clean-base synthesis for source-domain anomalies."""
    if not (0 <= int(shard_idx) < int(num_shards)):
        raise ValueError(f"Invalid shard configuration: shard_idx={shard_idx}, num_shards={num_shards}")

    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = shard_manifest_path(out_dir, shard_idx, num_shards)

    # Validate zero-leakage again even when called directly via Python API
    validated: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        assert_source_record_allowed(rec, row_idx=idx)
        r_copy = dict(rec)
        r_copy["_sample_id"] = str(r_copy.get("_sample_id") or extract_sample_id(r_copy))
        validated.append(r_copy)

    # Deterministic strided sharding across GPUs
    shard_items = [r for i, r in enumerate(validated) if (i % int(num_shards)) == int(shard_idx)]
    if max_samples is not None and int(max_samples) >= 0:
        shard_items = shard_items[: int(max_samples)]

    completed: dict[str, dict[str, Any]] = {}
    if resume:
        cand_manifests = [m_path]
        merged_manifest = out_dir / "manifest.jsonl"
        if merged_manifest != m_path:
            cand_manifests.append(merged_manifest)
        completed = _load_completed_manifest(cand_manifests)

    mode = "a" if (resume and m_path.is_file()) else "w"
    skipped = 0
    generated = 0
    out_psnrs: list[float] = []
    far_psnrs: list[float] = []
    in_l1s: list[float] = []

    with m_path.open(mode, encoding="utf-8") as mf:
        for local_i, rec in enumerate(shard_items):
            sid = rec["_sample_id"]
            if resume and sid in completed:
                skipped += 1
                prev = completed[sid]
                if math.isfinite(float(prev.get("out_psnr", float("nan")))):
                    out_psnrs.append(float(prev["out_psnr"]))
                if math.isfinite(float(prev.get("far_out_psnr", float("nan")))):
                    far_psnrs.append(float(prev["far_out_psnr"]))
                if math.isfinite(float(prev.get("in_mask_l1", float("nan")))):
                    in_l1s.append(float(prev["in_mask_l1"]))
                continue

            source = rec.get("source") or rec.get("dataset")
            category = str(rec.get("category") or "object")
            q_pil = store.read_rgb(rec.get("image_path"), rec.get("image_member"), category, source)
            mask_bool = store.read_mask(rec.get("mask_path"), rec.get("mask_member"), category, source)
            ref_pil = store.read_rgb_optional(rec.get("ref_path"), rec.get("ref_member"), category, source)
            ref_pils = [ref_pil] if ref_pil is not None else []

            if (not use_generic_prompt) and str(rec.get("repair_prompt") or "").strip():
                prompt = str(rec["repair_prompt"]).strip()
            else:
                prompt = DEFAULT_REPAIR_PROMPT_TPL.format(category=category.replace("_", " "))

            sample_seed = deterministic_sample_seed(seed, sid)
            rep_pil = _call_zero_drift_repair(
                adapter,
                q_pil,
                ref_pils,
                mask_bool,
                prompt,
                num_steps=num_steps,
                cfg_scale=cfg_scale,
                target_pixels=target_pixels,
                seed=sample_seed,
                feather_px=feather_px,
                same_weight_keep=same_weight_keep,
            )

            metrics = compute_repair_metrics(q_pil, rep_pil, mask_bool, feather_px=feather_px)
            save_pil = rep_pil.resize(q_pil.size, Image.LANCZOS) if (preserve_orig_size and rep_pil.size != q_pil.size) else rep_pil

            rel_path = clean_base_relpath(
                sid,
                layout=path_layout,
                source=str(source),
                image_member=rec.get("image_member") or rec.get("image_path"),
                ext=ext,
            )
            abs_path = out_dir / rel_path
            _save_image_atomic(save_pil, abs_path)

            entry = {
                "sample_id": sid,
                "source": source,
                "category": category,
                "anomaly_class": rec.get("anomaly_class"),
                "image_member": rec.get("image_member"),
                "image_path": rec.get("image_path"),
                "mask_member": rec.get("mask_member"),
                "mask_path": rec.get("mask_path"),
                "ref_member": rec.get("ref_member"),
                "ref_path": rec.get("ref_path"),
                "clean_base_relpath": rel_path.as_posix(),
                "clean_base_path": str(abs_path),
                "out_psnr": metrics["out_psnr"],
                "far_out_psnr": metrics["far_out_psnr"],
                "in_mask_l1": metrics["in_mask_l1"],
                "mask_area_frac": metrics["mask_area_frac"],
                "width": save_pil.size[0],
                "height": save_pil.size[1],
                "orig_width": q_pil.size[0],
                "orig_height": q_pil.size[1],
                "num_steps": int(num_steps),
                "feather_px": int(feather_px),
                "cfg_scale": float(cfg_scale),
                "seed": int(sample_seed),
                "shard_idx": int(shard_idx),
                "num_shards": int(num_shards),
            }
            mf.write(json.dumps(entry, ensure_ascii=False) + "\n")
            mf.flush()

            generated += 1
            if math.isfinite(metrics["out_psnr"]):
                out_psnrs.append(metrics["out_psnr"])
            if math.isfinite(metrics["far_out_psnr"]):
                far_psnrs.append(metrics["far_out_psnr"])
            if math.isfinite(metrics["in_mask_l1"]):
                in_l1s.append(metrics["in_mask_l1"])

            if log_every > 0 and ((local_i + 1) % int(log_every) == 0 or (local_i + 1) == len(shard_items)):
                elapsed = time.time() - t0
                rate = generated / max(elapsed, 1e-6)
                print(
                    f"[clean-bases shard {shard_idx}/{num_shards}] "
                    f"{local_i + 1}/{len(shard_items)} (gen={generated}, skip={skipped}) "
                    f"out_psnr={np.mean(out_psnrs):.2f}dB far_psnr={np.mean(far_psnrs):.2f}dB "
                    f"in_l1={np.mean(in_l1s):.4f} rate={rate:.2f} img/s",
                    flush=True,
                )

    return {
        "shard_idx": int(shard_idx),
        "num_shards": int(num_shards),
        "total_shard_items": len(shard_items),
        "generated": generated,
        "skipped": skipped,
        "manifest_path": str(m_path),
        "mean_out_psnr": round(float(np.mean(out_psnrs)), 4) if out_psnrs else float("nan"),
        "mean_far_out_psnr": round(float(np.mean(far_psnrs)), 4) if far_psnrs else float("nan"),
        "mean_in_mask_l1": round(float(np.mean(in_l1s)), 6) if in_l1s else float("nan"),
        "elapsed_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 4. CLI Entry Point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-jsonl", type=Path, default=DEFAULT_IN_JSONL, help="Source-domain anomaly JSONL")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for clean base images & manifest.jsonl")
    parser.add_argument("--realiad-root", type=Path, default=DEFAULT_REALIAD_ROOT)
    parser.add_argument("--variety-root", type=Path, default=DEFAULT_VARIETY_ROOT)
    parser.add_argument("--image-root", type=Path, default=None, help="Optional root for relative local image_path/mask_path")

    parser.add_argument("--model-dir", type=Path, default=None, help="SenseNova-U1.5-8B-MoT model directory")
    parser.add_argument("--sensenova-repo", type=Path, default=None, help="OpenSenseNova/SenseNova-U1 repo directory")
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR, help="Locked repair LoRA checkpoint dir (default: repair_v2_r64/ckpt_step_000200)")
    parser.add_argument("--allow-untrained-base", action="store_true", help="Explicit opt-in to run without loading `lora_adapter/`")

    parser.add_argument("--num-steps", type=int, default=12, help="Zero-Drift ODE step count (default: 12)")
    parser.add_argument("--feather-px", type=int, default=4, help="Raised-cosine soft-feathering radius in pixels (default: 4)")
    parser.add_argument("--cfg-scale", type=float, default=3.5)
    parser.add_argument("--target-pixels", type=int, default=512 * 512)
    parser.add_argument("--same-weight-keep", action="store_true", default=False)
    parser.add_argument("--use-generic-prompt", action="store_true", default=False)

    parser.add_argument("--path-layout", type=str, choices=["hash", "relative"], default="hash")
    parser.add_argument("--ext", type=str, choices=["png", "jpg", "jpeg", "webp"], default="png")
    parser.add_argument("--preserve-orig-size", action="store_true", default=False)

    parser.add_argument("--shard-idx", type=int, default=0, help="0-based worker shard index")
    parser.add_argument("--num-shards", type=int, default=1, help="Total parallel shards (e.g. 16 for 16-GPU)")
    parser.add_argument("--resume", action="store_true", default=False, help="Skip already-computed valid outputs from manifest")
    parser.add_argument("--merge-manifests", action="store_true", default=False, help="Merge manifest_shard_*.jsonl into out_dir/manifest.jsonl and exit")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap per shard for smoke runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=25)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.merge_manifests:
        summary = merge_shard_manifests(
            args.out_dir,
            num_shards=args.num_shards if args.num_shards > 1 else None,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if not (0 <= args.shard_idx < args.num_shards):
        print(f"Invalid --shard-idx={args.shard_idx} for --num-shards={args.num_shards}", file=sys.stderr)
        return 2

    # 1. Load & enforce zero-leakage source lock BEFORE touching GPU or model weights!
    try:
        records = load_source_anomaly_records(args.in_jsonl)
    except PermissionError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.model_dir is None or args.sensenova_repo is None:
        raise SystemExit("--model-dir and --sensenova-repo are required unless running with --merge-manifests.")

    if not args.allow_untrained_base:
        lora_dir = args.ckpt_dir / "lora_adapter" if args.ckpt_dir is not None else None
        if lora_dir is None or not lora_dir.is_dir():
            raise FileNotFoundError(
                f"Locked repair checkpoint `lora_adapter/` not found at {lora_dir}. "
                f"Pass valid --ckpt-dir or explicit --allow-untrained-base."
            )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter

    adapter = SenseNovaFixpointAdapter(
        args.model_dir,
        args.sensenova_repo,
        device=device,
        dtype=dtype,
    )
    if not args.allow_untrained_base:
        from peft import PeftModel

        adapter.model.language_model.model = PeftModel.from_pretrained(
            adapter.model.language_model.model,
            str(args.ckpt_dir / "lora_adapter"),
            is_trainable=False,
        )
        adapter.model.eval()

    with SourceZipImageStore(
        realiad_root=args.realiad_root,
        variety_root=args.variety_root,
        image_root=args.image_root,
    ) as store:
        summary = precompute_clean_bases(
            records,
            adapter=adapter,
            store=store,
            out_dir=args.out_dir,
            shard_idx=args.shard_idx,
            num_shards=args.num_shards,
            resume=args.resume,
            num_steps=args.num_steps,
            feather_px=args.feather_px,
            cfg_scale=args.cfg_scale,
            target_pixels=args.target_pixels,
            same_weight_keep=args.same_weight_keep,
            use_generic_prompt=args.use_generic_prompt,
            path_layout=args.path_layout,
            ext=args.ext,
            preserve_orig_size=args.preserve_orig_size,
            max_samples=args.max_samples,
            seed=args.seed,
            log_every=args.log_every,
        )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
