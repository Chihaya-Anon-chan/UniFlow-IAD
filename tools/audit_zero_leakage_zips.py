#!/usr/bin/env python3
"""Zero-leakage perceptual-hash auditor directly over .zip archives, directories, and .h5 files.

Designed for ICML 2027 cross-dataset lineage verification with ZERO unpacking on shared storage:
  - Reads images directly from `.zip` archives (`Real-IAD/realiad_1024/*.zip`,
    `Real-IAD_Variety/*.zip`, `MMAD/{MVTec-AD,VisA,MVTec-LOCO,GoodsAD}.zip`),
    `.h5` datasets (`ReinAD`), and standard directories.
  - Skips macOS resource forks (`__MACOSX/`, `._*`) and mask PNGs when `--exclude-masks` is set
    (including `ground_truth/`, `masks/`, `*_mask.png`, and Real-IAD sibling `.png` masks paired
    with `.jpg` images).
  - Computes 64-bit dHash + 64-bit aHash in parallel via `ProcessPoolExecutor` with container-level
    chunking (opening each zip/h5 once per chunk).
  - Performs batched uint64 Hamming distance matching using `_popcount_u64` from
    `tools/dedup_against_heldout.py`, producing an auditable JSON Zero-Leakage Certificate.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

# Ensure repo root is importable when invoked as `python tools/audit_zero_leakage_zips.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.dedup_against_heldout import IMAGE_EXTS, _popcount_u64  # noqa: E402

MASK_DIR_NAMES: frozenset[str] = frozenset({
    "ground_truth",
    "groundtruth",
    "masks",
    "mask",
    "gt",
    "gt_masks",
})
JPG_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg"})


def _norm_posix(path_str: str) -> str:
    return path_str.replace("\\", "/")


def is_junk_member(rel_path: str) -> bool:
    """Return True for directory markers or macOS AppleDouble / Finder junk entries."""
    norm = _norm_posix(rel_path)
    if not norm or norm.endswith("/"):
        return True
    parts = norm.split("/")
    for seg in parts:
        if seg == "__MACOSX":
            return True
    name = parts[-1]
    if name.startswith("._") or name == ".DS_Store":
        return True
    return False


def is_mask_path(rel_path: str, jpg_stems: set[tuple[str, str]] | None = None) -> bool:
    """Return True if a relative image path corresponds to a ground-truth / binary mask."""
    norm = _norm_posix(rel_path)
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return False
    # 1. Parent directory is a known mask folder (ground_truth/, masks/, gt/, etc.)
    for seg in parts[:-1]:
        if seg.lower() in MASK_DIR_NAMES:
            return True
    # 2. Stem explicitly indicates a mask (*_mask.png, *-mask.png)
    filename = parts[-1]
    stem, ext = os.path.splitext(filename)
    stem_low = stem.lower()
    if stem_low.endswith("_mask") or stem_low.endswith("-mask") or stem_low == "mask":
        return True
    # 3. Real-IAD convention: binary mask PNG shares exact (dir, stem) with RGB .jpg image
    if ext.lower() == ".png" and jpg_stems is not None:
        parent_low = "/".join(parts[:-1]).lower()
        if (parent_low, stem_low) in jpg_stems:
            return True
    return False


def compute_hashes_from_pil(im: Image.Image) -> tuple[int, int]:
    """Compute (dhash_64, ahash_64) matching `tools/dedup_against_heldout.py`."""
    gray = im.convert("L")
    # 64-bit dHash (9x8 horizontal gradient)
    g_d = np.asarray(gray.resize((9, 8), Image.BILINEAR), dtype=np.int16)
    diff_d = (g_d[:, 1:] > g_d[:, :-1]).reshape(-1)
    dhash = int(np.packbits(diff_d).view(">u8")[0])
    # 64-bit aHash (8x8 mean threshold)
    g_a = np.asarray(gray.resize((8, 8), Image.BILINEAR), dtype=np.float32)
    diff_a = (g_a >= g_a.mean()).reshape(-1)
    ahash = int(np.packbits(diff_a).view(">u8")[0])
    return dhash, ahash


def compute_hashes_from_bytes(data: bytes) -> tuple[int, int] | None:
    try:
        with Image.open(io.BytesIO(data)) as im:
            return compute_hashes_from_pil(im)
    except Exception:
        return None


def compute_hashes_from_array(arr: np.ndarray) -> tuple[int, int] | None:
    try:
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr)
        return compute_hashes_from_pil(im)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Multiprocess worker tasks (top-level for picklability)
# ---------------------------------------------------------------------------

def _hash_zip_chunk(task: tuple[str, list[str]]) -> tuple[list[str], list[int], list[int], int]:
    zip_path, members = task
    ids: list[str] = []
    d_list: list[int] = []
    a_list: list[int] = []
    failed = 0
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for m in members:
                try:
                    raw = zf.read(m)
                    res = compute_hashes_from_bytes(raw)
                except Exception:
                    res = None
                if res is None:
                    failed += 1
                else:
                    ids.append(f"{zip_path}::{m}")
                    d_list.append(res[0])
                    a_list.append(res[1])
    except Exception:
        failed += len(members)
    return ids, d_list, a_list, failed


def _hash_file_chunk(paths: list[str]) -> tuple[list[str], list[int], list[int], int]:
    ids: list[str] = []
    d_list: list[int] = []
    a_list: list[int] = []
    failed = 0
    for p in paths:
        try:
            with Image.open(p) as im:
                dh, ah = compute_hashes_from_pil(im)
            ids.append(p)
            d_list.append(dh)
            a_list.append(ah)
        except Exception:
            failed += 1
    return ids, d_list, a_list, failed


def _hash_h5_chunk(task: tuple[str, str, list[int]]) -> tuple[list[str], list[int], list[int], int]:
    h5_path, ds_key, indices = task
    ids: list[str] = []
    d_list: list[int] = []
    a_list: list[int] = []
    failed = 0
    try:
        import h5py
        with h5py.File(h5_path, "r") as f:
            ds = f[ds_key]
            for idx in indices:
                res = compute_hashes_from_array(np.asarray(ds[idx]))
                if res is None:
                    failed += 1
                else:
                    ids.append(f"{h5_path}::{ds_key}[{idx}]")
                    d_list.append(res[0])
                    a_list.append(res[1])
    except Exception:
        failed += len(indices)
    return ids, d_list, a_list, failed


# ---------------------------------------------------------------------------
# Container discovery & indexing (reads headers only, never extracts files)
# ---------------------------------------------------------------------------

@dataclass
class DiscoveredGroup:
    name: str
    paths: list[str]
    zip_items: list[tuple[str, str]] = field(default_factory=list)       # (zip_path, member)
    file_items: list[str] = field(default_factory=list)                  # file_path
    h5_items: list[tuple[str, str, int]] = field(default_factory=list)   # (h5_path, ds_key, idx)
    skipped_masks: int = 0
    skipped_archives: list[str] = field(default_factory=list)

    @property
    def total_discovered(self) -> int:
        return len(self.zip_items) + len(self.file_items) + len(self.h5_items)


@dataclass
class HashedGroup:
    name: str
    paths: list[str]
    ids: list[str]
    dhash: np.ndarray   # uint64 [N]
    ahash: np.ndarray   # uint64 [N]
    discovered_images: int
    skipped_masks: int
    failed_decodes: int
    skipped_archives: list[str]


def _scan_zip_members(
    zip_path: Path,
    exclude_masks: bool,
) -> tuple[list[tuple[str, str]], int, str | None]:
    """List image members inside a .zip without extracting anything."""
    zstr = str(zip_path)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
    except (zipfile.BadZipFile, OSError) as exc:
        return [], 0, f"{zstr} ({type(exc).__name__}: {exc})"

    # First pass: collect image candidates and sibling JPG stems (for Real-IAD mask detection)
    img_members: list[str] = []
    jpg_stems: set[tuple[str, str]] = set()
    for name in names:
        if is_junk_member(name):
            continue
        ext = os.path.splitext(name)[1].lower()
        if ext not in IMAGE_EXTS:
            continue
        img_members.append(name)
        if ext in JPG_EXTS:
            norm = _norm_posix(name)
            parts = [p for p in norm.split("/") if p]
            parent_low = "/".join(parts[:-1]).lower()
            stem_low = os.path.splitext(parts[-1])[0].lower()
            jpg_stems.add((parent_low, stem_low))

    kept: list[tuple[str, str]] = []
    skipped_masks = 0
    for m in sorted(img_members):
        if exclude_masks and is_mask_path(m, jpg_stems=jpg_stems):
            skipped_masks += 1
            continue
        kept.append((zstr, m))
    return kept, skipped_masks, None


def _scan_h5_entries(
    h5_path: Path,
    exclude_masks: bool,
) -> tuple[list[tuple[str, str, int]], int, str | None]:
    """List image tensor entries inside a ReinAD-style .h5 file."""
    hstr = str(h5_path)
    try:
        import h5py
    except ImportError:
        return [], 0, f"{hstr} (h5py not installed)"

    items: list[tuple[str, str, int]] = []
    skipped_masks = 0
    try:
        with h5py.File(h5_path, "r") as f:
            def _visit(name: str, obj) -> None:
                nonlocal skipped_masks
                if not isinstance(obj, h5py.Dataset):
                    return
                parts = [p.lower() for p in _norm_posix(name).split("/") if p]
                is_mask_ds = any(p in MASK_DIR_NAMES for p in parts)
                if exclude_masks and is_mask_ds:
                    if obj.ndim >= 3:
                        skipped_masks += int(obj.shape[0])
                    elif obj.ndim == 2:
                        skipped_masks += 1
                    return
                # Expect [N, H, W, C] (4D RGB) or [N, H, W] (3D grayscale)
                if obj.ndim == 4 and obj.shape[-1] in (1, 3, 4):
                    for idx in range(int(obj.shape[0])):
                        items.append((hstr, name, idx))
                elif obj.ndim == 3 and not is_mask_ds:
                    # Could be [N, H, W] grayscale stack or single [H, W, 3] image
                    if obj.shape[-1] in (1, 3, 4) and obj.shape[0] > 4 and obj.shape[1] > 4:
                        # Ambiguous: ReinAD uses [N, H, W, 3] for Images and [N, H, W] for Masks
                        # Only include 3D if explicitly under Images group
                        if "images" in parts:
                            for idx in range(int(obj.shape[0])):
                                items.append((hstr, name, idx))
            f.visititems(_visit)
    except Exception as exc:
        return [], 0, f"{hstr} ({type(exc).__name__}: {exc})"

    return items, skipped_masks, None


def _scan_directory(
    root: Path,
    exclude_masks: bool,
) -> tuple[list[tuple[str, str]], list[str], list[tuple[str, str, int]], int, list[str]]:
    """Recursively index .zip archives, .h5 files, and loose images under a directory."""
    zip_items: list[tuple[str, str]] = []
    loose_imgs: list[Path] = []
    h5_items: list[tuple[str, str, int]] = []
    skipped_masks = 0
    skipped_archives: list[str] = []

    zip_files: list[Path] = []
    h5_files: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = _norm_posix(str(p.relative_to(root)))
        if is_junk_member(rel):
            continue
        suf = p.suffix.lower()
        if suf == ".zip":
            zip_files.append(p)
        elif suf in (".h5", ".hdf5"):
            h5_files.append(p)
        elif suf in IMAGE_EXTS:
            loose_imgs.append(p)

    # Collect sibling JPG stems for loose images
    jpg_stems: set[tuple[str, str]] = set()
    for p in loose_imgs:
        if p.suffix.lower() in JPG_EXTS:
            rel = _norm_posix(str(p.relative_to(root)))
            parts = [s for s in rel.split("/") if s]
            jpg_stems.add(("/".join(parts[:-1]).lower(), p.stem.lower()))

    file_items: list[str] = []
    for p in loose_imgs:
        rel = _norm_posix(str(p.relative_to(root)))
        if exclude_masks and is_mask_path(rel, jpg_stems=jpg_stems):
            skipped_masks += 1
            continue
        file_items.append(str(p))

    for zp in zip_files:
        zi, sm, err = _scan_zip_members(zp, exclude_masks=exclude_masks)
        zip_items.extend(zi)
        skipped_masks += sm
        if err is not None:
            skipped_archives.append(err)

    for hp in h5_files:
        hi, sm, err = _scan_h5_entries(hp, exclude_masks=exclude_masks)
        h5_items.extend(hi)
        skipped_masks += sm
        if err is not None:
            skipped_archives.append(err)

    return zip_items, file_items, h5_items, skipped_masks, skipped_archives


def discover_group(name: str, paths: Sequence[Path], exclude_masks: bool = True) -> DiscoveredGroup:
    grp = DiscoveredGroup(name=name, paths=[str(p) for p in paths])
    for p in paths:
        if not p.exists():
            grp.skipped_archives.append(f"{p} (FileNotFoundError)")
            continue
        if p.is_dir():
            zi, fi, hi, sm, sa = _scan_directory(p, exclude_masks=exclude_masks)
            grp.zip_items.extend(zi)
            grp.file_items.extend(fi)
            grp.h5_items.extend(hi)
            grp.skipped_masks += sm
            grp.skipped_archives.extend(sa)
        elif p.suffix.lower() == ".zip":
            zi, sm, err = _scan_zip_members(p, exclude_masks=exclude_masks)
            grp.zip_items.extend(zi)
            grp.skipped_masks += sm
            if err is not None:
                grp.skipped_archives.append(err)
        elif p.suffix.lower() in (".h5", ".hdf5"):
            hi, sm, err = _scan_h5_entries(p, exclude_masks=exclude_masks)
            grp.h5_items.extend(hi)
            grp.skipped_masks += sm
            if err is not None:
                grp.skipped_archives.append(err)
        elif p.suffix.lower() in IMAGE_EXTS:
            if exclude_masks and is_mask_path(p.name):
                grp.skipped_masks += 1
            else:
                grp.file_items.append(str(p))
    return grp


def _subsample_discovered(
    grp: DiscoveredGroup,
    max_images: int | None,
    sample_rate: float,
    seed: int,
) -> tuple[list[tuple[str, str]], list[str], list[tuple[str, str, int]]]:
    """Deterministically subsample across all containers in a group."""
    tagged: list[tuple[str, object]] = []
    tagged.extend(("zip", x) for x in grp.zip_items)
    tagged.extend(("file", x) for x in grp.file_items)
    tagged.extend(("h5", x) for x in grp.h5_items)

    total = len(tagged)
    target = total
    if sample_rate < 1.0:
        target = min(target, max(1, int(round(total * sample_rate)))) if total > 0 else 0
    if max_images is not None and max_images > 0:
        target = min(target, max_images)

    if target < total:
        rng = random.Random(f"{grp.name}-{seed}")
        idx = sorted(rng.sample(range(total), target))
        tagged = [tagged[i] for i in idx]

    zip_sel: list[tuple[str, str]] = []
    file_sel: list[str] = []
    h5_sel: list[tuple[str, str, int]] = []
    for kind, item in tagged:
        if kind == "zip":
            zip_sel.append(item)  # type: ignore[arg-type]
        elif kind == "file":
            file_sel.append(item)  # type: ignore[arg-type]
        else:
            h5_sel.append(item)  # type: ignore[arg-type]
    return zip_sel, file_sel, h5_sel


def hash_discovered_group(
    grp: DiscoveredGroup,
    workers: int = 8,
    max_images: int | None = None,
    sample_rate: float = 1.0,
    seed: int = 0,
    zip_chunk_size: int = 512,
    file_chunk_size: int = 256,
    h5_chunk_size: int = 128,
) -> HashedGroup:
    """Hash all (or sampled) images in a discovered group using `ProcessPoolExecutor`."""
    zip_sel, file_sel, h5_sel = _subsample_discovered(grp, max_images, sample_rate, seed)

    # Group zip items by archive path and split into chunks
    by_zip: dict[str, list[str]] = {}
    for zp, mem in zip_sel:
        by_zip.setdefault(zp, []).append(mem)
    zip_tasks: list[tuple[str, list[str]]] = []
    for zp, mems in sorted(by_zip.items()):
        for i in range(0, len(mems), zip_chunk_size):
            zip_tasks.append((zp, mems[i:i + zip_chunk_size]))

    file_tasks: list[list[str]] = [
        file_sel[i:i + file_chunk_size] for i in range(0, len(file_sel), file_chunk_size)
    ]

    by_h5: dict[tuple[str, str], list[int]] = {}
    for hp, ds, idx in h5_sel:
        by_h5.setdefault((hp, ds), []).append(idx)
    h5_tasks: list[tuple[str, str, list[int]]] = []
    for (hp, ds), idxs in sorted(by_h5.items()):
        for i in range(0, len(idxs), h5_chunk_size):
            h5_tasks.append((hp, ds, idxs[i:i + h5_chunk_size]))

    all_ids: list[str] = []
    all_d: list[int] = []
    all_a: list[int] = []
    total_failed = 0

    def _consume(results: Iterable[tuple[list[str], list[int], list[int], int]]) -> None:
        nonlocal total_failed
        for ids, ds, as_, fail in results:
            all_ids.extend(ids)
            all_d.extend(ds)
            all_a.extend(as_)
            total_failed += fail

    n_tasks = len(zip_tasks) + len(file_tasks) + len(h5_tasks)
    if workers <= 1 or n_tasks <= 1:
        _consume(_hash_zip_chunk(t) for t in zip_tasks)
        _consume(_hash_file_chunk(t) for t in file_tasks)
        _consume(_hash_h5_chunk(t) for t in h5_tasks)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            if zip_tasks:
                _consume(pool.map(_hash_zip_chunk, zip_tasks))
            if file_tasks:
                _consume(pool.map(_hash_file_chunk, file_tasks))
            if h5_tasks:
                _consume(pool.map(_hash_h5_chunk, h5_tasks))

    return HashedGroup(
        name=grp.name,
        paths=list(grp.paths),
        ids=all_ids,
        dhash=np.array(all_d, dtype=np.uint64),
        ahash=np.array(all_a, dtype=np.uint64),
        discovered_images=grp.total_discovered,
        skipped_masks=grp.skipped_masks,
        failed_decodes=total_failed,
        skipped_archives=list(grp.skipped_archives),
    )


# ---------------------------------------------------------------------------
# Batched uint64 Hamming distance matcher
# ---------------------------------------------------------------------------

def match_hashed_groups(
    src: HashedGroup,
    held: HashedGroup,
    max_hamming: int = 6,
    batch_size: int = 512,
    heldout_chunk: int = 8192,
    max_examples: int = 20,
) -> dict:
    """Batched uint64 Hamming distance audit between one source group and one held-out group.

    A source image is flagged as a match if there exists at least one held-out image with
    `dhash_dist <= max_hamming` AND `ahash_dist <= max_hamming`.
    """
    n_src = len(src.dhash)
    n_held = len(held.dhash)
    if n_src == 0 or n_held == 0:
        return {
            "source_count": n_src,
            "heldout_count": n_held,
            "match_count": 0,
            "exact_match_count": 0,
            "overlap_rate_pct": 0.0,
            "exact_overlap_rate_pct": 0.0,
            "min_dhash_dist": None,
            "nearest_matches": [],
        }

    # For each source index, store its best match tuple: (combined, d_dist, a_dist, held_idx)
    best_per_src: dict[int, tuple[int, int, int, int]] = {}
    min_dhash_obs = 64

    for s0 in range(0, n_src, batch_size):
        s1 = min(s0 + batch_size, n_src)
        sd = src.dhash[s0:s1]
        sa = src.ahash[s0:s1]
        for h0 in range(0, n_held, heldout_chunk):
            h1 = min(h0 + heldout_chunk, n_held)
            hd = held.dhash[h0:h1]
            ha = held.ahash[h0:h1]

            dd = _popcount_u64(sd[:, None] ^ hd[None, :])  # [B, Hc] uint8
            chunk_min = int(dd.min())
            if chunk_min < min_dhash_obs:
                min_dhash_obs = chunk_min
            if chunk_min > max_hamming:
                continue

            rows, cols = np.nonzero(dd <= max_hamming)
            if rows.size == 0:
                continue
            da_cand = _popcount_u64(sa[rows] ^ ha[cols])
            keep = da_cand <= max_hamming
            if not np.any(keep):
                continue

            rows_k = rows[keep]
            cols_k = cols[keep]
            dd_k = dd[rows_k, cols_k]
            da_k = da_cand[keep]

            for r_i, c_i, d_val, a_val in zip(
                rows_k.tolist(), cols_k.tolist(), dd_k.tolist(), da_k.tolist()
            ):
                src_idx = s0 + r_i
                held_idx = h0 + c_i
                comb = d_val + a_val
                prev = best_per_src.get(src_idx)
                if prev is None or (comb, d_val, a_val) < (prev[0], prev[1], prev[2]):
                    best_per_src[src_idx] = (comb, d_val, a_val, held_idx)

    match_count = len(best_per_src)
    exact_count = sum(1 for (_, d_v, a_v, _) in best_per_src.values() if d_v == 0 and a_v == 0)

    ranked = sorted(best_per_src.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[1][2], kv[0]))
    examples = [
        {
            "source_id": src.ids[s_idx],
            "heldout_id": held.ids[h_idx],
            "dhash_dist": int(d_v),
            "ahash_dist": int(a_v),
            "combined_dist": int(comb),
        }
        for s_idx, (comb, d_v, a_v, h_idx) in ranked[:max_examples]
    ]

    return {
        "source_count": n_src,
        "heldout_count": n_held,
        "match_count": match_count,
        "exact_match_count": exact_count,
        "overlap_rate_pct": round(100.0 * match_count / float(n_src), 6),
        "exact_overlap_rate_pct": round(100.0 * exact_count / float(n_src), 6),
        "min_dhash_dist": int(min_dhash_obs),
        "nearest_matches": examples,
    }


def parse_named_specs(specs: Sequence[str]) -> dict[str, list[Path]]:
    """Parse CLI specs of form `[name=]path` into `{name: [Path, ...]}`."""
    groups: dict[str, list[Path]] = {}
    for spec in specs:
        if "=" in spec and not Path(spec).exists():
            name, raw_path = spec.split("=", 1)
            p = Path(raw_path)
            name = name.strip() or p.stem or p.name
        else:
            p = Path(spec)
            name = p.stem if p.suffix.lower() in (".zip", ".h5", ".hdf5") else p.name
        groups.setdefault(name, []).append(p)
    return groups


def audit_zero_leakage(
    sources: dict[str, list[Path]],
    heldout: dict[str, list[Path]],
    max_hamming: int = 6,
    exclude_masks: bool = True,
    workers: int = 8,
    max_per_source: int | None = None,
    max_per_heldout: int | None = None,
    sample_rate: float = 1.0,
    seed: int = 0,
    batch_size: int = 512,
    max_examples: int = 20,
) -> dict:
    """Run full or sampled cross-dataset zero-leakage audit and return JSON-serializable certificate."""
    t0 = time.time()

    src_hashed: dict[str, HashedGroup] = {}
    for name, paths in sources.items():
        disc = discover_group(name, paths, exclude_masks=exclude_masks)
        src_hashed[name] = hash_discovered_group(
            disc,
            workers=workers,
            max_images=max_per_source,
            sample_rate=sample_rate,
            seed=seed,
        )

    held_hashed: dict[str, HashedGroup] = {}
    for name, paths in heldout.items():
        disc = discover_group(name, paths, exclude_masks=exclude_masks)
        held_hashed[name] = hash_discovered_group(
            disc,
            workers=workers,
            max_images=max_per_heldout,
            sample_rate=sample_rate,
            seed=seed,
        )

    matrix: dict[str, dict[str, dict]] = {}
    source_meta: dict[str, dict] = {}
    heldout_meta: dict[str, dict] = {}

    for hname, hg in held_hashed.items():
        n_h = len(hg.ids)
        heldout_meta[hname] = {
            "paths": hg.paths,
            "discovered_images": hg.discovered_images,
            "hashed_images": n_h,
            "coverage_pct": round(100.0 * n_h / hg.discovered_images, 4) if hg.discovered_images > 0 else 0.0,
            "skipped_masks": hg.skipped_masks,
            "failed_decodes": hg.failed_decodes,
            "skipped_archives": hg.skipped_archives,
        }

    total_src_images = 0
    total_discovered_src = sum(sg.discovered_images for sg in src_hashed.values())
    total_held_images = sum(len(hg.ids) for hg in held_hashed.values())
    total_discovered_held = sum(hg.discovered_images for hg in held_hashed.values())
    total_failed_decodes = (
        sum(sg.failed_decodes for sg in src_hashed.values())
        + sum(hg.failed_decodes for hg in held_hashed.values())
    )
    total_skipped_archives = (
        sum(len(sg.skipped_archives) for sg in src_hashed.values())
        + sum(len(hg.skipped_archives) for hg in held_hashed.values())
    )
    total_matches_unique = 0
    total_exact_unique = 0

    for sname, sg in src_hashed.items():
        matrix[sname] = {}
        matched_src_ids: set[str] = set()
        exact_src_ids: set[str] = set()
        for hname, hg in held_hashed.items():
            cell = match_hashed_groups(
                sg,
                hg,
                max_hamming=max_hamming,
                batch_size=batch_size,
                max_examples=max_examples,
            )
            matrix[sname][hname] = cell
            # Track per-source union counts across held-out sets (exact when <= max_examples;
            # also compute exact union via re-checking matched source indices if needed)
            for ex in cell["nearest_matches"]:
                matched_src_ids.add(ex["source_id"])
                if ex["dhash_dist"] == 0 and ex["ahash_dist"] == 0:
                    exact_src_ids.add(ex["source_id"])

        # Sum cell match counts for conservative upper bound when matches exceed max_examples
        sum_cell_matches = sum(c["match_count"] for c in matrix[sname].values())
        sum_cell_exact = sum(c["exact_match_count"] for c in matrix[sname].values())
        s_matches = len(matched_src_ids) if sum_cell_matches <= max_examples else sum_cell_matches
        s_exact = len(exact_src_ids) if sum_cell_exact <= max_examples else sum_cell_exact
        n_s = len(sg.ids)
        total_src_images += n_s
        total_matches_unique += s_matches
        total_exact_unique += s_exact

        source_meta[sname] = {
            "paths": sg.paths,
            "discovered_images": sg.discovered_images,
            "hashed_images": n_s,
            "coverage_pct": round(100.0 * n_s / sg.discovered_images, 4) if sg.discovered_images > 0 else 0.0,
            "skipped_masks": sg.skipped_masks,
            "failed_decodes": sg.failed_decodes,
            "skipped_archives": sg.skipped_archives,
            "match_count": s_matches,
            "exact_match_count": s_exact,
            "overlap_rate_pct": round(100.0 * s_matches / max(n_s, 1), 6) if n_s > 0 else 0.0,
            "exact_overlap_rate_pct": round(100.0 * s_exact / max(n_s, 1), 6) if n_s > 0 else 0.0,
        }

    is_sampled = (
        sample_rate < 1.0
        or (max_per_source is not None and max_per_source > 0)
        or (max_per_heldout is not None and max_per_heldout > 0)
    )
    src_cov_pct = round(100.0 * total_src_images / total_discovered_src, 4) if total_discovered_src > 0 else 0.0
    held_cov_pct = round(100.0 * total_held_images / total_discovered_held, 4) if total_discovered_held > 0 else 0.0
    total_disc_all = total_discovered_src + total_discovered_held
    overall_cov_pct = (
        round(100.0 * (total_src_images + total_held_images) / total_disc_all, 4)
        if total_disc_all > 0
        else 0.0
    )

    has_incomplete_io = (
        total_skipped_archives > 0
        or total_failed_decodes > 0
        or total_src_images == 0
        or total_held_images == 0
    )
    has_partial_coverage = (
        is_sampled
        or total_src_images < total_discovered_src
        or total_held_images < total_discovered_held
    )

    # Strict certificate status: PASS_ZERO_LEAKAGE requires full non-sampled scan,
    # zero skipped archives, zero decode failures, non-empty groups, and zero matches/exact overlaps.
    if total_matches_unique > 0 or total_exact_unique > 0:
        status = "FAIL_OVERLAP_DETECTED"
        zero_leakage = False
    elif has_incomplete_io:
        status = "INCOMPLETE"
        zero_leakage = False
    elif has_partial_coverage:
        status = "PARTIAL_SCAN"
        zero_leakage = False
    else:
        status = "PASS_ZERO_LEAKAGE"
        zero_leakage = True

    return {
        "certificate_version": "1.1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.time() - t0, 2),
        "status": status,
        "scan_mode": "sampled" if is_sampled else "full",
        "config": {
            "max_hamming": max_hamming,
            "exclude_masks": exclude_masks,
            "workers": workers,
            "max_per_source": max_per_source,
            "max_per_heldout": max_per_heldout,
            "sample_rate": sample_rate,
            "seed": seed,
            "batch_size": batch_size,
            "max_examples": max_examples,
        },
        "summary": {
            "total_discovered_source_images": total_discovered_src,
            "total_discovered_heldout_images": total_discovered_held,
            "total_source_images": total_src_images,
            "total_heldout_images": total_held_images,
            "source_coverage_pct": src_cov_pct,
            "heldout_coverage_pct": held_cov_pct,
            "overall_coverage_pct": overall_cov_pct,
            "total_failed_decodes": total_failed_decodes,
            "total_skipped_archives": total_skipped_archives,
            "is_complete_scan": (not has_incomplete_io) and (not has_partial_coverage),
            "total_matches": total_matches_unique,
            "total_exact_matches": total_exact_unique,
            "overlap_rate_pct": round(100.0 * total_matches_unique / max(total_src_images, 1), 6)
            if total_src_images > 0
            else 0.0,
            "exact_overlap_rate_pct": round(100.0 * total_exact_unique / max(total_src_images, 1), 6)
            if total_src_images > 0
            else 0.0,
            "zero_leakage_verified": zero_leakage,
        },
        "sources": source_meta,
        "heldout": heldout_meta,
        "matrix": matrix,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        type=str,
        nargs="+",
        required=True,
        help="Source training paths (optional `name=path`), supporting .zip, .h5, or dirs.",
    )
    parser.add_argument(
        "--heldout",
        type=str,
        nargs="+",
        required=True,
        help="Held-out benchmark paths (optional `name=path`), supporting .zip, .h5, or dirs.",
    )
    parser.add_argument("--max-hamming", type=int, default=6, help="Max Hamming distance for BOTH dHash and aHash.")
    parser.add_argument(
        "--exclude-masks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip mask PNGs (ground_truth/, *_mask.png, Real-IAD sibling mask PNGs, HDF5 Masks/).",
    )
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    parser.add_argument("--max-per-source", type=int, default=None, help="Optional cap per source group (None = full).")
    parser.add_argument("--max-per-heldout", type=int, default=None, help="Optional cap per held-out group (None = full).")
    parser.add_argument("--sample-rate", type=float, default=1.0, help="Sampling fraction in (0, 1] (default 1.0 = full).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-examples", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True, help="Output JSON certificate path.")
    parser.add_argument(
        "--fail-on-overlap",
        action="store_true",
        help="Exit with code 1 if any overlap match is detected.",
    )
    parser.add_argument(
        "--strict-certificate",
        action="store_true",
        help="Exit with code 1 unless certificate status is strictly PASS_ZERO_LEAKAGE.",
    )
    args = parser.parse_args(argv)

    if not (0.0 < args.sample_rate <= 1.0):
        raise SystemExit("--sample-rate must be in (0, 1].")

    src_groups = parse_named_specs(args.sources)
    held_groups = parse_named_specs(args.heldout)

    cert = audit_zero_leakage(
        sources=src_groups,
        heldout=held_groups,
        max_hamming=args.max_hamming,
        exclude_masks=args.exclude_masks,
        workers=args.workers,
        max_per_source=args.max_per_source,
        max_per_heldout=args.max_per_heldout,
        sample_rate=args.sample_rate,
        seed=args.seed,
        batch_size=args.batch_size,
        max_examples=args.max_examples,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp_path.write_text(json.dumps(cert, indent=2, ensure_ascii=False))
    os.replace(tmp_path, args.out)

    s = cert["summary"]
    print(
        f"[zero-leakage-audit] status={cert['status']} mode={cert['scan_mode']} "
        f"coverage={s['overall_coverage_pct']:.2f}% "
        f"(src={s['total_source_images']}/{s['total_discovered_source_images']}, "
        f"held={s['total_heldout_images']}/{s['total_discovered_heldout_images']}) "
        f"skipped_archives={s['total_skipped_archives']} failed_decodes={s['total_failed_decodes']} "
        f"matches={s['total_matches']} exact={s['total_exact_matches']} "
        f"overlap={s['overlap_rate_pct']:.4f}% elapsed={cert['elapsed_s']}s -> {args.out}"
    )
    if args.strict_certificate and cert["status"] != "PASS_ZERO_LEAKAGE":
        return 1
    if args.fail_on_overlap and (s["total_matches"] > 0 or s["total_exact_matches"] > 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
