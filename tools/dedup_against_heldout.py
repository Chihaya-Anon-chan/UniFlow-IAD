#!/usr/bin/env python3
"""Audit training candidate images against held-out datasets using perceptual hashes (dHash + aHash).

Produces an auditable JSON report listing exact or near-duplicate matches (Hamming distance <= thr)
so that no image from MVTec AD / VisA / MVTec LOCO / GoodsAD / MMAD (or hidden repackagings)
can leak into training or model selection.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def iter_images(roots: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if root.is_file() and root.suffix.lower() in IMAGE_EXTS:
            files.append(root)
        elif root.is_dir():
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    files.append(p)
    return files


def compute_hashes(path: Path) -> tuple[str, int, int] | None:
    """Return (path_str, dhash_64, ahash_64) or None if unreadable."""
    try:
        with Image.open(path) as im:
            gray = im.convert("L")
            # 64-bit dHash (9x8 horizontal gradient)
            g_d = np.asarray(gray.resize((9, 8), Image.BILINEAR), dtype=np.int16)
            diff_d = (g_d[:, 1:] > g_d[:, :-1]).reshape(-1)
            dhash = int(np.packbits(diff_d).view(">u8")[0])
            # 64-bit aHash (8x8 mean threshold)
            g_a = np.asarray(gray.resize((8, 8), Image.BILINEAR), dtype=np.float32)
            diff_a = (g_a >= g_a.mean()).reshape(-1)
            ahash = int(np.packbits(diff_a).view(">u8")[0])
            return str(path), dhash, ahash
    except Exception:
        return None


def _popcount_u64(arr: np.ndarray) -> np.ndarray:
    """Vectorized bit-count for uint64 arrays."""
    x = arr.copy()
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8)


def hash_paths(paths: list[Path], workers: int = 16) -> tuple[list[str], np.ndarray, np.ndarray]:
    out_paths, d_list, a_list = [], [], []
    with ThreadPoolExecutor(workers) as pool:
        for res in pool.map(compute_hashes, paths):
            if res is not None:
                out_paths.append(res[0])
                d_list.append(res[1])
                a_list.append(res[2])
    return (
        out_paths,
        np.array(d_list, dtype=np.uint64),
        np.array(a_list, dtype=np.uint64),
    )


def find_near_duplicates(
    heldout_paths: list[str],
    heldout_d: np.ndarray,
    heldout_a: np.ndarray,
    cand_paths: list[str],
    cand_d: np.ndarray,
    cand_a: np.ndarray,
    max_hamming: int = 6,
) -> list[dict]:
    """Flag candidate images whose dHash AND aHash are both within `max_hamming` of any held-out image."""
    if len(heldout_d) == 0 or len(cand_d) == 0:
        return []
    matches: list[dict] = []
    for i in range(len(cand_d)):
        dd = _popcount_u64(heldout_d ^ cand_d[i])
        min_d = int(dd.min())
        if min_d <= max_hamming:
            da = _popcount_u64(heldout_a ^ cand_a[i])
            both = np.flatnonzero((dd <= max_hamming) & (da <= max_hamming))
            if both.size > 0:
                best = int(both[np.argmin(dd[both] + da[both])])
                matches.append({
                    "candidate": cand_paths[i],
                    "heldout_match": heldout_paths[best],
                    "dhash_dist": int(dd[best]),
                    "ahash_dist": int(da[best]),
                })
    return matches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout", type=Path, nargs="+", required=True, help="Held-out dataset dirs")
    parser.add_argument("--candidates", type=Path, nargs="+", required=True, help="Candidate training dirs")
    parser.add_argument("--max-hamming", type=int, default=6)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    h_files = iter_images(args.heldout)
    c_files = iter_images(args.candidates)
    h_paths, h_d, h_a = hash_paths(h_files, workers=args.workers)
    c_paths, c_d, c_a = hash_paths(c_files, workers=args.workers)
    matches = find_near_duplicates(h_paths, h_d, h_a, c_paths, c_d, c_a, max_hamming=args.max_hamming)

    report = {
        "heldout_count": len(h_paths),
        "candidate_count": len(c_paths),
        "max_hamming": args.max_hamming,
        "flagged_count": len(matches),
        "flagged": matches,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[dedup] heldout={len(h_paths)} candidates={len(c_paths)} flagged={len(matches)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
