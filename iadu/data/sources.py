"""Loaders for public IAD datasets in their native layouts.

Each loader returns a flat list of `Sample`s; nothing is copied. Layouts:
- MVTec-style (MVTec AD, MVTec AD 2 public splits, MPDD, BTAD, ...):
    <root>/<category>/{train/good, test/<defect>, ground_truth/<defect>/<name>_mask.png}
- VisA: <root>/<category>/Data/{Images,Masks}/{Normal,Anomaly}/ with split_csv/1cls.csv
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".JPG", ".PNG"}


@dataclass
class Sample:
    dataset: str
    category: str
    split: str             # "train" | "test"
    image: str
    label: int             # 0 normal, 1 anomalous
    mask: str | None       # None for normal images (all-zero mask)
    defect: str            # "good" for normal


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix in IMG_EXT) if folder.is_dir() else []


def _find_mask(gt_dir: Path, image: Path) -> Path | None:
    for cand in (gt_dir / f"{image.stem}_mask.png", gt_dir / f"{image.stem}.png", gt_dir / image.name,
                 gt_dir / f"{image.stem}_mask{image.suffix}"):
        if cand.exists():
            return cand
    return None


def load_mvtec_style(root: str | Path, dataset: str, categories: list[str] | None = None) -> list[Sample]:
    root = Path(root)
    cats = categories or sorted(p.name for p in root.iterdir() if (p / "test").is_dir())
    out: list[Sample] = []
    for cat in cats:
        for img in _images(root / cat / "train" / "good"):
            out.append(Sample(dataset, cat, "train", str(img), 0, None, "good"))
        for defect_dir in sorted(p for p in (root / cat / "test").iterdir() if p.is_dir()):
            defect = defect_dir.name
            for img in _images(defect_dir):
                if defect in ("good", "ok"):
                    out.append(Sample(dataset, cat, "test", str(img), 0, None, "good"))
                    continue
                mask = _find_mask(root / cat / "ground_truth" / defect, img)
                out.append(Sample(dataset, cat, "test", str(img), 1, str(mask) if mask else None, defect))
    return out


def load_visa(root: str | Path, categories: list[str] | None = None) -> list[Sample]:
    root = Path(root)
    split_csv = root / "split_csv" / "1cls.csv"
    out: list[Sample] = []
    with split_csv.open() as handle:
        for row in csv.DictReader(handle):
            cat = row["object"]
            if categories and cat not in categories:
                continue
            label = 0 if row["label"] == "normal" else 1
            mask = str(root / row["mask"]) if label and row.get("mask") else None
            out.append(Sample("visa", cat, row["split"], str(root / row["image"]), label, mask,
                              "good" if label == 0 else "anomaly"))
    return out
