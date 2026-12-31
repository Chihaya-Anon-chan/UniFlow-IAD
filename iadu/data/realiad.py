"""Zero-unpacking Real-IAD (1024px) dataset loader for FIXPOINT training.

Reads images and pixel masks directly from `realiad_1024/<category>.zip` + `realiad_jsons.zip`
using per-process cached ZipFile handles (zero shared storage inode pressure, instant startup).
Pairs every query with same-viewpoint (`C1..C5`) normal references from the same category.
"""

from __future__ import annotations

import io
import json
import random
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


_CAM_RE = re.compile(r"_(C\d+)_")


def extract_camera_view(path_str: str) -> str:
    m = _CAM_RE.search(path_str)
    return m.group(1) if m else "C0"


@dataclass(frozen=True)
class RealIADItem:
    category: str
    zip_path: str
    image_member: str
    mask_member: str | None
    is_anomaly: bool
    anomaly_class: str
    camera_view: str


class RealIADZipDataset:
    """Samples balanced (normal / anomalous) queries with same-viewpoint normal references."""

    def __init__(
        self,
        root: str | Path,
        categories: list[str] | None = None,
        exclude_categories: set[str] | list[str] | tuple[str, ...] | None = None,
        k_shot: int = 1,
        anomaly_ratio: float = 0.65,
        seed: int = 0,
    ) -> None:
        self.root = Path(root)
        self.k_shot = k_shot
        self.anomaly_ratio = anomaly_ratio
        self.rng = random.Random(seed)
        self._zips: dict[str, zipfile.ZipFile] = {}

        zip_dir = self.root / "realiad_1024"
        available_zips = {p.stem: p for p in sorted(zip_dir.glob("*.zip"))}
        excl = {str(c).strip().lower() for c in (exclude_categories or ())}
        if categories is not None:
            cats = [c for c in categories if c in available_zips and c.strip().lower() not in excl]
        else:
            cats = [c for c in sorted(available_zips) if c.strip().lower() not in excl]
        if not cats:
            raise FileNotFoundError(f"No Real-IAD .zip archives found in {zip_dir}")

        self.categories = cats
        self.normals: list[RealIADItem] = []
        self.anomalies: list[RealIADItem] = []
        self.ref_pool: dict[tuple[str, str], list[RealIADItem]] = {}
        self.cat_ref_pool: dict[str, list[RealIADItem]] = {}

        jsons_zip = self.root / "realiad_jsons.zip"
        with zipfile.ZipFile(jsons_zip) as jzf:
            for cat in cats:
                jname = f"realiad_jsons/{cat}.json"
                if jname not in jzf.namelist():
                    continue
                meta = json.loads(jzf.read(jname))
                zpath = str(available_zips[cat])
                # Verify archive is valid & build fast member set
                try:
                    with zipfile.ZipFile(zpath) as czf:
                        members = set(czf.namelist())
                except zipfile.BadZipFile:
                    continue

                for split_key in ("train", "test"):
                    for rec in meta.get(split_key, []):
                        img_rel = f"{cat}/{rec['image_path']}"
                        if img_rel not in members:
                            continue
                        mask_rel = f"{cat}/{rec['mask_path']}" if rec.get("mask_path") else None
                        if mask_rel is not None and mask_rel not in members:
                            mask_rel = None
                        anom_cls = str(rec.get("anomaly_class", "OK"))
                        is_true_ok = (anom_cls == "OK") and ("/OK/" in img_rel) and (mask_rel is None)
                        is_anom = (anom_cls != "OK") and (mask_rel is not None)
                        if not (is_true_ok or is_anom):
                            # Skip unmasked camera views of NG physical parts so normals/refs stay 100% clean
                            continue
                        view = extract_camera_view(img_rel)
                        item = RealIADItem(
                            category=cat,
                            zip_path=zpath,
                            image_member=img_rel,
                            mask_member=mask_rel,
                            is_anomaly=is_anom,
                            anomaly_class=anom_cls,
                            camera_view=view,
                        )
                        if is_anom:
                            self.anomalies.append(item)
                        else:
                            self.normals.append(item)
                            self.ref_pool.setdefault((cat, view), []).append(item)
                            self.cat_ref_pool.setdefault(cat, []).append(item)

        # Keep only items whose category has at least k_shot + 1 normal references
        self.normals = [x for x in self.normals if len(self.cat_ref_pool.get(x.category, [])) > k_shot]
        self.anomalies = [x for x in self.anomalies if len(self.cat_ref_pool.get(x.category, [])) >= k_shot]

    def _get_zip(self, zip_path: str) -> zipfile.ZipFile:
        zf = self._zips.get(zip_path)
        if zf is None:
            zf = zipfile.ZipFile(zip_path)
            self._zips[zip_path] = zf
        return zf

    def _read_pil(self, zip_path: str, member: str, mode: str = "RGB") -> Image.Image:
        data = self._get_zip(zip_path).read(member)
        with Image.open(io.BytesIO(data)) as im:
            return im.convert(mode)

    def sample_episode(self, rng: random.Random | None = None) -> dict:
        r = rng or self.rng
        pick_anom = bool(self.anomalies) and (not self.normals or r.random() < self.anomaly_ratio)
        item = r.choice(self.anomalies if pick_anom else self.normals)

        same_view = self.ref_pool.get((item.category, item.camera_view), [])
        candidates = [c for c in same_view if c.image_member != item.image_member]
        if len(candidates) < self.k_shot:
            candidates = [c for c in self.cat_ref_pool[item.category] if c.image_member != item.image_member]
        refs = r.sample(candidates, self.k_shot)

        q_img = self._read_pil(item.zip_path, item.image_member, "RGB")
        ref_imgs = [self._read_pil(c.zip_path, c.image_member, "RGB") for c in refs]
        if item.mask_member is not None:
            m_pil = self._read_pil(item.zip_path, item.mask_member, "L")
            mask = (np.asarray(m_pil) > 0).astype(np.float32)
        else:
            mask = np.zeros((q_img.height, q_img.width), dtype=np.float32)

        return {
            "query_img": q_img,
            "ref_imgs": ref_imgs,
            "mask": mask,
            "is_anomaly": item.is_anomaly,
            "category": item.category,
            "anomaly_class": item.anomaly_class,
            "image_member": item.image_member,
        }

    def close(self) -> None:
        for zf in self._zips.values():
            zf.close()
        self._zips.clear()
