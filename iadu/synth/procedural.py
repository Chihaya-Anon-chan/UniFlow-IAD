"""Route C of the synthesis engine: procedural defects on real normal images.

Every generator returns the edited image, an exact instance mask, and a spec
whose fields are known by construction (type, geometry, color shift, ...), so
the text compiler can state them without any model in the loop. Defects are
restricted to a foreground mask when one is given (objects), and blended with
soft alpha so edges look like material changes rather than stickers.

Kinds: scratch, crack, stain, hole, contamination, texture (Perlin), transplant
(real defect patch from another record, Poisson-blended).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class ProceduralDefect:
    image: np.ndarray            # HxWx3 uint8, edited
    mask: np.ndarray             # HxW bool, exact changed region
    spec: dict = field(default_factory=dict)


def _perlin(shape: tuple[int, int], scale: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth value-noise in [0,1] (bicubic-upsampled random grid; adequate for blob shapes)."""
    gh, gw = max(2, shape[0] // scale), max(2, shape[1] // scale)
    grid = rng.random((gh, gw)).astype(np.float32)
    return cv2.resize(grid, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def _pick_center(fg: np.ndarray, rng: np.random.Generator, margin: int) -> tuple[int, int]:
    h, w = fg.shape
    ys, xs = np.nonzero(fg[margin:h - margin, margin:w - margin])
    if len(ys) == 0:
        return h // 2, w // 2
    i = rng.integers(len(ys))
    return int(ys[i]) + margin, int(xs[i]) + margin


def _blend(image: np.ndarray, color: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = alpha[..., None].astype(np.float32)
    return (image.astype(np.float32) * (1 - a) + color.astype(np.float32) * a).clip(0, 255).astype(np.uint8)


def _local_tone(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean color under the mask, used to pick darker / lighter defect colors that fit the surface."""
    if mask.any():
        return image[mask].mean(0)
    return image.reshape(-1, 3).mean(0)


def _geometry(mask: np.ndarray) -> dict:
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    if len(ys) == 0:
        return {"area_ratio": 0.0}
    return {"bbox_xyxy": [xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h],
            "centroid_xy": [xs.mean() / w, ys.mean() / h], "area_ratio": float(mask.mean())}


def scratch(img, fg, rng) -> ProceduralDefect:
    h, w = img.shape[:2]
    cy, cx = _pick_center(fg, rng, margin=max(4, h // 16))
    length = rng.uniform(0.08, 0.35) * min(h, w)
    angle = rng.uniform(0, math.pi)
    bend = rng.uniform(-0.3, 0.3)
    pts = []
    for t in np.linspace(-0.5, 0.5, 24):
        a = angle + bend * t
        pts.append((cx + t * length * math.cos(a), cy + t * length * math.sin(a) + bend * 10 * t * t))
    width = int(rng.integers(1, max(2, h // 128) + 2))
    m = np.zeros((h, w), np.uint8)
    cv2.polylines(m, [np.round(pts).astype(np.int32)], False, 255, width, cv2.LINE_AA)
    mask = (m > 64) & fg
    tone = _local_tone(img, mask)
    bright = rng.random() < 0.5
    color = np.clip(tone + (rng.uniform(40, 110) if bright else -rng.uniform(40, 110)), 0, 255)
    alpha = cv2.GaussianBlur(m.astype(np.float32) / 255, (3, 3), 0) * rng.uniform(0.6, 0.95) * fg
    out = _blend(img, np.broadcast_to(color, img.shape), alpha)
    return ProceduralDefect(out, mask, {"kind": "scratch", "brightness": "lighter" if bright else "darker",
                                        "width_px": width, "length_ratio": length / min(h, w), **_geometry(mask)})


def crack(img, fg, rng) -> ProceduralDefect:
    h, w = img.shape[:2]
    cy, cx = _pick_center(fg, rng, margin=max(4, h // 16))
    m = np.zeros((h, w), np.uint8)
    branches = [(cx, cy, rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 0.2) * min(h, w))]
    n_branch = 0
    while branches and n_branch < 6:
        x, y, a, length = branches.pop()
        n_branch += 1
        steps = int(length / 3)
        for _ in range(steps):
            a += rng.normal(0, 0.35)
            nx, ny = x + 3 * math.cos(a), y + 3 * math.sin(a)
            cv2.line(m, (int(x), int(y)), (int(nx), int(ny)), 255, int(rng.integers(1, 3)), cv2.LINE_AA)
            x, y = nx, ny
            if rng.random() < 0.04:
                branches.append((x, y, a + rng.choice([-1, 1]) * rng.uniform(0.4, 1.0), length * 0.5))
    mask = (m > 64) & fg
    tone = _local_tone(img, mask)
    color = np.clip(tone * rng.uniform(0.15, 0.5), 0, 255)
    alpha = cv2.GaussianBlur(m.astype(np.float32) / 255, (3, 3), 0) * fg
    out = _blend(img, np.broadcast_to(color, img.shape), alpha)
    return ProceduralDefect(out, mask, {"kind": "crack", "branches": n_branch, **_geometry(mask)})


def stain(img, fg, rng) -> ProceduralDefect:
    h, w = img.shape[:2]
    cy, cx = _pick_center(fg, rng, margin=max(8, h // 10))
    r = rng.uniform(0.02, 0.1) * min(h, w)
    yy, xx = np.mgrid[:h, :w]
    noise = _perlin((h, w), max(4, int(r / 2)), rng)
    dist = np.sqrt(((yy - cy) / r) ** 2 + ((xx - cx) / (r * rng.uniform(0.6, 1.6))) ** 2)
    field_ = (1 - dist) + 0.5 * (noise - 0.5)
    mask = (field_ > 0) & fg
    tone = _local_tone(img, mask)
    shift = rng.normal(0, 40, 3) + (-rng.uniform(30, 90) if rng.random() < 0.7 else rng.uniform(20, 60))
    color = np.clip(tone + shift, 0, 255)
    alpha = np.clip(field_ * 3, 0, 1) * rng.uniform(0.5, 0.9) * fg
    out = _blend(img, np.broadcast_to(color, img.shape), alpha)
    return ProceduralDefect(out, mask, {"kind": "stain", "color_shift_rgb": shift.round(1).tolist(), **_geometry(mask)})


def hole(img, fg, rng) -> ProceduralDefect:
    h, w = img.shape[:2]
    cy, cx = _pick_center(fg, rng, margin=max(8, h // 10))
    r = rng.uniform(0.01, 0.05) * min(h, w)
    pts = []
    for k in range(16):
        a = 2 * math.pi * k / 16
        rr = r * rng.uniform(0.7, 1.3)
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 255)
    mask = (m > 0) & fg
    dark = np.clip(_local_tone(img, mask) * rng.uniform(0.05, 0.3), 0, 255)
    rim = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=2) > 0
    alpha_hole = cv2.GaussianBlur(m.astype(np.float32) / 255, (5, 5), 0) * fg
    out = _blend(img, np.broadcast_to(dark, img.shape), alpha_hole)
    lighter = np.clip(_local_tone(img, mask) + 40, 0, 255)
    out = _blend(out, np.broadcast_to(lighter, img.shape), (rim & ~mask & fg) * 0.35)
    mask = ((alpha_hole > 0.05) | (rim & fg) | mask) & fg
    return ProceduralDefect(out, mask, {"kind": "hole", "radius_ratio": r / min(h, w), **_geometry(mask)})


def texture(img, fg, rng) -> ProceduralDefect:
    """Perlin-shaped region whose texture is replaced by a shifted / rotated copy of the image itself."""
    h, w = img.shape[:2]
    noise = _perlin((h, w), int(rng.integers(16, 64)), rng)
    thr = np.quantile(noise[fg] if fg.any() else noise, rng.uniform(0.95, 0.995))
    mask = (noise > thr) & fg
    if not mask.any():
        return stain(img, fg, rng)
    k = int(rng.integers(1, 4))
    donor = np.rot90(img, k).copy()
    donor = cv2.resize(donor, (w, h))
    donor = cv2.convertScaleAbs(donor, alpha=rng.uniform(0.7, 1.3), beta=rng.uniform(-30, 30))
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (7, 7), 0) * fg
    out = _blend(img, donor, alpha)
    mask = (alpha > 0.05) & fg
    return ProceduralDefect(out, mask, {"kind": "texture_anomaly", **_geometry(mask)})


def transplant(img, fg, rng, patch: np.ndarray, patch_mask: np.ndarray, source: dict) -> ProceduralDefect:
    """Poisson-blend a real defect (patch + its mask, cropped) at a random foreground location."""
    h, w = img.shape[:2]
    scale = rng.uniform(0.6, 1.4)
    ph, pw = patch_mask.shape
    nh, nw = max(4, int(ph * scale)), max(4, int(pw * scale))
    if nh >= h - 4 or nw >= w - 4:
        nh, nw = min(nh, h // 3), min(nw, w // 3)
    patch = cv2.resize(patch, (nw, nh))
    pm = cv2.resize(patch_mask.astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_NEAREST)
    cy, cx = _pick_center(fg, rng, margin=max(nh, nw) // 2 + 2)
    try:
        blended = cv2.seamlessClone(patch, img, pm, (cx, cy), cv2.NORMAL_CLONE)
    except cv2.error:
        return stain(img, fg, rng)
    mask = np.zeros((h, w), bool)
    y0, x0 = cy - nh // 2, cx - nw // 2
    mask[max(0, y0):y0 + nh, max(0, x0):x0 + nw] = (pm > 0)[max(0, -y0):, max(0, -x0):][: h - max(0, y0), : w - max(0, x0)]
    mask = mask & fg
    if not mask.any():
        return stain(img, fg, rng)
    out = np.where(mask[..., None], blended, img)
    return ProceduralDefect(out, mask, {"kind": "transplant", "source": source, "scale": scale,
                                        **_geometry(mask)})


GENERATORS = {"scratch": scratch, "crack": crack, "stain": stain, "hole": hole, "texture": texture}


def generate(img: np.ndarray, fg: np.ndarray | None, rng: np.random.Generator, kind: str | None = None) -> ProceduralDefect:
    fg = np.ones(img.shape[:2], bool) if fg is None else fg
    kind = kind or rng.choice(list(GENERATORS))
    return GENERATORS[kind](img, fg, rng)
