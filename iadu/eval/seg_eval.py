"""Category-wise zero/few-shot anomaly segmentation evaluation.

For each category and seed, K reference normals are drawn from the category's
train/good images (K=0 allowed). Every test image is scored by `score_fn`,
which returns an anomaly map at the evaluation resolution. Metrics are computed
per category and macro-averaged; seeds are reported as mean and std.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from iadu.data.sources import Sample
from iadu.eval.seg_metrics import category_metrics


def load_image(path: str, size: int) -> torch.Tensor:
    with Image.open(path) as im:
        img = im.convert("RGB").resize((size, size), Image.BICUBIC)
        arr = np.array(img, copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


def load_mask(path: str | None, size: int) -> np.ndarray:
    if path is None:
        return np.zeros((size, size), dtype=bool)
    with Image.open(path) as im:
        m = im.convert("L").resize((size, size), Image.NEAREST)
        return np.asarray(m) > 0


ScoreFn = Callable[[torch.Tensor, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor | None]]
# score_fn(query [B,3,S,S] in [0,1], refs [B,K,3,S,S] or None) -> (maps [B,S,S], image_scores [B] or None)


def evaluate(samples: list[Sample], score_fn: ScoreFn, k_shot: int, seeds: list[int], size: int = 518,
             eval_size: int = 256, batch_size: int = 16, out_json: str | Path | None = None,
             device: str = "cuda") -> dict:
    by_cat: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        by_cat[s.category].append(s)
    results: dict[str, dict[int, dict[str, float]]] = {}
    for cat, items in sorted(by_cat.items()):
        train = [s for s in items if s.split == "train" and s.label == 0]
        test = [s for s in items if s.split == "test"]
        results[cat] = {}
        for seed in seeds:
            refs = None
            if k_shot > 0:
                picked = random.Random(f"{cat}-{seed}").sample(train, k_shot)
                refs = torch.stack([load_image(s.image, size) for s in picked])[None].to(device)
            maps, img_scores = [], []
            for start in range(0, len(test), batch_size):
                chunk = test[start:start + batch_size]
                q = torch.stack([load_image(s.image, size) for s in chunk]).to(device)
                r = refs.expand(len(chunk), -1, -1, -1, -1) if refs is not None else None
                with torch.no_grad():
                    m, sc = score_fn(q, r)
                m = F.interpolate(m[:, None].float(), size=(eval_size, eval_size), mode="bilinear", align_corners=False)[:, 0]
                maps.append(m.cpu().numpy())
                img_scores.append(sc.float().cpu().numpy() if sc is not None else m.flatten(1).amax(1).cpu().numpy())
            maps = np.concatenate(maps)
            labels = np.array([s.label for s in test])
            masks = np.stack([load_mask(s.mask, eval_size) for s in test])
            results[cat][seed] = category_metrics(labels, masks, maps, np.concatenate(img_scores))
    summary = summarize(results)
    if out_json:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"k_shot": k_shot, "seeds": seeds, "per_category": results,
                                     "summary": summary}, indent=1))
    return summary


def summarize(results: dict[str, dict[int, dict[str, float]]]) -> dict[str, dict[str, float]]:
    metrics = sorted({m for per_seed in results.values() for r in per_seed.values() for m in r})
    seeds = sorted({s for per_seed in results.values() for s in per_seed})
    out = {}
    for m in metrics:
        per_seed = [np.nanmean([results[c][s][m] for c in results if m in results[c][s]]) for s in seeds]
        out[m] = {"mean": float(np.mean(per_seed)), "std": float(np.std(per_seed))}
    return out
