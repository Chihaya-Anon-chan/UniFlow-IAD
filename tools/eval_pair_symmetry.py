#!/usr/bin/env python3
"""Paired raw CGF prompt controls on eight fixed held-out categories."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import fcntl
from itertools import zip_longest
import json
import os
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch

from iadu.eval.seg_metrics import image_metrics, pixel_metrics
from iadu.fixpoint.fast_cgf import compute_cgf_batched, topk_image_score
from iadu.fixpoint.sensenova_adapter import DEFAULT_PROMPT_KEEP, SenseNovaFixpointAdapter
from tools.eval_heldout_suite import (
    DEFAULT_PROMPT_NORM,
    HELD_OUT_ZIPS,
    ZipImageStore,
    ZipSample,
    _macro_average,
    _upsample_2d,
    assert_heldout_final_allowed,
    load_heldout_zip,
    load_peft_or_s1_checkpoint,
    sample_nested_references,
)
from tools.eval_p2_cgf_matched_ref import (
    DEFAULT_MODEL_DIR,
    DEFAULT_PEFT_ADAPTER,
    DEFAULT_SENSENOVA_REPO,
    _atomic_write_json,
    _DATA_ROOT,
)

CATEGORIES = (
    ("mvtec_ad", "bottle"),
    ("mvtec_ad", "cable"),
    ("mvtec_ad", "wood"),
    ("visa", "candle"),
    ("visa", "cashew"),
    ("visa", "pcb1"),
    ("mvtec_loco", "breakfast_box"),
    ("mvtec_loco", "juice_bottle"),
)
SEED = 0
K_SHOT = 4
NORMAL_LIMIT = 8
ANOMALY_LIMIT = 16
TIMES = (0.25, 0.45, 0.65)
NUM_NOISE = 2
TARGET_PIXELS = 512 * 512
EVAL_SIZE = 256
TOPK_FRAC = 0.005


@dataclass(frozen=True)
class PromptPair:
    repair: str
    keep: str
    drop_keep_refs: bool = False


_MINIMAL = "Reconstruct the last image, {} any surface defects while preserving all other visual details."
_CONDITIONAL = "Reconstruct the last image. If a defect is present, {}. Otherwise, reproduce the image unchanged."
PAIRS = {
    "original_asymmetric": PromptPair(DEFAULT_PROMPT_NORM, DEFAULT_PROMPT_KEEP, True),
    "original_matched": PromptPair(DEFAULT_PROMPT_NORM, DEFAULT_PROMPT_KEEP),
    "minimal_verb_matched": PromptPair(_MINIMAL.format("removing"), _MINIMAL.format("retaining")),
    "conditional_matched": PromptPair(
        _CONDITIONAL.format("restore the defective region to its normal appearance"),
        _CONDITIONAL.format("preserve the defective region in its original appearance"),
    ),
}


def experiment_config(data_root: Path) -> dict[str, Any]:
    return {
        "version": 1,
        "data_root": str(data_root.resolve()),
        "models": {
            key: str(data_root.resolve() / path.relative_to(_DATA_ROOT))
            for key, path in (
                ("model", DEFAULT_MODEL_DIR),
                ("repo", DEFAULT_SENSENOVA_REPO),
                ("peft", DEFAULT_PEFT_ADAPTER),
            )
        },
        "categories": [list(pair) for pair in CATEGORIES],
        "prompt_pairs": {key: asdict(pair) for key, pair in PAIRS.items()},
        "reference_seed": SEED,
        "reference_count": K_SHOT,
        "max_normal": NORMAL_LIMIT,
        "max_anomalous": ANOMALY_LIMIT,
        "selection": "shuffle within defect type, then round robin; LOCO 8 logical and 8 structural",
        "noise_seed": "reference_seed * 100000 + index in original category test order",
        "time_grid": list(TIMES),
        "noises_per_time": NUM_NOISE,
        "target_pixels": TARGET_PIXELS,
        "eval_size": EVAL_SIZE,
        "topk_fraction": TOPK_FRAC,
    }


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_or_write(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        if read_json(path) != payload:
            raise ValueError(f"Saved evaluation inputs differ from the requested inputs: {path}")
    else:
        _atomic_write_json(path, payload)


def build_plan(
    rows: Sequence[ZipSample], dataset: str, category: str
) -> tuple[list[ZipSample], list[tuple[int, ZipSample]]]:
    refs = sample_nested_references(
        [row for row in rows if row.split == "train" and row.label == 0],
        dataset, category, SEED, K_SHOT,
    )
    test_samples = [row for row in rows if row.split == "test"]
    rng = random.Random(f"pair-symmetry-{dataset}-{category}-{SEED}")
    normal: list[int] = []
    defects: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(test_samples):
        if row.label == 0:
            normal.append(idx)
        else:
            defects[row.defect].append(idx)
    rng.shuffle(normal)
    types = sorted(defects)
    rng.shuffle(types)
    for defect in types:
        rng.shuffle(defects[defect])
    anomalous = [
        idx
        for round_indices in zip_longest(*(defects[defect] for defect in types))
        for idx in round_indices
        if idx is not None
    ][:ANOMALY_LIMIT]
    chosen = [(idx, test_samples[idx]) for idx in sorted(normal[:NORMAL_LIMIT] + anomalous)]
    if len(refs) != K_SHOT or len(normal) < NORMAL_LIMIT or len(anomalous) != ANOMALY_LIMIT:
        raise ValueError(f"Insufficient samples for locked design: {dataset}/{category}")
    for _, row in chosen:
        if row.label and not row.mask_members:
            raise FileNotFoundError(f"Missing anomaly mask: {row.zip_path}::{row.image_member}")
    return refs, chosen


def score_pairs(
    adapter: SenseNovaFixpointAdapter, query: Image.Image, refs: Sequence[Image.Image], seed: int
) -> np.ndarray:
    maps = []
    for pair in PAIRS.values():
        result = compute_cgf_batched(
            adapter,
            query_img=query,
            ref_imgs=refs,
            prompt_norm=pair.repair,
            prompt_keep=pair.keep,
            same_weight_keep=True,
            disable_adapter_for_null=False,
            null_drop_refs=pair.drop_keep_refs,
            t_grid_sn=TIMES,
            num_noise=NUM_NOISE,
            init_mode="interpolated",
            target_pixels=TARGET_PIXELS,
            seed=seed,
            topk_frac=TOPK_FRAC,
        )
        maps.append(_upsample_2d(result.anomaly_map, EVAL_SIZE))
    return np.stack(maps).astype(np.float32, copy=False)


def category_metrics(labels: np.ndarray, masks: np.ndarray, maps: np.ndarray) -> dict[str, float]:
    topk = topk_image_score(maps, frac=TOPK_FRAC)
    anomalous = labels == 1
    fg = masks[anomalous]
    anomaly_maps = maps[anomalous]
    # Give every anomalous image the same weight regardless of mask area.
    mean_fg = float(np.mean([row[mask].mean() for row, mask in zip(anomaly_maps, fg)]))
    mean_bg = float(np.mean([row[~mask].mean() for row, mask in zip(anomaly_maps, fg)]))
    return {
        **image_metrics(labels, topk),
        **pixel_metrics(masks, maps),
        "normal_mean_cgf": float(maps[~anomalous].mean()),
        "normal_topk_cgf": float(topk[~anomalous].mean()),
        "anomalous_foreground_mean_cgf": mean_fg,
        "anomalous_background_mean_cgf": mean_bg,
        "anomalous_fg_bg_ratio": mean_fg / max(mean_bg, 1e-12),
    }


def load_adapter(config: dict[str, Any]) -> SenseNovaFixpointAdapter:
    paths = {key: Path(path) for key, path in config["models"].items()}
    adapter = SenseNovaFixpointAdapter(paths["model"], paths["repo"], device="cuda", dtype=torch.bfloat16)
    _, load_meta = load_peft_or_s1_checkpoint(
        adapter, ckpt_dir=None, device="cuda", peft_adapter=paths["peft"], merge_peft=True,
    )
    if not load_meta["merged_peft"]:
        raise RuntimeError(f"Expected merged s15 PEFT weights: {load_meta}")
    return adapter


def save_maps(path: Path, maps: np.ndarray) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as handle:
        np.save(handle, maps, allow_pickle=False)
    os.replace(tmp, path)


def run_rank(output_dir: Path, config: dict[str, Any], rank: int, world_size: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        verify_or_write(output_dir / "config.json", config)

    adapter = None
    with ZipImageStore() as store:
        for dataset, category in CATEGORIES[rank::world_size]:
            folder = output_dir / f"{dataset}--{category}"
            folder.mkdir(exist_ok=True)
            with (folder / "run.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                summary = folder / "metrics.json"
                if summary.exists():
                    continue

                archive = Path(config["data_root"]) / "datasets" / "MMAD" / HELD_OUT_ZIPS[dataset]
                refs, selected = build_plan(load_heldout_zip(archive, dataset, [category]), dataset, category)
                plan = {
                    "dataset": dataset,
                    "category": category,
                    "archive": str(archive),
                    "references": [row.image_member for row in refs],
                    "queries": [
                        {
                            "noise_seed": SEED * 100000 + idx,
                            "image_member": row.image_member,
                            "label": row.label,
                            "defect": row.defect,
                            "mask_members": list(row.mask_members),
                        }
                        for idx, row in selected
                    ],
                }
                verify_or_write(folder / "plan.json", plan)
                ref_imgs = [store.read_pil(ref.zip_path, ref.image_member, cache=True) for ref in refs]
                labels = np.asarray([row.label for _, row in selected], dtype=np.uint8)
                masks_list = []
                maps_list = []
                for count, (idx, row) in enumerate(selected, 1):
                    mask, _ = store.read_mask_and_width(row.zip_path, row.mask_members, EVAL_SIZE)
                    if row.label and (not mask.any() or mask.all()):
                        raise ValueError(f"Expected foreground and background in anomaly mask: {row.image_member}")
                    maps_path = folder / f"{idx:05d}.npy"
                    resumed = maps_path.exists()
                    if resumed:
                        maps = np.load(maps_path, allow_pickle=False)
                    else:
                        if adapter is None:
                            adapter = load_adapter(config)
                        image = store.read_pil(row.zip_path, row.image_member, cache=True)
                        maps = score_pairs(adapter, image, ref_imgs, SEED * 100000 + idx)
                    if maps.shape != (len(PAIRS), EVAL_SIZE, EVAL_SIZE) or not np.isfinite(maps).all():
                        raise ValueError(f"Invalid anomaly maps: {maps_path}")
                    if not resumed:
                        save_maps(maps_path, maps)
                        print(f"[rank {rank}] {dataset}/{category} {count}/{len(selected)}", flush=True)
                    maps_list.append(maps)
                    masks_list.append(mask)
                masks = np.stack(masks_list)
                by_pair = np.stack(maps_list, axis=1)
                _atomic_write_json(summary, {
                    "dataset": dataset,
                    "category": category,
                    "metrics": {
                        pair: category_metrics(labels, masks, maps)
                        for pair, maps in zip(PAIRS, by_pair)
                    },
                })
                print(f"[rank {rank}] completed {dataset}/{category}", flush=True)


def aggregate(output_dir: Path) -> dict[str, Any]:
    config = read_json(output_dir / "config.json")
    paths = [output_dir / f"{dataset}--{category}" / "metrics.json" for dataset, category in config["categories"]]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing category results:\n" + "\n".join(missing))
    records = {}
    for (dataset, category), path in zip(config["categories"], paths):
        row = read_json(path)
        if (row["dataset"], row["category"]) != (dataset, category) or set(row["metrics"]) != set(PAIRS):
            raise ValueError(f"Unexpected category result: {path}")
        records[f"{dataset}/{category}"] = row["metrics"]

    groups = {"all": records}
    for dataset, _ in config["categories"]:
        groups[dataset] = {name: row for name, row in records.items() if name.split("/")[0] == dataset}
    comparisons = (
        ("original_matched", "original_asymmetric"),
        ("minimal_verb_matched", "original_matched"),
        ("conditional_matched", "original_matched"),
    )
    per_category_deltas = {
        f"{variant}_minus_{baseline}": {
            name: {metric: value - row[baseline][metric] for metric, value in row[variant].items()}
            for name, row in records.items()
        }
        for variant, baseline in comparisons
    }
    result = {
        "config": config,
        "per_category": records,
        "macro": {
            group: {pair: _macro_average({name: row[pair] for name, row in members.items()}) for pair in PAIRS}
            for group, members in groups.items()
        },
        "paired_deltas": {
            contrast: {
                "per_category": rows,
                "macro": {
                    group: _macro_average({name: rows[name] for name in members})
                    for group, members in groups.items()
                },
            }
            for contrast, rows in per_category_deltas.items()
        },
    }
    _atomic_write_json(output_dir / "summary.json", result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--allow-heldout-final", action="store_true")
    parser.add_argument("--aggregate", action="store_true", help="Merge all completed category results on CPU.")
    args = parser.parse_args(argv)
    if args.aggregate:
        result = aggregate(args.output_dir)
        print(json.dumps(result["macro"], indent=2))
        return 0
    if not 0 <= args.rank < args.world_size:
        parser.error("expected 0 <= --rank < --world-size")
    assert_heldout_final_allowed(args.allow_heldout_final)
    run_rank(args.output_dir, experiment_config(args.data_root), args.rank, args.world_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
