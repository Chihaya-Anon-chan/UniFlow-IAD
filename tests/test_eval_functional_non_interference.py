from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from tools.eval_functional_non_interference import (
    MVTEC_U13_CATEGORIES,
    PART1_METRICS,
    PART1_VARIANTS,
    compute_cross_stage_image_drift,
    compute_map_pair_drift,
    compute_paired_delta_summary,
    evaluate_repair_quality,
    merge_functional_non_interference_shards,
    safe_spearman,
)


def test_compute_map_pair_drift_identical_and_perturbed():
    a = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(8, 8)
    d0 = compute_map_pair_drift(a, a)
    assert d0["map_l1"] == pytest.approx(0.0, abs=1e-12)
    assert d0["map_max_abs"] == pytest.approx(0.0, abs=1e-12)
    assert d0["map_cosine_sim"] == pytest.approx(1.0, abs=1e-12)

    b = a + 0.05
    d1 = compute_map_pair_drift(a, b)
    assert d1["map_l1"] == pytest.approx(0.05, abs=1e-6)
    assert d1["map_max_abs"] == pytest.approx(0.05, abs=1e-6)
    assert 0.99 < d1["map_cosine_sim"] < 1.0


def test_safe_spearman():
    x = [0.1, 0.2, 0.3, 0.4, 0.5]
    y = [0.2, 0.4, 0.6, 0.8, 1.0]
    assert safe_spearman(x, y) == pytest.approx(1.0, abs=1e-12)
    assert safe_spearman(x, list(reversed(y))) == pytest.approx(-1.0, abs=1e-12)
    assert safe_spearman([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]) == pytest.approx(1.0, abs=1e-12)
    assert math.isnan(safe_spearman([1.0, 1.0, 1.0], [0.1, 0.2, 0.3]))


def test_compute_cross_stage_image_drift_identical_and_masked():
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
    im1 = Image.fromarray(arr)
    mask = np.zeros((64, 64), dtype=bool)
    mask[20:40, 20:40] = True

    d_same = compute_cross_stage_image_drift(im1, im1, mask, eval_size=64)
    assert d_same["cross_stage_l1"] == pytest.approx(0.0, abs=1e-9)
    assert d_same["cross_stage_psnr_db"] >= 99.0
    assert d_same["cross_stage_outside_psnr_db"] >= 99.0

    # Perturb ONLY inside mask -> outside PSNR stays infinite (>=99 dB), inside L1 > 0
    arr2 = arr.copy()
    arr2[20:40, 20:40] = np.clip(arr2[20:40, 20:40].astype(int) + 25, 0, 255).astype(np.uint8)
    im2 = Image.fromarray(arr2)
    d_in = compute_cross_stage_image_drift(im1, im2, mask, eval_size=64)
    assert d_in["cross_stage_outside_l1"] == pytest.approx(0.0, abs=1e-6)
    assert d_in["cross_stage_outside_psnr_db"] >= 99.0
    assert d_in["cross_stage_inside_l1"] > 0.05


def test_evaluate_repair_quality_with_mock_ruler():
    class _MockRuler:
        device = "cpu"

        def compare_with_bank(self, x: torch.Tensor, _bank):
            # Anomaly map proportional to mean brightness (higher brightness = higher anomaly)
            amap = x.mean(dim=1)  # [1, H, W]
            return SimpleNamespace(anomaly_map=amap)

    # Anomalous image has bright patch (200) inside mask; repaired image lowers inside mask to 50, leaves bg untouched (100)
    orig = np.full((64, 64, 3), 100, dtype=np.uint8)
    orig[16:32, 16:32] = 200
    rep = np.full((64, 64, 3), 100, dtype=np.uint8)
    rep[16:32, 16:32] = 50
    mask = np.zeros((64, 64), dtype=bool)
    mask[16:32, 16:32] = True

    q = evaluate_repair_quality(
        Image.fromarray(orig),
        Image.fromarray(rep),
        mask,
        ruler=_MockRuler(),
        ref_bank=object(),
        ruler_size=64,
        eval_size=64,
    )
    assert q["outside_psnr_db"] >= 99.0
    assert q["inside_visual_l1"] == pytest.approx(150.0 / 255.0, abs=1e-3)
    assert q["dino_target_suppression_abs"] > 0.5
    assert q["dino_target_suppression_pct"] == pytest.approx(75.0, abs=1.0)
    assert q["dino_outside_drift"] == pytest.approx(0.0, abs=1e-5)


def test_compute_paired_delta_summary():
    s1 = [0.80, 0.82, 0.84, 0.86]
    s2 = [0.81, 0.83, 0.85, 0.87]
    res = compute_paired_delta_summary(s1, s2)
    assert res["n"] == 4
    assert res["delta_mean"] == pytest.approx(0.01, abs=1e-6)
    assert res["delta_std"] == pytest.approx(0.0, abs=1e-6)


def test_merge_shards_completeness_and_macro_math():
    def _mk_cat(ds: str, cat: str, s1_i: float, s2_i: float):
        s1m = {vn: {mk: s1_i for mk in PART1_METRICS} for vn in PART1_VARIANTS}
        s2m = {vn: {mk: s2_i for mk in PART1_METRICS} for vn in PART1_VARIANTS}
        dm = {vn: {mk: round(s2_i - s1_i, 6) for mk in PART1_METRICS} for vn in PART1_VARIANTS}
        return {
            "dataset": ds,
            "category": cat,
            "n_queries": 3,
            "s1_metrics": s1m,
            "s2_metrics": s2m,
            "delta_metrics": dm,
            "raw_cgf_drift": {"mean_map_l1": 0.002, "p95_map_l1": 0.003, "max_map_abs": 0.01, "mean_map_cosine_sim": 0.999, "min_map_cosine_sim": 0.998, "img_score_spearman": 0.995},
            "cal_cgf_drift": {"mean_map_l1": 0.001, "mean_map_cosine_sim": 0.9995, "img_score_spearman": 0.996},
            "und_ref_logodds_mean_abs_diff": 0.5,
            "per_query_raw_l1": [0.001, 0.002, 0.003],
            "per_query_raw_cos": [0.999, 0.999, 0.999],
            "per_query_raw_score_s1": [0.1, 0.5, 0.9],
            "per_query_raw_score_s2": [0.11, 0.49, 0.91],
            "per_query_cal_l1": [0.001, 0.001, 0.001],
            "per_query_cal_cos": [0.9995, 0.9995, 0.9995],
            "per_query_cal_score_s1": [0.1, 0.5, 0.9],
            "per_query_cal_score_s2": [0.1, 0.5, 0.9],
        }

    def _mk_p2_row(cat: str, idx: int, kind: str):
        q1 = {"outside_psnr_db": 25.0, "inside_visual_l1": 0.30, "dino_outside_drift": 0.01}
        q2 = {"outside_psnr_db": 25.1, "inside_visual_l1": 0.30, "dino_outside_drift": 0.01}
        if kind == "synth":
            q1["dino_defect_jump"] = 0.25
            q2["dino_defect_jump"] = 0.26
        else:
            q1["dino_target_suppression_abs"] = 0.20
            q2["dino_target_suppression_abs"] = 0.21
            q1["dino_target_suppression_pct"] = 50.0
            q2["dino_target_suppression_pct"] = 52.0
        return {
            "sample_id": f"{cat}::{kind}_{idx:02d}",
            "category": cat,
            "cross_stage_drift": {
                "cross_stage_psnr_db": 36.0,
                "cross_stage_l1": 0.008,
                "cross_stage_outside_psnr_db": 38.0,
                "cross_stage_outside_l1": 0.006,
                "cross_stage_inside_l1": 0.015,
            },
            "s1_quality": q1,
            "s2_quality": q2,
        }

    shard0 = {
        "meta": {"s1_adapter_sha256": "aaa", "s2_adapter_sha256": "bbb"},
        "part1_categories": {"mvtec_ad::bottle": _mk_cat("mvtec_ad", "bottle", 0.90, 0.91)},
        "part2_synthesis_samples": [_mk_p2_row(c, 0, "synth") for c in MVTEC_U13_CATEGORIES[:7]],
        "part2_repair_samples": [_mk_p2_row(c, 0, "repair") for c in MVTEC_U13_CATEGORIES[:7]],
    }
    shard1 = {
        "meta": {"s1_adapter_sha256": "aaa", "s2_adapter_sha256": "bbb"},
        "part1_categories": {"mvtec_ad::cable": _mk_cat("mvtec_ad", "cable", 0.80, 0.82)},
        "part2_synthesis_samples": [_mk_p2_row(c, 0, "synth") for c in MVTEC_U13_CATEGORIES[7:]],
        "part2_repair_samples": [_mk_p2_row(c, 0, "repair") for c in MVTEC_U13_CATEGORIES[7:]],
    }

    merged = merge_functional_non_interference_shards(
        [shard0, shard1],
        expected_datasets=("mvtec_ad",),
        expected_cat_counts={"mvtec_ad": 2},
        expected_u13_samples_per_cat=1,
        require_complete=True,
    )
    v_raw = merged["part1_cgf_detection"]["by_dataset"]["mvtec_ad"]["variants_macro"]["native_raw_cgf"]
    assert v_raw["stage1_s300"]["image_auroc"] == pytest.approx(0.85, abs=1e-6)
    assert v_raw["stage2_champion"]["image_auroc"] == pytest.approx(0.865, abs=1e-6)
    assert v_raw["delta_champ_minus_s300"]["image_auroc"] == pytest.approx(0.015, abs=1e-6)
    assert merged["part2_ode_generation_repair"]["synthesis_mvtec_u13"]["n"] == 13
    assert merged["part2_ode_generation_repair"]["repair_mvtec_u13"]["paired_quality_deltas"]["dino_target_suppression_pct"]["delta_mean"] == pytest.approx(2.0, abs=1e-6)

    # Incomplete check must fail loudly
    with pytest.raises(ValueError, match="Incomplete Part 1"):
        merge_functional_non_interference_shards(
            [shard0],
            expected_datasets=("mvtec_ad",),
            expected_cat_counts={"mvtec_ad": 2},
            expected_u13_samples_per_cat=1,
            require_complete=True,
        )
