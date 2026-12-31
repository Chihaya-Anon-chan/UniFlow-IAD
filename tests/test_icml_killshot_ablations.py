"""CPU unit tests for ICML killshot ablations & v3_source_dev rigor hardenings."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import tools.eval_self_diagnosis_repair_closed_loop as closed_loop
import tools.eval_signed_direction_ablation as signed_dir
import tools.eval_v3_source_dev as dev_eval


# ---------------------------------------------------------------------------
# Minimal Linear Mock Ruler (Exact Analytical L2 Patch Distance)
# ---------------------------------------------------------------------------


class _MockLinearRuler:
    """Downsamples `[B, 3, H, W]` directly to `[B, 3, gh, gw]` so L2 distance is analytical."""

    def __init__(self, grid_hw: tuple[int, int] = (16, 16)) -> None:
        self.grid_hw = grid_hw
        self.device = "cpu"

    def extract_patch_grid(self, x: torch.Tensor) -> list[torch.Tensor]:
        g = F.interpolate(x.float(), size=self.grid_hw, mode="area")
        return [g]

    def encode_reference_bank(self, ref_t: torch.Tensor) -> torch.Tensor:
        return self.extract_patch_grid(ref_t)[-1].mean(dim=0, keepdim=True)

    def compare_with_bank(self, x_q: torch.Tensor, cat_state: torch.Tensor) -> Any:
        qf = self.extract_patch_grid(x_q)[-1]
        ref = cat_state.expand_as(qf)
        amap = (qf - ref).pow(2).sum(dim=1)  # [B, gh, gw]
        return SimpleNamespace(query_feat=qf, matched_ref=ref, anomaly_map=amap)


# ---------------------------------------------------------------------------
# 1. eval_v3_source_dev.py: SPURIOUS_IMG & Missing-ID Gate
# ---------------------------------------------------------------------------


def test_v3_source_dev_spurious_img_and_missing_id_gate() -> None:
    # Orphan image tokens MUST NOT silently collapse to NONE!
    assert dev_eval._extract_turn_action("Verdict: normal\nBBox: none") == "NONE"
    assert dev_eval._extract_turn_action("Verdict: normal\n<img>") == "SPURIOUS_IMG"
    assert dev_eval._extract_turn_action("Verdict: normal\n<|image_pad|>") == "SPURIOUS_IMG"
    assert dev_eval._extract_turn_action("Look here <image>") == "SPURIOUS_IMG"
    assert (
        dev_eval._extract_turn_action("[ACTION: REPAIR | region_id=1 | bbox=[0.2, 0.2, 0.4, 0.4]]\n<img>")
        == "REPAIR"
    )

    suite_items = [
        {
            "id": "dev_a4_t1_none_0000",
            "axis": "turn_independent_routing",
            "sub_axis": "turn1_none",
            "category": "eraser",
            "source": "Real-IAD",
            "source_split": "v3_source_dev",
            "user_turns": ["Inspect only."],
            "ground_truth": {"routing_view": "turn1_none", "expected_action": "NONE", "expected_trigger_turn": None},
        },
        {
            "id": "dev_a4_t1_none_0001",
            "axis": "turn_independent_routing",
            "sub_axis": "turn1_none",
            "category": "toothbrush",
            "source": "Real-IAD",
            "source_split": "v3_source_dev",
            "user_turns": ["Inspect only."],
            "ground_truth": {"routing_view": "turn1_none", "expected_action": "NONE", "expected_trigger_turn": None},
        },
    ]

    # Complete run where item 0 emits orphan `<img>` -> counted as SPURIOUS_IMG and false trigger!
    preds_full = [
        {"id": "dev_a4_t1_none_0000", "assistant_turns": ["Verdict: normal\nBBox: none\n<img>"]},
        {"id": "dev_a4_t1_none_0001", "assistant_turns": ["Verdict: normal\nBBox: none\nAction: NONE"]},
    ]
    summary = dev_eval.score_v3_source_dev_predictions(suite_items, preds_full, require_complete=True)
    assert summary["expected_count"] == 2
    assert summary["evaluated_count"] == 2
    assert summary["missing_ids_count"] == 0
    a4 = summary["axis4_turn_independent_routing"]
    assert a4["spurious_img_count"] == 1
    assert a4["false_trigger_rate_on_none"] == pytest.approx(0.5)
    assert a4["routing_confusion"]["NONE"]["SPURIOUS_IMG"] == 1

    # Partial predictions: default reports missing_ids_count=1; require_complete=True raises ValueError!
    summary_partial = dev_eval.score_v3_source_dev_predictions(suite_items, preds_full[:1], require_complete=False)
    assert summary_partial["expected_count"] == 2
    assert summary_partial["evaluated_count"] == 1
    assert summary_partial["missing_ids_count"] == 1
    assert summary_partial["missing_ids_sample"] == ["dev_a4_t1_none_0001"]

    with pytest.raises(ValueError, match="Incomplete v3_source_dev predictions"):
        dev_eval.score_v3_source_dev_predictions(suite_items, preds_full[:1], require_complete=True)


# ---------------------------------------------------------------------------
# 2. eval_signed_direction_ablation.py: 5-Arm Exact Norm Parity & +D/-D Flip
# ---------------------------------------------------------------------------


def test_signed_direction_5arm_norm_matching_and_sign_reversal() -> None:
    ruler = _MockLinearRuler(grid_hw=(16, 16))
    ref = torch.full((1, 3, 64, 64), 0.50, dtype=torch.float32)
    cat_state = ruler.encode_reference_bank(ref)

    # Query has a clean localized defect patch (+0.30 shift) in [16:32, 16:32]
    x_q = ref.clone()
    x_q[:, :, 16:32, 16:32] = 0.80
    gt_mask = np.zeros((64, 64), dtype=np.float32)
    gt_mask[16:32, 16:32] = 1.0

    # True repair direction points back toward normal (-0.30 on defect patch)
    d_pix = torch.zeros_like(x_q)
    d_pix[:, :, 16:32, 16:32] = -0.30
    cal_prob = torch.from_numpy(gt_mask)[None, :, :] * 0.8

    # Verify standalone direction generators match exact L2 norm (including zero tensor edge case)
    d_rand = signed_dir.make_matched_norm_random_direction(d_pix, seed=7)
    d_shuf = signed_dir.make_block_shuffled_direction(d_pix, block_size=16, seed=7)
    ref_norm = float(d_pix.norm(p=2).item())
    assert float(d_rand.norm(p=2).item()) == pytest.approx(ref_norm, rel=1e-5)
    assert float(d_shuf.norm(p=2).item()) == pytest.approx(ref_norm, rel=1e-5)
    assert not torch.allclose(d_shuf, d_pix)
    assert float(signed_dir.make_matched_norm_random_direction(torch.zeros_like(d_pix), seed=0).abs().sum().item()) == 0.0

    out = signed_dir.compute_signed_direction_arm_maps(
        x_q=x_q,
        d_pix=d_pix,
        ruler=ruler,
        cat_state=cat_state,
        cal_prob=cal_prob,
        eta=0.50,
        w_cal=0.50,
        w_nn=0.40,
        w_pos=0.50,
        eval_size=64,
        block_size=16,
        seed=7,
        gt_mask_hw=gt_mask,
    )
    # All 4 directional arms have identical L2 norm
    norms = out["direction_l2_norms"]
    for k in ("neg_D", "rand_D", "shuf_D"):
        assert norms[k] == pytest.approx(norms["pos_D"], rel=1e-5)

    # Exact sign flip on defect interior energy drop: +D > 0, -D < 0, and +D >> rand_D & shuf_D!
    drops = out["energy_drops"]
    assert drops["pos_D"]["defect_interior_mean_drop"] > 0.10
    assert drops["neg_D"]["defect_interior_mean_drop"] < -0.10
    assert drops["pos_D"]["defect_interior_mean_drop"] > drops["rand_D"]["defect_interior_mean_drop"]
    assert drops["pos_D"]["defect_interior_mean_drop"] > drops["shuf_D"]["defect_interior_mean_drop"]

    # Coupled anomaly map on defect interior strictly highest for pos_D vs all 4 control arms
    def_b = gt_mask > 0.5
    pos_val = float(out["arm_maps"]["pos_D"][def_b].mean())
    for ctrl in ("neg_D", "rand_D", "shuf_D", "global_fuse"):
        assert pos_val > float(out["arm_maps"][ctrl][def_b].mean())


# ---------------------------------------------------------------------------
# 3. eval_self_diagnosis_repair_closed_loop.py: Placebo & Frozen Ruler Metrics
# ---------------------------------------------------------------------------


def test_closed_loop_multidefect_placebo_and_frozen_ruler_scoring() -> None:
    # Build synthetic 2-defect mask (top-left C1 and bottom-right C2)
    h = w = 64
    gt_mask = np.zeros((h, w), dtype=np.float32)
    gt_mask[8:20, 8:20] = 1.0    # C1 (144 px)
    gt_mask[44:56, 44:56] = 1.0  # C2 (144 px)

    comps = closed_loop.extract_connected_defect_components(gt_mask, min_area_px=16)
    assert len(comps) == 2

    # Self-diagnosis predicts a box hitting C1
    b_target = comps[0]["bbox_norm"]
    c_other_box = comps[1]["bbox_norm"]
    sel = closed_loop.select_target_box_and_component([b_target], comps)
    assert sel["diagnosis_hit"] is True
    assert sel["target_comp_idx"] == 0
    assert sel["target_box_iou"] == pytest.approx(1.0, abs=1e-4)

    # Equal-area placebo box MUST match exact (w, h) & have zero overlap with target and other defect
    b_placebo, disjoint = closed_loop.find_equal_area_placebo_box(b_target, forbidden_boxes_norm=[c_other_box], seed=0)
    assert disjoint is True
    assert closed_loop._box_iou(b_placebo, b_target) == pytest.approx(0.0, abs=1e-9)
    assert closed_loop._box_iou(b_placebo, c_other_box) == pytest.approx(0.0, abs=1e-9)
    t_area = (b_target[2] - b_target[0]) * (b_target[3] - b_target[1])
    p_area = (b_placebo[2] - b_placebo[0]) * (b_placebo[3] - b_placebo[1])
    assert p_area == pytest.approx(t_area, rel=1e-4)

    # Independent frozen ruler scoring:
    # orig has both defects; repaired cleanly removes ONLY C1; placebo edits only normal box!
    ruler = _MockLinearRuler(grid_hw=(16, 16))
    ref = torch.full((1, 3, h, w), 0.50, dtype=torch.float32)
    cat_state = ruler.encode_reference_bank(ref)

    orig = ref.clone()
    orig[:, :, 8:20, 8:20] = 0.90
    orig[:, :, 44:56, 44:56] = 0.90

    repaired = orig.clone()
    repaired[:, :, 8:20, 8:20] = 0.50  # Perfect localized repair of C1; C2 untouched!

    placebo = orig.clone()
    pm = closed_loop.box_norm_to_support_mask(b_placebo, h, w)
    placebo = torch.where(pm > 0.5, torch.full_like(placebo, 0.52), placebo)

    sc = closed_loop.score_closed_loop_with_frozen_ruler(
        orig_01=orig,
        repaired_01=repaired,
        placebo_01=placebo,
        ruler=ruler,
        cat_state=cat_state,
        target_mask_hw=comps[0]["mask"],
        other_mask_hw=comps[1]["mask"],
        target_box_norm=b_target,
        placebo_box_norm=b_placebo,
    )
    assert sc["repair_target_suppression_pct"] > 95.0
    assert sc["placebo_target_suppression_pct"] < 5.0
    assert sc["suppression_gain_vs_placebo_pp"] > 90.0
    assert sc["has_non_target_defects"] is True
    assert 95.0 <= sc["repair_non_target_retention_pct"] <= 105.0
    assert sc["repair_exterior_psnr_db"] == pytest.approx(100.0, abs=1e-4)

    # Paired bootstrap + Wilcoxon statistics check
    st = signed_dir.compute_paired_stats([82.0, 78.0, 91.0, 85.0, 76.0, 88.0, 84.0, 79.0], [1.0, -2.0, 3.0, 0.5, 2.0, -1.0, 0.0, 1.5])
    assert st["mean_delta"] > 75.0
    assert st["ci95"][0] > 70.0
    assert st["wilcoxon_p"] is not None and st["wilcoxon_p"] < 0.05


# ---------------------------------------------------------------------------
# 4. Strict GT-Free `first_pred`, Pixel-Exact 64x64 Placebo & Local Editors
# ---------------------------------------------------------------------------


def test_gt_free_first_pred_selection_and_nearest_center_fallback() -> None:
    comps = [
        {"bbox_norm": [0.10, 0.10, 0.25, 0.25], "area_px": 100},
        {"bbox_norm": [0.70, 0.70, 0.85, 0.85], "area_px": 100},
    ]
    # Even though pred_boxes[1] is a 100% IoU match on C2 and pred_boxes[0] only partially hits C1,
    # strictly GT-free `first_pred` MUST lock `pred_boxes[0]` without looking at GT!
    preds = [[0.15, 0.15, 0.30, 0.30], [0.70, 0.70, 0.85, 0.85]]
    sel = closed_loop.select_target_box_and_component(preds, comps, selection_mode="first_pred")
    assert sel["target_box"] == pytest.approx(preds[0])
    assert sel["target_comp_idx"] == 0
    assert sel["diagnosis_hit_iou0"] is True
    assert sel["diagnosis_hit_iou50"] is False

    # When `pred_boxes[0]` misses ALL GT boxes (IoU==0), still locks `pred_boxes[0]` and
    # assigns nearest GT component center for post-hoc scoring!
    miss_preds = [[0.60, 0.60, 0.65, 0.65], [0.10, 0.10, 0.25, 0.25]]
    sel_miss = closed_loop.select_target_box_and_component(miss_preds, comps, selection_mode="first_pred")
    assert sel_miss["target_box"] == pytest.approx(miss_preds[0])
    assert sel_miss["diagnosis_hit_iou0"] is False
    assert sel_miss["diagnosis_hit_iou50"] is False
    assert sel_miss["target_box_iou"] == 0.0
    assert sel_miss["target_comp_idx"] == 1  # closer to [0.70..0.85] than [0.10..0.25]


def test_exact_pixel_placebo_support_64x64_area_parity() -> None:
    rng = np.random.default_rng(123)
    for i in range(25):
        x1 = float(rng.uniform(0.02, 0.60))
        y1 = float(rng.uniform(0.02, 0.60))
        bw = float(rng.uniform(0.05, 0.32))
        bh = float(rng.uniform(0.05, 0.32))
        box = [x1, y1, min(0.98, x1 + bw), min(0.98, y1 + bh)]
        other = [[0.80, 0.80, 0.92, 0.92]]
        info = closed_loop.find_exact_pixel_placebo_support(box, forbidden_boxes_norm=other, grid_size=64, seed=i)
        assert info["exact_pixel_area_match"] is True
        assert int(info["placebo_mask_64"].sum().item()) == int(info["target_mask_64"].sum().item())
        assert info["strictly_disjoint"] is True
        assert info["overlap_px"] == 0


def test_feathered_local_editors_and_full_precision_wilcoxon() -> None:
    from PIL import Image

    h = w = 64
    q_arr = np.full((h, w, 3), 120, dtype=np.uint8)
    q_arr[16:32, 16:32] = 240  # Bright defect patch
    r_arr = np.full((h, w, 3), 120, dtype=np.uint8)
    q_pil = Image.fromarray(q_arr, mode="RGB")
    r_pil = Image.fromarray(r_arr, mode="RGB")

    sup_64 = closed_loop.box_norm_to_support_mask([0.25, 0.25, 0.50, 0.50], 64, 64)
    for mode in ("telea", "blur", "ref_copy"):
        out_pil = closed_loop.apply_feathered_local_editor(q_pil, r_pil, sup_64, mode=mode, feather_px=4)
        out_arr = np.asarray(out_pil, dtype=np.int16)
        # Strictly zero pixel drift far outside feathered support (top-left corner [0:8, 0:8])!
        assert int(np.abs(out_arr[:8, :8] - q_arr[:8, :8].astype(np.int16)).max()) == 0
        # Inside defect core, intensity moves cleanly toward clean background 120!
        assert float(out_arr[20:28, 20:28].mean()) < 200.0
        if mode == "ref_copy":
            assert float(out_arr[20:28, 20:28].mean()) == pytest.approx(120.0, abs=1.0)

    # Full-precision Wilcoxon p-value MUST NOT round tiny p-values (<1e-6) to 0.0!
    a = [20.0 + i * 0.3 for i in range(40)]
    b = [0.1 * ((i % 3) - 1) for i in range(40)]
    st = closed_loop.compute_paired_stats_exact(a, b, n_boot=500, seed=0)
    assert st["wilcoxon_p"] is not None
    assert 0.0 < st["wilcoxon_p"] < 1e-6

    # Valid-box-only PSNR must strictly exclude 0-box misses (no 100 dB distortion!)
    s = closed_loop._summarize_autonomous_arm([
        {"has_box": True, "target_suppression_pct": 20.0, "non_target_retention_pct": 95.0, "exterior_psnr_db": 45.0, "diagnosis_hit_iou0": True, "diagnosis_hit_iou50": True, "target_box_iou": 0.6},
        {"has_box": False, "target_suppression_pct": 0.0, "non_target_retention_pct": 100.0, "exterior_psnr_db": None, "diagnosis_hit_iou0": False, "diagnosis_hit_iou50": False, "target_box_iou": 0.0},
    ])
    assert s["has_box_count"] == 1 and s["zero_box_count"] == 1
    assert s["valid_box_only"]["mean_exterior_psnr_db"] == pytest.approx(45.0)
    assert s["valid_box_only"]["mean_target_suppression_pct"] == pytest.approx(20.0)

