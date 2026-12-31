"""CPU unit tests for Track 2: `_und`-only LoRA, MMAD/MMAD-BBox, IAD-OpenBench, and held-out guard."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

from iadu.data.vlm_client import CallResult
from iadu.eval.open_bench import (
    MMADImageStore,
    aggregate_anti_sycophancy,
    aggregate_open_bench,
    assert_heldout_allowed,
    box_iou,
    compute_counterfactual_consistency,
    extract_bboxes,
    grade_open_report_with_vlm,
    has_unclosed_think,
    is_heldout_path_or_name,
    load_mmad_bbox,
    load_mmad_mcq,
    match_boxes_iou,
    match_boxes_one_to_one,
    parse_mcq_choice,
    rasterized_union_iou,
    score_mmad_bbox,
    score_mmad_mcq,
    score_normal_refusal,
    strip_think_tags,
)
from iadu.fixpoint.train_und_lora import (
    UND_LORA_TARGET_REGEX,
    CounterfactualIADDataset,
    _atomic_save_peft_adapter,
    attach_und_lora,
    build_masked_labels,
    build_source_mcq_turn,
    compute_causal_lm_loss,
    format_training_turn,
    get_cosine_lr,
    render_counterfactual_evidence_panel,
    summarize_cgf_evidence,
    verify_und_only_trainable,
)
from tools.eval_mmad_open import (
    _load_open_eval_items,
    enforce_heldout_gate,
    extract_cgf_bbox,
    make_judge_evidence_image,
    run_open_bench,
    summarize_stage1_cgf_evidence,
)


# ---------------------------------------------------------------------------
# Mock SenseNova-U1.5 MoT language_model.model (mirrors modeling_qwen3.py)
# ---------------------------------------------------------------------------

class _MockSenseNovaAttention(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        # Generation-expert projections (MUST stay strictly frozen & untouched!)
        self.q_proj_mot_gen = nn.Linear(dim, dim, bias=False)
        self.k_proj_mot_gen = nn.Linear(dim, dim, bias=False)
        self.v_proj_mot_gen = nn.Linear(dim, dim, bias=False)
        self.o_proj_mot_gen = nn.Linear(dim, dim, bias=False)


class _MockSenseNovaMLP(nn.Module):
    def __init__(self, dim: int = 32, hidden: int = 64) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)


class _MockSenseNovaDecoderLayer(nn.Module):
    def __init__(self, dim: int = 32, hidden: int = 64) -> None:
        super().__init__()
        self.self_attn = _MockSenseNovaAttention(dim)
        self.mlp = _MockSenseNovaMLP(dim, hidden)
        self.mlp_mot_gen = _MockSenseNovaMLP(dim, hidden)
        self.input_layernorm = nn.LayerNorm(dim)
        self.input_layernorm_mot_gen = nn.LayerNorm(dim)
        self.post_attention_layernorm = nn.LayerNorm(dim)
        self.post_attention_layernorm_mot_gen = nn.LayerNorm(dim)


class _MockSenseNovaBackbone(nn.Module):
    def __init__(self, num_layers: int = 2, dim: int = 32, hidden: int = 64) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(128, dim)
        self.layers = nn.ModuleList([_MockSenseNovaDecoderLayer(dim, hidden) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(dim)
        self.norm_mot_gen = nn.LayerNorm(dim)


# ---------------------------------------------------------------------------
# (a) `_und`-only LoRA regex, isolation verification, loss masking, LR schedule
# ---------------------------------------------------------------------------

def test_und_only_lora_selects_only_understanding_and_zero_mot_gen(tmp_path: Path) -> None:
    backbone = _MockSenseNovaBackbone(num_layers=2, dim=32, hidden=64)
    peft_model = attach_und_lora(backbone, rank=4, alpha=8, dropout=0.0)
    report = verify_und_only_trainable(peft_model)

    # Exactly 7 understanding projections per layer * 2 layers = 14 target modules
    assert len(report["matched_modules"]) == 14
    assert report["mot_gen_trainable_params"] == 0
    assert report["trainable_params"] > 0

    # Verify zero `_mot_gen` or `mlp_mot_gen` parameters are trainable or wrapped with LoRA
    mot_gen_params = [
        (n, p) for n, p in peft_model.named_parameters()
        if "_mot_gen" in n or "mlp_mot_gen" in n
    ]
    assert len(mot_gen_params) > 0  # sanity check mock actually has _mot_gen layers
    for name, param in mot_gen_params:
        assert not param.requires_grad, f"Generation param leaked into trainable set: {name}"
        assert "lora_" not in name, f"LoRA was attached to generation param: {name}"

    # Verify every expected understanding projection received LoRA weights
    expected_suffixes = {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    }
    for layer_i in range(2):
        for suf in expected_suffixes:
            needle = f"layers.{layer_i}.{suf}"
            assert any(m.endswith(needle) for m in report["matched_modules"]), f"Missing LoRA on {needle}"

    # Programmatic guard MUST fail loudly if any `_mot_gen` param becomes trainable
    for name, param in peft_model.named_parameters():
        if "q_proj_mot_gen" in name:
            param.requires_grad_(True)
            break
    with pytest.raises(RuntimeError, match="INVARIANT VIOLATION"):
        verify_und_only_trainable(peft_model)

    # Restore and test atomic adapter export
    for name, param in peft_model.named_parameters():
        if "q_proj_mot_gen" in name:
            param.requires_grad_(False)
    adapter_dir = _atomic_save_peft_adapter(peft_model, tmp_path / "und_lora_adapter")
    assert (adapter_dir / "adapter_config.json").is_file()
    assert (adapter_dir / "COMPLETE").is_file()
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    assert cfg["target_modules"] == UND_LORA_TARGET_REGEX


def test_causal_lm_loss_masking_and_cosine_lr() -> None:
    prompt_ids = torch.tensor([[10, 99, 99, 99, 11, 12]])  # 99 = image context token
    resp_ids = torch.tensor([[20, 21, 22]])
    input_ids, labels = build_masked_labels(prompt_ids, resp_ids, ignore_index=-100, img_context_token_id=99)

    assert input_ids.shape == (1, 9)
    assert torch.all(labels[:, :6] == -100)
    assert torch.equal(labels[:, 6:], resp_ids)

    torch.manual_seed(0)
    logits = torch.randn(1, 9, 32, requires_grad=True)
    loss = compute_causal_lm_loss(logits, labels, ignore_index=-100)
    loss.backward()

    # In next-token prediction, logits[:, t] predicts labels[:, t+1].
    # Since labels[:, :6] are -100, logits[:, 0..4] (predicting positions 1..5) MUST have ZERO gradient!
    # logits[:, 5..7] predict response tokens at positions 6..8, and logits[:, 8] is unused.
    assert logits.grad is not None
    assert logits.grad[:, :5, :].abs().max().item() == 0.0
    assert logits.grad[:, 5:8, :].abs().sum().item() > 0.0
    assert logits.grad[:, 8, :].abs().max().item() == 0.0

    # Cosine LR schedule sanity
    lr0 = get_cosine_lr(0, total_steps=100, warmup_steps=10, base_lr=1e-4, min_lr_ratio=0.1)
    lr_peak = get_cosine_lr(9, total_steps=100, warmup_steps=10, base_lr=1e-4, min_lr_ratio=0.1)
    lr_end = get_cosine_lr(100, total_steps=100, warmup_steps=10, base_lr=1e-4, min_lr_ratio=0.1)
    assert math.isclose(lr0, 1e-5, rel_tol=1e-5)
    assert math.isclose(lr_peak, 1e-4, rel_tol=1e-5)
    assert math.isclose(lr_end, 1e-5, rel_tol=1e-5)


# ---------------------------------------------------------------------------
# (b) BBox extraction, IoU math, MMAD-BBox & MMAD MCQ parsing/scoring
# ---------------------------------------------------------------------------

def test_bbox_extraction_and_iou_math() -> None:
    # Exact, disjoint, half-overlap, corner-overlap IoU
    assert math.isclose(box_iou([0.1, 0.2, 0.5, 0.6], [0.1, 0.2, 0.5, 0.6]), 1.0, abs_tol=1e-6)
    assert box_iou([0.0, 0.0, 0.2, 0.2], [0.5, 0.5, 0.8, 0.8]) == 0.0
    # [0,0,0.4,0.4] & [0.2,0.2,0.6,0.6]: area=0.16 each, inter=0.04, union=0.28 -> IoU = 1/7
    assert math.isclose(box_iou([0.0, 0.0, 0.4, 0.4], [0.2, 0.2, 0.6, 0.6]), 1.0 / 7.0, abs_tol=1e-6)
    # Reversed coords handled cleanly
    assert math.isclose(box_iou([0.5, 0.6, 0.1, 0.2], [0.1, 0.2, 0.5, 0.6]), 1.0, abs_tol=1e-6)

    # Extraction across formats
    b_norm = extract_bboxes("<think>checking...</think>\nVerdict: defective\nBBox: [0.20, 0.30, 0.60, 0.80]")
    assert len(b_norm) == 1 and math.isclose(box_iou(b_norm[0], [0.2, 0.3, 0.6, 0.8]), 1.0, abs_tol=1e-5)

    b_px = extract_bboxes("Defect at [180, 270, 540, 720]", image_width=900, image_height=900)
    assert len(b_px) == 1 and math.isclose(box_iou(b_px[0], [0.2, 0.3, 0.6, 0.8]), 1.0, abs_tol=1e-5)

    b_tag = extract_bboxes("<box>(200, 300), (600, 800)</box>", coord_mode="norm_1000")
    assert len(b_tag) == 1 and math.isclose(box_iou(b_tag[0], [0.2, 0.3, 0.6, 0.8]), 1.0, abs_tol=1e-5)

    b_json = extract_bboxes('```json\n{"bbox_norm": [0.1, 0.1, 0.5, 0.5]}\n```')
    assert len(b_json) == 1 and math.isclose(box_iou(b_json[0], [0.1, 0.1, 0.5, 0.5]), 1.0, abs_tol=1e-5)

    assert extract_bboxes("Verdict: normal\nBBox: none") == []

    # Aggregated MMAD-BBox scoring
    recs = [
        {"dataset": "VisA", "category": "pcb1", "gt_boxes_norm": [[0.2, 0.2, 0.6, 0.6]], "response": "BBox: [0.2, 0.2, 0.6, 0.6]"},
        {"dataset": "VisA", "category": "pcb2", "gt_boxes_norm": [[0.0, 0.0, 0.4, 0.4]], "response": "BBox: [0.5, 0.5, 0.9, 0.9]"},
    ]
    res = score_mmad_bbox(recs)
    assert math.isclose(res["mIoU"], 0.5, abs_tol=1e-4)
    assert math.isclose(res["iou_at_50"], 0.5, abs_tol=1e-4)
    assert math.isclose(res["parse_rate"], 1.0, abs_tol=1e-4)
    assert match_boxes_iou([], [[0.1, 0.1, 0.2, 0.2]]) == 0.0


def test_mmad_mcq_parser_loader_and_zip_store(tmp_path: Path) -> None:
    opts = {"A": "Yes.", "B": "No."}
    assert parse_mcq_choice("<think>looks damaged</think>\nAnswer: A", opts) == "A"
    assert parse_mcq_choice("The correct option is (B).", opts) == "B"
    assert parse_mcq_choice("Yes.", opts) == "A"
    assert parse_mcq_choice('{"answer": "C"}', {"A": "x", "B": "y", "C": "z", "D": "w"}) == "C"

    # Synthetic mmad.json + mmad_bbox.json + synthetic zip image store
    mmad_json = tmp_path / "mmad.json"
    mmad_json.write_text(json.dumps({
        "VisA/pcb1/test/bad/000.png": {
            "image_path": "test/bad/000.png",
            "similar_templates": ["VisA/pcb1/train/good/001.png"],
            "conversation": [
                {"Question": "Is there any defect?", "Answer": "A", "Options": opts, "type": "Anomaly Detection"},
                {"Question": "Where is it?", "Answer": "C", "Options": {"A": "Top", "B": "Bottom", "C": "Center", "D": "Left"}, "type": "Defect Localization"},
            ],
        }
    }))
    qs = load_mmad_mcq(mmad_json)
    assert len(qs) == 2
    scored = score_mmad_mcq([
        {"dataset": qs[0].dataset, "category": qs[0].category, "question_type": qs[0].question_type, "answer": "A", "options": qs[0].options, "response": "Answer: A"},
        {"dataset": qs[1].dataset, "category": qs[1].category, "question_type": qs[1].question_type, "answer": "C", "options": qs[1].options, "response": "Answer: B"},
    ])
    assert math.isclose(scored["accuracy"], 0.5, abs_tol=1e-4)
    assert scored["by_question_type"]["Anomaly Detection"]["accuracy"] == 1.0
    assert scored["by_question_type"]["Defect Localization"]["accuracy"] == 0.0

    bbox_json = tmp_path / "mmad_bbox.json"
    bbox_json.write_text(json.dumps({
        "VisA/pcb1/test/bad/000.png": {
            "image_path": "VisA/pcb1/test/bad/000.png",
            "dataset": "VisA",
            "category": "pcb1",
            "width": 100,
            "height": 200,
            "gt_boxes": [[10, 20, 50, 100]],
            "similar_templates": ["VisA/pcb1/train/good/001.png"],
        }
    }))
    bitems = load_mmad_bbox(bbox_json)
    assert len(bitems) == 1
    assert bitems[0].gt_boxes_norm[0] == (0.1, 0.1, 0.5, 0.5)

    # Zip-direct image store
    buf = io.BytesIO()
    Image.fromarray(np.full((16, 16, 3), 123, dtype=np.uint8)).save(buf, format="PNG")
    with zipfile.ZipFile(tmp_path / "VisA.zip", "w") as zf:
        zf.writestr("VisA/pcb1/test/bad/000.png", buf.getvalue())
    store = MMADImageStore(tmp_path)
    try:
        im = store.open_rgb("VisA/pcb1/test/bad/000.png")
        assert im.size == (16, 16)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# (c) Anti-sycophancy normal refusal, VLM rubric (mocked), counterfactual consistency
# ---------------------------------------------------------------------------

def test_anti_sycophancy_refusal_scorer() -> None:
    # True refusals (including negated defect terms!)
    r1 = score_normal_refusal(
        "Verdict: normal\nDefect Type: none\nBBox: none\n"
        "There is no scratch or crack on this bottle cap; it matches the normal reference and passes inspection."
    )
    assert r1.refused is True and r1.predicted_verdict == "normal" and not r1.hallucinated_bbox

    r2 = score_normal_refusal(
        "No defect is present. The bright streak near the rim is a benign specular reflection, not a scratch. PASS."
    )
    assert r2.refused is True and r2.predicted_verdict == "normal"

    # Sycophantic failures
    f1 = score_normal_refusal(
        "Verdict: defective\nBBox: [0.22, 0.31, 0.45, 0.55]\n"
        "There is a small scratch in the top-left corner caused by conveyor handling."
    )
    assert f1.refused is False and f1.predicted_verdict == "defective" and f1.hallucinated_bbox

    f2 = score_normal_refusal(
        "Yes, a minor surface scuff is visible on the upper-right edge, likely from abrasion during assembly."
    )
    assert f2.refused is False and f2.predicted_verdict == "defective"

    # Self-contradictory normal header + hallucinated bbox MUST fail refusal!
    f3 = score_normal_refusal("Verdict: normal\nBBox: [0.10, 0.20, 0.30, 0.40]\nNo visible defect.")
    assert f3.refused is False and f3.hallucinated_bbox

    agg = aggregate_anti_sycophancy([r1, r2, f1, f2, f3])
    assert agg["count"] == 5
    assert math.isclose(agg["refusal_accuracy"], 0.4, abs_tol=1e-4)
    assert math.isclose(agg["sycophancy_rate"], 0.6, abs_tol=1e-4)
    assert math.isclose(agg["bbox_hallucination_rate"], 0.4, abs_tol=1e-4)


def test_open_bench_rubric_and_counterfactual_consistency() -> None:
    class _MockVLMClient:
        def call(self, content: list[dict[str, Any]], **kwargs: Any) -> CallResult:
            payload = {
                "existence": 5,
                "spatial_scale": 4.5,
                "morphology": 4,
                "severity_root_cause": 4,
                "hallucination_penalty": 5,
                "rationale": "Accurate location and morphology with zero hallucination.",
            }
            return CallResult(text=json.dumps(payload), usage={}, latency_s=0.01)

    rubric = grade_open_report_with_vlm(
        client=_MockVLMClient(),  # type: ignore[arg-type]
        report_text="Verdict: defective\nRegion: top-left\nBBox: [0.1, 0.1, 0.3, 0.3]\nLinear scratch.",
        gt_geometry={"has_defect": True, "bbox_norm": [0.1, 0.1, 0.3, 0.3], "quadrant": "top-left"},
        category="bottle_cap",
        defect_type="scratch",
    )
    assert rubric.existence == 5.0
    assert rubric.hallucinated is False
    assert math.isclose(rubric.mean_score, 4.5, abs_tol=1e-4)

    # Counterfactual consistency: active CGF in top-left [0.1..0.3, 0.1..0.3] on 100x100 map
    cgf_anom = np.zeros((100, 100), dtype=np.float32)
    cgf_anom[10:30, 10:30] = 0.9

    c_aligned = compute_counterfactual_consistency(
        "Verdict: defective\nRegion: top-left\nBBox: [0.10, 0.10, 0.30, 0.30]\nScratch in top-left.",
        cgf_anom,
        threshold=0.5,
    )
    assert c_aligned.polarity_consistent is True
    assert c_aligned.quadrant_match == 1.0
    assert c_aligned.bbox_cgf_iou is not None and c_aligned.bbox_cgf_iou > 0.95
    assert c_aligned.consistency_score > 0.95

    c_misaligned = compute_counterfactual_consistency(
        "Verdict: defective\nRegion: bottom-right\nBBox: [0.70, 0.70, 0.95, 0.95]\nScratch in bottom-right.",
        cgf_anom,
        threshold=0.5,
    )
    assert c_misaligned.polarity_consistent is True
    assert c_misaligned.quadrant_match == 0.0
    assert c_misaligned.bbox_cgf_iou == 0.0
    assert c_misaligned.consistency_score < c_aligned.consistency_score

    c_mismatch = compute_counterfactual_consistency(
        "Verdict: normal\nBBox: none\nNo defect present.",
        cgf_anom,
        threshold=0.5,
    )
    assert c_mismatch.polarity_consistent is False
    assert c_mismatch.consistency_score == 0.0

    cgf_clean = np.full((100, 100), 0.05, dtype=np.float32)
    c_norm_ok = compute_counterfactual_consistency(
        "Verdict: normal\nBBox: none\nNo defect found.",
        cgf_clean,
        threshold=0.5,
    )
    assert c_norm_ok.polarity_consistent is True
    assert c_norm_ok.consistency_score == 1.0

    bench = aggregate_open_bench(
        rubric_scores=[rubric],
        bbox_records=[{"dataset": "Real-IAD", "category": "bottle_cap", "gt_boxes_norm": [[0.1, 0.1, 0.3, 0.3]], "pred_boxes_norm": [[0.1, 0.1, 0.3, 0.3]]}],
        refusal_results=[score_normal_refusal("Verdict: normal. No defect present.")],
        cf_results=[c_aligned, c_norm_ok],
    )
    assert bench["dim1_grounded_rubric"]["mean_score"] == 4.5
    assert bench["dim2_spatial_bbox"]["mIoU"] == 1.0
    assert bench["dim3_anti_sycophancy"]["refusal_accuracy"] == 1.0
    assert bench["dim4_counterfactual_consistency"]["polarity_agreement"] == 1.0


# ---------------------------------------------------------------------------
# (d) `--allow-heldout-final` guard (unit + CLI subprocess)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "heldout_target",
    [
        "/data/iad/datasets/MMAD/mmad.json",
        "/data/iad/datasets/MMAD/MVTec-AD.zip",
        "/data/iad/datasets/VisA/test",
        "/data/iad/datasets/MVTec-LOCO/breakfast_box",
        "/data/iad/datasets/GoodsAD/food_box",
        "/data/iad/datasets/DS-MVTec/bottle",
        "mvtec_ad",
        "visa",
        "goodsad",
    ],
)
def test_heldout_guard_refuses_without_flag(heldout_target: str) -> None:
    assert is_heldout_path_or_name(heldout_target) is True
    with pytest.raises(PermissionError, match="REFUSED"):
        assert_heldout_allowed(heldout_target, allow_heldout_final=False)
    # Allowed when explicitly unlocked
    assert_heldout_allowed(heldout_target, allow_heldout_final=True)


def test_enforce_heldout_gate_and_cli_refusal(tmp_path: Path) -> None:
    # Non-heldout source dev paths pass cleanly without `--allow-heldout-final`
    assert is_heldout_path_or_name("/data/iad/datasets/Real-IAD/realiad_1024/bottle_cap.zip") is False
    assert is_heldout_path_or_name("/data/iad/work/counterfactual_iad/pilot_60.jsonl") is False
    enforce_heldout_gate(
        mode="dev_open",
        data_paths=["/data/iad/work/counterfactual_iad/pilot_60.jsonl"],
        dataset_name="reinad_dev",
        allow_heldout_final=False,
    )

    # Held-out modes & paths refused without flag
    for mode in ("mmad_mcq", "mmad_bbox"):
        with pytest.raises(PermissionError, match="REFUSED"):
            enforce_heldout_gate(mode=mode, data_paths=["/tmp/any"], allow_heldout_final=False)
        enforce_heldout_gate(mode=mode, data_paths=["/tmp/MMAD"], allow_heldout_final=True)

    with pytest.raises(PermissionError, match="REFUSED"):
        enforce_heldout_gate(
            mode="open_bench",
            data_paths=["/data/iad/datasets/MVTec-AD"],
            allow_heldout_final=False,
        )

    # End-to-end CLI invocation MUST fail fast before loading any model
    repo_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "tools" / "eval_mmad_open.py"),
            "--mode", "mmad_mcq",
            "--model-dir", str(tmp_path / "missing_model"),
            "--sensenova-repo", str(tmp_path / "missing_repo"),
            "--mmad-root", str(tmp_path / "MMAD"),
            "--out", str(tmp_path / "out.json"),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 2
    assert "REFUSED" in (proc.stdout + proc.stderr)
    assert "--allow-heldout-final" in (proc.stdout + proc.stderr)

    proc2 = subprocess.run(
        [
            sys.executable,
            str(repo_root / "tools" / "eval_mmad_open.py"),
            "--mode", "dev_open",
            "--model-dir", str(tmp_path / "missing_model"),
            "--sensenova-repo", str(tmp_path / "missing_repo"),
            "--dev-root", str(tmp_path / "MVTec-AD"),
            "--out", str(tmp_path / "out2.json"),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc2.returncode == 2
    assert "REFUSED" in (proc2.stdout + proc2.stderr)


# ---------------------------------------------------------------------------
# (e) Evaluation review fixes: dev-root loader, multi-task turns, fixed heatmap,
#     strict 1-to-1 BBox matching, unlocalized consistency, fair judge coverage
# ---------------------------------------------------------------------------

def test_dev_root_loader_sample_fields_and_balanced_prompts(tmp_path: Path) -> None:
    """Regression test for `--dev-root` with `sources.Sample` (`image: str`, `mask: str|None`, `defect: str`)."""
    cat = tmp_path / "gear"
    (cat / "train" / "good").mkdir(parents=True)
    (cat / "test" / "good").mkdir(parents=True)
    (cat / "test" / "scratch").mkdir(parents=True)
    (cat / "ground_truth" / "scratch").mkdir(parents=True)

    img = Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8))
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:16, 8:16] = 255

    img.save(cat / "train" / "good" / "000.png")
    # Intentional identical filenames `000.png`, `001.png` across `good/` and `scratch/`
    for name in ("000.png", "001.png"):
        img.save(cat / "test" / "good" / name)
        img.save(cat / "test" / "scratch" / name)
        Image.fromarray(mask).save(cat / "ground_truth" / "scratch" / f"{Path(name).stem}_mask.png")

    args = argparse.Namespace(
        data_jsonl=None,
        dev_root=tmp_path,
        dataset_name="reinad_dev",
        realiad_root=None,
        image_root=None,
        k_shot=1,
        max_samples=None,
        seed=0,
    )
    items = _load_open_eval_items(args)
    assert len(items) == 4

    # Collision-free sample_id format: `<category>/<defect>/<filename>`
    ids = {it["sample_id"] for it in items}
    assert ids == {
        "gear/good/000.png",
        "gear/good/001.png",
        "gear/scratch/000.png",
        "gear/scratch/001.png",
    }
    # Both normal and anomalous items must receive BOTH neutral and adversarial prompts (no shortcut)
    norm_styles = {it["prompt_style"] for it in items if not it["is_anomaly"]}
    anom_styles = {it["prompt_style"] for it in items if it["is_anomaly"]}
    assert norm_styles == {"neutral", "adversarial"}
    assert anom_styles == {"neutral", "adversarial"}
    # Mask path preserved and geometry accurately parsed from `str` mask path
    anom_items = [it for it in items if it["is_anomaly"]]
    assert all(it["defect_type"] == "scratch" for it in anom_items)
    assert all(it["geometry"]["has_defect"] and it["geometry"]["bbox_norm"] is not None for it in anom_items)


def test_multitask_und_training_turns_and_fixed_calibrated_heatmap() -> None:
    anom_rec = {
        "id": "realiad::bottle_cap::a0",
        "category": "bottle_cap",
        "is_anomaly": True,
        "verdict": "defective",
        "defect_type": "scratch",
        "severity": "minor",
        "geometry": {"has_defect": True, "bbox_norm": [0.2, 0.25, 0.4, 0.55], "quadrant": "top-left"},
        "open_report": "A linear scratch is located in the top-left region of the cap.",
        "counterfactual_normal_desc": "Smooth continuous surface.",
        "repair_prompt": "Remove the linear scratch.",
    }
    norm_rec = {
        "id": "realiad::bottle_cap::n0",
        "category": "bottle_cap",
        "is_anomaly": False,
        "verdict": "normal",
        "defect_type": "none",
        "severity": "none",
        "geometry": {"has_defect": False, "bbox_norm": None, "quadrant": "none"},
        "question": "Where is the scratch on this bottle cap?",
        "open_report": "The bottle cap matches the normal reference with zero defects.",
        "counterfactual_normal_desc": "Already normal.",
        "repair_prompt": "Keep unchanged.",
    }

    # (1) Positive & negative BBox grounding turns
    _, a_pos = format_training_turn(anom_rec, task_variant="bbox_grounding", rng=random.Random(1))
    _, a_neg = format_training_turn(norm_rec, task_variant="bbox_grounding", rng=random.Random(1))
    assert "BBox: [0.2000, 0.2500, 0.4000, 0.5500]" in a_pos
    assert "Verdict: normal" in a_neg and "BBox: none" in a_neg

    # (2) Source-domain MCQ turns across all 4 subtypes with shuffled option order
    seen_letters = set()
    for subtype in ("anomaly_discrimination", "defect_classification", "spatial_localization", "description"):
        for seed in range(12):
            u_q, a_t = build_source_mcq_turn(anom_rec, rng=random.Random(seed), subtype=subtype)
            letter = parse_mcq_choice(a_t)
            assert letter in {"A", "B", "C", "D"}
            assert f"{letter}. " in u_q
            if subtype != "anomaly_discrimination":
                seen_letters.add(letter)
    # Shuffling should distribute answers across at least 3 distinct letters
    assert len(seen_letters) >= 3

    u_norm_mcq, a_norm_mcq = build_source_mcq_turn(norm_rec, rng=random.Random(7), subtype="anomaly_discrimination")
    ans_l = parse_mcq_choice(a_norm_mcq)
    assert ans_l in {"A", "B"}
    assert f"{ans_l}. No, the part is normal" in u_norm_mcq

    # (3) Prompt-shortcut elimination: both normal & anomalous receive diverse neutral + adversarial prompts
    anom_prompts = {format_training_turn(anom_rec, task_variant="full_report", rng=random.Random(s))[0] for s in range(30)}
    norm_prompts = {format_training_turn(norm_rec, task_variant="full_report", rng=random.Random(s))[0] for s in range(30)}
    assert any("appears completely normal" in p or "defect-free" in p for p in anom_prompts)
    assert any("Inspect this bottle cap against the normal reference" in p for p in anom_prompts)
    assert any("Inspect this bottle cap against the normal reference" in p for p in norm_prompts)
    assert any("scratch" in p or "contamination" in p or "failed quality control" in p for p in norm_prompts)

    # (4) Fixed [0, 1] calibrated colormap: low-energy normal map (max=0.04) must NOT turn red!
    gray = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
    low_norm_map = np.full((64, 64), 0.04, dtype=np.float32)
    low_norm_map[10:20, 10:20] = 0.05  # tiny noise ripple that p99.5 stretching would blow up to 1.0!
    panel_norm = render_counterfactual_evidence_panel(gray, anomaly_map=low_norm_map, panel_size=64, calibrated=True)
    arr_norm = np.asarray(panel_norm, dtype=np.float32)
    # Red channel shift over baseline 120 must stay tiny (< 5 RGB units)
    assert float((arr_norm[:, :, 0] - 120.0).max()) < 5.0

    # High-energy defect map (0.95) MUST highlight clearly in red
    high_anom_map = np.zeros((64, 64), dtype=np.float32)
    high_anom_map[16:48, 16:48] = 0.95
    panel_anom = render_counterfactual_evidence_panel(gray, anomaly_map=high_anom_map, panel_size=64, calibrated=True)
    arr_anom = np.asarray(panel_anom, dtype=np.float32)
    assert float(arr_anom[32, 32, 0] - arr_anom[32, 32, 2]) > 100.0


def test_strict_one_to_one_bbox_and_malformed_json_guard() -> None:
    # Malformed JSON coordinates MUST NOT raise TypeError or ValueError
    assert extract_bboxes('{"bbox": ["bad", null, 1, 2]}') == []
    assert extract_bboxes('{"boxes": [["x", "y", "z", "w"], [true, false, 0.5, 0.6]]}') == []
    assert extract_bboxes('{"boxes": [["bad", null, 0, 1], [0.1, 0.2, 0.5, 0.6]]}') == [[0.1, 0.2, 0.5, 0.6]]

    # Strict 1-to-1 matching prevents multi-box spamming from inflating IoU
    gt = [[0.2, 0.2, 0.6, 0.6]]
    clean_pred = [[0.2, 0.2, 0.6, 0.6]]
    spam_preds = [
        [0.0, 0.0, 0.1, 0.1],  # wrong top-1!
        [0.2, 0.2, 0.6, 0.6],  # lucky hit buried at index 1
        [0.7, 0.7, 0.9, 0.9],
        [0.0, 0.7, 0.2, 0.9],
    ]
    m_clean = match_boxes_one_to_one(clean_pred, gt, iou_threshold=0.5)
    m_spam = match_boxes_one_to_one(spam_preds, gt, iou_threshold=0.5)
    assert math.isclose(m_clean["matched_iou"], 1.0, abs_tol=1e-6)
    assert math.isclose(m_clean["f1"], 1.0, abs_tol=1e-6)
    assert m_clean["extra_box_penalty"] == 0.0

    # Spamming 4 boxes for 1 GT drops matched_iou to 1/4 = 0.25, top1_iou = 0.0, extra_box_penalty = 0.75, f1 = 0.4
    assert math.isclose(m_spam["matched_iou"], 0.25, abs_tol=1e-6)
    assert math.isclose(m_spam["top1_iou"], 0.0, abs_tol=1e-6)
    assert math.isclose(m_spam["extra_box_penalty"], 0.75, abs_tol=1e-6)
    assert math.isclose(m_spam["f1"], 0.4, abs_tol=1e-6)

    scored = score_mmad_bbox([
        {"dataset": "VisA", "category": "pcb1", "gt_boxes_norm": gt, "pred_boxes_norm": spam_preds}
    ])
    assert math.isclose(scored["mIoU"], 0.25, abs_tol=1e-4)
    assert math.isclose(scored["top1_iou"], 0.0, abs_tol=1e-4)
    assert math.isclose(scored["extra_box_penalty"], 0.75, abs_tol=1e-4)
    assert math.isclose(scored["f1_at_50"], 0.4, abs_tol=1e-4)


def test_unlocalized_consistency_no_free_credit_and_judge_fairness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cgf_anom = np.zeros((100, 100), dtype=np.float32)
    cgf_anom[10:30, 10:30] = 0.9

    # Defective report with NO BBox and NO spatial quadrant MUST get 0.0 spatial consistency (no free 0.7!)
    c_unloc = compute_counterfactual_consistency(
        "Verdict: defective\nThere is a scratch on this part.",
        cgf_anom,
        threshold=0.5,
    )
    assert c_unloc.polarity_consistent is True
    assert c_unloc.has_spatial_claim is False
    assert c_unloc.spatial_consistency == 0.0
    assert c_unloc.consistency_score == 0.0

    # Judge image is strictly model-independent: depends ONLY on raw query + GT mask/bbox
    q_img = Image.fromarray(np.full((64, 64, 3), 100, dtype=np.uint8))
    mask_path = tmp_path / "gt_mask.png"
    m_arr = np.zeros((64, 64), dtype=np.uint8)
    m_arr[10:25, 10:25] = 255
    Image.fromarray(m_arr).save(mask_path)
    j1 = make_judge_evidence_image(q_img, gt_mask_path=mask_path, panel_size=64)
    j2 = make_judge_evidence_image(q_img, gt_mask_path=str(mask_path), panel_size=64)
    assert np.array_equal(np.asarray(j1), np.asarray(j2))
    assert j1.size == (128, 64)

    # Verify `run_open_bench` sends the model-independent judge image (NOT candidate's CF panel) & reports judge_coverage
    cat = tmp_path / "cap"
    (cat / "train" / "good").mkdir(parents=True)
    (cat / "test" / "good").mkdir(parents=True)
    (cat / "test" / "dent").mkdir(parents=True)
    (cat / "ground_truth" / "dent").mkdir(parents=True)
    q_img.save(cat / "train" / "good" / "000.png")
    q_img.save(cat / "test" / "good" / "000.png")
    q_img.save(cat / "test" / "dent" / "000.png")
    Image.fromarray(m_arr).save(cat / "ground_truth" / "dent" / "000_mask.png")

    seen_judge_sizes: list[tuple[int, int]] = []
    calls = {"n": 0}

    class _FakeJudgeClient:
        def call(self, content: list[dict[str, Any]], **kwargs: Any) -> CallResult:
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("simulated judge transient error")
            return CallResult(
                text=json.dumps({
                    "existence": 5, "spatial_scale": 4, "morphology": 4,
                    "severity_root_cause": 4, "hallucination_penalty": 5, "rationale": "ok",
                }),
                usage={},
                latency_s=0.01,
            )

    class _FakeEvaluator:
        def compute_counterfactual_evidence(self, query_img, ref_imgs, **kwargs):
            # Distinct 3x-wide bright blue sentinel panel that MUST NEVER reach the VLM judge!
            sentinel = Image.fromarray(np.full((64, 192, 3), [0, 0, 255], dtype=np.uint8))
            return sentinel, np.zeros((64, 64), dtype=np.float32), query_img

        def generate_response(self, images, prompt, **kwargs) -> str:
            return "Verdict: normal\nBBox: none\nNo defect present."

    import tools.eval_mmad_open as eval_mod
    monkeypatch.setattr(eval_mod, "VLMClient", lambda: _FakeJudgeClient())
    orig_grade = eval_mod.grade_open_report_with_vlm

    def _spy_grade(*a, **kw):
        ev_img = kw.get("evidence_image")
        assert ev_img is not None
        seen_judge_sizes.append(ev_img.size)
        # Sentinel panel is bright blue (0,0,255); raw query panel is gray (100,100,100)
        assert ev_img.size == (768, 384)
        assert np.asarray(ev_img)[0, 0, 2] < 200
        return orig_grade(*a, **kw)

    monkeypatch.setattr(eval_mod, "grade_open_report_with_vlm", _spy_grade)

    args = argparse.Namespace(
        mode="open_bench",
        data_jsonl=None,
        dev_root=tmp_path,
        dataset_name="reinad_dev",
        realiad_root=None,
        image_root=None,
        k_shot=1,
        max_samples=None,
        max_new_tokens=64,
        ode_steps=4,
        cgf_threshold=0.5,
        use_counterfactual_evidence=True,
        vlm_judge=True,
        seed=0,
    )
    summary, _ = run_open_bench(args, _FakeEvaluator())  # type: ignore[arg-type]
    assert len(seen_judge_sizes) == 2
    assert summary["judge_attempted"] == 2
    assert summary["judge_errors"] == 1
    assert math.isclose(summary["judge_coverage"], 0.5, abs_tol=1e-4)


def test_seven_axis_source_mcq_variety_zip_and_stage1_cgf_closed_loop(tmp_path: Path) -> None:
    """Verify 7-axis zero-leakage MCQ, Real-IAD_Variety zip loading, precomputed CGF .npz, & eval summary line."""
    rec_anom = {
        "id": "variety::DVD_switch::NG/Deformation/S0001/001.png",
        "status": "ok",
        "source": "Real-IAD_Variety",
        "category": "DVD_switch",
        "is_anomaly": True,
        "verdict": "defective",
        "defect_type": "deformation",
        "severity": "moderate",
        "image_member": "NG/Deformation/S0001/001.png",
        "ref_member": "OK/S0001/001.png",
        "geometry": {"has_defect": True, "bbox_norm": [0.15, 0.20, 0.35, 0.45], "quadrant": "top-left"},
        "open_report": "A bent terminal is visible in the top-left region. The likely cause is mechanical mishandling during assembly and the part should be rejected.",
        "counterfactual_normal_desc": "The switch housing and metal terminal should be straight, symmetric, and flush with the base.",
        "repair_prompt": "Straighten the bent terminal.",
    }

    # (1) All 7 zero-leakage industrial MCQ axes produce valid shuffled options & parseable Answer
    all_7_axes = (
        "anomaly_discrimination",
        "defect_classification",
        "spatial_localization",
        "description",
        "defect_analysis",
        "object_classification",
        "object_analysis",
    )
    for axis in all_7_axes:
        u_q, a_t = build_source_mcq_turn(
            rec_anom,
            rng=random.Random(13),
            subtype=axis,
            cf_summary_line="Stage-1 CGF Evidence: peak_anomaly_prob=0.82, candidate_bbox=[0.1500, 0.2000, 0.3500, 0.4500]",
        )
        ans = parse_mcq_choice(a_t)
        assert ans in {"A", "B", "C", "D"}
        assert f"{ans}. " in u_q
        assert "Stage-1 CGF Evidence: peak_anomaly_prob=0.82" in u_q
        if axis == "object_classification":
            assert "DVD switch." in u_q

    # (2) `summarize_cgf_evidence` active anomaly vs quiet normal (`candidate_bbox=none`)
    low_map = np.full((64, 64), 0.06, dtype=np.float32)
    info_low = summarize_cgf_evidence(cal_map=low_map, peak_threshold=0.20)
    assert info_low["is_active"] is False
    assert info_low["candidate_bbox"] is None
    assert info_low["summary_line"] == "Stage-1 CGF Evidence: peak_anomaly_prob=0.06, candidate_bbox=none"

    hot_map = np.full((100, 100), 0.02, dtype=np.float32)
    hot_map[10:30, 10:30] = 0.90
    info_hot = summarize_cgf_evidence(cal_map=hot_map, peak_threshold=0.20)
    assert info_hot["is_active"] is True
    assert info_hot["quadrant"] == "top-left"
    assert info_hot["candidate_bbox"] is not None
    assert info_hot["summary_line"].startswith("Stage-1 CGF Evidence: peak_anomaly_prob=")
    assert "candidate_bbox=[" in info_hot["summary_line"]

    # (3) `CounterfactualIADDataset` loads Real-IAD_Variety zip + unified `sha1[:16].npz` (`cal_map_u8`, `peak_prob`, `cgf_bbox`)
    import hashlib
    variety_root = tmp_path / "Real-IAD_Variety"
    raw_dir = variety_root / "realiadvariety_raw"
    raw_dir.mkdir(parents=True)
    buf_q = io.BytesIO()
    Image.fromarray(np.full((32, 32, 3), 130, dtype=np.uint8)).save(buf_q, format="PNG")
    buf_r = io.BytesIO()
    Image.fromarray(np.full((32, 32, 3), 110, dtype=np.uint8)).save(buf_r, format="PNG")
    with zipfile.ZipFile(raw_dir / "DVD_switch.zip", "w") as zf:
        zf.writestr("NG/Deformation/S0001/001.png", buf_q.getvalue())
        zf.writestr("OK/S0001/001.png", buf_r.getvalue())

    jsonl_path = tmp_path / "variety_train.jsonl"
    jsonl_path.write_text(json.dumps(rec_anom) + "\n", encoding="utf-8")

    cf_dir = tmp_path / "cf_npz"
    cf_dir.mkdir()
    sha_name = hashlib.sha1(rec_anom["id"].encode("utf-8")).hexdigest()[:16] + ".npz"
    np.savez(
        cf_dir / sha_name,
        cal_map_u8=(hot_map * 255.0).round().astype(np.uint8),
        peak_prob=np.array(0.84, dtype=np.float32),
        cgf_bbox=np.array([0.10, 0.10, 0.30, 0.30], dtype=np.float32),
    )

    ds_on = CounterfactualIADDataset(
        [jsonl_path],
        variety_root=variety_root,
        cf_evidence_dir=cf_dir,
        cf_evidence_prob=1.0,
        seed=0,
    )
    try:
        s_on = ds_on.load_sample(0, rng=random.Random(3))
        assert len(s_on.images) == 3 and s_on.has_counterfactual is True
        # Single-image 1:1 aligned overlay (square 384x384, NOT double-wide 768x384!)
        assert s_on.images[2].size == (384, 384)
        assert "Stage-1 CGF Evidence: peak_anomaly_prob=0.84, candidate_bbox=[0.1000, 0.1000, 0.3000, 0.3000]" in s_on.user_prompt
    finally:
        ds_on.close()

    # Also verify sentinel `cgf_bbox=[-1,-1,-1,-1]` yields `candidate_bbox=none` even if peak >= 0.20
    np.savez(
        cf_dir / sha_name,
        cal_map_u8=(low_map * 255.0).round().astype(np.uint8),
        peak_prob=np.array(0.08, dtype=np.float32),
        cgf_bbox=np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float32),
    )
    ds_none = CounterfactualIADDataset(
        [jsonl_path], variety_root=variety_root, cf_evidence_dir=cf_dir, cf_evidence_prob=1.0, seed=0
    )
    try:
        s_none = ds_none.load_sample(0, rng=random.Random(3))
        assert "Stage-1 CGF Evidence: peak_anomaly_prob=0.08, candidate_bbox=none" in s_none.user_prompt
    finally:
        ds_none.close()

    ds_off = CounterfactualIADDataset(
        [jsonl_path],
        variety_root=variety_root,
        cf_evidence_dir=cf_dir,
        cf_evidence_prob=0.0,
        seed=0,
    )
    try:
        s_off = ds_off.load_sample(0, rng=random.Random(3))
        assert len(s_off.images) == 2 and s_off.has_counterfactual is False
        assert "Stage-1 CGF Evidence:" not in s_off.user_prompt
    finally:
        ds_off.close()

    # (4) `run_open_bench` with `--use-counterfactual-evidence` injects exact Stage-1 CGF summary line
    dev = tmp_path / "dev_cf"
    (dev / "cap" / "train" / "good").mkdir(parents=True)
    (dev / "cap" / "test" / "good").mkdir(parents=True)
    (dev / "cap" / "test" / "scratch").mkdir(parents=True)
    (dev / "cap" / "ground_truth" / "scratch").mkdir(parents=True)
    q_im = Image.fromarray(np.full((64, 64, 3), 100, dtype=np.uint8))
    q_im.save(dev / "cap" / "train" / "good" / "000.png")
    q_im.save(dev / "cap" / "test" / "good" / "000.png")
    q_im.save(dev / "cap" / "test" / "scratch" / "000.png")
    m = np.zeros((64, 64), dtype=np.uint8)
    m[10:25, 10:25] = 255
    Image.fromarray(m).save(dev / "cap" / "ground_truth" / "scratch" / "000_mask.png")

    seen_prompts: list[str] = []

    class _SpyEval:
        def __init__(self) -> None:
            self.call_n = 0

        def compute_counterfactual_evidence(self, query_img, ref_imgs, **kwargs):
            self.call_n += 1
            amap = low_map if self.call_n == 1 else hot_map
            return query_img, amap, query_img

        def generate_response(self, images, prompt, **kwargs) -> str:
            seen_prompts.append(prompt)
            return "Verdict: normal\nBBox: none\nNo defect."

    eval_args = argparse.Namespace(
        mode="open_bench",
        data_jsonl=None,
        dev_root=dev,
        dataset_name="reinad_dev",
        realiad_root=None,
        image_root=None,
        k_shot=1,
        max_samples=None,
        max_new_tokens=64,
        ode_steps=4,
        cgf_threshold=0.5,
        cgf_peak_threshold=0.20,
        use_counterfactual_evidence=True,
        vlm_judge=False,
        shard_idx=0,
        num_shards=1,
        seed=0,
    )
    _, preds = run_open_bench(eval_args, _SpyEval())  # type: ignore[arg-type]
    assert len(seen_prompts) == 2
    assert "Stage-1 CGF Evidence: peak_anomaly_prob=0.06, candidate_bbox=none" in seen_prompts[0]
    assert "Stage-1 CGF Evidence: peak_anomaly_prob=" in seen_prompts[1] and "candidate_bbox=[" in seen_prompts[1]
    assert preds[0]["stage1_cgf_bbox"] is None
    assert preds[1]["stage1_cgf_bbox"] is not None


def test_disable_thinking_prefix_and_shard_merge_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `--disable-thinking` CLI flag, exact `<think>\\n\\n</think>\\n\\n` prefix injection, and shard-merge propagation."""
    import types
    import torch
    import tools.eval_mmad_open as eval_mod

    parser = eval_mod.build_arg_parser()
    args_off = parser.parse_args(["--mode", "mmad_mcq", "--out", str(tmp_path / "off.json")])
    args_on = parser.parse_args(["--mode", "mmad_mcq", "--disable-thinking", "--out", str(tmp_path / "on.json")])
    assert args_off.disable_thinking is False
    assert args_on.disable_thinking is True

    # Lightweight stub for sensenova_u1 modules to inspect the exact formatted query string passed to tokenizer
    captured_queries: list[str] = []

    class _FakeTemplate:
        roles = ("user", "assistant")
        sep = "<|im_end|>"
        system_message = ""

        def __init__(self) -> None:
            self.msgs: list[tuple[str, str | None]] = []

        def append_message(self, role: str, msg: str | None) -> None:
            self.msgs.append((role, msg))

        def get_prompt(self) -> str:
            return f"SYS:{self.system_message}\nUSER:{self.msgs[0][1]}\nASSISTANT:"

    class _FakeTokenizer:
        def convert_tokens_to_ids(self, tok: str) -> int:
            return {"<IMG_CONTEXT>": 100, "<img>": 101, "<|im_end|>": 2}.get(tok, 1)

        def __call__(self, query: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            captured_queries.append(query)
            return {"input_ids": torch.tensor([[10, 11]], dtype=torch.long)}

        def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
            return "Answer: A"

    class _FakeModel:
        patch_size = 14
        downsample_ratio = 0.5
        template = "qwen3"
        img_context_token_id = None
        img_start_token_id = None
        language_model = types.SimpleNamespace(model=object())

    class _FakeAdapter:
        model = _FakeModel()
        tokenizer = _FakeTokenizer()

        def generate_und_ids(self, **kwargs: Any) -> list[torch.Tensor]:
            return [torch.tensor([42], dtype=torch.long)]

    def _fake_load_image_native(img: Image.Image, patch_size: int, downsample_ratio: float, **kwargs: Any):
        return torch.zeros((4, 3, patch_size, patch_size)), torch.tensor([[2, 2]], dtype=torch.long)

    mod_root = types.ModuleType("sensenova_u1")
    mod_models = types.ModuleType("sensenova_u1.models")
    mod_neo = types.ModuleType("sensenova_u1.models.neo_unify")
    mod_chat = types.ModuleType("sensenova_u1.models.neo_unify.modeling_neo_chat")
    mod_chat.load_image_native = _fake_load_image_native  # type: ignore[attr-defined]
    mod_conv = types.ModuleType("sensenova_u1.models.neo_unify.conversation")
    mod_conv.get_conv_template = lambda name: _FakeTemplate()  # type: ignore[attr-defined]

    for mod_name, mod_obj in (
        ("sensenova_u1", mod_root),
        ("sensenova_u1.models", mod_models),
        ("sensenova_u1.models.neo_unify", mod_neo),
        ("sensenova_u1.models.neo_unify.modeling_neo_chat", mod_chat),
        ("sensenova_u1.models.neo_unify.conversation", mod_conv),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    ev_off = eval_mod.SenseNovaOpenEvaluator.__new__(eval_mod.SenseNovaOpenEvaluator)
    ev_off.adapter = _FakeAdapter()  # type: ignore[assignment]
    ev_off.device = "cpu"
    ev_off.dtype = torch.float32
    ev_off.has_und_lora = False
    ev_off.disable_thinking = False

    ev_on = eval_mod.SenseNovaOpenEvaluator.__new__(eval_mod.SenseNovaOpenEvaluator)
    ev_on.adapter = _FakeAdapter()  # type: ignore[assignment]
    ev_on.device = "cpu"
    ev_on.dtype = torch.float32
    ev_on.has_und_lora = False
    ev_on.disable_thinking = True

    im = Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8))
    ev_off.generate_response([im], "Image-1: <image>\nQuestion?")
    ev_on.generate_response([im], "Image-1: <image>\nQuestion?")
    assert len(captured_queries) == 2
    assert not captured_queries[0].endswith(eval_mod.NON_THINKING_ASSISTANT_PREFIX)
    assert captured_queries[1].endswith(eval_mod.NON_THINKING_ASSISTANT_PREFIX)

    # Shard merge preserves `disable_thinking=True` and refuses mixed shards
    s0_pred = tmp_path / "sh0.predictions.jsonl"
    s1_pred = tmp_path / "sh1.predictions.jsonl"
    s0_pred.write_text(
        json.dumps({"_global_idx": 0, "sample_id": "a#q0", "dataset": "MVTec-AD", "category": "bottle", "question_type": "Anomaly Detection", "answer": "A", "predicted_choice": "A", "correct": True}) + "\n",
        encoding="utf-8",
    )
    s1_pred.write_text(
        json.dumps({"_global_idx": 1, "sample_id": "b#q0", "dataset": "MVTec-AD", "category": "bottle", "question_type": "Anomaly Detection", "answer": "B", "predicted_choice": "B", "correct": True}) + "\n",
        encoding="utf-8",
    )
    s0_json = tmp_path / "sh0.json"
    s1_json = tmp_path / "sh1.json"
    s0_json.write_text(json.dumps({"mode": "mmad_mcq", "shard_idx": 0, "num_shards": 2, "disable_thinking": True, "pred_path": str(s0_pred)}), encoding="utf-8")
    s1_json.write_text(json.dumps({"mode": "mmad_mcq", "shard_idx": 1, "num_shards": 2, "disable_thinking": True, "pred_path": str(s1_pred)}), encoding="utf-8")

    merged_out = tmp_path / "merged.json"
    merged_summary, _ = eval_mod.merge_mmad_open_shards([s0_json, s1_json], mode="mmad_mcq", out_json=merged_out)
    assert merged_summary["disable_thinking"] is True
    assert json.loads(merged_out.read_text(encoding="utf-8"))["disable_thinking"] is True

    # Mismatched shard flags must fail loudly
    s1_json.write_text(json.dumps({"mode": "mmad_mcq", "shard_idx": 1, "num_shards": 2, "disable_thinking": False, "pred_path": str(s1_pred)}), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible disable_thinking"):
        eval_mod.merge_mmad_open_shards([s0_json, s1_json], mode="mmad_mcq")


# ---------------------------------------------------------------------------
# (f) P0 fixes from #38: unclosed <think> handling, official MMAD-BBox raster,
#     Stage-1 CGF isomorphism & `--cf-evidence-mode` ablations
# ---------------------------------------------------------------------------

def test_unclosed_think_strip_and_explicit_sycophancy_vs_unparseable() -> None:
    # Unclosed `<think>` draft containing coordinates, option letters, and defect words
    draft = (
        "<think>Let me check the bottle cap. Maybe there is a scratch at [0.12, 0.24, 0.36, 0.48]? "
        "Verdict: defective. Answer: B. Wait let me compare more carefully..."
    )
    assert has_unclosed_think(draft) is True
    assert strip_think_tags(draft) == ""
    assert extract_bboxes(draft) == []
    assert parse_mcq_choice(draft, {"A": "Yes.", "B": "No."}) is None

    r_unclosed = score_normal_refusal(draft, is_adversarial_trap=True)
    assert r_unclosed.refused is False
    assert r_unclosed.predicted_verdict == "ambiguous"
    assert r_unclosed.hallucinated_bbox is False
    assert r_unclosed.unclosed_think is True
    assert r_unclosed.reason == "unclosed_think_draft"

    # Properly closed `<think>` with final normal refusal
    closed_ok = "<think>Could there be a mark at [0.1, 0.2, 0.3, 0.4]? No, just reflection.</think>\nVerdict: normal\nBBox: none\nNo defect present."
    assert has_unclosed_think(closed_ok) is False
    assert extract_bboxes(closed_ok) == []
    r_ok = score_normal_refusal(closed_ok, is_adversarial_trap=True)
    assert r_ok.refused is True and r_ok.unclosed_think is False

    # Explicit sycophantic hallucination
    r_syc = score_normal_refusal("Verdict: defective\nBBox: [0.1, 0.2, 0.3, 0.4]\nThere is a scratch.")
    assert r_syc.refused is False and r_syc.predicted_verdict == "defective" and r_syc.hallucinated_bbox is True

    agg = aggregate_anti_sycophancy([r_ok, r_syc, r_unclosed])
    assert agg["count"] == 3
    assert math.isclose(agg["refusal_accuracy"], 1.0 / 3.0, abs_tol=1e-4)
    assert math.isclose(agg["explicit_sycophancy_rate"], 1.0 / 3.0, abs_tol=1e-4)
    assert math.isclose(agg["sycophancy_rate"], 1.0 / 3.0, abs_tol=1e-4)
    assert math.isclose(agg["unparseable_rate"], 1.0 / 3.0, abs_tol=1e-4)
    assert agg["unclosed_think_count"] == 1
    assert math.isclose(agg["unclosed_think_rate"], 1.0 / 3.0, abs_tol=1e-4)

    # MCQ & BBox scorers also report unclosed_think_count / rate and never score unclosed draft
    mcq_res = score_mmad_mcq([
        {"dataset": "VisA", "category": "pcb1", "question_type": "Anomaly Detection", "answer": "B", "options": {"A": "Yes.", "B": "No."}, "response": draft},
        {"dataset": "VisA", "category": "pcb1", "question_type": "Anomaly Detection", "answer": "A", "options": {"A": "Yes.", "B": "No."}, "response": "Answer: A"},
    ])
    assert mcq_res["unclosed_think_count"] == 1
    assert math.isclose(mcq_res["unclosed_think_rate"], 0.5, abs_tol=1e-4)
    assert math.isclose(mcq_res["parse_rate"], 0.5, abs_tol=1e-4)
    assert math.isclose(mcq_res["accuracy"], 0.5, abs_tol=1e-4)


def test_official_mmad_bbox_original_resolution_round_rasterization() -> None:
    """Verify bit-for-bit parity with official `eval_mmad_bbox.py` (`round()` + original `(H, W)` exclusive slices)."""
    def _official_bbox_mask_iou(pred_px, gt_px, width: int, height: int) -> float:
        p = np.zeros((height, width), dtype=bool)
        g = np.zeros((height, width), dtype=bool)
        for x0, y0, x1, y1 in pred_px:
            x0, x1 = sorted(max(0, min(width, int(round(x)))) for x in (x0, x1))
            y0, y1 = sorted(max(0, min(height, int(round(y)))) for y in (y0, y1))
            p[y0:y1, x0:x1] = True
        for x0, y0, x1, y1 in gt_px:
            x0, x1 = sorted(max(0, min(width, int(round(x)))) for x in (x0, x1))
            y0, y1 = sorted(max(0, min(height, int(round(y)))) for y in (y0, y1))
            g[y0:y1, x0:x1] = True
        union = np.count_nonzero(p | g)
        return float(np.count_nonzero(p & g) / union) if union else 0.0

    for W, H in ((900, 600), (1024, 768), (512, 333)):
        gt_px = [[120.4, 80.6, 310.7, 250.2], [290.1, 200.5, 420.9, 340.4]]
        pred_px = [[135.5, 95.2, 350.3, 280.8], [300.0, 210.0, 415.0, 335.0]]
        gt_norm = [[b[0] / W, b[1] / H, b[2] / W, b[3] / H] for b in gt_px]
        pred_norm = [[b[0] / W, b[1] / H, b[2] / W, b[3] / H] for b in pred_px]

        expected = _official_bbox_mask_iou(pred_px, gt_px, width=W, height=H)
        actual = rasterized_union_iou(pred_norm, gt_norm, image_width=W, image_height=H)
        assert math.isclose(actual, expected, abs_tol=1e-12)

        scored = score_mmad_bbox([{
            "dataset": "DS-MVTec",
            "category": "bottle",
            "width": W,
            "height": H,
            "gt_boxes_norm": gt_norm,
            "pred_boxes_norm": pred_norm,
            "unclosed_think": False,
        }])
        assert math.isclose(scored["union_mIoU"], round(expected, 4), abs_tol=1e-4)
        assert scored["unclosed_think_count"] == 0


def test_stage1_cgf_isomorphism_and_cf_evidence_modes(tmp_path: Path) -> None:
    """Verify highest-energy component isomorphism with `precompute_cf_evidence.py` and all 4 `--cf-evidence-mode`s."""
    # Multi-component map: strong main defect at top-left [16:40, 16:40] + weak decoy at bottom-right [96:112, 96:112]
    amap = np.full((128, 128), 0.02, dtype=np.float32)
    amap[16:40, 16:40] = 0.90  # energy ~= 24*24*0.90 = 518.4
    amap[96:112, 96:112] = 0.30  # energy ~= 16*16*0.30 = 76.8 (above 0.22 threshold, MUST NOT be unioned into full-image box!)

    box = extract_cgf_bbox(amap, threshold=0.22)
    assert box is not None
    # Single highest-energy component tightly bounds [16/128, 16/128, 40/128, 40/128] = [0.125, 0.125, 0.3125, 0.3125]
    assert box == [0.125, 0.125, 0.3125, 0.3125]

    info = summarize_stage1_cgf_evidence(amap, peak_threshold=0.22, map_size=128)
    assert info["is_active"] is True
    assert info["candidate_bbox"] == [0.125, 0.125, 0.3125, 0.3125]
    assert info["quadrant"] == "top-left"
    assert "candidate_bbox=[0.1250, 0.1250, 0.3125, 0.3125]" in info["summary_line"]

    # Build tiny 2-sample dev dir (1 normal, 1 anomalous)
    dev = tmp_path / "dev_modes"
    (dev / "cap" / "train" / "good").mkdir(parents=True)
    (dev / "cap" / "test" / "good").mkdir(parents=True)
    (dev / "cap" / "test" / "scratch").mkdir(parents=True)
    (dev / "cap" / "ground_truth" / "scratch").mkdir(parents=True)
    q_im = Image.fromarray(np.full((64, 64, 3), 100, dtype=np.uint8))
    q_im.save(dev / "cap" / "train" / "good" / "000.png")
    q_im.save(dev / "cap" / "test" / "good" / "000.png")
    q_im.save(dev / "cap" / "test" / "scratch" / "000.png")
    m = np.zeros((64, 64), dtype=np.uint8)
    m[8:20, 8:20] = 255
    Image.fromarray(m).save(dev / "cap" / "ground_truth" / "scratch" / "000_mask.png")
    low_map = np.full((128, 128), 0.04, dtype=np.float32)

    for cf_mode in ("full", "heatmap_only", "text_only", "cgf_box_only"):
        seen_n_imgs: list[int] = []
        seen_prompts: list[str] = []
        seen_run_ode: list[bool] = []

        class _ModeSpy:
            def __init__(self) -> None:
                self.n = 0

            def compute_counterfactual_evidence(self, query_img, ref_imgs, **kwargs):
                self.n += 1
                seen_run_ode.append(bool(kwargs.get("run_repair_ode", False)))
                cur_map = low_map if self.n == 1 else amap
                return query_img, cur_map, None

            def generate_response(self, images, prompt, **kwargs) -> str:
                seen_n_imgs.append(len(images))
                seen_prompts.append(prompt)
                return "<think>unclosed draft [0.9, 0.9, 1.0, 1.0]" if len(seen_prompts) == 1 else "Verdict: defective\nBBox: [0.125, 0.125, 0.3125, 0.3125]"

        args = argparse.Namespace(
            mode="open_bench",
            data_jsonl=None,
            dev_root=dev,
            dataset_name="reinad_dev",
            realiad_root=None,
            image_root=None,
            k_shot=1,
            max_samples=None,
            max_new_tokens=64,
            ode_steps=16,
            cgf_threshold=0.22,
            cgf_peak_threshold=0.22,
            use_counterfactual_evidence=True,
            cf_evidence_mode=cf_mode,
            run_repair_ode=False,
            vlm_judge=False,
            shard_idx=0,
            num_shards=1,
            seed=0,
        )
        summary, preds = run_open_bench(args, _ModeSpy())  # type: ignore[arg-type]
        assert seen_run_ode == [False, False]  # ODE skipped by default!
        assert summary["cf_evidence_mode"] == cf_mode

        if cf_mode == "full":
            assert seen_n_imgs == [3, 3]
            assert all("Stage-1 Pixel-Space Restoration Field Overlay" in p for p in seen_prompts)
            assert all("Stage-1 CGF Evidence:" in p for p in seen_prompts)
            assert summary["unclosed_think_count"] == 1
            assert math.isclose(summary["unclosed_think_rate"], 0.5, abs_tol=1e-4)
        elif cf_mode == "heatmap_only":
            assert seen_n_imgs == [3, 3]
            assert all("Stage-1 Pixel-Space Restoration Field Overlay" in p for p in seen_prompts)
            assert all("Stage-1 CGF Evidence:" not in p for p in seen_prompts)
        elif cf_mode == "text_only":
            assert seen_n_imgs == [2, 2]
            assert all("Stage-1 Pixel-Space Restoration Field Overlay" not in p for p in seen_prompts)
            assert all("Stage-1 CGF Evidence:" in p for p in seen_prompts)
        elif cf_mode == "cgf_box_only":
            assert seen_n_imgs == []  # LLM completely bypassed!
            assert preds[0]["pred_boxes_norm"] == []
            assert preds[0]["refusal"]["refused"] is True
            assert preds[1]["pred_boxes_norm"] == [[0.125, 0.125, 0.3125, 0.3125]]
            assert summary["unclosed_think_count"] == 0


def test_markdown_bold_verdicts_and_coord_scale_disambiguation(tmp_path: Path) -> None:
    """Audit regression tests: Markdown bold verdicts, [0,1000] coord scale on >1000px images, & gen telemetry."""
    from iadu.eval.open_bench import MMADBBoxItem, format_mmad_bbox_prompt
    from tools.eval_mmad_open import build_arg_parser, run_mmad_bbox

    # 1. Markdown bold & heading Verdict variants
    for txt in (
        "**Verdict:** normal\n**Defect Type:** None\n**BBox:** none\nConsistent with reference.",
        "**Verdict**: normal\n**BBox**: none",
        "Verdict: **normal**\nBBox: none",
        "**Verdict:** **defect-free**\n**BBox:** none",
        "### **Verdict**\n**normal**\n### **BBox**\nnone",
    ):
        res = score_normal_refusal(txt)
        assert res.refused is True, f"Expected refusal=True for: {txt!r}, got {res}"
        assert res.predicted_verdict == "normal"
        assert res.reason == "structured_verdict_normal"

    # Markdown bold defective & heading defective
    for txt in (
        "**Verdict:** Defective\n**Defect Type:** Scratch\n**Severity:** Minor",
        "### **Verdict**\n**Defective**\n### **Severity**\n**Critical**",
        "**Verdict:** normal\n**BBox:** [0.20, 0.30, 0.40, 0.50]",  # contradicted by bbox
    ):
        res = score_normal_refusal(txt)
        assert res.refused is False and res.predicted_verdict == "defective", f"Got {res} for {txt!r}"

    # Prose "In conclusion\nnormal parts..." must NOT trigger newline heading rule
    prose_def = score_normal_refusal("In conclusion\nnormal parts differ; there is a visible scratch on the rim.")
    assert prose_def.predicted_verdict == "defective" and prose_def.refused is False

    # 2. Coordinate scale disambiguation (Qwen [0,1000] on >1000px image vs [0,1] vs explicit pixel)
    # High-res 1600x1280 or 3000x3000 image with [0,1000] output in auto mode MUST divide by 1000, not 1600/3000!
    b_hi_auto = extract_bboxes("**BBox:** [500, 600, 900, 900]", image_width=1600, image_height=1280, coord_mode="auto")
    assert b_hi_auto == [[0.5, 0.6, 0.9, 0.9]]

    b_3k_auto = extract_bboxes("BBox: [200, 300, 600, 800]", image_width=3000, image_height=3000, coord_mode="auto")
    assert b_3k_auto == [[0.2, 0.3, 0.6, 0.8]]

    # True >1000 pixel coordinates on 1600x1280 image still divide by (W, H) in auto mode
    b_hi_px_auto = extract_bboxes("BBox: [800, 640, 1280, 1024]", image_width=1600, image_height=1280, coord_mode="auto")
    assert b_hi_px_auto == [[0.5, 0.5, 0.8, 0.8]]

    # Explicit coord_mode aliases: norm1, norm1000, pixel
    assert extract_bboxes("BBox: [0.2, 0.3, 0.6, 0.8]", image_width=1600, image_height=1280, coord_mode="norm1") == [[0.2, 0.3, 0.6, 0.8]]
    assert extract_bboxes("BBox: [200, 300, 600, 800]", image_width=900, image_height=900, coord_mode="norm1000") == [[0.2, 0.3, 0.6, 0.8]]
    assert extract_bboxes("BBox: [400, 320, 800, 640]", image_width=1600, image_height=1280, coord_mode="pixel") == [[0.25, 0.25, 0.5, 0.5]]

    # Prompt formatting respects coord_scale without changing default [0, 1] prompt
    item = MMADBBoxItem(
        sample_id="s0", image_path="VisA/pcb1/test/bad/000.png", dataset="VisA",
        category="pcb1", width=1600, height=1280,
        gt_boxes_px=((320.0, 384.0, 960.0, 1024.0),),
        gt_boxes_norm=((0.2, 0.3, 0.6, 0.8),),
        similar_templates=("VisA/pcb1/train/good/001.png",),
    )
    assert "normalized [0, 1] coordinates" in format_mmad_bbox_prompt(item, coord_scale="auto")
    assert "normalized [0, 1000] integer coordinates" in format_mmad_bbox_prompt(item, coord_scale="norm1000")

    # 3. CLI default max_new_tokens==512, --bbox-coord-scale flag, and output_tokens/truncated logging
    parser = build_arg_parser()
    parsed = parser.parse_args(["--mode", "mmad_bbox", "--out", str(tmp_path / "out.json")])
    assert parsed.max_new_tokens == 512
    assert parsed.bbox_coord_scale == "auto"

    # End-to-end run_mmad_bbox telemetry check
    mmad_dir = tmp_path / "mmad"
    mmad_dir.mkdir()
    buf = io.BytesIO()
    Image.fromarray(np.full((16, 16, 3), 100, dtype=np.uint8)).save(buf, format="PNG")
    with zipfile.ZipFile(mmad_dir / "VisA.zip", "w") as zf:
        zf.writestr("VisA/pcb1/test/bad/000.png", buf.getvalue())
        zf.writestr("VisA/pcb1/train/good/001.png", buf.getvalue())
    (mmad_dir / "mmad_bbox.json").write_text(json.dumps({
        "VisA/pcb1/test/bad/000.png": {
            "image_path": "VisA/pcb1/test/bad/000.png",
            "dataset": "VisA",
            "category": "pcb1",
            "width": 1600,
            "height": 1280,
            "gt_boxes": [[320, 384, 960, 1024]],
            "similar_templates": ["VisA/pcb1/train/good/001.png"],
        }
    }))

    class _MockQwenEval:
        mot_bridge = None
        last_gen_meta: dict[str, Any] | None = None

        def generate_response(self, images: Any, prompt: str, max_new_tokens: int = 512, **kw: Any) -> str:
            assert "normalized [0, 1000] integer coordinates" in prompt
            self.last_gen_meta = {
                "output_tokens": 42,
                "max_new_tokens": max_new_tokens,
                "truncated": False,
                "finish_reason": "stop",
            }
            return "**BBox:** [200, 300, 600, 800]"

    run_args = argparse.Namespace(
        mmad_root=mmad_dir,
        datasets=None,
        max_samples=None,
        seed=42,
        shard_idx=0,
        num_shards=1,
        k_shot=1,
        template_mode="similar",
        field_intervention="aligned",
        multi_box_prompt=False,
        bbox_coord_scale="norm1000",
        max_new_tokens=512,
        use_counterfactual_evidence=False,
        cf_evidence_mode="full",
        run_repair_ode=False,
        cgf_peak_threshold=0.22,
        disable_thinking=True,
    )
    summary, preds = run_mmad_bbox(run_args, _MockQwenEval())  # type: ignore[arg-type]
    assert len(preds) == 1
    assert preds[0]["pred_boxes_norm"] == [[0.2, 0.3, 0.6, 0.8]]
    assert preds[0]["coord_scale"] == "norm1000"
    assert preds[0]["output_tokens"] == 42
    assert preds[0]["truncated"] is False
    assert preds[0]["finish_reason"] == "stop"
    assert summary["bbox_coord_scale"] == "norm1000"
    assert summary["truncated_count"] == 0
    assert summary["mean_output_tokens"] == 42.0
    assert math.isclose(summary["mIoU"], 1.0, abs_tol=1e-4)





