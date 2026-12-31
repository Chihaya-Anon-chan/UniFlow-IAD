"""CPU unit tests for zero-leakage zip/h5 perceptual-hash auditor and locked held-out suite."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from iadu.fixpoint.cgf import CGFOutput, MonotoneFieldCalibrator
from iadu.fixpoint.radio_comparator import GeometricResidual
import tools.eval_heldout_suite as eval_suite
from tools.audit_zero_leakage_zips import (
    audit_zero_leakage,
    is_junk_member,
    is_mask_path,
    main as audit_main,
)
from tools.eval_heldout_suite import (
    FixpointCoupledScorer,
    ZipImageStore,
    _compute_sensenova_cgf,
    _load_s1_checkpoint,
    assert_heldout_final_allowed,
    evaluate_zip_dataset,
    load_heldout_zip,
    main as eval_main,
    sample_nested_references,
    validate_checkpoint_dir,
)


def _img_bytes(arr: np.ndarray, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    im = Image.fromarray(arr.astype(np.uint8))
    if fmt.upper() == "JPEG":
        im = im.convert("RGB")
        im.save(buf, format="JPEG", quality=92)
    else:
        im.save(buf, format=fmt)
    return buf.getvalue()


def _make_pattern(seed: int, size: int = 64) -> np.ndarray:
    """Create a rich, distinct synthetic RGB texture with strong low-frequency structure for pHash."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    # Mix random low-frequency 2D Fourier modes so different seeds have large Hamming distance
    img = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        field = np.zeros((size, size), dtype=np.float32)
        for _ in range(5):
            fx = rng.uniform(0.5, 4.0)
            fy = rng.uniform(0.5, 4.0)
            ph = rng.uniform(0.0, 2.0 * np.pi)
            amp = rng.uniform(0.5, 1.5)
            field += amp * np.sin(2.0 * np.pi * (fx * xx + fy * yy) + ph)
        field = (field - field.min()) / max(float(field.max() - field.min()), 1e-6)
        img[..., c] = field * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


def _make_mask(h: int, w: int, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    for y0, y1, x0, x1 in boxes:
        m[y0:y1, x0:x1] = 255
    return m


# ---------------------------------------------------------------------------
# (a) Exact & near-duplicate detection across zips + mask exclusion + h5
# ---------------------------------------------------------------------------

def test_exact_and_near_duplicate_detection_across_zips(tmp_path: Path):
    held_zip = tmp_path / "heldout_mvtec.zip"
    src_zip = tmp_path / "source_realiad.zip"

    img_exact = _make_pattern(101)
    img_near_base = _make_pattern(202)
    # Near-duplicate: JPEG recompression + tiny brightness jitter
    img_near_mod = np.clip(img_near_base.astype(np.int16) + 3, 0, 255).astype(np.uint8)
    img_unique_h = _make_pattern(303)
    img_unique_s = _make_pattern(404)
    # Shared identical all-white mask PNG that MUST be ignored when exclude_masks=True
    same_mask = _make_mask(64, 64, [(10, 40, 10, 40)])

    with zipfile.ZipFile(held_zip, "w") as zf:
        zf.writestr("MVTec-AD/bottle/test/broken/000.png", _img_bytes(img_exact, "PNG"))
        zf.writestr("MVTec-AD/bottle/test/broken/001.png", _img_bytes(img_near_base, "PNG"))
        zf.writestr("MVTec-AD/bottle/train/good/002.png", _img_bytes(img_unique_h, "PNG"))
        zf.writestr("MVTec-AD/bottle/ground_truth/broken/000_mask.png", _img_bytes(same_mask, "PNG"))
        # macOS AppleDouble junk must be skipped cleanly
        zf.writestr("__MACOSX/MVTec-AD/bottle/test/broken/._000.png", b"not-a-valid-png")

    with zipfile.ZipFile(src_zip, "w") as zf:
        # Exact duplicate of 000.png
        zf.writestr("audiojack/NG/BX/S0001/exact_dup.jpg", _img_bytes(img_exact, "PNG"))
        # Real-IAD sibling mask PNG matching exact_dup.jpg -> MUST be skipped by --exclude-masks
        zf.writestr("audiojack/NG/BX/S0001/exact_dup.png", _img_bytes(same_mask, "PNG"))
        # Near duplicate of 001.png (JPEG compressed + +3 brightness)
        zf.writestr("audiojack/NG/BX/S0002/near_dup.jpg", _img_bytes(img_near_mod, "JPEG"))
        # Unique source image
        zf.writestr("audiojack/OK/S0003/clean_src.jpg", _img_bytes(img_unique_s, "JPEG"))

    cert = audit_zero_leakage(
        sources={"Real-IAD": [src_zip]},
        heldout={"MVTec-AD": [held_zip]},
        max_hamming=6,
        exclude_masks=True,
        workers=2,
    )

    assert cert["status"] == "FAIL_OVERLAP_DETECTED"
    assert cert["summary"]["zero_leakage_verified"] is False
    # 3 real source images (sibling exact_dup.png mask excluded) & 3 real held-out images (ground_truth mask excluded)
    assert cert["sources"]["Real-IAD"]["hashed_images"] == 3
    assert cert["sources"]["Real-IAD"]["skipped_masks"] == 1
    assert cert["heldout"]["MVTec-AD"]["hashed_images"] == 3
    assert cert["heldout"]["MVTec-AD"]["skipped_masks"] == 1

    cell = cert["matrix"]["Real-IAD"]["MVTec-AD"]
    assert cell["source_count"] == 3
    assert cell["heldout_count"] == 3
    assert cell["match_count"] == 2
    assert cell["exact_match_count"] >= 1
    assert cell["overlap_rate_pct"] == pytest.approx(200.0 / 3.0, rel=1e-4)

    matched_src_ids = {m["source_id"] for m in cell["nearest_matches"]}
    assert any(sid.endswith("::audiojack/NG/BX/S0001/exact_dup.jpg") for sid in matched_src_ids)
    assert any(sid.endswith("::audiojack/NG/BX/S0002/near_dup.jpg") for sid in matched_src_ids)
    # Closest match should be the exact duplicate with combined_dist == 0
    assert cell["nearest_matches"][0]["combined_dist"] == 0
    assert cell["nearest_matches"][0]["dhash_dist"] == 0
    assert cell["nearest_matches"][0]["ahash_dist"] == 0


def test_mask_and_junk_filters():
    assert is_junk_member("__MACOSX/MVTec-AD/bottle/._000.png")
    assert is_junk_member("VisA/candle/.DS_Store")
    assert is_junk_member("VisA/candle/train/")
    assert not is_junk_member("VisA/candle/train/good/000.JPG")

    jpg_stems = {("audiojack/ng/bx/s0001", "img_001")}
    assert is_mask_path("MVTec-AD/bottle/ground_truth/broken/000_mask.png")
    assert is_mask_path("VisA/pcb3/ground_truth/bad/002.png")
    assert is_mask_path("audiojack/NG/BX/S0001/img_001.png", jpg_stems=jpg_stems)
    # Real-IAD_Variety uses .png for RGB with NO sibling .jpg -> MUST NOT be treated as mask
    assert not is_mask_path("NG/Warpage/S0023/balun_0023.png", jpg_stems=set())
    assert not is_mask_path("MVTec-AD/bottle/train/good/000.png", jpg_stems=set())


def test_h5_source_audit_if_h5py_available(tmp_path: Path):
    h5py = pytest.importorskip("h5py")
    held_zip = tmp_path / "held.zip"
    src_h5 = tmp_path / "reinad_cat.h5"

    dup_img = _make_pattern(505)
    clean_img = _make_pattern(606)
    mask_arr = _make_mask(64, 64, [(5, 20, 5, 20)])

    with zipfile.ZipFile(held_zip, "w") as zf:
        zf.writestr("MVTec-AD/cat/test/bad/000.png", _img_bytes(dup_img, "PNG"))

    with h5py.File(src_h5, "w") as f:
        imgs = f.create_group("Images")
        masks = f.create_group("Masks")
        imgs.create_dataset("Anomaly_0", data=np.stack([dup_img, clean_img], axis=0))
        masks.create_dataset("Anomaly_0", data=np.stack([mask_arr, mask_arr], axis=0))

    cert = audit_zero_leakage(
        sources={"ReinAD": [src_h5]},
        heldout={"MVTec-AD": [held_zip]},
        max_hamming=6,
        exclude_masks=True,
        workers=1,
    )
    assert cert["sources"]["ReinAD"]["hashed_images"] == 2
    assert cert["sources"]["ReinAD"]["skipped_masks"] == 2
    assert cert["matrix"]["ReinAD"]["MVTec-AD"]["exact_match_count"] == 1


# ---------------------------------------------------------------------------
# (b) Zero-overlap clean certificate (API + CLI)
# ---------------------------------------------------------------------------

def test_zero_overlap_clean_certificate_cli(tmp_path: Path):
    src_zip = tmp_path / "RealIAD.zip"
    held_zip1 = tmp_path / "MVTec-AD.zip"
    held_zip2 = tmp_path / "VisA.zip"
    out_json = tmp_path / "zero_leakage_cert.json"

    with zipfile.ZipFile(src_zip, "w") as zf:
        for i in range(6):
            zf.writestr(f"part/OK/S{i:04d}/img_{i}.jpg", _img_bytes(_make_pattern(1000 + i * 17), "JPEG"))

    with zipfile.ZipFile(held_zip1, "w") as zf:
        for i in range(4):
            zf.writestr(f"MVTec-AD/screw/test/good/{i:03d}.png", _img_bytes(_make_pattern(2000 + i * 29), "PNG"))

    with zipfile.ZipFile(held_zip2, "w") as zf:
        for i in range(5):
            zf.writestr(f"VisA/pcb1/test/good/{i:03d}.JPG", _img_bytes(_make_pattern(3000 + i * 31), "JPEG"))

    rc = audit_main([
        "--sources", f"Real-IAD={src_zip}",
        "--heldout", f"MVTec-AD={held_zip1}", f"VisA={held_zip2}",
        "--max-hamming", "6",
        "--exclude-masks",
        "--workers", "2",
        "--fail-on-overlap",
        "--out", str(out_json),
    ])
    assert rc == 0
    assert out_json.is_file()

    cert = json.loads(out_json.read_text())
    assert cert["status"] == "PASS_ZERO_LEAKAGE"
    assert cert["scan_mode"] == "full"
    assert cert["summary"]["zero_leakage_verified"] is True
    assert cert["summary"]["total_source_images"] == 6
    assert cert["summary"]["total_heldout_images"] == 9
    assert cert["summary"]["total_matches"] == 0
    assert cert["summary"]["total_exact_matches"] == 0
    assert cert["summary"]["overlap_rate_pct"] == 0.0
    assert cert["summary"]["exact_overlap_rate_pct"] == 0.0
    assert cert["matrix"]["Real-IAD"]["MVTec-AD"]["match_count"] == 0
    assert cert["matrix"]["Real-IAD"]["MVTec-AD"]["nearest_matches"] == []
    assert cert["matrix"]["Real-IAD"]["VisA"]["heldout_count"] == 5
    assert cert["matrix"]["Real-IAD"]["VisA"]["min_dhash_dist"] > 6


# ---------------------------------------------------------------------------
# (c) eval_heldout_suite.py hard refusal without --allow-heldout-final
# ---------------------------------------------------------------------------

def test_eval_heldout_suite_refuses_without_allow_flag(tmp_path: Path, capsys):
    # Direct guard function
    with pytest.raises(PermissionError, match="LOCKED"):
        assert_heldout_final_allowed(False)
    assert_heldout_final_allowed(True)

    # In-process CLI invocation without --allow-heldout-final
    rc = eval_main([
        "--mode", "nn_dinov2",
        "--mmad-dir", str(tmp_path),
        "--out", str(tmp_path / "should_not_exist.json"),
    ])
    captured = capsys.readouterr()
    assert rc == 2
    assert "REFUSED" in captured.err
    assert "--allow-heldout-final" in captured.err
    assert not (tmp_path / "should_not_exist.json").exists()

    # Subprocess CLI invocation without --allow-heldout-final
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "tools" / "eval_heldout_suite.py"),
            "--mode", "fixpoint_coupled",
            "--out", str(tmp_path / "blocked.json"),
        ],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert proc.returncode == 2
    assert "REFUSED" in proc.stderr
    assert not (tmp_path / "blocked.json").exists()


# ---------------------------------------------------------------------------
# (d) Zip-direct MVTec / VisA / MVTec-LOCO / GoodsAD parser + width-bucket eval
# ---------------------------------------------------------------------------

def test_zip_direct_mvtec_and_visa_parsers(tmp_path: Path):
    # 1. MVTec-AD style zip (with wrapper folder, __MACOSX junk, _mask.png)
    mvtec_zip = tmp_path / "MVTec-AD.zip"
    with zipfile.ZipFile(mvtec_zip, "w") as zf:
        zf.writestr("__MACOSX/MVTec-AD/bottle/train/good/._000.png", b"junk")
        zf.writestr("MVTec-AD/bottle/train/good/000.png", _img_bytes(_make_pattern(10), "PNG"))
        zf.writestr("MVTec-AD/bottle/train/good/001.png", _img_bytes(_make_pattern(11), "PNG"))
        zf.writestr("MVTec-AD/bottle/test/good/000.png", _img_bytes(_make_pattern(12), "PNG"))
        zf.writestr("MVTec-AD/bottle/test/broken_large/000.png", _img_bytes(_make_pattern(13), "PNG"))
        zf.writestr(
            "MVTec-AD/bottle/ground_truth/broken_large/000_mask.png",
            _img_bytes(_make_mask(64, 64, [(10, 40, 10, 40)]), "PNG"),
        )

    mvtec_samples = load_heldout_zip(mvtec_zip, dataset_name="mvtec_ad")
    assert len(mvtec_samples) == 4
    tr = [s for s in mvtec_samples if s.split == "train"]
    te_good = [s for s in mvtec_samples if s.split == "test" and s.label == 0]
    te_anom = [s for s in mvtec_samples if s.split == "test" and s.label == 1]
    assert len(tr) == 2 and len(te_good) == 1 and len(te_anom) == 1
    assert te_anom[0].defect == "broken_large"
    assert te_anom[0].mask_members == ("MVTec-AD/bottle/ground_truth/broken_large/000_mask.png",)

    # 2. MMAD-style VisA zip (.JPG images, .png masks without _mask suffix)
    visa_mmad_zip = tmp_path / "VisA.zip"
    with zipfile.ZipFile(visa_mmad_zip, "w") as zf:
        zf.writestr("VisA/pcb3/train/good/0071.JPG", _img_bytes(_make_pattern(20), "JPEG"))
        zf.writestr("VisA/pcb3/test/good/0844.JPG", _img_bytes(_make_pattern(21), "JPEG"))
        zf.writestr("VisA/pcb3/test/bad/016.JPG", _img_bytes(_make_pattern(22), "JPEG"))
        zf.writestr(
            "VisA/pcb3/ground_truth/bad/016.png",
            _img_bytes(_make_mask(64, 64, [(20, 22, 10, 50)]), "PNG"),
        )

    visa_samples = load_heldout_zip(visa_mmad_zip, dataset_name="visa")
    assert len(visa_samples) == 3
    v_anom = [s for s in visa_samples if s.label == 1]
    assert len(v_anom) == 1
    assert v_anom[0].category == "pcb3"
    assert v_anom[0].mask_members == ("VisA/pcb3/ground_truth/bad/016.png",)

    # 3. Classic VisA zip (split_csv/1cls.csv layout)
    visa_classic_zip = tmp_path / "VisA_classic.zip"
    csv_body = (
        "object,split,label,image,mask\n"
        "candle,train,normal,candle/Data/Images/Normal/000.JPG,\n"
        "candle,test,normal,candle/Data/Images/Normal/001.JPG,\n"
        "candle,test,anomaly,candle/Data/Images/Anomaly/000.JPG,candle/Data/Masks/Anomaly/000.png\n"
    )
    with zipfile.ZipFile(visa_classic_zip, "w") as zf:
        zf.writestr("VisA/split_csv/1cls.csv", csv_body)
        zf.writestr("VisA/candle/Data/Images/Normal/000.JPG", _img_bytes(_make_pattern(30), "JPEG"))
        zf.writestr("VisA/candle/Data/Images/Normal/001.JPG", _img_bytes(_make_pattern(31), "JPEG"))
        zf.writestr("VisA/candle/Data/Images/Anomaly/000.JPG", _img_bytes(_make_pattern(32), "JPEG"))
        zf.writestr(
            "VisA/candle/Data/Masks/Anomaly/000.png",
            _img_bytes(_make_mask(64, 64, [(5, 11, 5, 11)]), "PNG"),
        )

    classic_samples = load_heldout_zip(visa_classic_zip, dataset_name="visa")
    assert len(classic_samples) == 3
    c_anom = [s for s in classic_samples if s.label == 1]
    assert len(c_anom) == 1
    assert c_anom[0].mask_members == ("VisA/candle/Data/Masks/Anomaly/000.png",)

    # 4. MVTec-LOCO multi-mask union (ground_truth/<defect>/<stem>/000.png + 001.png)
    loco_zip = tmp_path / "MVTec-LOCO.zip"
    with zipfile.ZipFile(loco_zip, "w") as zf:
        zf.writestr("MVTec-LOCO/juice_bottle/train/good/000.png", _img_bytes(_make_pattern(40), "PNG"))
        zf.writestr("MVTec-LOCO/juice_bottle/test/good/000.png", _img_bytes(_make_pattern(41), "PNG"))
        zf.writestr("MVTec-LOCO/juice_bottle/test/logical_anomalies/104.png", _img_bytes(_make_pattern(42), "PNG"))
        zf.writestr(
            "MVTec-LOCO/juice_bottle/ground_truth/logical_anomalies/104/000.png",
            _img_bytes(_make_mask(64, 64, [(4, 12, 4, 12)]), "PNG"),
        )
        zf.writestr(
            "MVTec-LOCO/juice_bottle/ground_truth/logical_anomalies/104/001.png",
            _img_bytes(_make_mask(64, 64, [(40, 48, 40, 48)]), "PNG"),
        )

    loco_samples = load_heldout_zip(loco_zip, dataset_name="mvtec_loco")
    l_anom = [s for s in loco_samples if s.label == 1]
    assert len(l_anom) == 1
    assert len(l_anom[0].mask_members) == 2
    with ZipImageStore() as store:
        union_mask, width_px = store.read_mask_and_width(l_anom[0].zip_path, l_anom[0].mask_members, eval_size=64)
        # Union covers both 8x8 squares -> 128 positive pixels
        assert int(union_mask.sum()) == 128
        assert 6.0 <= width_px <= 10.0


def test_evaluate_zip_dataset_end_to_end_with_width_buckets(tmp_path: Path):
    """Verify full per-category, macro summary, and width-bucketed evaluation on synthetic zip (0 & 1 shot)."""
    zpath = tmp_path / "MVTec-AD.zip"
    # Create anomalies across two width buckets: micro (<4px, 2px stripe) and large (>=24px, 28x28 block)
    base_img = np.full((64, 64, 3), 40, dtype=np.uint8)
    anom_micro = base_img.copy()
    anom_micro[10:12, 10:50, :] = 240  # bright 2px thin defect
    mask_micro = _make_mask(64, 64, [(10, 12, 10, 50)])

    anom_large = base_img.copy()
    anom_large[20:48, 20:48, :] = 240  # bright 28x28 large defect
    mask_large = _make_mask(64, 64, [(20, 48, 20, 48)])

    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("MVTec-AD/widget/train/good/000.png", _img_bytes(base_img, "PNG"))
        zf.writestr("MVTec-AD/widget/train/good/001.png", _img_bytes(base_img, "PNG"))
        zf.writestr("MVTec-AD/widget/test/good/000.png", _img_bytes(base_img, "PNG"))
        zf.writestr("MVTec-AD/widget/test/good/001.png", _img_bytes(base_img + 2, "PNG"))
        zf.writestr("MVTec-AD/widget/test/scratch/000.png", _img_bytes(anom_micro, "PNG"))
        zf.writestr("MVTec-AD/widget/ground_truth/scratch/000_mask.png", _img_bytes(mask_micro, "PNG"))
        zf.writestr("MVTec-AD/widget/test/hole/001.png", _img_bytes(anom_large, "PNG"))
        zf.writestr("MVTec-AD/widget/ground_truth/hole/001_mask.png", _img_bytes(mask_large, "PNG"))

    class DummyBrightnessScorer:
        primary_variant = "fixpoint_coupled"
        variant_names = ("fixpoint_coupled",)

        def prepare_category(self, ref_pils):
            return len(ref_pils)

        def score_query(self, query_pil, ref_pils, cat_state, query_idx, seed):
            arr = np.asarray(query_pil.convert("L").resize((64, 64)), dtype=np.float32) / 255.0
            return {"fixpoint_coupled": arr}

    samples = load_heldout_zip(zpath, dataset_name="mvtec_ad")
    for k in (0, 1):
        res = evaluate_zip_dataset(
            samples=samples,
            scorer=DummyBrightnessScorer(),
            k_shot=k,
            seeds=(0,),
            eval_size=64,
        )
        assert res["k_shot"] == k
        cat_m = res["per_seed"]["0"]["per_category"]["fixpoint_coupled"]["widget"]
        assert cat_m["image_auroc"] == pytest.approx(1.0)
        assert cat_m["pixel_auroc"] > 0.99
        assert cat_m["aupro30"] > 0.95
        buckets = res["per_seed"]["0"]["width_buckets"]["fixpoint_coupled"]
        assert "micro_<4px" in buckets
        assert "large_>=24px" in buckets
        assert buckets["micro_<4px"]["num_anomalies"] == 1
        assert buckets["large_>=24px"]["num_anomalies"] == 1
        assert res["macro_summary"]["fixpoint_coupled"]["image_auroc"]["mean"] == pytest.approx(1.0)
        assert "image_auroc_max" in cat_m


# ---------------------------------------------------------------------------
# (e) Checkpoint strict validation (no silent fallback to untrained base)
# ---------------------------------------------------------------------------

def test_checkpoint_guard_refuses_silent_untrained_fallback(tmp_path: Path):
    # Refuses None unless allow_untrained_base=True
    with pytest.raises(ValueError, match="REFUSED"):
        validate_checkpoint_dir(None, allow_untrained_base=False)
    assert validate_checkpoint_dir(None, allow_untrained_base=True) == (None, None)

    # Refuses nonexistent directory
    with pytest.raises(FileNotFoundError):
        validate_checkpoint_dir(tmp_path / "does_not_exist")

    # Refuses directory missing calibrator.pt
    only_lora = tmp_path / "only_lora"
    (only_lora / "lora_adapter").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="calibrator.pt"):
        validate_checkpoint_dir(only_lora)

    # Refuses directory missing lora_adapter/
    only_cal = tmp_path / "only_cal"
    only_cal.mkdir(parents=True)
    (only_cal / "calibrator.pt").write_bytes(b"stub")
    with pytest.raises(FileNotFoundError, match="lora_adapter"):
        validate_checkpoint_dir(only_cal)

    # Succeeds when both exist
    complete = tmp_path / "complete_ckpt"
    (complete / "lora_adapter").mkdir(parents=True)
    (complete / "calibrator.pt").write_bytes(b"stub")
    cal_p, lora_p = validate_checkpoint_dir(complete)
    assert cal_p == complete / "calibrator.pt"
    assert lora_p == complete / "lora_adapter"

    # _load_s1_checkpoint enforces the same contract (no silent fallback)
    class _DummyModel:
        def eval(self):
            return self

    class _DummyAdapter:
        model = _DummyModel()

    with pytest.raises(ValueError, match="REFUSED"):
        _load_s1_checkpoint(_DummyAdapter(), None, device="cpu", allow_untrained_base=False)
    with pytest.raises(FileNotFoundError, match="lora_adapter"):
        _load_s1_checkpoint(_DummyAdapter(), only_cal, device="cpu", allow_untrained_base=False)
    # Opt-in untrained base returns a valid MonotoneFieldCalibrator
    cal_untrained = _load_s1_checkpoint(_DummyAdapter(), None, device="cpu", allow_untrained_base=True)
    assert isinstance(cal_untrained, MonotoneFieldCalibrator)


# ---------------------------------------------------------------------------
# (f) Batched FP32 CGF dispatch & matched ablation control arm
# ---------------------------------------------------------------------------

def test_compute_sensenova_cgf_uses_batched_fp32_and_matched_control_arm(monkeypatch):
    recorded_kwargs: dict = {}

    def _fake_compute_cgf_batched(adapter, **kwargs):
        recorded_kwargs.update(kwargs)
        amp = torch.full((1, 8, 8), 0.75, dtype=torch.float32)
        disp = torch.full((1, 3, 8, 8), 0.25, dtype=torch.float32)
        return CGFOutput(
            displacement=disp,
            anomaly_map=amp,
            image_score=torch.tensor([0.75]),
            uncertainty=torch.zeros((1, 8, 8)),
            y0_norm_mean=torch.zeros((1, 3, 8, 8)),
            y0_null_mean=torch.zeros((1, 3, 8, 8)),
        )

    monkeypatch.setattr(eval_suite, "compute_cgf_batched", _fake_compute_cgf_batched)

    cal = MonotoneFieldCalibrator().eval()
    q_pil = Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8))
    amp, disp, cal_prob = _compute_sensenova_cgf(
        adapter=object(),
        calibrator=cal,
        q_pil=q_pil,
        ref_pils=[],
        prompt_norm="restore",
        t_grid_sn=(0.25, 0.45),
        num_noise=2,
        target_pixels=64 * 64,
        seed_val=42,
    )
    assert recorded_kwargs["disable_adapter_for_null"] is True
    assert recorded_kwargs["init_mode"] == "interpolated"
    assert recorded_kwargs["t_grid_sn"] == (0.25, 0.45)
    assert recorded_kwargs["num_noise"] == 2
    assert torch.allclose(cal_prob, cal(amp).sigmoid())
    assert disp.shape == (1, 3, 8, 8)

    # Verify FixpointCoupledScorer control arm uses EXACT same (w_cal, w_nn) with w_pos=0.0
    class _FakeRuler:
        device = "cpu"

        def compare_with_bank(self, x_q, bank):
            q_feat = torch.ones((1, 4, 4, 4), dtype=torch.float32)
            ref_feat = torch.zeros((1, 4, 4, 4), dtype=torch.float32)
            return GeometricResidual(
                anomaly_map=torch.full((1, 4, 4), 0.30, dtype=torch.float32),
                residual=q_feat - ref_feat,
                matched_ref=ref_feat,
                query_feat=q_feat,
            )

        def extract_patch_grid(self, x_img):
            # After +D step, query feature moves closer to matched_ref=0 -> positive s_pos!
            return [torch.full((1, 4, 4, 4), 0.5, dtype=torch.float32)]

    scorer = FixpointCoupledScorer(
        adapter=object(),
        calibrator=cal,
        ruler=_FakeRuler(),
        ruler_size=32,
        eval_size=16,
        w_cal=0.63,
        w_nn=0.27,
        w_pos=0.45,
    )
    out = scorer.score_query(q_pil, [], cat_state="dummy_bank", query_idx=0, seed=0)
    expected_fuse = 0.63 * out["cal_cgf"] + 0.27 * (out["ruler_nn"] / 0.5)
    assert np.allclose(out["fixpoint_global_fuse"], expected_fuse, atol=1e-6)
    # Coupled strictly exceeds control arm by w_pos * max(s_pos, 0) > 0
    diff = out["fixpoint_coupled"] - out["fixpoint_global_fuse"]
    assert float(diff.min()) > 0.0


# ---------------------------------------------------------------------------
# (g) Nested k-shot (1 ⊂ 2 ⊂ 4) & dual image scoring (topk_0.005 vs max)
# ---------------------------------------------------------------------------

def test_nested_k_shot_and_dual_image_scoring(tmp_path: Path):
    zpath = tmp_path / "MVTec-AD.zip"
    base_norm = np.full((64, 64, 3), 20, dtype=np.uint8)
    # Normal test image with a single isolated 1-pixel bright spike (255) that breaks `max`
    norm_spike = base_norm.copy()
    norm_spike[5, 5, :] = 255
    # True anomalous image with a 12x12 region at brightness 200 (< 255 spike, but much higher top-0.5% mean!)
    anom_img = base_norm.copy()
    anom_img[20:32, 20:32, :] = 200
    anom_mask = _make_mask(64, 64, [(20, 32, 20, 32)])

    with zipfile.ZipFile(zpath, "w") as zf:
        for i in range(6):
            zf.writestr(f"MVTec-AD/part/train/good/{i:03d}.png", _img_bytes(base_norm, "PNG"))
        zf.writestr("MVTec-AD/part/test/good/000.png", _img_bytes(base_norm, "PNG"))
        zf.writestr("MVTec-AD/part/test/good/001.png", _img_bytes(norm_spike, "PNG"))
        zf.writestr("MVTec-AD/part/test/defect/000.png", _img_bytes(anom_img, "PNG"))
        zf.writestr("MVTec-AD/part/ground_truth/defect/000_mask.png", _img_bytes(anom_mask, "PNG"))

    samples = load_heldout_zip(zpath, dataset_name="mvtec_ad")
    train_good = [s for s in samples if s.split == "train"]
    r1 = [s.image_member for s in sample_nested_references(train_good, "mvtec_ad", "part", seed=7, k_shot=1)]
    r2 = [s.image_member for s in sample_nested_references(train_good, "mvtec_ad", "part", seed=7, k_shot=2)]
    r4 = [s.image_member for s in sample_nested_references(train_good, "mvtec_ad", "part", seed=7, k_shot=4)]
    assert len(r1) == 1 and len(r2) == 2 and len(r4) == 4
    assert r2[:1] == r1
    assert r4[:2] == r2

    class _RawLuminanceScorer:
        primary_variant = "nn_dinov2"
        variant_names = ("nn_dinov2",)

        def prepare_category(self, ref_pils):
            return None

        def score_query(self, query_pil, ref_pils, cat_state, query_idx, seed):
            arr = np.asarray(query_pil.convert("L"), dtype=np.float32) / 255.0
            return {"nn_dinov2": arr}

    res1 = evaluate_zip_dataset(samples, _RawLuminanceScorer(), k_shot=1, seeds=(7,), eval_size=64, topk_frac=0.005)
    res2 = evaluate_zip_dataset(samples, _RawLuminanceScorer(), k_shot=2, seeds=(7,), eval_size=64, topk_frac=0.005)
    res4 = evaluate_zip_dataset(samples, _RawLuminanceScorer(), k_shot=4, seeds=(7,), eval_size=64, topk_frac=0.005)

    # Confirm strict nesting inside recorded evaluation counts
    ref1 = res1["per_seed"]["7"]["category_counts"]["part"]["ref_members"]
    ref2 = res2["per_seed"]["7"]["category_counts"]["part"]["ref_members"]
    ref4 = res4["per_seed"]["7"]["category_counts"]["part"]["ref_members"]
    assert ref2[:1] == ref1 and ref4[:2] == ref2

    # Confirm primary topk_0.005 image AUROC is 1.0 (robust to 1px spike) while traditional max AUROC drops!
    cat_m = res1["per_seed"]["7"]["per_category"]["nn_dinov2"]["part"]
    assert cat_m["image_auroc"] == pytest.approx(1.0)
    assert cat_m["image_auroc_max"] < 1.0


# ---------------------------------------------------------------------------
# (h) MVTec-LOCO logical vs structural split & missing-mask guard
# ---------------------------------------------------------------------------

def test_mvtec_loco_logical_vs_structural_split_and_missing_mask_guard(tmp_path: Path):
    loco_zip = tmp_path / "MVTec-LOCO.zip"
    base = np.full((64, 64, 3), 30, dtype=np.uint8)
    # Structural anomaly: very bright (easy -> AUROC 1.0)
    struct_img = base.copy()
    struct_img[10:26, 10:26, :] = 240
    struct_mask = _make_mask(64, 64, [(10, 26, 10, 26)])
    # Logical anomaly: darker than base (inverted -> lower image score vs normal)
    logic_img = base.copy()
    logic_img[30:46, 30:46, :] = 10
    logic_mask_0 = _make_mask(64, 64, [(30, 38, 30, 46)])
    logic_mask_1 = _make_mask(64, 64, [(38, 46, 30, 46)])

    with zipfile.ZipFile(loco_zip, "w") as zf:
        zf.writestr("MVTec-LOCO/juice_bottle/train/good/000.png", _img_bytes(base, "PNG"))
        zf.writestr("MVTec-LOCO/juice_bottle/test/good/000.png", _img_bytes(base + 5, "PNG"))
        zf.writestr("MVTec-LOCO/juice_bottle/test/structural_anomalies/000.png", _img_bytes(struct_img, "PNG"))
        zf.writestr("MVTec-LOCO/juice_bottle/ground_truth/structural_anomalies/000/000.png", _img_bytes(struct_mask, "PNG"))
        zf.writestr("MVTec-LOCO/juice_bottle/test/logical_anomalies/000.png", _img_bytes(logic_img, "PNG"))
        zf.writestr("MVTec-LOCO/juice_bottle/ground_truth/logical_anomalies/000/000.png", _img_bytes(logic_mask_0, "PNG"))
        zf.writestr("MVTec-LOCO/juice_bottle/ground_truth/logical_anomalies/000/001.png", _img_bytes(logic_mask_1, "PNG"))

    class _LumScorer:
        primary_variant = "fixpoint_coupled"
        variant_names = ("fixpoint_coupled",)

        def prepare_category(self, ref_pils):
            return None

        def score_query(self, query_pil, ref_pils, cat_state, query_idx, seed):
            return {"fixpoint_coupled": np.asarray(query_pil.convert("L"), dtype=np.float32) / 255.0}

    samples = load_heldout_zip(loco_zip, dataset_name="mvtec_loco")
    res = evaluate_zip_dataset(samples, _LumScorer(), k_shot=1, seeds=(0,), eval_size=64)
    assert "loco_split_summary" in res
    struct_auroc = res["loco_split_summary"]["structural_anomalies"]["fixpoint_coupled"]["image_auroc"]["mean"]
    logic_auroc = res["loco_split_summary"]["logical_anomalies"]["fixpoint_coupled"]["image_auroc"]["mean"]
    assert struct_auroc == pytest.approx(1.0)
    assert logic_auroc == pytest.approx(0.0)

    # Missing mask on anomalous sample MUST fail by default, and report explicitly when allowed
    bad_zip = tmp_path / "missing_mask.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("MVTec-AD/cat/train/good/000.png", _img_bytes(base, "PNG"))
        zf.writestr("MVTec-AD/cat/test/good/000.png", _img_bytes(base, "PNG"))
        zf.writestr("MVTec-AD/cat/test/crack/000.png", _img_bytes(struct_img, "PNG"))
        # Intentionally NO ground_truth/crack/000_mask.png!

    bad_samples = load_heldout_zip(bad_zip, dataset_name="mvtec_ad")
    with pytest.raises(FileNotFoundError, match="Missing ground-truth mask"):
        evaluate_zip_dataset(bad_samples, _LumScorer(), k_shot=1, seeds=(0,), eval_size=64, allow_missing_masks=False)

    res_allow = evaluate_zip_dataset(bad_samples, _LumScorer(), k_shot=1, seeds=(0,), eval_size=64, allow_missing_masks=True)
    assert res_allow["per_seed"]["0"]["missing_masks_count"] == 1
    assert res_allow["per_seed"]["0"]["missing_masks"][0]["image_member"] == "MVTec-AD/cat/test/crack/000.png"


# ---------------------------------------------------------------------------
# (i) Tight zero-leakage certificate statuses: PARTIAL_SCAN & INCOMPLETE
# ---------------------------------------------------------------------------

def test_audit_certificate_strict_statuses_partial_and_incomplete(tmp_path: Path):
    src_dir = tmp_path / "src_dir"
    src_dir.mkdir()
    src_zip = src_dir / "clean.zip"
    held_zip = tmp_path / "held.zip"

    with zipfile.ZipFile(src_zip, "w") as zf:
        for i in range(6):
            zf.writestr(f"part/OK/img_{i}.png", _img_bytes(_make_pattern(7000 + i * 19), "PNG"))
    with zipfile.ZipFile(held_zip, "w") as zf:
        for i in range(4):
            zf.writestr(f"MVTec-AD/part/test/good/{i:03d}.png", _img_bytes(_make_pattern(8000 + i * 23), "PNG"))

    # 1. Sampled scan with 0 matches -> MUST be PARTIAL_SCAN (never PASS_ZERO_LEAKAGE)
    cert_partial = audit_zero_leakage(
        sources={"Real-IAD": [src_zip]},
        heldout={"MVTec-AD": [held_zip]},
        max_per_source=2,
        workers=1,
    )
    assert cert_partial["status"] == "PARTIAL_SCAN"
    assert cert_partial["summary"]["zero_leakage_verified"] is False
    assert cert_partial["summary"]["is_complete_scan"] is False
    assert cert_partial["summary"]["source_coverage_pct"] == pytest.approx(100.0 * 2 / 6, abs=0.01)
    assert cert_partial["summary"]["heldout_coverage_pct"] == pytest.approx(100.0)

    # CLI --strict-certificate rejects PARTIAL_SCAN with exit code 1
    out_partial = tmp_path / "partial.json"
    rc_partial = audit_main([
        "--sources", f"Real-IAD={src_zip}",
        "--heldout", f"MVTec-AD={held_zip}",
        "--max-per-source", "2",
        "--workers", "1",
        "--strict-certificate",
        "--out", str(out_partial),
    ])
    assert rc_partial == 1

    # 2. Corrupt zip archive in source dir -> MUST be INCOMPLETE
    (src_dir / "corrupt.zip").write_bytes(b"not-a-zip-archive")
    cert_bad_zip = audit_zero_leakage(
        sources={"Real-IAD": [src_dir]},
        heldout={"MVTec-AD": [held_zip]},
        workers=1,
    )
    assert cert_bad_zip["status"] == "INCOMPLETE"
    assert cert_bad_zip["summary"]["zero_leakage_verified"] is False
    assert cert_bad_zip["summary"]["total_skipped_archives"] == 1

    # 3. Corrupt image member (decode failure) -> MUST be INCOMPLETE
    corrupt_img_zip = tmp_path / "corrupt_img.zip"
    with zipfile.ZipFile(corrupt_img_zip, "w") as zf:
        zf.writestr("part/OK/good_0.png", _img_bytes(_make_pattern(9001), "PNG"))
        zf.writestr("part/OK/broken_1.png", b"corrupt-png-bytes")
    cert_decode_fail = audit_zero_leakage(
        sources={"Real-IAD": [corrupt_img_zip]},
        heldout={"MVTec-AD": [held_zip]},
        workers=1,
    )
    assert cert_decode_fail["status"] == "INCOMPLETE"
    assert cert_decode_fail["summary"]["zero_leakage_verified"] is False
    assert cert_decode_fail["summary"]["total_failed_decodes"] == 1
    assert cert_decode_fail["summary"]["source_coverage_pct"] == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# (j) Lossless Sharding + Merge equivalence for eval_heldout_suite.py
# ---------------------------------------------------------------------------

def _assert_nested_approx_equal(a, b, abs_tol: float = 1e-6, path: str = "root") -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a.keys()) == set(b.keys()), f"Key mismatch at {path}: {set(a.keys())} vs {set(b.keys())}"
        for k in a:
            _assert_nested_approx_equal(a[k], b[k], abs_tol=abs_tol, path=f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), f"Len mismatch at {path}: {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_nested_approx_equal(x, y, abs_tol=abs_tol, path=f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        if np.isnan(a) and np.isnan(b):
            return
        assert a == pytest.approx(b, abs=abs_tol), f"Float mismatch at {path}: {a} vs {b}"
    else:
        assert a == b, f"Value mismatch at {path}: {a!r} vs {b!r}"


def test_eval_heldout_suite_sharding_and_merge_exact_equivalence(tmp_path: Path):
    """Sharding across 4 shards (including an empty-dataset shard) + merge MUST match single-GPU full run exactly."""
    mvtec_zip = tmp_path / "MVTec-AD.zip"
    loco_zip = tmp_path / "MVTec-LOCO.zip"

    base = np.full((64, 64, 3), 30, dtype=np.uint8)
    micro_img = base.copy()
    micro_img[10:12, 8:56, :] = 235
    micro_mask = _make_mask(64, 64, [(10, 12, 8, 56)])

    small_img = base.copy()
    small_img[20:26, 12:48, :] = 220
    small_mask = _make_mask(64, 64, [(20, 26, 12, 48)])

    large_img = base.copy()
    large_img[18:46, 18:46, :] = 245
    large_mask = _make_mask(64, 64, [(18, 46, 18, 46)])

    with zipfile.ZipFile(mvtec_zip, "w") as zf:
        for cat_idx, (cat, anom_im, anom_mk) in enumerate([
            ("bottle", micro_img, micro_mask),
            ("cable", small_img, small_mask),
            ("screw", large_img, large_mask),
        ]):
            for i in range(3):
                zf.writestr(f"MVTec-AD/{cat}/train/good/{i:03d}.png", _img_bytes(base + cat_idx, "PNG"))
            zf.writestr(f"MVTec-AD/{cat}/test/good/000.png", _img_bytes(base + cat_idx, "PNG"))
            zf.writestr(f"MVTec-AD/{cat}/test/good/001.png", _img_bytes(base + cat_idx + 4, "PNG"))
            zf.writestr(f"MVTec-AD/{cat}/test/crack/000.png", _img_bytes(anom_im, "PNG"))
            zf.writestr(f"MVTec-AD/{cat}/ground_truth/crack/000_mask.png", _img_bytes(anom_mk, "PNG"))

    logic_img = base.copy()
    logic_img[24:40, 24:40, :] = 180
    logic_m0 = _make_mask(64, 64, [(24, 32, 24, 40)])
    logic_m1 = _make_mask(64, 64, [(32, 40, 24, 40)])
    with zipfile.ZipFile(loco_zip, "w") as zf:
        for cat_idx, cat in enumerate(["breakfast_box", "juice_bottle"]):
            for i in range(3):
                zf.writestr(f"MVTec-LOCO/{cat}/train/good/{i:03d}.png", _img_bytes(base + cat_idx, "PNG"))
            zf.writestr(f"MVTec-LOCO/{cat}/test/good/000.png", _img_bytes(base + cat_idx, "PNG"))
            zf.writestr(f"MVTec-LOCO/{cat}/test/structural_anomalies/000.png", _img_bytes(large_img, "PNG"))
            zf.writestr(f"MVTec-LOCO/{cat}/ground_truth/structural_anomalies/000/000.png", _img_bytes(large_mask, "PNG"))
            zf.writestr(f"MVTec-LOCO/{cat}/test/logical_anomalies/000.png", _img_bytes(logic_img, "PNG"))
            zf.writestr(f"MVTec-LOCO/{cat}/ground_truth/logical_anomalies/000/000.png", _img_bytes(logic_m0, "PNG"))
            zf.writestr(f"MVTec-LOCO/{cat}/ground_truth/logical_anomalies/000/001.png", _img_bytes(logic_m1, "PNG"))

    class _MultiVariantLumScorer:
        primary_variant = "fixpoint_coupled"
        variant_names = ("fixpoint_coupled", "cal_cgf")

        def prepare_category(self, ref_pils):
            return len(ref_pils)

        def score_query(self, query_pil, ref_pils, cat_state, query_idx, seed):
            arr = np.asarray(query_pil.convert("L").resize((64, 64)), dtype=np.float32) / 255.0
            return {
                "fixpoint_coupled": arr + 0.01 * float(cat_state),
                "cal_cgf": arr * 0.9,
            }

    zip_paths = {"mvtec_ad": mvtec_zip, "mvtec_loco": loco_zip}
    full_out = tmp_path / "full.json"
    full = eval_suite.run_heldout_suite(
        zip_paths=zip_paths,
        scorer=_MultiVariantLumScorer(),
        mode="fixpoint_coupled",
        k_shots=(0, 1, 2),
        seeds=(0, 1),
        eval_size=64,
        shard_idx=0,
        num_shards=1,
        out_path=full_out,
    )

    # Run 4 shards over 5 total (dataset, category) pairs (some shards get 0 categories of mvtec_loco!)
    num_shards = 4
    shard_files = []
    for s_idx in range(num_shards):
        sh_out = tmp_path / f"shard_{s_idx}.json"
        eval_suite.run_heldout_suite(
            zip_paths=zip_paths,
            scorer=_MultiVariantLumScorer(),
            mode="fixpoint_coupled",
            k_shots=(0, 1, 2),
            seeds=(0, 1),
            eval_size=64,
            shard_idx=s_idx,
            num_shards=num_shards,
            out_path=sh_out,
        )
        assert sh_out.is_file()
        assert sh_out.with_suffix(".arrays.npz").is_file()
        shard_files.append(sh_out)

    # Merge via CLI `--merge-shards` glob (no --allow-heldout-final or GPU needed!)
    merged_out = tmp_path / "merged.json"
    rc = eval_main(["--merge-shards", str(tmp_path / "shard_*.json"), "--out", str(merged_out)])
    assert rc == 0
    merged = json.loads(merged_out.read_text(encoding="utf-8"))
    assert merged["merged_from"]["width_buckets_exact"] is True
    assert merged["merged_from"]["merged_shard_indices"] == [0, 1, 2, 3]

    # Exact equivalence on EVERY summary, per-category metric, LOCO split, AND width_buckets!
    _assert_nested_approx_equal(merged["suite_macro_summary"], full["suite_macro_summary"], path="suite_macro")
    for ds in ("mvtec_ad", "mvtec_loco"):
        for k_key in ("0shot", "1shot", "2shot"):
            _assert_nested_approx_equal(
                merged["results"][ds][k_key]["macro_summary"],
                full["results"][ds][k_key]["macro_summary"],
                path=f"{ds}.{k_key}.macro_summary",
            )
            for seed_str in ("0", "1"):
                _assert_nested_approx_equal(
                    merged["results"][ds][k_key]["per_seed"][seed_str]["per_category"],
                    full["results"][ds][k_key]["per_seed"][seed_str]["per_category"],
                    path=f"{ds}.{k_key}.s{seed_str}.per_category",
                )
                _assert_nested_approx_equal(
                    merged["results"][ds][k_key]["per_seed"][seed_str]["width_buckets"],
                    full["results"][ds][k_key]["per_seed"][seed_str]["width_buckets"],
                    path=f"{ds}.{k_key}.s{seed_str}.width_buckets",
                )
        if ds == "mvtec_loco":
            for k_key in ("0shot", "1shot", "2shot"):
                _assert_nested_approx_equal(
                    merged["results"][ds][k_key]["loco_split_summary"],
                    full["results"][ds][k_key]["loco_split_summary"],
                    path=f"{ds}.{k_key}.loco_split_summary",
                )

    # Missing shard MUST raise unless allow_partial_merge=True
    with pytest.raises(ValueError, match="Incomplete shard set"):
        eval_suite.merge_heldout_shards(shard_files[:-1])


# ---------------------------------------------------------------------------
# (k) Lossless Sharding + Merge equivalence for eval_mmad_open.py
# ---------------------------------------------------------------------------

def test_eval_mmad_open_sharding_and_merge_exact_equivalence(tmp_path: Path):
    """Sharding + CLI merge on mmad_mcq, mmad_bbox, and open_bench MUST match unsharded runs exactly."""
    import argparse
    import tools.eval_mmad_open as open_eval

    # Setup synthetic MMAD root (for mmad_mcq & mmad_bbox) + synthetic dev_root (for open_bench)
    mmad_root = tmp_path / "MMAD_synth"
    mmad_root.mkdir()
    img_arr = np.full((64, 64, 3), 100, dtype=np.uint8)
    with zipfile.ZipFile(mmad_root / "MVTec-AD.zip", "w") as zf:
        for i in range(6):
            zf.writestr(f"MVTec-AD/bottle/test/bad/{i:03d}.png", _img_bytes(img_arr + i, "PNG"))
            zf.writestr(f"MVTec-AD/bottle/train/good/{i:03d}.png", _img_bytes(img_arr, "PNG"))

    # 1. Synthetic mmad.json: 6 images x 2 turns = 12 questions across 2 question types
    mmad_mcq_data = {}
    for i in range(6):
        img_key = f"MVTec-AD/bottle/test/bad/{i:03d}.png"
        mmad_mcq_data[img_key] = {
            "similar_templates": [f"MVTec-AD/bottle/train/good/{i:03d}.png"],
            "conversation": [
                {
                    "type": "Anomaly Detection",
                    "Question": f"Is image {i} defective?",
                    "Options": {"A": "Yes", "B": "No"},
                    "Answer": "A" if i % 2 == 0 else "B",
                },
                {
                    "type": "Defect Localization",
                    "Question": f"Where is the defect on image {i}?",
                    "Options": {"A": "Top left", "B": "Center", "C": "Bottom right", "D": "None"},
                    "Answer": "B" if i % 3 == 0 else "A",
                },
            ],
        }
    (mmad_root / "mmad.json").write_text(json.dumps(mmad_mcq_data), encoding="utf-8")

    # 2. Synthetic mmad_bbox.json: 6 items
    bbox_data = {}
    for i in range(6):
        img_key = f"MVTec-AD/bottle/test/bad/{i:03d}.png"
        bbox_data[img_key] = {
            "width": 64,
            "height": 64,
            "similar_templates": [f"MVTec-AD/bottle/train/good/{i:03d}.png"],
            "gt_boxes": [[10 + i, 10 + i, 40 + i, 40 + i]],
            "defect_type": "crack",
        }
    (mmad_root / "mmad_bbox.json").write_text(json.dumps(bbox_data), encoding="utf-8")

    class _DeterministicMockEvaluator:
        def compute_counterfactual_evidence(
            self, query_img, ref_imgs, num_ode_steps=16, seed=0, **_kwargs
        ):
            panel = query_img.copy()
            amap = np.zeros((32, 32), dtype=np.float32)
            amap[8:20, 8:20] = 0.85 if (seed % 2 == 0) else 0.05
            return panel, amap, query_img.copy()

        def generate_response(self, images, prompt, max_new_tokens=128):
            if "Answer: <LETTER>" in prompt:
                return "Answer: A" if ("image 0" in prompt or "image 2" in prompt or "image 4" in prompt) else "Answer: B"
            if "bounding box" in prompt.lower() and "Format your response with clear fields" not in prompt:
                return "BBox: [0.20, 0.20, 0.65, 0.65]"
            if "defect-free" in prompt.lower() or "scratch" in prompt.lower():
                return "Verdict: normal\nBBox: none\nInspection Report: No defect found."
            return "Verdict: defective\nRegion: center\nBBox: [0.20, 0.20, 0.70, 0.70]\nInspection Report: Crack at center."

    ev = _DeterministicMockEvaluator()

    # --- Test 1: mmad_mcq 1-shard vs 3-shard + CLI merge ---
    def _mcq_args(shard_idx: int, num_shards: int) -> argparse.Namespace:
        return argparse.Namespace(
            mmad_root=mmad_root, datasets=None, max_samples=None, seed=0,
            k_shot=1, use_counterfactual_evidence=True, ode_steps=4, max_new_tokens=32,
            shard_idx=shard_idx, num_shards=num_shards,
        )

    full_mcq_sum, full_mcq_preds = open_eval.run_mmad_mcq(_mcq_args(0, 1), ev)
    mcq_dir = tmp_path / "mcq_shards"
    mcq_dir.mkdir()
    for s in range(3):
        s_sum, s_preds = open_eval.run_mmad_mcq(_mcq_args(s, 3), ev)
        # Verify all turns for a given image_key stay on the same shard!
        img_keys = [p["image_key"] for p in s_preds]
        assert len(s_preds) == 2 * len(set(img_keys))
        p_file = mcq_dir / f"sh_{s}.predictions.jsonl"
        p_file.write_text("\n".join(json.dumps(r) for r in s_preds) + "\n", encoding="utf-8")
        s_sum["pred_path"] = str(p_file)
        (mcq_dir / f"sh_{s}.json").write_text(json.dumps(s_sum), encoding="utf-8")

    merged_mcq_json = tmp_path / "merged_mcq.json"
    rc = open_eval.main([
        "--mode", "mmad_mcq",
        "--merge-shards", str(mcq_dir / "sh_*.json"),
        "--out", str(merged_mcq_json),
    ])
    assert rc == 0
    merged_mcq = json.loads(merged_mcq_json.read_text(encoding="utf-8"))
    for key in (
        "count", "accuracy", "parse_rate", "macro_question_type_acc",
        "macro_category_acc", "by_dataset", "by_category", "by_question_type",
    ):
        _assert_nested_approx_equal(merged_mcq[key], full_mcq_sum[key], path=f"mcq.{key}")
    merged_mcq_lines = [
        json.loads(ln) for ln in merged_mcq_json.with_suffix(".predictions.jsonl").read_text().splitlines() if ln.strip()
    ]
    assert [r["sample_id"] for r in merged_mcq_lines] == [r["sample_id"] for r in full_mcq_preds]

    # --- Test 2: mmad_bbox 1-shard vs 3-shard + CLI merge ---
    full_bb_sum, full_bb_preds = open_eval.run_mmad_bbox(_mcq_args(0, 1), ev)
    bb_dir = tmp_path / "bb_shards"
    bb_dir.mkdir()
    for s in range(3):
        s_sum, s_preds = open_eval.run_mmad_bbox(_mcq_args(s, 3), ev)
        p_file = bb_dir / f"sh_{s}.predictions.jsonl"
        p_file.write_text("\n".join(json.dumps(r) for r in s_preds) + "\n", encoding="utf-8")
        s_sum["pred_path"] = str(p_file)
        (bb_dir / f"sh_{s}.json").write_text(json.dumps(s_sum), encoding="utf-8")

    merged_bb_json = tmp_path / "merged_bb.json"
    rc = open_eval.main([
        "--mode", "mmad_bbox",
        "--merge-shards", str(bb_dir / "sh_*.json"),
        "--out", str(merged_bb_json),
    ])
    assert rc == 0
    merged_bb = json.loads(merged_bb_json.read_text(encoding="utf-8"))
    for key in ("count", "mIoU", "iou_at_50", "iou_at_25", "parse_rate", "by_dataset", "by_category"):
        _assert_nested_approx_equal(merged_bb[key], full_bb_sum[key], path=f"bbox.{key}")
    assert len(full_bb_preds) == merged_bb["count"]

    # --- Test 3: open_bench 1-shard vs 3-shard + CLI merge ---
    dev_root = tmp_path / "reinad_dev_synth"
    for cat in ("cat_a", "cat_b"):
        (dev_root / cat / "train" / "good").mkdir(parents=True)
        (dev_root / cat / "test" / "good").mkdir(parents=True)
        (dev_root / cat / "test" / "crack").mkdir(parents=True)
        (dev_root / cat / "ground_truth" / "crack").mkdir(parents=True)
        Image.fromarray(img_arr).save(dev_root / cat / "train" / "good" / "000.png")
        for i in range(2):
            Image.fromarray(img_arr + i).save(dev_root / cat / "test" / "good" / f"{i:03d}.png")
            Image.fromarray(img_arr + 50 + i).save(dev_root / cat / "test" / "crack" / f"{i:03d}.png")
            Image.fromarray(_make_mask(64, 64, [(16, 44, 16, 44)])).save(
                dev_root / cat / "ground_truth" / "crack" / f"{i:03d}_mask.png"
            )

    def _ob_args(shard_idx: int, num_shards: int) -> argparse.Namespace:
        return argparse.Namespace(
            mode="open_bench", data_jsonl=None, dev_root=dev_root, dataset_name="reinad_dev_synth",
            realiad_root=None, image_root=None, k_shot=1, max_samples=None, seed=0,
            use_counterfactual_evidence=True, ode_steps=4, cgf_threshold=0.5,
            max_new_tokens=64, vlm_judge=False, shard_idx=shard_idx, num_shards=num_shards,
        )

    full_ob_sum, _ = open_eval.run_open_bench(_ob_args(0, 1), ev)
    ob_dir = tmp_path / "ob_shards"
    ob_dir.mkdir()
    for s in range(3):
        s_sum, s_preds = open_eval.run_open_bench(_ob_args(s, 3), ev)
        p_file = ob_dir / f"sh_{s}.predictions.jsonl"
        p_file.write_text("\n".join(json.dumps(r) for r in s_preds) + "\n", encoding="utf-8")
        s_sum["pred_path"] = str(p_file)
        (ob_dir / f"sh_{s}.json").write_text(json.dumps(s_sum), encoding="utf-8")

    merged_ob_json = tmp_path / "merged_ob.json"
    rc = open_eval.main([
        "--mode", "open_bench",
        "--merge-shards", str(ob_dir / "sh_*.json"),
        "--out", str(merged_ob_json),
    ])
    assert rc == 0
    merged_ob = json.loads(merged_ob_json.read_text(encoding="utf-8"))
    for key in (
        "count", "dim1_grounded_rubric", "dim2_spatial_bbox",
        "dim3_anti_sycophancy", "dim3_anti_sycophancy_by_prompt",
        "dim4_counterfactual_consistency", "judge_coverage", "judge_attempted", "judge_errors",
    ):
        _assert_nested_approx_equal(merged_ob[key], full_ob_sum[key], path=f"open_bench.{key}")

    # Missing shard refusal
    with pytest.raises(ValueError, match="Incomplete shard set"):
        open_eval.merge_mmad_open_shards([ob_dir / "sh_0.json", ob_dir / "sh_1.json"], mode="open_bench")
