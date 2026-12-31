"""CPU unit tests for G3 ResNet18UNet upgrade & unclamped/feather_px passthrough (#46)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from iadu.fixpoint.sensenova_adapter import feather_mask_cosine
from tools.eval_generation_suite import (
    GenSample,
    ResNet18UNet,
    build_parser,
    evaluate_generation_suite,
    generate_sensenova_inject,
    train_and_eval_downstream_unet,
)


def _make_textured_normal(size: int = 64, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    base = 128.0 + 18.0 * np.sin(xx / 6.0) + 12.0 * np.cos(yy / 7.0)
    noise = rng.normal(0.0, 2.5, size=(size, size, 3))
    rgb = np.clip(base[..., None] + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _make_defect(normal_pil: Image.Image, box: tuple[int, int, int, int]) -> tuple[Image.Image, np.ndarray]:
    arr = np.array(normal_pil, dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    y0, y1, x0, x1 = box
    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = True
    arr[mask] = np.array([25, 25, 220], dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB"), mask


class _MockFullInjectAdapter:
    """Mock SenseNova adapter implementing `sample_inject_pil(..., unclamped=..., feather_px=...)`."""

    def __init__(self) -> None:
        self.device = "cpu"
        self.model = type("_M", (), {})()
        self.calls: list[dict] = []

    def sample_inject_pil(
        self,
        normal_img: Image.Image,
        mask_np: np.ndarray,
        prompt: str,
        num_steps: int = 28,
        cfg_scale: float = 3.5,
        target_pixels: int = 512 * 512,
        seed: int = 0,
        *,
        unclamped: bool = False,
        feather_px: int = 4,
    ) -> Image.Image:
        self.calls.append(
            {
                "prompt": prompt,
                "num_steps": num_steps,
                "cfg_scale": cfg_scale,
                "target_pixels": target_pixels,
                "seed": seed,
                "unclamped": unclamped,
                "feather_px": feather_px,
            }
        )
        src = np.array(normal_img.convert("RGB"), dtype=np.float32)
        h, w = src.shape[:2]
        m = (np.asarray(mask_np) > 0.5).astype(np.float32)
        if m.shape != (h, w):
            m_t = torch.from_numpy(m)[None, None]
            m = torch.nn.functional.interpolate(m_t, size=(h, w), mode="nearest")[0, 0].numpy()

        # Synthetic edited output: dark defect inside M + slight global color shift across full image
        edited = np.clip(src + np.array([18.0, -14.0, 12.0], dtype=np.float32), 0.0, 255.0)
        edited[m > 0.5] = np.array([25.0, 25.0, 220.0], dtype=np.float32)

        if unclamped:
            out = edited
        else:
            alpha_t = torch.from_numpy(m)[None, None]
            if feather_px > 0:
                alpha_t = feather_mask_cosine(alpha_t, feather_px=int(feather_px))
            alpha = alpha_t[0, 0].numpy()[..., None]
            out = alpha * edited + (1.0 - alpha) * src

        return Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8), mode="RGB")


def test_resnet18_unet_forward_shapes_and_weights_loading(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. Offline random-init fallback when uncached (no network download)
    model_rand = ResNet18UNet(resnet_weights=None)
    assert isinstance(model_rand.pretrained_loaded, bool)
    if not model_rand.pretrained_loaded:
        captured = capsys.readouterr()
        assert "random init" in captured.err

    # Check forward shapes at literature 256x256 and smaller 64x64
    model_rand.eval()
    with torch.no_grad():
        out_256 = model_rand(torch.rand(2, 3, 256, 256))
        out_64 = model_rand(torch.rand(2, 3, 64, 64))
    assert out_256.shape == (2, 256, 256)
    assert out_64.shape == (2, 64, 64)
    assert torch.isfinite(out_256).all()
    assert torch.isfinite(out_64).all()

    # Encoder & decoder parameter groups must be disjoint and partition all parameters
    enc_ids = {id(p) for p in model_rand.encoder_parameters()}
    dec_ids = {id(p) for p in model_rand.decoder_parameters()}
    all_ids = {id(p) for p in model_rand.parameters()}
    assert enc_ids.isdisjoint(dec_ids)
    assert (enc_ids | dec_ids) == all_ids

    # 2. Loading from an explicit local --resnet-weights checkpoint
    from torchvision.models import resnet18

    ref_enc = resnet18(weights=None)
    with torch.no_grad():
        ref_enc.conv1.weight.fill_(0.0123)
    ckpt_path = tmp_path / "resnet18-local.pth"
    torch.save(ref_enc.state_dict(), ckpt_path)

    model_loaded = ResNet18UNet(resnet_weights=ckpt_path)
    assert model_loaded.pretrained_loaded is True
    assert model_loaded.weights_source == str(ckpt_path)
    assert torch.allclose(model_loaded.stem[0].weight, torch.full_like(model_loaded.stem[0].weight, 0.0123))

    # 3. Missing explicit path raises FileNotFoundError cleanly
    with pytest.raises(FileNotFoundError):
        ResNet18UNet(resnet_weights=tmp_path / "does_not_exist.pth")


def test_downstream_resnet18_unet_trains_and_handles_singleton_tail_batch() -> None:
    normals = [_make_textured_normal(64, seed=i) for i in range(5)]
    tr_imgs: list[Image.Image] = []
    tr_masks: list[np.ndarray] = []
    # Use 5 training samples with batch_size=4 (5 % 4 == 1) to verify BatchNorm2d singleton guard
    for i in range(3):
        tr_imgs.append(normals[i])
        tr_masks.append(np.zeros((64, 64), dtype=bool))
    for i in range(2):
        img_d, m = _make_defect(normals[i], (18, 38, 20, 42))
        tr_imgs.append(img_d)
        tr_masks.append(m)

    te_imgs: list[Image.Image] = []
    te_masks: list[np.ndarray] = []
    te_labels: list[int] = []
    for i in range(3, 5):
        te_imgs.append(normals[i])
        te_masks.append(np.zeros((64, 64), dtype=bool))
        te_labels.append(0)
        img_d, m = _make_defect(normals[i], (20, 40, 22, 44))
        te_imgs.append(img_d)
        te_masks.append(m)
        te_labels.append(1)

    metrics = train_and_eval_downstream_unet(
        tr_imgs,
        tr_masks,
        te_imgs,
        te_masks,
        te_labels,
        img_size=64,
        epochs=4,
        batch_size=4,
        backbone="resnet18_unet",
        device="cpu",
        seed=7,
    )
    for key in ("pixel_auroc", "pixel_ap", "aupro30", "image_auroc"):
        assert key in metrics
        assert np.isfinite(metrics[key])
        assert 0.0 <= metrics[key] <= 1.0


def test_unclamped_and_feather_px_passthrough_and_g1_comparison() -> None:
    # Build minimal synthetic category
    samples: list[GenSample] = []
    for i in range(4):
        img = _make_textured_normal(64, seed=10 + i)
        samples.append(
            GenSample(
                category="widget",
                split="train",
                label=0,
                defect="good",
                image_loader=lambda im=img: im,
                mask_loader=lambda h, w: np.zeros((h, w), dtype=bool),
            )
        )
    for i in range(4):
        n_img = _make_textured_normal(64, seed=20 + i)
        d_img, d_mask = _make_defect(n_img, (16, 36, 16, 36))
        samples.append(
            GenSample(
                category="widget",
                split="test",
                label=0,
                defect="good",
                image_loader=lambda im=n_img: im,
                mask_loader=lambda h, w: np.zeros((h, w), dtype=bool),
            )
        )
        samples.append(
            GenSample(
                category="widget",
                split="test",
                label=1,
                defect="scratch",
                image_loader=lambda im=d_img: im,
                mask_loader=lambda h, w, m=d_mask: m,
            )
        )

    by_cat = {"widget": samples}

    # Direct helper check
    adapter_direct = _MockFullInjectAdapter()
    n0 = _make_textured_normal(64, seed=99)
    _, m0 = _make_defect(n0, (20, 40, 20, 40))
    _ = generate_sensenova_inject(adapter_direct, n0, m0, "add scratch", unclamped=True, feather_px=6)
    assert adapter_direct.calls[-1]["unclamped"] is True
    assert adapter_direct.calls[-1]["feather_px"] == 6

    # Suite run 1: Soft-feathered projected (unclamped=False, feather_px=4)
    adapter_proj = _MockFullInjectAdapter()
    rep_proj = evaluate_generation_suite(
        by_cat,
        methods=("fixpoint_inject",),
        include_real_oracle=True,
        adapter=adapter_proj,
        ruler=None,
        num_gen_per_cat=2,
        max_test_per_cat=8,
        eval_size=64,
        g3_backbone="resnet18_unet",
        g3_img_size=64,
        unet_epochs=2,
        unclamped=False,
        feather_px=4,
        device="cpu",
        seed=11,
    )

    # Suite run 2: Unclamped raw generation (unclamped=True)
    adapter_unclamped = _MockFullInjectAdapter()
    rep_unclamped = evaluate_generation_suite(
        by_cat,
        methods=("fixpoint_inject",),
        include_real_oracle=False,
        adapter=adapter_unclamped,
        ruler=None,
        num_gen_per_cat=2,
        max_test_per_cat=8,
        eval_size=64,
        g3_backbone="tiny_unet",
        unet_size=64,
        unet_epochs=2,
        unclamped=True,
        feather_px=0,
        device="cpu",
        seed=11,
    )

    # Verify passthrough reached sample_inject_pil
    assert len(adapter_proj.calls) == 2
    assert all(c["unclamped"] is False and c["feather_px"] == 4 for c in adapter_proj.calls)
    assert len(adapter_unclamped.calls) == 2
    assert all(c["unclamped"] is True and c["feather_px"] == 0 for c in adapter_unclamped.calls)

    # Verify metadata & G1 drift contrast (projected soft-feathered >> unclamped outside PSNR)
    assert rep_proj["g3_backbone"] == "resnet18_unet"
    assert rep_proj["g3_img_size"] == 64
    assert rep_proj["unclamped"] is False
    assert rep_proj["feather_px"] == 4
    assert "real_oracle" in rep_proj["g3_summary"]
    assert np.isfinite(rep_proj["g3_summary"]["real_oracle"]["pixel_auroc"])

    assert rep_unclamped["unclamped"] is True
    assert rep_proj["g1_summary"]["fixpoint_inject"]["outside_psnr_db"] > (
        rep_unclamped["g1_summary"]["fixpoint_inject"]["outside_psnr_db"] + 10.0
    )


def test_g3_default_img_size_resolves_256_for_resnet18_and_cli_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    # CLI defaults (100% backward-compatible)
    p = build_parser()
    args_def = p.parse_args(["--dev-root", "/tmp/dev", "--out", "/tmp/out.json"])
    assert args_def.g3_backbone == "tiny_unet"
    assert args_def.g3_img_size is None
    assert args_def.resnet_weights is None
    assert args_def.unclamped is False
    assert args_def.feather_px == 4

    # Custom CLI values
    args_custom = p.parse_args(
        [
            "--dev-root",
            "/tmp/dev",
            "--g3-backbone",
            "resnet18_unet",
            "--g3-img-size",
            "256",
            "--resnet-weights",
            "/tmp/r18.pth",
            "--unclamped",
            "--feather-px",
            "6",
            "--out",
            "/tmp/out.json",
        ]
    )
    assert args_custom.g3_backbone == "resnet18_unet"
    assert args_custom.g3_img_size == 256
    assert args_custom.resnet_weights == Path("/tmp/r18.pth")
    assert args_custom.unclamped is True
    assert args_custom.feather_px == 6

    # Verify evaluate_generation_suite auto-resolves g3_img_size=256 when g3_backbone="resnet18_unet" & g3_img_size=None
    seen_calls: list[dict] = []

    def _spy_train(*args, **kwargs):
        seen_calls.append({"img_size": kwargs.get("img_size"), "backbone": kwargs.get("backbone")})
        return {"pixel_auroc": 0.95, "pixel_ap": 0.85, "aupro30": 0.90, "image_auroc": 0.96}

    import tools.eval_generation_suite as suite_mod

    monkeypatch.setattr(suite_mod, "train_and_eval_downstream_unet", _spy_train)

    n0 = _make_textured_normal(64, seed=1)
    d0, m0 = _make_defect(n0, (16, 36, 16, 36))
    samples = [
        GenSample("cat", "train", 0, "good", lambda im=n0: im, lambda h, w: np.zeros((h, w), dtype=bool)),
        GenSample("cat", "train", 0, "good", lambda im=n0: im, lambda h, w: np.zeros((h, w), dtype=bool)),
        GenSample("cat", "test", 0, "good", lambda im=n0: im, lambda h, w: np.zeros((h, w), dtype=bool)),
        GenSample("cat", "test", 0, "good", lambda im=n0: im, lambda h, w: np.zeros((h, w), dtype=bool)),
        GenSample("cat", "test", 1, "scratch", lambda im=d0: im, lambda h, w, m=m0: m),
        GenSample("cat", "test", 1, "scratch", lambda im=d0: im, lambda h, w, m=m0: m),
        GenSample("cat", "test", 1, "scratch", lambda im=d0: im, lambda h, w, m=m0: m),
        GenSample("cat", "test", 1, "scratch", lambda im=d0: im, lambda h, w, m=m0: m),
    ]
    rep = evaluate_generation_suite(
        {"cat": samples},
        methods=("cutpaste",),
        include_real_oracle=True,
        num_gen_per_cat=2,
        eval_size=64,
        g3_backbone="resnet18_unet",
        g3_img_size=None,
        device="cpu",
    )
    assert rep["g3_backbone"] == "resnet18_unet"
    assert rep["g3_img_size"] == 256
    assert len(seen_calls) == 2  # cutpaste + real_oracle
    assert all(c["backbone"] == "resnet18_unet" and c["img_size"] == 256 for c in seen_calls)
