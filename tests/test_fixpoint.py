"""Unit and theoretical verification tests for FIXPOINT primitives, width-bucketed eval, and dedup."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from iadu.eval.bucket_eval import defect_short_axis_px, evaluate_by_defect_width
from iadu.fixpoint import (
    MonotoneFieldCalibrator,
    compute_cgf,
    field_supervision_loss,
    idempotence_loss,
    sample_zero_drift_ode,
    solve_intervention_coupling,
)
from tools.dedup_against_heldout import find_near_duplicates, hash_paths


class GaussianToyEditor:
    """Analytical rectified-flow editor where y_0 | (x, c) ~ N(mu_c, sigma_c^2 I).

    Under y_t = (1-t) y_0 + t eps, y_t | (x, c) ~ N((1-t) mu_c, [(1-t)^2 sigma_c^2 + t^2] I).
    Exact posterior expectation E[y_0 | y_t, x, c] is closed-form, enabling direct numerical
    verification of Proposition 1 (Tweedie implicit classifier log-likelihood ratio gradient).
    """

    def __init__(self, mu_norm: torch.Tensor, sigma_norm: float, mu_null: torch.Tensor, sigma_null: float):
        self.mu_norm = mu_norm
        self.s_norm = sigma_norm
        self.mu_null = mu_null
        self.s_null = sigma_null

    def _y0_hat(self, y_t: torch.Tensor, t: torch.Tensor, mu: torch.Tensor, sigma: float) -> torch.Tensor:
        t_v = t.view(-1, 1, 1, 1)
        a = 1.0 - t_v
        var_t = a.pow(2) * (sigma ** 2) + t_v.pow(2)
        # Posterior mean of Gaussian linear observation y_t = a * y_0 + t * eps
        return mu + (a * (sigma ** 2) / var_t) * (y_t - a * mu)

    def log_pt(self, y_t: torch.Tensor, t: torch.Tensor, drop_text: bool) -> torch.Tensor:
        t_v = t.view(-1, 1, 1, 1)
        a = 1.0 - t_v
        mu = self.mu_null if drop_text else self.mu_norm
        sigma = self.s_null if drop_text else self.s_norm
        var_t = a.pow(2) * (sigma ** 2) + t_v.pow(2)
        return -0.5 * ((y_t - a * mu).pow(2) / var_t).sum(dim=(1, 2, 3))

    def predict_velocity(self, y_t, t, x_cond, refs, prompt, drop_text: bool = False):
        mu = self.mu_null if drop_text else self.mu_norm
        sigma = self.s_null if drop_text else self.s_norm
        y0_hat = self._y0_hat(y_t, t, mu, sigma)
        t_v = t.view(-1, 1, 1, 1)
        return (y_t - y0_hat) / t_v


def test_proposition1_tweedie_implicit_classifier_identity():
    """Verify D_theta == (t^2 / (1-t)) * grad_{y_t} log[p_t(c_norm|y_t,x) / p_t(null|y_t,x)] exactly."""
    torch.manual_seed(0)
    x_cond = torch.zeros(2, 3, 8, 8)
    mu_norm = torch.zeros(2, 3, 8, 8)
    mu_null = torch.zeros(2, 3, 8, 8)
    mu_null[:, :, 2:4, 2:4] = 2.0  # defect region where null keeps defect and norm removes it

    editor = GaussianToyEditor(mu_norm, sigma_norm=0.4, mu_null=mu_null, sigma_null=0.3)
    t_val = 0.65
    t = torch.full((2,), t_val)
    y_t = torch.randn(2, 3, 8, 8, requires_grad=True)

    # Left-hand side: CGF displacement D_theta = -t * (v_norm - v_null)
    v_norm = editor.predict_velocity(y_t, t, x_cond, None, ["restore"], drop_text=False)
    v_null = editor.predict_velocity(y_t, t, x_cond, None, None, drop_text=True)
    D_lhs = -t_val * (v_norm - v_null)

    # Right-hand side: (t^2 / (1 - t)) * grad_{y_t} [log p_t(y_t | c_norm) - log p_t(y_t | null)]
    # (by Bayes rule, grad_{y_t} log[p(c|y_t)/p(null|y_t)] == grad_{y_t} log[p(y_t|c)/p(y_t|null)])
    llr = editor.log_pt(y_t, t, drop_text=False) - editor.log_pt(y_t, t, drop_text=True)
    (grad_llr,) = torch.autograd.grad(llr.sum(), y_t)
    D_rhs = (t_val ** 2 / (1.0 - t_val)) * grad_llr

    assert torch.allclose(D_lhs, D_rhs, atol=1e-5, rtol=1e-5)

    # Also verify compute_cgf localizes the defect block cleanly and separates normal vs anomalous
    cgf = compute_cgf(editor, mu_null, None, ["restore"], t_grid=(0.5, 0.7), num_noise=2)
    defect_amp = cgf.anomaly_map[:, 2:4, 2:4].mean()
    normal_amp = cgf.anomaly_map[:, 5:, 5:].mean()
    assert defect_amp > 5.0 * normal_amp


def test_direction_flip_and_executable_intervention_coupling():
    """Verify positive repair direction selects the defect block, while flipped (-D) collapses to 0."""
    torch.manual_seed(1)
    # Image space 16x16 split into 4x4 blocks of size 4x4 (16 blocks); defect at block (1, 1) -> idx 5
    r = torch.zeros(1, 3, 16, 16)
    r[:, :, 4:8, 4:8] = 1.5  # positive residual on defect block

    # Repair direction D pushes defect residual back toward 0 (so D = -1.5 on defect block)
    # Also add a spurious "beautification" push on normal block (3, 3) where residual r == 0!
    D = torch.zeros(1, 3, 16, 16)
    D[:, :, 4:8, 4:8] = -1.5
    D[:, :, 12:16, 12:16] = 2.5  # large magnitude, but wrong/spurious on clean background

    # Simple linear J = I (change in residual equals change in image)
    jvp_fn = lambda delta_x: delta_x

    res_pos = solve_intervention_coupling(r, D, jvp_fn, block_size=4, lam=0.2, steps=25, direction_sign=1.0)
    res_neg = solve_intervention_coupling(r, D, jvp_fn, block_size=4, lam=0.2, steps=25, direction_sign=-1.0)

    # Positive direction opens defect block (1,1) strongly and suppresses spurious normal block (3,3)
    assert res_pos.coef_map[0, 1, 1] > 0.85
    assert res_pos.coef_map[0, 3, 3] < 1e-4
    assert res_pos.objective_final < 0.2 * res_pos.objective_init

    # Flipped direction (-D) fails first-order condition -<Pr, PJD_i> > lam -> all coefficients collapse to 0!
    assert res_neg.coefficients.max().item() < 1e-6


def test_zero_drift_trajectory_projected_ode():
    """Verify exact zero pixel drift outside support_mask at t=0 (not freezing initial noise)."""
    torch.manual_seed(2)
    x_src = torch.randn(2, 3, 16, 16)
    support = torch.zeros(2, 1, 16, 16)
    support[:, :, 4:10, 4:10] = 1.0

    class DummyEditor:
        def predict_velocity(self, y_t, t, x_cond, refs, prompt, drop_text=False):
            # Arbitrary non-trivial velocity pushing toward 0 inside edit and constant offset elsewhere
            return y_t if not drop_text else y_t - x_cond

    gen = torch.Generator().manual_seed(123)
    x_edit = sample_zero_drift_ode(DummyEditor(), x_src, None, ["repair"], support, steps=12, cfg_scale=2.0, generator=gen)
    outside = (support == 0).expand_as(x_src)
    max_drift = (x_edit[outside] - x_src[outside]).abs().max().item()
    assert max_drift < 1e-5
    # Inside support should actually have moved away from x_src
    inside = (support == 1).expand_as(x_src)
    assert (x_edit[inside] - x_src[inside]).abs().mean().item() > 0.1


def test_field_propagation_gradient_flows_to_editor():
    """Verify L_field backpropagates directly through CGF into editor parameters."""
    torch.manual_seed(3)
    param = torch.nn.Parameter(torch.zeros(1, 3, 8, 8))

    class TrainableEditor:
        def predict_velocity(self, y_t, t, x_cond, refs, prompt, drop_text=False):
            return y_t - (x_cond + (0.0 if drop_text else param))

    x = torch.randn(1, 3, 8, 8)
    cgf = compute_cgf(TrainableEditor(), x, None, ["restore"], t_grid=(0.6,), num_noise=1, enable_grad=True)
    cal = MonotoneFieldCalibrator()
    logits = cal(cgf.anomaly_map, cgf.uncertainty)
    gt = torch.zeros(1, 8, 8)
    gt[:, 2:5, 2:5] = 1.0

    loss = field_supervision_loss(logits, gt) + idempotence_loss(cgf.y0_norm_mean, x)
    loss.backward()
    assert param.grad is not None and param.grad.abs().sum().item() > 0.0


def test_defect_width_bucketing_and_dedup(tmp_path: Path):
    # Micro 2px scratch vs large 16px stain
    masks = np.zeros((4, 64, 64), dtype=bool)
    masks[1, 10:50, 20:22] = True   # 2px wide scratch -> short_axis ~ 2.0
    masks[2, 10:28, 10:28] = True   # 18x18 square -> short_axis ~ 18.0
    w_micro = defect_short_axis_px(masks[1])
    w_med = defect_short_axis_px(masks[2])
    assert 1.5 <= w_micro <= 3.0
    assert 16.0 <= w_med <= 20.0

    maps = masks.astype(np.float32) + 0.05 * np.random.default_rng(0).random(masks.shape).astype(np.float32)
    res = evaluate_by_defect_width(masks, maps, [0.0, w_micro, w_med, 0.0])
    assert "micro_<4px" in res and "medium_10_24px" in res
    assert res["micro_<4px"]["pixel_ap"] > 0.99 and res["micro_<4px"]["recall_at_fpr1"] > 0.99

    # Dedup catches exact copy and near-duplicate while ignoring unrelated image
    h_dir = tmp_path / "heldout"
    c_dir = tmp_path / "cand"
    h_dir.mkdir(); c_dir.mkdir()
    rng = np.random.default_rng(11)
    img1 = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    img2 = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    Image.fromarray(img1).save(h_dir / "h1.png")
    Image.fromarray(np.clip(img1.astype(int) + 2, 0, 255).astype(np.uint8)).save(c_dir / "dup.png")
    Image.fromarray(img2).save(c_dir / "clean.png")

    hp, hd, ha = hash_paths([h_dir / "h1.png"], workers=2)
    cp, cd, ca = hash_paths([c_dir / "dup.png", c_dir / "clean.png"], workers=2)
    matches = find_near_duplicates(hp, hd, ha, cp, cd, ca, max_hamming=6)
    assert len(matches) == 1 and matches[0]["candidate"].endswith("dup.png")
