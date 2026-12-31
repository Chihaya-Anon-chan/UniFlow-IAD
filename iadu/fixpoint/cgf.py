"""FIXPOINT core primitives: Counterfactual Guidance Field (CGF), Executable Intervention
Coupling, Trajectory-Projected Zero-Drift ODE Sampling, and Field-Propagation Losses.

All primitives are backbone-agnostic and preserve the native pretrained distribution of
any rectified-flow in-context image editor (e.g. SenseNova-U1.5-8B-MoT or BAGEL-7B-MoT).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F


class FlowEditorAdapter(Protocol):
    """Minimal native interface required from a unified MoT editor.

    Rectified-flow convention:
      y_t = (1 - t) * y_0 + t * eps,  t in [0, 1] (t=0 clean, t=1 pure noise)
      v_theta(y_t, t | x_cond, refs, prompt) predicts (eps - y_0),
      so x0 prediction is: y0_hat = y_t - t * v_theta.
    """

    def predict_velocity(
        self,
        y_t: torch.Tensor,
        t: torch.Tensor,
        x_cond: torch.Tensor,
        refs: torch.Tensor | None,
        prompt: list[str] | None,
        drop_text: bool = False,
    ) -> torch.Tensor:
        """Return predicted velocity v_theta with the same shape as y_t: [B, C, H, W]."""
        ...


@dataclass
class CGFOutput:
    displacement: torch.Tensor      # [B, C, H, W] signed expected counterfactual displacement D_theta
    anomaly_map: torch.Tensor       # [B, H, W] expected magnitude A(x) = E[||D_theta||_2]
    image_score: torch.Tensor       # [B] scalar score S(x) = E[||D_theta||_2^2]
    uncertainty: torch.Tensor       # [B, H, W] epistemic variance U(x) = Var_eps[y0_hat_norm]
    y0_norm_mean: torch.Tensor      # [B, C, H, W] mean predicted counterfactual normal y0
    y0_null_mean: torch.Tensor      # [B, C, H, W] mean predicted null-text (keep) y0


def x0_from_velocity(y_t: torch.Tensor, t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Convert rectified-flow velocity v = eps - y_0 to clean endpoint prediction y0_hat."""
    t_view = t.view(-1, *([1] * (y_t.ndim - 1)))
    return y_t - t_view * v


def compute_cgf(
    adapter: FlowEditorAdapter,
    x_cond: torch.Tensor,
    refs: torch.Tensor | None,
    prompt_norm: list[str],
    t_grid: tuple[float, ...] = (0.5, 0.7, 0.85),
    num_noise: int = 2,
    latent_shape: tuple[int, ...] | None = None,
    generator: torch.Generator | None = None,
    enable_grad: bool = False,
) -> CGFOutput:
    """Compute Counterfactual Guidance Field (CGF) without multi-step sampling.

    Evaluates the native CFG text direction D_theta = y0_hat(c_norm) - y0_hat(null)
    = -t * (v(c_norm) - v(null)) from pure Gaussian noise y_t (since the clean query x_cond
    is always supplied in-context). Uses posterior expectations rather than samples to
    suppress stochastic texture phase-shift residuals.
    """
    shape = latent_shape if latent_shape is not None else tuple(x_cond.shape)
    bsz = shape[0]
    device, dtype = x_cond.device, x_cond.dtype

    disp_acc = torch.zeros(shape, device=device, dtype=torch.float32)
    amp_acc = torch.zeros((bsz, shape[2], shape[3]), device=device, dtype=torch.float32)
    sq_acc = torch.zeros((bsz,), device=device, dtype=torch.float32)
    y0_norm_list: list[torch.Tensor] = []
    y0_null_acc = torch.zeros(shape, device=device, dtype=torch.float32)

    total = len(t_grid) * num_noise
    ctx = torch.enable_grad() if enable_grad else torch.no_grad()
    with ctx:
        for t_val in t_grid:
            t_vec = torch.full((bsz,), float(t_val), device=device, dtype=dtype)
            t_view = t_vec.view(bsz, 1, 1, 1)
            for _ in range(num_noise):
                # Same noise y_t for both c_norm and null-text branches (paired variance reduction).
                eps = torch.randn(shape, device=device, dtype=dtype, generator=generator)
                # At inference, start from pure noise scaled at t (or standard N(0, I) input y_t).
                # Under standard rectified flow marginal at large t, y_t ~ N(0, I) when conditioned on x_cond;
                # to match training marginal of an editor when x_cond is close to y_0, we also allow
                # (1 - t) * x_cond + t * eps when shapes match, or pure eps otherwise.
                if tuple(x_cond.shape) == shape:
                    y_t = (1.0 - t_view) * x_cond + t_view * eps
                else:
                    y_t = eps
                v_norm = adapter.predict_velocity(y_t, t_vec, x_cond, refs, prompt_norm, drop_text=False)
                v_null = adapter.predict_velocity(y_t, t_vec, x_cond, refs, None, drop_text=True)

                y0_norm = x0_from_velocity(y_t, t_vec, v_norm).float()
                y0_null = x0_from_velocity(y_t, t_vec, v_null).float()
                d = y0_norm - y0_null  # equals -t * (v_norm - v_null)

                disp_acc = disp_acc + d
                amp_acc = amp_acc + d.norm(dim=1)
                sq_acc = sq_acc + d.flatten(1).pow(2).mean(dim=1)
                y0_norm_list.append(y0_norm)
                y0_null_acc = y0_null_acc + y0_null

    y0_stack = torch.stack(y0_norm_list, dim=0)  # [T*M, B, C, H, W]
    y0_mean = y0_stack.mean(dim=0)
    # Epistemic uncertainty across noise realizations (spatial L2 variance across channels)
    uncertainty = y0_stack.var(dim=0, unbiased=False).sum(dim=1)  # [B, H, W]

    return CGFOutput(
        displacement=disp_acc / total,
        anomaly_map=amp_acc / total,
        image_score=sq_acc / total,
        uncertainty=uncertainty,
        y0_norm_mean=y0_mean,
        y0_null_mean=y0_null_acc / total,
    )


@dataclass
class InterventionResult:
    coefficients: torch.Tensor          # [B, N] sparse support weights a* in [0, 1]
    coef_map: torch.Tensor              # [B, Gh, Gw] reshaped spatial support map
    first_order_score: torch.Tensor     # [B, N] -<Pr, P J D_i> directional alignment score
    objective_init: torch.Tensor        # [B] 0.5 ||P r||^2
    objective_final: torch.Tensor       # [B] 0.5 ||P(r + J D a*)||^2 + lam * sum(a*)


def split_into_blocks(field: torch.Tensor, block_size: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """Split [B, C, H, W] into non-overlapping blocks of size (block_size x block_size).

    Returns blocks [B, N, C, block_size, block_size] and grid (Gh, Gw).
    """
    b, c, h, w = field.shape
    if h % block_size != 0 or w % block_size != 0:
        raise ValueError(f"Field {(h, w)} must be divisible by block_size={block_size}")
    gh, gw = h // block_size, w // block_size
    blocks = field.view(b, c, gh, block_size, gw, block_size)
    blocks = blocks.permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, c, block_size, block_size)
    return blocks, (gh, gw)


def compose_from_blocks(
    blocks: torch.Tensor,
    weights: torch.Tensor,
    grid: tuple[int, int],
) -> torch.Tensor:
    """Recompose weighted blocks [B, N, C, bh, bw] with weights [B, N] -> [B, C, H, W]."""
    b, n, c, bh, bw = blocks.shape
    gh, gw = grid
    weighted = blocks * weights.view(b, n, 1, 1, 1)
    return weighted.view(b, gh, gw, c, bh, bw).permute(0, 3, 1, 4, 2, 5).reshape(b, c, gh * bh, gw * bw)


def solve_intervention_coupling(
    residual_r: torch.Tensor,
    candidate_D: torch.Tensor,
    jvp_fn: Callable[[torch.Tensor], torch.Tensor],
    proj_P: Callable[[torch.Tensor], torch.Tensor] | None = None,
    block_size: int = 8,
    lam: float = 0.05,
    trust_rho: float = 1e6,
    steps: int = 15,
    step_size: float | None = None,
    direction_sign: float = 1.0,
    shuffle_blocks: bool = False,
    generator: torch.Generator | None = None,
) -> InterventionResult:
    """Executable Counterfactual Intervention Coupling (unrolled trust-region sparse inverse solver).

    Solves per sample:
        a* = argmin_{0 <= a_i <= 1, ||D a||_2 <= rho}  0.5 || P(r + J(D a)) ||_2^2 + lam * sum_i a_i

    where `candidate_D` is the signed repair direction from CGF and `jvp_fn(delta_x)` computes
    the first-order change in the understanding residual J @ delta_x (via torch.func.jvp or
    finite-difference directional derivative).

    Supports diagnostic ablations directly:
      - `direction_sign = -1.0`: direction-flip test (must collapse a* if coupling is genuinely causal).
      - `shuffle_blocks = True`: block-permutation placebo test.
    """
    P = proj_P if proj_P is not None else (lambda z: z)
    D = candidate_D * float(direction_sign)
    blocks, grid = split_into_blocks(D, block_size)  # [B, N, C, bh, bw]
    b, n = blocks.shape[:2]
    if shuffle_blocks:
        perm = torch.randperm(n, device=D.device, generator=generator)
        blocks = blocks[:, perm]

    Pr = P(residual_r)  # [B, ...]
    pr_flat = Pr.flatten(1)  # [B, M]

    # Evaluate JVP per block or via linear operator; for tractable N (e.g. 16x16=256) or exact small probes,
    # we use adjoint / autograd through composed D(a) so we never materialize dense J.
    a = torch.zeros((b, n), device=D.device, dtype=torch.float32)

    def _apply_PJD(w: torch.Tensor) -> torch.Tensor:
        delta_x = compose_from_blocks(blocks, w, grid)
        return P(jvp_fn(delta_x)).flatten(1)

    # First-order opening score -<Pr, P J D_i> computed via a single VJP at a=0!
    a_zero = torch.zeros((b, n), device=D.device, dtype=torch.float32, requires_grad=True)
    pjd_zero = _apply_PJD(a_zero)
    # gradient of 0.5 * ||Pr + PJD(a)||^2 w.r.t. a at a=0 is <Pr, P J D_i>
    inner = (pr_flat.detach() * pjd_zero).sum()
    (grad0,) = torch.autograd.grad(inner, a_zero, create_graph=False)
    first_order = -grad0.detach()  # [B, N]; opening condition: first_order > lam

    # Estimate step size from Lipschitz bound if not provided (1 power iteration on J^T P^T P J)
    if step_size is None:
        v = torch.randn((b, n), device=D.device, dtype=torch.float32, generator=generator)
        v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-8)
        for _ in range(3):
            v_req = v.detach().requires_grad_(True)
            pv = _apply_PJD(v_req)
            (jtjv,) = torch.autograd.grad(0.5 * pv.pow(2).sum(), v_req)
            lip = jtjv.norm(dim=1, keepdim=True).clamp_min(1e-6)
            v = jtjv.detach() / lip
        step_size = float(0.9 / lip.max().item())

    obj_init = 0.5 * pr_flat.pow(2).sum(dim=1)
    block_l2_sq = blocks.flatten(2).pow(2).sum(dim=2)  # [B, N], orthogonal non-overlapping blocks!

    # Projected proximal gradient (ISTA with box [0, 1] + trust-region L2 ball ||D a||_2 <= rho)
    for _ in range(steps):
        a_req = a.detach().requires_grad_(True)
        res = pr_flat.detach() + _apply_PJD(a_req)
        loss_quad = 0.5 * res.pow(2).sum()
        (grad_a,) = torch.autograd.grad(loss_quad, a_req)
        a = (a - step_size * (grad_a.detach() + lam)).clamp(0.0, 1.0)
        # Trust-region projection: ||D a||_2 = sqrt(sum_i a_i^2 ||D_i||_2^2) <= rho
        da_norm = (a.pow(2) * block_l2_sq).sum(dim=1, keepdim=True).sqrt()
        scale = (trust_rho / da_norm.clamp_min(1e-8)).clamp(max=1.0)
        a = a * scale

    with torch.no_grad():
        res_final = pr_flat + _apply_PJD(a)
        obj_final = 0.5 * res_final.pow(2).sum(dim=1) + lam * a.sum(dim=1)

    return InterventionResult(
        coefficients=a,
        coef_map=a.view(b, grid[0], grid[1]),
        first_order_score=first_order,
        objective_init=obj_init,
        objective_final=obj_final,
    )


@torch.no_grad()
def sample_zero_drift_ode(
    adapter: FlowEditorAdapter,
    x_src: torch.Tensor,
    refs: torch.Tensor | None,
    prompt: list[str],
    support_mask: torch.Tensor,
    steps: int = 28,
    cfg_scale: float = 4.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Euler ODE sampling with exact zero-drift trajectory projection outside `support_mask`.

    Outside S (`support_mask == 0`), forces the state to follow the known linear noising
    trajectory z_t^src = (1 - t) * x_src + t * eps using the exact same initial noise `eps`.
    At t = 0, this mathematically guarantees x_edit == x_src identically on S^c (avoiding the
    naive velocity-zeroing bug that freezes initial noise outside S).

    `support_mask`: [B, 1, H, W] float in [0, 1] (binary 0/1 for exact zero drift).
    """
    eps = torch.randn(x_src.shape, device=x_src.device, dtype=x_src.dtype, generator=generator)
    y = eps.clone()
    mask = support_mask.to(device=x_src.device, dtype=x_src.dtype)
    if mask.ndim == 3:
        mask = mask[:, None]
    if mask.shape[-2:] != x_src.shape[-2:]:
        mask = F.interpolate(mask, size=x_src.shape[-2:], mode="nearest")

    ts = torch.linspace(1.0, 0.0, steps + 1, device=x_src.device, dtype=x_src.dtype)
    bsz = x_src.shape[0]
    for i in range(steps):
        t_cur, t_nxt = ts[i], ts[i + 1]
        t_vec = torch.full((bsz,), float(t_cur), device=x_src.device, dtype=x_src.dtype)
        v_cond = adapter.predict_velocity(y, t_vec, x_src, refs, prompt, drop_text=False)
        if cfg_scale != 1.0:
            v_null = adapter.predict_velocity(y, t_vec, x_src, refs, None, drop_text=True)
            v = v_null + cfg_scale * (v_cond - v_null)
        else:
            v = v_cond
        y_edit = y + (t_nxt - t_cur) * v
        z_src_nxt = (1.0 - t_nxt) * x_src + t_nxt * eps
        y = mask * y_edit + (1.0 - mask) * z_src_nxt
    return y


class MonotoneFieldCalibrator(nn.Module):
    """Strictly monotone (5-parameter) multi-scale calibrator mapping CGF signals to pixel logits.

    Because all spatial smoothing gains are strictly positive via `softplus`, `d(logit)/d(A) > 0`
    everywhere: the calibrator can never invert anomaly ordering or overfit to source-domain textures.
    """

    def __init__(self, in_channels: int = 2, hidden: int = 32) -> None:
        super().__init__()
        self.raw_gain = nn.Parameter(torch.tensor(2.0))       # pixel-level CGF amplitude gain
        self.raw_gain_s3 = nn.Parameter(torch.tensor(-1.0))   # 3x3 smoothed CGF gain
        self.raw_gain_s7 = nn.Parameter(torch.tensor(-2.0))   # 7x7 smoothed CGF gain
        self.raw_unc_pen = nn.Parameter(torch.tensor(-3.0))   # epistemic uncertainty damping
        self.bias = nn.Parameter(torch.tensor(-2.5))

    def forward(self, anomaly_map: torch.Tensor, uncertainty: torch.Tensor | None = None) -> torch.Tensor:
        a = anomaly_map[:, None]
        a3 = F.avg_pool2d(a, kernel_size=3, stride=1, padding=1)
        a7 = F.avg_pool2d(a, kernel_size=7, stride=1, padding=3)
        gain = F.softplus(self.raw_gain)
        g3 = F.softplus(self.raw_gain_s3)
        g7 = F.softplus(self.raw_gain_s7)
        out = gain * a + g3 * a3 + g7 * a7 + self.bias
        if uncertainty is not None:
            out = out - F.softplus(self.raw_unc_pen) * uncertainty[:, None]
        return out[:, 0]


def idempotence_loss(y0_pred_normal: torch.Tensor, x_normal: torch.Tensor) -> torch.Tensor:
    """One-step fixed-point constraint L_idem on normal images: R(x_n) = x_n."""
    return F.mse_loss(y0_pred_normal.float(), x_normal.float())


def field_supervision_loss(
    logits: torch.Tensor,
    target_mask: torch.Tensor,
    dice_weight: float = 1.0,
    pos_weight: float = 1.0,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    """L_field: propagates segmentation supervision straight through CGF into the generator."""
    t = target_mask.float()
    if logits.shape[-2:] != t.shape[-2:]:
        logits = F.interpolate(logits[:, None], size=t.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    if pos_weight != 1.0 or focal_gamma > 0.0:
        bce_raw = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
        pt = torch.exp(-bce_raw)
        w = torch.where(t > 0.5, torch.full_like(t, float(pos_weight)), torch.ones_like(t))
        bce = (w * ((1.0 - pt) ** float(focal_gamma)) * bce_raw).mean()
    else:
        bce = F.binary_cross_entropy_with_logits(logits, t)
    prob = logits.sigmoid().flatten(1)
    t_flat = t.flatten(1)
    nonempty = t_flat.amax(1) > 0
    if nonempty.any():
        p_ne, t_ne = prob[nonempty], t_flat[nonempty]
        dice = 1.0 - (2.0 * (p_ne * t_ne).sum(1) + 1.0) / (p_ne.sum(1) + t_ne.sum(1) + 1.0)
        return bce + dice_weight * dice.mean()
    return bce
