"""MoT-Bridge: Native Continuous Physical Field Bridge for SenseNova-U1.5-8B-MoT.

Replaces lossy external RGB heatmap overlays (`Image-3`) and brittle hard-thresholded
`candidate_bbox=none` text strings with a native, extremum-preserving, zero-initialized
gated residual injection directly into the Query image's `<IMG_CONTEXT>` visual tokens:

  1. Full-resolution 6-channel physical field input `[B, 6, H, W]`:
       `[D_r, D_g, D_b, A, P_cal, U]`
     where `D` is the signed counterfactual displacement (3ch), `A = ||D||_2` (1ch),
     `P_cal` is the calibrated anomaly probability (1ch), and `U` is epistemic uncertainty (1ch).
  2. Optional `_mot_gen` hidden-state diff `delta_h_gen` of shape `[B, H_t, W_t, gen_hidden_dim]`
     (default `4096` for SenseNova-U1.5-8B-MoT).
  3. Extremum-preserving spatial downsampling to the exact `(H_t, W_t)` visual token grid:
       - Lightweight 2-layer Conv stem (avg + max pooled to `(H_t, W_t)`)
       - Parallel direct `MaxPool` + `Top4Pool` + `AvgPool` on full-res field
     so 2–4px micro-scratches are NEVER diluted before reaching `_und`.
  4. Strict Zero-Init gated residual injection:
       `e_query <- e_query + tanh(gamma_1) * e_field + tanh(gamma_2) * e_gen`
     with `gamma_1 = 0.0`, `gamma_2 = 0.0` at initialization -> 100% bit-exact equivalence
     to Standalone `_und` at step 0, while preserving non-zero gradient flow into `gamma_1`/`gamma_2`.
  5. Optional continuous `<FIELD_SUMMARY>` global token projected from `[top0.5%, top5%, max, mean]`
     (also zero-init gated via `tanh(gamma_summary)`).
  6. Built-in `apply_field_intervention(field, delta_h, mode)` supporting:
       `"aligned"` | `"shifted"` | `"swapped"` | `"zero"`
     for 15% anti-sycophancy field-perturbation training immunity AND causal shifted-heatmap
     evaluation audits.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


InterventionMode = Literal["aligned", "shifted", "swapped", "zero"]
VALID_INTERVENTION_MODES: tuple[str, ...] = ("aligned", "shifted", "swapped", "zero")


def _to_bchw(x: torch.Tensor | np.ndarray, expected_c: int | None = None) -> torch.Tensor:
    """Normalize tensor/ndarray to float32 `[B, C, H, W]`."""
    t = torch.as_tensor(x, dtype=torch.float32)
    if t.ndim == 2:
        t = t.unsqueeze(0).unsqueeze(0)
    elif t.ndim == 3:
        if expected_c == 1:
            t = t.unsqueeze(1)
        elif expected_c == 3 and t.shape[0] == 3:
            t = t.unsqueeze(0)
        elif expected_c == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1).unsqueeze(0)
        elif expected_c == 6 and t.shape[0] == 6:
            t = t.unsqueeze(0)
        else:
            t = t.unsqueeze(0)
    elif t.ndim == 4:
        if expected_c is not None and t.shape[1] != expected_c and t.shape[-1] == expected_c:
            t = t.permute(0, 3, 1, 2)
    else:
        raise ValueError(f"Expected 2D/3D/4D spatial tensor, got shape {tuple(t.shape)}")
    return t


def pack_physical_field(
    displacement: torch.Tensor | np.ndarray | None = None,
    anomaly_map: torch.Tensor | np.ndarray | None = None,
    cal_prob: torch.Tensor | np.ndarray | None = None,
    uncertainty: torch.Tensor | np.ndarray | None = None,
    target_hw: tuple[int, int] | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Pack `[D(3ch), A(1ch), P_cal(1ch), U(1ch)]` into a single `[B, 6, H, W]` tensor.

    Missing channels are filled gracefully with zeros (or derived: `A = ||D||_2` if `D` is given).
    All channels are spatially aligned to `target_hw` (or the highest-resolution provided tensor).
    """
    tensors: dict[str, torch.Tensor | None] = {
        "D": _to_bchw(displacement, expected_c=3) if displacement is not None else None,
        "A": _to_bchw(anomaly_map, expected_c=1) if anomaly_map is not None else None,
        "P": _to_bchw(cal_prob, expected_c=1) if cal_prob is not None else None,
        "U": _to_bchw(uncertainty, expected_c=1) if uncertainty is not None else None,
    }
    present = [v for v in tensors.values() if v is not None]
    if not present:
        raise ValueError("At least one of displacement, anomaly_map, cal_prob, or uncertainty must be provided.")

    bsz = max(int(v.shape[0]) for v in present)
    if target_hw is None:
        ref_h = max(int(v.shape[-2]) for v in present)
        ref_w = max(int(v.shape[-1]) for v in present)
        target_hw = (ref_h, ref_w)
    h, w = int(target_hw[0]), int(target_hw[1])

    dev = torch.device(device) if device is not None else present[0].device

    def _align(t: torch.Tensor | None, ch: int) -> torch.Tensor:
        if t is None:
            return torch.zeros((bsz, ch, h, w), device=dev, dtype=torch.float32)
        t = t.to(device=dev, dtype=torch.float32)
        if t.shape[0] == 1 and bsz > 1:
            t = t.expand(bsz, -1, -1, -1)
        if t.shape[1] != ch:
            if ch == 3 and t.shape[1] == 1:
                t = t.expand(-1, 3, -1, -1)
            elif ch == 1 and t.shape[1] > 1:
                t = torch.linalg.vector_norm(t, dim=1, keepdim=True)
            else:
                raise ValueError(f"Channel mismatch: expected {ch}, got shape {tuple(t.shape)}")
        if (t.shape[-2], t.shape[-1]) != (h, w):
            t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
        return t

    d_t = _align(tensors["D"], 3)
    if tensors["A"] is None and tensors["D"] is not None:
        a_t = torch.linalg.vector_norm(d_t, dim=1, keepdim=True)
    else:
        a_t = _align(tensors["A"], 1)
    p_t = _align(tensors["P"], 1)
    u_t = _align(tensors["U"], 1)

    field = torch.cat([d_t, a_t, p_t, u_t], dim=1)  # [B, 6, H, W]
    return field.to(device=dev, dtype=dtype)


def compute_field_global_stats(field: torch.Tensor) -> torch.Tensor:
    """Compute `[B, 4]` global statistics `[top0.5%, top5%, max, mean]` from the field.

    Uses the calibrated probability channel `field[:, 4]` when non-zero, otherwise falls back
    to the anomaly magnitude channel `field[:, 3]`.
    """
    if field.ndim != 4 or field.shape[1] < 5:
        raise ValueError(f"Expected field [B, >=5, H, W], got {tuple(field.shape)}")
    bsz = field.shape[0]
    p_ch = field[:, 4].float().reshape(bsz, -1)
    a_ch = field[:, 3].float().reshape(bsz, -1)
    # Per-sample fallback to A if P_cal is identically zero
    use_p = (p_ch.abs().amax(dim=1, keepdim=True) > 1e-8)
    sal = torch.where(use_p, p_ch, a_ch)

    n_pix = sal.shape[1]
    k_005 = max(1, min(n_pix, int(math.ceil(n_pix * 0.005))))
    k_05 = max(1, min(n_pix, int(math.ceil(n_pix * 0.05))))

    top005 = sal.topk(k_005, dim=1).values.mean(dim=1)
    top05 = sal.topk(k_05, dim=1).values.mean(dim=1)
    mx = sal.amax(dim=1)
    mn = sal.mean(dim=1)
    return torch.stack([top005, top05, mx, mn], dim=1).to(dtype=field.dtype)


def top_k_adaptive_pool2d(
    x: torch.Tensor,
    output_size: tuple[int, int],
    k: int = 4,
) -> torch.Tensor:
    """Differentiable extremum-preserving Top-k adaptive spatial pooling to `(H_t, W_t)`.

    Partitions each spatial cell `(u, v)` into `s_h x s_w` sub-pixels (using exact reshaping when
    `H % H_t == 0` and `W % W_t == 0`, or bilinear upsampling/resampling to `(H_t * s_h, W_t * s_w)`
    otherwise) and averages the top-`k` largest values inside every cell. Preserves narrow 2–4px
    scratches and pinholes without diluting them into cell-wide background averages.
    """
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor [B, C, H, W], got {tuple(x.shape)}")
    bsz, ch, h, w = x.shape
    ht, wt = int(output_size[0]), int(output_size[1])
    if ht < 1 or wt < 1:
        raise ValueError(f"Invalid output_size={output_size}")

    if h >= ht and w >= wt and (h % ht == 0) and (w % wt == 0):
        sh = h // ht
        sw = w // wt
        grid = x
    else:
        # Ensure each cell has at least 4 sub-pixels when possible so top-k is meaningful
        sh = max(2, int(round(h / max(ht, 1))))
        sw = max(2, int(round(w / max(wt, 1))))
        sh = min(sh, 16)
        sw = min(sw, 16)
        grid = F.interpolate(x, size=(ht * sh, wt * sw), mode="bilinear", align_corners=False)

    # Reshape [B, C, ht, sh, wt, sw] -> [B, C, ht, wt, sh*sw]
    cells = grid.reshape(bsz, ch, ht, sh, wt, sw).permute(0, 1, 2, 4, 3, 5).reshape(bsz, ch, ht, wt, sh * sw)
    k_eff = max(1, min(int(k), sh * sw))
    return cells.topk(k_eff, dim=-1).values.mean(dim=-1)


def _normalize_delta_h_layout(
    delta_h: torch.Tensor,
    gen_hidden_dim: int | None = None,
) -> tuple[torch.Tensor, bool]:
    """Normalize `delta_h` to `[B, H_t, W_t, D]`; returns `(tensor_bhwd, was_3d)`."""
    if delta_h.ndim == 3:
        return delta_h.unsqueeze(0), True
    if delta_h.ndim == 4:
        # Handle optional [B, D, H_t, W_t] layout transparently
        if gen_hidden_dim is not None and delta_h.shape[-1] != gen_hidden_dim and delta_h.shape[1] == gen_hidden_dim:
            return delta_h.permute(0, 2, 3, 1).contiguous(), False
        return delta_h, False
    raise ValueError(f"Expected delta_h [B, H_t, W_t, D] or [H_t, W_t, D], got {tuple(delta_h.shape)}")


def apply_field_intervention(
    field: torch.Tensor,
    delta_h: torch.Tensor | None = None,
    mode: InterventionMode | str = "aligned",
    shift_yx: tuple[int, int] | None = None,
    shift_frac: tuple[float, float] | None = None,
    rng: random.Random | None = None,
    swap_field: torch.Tensor | None = None,
    swap_delta_h: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply causal field intervention for training immunity or shifted-heatmap evaluation audits.

    Modes:
      - `"aligned"`: identity (exact physical alignment with Query image).
      - `"shifted"`: 2D circular spatial roll (`torch.roll`) preserving 100% of pixel-wise
        amplitude distribution, histogram, L1/L2 energy, mean, max, and top-k quantiles!
        Co-shifts `delta_h` proportionally along `(H_t, W_t)` when provided.
      - `"swapped"`: replaces with `swap_field` (or batch-rolled sample if `B >= 2`, or
        180-degree spatial flip fallback for single-item `B == 1` when no `swap_field` is given).
      - `"zero"`: zeroes out both `field` and `delta_h` (standalone baseline check).
    """
    mode_norm = str(mode).strip().lower()
    if mode_norm not in VALID_INTERVENTION_MODES:
        raise ValueError(f"Unsupported field intervention mode {mode!r}; expected one of {VALID_INTERVENTION_MODES}")

    if mode_norm == "aligned":
        return field, delta_h

    if mode_norm == "zero":
        z_field = torch.zeros_like(field)
        z_dh = torch.zeros_like(delta_h) if delta_h is not None else None
        return z_field, z_dh

    if field.ndim != 4:
        raise ValueError(f"Expected field [B, C, H, W], got {tuple(field.shape)}")
    bsz, _, h, w = field.shape

    if mode_norm == "shifted":
        if shift_yx is not None:
            dy, dx = int(shift_yx[0]), int(shift_yx[1])
            fy = float(dy) / max(h, 1)
            fx = float(dx) / max(w, 1)
        else:
            if shift_frac is not None:
                fy, fx = float(shift_frac[0]), float(shift_frac[1])
            else:
                r = rng or random.Random()
                # Sample non-trivial shift in [0.25, 0.75] so peaks move away from original defect
                fy = r.uniform(0.25, 0.75)
                fx = r.uniform(0.25, 0.75)
            dy = int(round(fy * h))
            dx = int(round(fx * w))
            if h > 1 and (dy % h == 0):
                dy = max(1, h // 2)
            if w > 1 and (dx % w == 0):
                dx = max(1, w // 2)

        shifted_field = torch.roll(field, shifts=(dy, dx), dims=(-2, -1))
        shifted_dh: torch.Tensor | None = None
        if delta_h is not None:
            dh_4d, was_3d = _normalize_delta_h_layout(delta_h)
            ht, wt = int(dh_4d.shape[1]), int(dh_4d.shape[2])
            dty = int(round(fy * ht))
            dtx = int(round(fx * wt))
            if ht > 1 and (dty % ht == 0):
                dty = max(1, ht // 2)
            if wt > 1 and (dtx % wt == 0):
                dtx = max(1, wt // 2)
            dh_rolled = torch.roll(dh_4d, shifts=(dty, dtx), dims=(1, 2))
            shifted_dh = dh_rolled[0] if was_3d else dh_rolled
        return shifted_field, shifted_dh

    # mode_norm == "swapped"
    if swap_field is not None:
        sf = swap_field.to(device=field.device, dtype=field.dtype)
        if sf.ndim == 3:
            sf = sf.unsqueeze(0)
        if (sf.shape[-2], sf.shape[-1]) != (h, w):
            sf = F.interpolate(sf, size=(h, w), mode="bilinear", align_corners=False)
        if sf.shape[0] == 1 and bsz > 1:
            sf = sf.expand(bsz, -1, -1, -1)
        sdh: torch.Tensor | None = None
        if delta_h is not None:
            if swap_delta_h is not None:
                sdh = swap_delta_h.to(device=delta_h.device, dtype=delta_h.dtype)
            else:
                dh_4d, was_3d = _normalize_delta_h_layout(delta_h)
                flipped = torch.flip(dh_4d, dims=(1, 2))
                sdh = flipped[0] if was_3d else flipped
        return sf, sdh

    if bsz >= 2:
        sf = torch.roll(field, shifts=1, dims=0)
        sdh = torch.roll(delta_h, shifts=1, dims=0) if (delta_h is not None and delta_h.ndim == 4) else delta_h
        return sf, sdh

    # Single-sample deterministic swap fallback (180-degree spatial inversion preserves energy distribution)
    sf = torch.flip(field, dims=(-2, -1))
    sdh = None
    if delta_h is not None:
        dh_4d, was_3d = _normalize_delta_h_layout(delta_h)
        flipped = torch.flip(dh_4d, dims=(1, 2))
        sdh = flipped[0] if was_3d else flipped
    return sf, sdh


@dataclass
class MoTBridgeConfig:
    hidden_size: int = 4096
    field_channels: int = 6
    gen_hidden_dim: int = 4096
    conv_channels: int = 64
    mlp_hidden_dim: int = 256
    gen_bottleneck_dim: int = 256
    top_k_pool: int = 4
    use_gen_hidden: bool = True
    emit_summary_token: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MoTBridge(nn.Module):
    """Native continuous physical field bridge injecting into Query `<IMG_CONTEXT>` visual tokens.

    Guarantees:
      - Step-0 identity: `gamma_1 = 0`, `gamma_2 = 0`, `gamma_summary = 0` -> zero perturbation
        at initialization (`tanh(0) == 0.0` exact), so Standalone `_und` accuracy is 100% preserved.
      - Strict `zero` intervention identity: `intervention_mode == "zero"` (or identically zero
        field + delta_h) short-circuits past biased projection layers, returning bit-exact
        `query_visual_tokens` even after training!
      - Extremum preservation: parallel `MaxPool + Top4Pool + AvgPool` + lightweight 2-layer Conv
        stem directly from full-resolution `[B, 6, H, W]` to `(H_t, W_t)`.
      - Non-zero step-0 gradients: projection MLPs use standard initialization while residual gates
        are zero-initialized, so `dL/d(gamma_1)` is immediately informative on the first step.
    """

    def __init__(
        self,
        hidden_size: int = 4096,
        field_channels: int = 6,
        gen_hidden_dim: int = 4096,
        conv_channels: int = 64,
        mlp_hidden_dim: int = 256,
        gen_bottleneck_dim: int = 256,
        top_k_pool: int = 4,
        use_gen_hidden: bool = True,
        emit_summary_token: bool = False,
        enable_summary_token: bool | None = None,
    ) -> None:
        super().__init__()
        summary_flag = bool(enable_summary_token) if enable_summary_token is not None else bool(emit_summary_token)
        self.config = MoTBridgeConfig(
            hidden_size=int(hidden_size),
            field_channels=int(field_channels),
            gen_hidden_dim=int(gen_hidden_dim),
            conv_channels=int(conv_channels),
            mlp_hidden_dim=int(mlp_hidden_dim),
            gen_bottleneck_dim=int(gen_bottleneck_dim),
            top_k_pool=int(top_k_pool),
            use_gen_hidden=bool(use_gen_hidden),
            emit_summary_token=summary_flag,
        )
        c_in = self.config.field_channels
        c_conv = self.config.conv_channels
        c_mlp = self.config.mlp_hidden_dim
        h_dim = self.config.hidden_size

        # Lightweight 2-layer stride-preserving Conv stem (keeps 2-4px scratches sharp)
        self.conv_stem = nn.Sequential(
            nn.Conv2d(c_in, c_conv // 2, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(c_conv // 2, c_conv, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )

        # Feature fusion dim: conv_avg (c_conv) + conv_max (c_conv) + max (c_in) + top4 (c_in) + avg (c_in)
        fused_dim = 2 * c_conv + 3 * c_in
        self.field_norm = nn.LayerNorm(fused_dim)
        self.field_proj = nn.Sequential(
            nn.Linear(fused_dim, c_mlp),
            nn.GELU(),
            nn.Linear(c_mlp, h_dim),
        )

        # Optional `_mot_gen` hidden-state diff low-rank bottleneck projector
        if self.config.use_gen_hidden:
            self.gen_norm = nn.LayerNorm(self.config.gen_hidden_dim)
            self.gen_proj = nn.Sequential(
                nn.Linear(self.config.gen_hidden_dim, self.config.gen_bottleneck_dim),
                nn.GELU(),
                nn.Linear(self.config.gen_bottleneck_dim, h_dim),
            )
        else:
            self.gen_norm = None
            self.gen_proj = None

        # Optional continuous `<FIELD_SUMMARY>` global token projector
        if self.config.emit_summary_token:
            summary_in_dim = 4 + 2 * fused_dim  # [top0.5%, top5%, max, mean] + global max/mean of fused grid
            self.summary_norm = nn.LayerNorm(summary_in_dim)
            self.summary_proj = nn.Sequential(
                nn.Linear(summary_in_dim, c_mlp),
                nn.GELU(),
                nn.Linear(c_mlp, h_dim),
            )
        else:
            self.summary_norm = None
            self.summary_proj = None

        # Strict Zero-Init residual gates (`tanh(0.0) == 0.0` exact!)
        self.gamma_1 = nn.Parameter(torch.zeros(()))
        self.gamma_2 = nn.Parameter(torch.zeros(())) if self.config.use_gen_hidden else None
        self.gamma_summary = nn.Parameter(torch.zeros(())) if self.config.emit_summary_token else None

    def encode_spatial_features(
        self,
        field: torch.Tensor,
        grid_hw: tuple[int, int],
    ) -> torch.Tensor:
        """Downsample full-res `[B, C, H, W]` field to extremum-preserving `[B, H_t, W_t, F]` features."""
        ht, wt = int(grid_hw[0]), int(grid_hw[1])
        param_dtype = self.conv_stem[0].weight.dtype
        param_device = self.conv_stem[0].weight.device
        f_in = field.to(device=param_device, dtype=param_dtype)

        # 1. Lightweight 2-layer Conv stem -> avg + max pool to exact (H_t, W_t)
        c_feat = self.conv_stem(f_in)
        c_avg = F.adaptive_avg_pool2d(c_feat, (ht, wt))
        c_max = F.adaptive_max_pool2d(c_feat, (ht, wt))

        # 2. Direct full-resolution parallel extremum pooling (MaxPool + Top4Pool + AvgPool)
        p_max = F.adaptive_max_pool2d(f_in, (ht, wt))
        p_top4 = top_k_adaptive_pool2d(f_in, (ht, wt), k=self.config.top_k_pool)
        p_avg = F.adaptive_avg_pool2d(f_in, (ht, wt))

        fused = torch.cat([c_avg, c_max, p_max, p_top4, p_avg], dim=1)  # [B, F, H_t, W_t]
        return fused.permute(0, 2, 3, 1).contiguous()  # [B, H_t, W_t, F]

    def forward(
        self,
        query_visual_tokens: torch.Tensor,
        field: torch.Tensor,
        grid_hw: tuple[int, int],
        delta_h_gen: torch.Tensor | None = None,
        global_stats: torch.Tensor | None = None,
        intervention_mode: InterventionMode | str = "aligned",
        shift_yx: tuple[int, int] | None = None,
        shift_frac: tuple[float, float] | None = None,
        rng: random.Random | None = None,
        swap_field: torch.Tensor | None = None,
        swap_delta_h: torch.Tensor | None = None,
        return_summary_token: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Inject continuous field (+ optional `_mot_gen` hidden diff) into Query visual tokens.

        Args:
            query_visual_tokens: `[B, H_t*W_t, D]` or `[B, H_t, W_t, D]` or `[H_t*W_t, D]`.
            field: `[B, 6, H, W]` continuous physical field `[D(3), A(1), P_cal(1), U(1)]`.
            grid_hw: exact `(H_t, W_t)` token grid dimensions of the Query image.
            delta_h_gen: optional `[B, H_t, W_t, gen_hidden_dim]` hidden-state diff.
            global_stats: optional `[B, 4]` `[top0.5%, top5%, max, mean]` (auto-computed if None).
            intervention_mode: `"aligned"` | `"shifted"` | `"swapped"` | `"zero"`.

        Returns:
            `(injected_tokens, summary_token)` where `injected_tokens` matches the exact shape and
            dtype of `query_visual_tokens`, and `summary_token` has shape `[B, 1, D]` (or `None`).
        """
        orig_shape = query_visual_tokens.shape
        orig_dtype = query_visual_tokens.dtype
        orig_device = query_visual_tokens.device
        ht, wt = int(grid_hw[0]), int(grid_hw[1])

        if query_visual_tokens.ndim == 2:
            q_toks = query_visual_tokens.unsqueeze(0)  # [1, N, D]
        elif query_visual_tokens.ndim == 4:
            q_toks = query_visual_tokens.reshape(query_visual_tokens.shape[0], -1, query_visual_tokens.shape[-1])
        elif query_visual_tokens.ndim == 3:
            q_toks = query_visual_tokens
        else:
            raise ValueError(f"Unexpected query_visual_tokens shape {tuple(orig_shape)}")

        bsz, n_tok, h_dim = q_toks.shape
        if n_tok != ht * wt:
            raise ValueError(f"Token count mismatch: query_visual_tokens has {n_tok} tokens vs grid {ht}x{wt}={ht*wt}")
        if h_dim != self.config.hidden_size:
            raise ValueError(f"Hidden dim mismatch: got {h_dim}, expected {self.config.hidden_size}")

        want_summary = self.config.emit_summary_token if return_summary_token is None else bool(return_summary_token)
        mode_norm = str(intervention_mode).strip().lower()

        f_4d = _to_bchw(field, expected_c=self.config.field_channels)
        if f_4d.shape[0] == 1 and bsz > 1:
            f_4d = f_4d.expand(bsz, -1, -1, -1)

        # P1-4 strict zero-intervention short-circuit: bypass biased conv/linear layers for bit-exact identity!
        is_all_zero_input = bool(torch.all(f_4d == 0.0).item()) and (
            delta_h_gen is None or bool(torch.all(delta_h_gen == 0.0).item())
        )
        if mode_norm == "zero" or is_all_zero_input:
            zero_summary = (
                torch.zeros((bsz, 1, h_dim), device=orig_device, dtype=orig_dtype)
                if (want_summary and self.summary_proj is not None)
                else None
            )
            return query_visual_tokens, zero_summary

        f_int, dh_int = apply_field_intervention(
            f_4d,
            delta_h=delta_h_gen,
            mode=mode_norm,
            shift_yx=shift_yx,
            shift_frac=shift_frac,
            rng=rng,
            swap_field=swap_field,
            swap_delta_h=swap_delta_h,
        )

        # 1. Extremum-preserving spatial physical field branch
        fused = self.encode_spatial_features(f_int, (ht, wt))  # [B, H_t, W_t, F]
        e_field = self.field_proj(self.field_norm(fused)).reshape(bsz, ht * wt, h_dim)
        g1 = torch.tanh(self.gamma_1)
        delta = g1 * e_field

        # 2. Optional `_mot_gen` hidden-state diff branch
        if dh_int is not None and self.gen_proj is not None and self.gen_norm is not None:
            dh_4d, _ = _normalize_delta_h_layout(dh_int, gen_hidden_dim=self.config.gen_hidden_dim)
            dh_4d = dh_4d.to(device=e_field.device, dtype=e_field.dtype)
            if dh_4d.shape[0] == 1 and bsz > 1:
                dh_4d = dh_4d.expand(bsz, -1, -1, -1)
            if (dh_4d.shape[1], dh_4d.shape[2]) != (ht, wt):
                dh_4d = F.interpolate(
                    dh_4d.permute(0, 3, 1, 2), size=(ht, wt), mode="bilinear", align_corners=False
                ).permute(0, 2, 3, 1).contiguous()
            e_gen = self.gen_proj(self.gen_norm(dh_4d)).reshape(bsz, ht * wt, h_dim)
            g2 = torch.tanh(self.gamma_2)
            delta = delta + g2 * e_gen

        out_toks = q_toks.to(device=delta.device, dtype=delta.dtype) + delta
        out_toks = out_toks.to(device=orig_device, dtype=orig_dtype).reshape(orig_shape)

        # 3. Optional continuous `<FIELD_SUMMARY>` global token
        summary_tok: torch.Tensor | None = None
        if want_summary and self.summary_proj is not None and self.summary_norm is not None:
            stats = global_stats if global_stats is not None else compute_field_global_stats(f_int)
            stats = stats.to(device=fused.device, dtype=fused.dtype)
            if stats.ndim == 1:
                stats = stats.unsqueeze(0)
            if stats.shape[0] == 1 and bsz > 1:
                stats = stats.expand(bsz, -1)
            fused_flat = fused.reshape(bsz, ht * wt, -1)
            g_max = fused_flat.amax(dim=1)
            g_mean = fused_flat.mean(dim=1)
            s_in = torch.cat([stats, g_max, g_mean], dim=-1)
            s_vec = self.summary_proj(self.summary_norm(s_in))  # [B, D]
            summary_tok = (torch.tanh(self.gamma_summary) * s_vec).unsqueeze(1).to(device=orig_device, dtype=orig_dtype)

        return out_toks, summary_tok

    def inject_into_vit_embeds(
        self,
        vit_embeds: torch.Tensor,
        grid_hw: torch.Tensor,
        query_img_index: int,
        field: torch.Tensor,
        delta_h_gen: torch.Tensor | None = None,
        global_stats: torch.Tensor | None = None,
        downsample_ratio: float = 0.5,
        intervention_mode: InterventionMode | str = "aligned",
        shift_yx: tuple[int, int] | None = None,
        shift_frac: tuple[float, float] | None = None,
        rng: random.Random | None = None,
        swap_field: torch.Tensor | None = None,
        swap_delta_h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Inject physical field ONLY into the `query_img_index`-th image slice of flat `vit_embeds`.

        Preserves exact reference image visual embeddings untouched, supporting full autograd.
        """
        num_imgs = int(grid_hw.shape[0])
        if not (0 <= query_img_index < num_imgs):
            raise IndexError(f"query_img_index={query_img_index} out of range for {num_imgs} images")

        r = float(downsample_ratio)
        spans: list[tuple[int, int, int, int]] = []
        offset = 0
        for i in range(num_imgs):
            ht = max(1, int(round(float(grid_hw[i, 0].item()) * r)))
            wt = max(1, int(round(float(grid_hw[i, 1].item()) * r)))
            n_tok = ht * wt
            spans.append((offset, offset + n_tok, ht, wt))
            offset += n_tok

        flat = vit_embeds.reshape(-1, vit_embeds.shape[-1])
        if flat.shape[0] != offset:
            raise ValueError(f"vit_embeds token count {flat.shape[0]} != sum(grid_hw * r^2) = {offset}")

        start, end, ht, wt = spans[query_img_index]
        q_slice = flat[start:end]
        q_injected, summary_tok = self.forward(
            query_visual_tokens=q_slice,
            field=field,
            grid_hw=(ht, wt),
            delta_h_gen=delta_h_gen,
            global_stats=global_stats,
            intervention_mode=intervention_mode,
            shift_yx=shift_yx,
            shift_frac=shift_frac,
            rng=rng,
            swap_field=swap_field,
            swap_delta_h=swap_delta_h,
        )

        # Out-of-place cat preserves clean autograd without in-place version errors
        parts: list[torch.Tensor] = []
        if start > 0:
            parts.append(flat[:start])
        parts.append(q_injected)
        if end < flat.shape[0]:
            parts.append(flat[end:])
        updated = torch.cat(parts, dim=0).reshape(vit_embeds.shape)
        return updated, summary_tok

    def inject_into_sequence_embeds(
        self,
        input_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        grid_hw: torch.Tensor,
        img_ctx_id: int,
        query_img_index: int,
        field: torch.Tensor,
        delta_h_gen: torch.Tensor | None = None,
        global_stats: torch.Tensor | None = None,
        downsample_ratio: float = 0.5,
        intervention_mode: InterventionMode | str = "aligned",
        shift_yx: tuple[int, int] | None = None,
        shift_frac: tuple[float, float] | None = None,
        rng: random.Random | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Inject physical field directly into the Query `<IMG_CONTEXT>` tokens of `[B, N, D]` embeds."""
        if input_embeds.ndim != 3 or input_ids.ndim != 2:
            raise ValueError("Expected input_embeds [B, N, D] and input_ids [B, N]")
        bsz, seq_len, h_dim = input_embeds.shape
        r = float(downsample_ratio)
        offset = 0
        q_start = 0
        q_end = 0
        ht = wt = 1
        for i in range(int(grid_hw.shape[0])):
            hi = max(1, int(round(float(grid_hw[i, 0].item()) * r)))
            wi = max(1, int(round(float(grid_hw[i, 1].item()) * r)))
            n_tok = hi * wi
            if i == query_img_index:
                q_start, q_end, ht, wt = offset, offset + n_tok, hi, wi
            offset += n_tok

        updated_rows: list[torch.Tensor] = []
        summary_rows: list[torch.Tensor] = []
        for b in range(bsz):
            img_pos = (input_ids[b] == int(img_ctx_id)).nonzero(as_tuple=False).squeeze(-1)
            if img_pos.numel() < q_end:
                raise ValueError(
                    f"Batch item {b} has only {img_pos.numel()} <IMG_CONTEXT> tokens, need at least {q_end}"
                )
            q_pos = img_pos[q_start:q_end]
            q_toks = input_embeds[b, q_pos, :]  # [H_t*W_t, D]
            fb = field[b : b + 1] if field.ndim == 4 and field.shape[0] > 1 else field
            dhb = (
                delta_h_gen[b : b + 1]
                if (delta_h_gen is not None and delta_h_gen.ndim == 4 and delta_h_gen.shape[0] > 1)
                else delta_h_gen
            )
            sb = (
                global_stats[b : b + 1]
                if (global_stats is not None and global_stats.ndim == 2 and global_stats.shape[0] > 1)
                else global_stats
            )
            q_inj, s_tok = self.forward(
                query_visual_tokens=q_toks,
                field=fb,
                grid_hw=(ht, wt),
                delta_h_gen=dhb,
                global_stats=sb,
                intervention_mode=intervention_mode,
                shift_yx=shift_yx,
                shift_frac=shift_frac,
                rng=rng,
            )
            row = input_embeds[b].clone()
            row[q_pos] = q_inj
            updated_rows.append(row)
            if s_tok is not None:
                summary_rows.append(s_tok)

        out_embeds = torch.stack(updated_rows, dim=0)
        out_summary = torch.cat(summary_rows, dim=0) if summary_rows else None
        return out_embeds, out_summary


def save_mot_bridge(bridge: MoTBridge, path: str | Path) -> Path:
    """Atomically save `MoTBridge` config + weights to disk."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    payload = {
        "config": bridge.config.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in bridge.state_dict().items()},
    }
    torch.save(payload, tmp)
    os.replace(tmp, p)
    return p


def load_mot_bridge(
    path: str | Path,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> MoTBridge:
    """Load `MoTBridge` from checkpoint saved by `save_mot_bridge`."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or {}
    bridge = MoTBridge(**cfg)
    bridge.load_state_dict(ckpt["state_dict"], strict=True)
    if dtype is not None:
        bridge = bridge.to(device=device, dtype=dtype)
    else:
        bridge = bridge.to(device=device)
    return bridge
