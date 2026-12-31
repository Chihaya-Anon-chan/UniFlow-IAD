"""Lightweight frozen geometric reference rulers (DINOv2-L / C-RADIOv4-H / DINOv3-L / SenseNova-U1.5 native).

Provides:
  1. Cached multi-layer reference bank encoding (preserving reference IDs and 2D normalized patch
     coordinates for optional soft positional prior `d_ij = (1 - cos) + pos_gamma * ||u_i - u_j||^2`).
  2. Multi-layer patch nearest-neighbor anomaly map (AnomalyDINO / PatchCore baseline).
  3. Signed aligned reference residual `r(x, R) = h_q - h_ref_matched` for FIXPOINT
     Executable Intervention Coupling.
  4. `SenseNovaNativeRuler` v2 (and `FrozenGeometricRuler("sensenova_native", ...)`): zero-extra-weight
     native visual ruler reusing SenseNova-U1.5's own `vision_model` + frozen `_und` backbone with:
       - `feature_source="premerge_vit"`: translation-invariant 16px patch features extracted BEFORE
         `NEOVisionEmbeddings`'s absolute 2D-RoPE rotation and BEFORE 2x2 merge (`768²->48×48`, `896²->56×56`).
       - `feature_source="lm_layers"` (default, backward compatible): shallow/mid `_und` transformer
         layers with exact `<img>...</img>` token wrapping, explicit `create_block_causal_mask`, and
         early-stop forward right after `max(layers)`.
       - `feature_source="hybrid_shallow"`: fuses high-density `premerge_vit` (16px) + shallow-mid
         `_und` layers (`(2, 6, 10, 14)`).
       - Optional lightweight 128-dim `NativeMetricProj` projection head.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class GeometricResidual:
    anomaly_map: torch.Tensor    # [B, H_p, W_p] cosine distance score in [0, 2]
    residual: torch.Tensor       # [B, D, H_p, W_p] signed feature residual h_q - h_ref_nn
    matched_ref: torch.Tensor    # [B, D, H_p, W_p] matched normal patch features
    query_feat: torch.Tensor     # [B, D, H_p, W_p] normalized query features


class NativeMetricProj(nn.Module):
    """Lightweight 128-dim metric projection head for native SenseNova visual patch features."""

    def __init__(self, in_dim: int, out_dim: int = 128, hidden_dim: int | None = None) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        h_dim = int(hidden_dim) if hidden_dim is not None else max(self.out_dim * 2, min(512, self.in_dim))
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, h_dim),
            nn.LayerNorm(h_dim),
            nn.GELU(),
            nn.Linear(h_dim, self.out_dim),
        )

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        """Project `[B, D_in, H, W]` -> L2-normalized `[B, out_dim, H, W]`."""
        b, d, h, w = grid.shape
        x = grid.permute(0, 2, 3, 1).reshape(b * h * w, d)
        y = F.normalize(self.net(x.to(dtype=self.net[0].weight.dtype)).float(), dim=-1)
        return y.view(b, h, w, self.out_dim).permute(0, 3, 1, 2).contiguous()

    @classmethod
    def from_checkpoint(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "NativeMetricProj":
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            sd = ckpt["state_dict"]
            in_dim = int(ckpt.get("in_dim", sd["net.0.weight"].shape[1]))
            out_dim = int(ckpt.get("out_dim", sd["net.3.weight"].shape[0]))
            hidden_dim = int(ckpt.get("hidden_dim", sd["net.0.weight"].shape[0]))
        else:
            sd = ckpt
            in_dim = int(sd["net.0.weight"].shape[1])
            out_dim = int(sd["net.3.weight"].shape[0])
            hidden_dim = int(sd["net.0.weight"].shape[0])
        proj = cls(in_dim=in_dim, out_dim=out_dim, hidden_dim=hidden_dim)
        proj.load_state_dict(sd)
        proj.eval().requires_grad_(False)
        return proj


class _EarlyStopCapture(Exception):
    """Internal control-flow signal to halt `_und` transformer forward right after `max(layers)`."""


def _snap_to_multiple(images: torch.Tensor, stride: int) -> torch.Tensor:
    """Resize `[B, C, H, W]` bilinearly to nearest positive multiple of `stride` only when needed."""
    h, w = int(images.shape[-2]), int(images.shape[-1])
    if stride <= 1 or (h % stride == 0 and w % stride == 0):
        return images
    nh = max(stride, int(round(h / stride)) * stride)
    nw = max(stride, int(round(w / stride)) * stride)
    return F.interpolate(images, size=(nh, nw), mode="bilinear", align_corners=False)


def _make_norm_grid_coords(hp: int, wp: int, device: torch.device) -> torch.Tensor:
    """Normalized 2D patch center coordinates `u_i = (y, x) in [0, 1]^2`, shape `[hp * wp, 2]`."""
    ys = torch.linspace(0.0, 1.0, hp, device=device, dtype=torch.float32) if hp > 1 else torch.zeros(1, device=device)
    xs = torch.linspace(0.0, 1.0, wp, device=device, dtype=torch.float32) if wp > 1 else torch.zeros(1, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)


def _create_block_causal_mask_local(index: torch.Tensor) -> torch.Tensor:
    """Exact equivalent of `sensenova_u1.models.neo_unify.modeling_qwen3.create_block_causal_mask`."""
    seq_len = int(index.size(0))
    idx_i = index.unsqueeze(1).expand(seq_len, seq_len)
    idx_j = index.unsqueeze(0).expand(seq_len, seq_len)
    arange = torch.arange(seq_len, device=index.device)
    mask = (idx_j == idx_i) | (arange.unsqueeze(0) <= arange.unsqueeze(1))
    zero = torch.tensor(0.0, device=index.device, dtype=torch.float32)
    neg_inf = torch.tensor(float("-inf"), device=index.device, dtype=torch.float32)
    return torch.where(mask[None, None, :, :], zero, neg_inf)


def _encode_bank_from_grids(
    grids: Sequence[torch.Tensor],
    ref_ids: Sequence[int] | None = None,
) -> list[torch.Tensor]:
    """Flatten `[K, D, Hp, Wp]` per layer into `[K*Hp*Wp, D]` bank tensors with coords & ref_ids metadata."""
    banks: list[torch.Tensor] = []
    for g in grids:
        k, d, hp, wp = g.shape
        flat = g.permute(0, 2, 3, 1).reshape(k * hp * wp, d)
        coords_1 = _make_norm_grid_coords(hp, wp, device=flat.device)  # [Hp*Wp, 2]
        coords_all = coords_1.unsqueeze(0).expand(k, -1, -1).reshape(k * hp * wp, 2).contiguous()
        if ref_ids is not None and len(ref_ids) == k:
            r_ids = torch.tensor(list(ref_ids), device=flat.device, dtype=torch.long)
        else:
            r_ids = torch.arange(k, device=flat.device, dtype=torch.long)
        ref_id_per_patch = r_ids.repeat_interleave(hp * wp)
        # Attach metadata directly onto tensor so `list[torch.Tensor]` API stays 100% backward compatible
        flat._patch_coords = coords_all
        flat._ref_ids = ref_id_per_patch
        flat._grid_hw = (hp, wp)
        banks.append(flat)
    return banks


def _compare_grids_with_bank(
    q_grids: Sequence[torch.Tensor],
    ref_bank: Sequence[torch.Tensor],
    topk: int = 1,
    pos_gamma: float = 0.0,
) -> GeometricResidual:
    """Multi-layer (including multi-scale) patch comparison with optional soft positional prior.

    Computes `d_ij = (1 - cos(q_i, r_j)) + pos_gamma * ||u_i - u_j||^2`.
    When `pos_gamma == 0.0`, reduces identically to global multi-view cosine nearest neighbor.
    """
    b = int(q_grids[0].shape[0])
    target_hp = max(int(g.shape[2]) for g in q_grids)
    target_wp = max(int(g.shape[3]) for g in q_grids)
    score_acc = torch.zeros((b, target_hp, target_wp), device=q_grids[0].device, dtype=torch.float32)

    last_q = last_m = None
    gamma = float(pos_gamma)
    for q_grid, bank in zip(q_grids, ref_bank):
        d, hp, wp = int(q_grid.shape[1]), int(q_grid.shape[2]), int(q_grid.shape[3])
        q_flat = q_grid.permute(0, 2, 3, 1).reshape(b, hp * wp, d)
        sim = torch.matmul(q_flat, bank.T)  # [B, P, M]
        dist = 1.0 - sim  # cosine distance in [0, 2]

        if gamma > 0.0:
            bank_coords = getattr(bank, "_patch_coords", None)
            if bank_coords is not None and bank_coords.shape[0] == bank.shape[0]:
                q_coords = _make_norm_grid_coords(hp, wp, device=dist.device)  # [P, 2]
                b_coords = bank_coords.to(device=dist.device, dtype=torch.float32)  # [M, 2]
                # Squared Euclidean distance ||u_i - u_j||^2 of shape [1, P, M]
                pos_sq = (q_coords[:, None, :] - b_coords[None, :, :]).pow(2).sum(dim=-1).unsqueeze(0)
                dist = dist + gamma * pos_sq

        if topk <= 1:
            min_dist, idx = dist.min(dim=-1)  # [B, P]
            matched = bank[idx]               # [B, P, D]
        else:
            k_eff = min(int(topk), int(bank.shape[0]))
            # Smallest distances == largest negative distances
            neg_vals, idx = (-dist).topk(k=k_eff, dim=-1)
            weights = neg_vals.softmax(dim=-1)
            min_dist = ((-neg_vals) * weights).sum(dim=-1)
            matched = (bank[idx] * weights.unsqueeze(-1)).sum(dim=-2)

        layer_map = min_dist.view(b, hp, wp)
        if (hp, wp) != (target_hp, target_wp):
            layer_map = F.interpolate(
                layer_map[:, None], size=(target_hp, target_wp), mode="bilinear", align_corners=False
            )[:, 0]
        score_acc = score_acc + layer_map
        last_q = q_grid
        last_m = matched.permute(0, 2, 1).reshape(b, d, hp, wp)

    score_map = score_acc / float(len(q_grids))
    assert last_q is not None and last_m is not None
    return GeometricResidual(
        anomaly_map=score_map,
        residual=last_q - last_m,
        matched_ref=last_m,
        query_feat=last_q,
    )


def _unwrap_lm_decoder_layers(lm_model: Any) -> Sequence[nn.Module] | None:
    """Locate `layers` ModuleList on a raw or PEFT-wrapped Qwen3/NEO understanding backbone."""
    if lm_model is None:
        return None
    if hasattr(lm_model, "layers") and isinstance(lm_model.layers, (nn.ModuleList, list, tuple)):
        return lm_model.layers
    if hasattr(lm_model, "get_base_model"):
        base = lm_model.get_base_model()
        if hasattr(base, "layers") and isinstance(base.layers, (nn.ModuleList, list, tuple)):
            return base.layers
    base_model = getattr(lm_model, "base_model", None)
    inner = getattr(base_model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return inner.layers
    return None


class SenseNovaNativeRuler(nn.Module):
    """Zero-extra-weight native visual ruler (v2) reusing SenseNova-U1.5's own vision stem + `_und` layers.

    Supported `feature_source` modes:
      - `"lm_layers"` (default, 100% backward compatible): extracts shallow/mid `_und` layers with
        proper `<img>...</img>` wrapping, explicit `create_block_causal_mask`, and early-stop forward.
      - `"premerge_vit"`: extracts 16px translation-invariant features from
        `vision_model.embeddings.patch_embedding` + `gelu` BEFORE 2D-RoPE rotation and BEFORE 2x2 merge
        (`768² -> 48×48`, `896² -> 56×56`).
      - `"hybrid_shallow"`: combines `premerge_vit` (16px high-density texture/edge grid) with
        shallow/mid `_und` semantic layers (default `(2, 6, 10, 14)`).

    Also supports soft positional prior `pos_gamma >= 0` (`d_ij = 1 - cos + pos_gamma * ||u_i - u_j||^2`)
    and an optional lightweight 128-dim `NativeMetricProj` projection head.
    """

    VALID_SOURCES: tuple[str, ...] = ("lm_layers", "premerge_vit", "hybrid_shallow")

    def __init__(
        self,
        adapter_or_model: Any,
        layers: tuple[int, ...] | None = None,
        use_lm_layers: bool = True,
        include_stem: bool = False,
        feature_source: str = "lm_layers",
        early_stop: bool = True,
        pos_gamma: float = 0.0,
        metric_proj: nn.Module | str | Path | None = None,
        device: str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        src_mode = str(feature_source).lower()
        if src_mode not in self.VALID_SOURCES:
            raise ValueError(f"Unsupported feature_source={feature_source!r}; expected one of {self.VALID_SOURCES}")

        self.kind = "sensenova_native"
        self.feature_source = src_mode
        if layers is None:
            self.layers = (2, 6, 10, 14) if src_mode == "hybrid_shallow" else (6, 14, 22, 30)
        else:
            self.layers = tuple(int(i) for i in layers)
        self.use_lm_layers = bool(use_lm_layers)
        self.include_stem = bool(include_stem)
        self.early_stop = bool(early_stop)
        self.pos_gamma = float(pos_gamma)

        # Unwrap SenseNovaFixpointAdapter -> underlying NEOChatModel while keeping non-owning reference
        is_adapter = hasattr(adapter_or_model, "model") and hasattr(adapter_or_model.model, "vision_model")
        model = adapter_or_model.model if is_adapter else adapter_or_model
        tokenizer = getattr(adapter_or_model, "tokenizer", None)
        if not hasattr(model, "vision_model"):
            raise ValueError("SenseNovaNativeRuler requires a SenseNovaFixpointAdapter or model with `.vision_model`")

        # Store without registering as submodule so callers never duplicate/save 8B weights inside ruler state_dict
        object.__setattr__(self, "_sensenova_model", model)
        object.__setattr__(self, "_sensenova_tokenizer", tokenizer)

        inferred_dev = device or getattr(adapter_or_model, "device", None)
        if inferred_dev is None:
            try:
                inferred_dev = str(next(model.vision_model.parameters()).device)
            except StopIteration:
                inferred_dev = "cpu"
        inferred_dtype = dtype or getattr(adapter_or_model, "dtype", None)
        if inferred_dtype is None:
            try:
                inferred_dtype = next(model.vision_model.parameters()).dtype
            except StopIteration:
                inferred_dtype = torch.float32

        self.device = str(inferred_dev)
        self.dtype = inferred_dtype
        self.raw_patch_size = int(getattr(model, "patch_size", 16))
        downsample_ratio = float(getattr(model, "downsample_ratio", 0.5))
        self.merge_size = max(1, int(round(1.0 / downsample_ratio)))
        # Effective spatial stride: 16px for premerge_vit, 32px for merged lm_layers
        self.token_stride = self.raw_patch_size * self.merge_size
        self.patch_size = self.raw_patch_size if src_mode == "premerge_vit" else self.token_stride

        # Optional 128-dim lightweight metric projection head
        if isinstance(metric_proj, (str, Path)):
            self.metric_proj: nn.Module | None = NativeMetricProj.from_checkpoint(metric_proj, map_location=self.device).to(self.device)
        elif isinstance(metric_proj, nn.Module):
            self.metric_proj = metric_proj.to(self.device)
        else:
            self.metric_proj = None

    @property
    def model(self) -> Any:
        return object.__getattribute__(self, "_sensenova_model")

    @property
    def tokenizer(self) -> Any:
        return object.__getattribute__(self, "_sensenova_tokenizer")

    def _patchify_channel_first(self, images: torch.Tensor, patch_size: int) -> torch.Tensor:
        if hasattr(self.model, "patchify"):
            return self.model.patchify(images, patch_size, channel_first=True)
        b, c, h, w = images.shape
        gh, gw = h // patch_size, w // patch_size
        x = images.reshape(b, c, gh, patch_size, gw, patch_size)
        x = torch.einsum("nchpwq->nhwcpq", x)
        return x.reshape(b, gh * gw, c * patch_size * patch_size)

    def _extract_premerge_vit_grid(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Extract 16px translation-invariant patch features BEFORE 2D-RoPE & BEFORE 2x2 merge.

        Directly invokes `vision_model.embeddings.patch_embedding` (Conv2d(3, 1024, 16, 16)) +
        `vision_model.embeddings.gelu`, matching `NEOVisionEmbeddings.forward` line 187 while
        skipping `_apply_2d_rotary_pos_emb` and `dense_embedding`.
        """
        m = self.model
        emb = getattr(m.vision_model, "embeddings", None)
        if emb is not None and hasattr(emb, "patch_embedding"):
            feat = emb.patch_embedding(x_norm)
            if hasattr(emb, "gelu") and emb.gelu is not None:
                feat = emb.gelu(feat)
            else:
                feat = F.gelu(feat)
            return F.normalize(feat.float(), dim=1)

        # Fallback for lightweight mock vision_model without `.embeddings.patch_embedding`
        b, _, h, w = x_norm.shape
        grid_h, grid_w = h // self.raw_patch_size, w // self.raw_patch_size
        token_h, token_w = h // self.token_stride, w // self.token_stride
        patches = self._patchify_channel_first(x_norm, self.raw_patch_size)
        grid_hw = torch.tensor([[grid_h, grid_w]] * b, device=x_norm.device, dtype=torch.long)
        vis_out = m.vision_model(
            pixel_values=patches.reshape(b * grid_h * grid_w, -1),
            output_hidden_states=False,
            return_dict=True,
            grid_hw=grid_hw,
        )
        stem = (vis_out.last_hidden_state if hasattr(vis_out, "last_hidden_state") else vis_out).view(b, token_h * token_w, -1)
        return F.normalize(stem.float(), dim=-1).transpose(1, 2).reshape(b, -1, token_h, token_w)

    def _wrap_with_img_tokens(
        self,
        stem: torch.Tensor,
        token_h: int,
        token_w: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Wrap visual tokens `[B, n_tok, D]` in `<img>...</img>` and build matching 3D `(t, h, w)` indexes.

        Returns `(seq_embeds [B, L, D], indexes [3, L], img_offset)` where `img_offset` is 1 when
        wrapped with `<img>...</img>` or 0 on minimal mocks without `embed_tokens`.
        """
        m = self.model
        b, n_tok, _ = stem.shape
        device = stem.device
        idx = torch.arange(n_tok, dtype=torch.long, device=device)
        h_img = idx // token_w
        w_img = idx % token_w

        lm = getattr(m, "language_model", None)
        tok = self.tokenizer
        get_emb = getattr(lm, "get_input_embeddings", None)
        embed_layer = get_emb() if callable(get_emb) else getattr(getattr(lm, "model", None), "embed_tokens", None)

        start_id = getattr(m, "img_start_token_id", None)
        end_id = getattr(m, "img_end_token_id", None)
        if tok is not None:
            if start_id is None:
                start_id = tok.convert_tokens_to_ids("<img>")
            if end_id is None:
                end_id = tok.convert_tokens_to_ids("</img>")

        if embed_layer is not None and isinstance(start_id, int) and isinstance(end_id, int) and start_id >= 0 and end_id >= 0:
            s_tok = embed_layer(torch.tensor([[start_id]], device=device, dtype=torch.long)).expand(b, 1, -1).to(dtype=stem.dtype)
            e_tok = embed_layer(torch.tensor([[end_id]], device=device, dtype=torch.long)).expand(b, 1, -1).to(dtype=stem.dtype)
            seq_embeds = torch.cat([s_tok, stem, e_tok], dim=1)  # [B, n_tok + 2, D]
            t_seq = torch.cat([
                torch.zeros(1, dtype=torch.long, device=device),
                torch.ones(n_tok, dtype=torch.long, device=device),
                torch.full((1,), 2, dtype=torch.long, device=device),
            ])
            h_seq = torch.cat([torch.zeros(1, dtype=torch.long, device=device), h_img, torch.zeros(1, dtype=torch.long, device=device)])
            w_seq = torch.cat([torch.zeros(1, dtype=torch.long, device=device), w_img, torch.zeros(1, dtype=torch.long, device=device)])
            return seq_embeds, torch.stack([t_seq, h_seq, w_seq], dim=0), 1

        # Fallback for minimal mocks without embed_tokens / tokenizer
        t_seq = torch.zeros(n_tok, dtype=torch.long, device=device)
        return stem, torch.stack([t_seq, h_img, w_img], dim=0), 0

    def _apply_metric_proj(self, grids: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.metric_proj is None:
            return grids
        out: list[torch.Tensor] = []
        for g in grids:
            if isinstance(self.metric_proj, NativeMetricProj):
                if g.shape[1] == self.metric_proj.in_dim:
                    out.append(self.metric_proj(g))
                else:
                    out.append(g)
            else:
                out.append(self.metric_proj(g))
        return out

    @torch.no_grad()
    def extract_patch_grid(self, images: torch.Tensor) -> list[torch.Tensor]:
        """Extract L2-normalized spatial feature maps `[B, D, Hp, Wp]` from SenseNova-U1.5."""
        m = self.model
        snap_stride = self.raw_patch_size if self.feature_source == "premerge_vit" else self.token_stride
        imgs = _snap_to_multiple(images.float(), snap_stride)
        b, _, h, w = imgs.shape
        x_norm = ((imgs - 0.5) / 0.5).to(device=self.device, dtype=self.dtype)

        grids: list[torch.Tensor] = []

        # Path A: 16px translation-invariant pre-RoPE / pre-merge ViT stem features
        if self.feature_source in ("premerge_vit", "hybrid_shallow"):
            grids.append(self._extract_premerge_vit_grid(x_norm))
            if self.feature_source == "premerge_vit":
                return self._apply_metric_proj(grids)

        # Path B: Merged visual tokens -> `_und` shallow/mid transformer layers with `<img>...</img>` + block-causal mask
        grid_h, grid_w = h // self.raw_patch_size, w // self.raw_patch_size
        token_h, token_w = h // self.token_stride, w // self.token_stride
        n_tok = token_h * token_w

        patches = self._patchify_channel_first(x_norm, self.raw_patch_size)  # [B, gh*gw, 3*p^2]
        grid_hw = torch.tensor([[grid_h, grid_w]] * b, device=x_norm.device, dtype=torch.long)
        vis_out = m.vision_model(
            pixel_values=patches.reshape(b * grid_h * grid_w, -1),
            output_hidden_states=False,
            return_dict=True,
            grid_hw=grid_hw,
        )
        stem = (vis_out.last_hidden_state if hasattr(vis_out, "last_hidden_state") else vis_out).view(b, n_tok, -1)

        def _to_grid(tok_bnd: torch.Tensor) -> torch.Tensor:
            t_norm = F.normalize(tok_bnd.float(), dim=-1)
            return t_norm.transpose(1, 2).reshape(b, -1, token_h, token_w)

        if self.include_stem:
            grids.append(_to_grid(stem))

        lm_parent = getattr(m, "language_model", None)
        lm_model = getattr(lm_parent, "model", None) if lm_parent is not None else None
        lm_layers = _unwrap_lm_decoder_layers(lm_model) if self.use_lm_layers else None

        if lm_model is not None and lm_layers:
            n_layers = len(lm_layers)
            sel_idxs = sorted({min(n_layers - 1, max(0, i)) for i in self.layers})
            max_idx = sel_idxs[-1]
            captured: dict[int, torch.Tensor] = {}
            handles = []

            def _make_hook(layer_idx: int):
                def _hook(_mod, _inp, output):
                    hs = output[0] if isinstance(output, (tuple, list)) else output
                    captured[layer_idx] = hs.detach()
                    if self.early_stop and layer_idx == max_idx:
                        raise _EarlyStopCapture()
                return _hook

            for idx in sel_idxs:
                handles.append(lm_layers[idx].register_forward_hook(_make_hook(idx)))

            seq_embeds, indexes, img_offset = self._wrap_with_img_tokens(stem, token_h, token_w)
            block_mask = _create_block_causal_mask_local(indexes[0]).to(device=seq_embeds.device, dtype=seq_embeds.dtype)
            attn_mask = {"full_attention": block_mask}
            disable_ctx = lm_model.disable_adapter() if hasattr(lm_model, "disable_adapter") else nullcontext()
            try:
                with disable_ctx:
                    lm_model(
                        inputs_embeds=seq_embeds,
                        indexes=indexes,
                        attention_mask=attn_mask,
                        use_cache=False,
                    )
            except _EarlyStopCapture:
                pass
            finally:
                for h_hook in handles:
                    h_hook.remove()

            for idx in sel_idxs:
                if idx in captured:
                    img_hs = captured[idx][:, img_offset : img_offset + n_tok, :]
                    grids.append(_to_grid(img_hs))

        if not grids:
            grids.append(_to_grid(stem))
        return self._apply_metric_proj(grids)

    @torch.no_grad()
    def encode_reference_bank(
        self,
        ref_images: torch.Tensor,
        ref_ids: Sequence[int] | None = None,
    ) -> list[torch.Tensor]:
        """Encode K reference images `[K, 3, H, W]` once into bank tensors `[K*Hp*Wp, D]` per layer."""
        return _encode_bank_from_grids(self.extract_patch_grid(ref_images), ref_ids=ref_ids)

    @torch.no_grad()
    def compare_with_bank(
        self,
        query_images: torch.Tensor,
        ref_bank: list[torch.Tensor],
        topk: int = 1,
        pos_gamma: float | None = None,
    ) -> GeometricResidual:
        """Compare query batch `[B, 3, H, W]` against cached multi-layer reference bank."""
        gamma = self.pos_gamma if pos_gamma is None else float(pos_gamma)
        return _compare_grids_with_bank(self.extract_patch_grid(query_images), ref_bank, topk=topk, pos_gamma=gamma)


class FrozenGeometricRuler(nn.Module):
    """Unified wrapper over DINOv2, DINOv3, NVIDIA C-RADIOv4, or SenseNova-U1.5 native vision."""

    def __init__(
        self,
        kind: str,
        model_path: str | Path | Any = None,
        layers: tuple[int, ...] = (6, 12, 18, 24),
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        adapter: Any | None = None,
        feature_source: str = "lm_layers",
        pos_gamma: float = 0.0,
        metric_proj: nn.Module | str | Path | None = None,
    ) -> None:
        super().__init__()
        self.kind = kind.lower()
        self.layers = layers
        self.device = device
        self.dtype = dtype
        self.pos_gamma = float(pos_gamma)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self._native_ruler: SenseNovaNativeRuler | None = None

        if self.kind == "sensenova_native":
            src = adapter if adapter is not None else model_path
            if src is None:
                raise ValueError("FrozenGeometricRuler('sensenova_native') requires `adapter` (or model) argument")
            native_layers = None if layers == (6, 12, 18, 24) else layers
            self._native_ruler = SenseNovaNativeRuler(
                src,
                layers=native_layers,
                feature_source=feature_source,
                pos_gamma=pos_gamma,
                metric_proj=metric_proj,
                device=device,
                dtype=dtype,
            )
            self.patch_size = self._native_ruler.patch_size
            self.num_register = 0
            self.device = self._native_ruler.device
            self.dtype = self._native_ruler.dtype
            return

        if self.kind in ("dinov2", "dinov3"):
            from transformers import AutoModel
            self.backbone = AutoModel.from_pretrained(str(model_path), local_files_only=True)
            self.patch_size = int(getattr(self.backbone.config, "patch_size", 14))
            self.num_register = int(getattr(self.backbone.config, "num_register_tokens", 0))
        elif self.kind == "radio":
            from transformers import AutoModel
            self.backbone = AutoModel.from_pretrained(
                str(model_path), trust_remote_code=True, local_files_only=True
            )
            self.patch_size = int(getattr(self.backbone.config, "patch_size", 16))
            self.num_register = 0
        else:
            raise ValueError(f"Unsupported geometric ruler kind: {kind}")

        self.backbone.eval().requires_grad_(False)
        self.to(device=device, dtype=dtype)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "radio":
            # C-RADIOv4 HF wrapper expects [0, 1] and normalizes internally
            return x.to(device=self.device, dtype=self.dtype)
        mean = self.mean.to(device=x.device, dtype=x.dtype)
        std = self.std.to(device=x.device, dtype=x.dtype)
        return ((x - mean) / std).to(device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def extract_patch_grid(self, images: torch.Tensor) -> list[torch.Tensor]:
        """Extract list of L2-normalized spatial feature maps `[B, D, Hp, Wp]` per selected layer."""
        if self._native_ruler is not None:
            return self._native_ruler.extract_patch_grid(images)

        imgs = _snap_to_multiple(images, self.patch_size)
        b, _, h, w = imgs.shape
        x = self._normalize(imgs)
        hp, wp = h // self.patch_size, w // self.patch_size
        n_patches = hp * wp

        if self.kind == "radio":
            with torch.autocast(device_type="cuda", enabled=self.device.startswith("cuda"), dtype=self.dtype):
                rm = getattr(self.backbone, "radio_model", None)
                if rm is not None and hasattr(rm, "forward_intermediates"):
                    n_blocks = len(getattr(getattr(rm, "model", None), "blocks", []))
                    if n_blocks >= 8:
                        idxs = sorted({min(n_blocks - 1, max(0, int(round(q * n_blocks)) - 1)) for q in (0.25, 0.5, 0.75, 1.0)})
                        feats = rm.forward_intermediates(
                            x.float(), indices=idxs, return_prefix_tokens=False, norm=True, output_fmt="NCHW", intermediates_only=True
                        )
                        return [F.normalize(f.float(), dim=1) for f in feats]
                # Fallback: single final spatial feature map
                out = self.backbone(x.float())
            spatial = out[1] if isinstance(out, (tuple, list)) else out.last_hidden_state
            feat = F.normalize(spatial[:, -n_patches:, :].float(), dim=-1)
            return [feat.transpose(1, 2).reshape(b, -1, hp, wp)]

        out = self.backbone(pixel_values=x, output_hidden_states=True)
        hs = out.hidden_states
        grids = []
        for idx in self.layers:
            if idx < len(hs):
                tok = hs[idx][:, -n_patches:, :].float()
                tok = F.normalize(tok, dim=-1)
                grids.append(tok.transpose(1, 2).reshape(b, -1, hp, wp))
        return grids

    @torch.no_grad()
    def encode_reference_bank(
        self,
        ref_images: torch.Tensor,
        ref_ids: Sequence[int] | None = None,
    ) -> list[torch.Tensor]:
        """Encode K reference images `[K, 3, H, W]` once into bank tensors `[K*Hp*Wp, D]` per layer."""
        if self._native_ruler is not None:
            return self._native_ruler.encode_reference_bank(ref_images, ref_ids=ref_ids)
        return _encode_bank_from_grids(self.extract_patch_grid(ref_images), ref_ids=ref_ids)

    @torch.no_grad()
    def compare_with_bank(
        self,
        query_images: torch.Tensor,
        ref_bank: list[torch.Tensor],
        topk: int = 1,
        pos_gamma: float | None = None,
    ) -> GeometricResidual:
        """Compare query batch `[B, 3, H, W]` against cached multi-layer reference bank."""
        if self._native_ruler is not None:
            return self._native_ruler.compare_with_bank(query_images, ref_bank, topk=topk, pos_gamma=pos_gamma)
        gamma = self.pos_gamma if pos_gamma is None else float(pos_gamma)
        return _compare_grids_with_bank(self.extract_patch_grid(query_images), ref_bank, topk=topk, pos_gamma=gamma)
