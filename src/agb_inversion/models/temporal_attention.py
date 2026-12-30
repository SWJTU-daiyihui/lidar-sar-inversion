"""Phenological multi-head masked temporal self-attention with NaN-free all-masked guarantees."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from agb_inversion.data.schema import NUM_MONTHS


def safe_masked_softmax(
    scores: torch.Tensor,
    valid_mask: torch.Tensor,
    dim: int = -1,
) -> torch.Tensor:
    """Compute softmax over `dim` with guaranteed zero NaN/Inf in forward and backward when all-masked.

    When every entry along `dim` has `valid_mask == False` (e.g., 100% optical cloud blackout or
    ablation modality zeroing), standard `softmax([-inf, ..., -inf])` yields `NaN` in forward and
    `0 * NaN = NaN` in backward. This function temporarily unmasks index 0 along `dim` inside the
    softmax input for completely empty sequences so `SoftmaxBackward` stays strictly finite, then
    multiplies the resulting probability distribution by `any_valid`.
    """
    mask_bool = valid_mask.to(dtype=torch.bool)
    dim_norm = dim if dim >= 0 else scores.ndim + dim
    if mask_bool.ndim < scores.ndim:
        for _ in range(scores.ndim - mask_bool.ndim):
            mask_bool = mask_bool.unsqueeze(0)
    if mask_bool.shape[dim_norm] != scores.shape[dim_norm]:
        mask_bool = torch.broadcast_to(mask_bool, scores.shape)

    any_valid = mask_bool.any(dim=dim_norm, keepdim=True)
    fallback_first = torch.zeros_like(mask_bool)
    fallback_first.select(dim_norm, 0).fill_(True)
    safe_mask = torch.where(any_valid, mask_bool, fallback_first)

    work_dtype = torch.float32 if scores.dtype in (torch.float16, torch.bfloat16) else scores.dtype
    masked_scores = scores.to(dtype=work_dtype).masked_fill(~safe_mask, float("-inf"))
    probs = torch.softmax(masked_scores, dim=dim_norm)
    probs = probs * any_valid.to(dtype=work_dtype)
    return probs.to(dtype=scores.dtype)


class ChannelLayerNorm2d(nn.Module):
    """Pixel-wise channel LayerNorm across `C` for `(N, C, H, W)` tensors.

    Normalizing across channels per pixel (rather than spatially across `H, W`) keeps clear-sky
    pixel representations invariant to the fraction of cloud-zeroed pixels elsewhere in the chip.
    """

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, self.num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, self.num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        work_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        x_f = x.to(dtype=work_dtype)
        mean = x_f.mean(dim=1, keepdim=True)
        var = (x_f - mean).pow(2).mean(dim=1, keepdim=True)
        x_norm = (x_f - mean) / torch.sqrt(var + self.eps)
        out = x_norm.to(dtype=x.dtype) * self.weight + self.bias
        return out


class PhenologicalPositionalEncoding(nn.Module):
    """Hybrid sinusoidal seasonal harmonics + learnable month positional encoding for `T` months."""

    def __init__(self, embed_dim: int, max_months: int = NUM_MONTHS) -> None:
        super().__init__()
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {embed_dim}")
        self.embed_dim = int(embed_dim)
        self.max_months = int(max_months)

        sinusoidal = self._build_sinusoidal_table(self.max_months, self.embed_dim)
        self.register_buffer("sinusoidal_table", sinusoidal, persistent=False)
        self.learnable_embed = nn.Parameter(torch.zeros(1, self.max_months, self.embed_dim))
        nn.init.trunc_normal_(self.learnable_embed, std=0.02)

    @staticmethod
    def _build_sinusoidal_table(num_steps: int, embed_dim: int) -> torch.Tensor:
        pos = torch.arange(num_steps, dtype=torch.float32).unsqueeze(1)
        pe = torch.zeros(num_steps, embed_dim, dtype=torch.float32)
        half_dim = max(1, embed_dim // 2)
        # Combine annual seasonal harmonics (2*pi*k*t / T) with log-frequency bands
        harmonics = torch.arange(1, half_dim + 1, dtype=torch.float32).unsqueeze(0)
        angles = (2.0 * math.pi / max(float(num_steps), 1.0)) * pos * harmonics
        pe[:, 0::2] = torch.sin(angles[:, : pe[:, 0::2].shape[1]])
        if embed_dim > 1:
            pe[:, 1::2] = torch.cos(angles[:, : pe[:, 1::2].shape[1]])
        return pe.unsqueeze(0)  # (1, T, D)

    def forward(self, seq_len: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Return `(1, seq_len, embed_dim)` phenological positional encoding."""
        if seq_len <= self.max_months:
            sin_part = self.sinusoidal_table[:, :seq_len, :].to(device=device, dtype=dtype)
            learn_part = self.learnable_embed[:, :seq_len, :].to(device=device, dtype=dtype)
            return sin_part + learn_part

        sin_part = self._build_sinusoidal_table(seq_len, self.embed_dim).to(device=device, dtype=dtype)
        learn_interp = F.interpolate(
            self.learnable_embed.permute(0, 2, 1),
            size=seq_len,
            mode="linear",
            align_corners=False,
        ).permute(0, 2, 1)
        return sin_part + learn_interp.to(device=device, dtype=dtype)


class _MaskedTemporalTransformerLayer(nn.Module):
    """Pre-norm Multi-Head Temporal Self-Attention + FFN block safe under 100% masked sequences."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(self.embed_dim)
        self.qkv = nn.Linear(self.embed_dim, 3 * self.embed_dim, bias=True)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.proj_drop = nn.Dropout(dropout)

        hidden_dim = max(self.embed_dim, int(round(self.embed_dim * mlp_ratio)))
        self.norm2 = nn.LayerNorm(self.embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        token_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run masked temporal self-attention on `x` `(N, T, D)` with bool `token_valid` `(N, T)`."""
        n_tokens, seq_len, _ = x.shape
        valid_f = token_valid.unsqueeze(-1).to(dtype=x.dtype)

        h = self.norm1(x)
        qkv = self.qkv(h).reshape(n_tokens, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, N, H, T, d)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (N, H, T, T)
        key_mask = token_valid[:, None, None, :]  # (N, 1, 1, T)
        attn_weights = safe_masked_softmax(scores, key_mask, dim=-1)
        attn_weights_dropped = self.attn_drop(attn_weights)

        context = torch.matmul(attn_weights_dropped, v)  # (N, H, T, d)
        context = context.transpose(1, 2).reshape(n_tokens, seq_len, self.embed_dim)
        x = (x + self.proj_drop(self.proj(context))) * valid_f
        x = (x + self.ffn(self.norm2(x))) * valid_f
        return x, attn_weights


class MaskedTemporalAttention(nn.Module):
    """Multi-temporal sequence encoder with NaN-free masked multi-head self-attention & pooling.

    Combines a full-resolution (`H x W`) per-month spatial stem and masked temporal mean/std
    statistics (preserving crisp 10 m stand boundaries) with multi-layer phenological Multi-Head
    Temporal Self-Attention (`T x T`) at downsampled `H/s x W/s` tokens for sub-15 ms T4 latency.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 32,
        *,
        aux_channels: int = 0,
        mask_channels: int = 1,
        num_heads: int = 4,
        num_layers: int = 2,
        attn_downsample: int = 4,
        dropout: float = 0.1,
        max_months: int = NUM_MONTHS,
    ) -> None:
        super().__init__()
        if out_channels % num_heads != 0:
            raise ValueError(
                f"out_channels ({out_channels}) must be divisible by num_heads ({num_heads})"
            )
        if attn_downsample < 1:
            raise ValueError(f"attn_downsample must be >= 1, got {attn_downsample}")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.stem_channels = max(8, self.out_channels // 2)
        self.aux_channels = int(aux_channels)
        self.mask_channels = int(mask_channels)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.attn_downsample = int(attn_downsample)

        stem_in = self.in_channels + self.mask_channels + self.aux_channels
        self.month_stem = nn.Sequential(
            nn.Conv2d(stem_in, self.stem_channels, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
        )
        self.token_in_proj = nn.Linear(self.stem_channels, self.out_channels, bias=True)

        self.pos_encoding = PhenologicalPositionalEncoding(self.out_channels, max_months=max_months)
        self.layers = nn.ModuleList(
            [
                _MaskedTemporalTransformerLayer(
                    embed_dim=self.out_channels,
                    num_heads=self.num_heads,
                    mlp_ratio=2.0,
                    dropout=dropout,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.pool_norm = nn.LayerNorm(self.out_channels)
        self.pool_scorer = nn.Sequential(
            nn.Linear(self.out_channels, max(4, self.out_channels // 2)),
            nn.GELU(),
            nn.Linear(max(4, self.out_channels // 2), 1),
        )

        # Fuse full-res masked temporal mean, safe temporal std, and upsampled MHSA summary
        fused_in_ch = self.stem_channels * 2 + self.out_channels
        self.out_proj = nn.Sequential(
            nn.Conv2d(fused_in_ch, self.out_channels, kernel_size=3, padding=1, bias=False),
            ChannelLayerNorm2d(self.out_channels),
            nn.GELU(),
        )

    def _normalize_mask(
        self,
        valid_mask: torch.Tensor,
        target_shape: tuple[int, int, int, int, int],
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare `(mask_for_x, mask_for_stem, step_valid_bool)` from flexible mask shapes."""
        bsz, seq_len, c_in, height, width = target_shape
        if valid_mask.ndim == 4:
            mask = valid_mask.unsqueeze(2)
        elif valid_mask.ndim == 5:
            mask = valid_mask
        else:
            raise ValueError(
                f"Expected 4D or 5D valid_mask for input {target_shape}, got {tuple(valid_mask.shape)}"
            )

        if mask.shape[0] != bsz or mask.shape[1] != seq_len or mask.shape[3] != height or mask.shape[4] != width:
            raise ValueError(
                f"Spatial/temporal mismatch between input {target_shape} and mask {tuple(mask.shape)}"
            )

        mask_bool = mask > 0.0
        if mask.shape[2] == 1:
            x_mask_f = mask_bool.to(dtype=dtype)
        elif mask.shape[2] == c_in:
            x_mask_f = mask_bool.to(dtype=dtype)
        else:
            raise ValueError(
                f"valid_mask channel count ({mask.shape[2]}) must be 1 or match in_channels ({c_in})"
            )

        step_valid_bool = mask_bool.any(dim=2, keepdim=True)  # (B, T, 1, H, W)
        if self.mask_channels == 1:
            stem_mask_f = mask_bool.to(dtype=dtype).mean(dim=2, keepdim=True)
        elif mask.shape[2] == self.mask_channels:
            stem_mask_f = mask_bool.to(dtype=dtype)
        elif mask.shape[2] == 1:
            stem_mask_f = mask_bool.to(dtype=dtype).expand(-1, -1, self.mask_channels, -1, -1)
        else:
            raise ValueError(
                f"Cannot adapt mask channels {mask.shape[2]} to configured mask_channels={self.mask_channels}"
            )

        return x_mask_f, stem_mask_f, step_valid_bool

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        aux: torch.Tensor | None = None,
        *,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Encode `(B, T, C_in, H, W)` sequence into `(B, out_channels, H, W)` temporal embedding."""
        if x.ndim != 5:
            raise ValueError(f"Expected 5D tensor (B, T, C, H, W), got shape {tuple(x.shape)}")
        bsz, seq_len, c_in, height, width = x.shape
        if c_in != self.in_channels:
            raise ValueError(f"Expected in_channels={self.in_channels}, got {c_in}")

        x_mask_f, stem_mask_f, step_valid_bool = self._normalize_mask(
            valid_mask, (bsz, seq_len, c_in, height, width), x.dtype
        )
        step_valid_f = step_valid_bool.to(dtype=x.dtype)  # (B, T, 1, H, W)
        any_pixel_valid = step_valid_bool.any(dim=1)  # (B, 1, H, W)
        any_pixel_valid_f = any_pixel_valid.to(dtype=x.dtype)

        x_clean = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) * x_mask_f
        stem_parts = [x_clean, stem_mask_f]
        if self.aux_channels > 0:
            if aux is None:
                aux_clean = x.new_zeros((bsz, seq_len, self.aux_channels, height, width))
            else:
                if aux.shape[:2] != (bsz, seq_len) or aux.shape[2] != self.aux_channels or aux.shape[3:] != (height, width):
                    raise ValueError(
                        f"Expected aux shape {(bsz, seq_len, self.aux_channels, height, width)}, got {tuple(aux.shape)}"
                    )
                aux_clean = torch.nan_to_num(aux, nan=0.0, posinf=0.0, neginf=0.0) * step_valid_f
            stem_parts.append(aux_clean)

        stem_in = torch.cat(stem_parts, dim=2).reshape(
            bsz * seq_len, self.in_channels + self.mask_channels + self.aux_channels, height, width
        )
        h_full = self.month_stem(stem_in).reshape(bsz, seq_len, self.stem_channels, height, width)
        h_full = h_full * step_valid_f

        # Full-resolution masked weighted temporal mean & numerically safe std (no sqrt(0) grad blowup)
        if aux is not None and self.aux_channels == 1:
            quality_w = (0.25 + 0.75 * aux_clean.clamp(0.0, 1.0)) * step_valid_f
        else:
            quality_w = step_valid_f
        w_sum = quality_w.sum(dim=1).clamp_min(1e-6)  # (B, 1, H, W)
        mean_full = (h_full * quality_w).sum(dim=1) / w_sum
        mean_full = mean_full * any_pixel_valid_f

        var_full = ((h_full - mean_full.unsqueeze(1)).pow(2) * quality_w).sum(dim=1) / w_sum
        eps_std = 1e-6
        std_full = (torch.sqrt(var_full.clamp_min(0.0) + eps_std) - math.sqrt(eps_std)) * any_pixel_valid_f

        # Masked spatial downsampling to coarse H_c x W_c tokens for T x T Multi-Head Self-Attention
        s = self.attn_downsample
        if s > 1 and (height > 1 or width > 1):
            kh = min(s, height)
            kw = min(s, width)
            h_bt = h_full.reshape(bsz * seq_len, self.stem_channels, height, width)
            m_bt = step_valid_f.reshape(bsz * seq_len, 1, height, width)
            h_pool = F.avg_pool2d(h_bt, kernel_size=(kh, kw), stride=(kh, kw), ceil_mode=True)
            m_pool = F.avg_pool2d(m_bt, kernel_size=(kh, kw), stride=(kh, kw), ceil_mode=True)
            coarse_valid_bt = m_pool > 0.0
            h_coarse_bt = (h_pool / m_pool.clamp_min(1e-6)) * coarse_valid_bt.to(dtype=x.dtype)
            height_c, width_c = h_coarse_bt.shape[-2], h_coarse_bt.shape[-1]
            h_coarse = h_coarse_bt.reshape(bsz, seq_len, self.stem_channels, height_c, width_c)
            coarse_valid = coarse_valid_bt.reshape(bsz, seq_len, height_c, width_c)
        else:
            height_c, width_c = height, width
            h_coarse = h_full
            coarse_valid = step_valid_bool.squeeze(2)

        # Reshape to (N_tokens, T, C_stem) -> project to out_channels where N_tokens = B * H_c * W_c
        n_tokens = bsz * height_c * width_c
        tokens_stem = h_coarse.permute(0, 3, 4, 1, 2).reshape(n_tokens, seq_len, self.stem_channels)
        token_valid = coarse_valid.permute(0, 2, 3, 1).reshape(n_tokens, seq_len)
        any_token_valid_f = token_valid.any(dim=-1, keepdim=True).to(dtype=x.dtype)

        tokens = self.token_in_proj(tokens_stem)
        pos = self.pos_encoding(seq_len, dtype=x.dtype, device=x.device)
        tokens = (tokens + pos) * token_valid.unsqueeze(-1).to(dtype=x.dtype)

        last_attn = tokens.new_zeros((n_tokens, self.num_heads, seq_len, seq_len))
        for layer in self.layers:
            tokens, last_attn = layer(tokens, token_valid)

        pool_logits = self.pool_scorer(self.pool_norm(tokens)).squeeze(-1)  # (N, T)
        pool_weights = safe_masked_softmax(pool_logits, token_valid, dim=-1)  # (N, T)
        pooled = torch.sum(tokens * pool_weights.unsqueeze(-1), dim=1) * any_token_valid_f  # (N, C)

        attn_map_coarse = pooled.reshape(bsz, height_c, width_c, self.out_channels).permute(0, 3, 1, 2)
        if (height_c, width_c) != (height, width):
            attn_upsampled = F.interpolate(
                attn_map_coarse,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
        else:
            attn_upsampled = attn_map_coarse
        attn_upsampled = attn_upsampled * any_pixel_valid_f

        fused = torch.cat([mean_full, std_full, attn_upsampled], dim=1)
        out = self.out_proj(fused) * any_pixel_valid_f

        if return_attention:
            info = {
                "pool_weights": pool_weights.reshape(bsz, height_c, width_c, seq_len).permute(0, 3, 1, 2),
                "self_attn": last_attn,
                "any_valid": any_pixel_valid,
            }
            return out, info
        return out
