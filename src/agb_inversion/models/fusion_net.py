"""Reliability-gated multi-temporal Sentinel-1 SAR + Sentinel-2 optical AGB & uncertainty network."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from agb_inversion.data.schema import (
    ModalityMode,
    NUM_MONTHS,
    S1_NUM_BANDS,
    S2_NUM_SPECTRAL_BANDS,
    Z_SCORE_80_CI,
)
from agb_inversion.models.temporal_attention import MaskedTemporalAttention

_VALID_MODALITY_MODES: tuple[str, ...] = ("fusion", "s1_only", "s2_only")


def _select_group_count(num_channels: int, max_groups: int = 8) -> int:
    """Pick the largest group count `<= max_groups` that evenly divides `num_channels`."""
    for g in range(min(max_groups, num_channels), 0, -1):
        if num_channels % g == 0:
            return g
    return 1


@dataclass
class CrossModalAGBFusionConfig:
    """Configuration for `CrossModalAGBFusionNet`."""

    base_channels: int = 32
    num_heads: int = 4
    temporal_layers: int = 2
    dropout: float = 0.1
    min_log_var: float = -6.0
    max_log_var: float = 10.0
    s1_bands: int = S1_NUM_BANDS
    s2_bands: int = S2_NUM_SPECTRAL_BANDS
    num_months: int = NUM_MONTHS
    attn_downsample: int = 4
    agb_output_scale: float = 20.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CrossModalAGBFusionConfig:
        """Reconstruct configuration from dictionary, ignoring unknown legacy keys."""
        valid_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_names}
        return cls(**filtered)


class _SpatialResBlock(nn.Module):
    """Residual 2D convolutional block with GroupNorm and GELU for stand-scale context."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        dilation: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.gn1 = nn.GroupNorm(_select_group_count(out_channels), out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.gn2 = nn.GroupNorm(_select_group_count(out_channels), out_channels)
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.gn1(self.conv1(x)))
        out = self.drop(out)
        out = self.gn2(self.conv2(out))
        return self.act(out + residual)


class CrossModalAGBFusionNet(nn.Module):
    """Dual-stream temporal attention + reliability-gated SAR/Optical UNet with dual uncertainty heads.

    Predicts pixel-wise non-negative aboveground biomass (`Mg/ha`) together with:
      1. Parametric heteroscedastic Gaussian parameters (`mu`, `log_var`, `sigma`, 80% CI).
      2. Distribution-free non-crossing quantiles (`0 <= q10 <= q50 <= q90`, 80% CI width).
      3. Interpretable pixel-wise effective optical fusion gate (`fusion_gate` in `[0, 1]`).
    """

    def __init__(
        self,
        config: CrossModalAGBFusionConfig | None = None,
        **overrides: Any,
    ) -> None:
        super().__init__()
        if config is None:
            cfg = CrossModalAGBFusionConfig(**overrides)
        elif overrides:
            merged = config.to_dict()
            merged.update(overrides)
            cfg = CrossModalAGBFusionConfig.from_dict(merged)
        else:
            cfg = config

        if cfg.min_log_var >= cfg.max_log_var:
            raise ValueError(
                f"min_log_var ({cfg.min_log_var}) must be strictly less than max_log_var ({cfg.max_log_var})"
            )

        self.config = cfg
        c0 = int(cfg.base_channels)
        c1 = c0 * 2
        c2 = c0 * 4

        # Dual phenological temporal encoders
        self.s1_temporal = MaskedTemporalAttention(
            in_channels=cfg.s1_bands,
            out_channels=c0,
            aux_channels=0,
            mask_channels=cfg.s1_bands,
            num_heads=cfg.num_heads,
            num_layers=cfg.temporal_layers,
            attn_downsample=cfg.attn_downsample,
            dropout=cfg.dropout,
            max_months=cfg.num_months,
        )
        self.s2_temporal = MaskedTemporalAttention(
            in_channels=cfg.s2_bands,
            out_channels=c0,
            aux_channels=1,  # Clear-sky confidence (1 - CLP)
            mask_channels=1,
            num_heads=cfg.num_heads,
            num_layers=cfg.temporal_layers,
            attn_downsample=cfg.attn_downsample,
            dropout=cfg.dropout,
            max_months=cfg.num_months,
        )

        # Reliability-gated cross-modal fusion: inputs [z_s1, z_s2, r_s1, r_s2, clear_conf]
        self.gate_net = nn.Sequential(
            nn.Conv2d(c0 * 2 + 3, c0, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_select_group_count(c0), c0),
            nn.GELU(),
            nn.Conv2d(c0, c0, kernel_size=1, bias=True),
        )
        self.cross_interaction = nn.Sequential(
            nn.Conv2d(c0 * 3, c0, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_select_group_count(c0), c0),
            nn.GELU(),
            nn.Conv2d(c0, c0, kernel_size=1, bias=True),
        )

        # 3-level multi-scale spatial context UNet (H x W -> H/2 x W/2 -> H/4 x W/4)
        self.enc0 = _SpatialResBlock(c0 + 3, c0, dropout=0.0)
        self.down1 = nn.Sequential(
            nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_select_group_count(c1), c1),
            nn.GELU(),
        )
        self.enc1 = nn.Sequential(
            _SpatialResBlock(c1, c1, dropout=cfg.dropout * 0.5),
            _SpatialResBlock(c1, c1, dropout=cfg.dropout * 0.5),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_select_group_count(c2), c2),
            nn.GELU(),
        )
        self.bottleneck = nn.Sequential(
            _SpatialResBlock(c2, c2, dilation=1, dropout=cfg.dropout),
            _SpatialResBlock(c2, c2, dilation=2, dropout=cfg.dropout),
        )

        self.up1_proj = nn.Conv2d(c2, c1, kernel_size=1, bias=False)
        self.dec1 = _SpatialResBlock(c1 * 2, c1, dropout=0.0)

        self.up0_proj = nn.Conv2d(c1, c0, kernel_size=1, bias=False)
        self.dec0 = _SpatialResBlock(c0 * 2, c0, dropout=0.0)

        # Dual Geodetic Uncertainty Heads conditioned on decoded stand features + observability stats
        head_in_ch = c0 + 3
        self.mean_trunk = nn.Sequential(
            nn.Conv2d(head_in_ch, c0, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_select_group_count(c0), c0),
            nn.GELU(),
        )
        self.mu_out = nn.Conv2d(c0, 1, kernel_size=1, bias=True)
        self.q50_out = nn.Conv2d(c0, 1, kernel_size=1, bias=True)

        # Uncertainty trunk explicitly observes [decoded_features, r_s1, r_s2, clear_conf, mu_norm]
        self.unc_trunk = nn.Sequential(
            nn.Conv2d(head_in_ch + 1, c0, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_select_group_count(c0), c0),
            nn.GELU(),
        )
        self.log_var_out = nn.Conv2d(c0, 1, kernel_size=1, bias=True)
        self.q_spread_out = nn.Conv2d(c0, 2, kernel_size=1, bias=True)  # [raw_frac_low, raw_delta_high]

        self._init_head_biases()

    def _init_head_biases(self) -> None:
        """Initialize prediction heads to physically plausible boreal AGB & uncertainty priors."""
        nn.init.normal_(self.mu_out.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.mu_out.bias, 1.0)  # ~26 Mg/ha initial softplus output

        nn.init.normal_(self.q50_out.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.q50_out.bias, 1.0)

        nn.init.normal_(self.log_var_out.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.log_var_out.bias, 0.8)  # initial sigma ~ 15 Mg/ha

        nn.init.normal_(self.q_spread_out.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.q_spread_out.bias[0] = 0.5   # q10 ~ 0.62 * q50 initially
            self.q_spread_out.bias[1] = -0.3  # q90 ~ q50 + 11 Mg/ha initially

    def forward_batch(
        self,
        batch: Mapping[str, torch.Tensor],
        mode: ModalityMode = "fusion",
    ) -> dict[str, torch.Tensor]:
        """Convenience wrapper accepting a dataset batch dictionary directly."""
        return self.forward(
            s1=batch["s1"],
            s1_valid_mask=batch["s1_valid_mask"],
            s2=batch["s2"],
            s2_clp=batch["s2_clp"],
            s2_valid_mask=batch["s2_valid_mask"],
            mode=mode,
        )

    def forward(
        self,
        s1: torch.Tensor,
        s1_valid_mask: torch.Tensor,
        s2: torch.Tensor,
        s2_clp: torch.Tensor,
        s2_valid_mask: torch.Tensor,
        mode: ModalityMode = "fusion",
    ) -> dict[str, torch.Tensor]:
        """Run multi-temporal cross-modal AGB inversion and uncertainty estimation."""
        if mode not in _VALID_MODALITY_MODES:
            raise ValueError(f"Unsupported modality mode {mode!r}; expected one of {_VALID_MODALITY_MODES}")
        if s1.ndim != 5 or s2.ndim != 5:
            raise ValueError(
                f"Expected 5D inputs s1 (B,T,4,H,W) and s2 (B,T,10,H,W), got {tuple(s1.shape)} and {tuple(s2.shape)}"
            )
        if s1.shape[0] != s2.shape[0] or s1.shape[1] != s2.shape[1] or s1.shape[3:] != s2.shape[3:]:
            raise ValueError(
                f"Batch/time/spatial mismatch between s1 {tuple(s1.shape)} and s2 {tuple(s2.shape)}"
            )

        if mode == "s1_only":
            s2 = torch.nan_to_num(s2, nan=0.0, posinf=0.0, neginf=0.0) * 0.0
            s2_valid_mask = torch.zeros_like(s2_valid_mask)
            s2_clp = torch.ones_like(s2_clp)
        elif mode == "s2_only":
            s1 = torch.nan_to_num(s1, nan=0.0, posinf=0.0, neginf=0.0) * 0.0
            s1_valid_mask = torch.zeros_like(s1_valid_mask)

        s1_mask = (s1_valid_mask > 0.0).to(dtype=s1.dtype)
        if s1_mask.shape[2] == 1 and s1.shape[2] > 1:
            s1_mask = s1_mask.expand(-1, -1, s1.shape[2], -1, -1)
        s2_mask = (s2_valid_mask > 0.0).to(dtype=s2.dtype)
        s2_clp_clean = torch.nan_to_num(s2_clp, nan=1.0, posinf=1.0, neginf=1.0).clamp(0.0, 1.0)

        # Pixel-wise annual SAR observability, optical clear-sky observability, and clear-sky confidence
        r_s1 = s1_mask.mean(dim=(1, 2), keepdim=False).unsqueeze(1)  # (B, 1, H, W)
        r_s2 = s2_mask.mean(dim=(1, 2), keepdim=False).unsqueeze(1)  # (B, 1, H, W)
        clear_conf = ((1.0 - s2_clp_clean) * s2_mask).sum(dim=1) / s2_mask.sum(dim=1).clamp_min(1.0)

        # Dual-stream phenological temporal encoding
        z_s1 = self.s1_temporal(s1, s1_mask)
        z_s2 = self.s2_temporal(s2, s2_mask, aux=1.0 - s2_clp_clean)

        # Reliability-Gated SAR/Optical Cross-Modal Fusion
        has_s1 = (r_s1 > 0.0).to(dtype=z_s1.dtype)
        has_s2 = (r_s2 > 0.0).to(dtype=z_s2.dtype)

        raw_gate = torch.sigmoid(
            self.gate_net(torch.cat([z_s1, z_s2, r_s1, r_s2, clear_conf], dim=1))
        )
        # Bound raw_gate slightly inside (0, 1) before availability masking so single-modality
        # normalization `w / (w_opt + w_sar)` yields exact 1.0/0.0 without float16 underflow.
        g_clamped = raw_gate.clamp(1e-4, 1.0 - 1e-4)
        w_opt_raw = g_clamped * has_s2
        w_sar_raw = (1.0 - g_clamped) * has_s1
        weight_denom = (w_opt_raw + w_sar_raw).clamp_min(1e-8)

        w_opt = w_opt_raw / weight_denom
        w_sar = w_sar_raw / weight_denom
        both_available = has_s1 * has_s2

        interaction = self.cross_interaction(torch.cat([z_s1, z_s2, z_s1 * z_s2], dim=1))
        z_fused = w_sar * z_s1 + w_opt * z_s2 + interaction * both_available
        fusion_gate = w_opt.mean(dim=1, keepdim=True)  # (B, 1, H, W) in [0, 1]

        # 3-level Multi-Scale Spatial Context ResUNet
        obs_stats = torch.cat([r_s1, r_s2, clear_conf], dim=1)
        skip0 = self.enc0(torch.cat([z_fused, obs_stats], dim=1))  # (B, C, H, W)
        skip1 = self.enc1(self.down1(skip0))                        # (B, 2C, H/2, W/2)
        bottleneck = self.bottleneck(self.down2(skip1))             # (B, 4C, H/4, W/4)

        up1 = F.interpolate(
            self.up1_proj(bottleneck),
            size=skip1.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        dec1 = self.dec1(torch.cat([up1, skip1], dim=1))

        up0 = F.interpolate(
            self.up0_proj(dec1),
            size=skip0.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        dec0 = self.dec0(torch.cat([up0, skip0], dim=1))

        # Dual Geodetic Uncertainty Heads (computed in >=float32 to avoid float16 variance overflow)
        head_in = torch.cat([dec0, obs_stats], dim=1)
        mean_feat = self.mean_trunk(head_in)

        out_dtype = torch.float32 if dec0.dtype in (torch.float16, torch.bfloat16) else dec0.dtype
        scale = float(self.config.agb_output_scale)

        raw_mu = self.mu_out(mean_feat).to(dtype=out_dtype)
        mu = scale * F.softplus(raw_mu)

        raw_q50 = self.q50_out(mean_feat).to(dtype=out_dtype)
        q50 = scale * F.softplus(raw_q50)

        mu_norm = (mu / max(scale * 5.0, 1.0)).to(dtype=head_in.dtype)
        unc_feat = self.unc_trunk(torch.cat([head_in, mu_norm], dim=1))

        raw_log_var = self.log_var_out(unc_feat).to(dtype=out_dtype)
        min_lv = float(self.config.min_log_var)
        max_lv = float(self.config.max_log_var)
        log_var = min_lv + (max_lv - min_lv) * torch.sigmoid(raw_log_var)
        sigma = torch.exp(0.5 * log_var)

        gaussian_ci80_lower = torch.clamp_min(mu - Z_SCORE_80_CI * sigma, 0.0)
        gaussian_ci80_upper = mu + Z_SCORE_80_CI * sigma
        gaussian_ci80_width = gaussian_ci80_upper - gaussian_ci80_lower

        q_spread = self.q_spread_out(unc_feat).to(dtype=out_dtype)
        raw_frac_low = q_spread[:, 0:1]
        raw_delta_high = q_spread[:, 1:2]

        # Smooth C^inf non-crossing parameterization guaranteeing 0 <= q10 <= q50 <= q90 everywhere
        q10 = q50 * torch.sigmoid(raw_frac_low)
        q90 = q50 + scale * F.softplus(raw_delta_high)
        quantile_ci80_width = q90 - q10

        return {
            "mu": mu,
            "log_var": log_var,
            "sigma": sigma,
            "gaussian_ci80_lower": gaussian_ci80_lower,
            "gaussian_ci80_upper": gaussian_ci80_upper,
            "gaussian_ci80_width": gaussian_ci80_width,
            "q10": q10,
            "q50": q50,
            "q90": q90,
            "quantile_ci80_width": quantile_ci80_width,
            "fusion_gate": fusion_gate.to(dtype=out_dtype),
        }
