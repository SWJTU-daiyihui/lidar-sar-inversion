"""Heteroscedastic Gaussian NLL and non-parametric Quantile Pinball uncertainty losses."""

from __future__ import annotations

from typing import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from agb_inversion.data.schema import QUANTILE_LEVELS, UncertaintyLossMode

_VALID_LOSS_MODES: tuple[str, ...] = ("gaussian_nll", "pinball", "joint")


def _promote_loss_dtype(dtype: torch.dtype) -> torch.dtype:
    """Promote low-precision AMP dtypes to float32 while preserving float64 for gradcheck."""
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


def _masked_mean(loss_map: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    """Compute exact masked mean over `valid_mask > 0` without division-by-zero NaNs."""
    if valid_mask is None:
        return loss_map.mean()
    mask_bool = torch.broadcast_to(valid_mask > 0.0, loss_map.shape)
    mask_f = mask_bool.to(dtype=loss_map.dtype)
    denom = mask_f.sum()
    if denom <= 0.0:
        return (loss_map * 0.0).sum()
    return (loss_map * mask_f).sum() / denom


class HeteroscedasticGaussianNLLLoss(nn.Module):
    """Pixel-wise heteroscedastic Gaussian negative log-likelihood loss (up to `0.5 * log(2*pi)`).

    Minimizes `0.5 * (log_var + (target - mu)^2 * exp(-log_var))`, with optional beta-NLL
    variance detachment weighting `(exp(log_var).detach() ** beta)` (Seitzer et al., ICLR 2022).
    """

    def __init__(
        self,
        *,
        beta: float = 0.0,
        min_log_var: float | None = None,
        max_log_var: float | None = None,
    ) -> None:
        super().__init__()
        if beta < 0.0:
            raise ValueError(f"beta must be >= 0.0, got {beta}")
        self.beta = float(beta)
        self.min_log_var = min_log_var
        self.max_log_var = max_log_var

    def forward(
        self,
        mu: torch.Tensor,
        log_var: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        work_dtype = _promote_loss_dtype(mu.dtype)
        mu_f = mu.to(dtype=work_dtype)
        lv_f = log_var.to(dtype=work_dtype)
        target_f = target.to(dtype=work_dtype)

        if self.min_log_var is not None or self.max_log_var is not None:
            lv_f = torch.clamp(lv_f, min=self.min_log_var, max=self.max_log_var)

        sq_err = (target_f - mu_f).pow(2)
        nll = 0.5 * (lv_f + sq_err * torch.exp(-lv_f))
        if self.beta > 0.0:
            nll = nll * torch.exp(lv_f.detach() * self.beta)

        return _masked_mean(nll, valid_mask)


class QuantilePinballLoss(nn.Module):
    """Exact masked mean sum of Koenker-Bassett quantile pinball losses over `(0.10, 0.50, 0.90)`."""

    def __init__(self, quantiles: Sequence[float] = QUANTILE_LEVELS) -> None:
        super().__init__()
        if len(quantiles) != 3:
            raise ValueError(f"Expected 3 quantile levels (q10, q50, q90), got {tuple(quantiles)}")
        for tau in quantiles:
            if not (0.0 < float(tau) < 1.0):
                raise ValueError(f"Quantile level must be in (0, 1), got {tau}")
        self.quantiles: tuple[float, float, float] = (
            float(quantiles[0]),
            float(quantiles[1]),
            float(quantiles[2]),
        )

    def forward(
        self,
        q10: torch.Tensor,
        q50: torch.Tensor,
        q90: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        work_dtype = _promote_loss_dtype(q50.dtype)
        target_f = target.to(dtype=work_dtype)
        preds = (
            q10.to(dtype=work_dtype),
            q50.to(dtype=work_dtype),
            q90.to(dtype=work_dtype),
        )

        total_pinball = torch.zeros_like(preds[1])
        for tau, q_pred in zip(self.quantiles, preds):
            diff = target_f - q_pred
            total_pinball = total_pinball + torch.maximum(tau * diff, (tau - 1.0) * diff)

        return _masked_mean(total_pinball, valid_mask)


class CompositeAGBUncertaintyLoss(nn.Module):
    """Joint or single-family uncertainty objective for dual-head AGB inversion."""

    def __init__(
        self,
        mode: UncertaintyLossMode = "joint",
        *,
        gaussian_weight: float = 1.0,
        pinball_weight: float = 0.25,
        huber_aux_weight: float = 0.0,
        huber_delta: float = 15.0,
        beta: float = 0.0,
    ) -> None:
        super().__init__()
        if mode not in _VALID_LOSS_MODES:
            raise ValueError(f"Unsupported loss mode {mode!r}; expected one of {_VALID_LOSS_MODES}")
        self.mode: UncertaintyLossMode = mode
        self.gaussian_weight = float(gaussian_weight)
        self.pinball_weight = float(pinball_weight)
        self.huber_aux_weight = float(huber_aux_weight)
        self.huber_delta = float(huber_delta)

        self.gaussian_loss = HeteroscedasticGaussianNLLLoss(beta=beta)
        self.pinball_loss = QuantilePinballLoss()

    def forward(
        self,
        outputs: Mapping[str, torch.Tensor],
        target: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        fixed_unit_variance: bool = False,
    ) -> dict[str, torch.Tensor]:
        has_gaussian = "mu" in outputs and "log_var" in outputs
        has_quantile = all(k in outputs for k in ("q10", "q50", "q90"))

        anchor = outputs.get("mu", outputs.get("q50"))
        if anchor is None:
            raise KeyError("Model outputs must contain at least 'mu' or 'q50'.")
        work_dtype = _promote_loss_dtype(anchor.dtype)
        target_f = target.to(dtype=work_dtype)

        if has_gaussian:
            mu_f = outputs["mu"].to(dtype=work_dtype)
            lv_f = outputs["log_var"].to(dtype=work_dtype)
            if fixed_unit_variance:
                nll_val = self.gaussian_loss(mu_f, torch.zeros_like(lv_f), target_f, valid_mask)
            else:
                nll_val = self.gaussian_loss(mu_f, lv_f, target_f, valid_mask)
        elif self.mode in ("gaussian_nll", "joint"):
            raise KeyError(f"Loss mode {self.mode!r} requires 'mu' and 'log_var' in outputs.")
        else:
            nll_val = anchor.new_zeros((), dtype=work_dtype)

        if has_quantile:
            pin_val = self.pinball_loss(
                outputs["q10"], outputs["q50"], outputs["q90"], target_f, valid_mask
            )
        elif self.mode in ("pinball", "joint"):
            raise KeyError(f"Loss mode {self.mode!r} requires 'q10', 'q50', and 'q90' in outputs.")
        else:
            pin_val = anchor.new_zeros((), dtype=work_dtype)

        if self.mode == "gaussian_nll":
            total = self.gaussian_weight * nll_val
            pin_report = pin_val.detach()
            nll_report = nll_val
        elif self.mode == "pinball":
            total = self.pinball_weight * pin_val if self.pinball_weight > 0.0 else pin_val
            nll_report = nll_val.detach()
            pin_report = pin_val
        else:  # "joint"
            total = self.gaussian_weight * nll_val + self.pinball_weight * pin_val
            nll_report = nll_val
            pin_report = pin_val

        pred_primary = outputs["mu"].to(dtype=work_dtype) if "mu" in outputs else outputs["q50"].to(dtype=work_dtype)
        if self.huber_aux_weight > 0.0:
            huber_map = F.huber_loss(
                pred_primary, target_f, reduction="none", delta=self.huber_delta
            )
            total = total + self.huber_aux_weight * _masked_mean(huber_map, valid_mask)

        mse_val = _masked_mean((target_f - pred_primary).pow(2), valid_mask)
        rmse_val = torch.sqrt(mse_val.clamp_min(0.0) + 1e-12).detach()

        return {
            "loss": total,
            "gaussian_nll": nll_report,
            "pinball_loss": pin_report,
            "rmse_monitor": rmse_val,
        }
