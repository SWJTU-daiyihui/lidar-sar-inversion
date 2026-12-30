"""Quantitative AGB regression, C-band saturation stratification, PICP/MPIW, and calibration metrics."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats
import torch

from agb_inversion.data.schema import AGB_STRATA_MG_HA, Z_SCORE_80_CI

ArrayLike = np.ndarray | torch.Tensor


def _to_numpy_float64(arr: ArrayLike) -> np.ndarray:
    """Convert `torch.Tensor` or `np.ndarray` to a detached `float64` NumPy array."""
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().to(dtype=torch.float64).numpy()
    return np.asarray(arr, dtype=np.float64)


def _extract_valid_vectors(
    arrays: Sequence[ArrayLike],
    valid_mask: ArrayLike | None = None,
) -> list[np.ndarray]:
    """Broadcast arrays to a common shape, filter by `valid_mask > 0.5` and finite checks, and flatten."""
    np_arrays = [_to_numpy_float64(a) for a in arrays]
    common_shape = np.broadcast_shapes(*(a.shape for a in np_arrays))
    broadcasted = [np.broadcast_to(a, common_shape) for a in np_arrays]

    valid = np.ones(common_shape, dtype=bool)
    for a in broadcasted:
        valid &= np.isfinite(a)

    if valid_mask is not None:
        m = _to_numpy_float64(valid_mask)
        m_b = np.broadcast_to(m, common_shape)
        valid &= np.isfinite(m_b) & (m_b > 0.5)

    return [np.asarray(a[valid], dtype=np.float64) for a in broadcasted]


def _safe_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Compute `(spearman_r, pearson_r)` returning `0.0` when degenerate or constant."""
    if x.size < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0, 0.0
    sp_res = stats.spearmanr(x, y)
    pe_res = stats.pearsonr(x, y)
    sp = float(sp_res.statistic) if np.isfinite(sp_res.statistic) else 0.0
    pe = float(pe_res.statistic) if np.isfinite(pe_res.statistic) else 0.0
    return sp, pe


def compute_regression_metrics(
    y_pred: ArrayLike,
    y_true: ArrayLike,
    valid_mask: ArrayLike | None = None,
    min_agb_for_rel_error: float = 10.0,
) -> dict[str, float | int]:
    """Compute pixel-wise AGB regression metrics (`Mg/ha` and relative `%`)."""
    pred, true = _extract_valid_vectors((y_pred, y_true), valid_mask=valid_mask)
    n = int(true.size)
    if n == 0:
        return {
            "rmse_mg_ha": 0.0,
            "mae_mg_ha": 0.0,
            "r2": 0.0,
            "bias_mg_ha": 0.0,
            "nrmse_mean_pct": 0.0,
            "mape_forested_pct": 0.0,
            "num_valid_pixels": 0,
        }

    residual = pred - true
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    mae = float(np.mean(np.abs(residual)))
    bias = float(np.mean(residual))

    ss_res = float(np.sum((true - pred) ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if (n >= 2 and ss_tot > 1e-12) else 0.0

    mean_true = float(np.mean(true))
    nrmse_pct = float(100.0 * rmse / abs(mean_true)) if abs(mean_true) > 1e-8 else 0.0

    forested = true >= float(min_agb_for_rel_error)
    if np.any(forested):
        mape_pct = float(100.0 * np.mean(np.abs(residual[forested]) / true[forested]))
    else:
        mape_pct = 0.0

    return {
        "rmse_mg_ha": rmse,
        "mae_mg_ha": mae,
        "r2": r2,
        "bias_mg_ha": bias,
        "nrmse_mean_pct": nrmse_pct,
        "mape_forested_pct": mape_pct,
        "num_valid_pixels": n,
    }


def compute_stratified_agb_metrics(
    y_pred: ArrayLike,
    y_true: ArrayLike,
    valid_mask: ArrayLike | None = None,
    strata: Sequence[tuple[float, float, str]] = AGB_STRATA_MG_HA,
) -> list[dict[str, Any]]:
    """Compute AGB-stratified error diagnostics across biomass regimes (`0-50` .. `>=250 Mg/ha`)."""
    pred, true = _extract_valid_vectors((y_pred, y_true), valid_mask=valid_mask)
    total_n = int(true.size)

    rows: list[dict[str, Any]] = []
    for low, high, label in strata:
        low_f = float(low)
        high_f = float(high)
        in_bin = (true >= low_f) & (true < high_f)
        count = int(np.sum(in_bin))
        frac = float(count / total_n) if total_n > 0 else 0.0

        if count > 0:
            res = pred[in_bin] - true[in_bin]
            rmse = float(np.sqrt(np.mean(res ** 2)))
            mae = float(np.mean(np.abs(res)))
            bias = float(np.mean(res))
        else:
            rmse = 0.0
            mae = 0.0
            bias = 0.0

        rows.append(
            {
                "stratum": str(label),
                "min_mg_ha": low_f,
                "max_mg_ha": None if math.isinf(high_f) else high_f,
                "pixel_count": count,
                "pixel_fraction": frac,
                "rmse_mg_ha": rmse,
                "mae_mg_ha": mae,
                "bias_mg_ha": bias,
            }
        )
    return rows


def compute_picp_and_mpiw(
    y_true: ArrayLike,
    ci_lower: ArrayLike,
    ci_upper: ArrayLike,
    valid_mask: ArrayLike | None = None,
    nominal_coverage: float = 0.80,
) -> dict[str, float | int]:
    """Compute Prediction Interval Coverage Probability (PICP) and Mean Prediction Interval Width (MPIW)."""
    true, lo, hi = _extract_valid_vectors((y_true, ci_lower, ci_upper), valid_mask=valid_mask)
    n = int(true.size)
    nom = float(nominal_coverage)

    if n == 0:
        return {
            "picp": 0.0,
            "nominal_coverage": nom,
            "coverage_error": nom,
            "signed_coverage_diff": -nom,
            "mpiw_mg_ha": 0.0,
            "relative_mpiw_pct": 0.0,
            "num_valid_pixels": 0,
        }

    covered = (true >= lo) & (true <= hi)
    picp = float(np.mean(covered))
    widths = np.maximum(hi - lo, 0.0)
    mpiw = float(np.mean(widths))
    mean_true = float(np.mean(true))
    rel_mpiw_pct = float(100.0 * mpiw / abs(mean_true)) if abs(mean_true) > 1e-8 else 0.0

    return {
        "picp": picp,
        "nominal_coverage": nom,
        "coverage_error": float(abs(picp - nom)),
        "signed_coverage_diff": float(picp - nom),
        "mpiw_mg_ha": mpiw,
        "relative_mpiw_pct": rel_mpiw_pct,
        "num_valid_pixels": n,
    }


def compute_uncertainty_calibration_curve(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    pred_uncertainty: ArrayLike,
    valid_mask: ArrayLike | None = None,
    num_bins: int = 10,
    is_ci80_width: bool = False,
) -> dict[str, Any]:
    """Compute quantile-binned uncertainty vs. empirical residual calibration curve and ENCE."""
    if num_bins < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}")

    true, pred, unc = _extract_valid_vectors(
        (y_true, y_pred, pred_uncertainty), valid_mask=valid_mask
    )
    n = int(true.size)
    if n == 0:
        return {
            "num_bins": int(num_bins),
            "bins": [],
            "spearman_r": 0.0,
            "pearson_r": 0.0,
            "bin_spearman_r": 0.0,
            "ence": 0.0,
            "num_valid_pixels": 0,
        }

    sigma = np.maximum(unc, 0.0)
    if is_ci80_width:
        sigma = sigma / (2.0 * Z_SCORE_80_CI)

    err = true - pred
    abs_err = np.abs(err)

    spearman_r, pearson_r = _safe_corr(sigma, abs_err)

    # Stable rank-order quantile splitting avoids empty bins even when predicted sigma has ties
    order = np.argsort(sigma, kind="mergesort")
    actual_bins = min(int(num_bins), n)
    index_splits = np.array_split(order, actual_bins)

    bins: list[dict[str, Any]] = []
    ence_weighted_sum = 0.0
    bin_rmvs: list[float] = []
    bin_rmses: list[float] = []

    for b_idx, idx in enumerate(index_splits):
        cnt = int(idx.size)
        if cnt == 0:
            continue
        sig_b = sigma[idx]
        err_b = err[idx]
        abs_b = abs_err[idx]
        true_b = true[idx]
        pred_b = pred[idx]

        mean_sig = float(np.mean(sig_b))
        rmv = float(np.sqrt(np.mean(sig_b ** 2)))
        emp_rmse = float(np.sqrt(np.mean(err_b ** 2)))
        mae_b = float(np.mean(abs_b))

        lo_b = np.maximum(pred_b - Z_SCORE_80_CI * sig_b, 0.0)
        hi_b = pred_b + Z_SCORE_80_CI * sig_b
        cov_b = float(np.mean((true_b >= lo_b) & (true_b <= hi_b)))

        ence_bin = abs(rmv - emp_rmse) / max(rmv, 1e-6)
        ence_weighted_sum += (cnt / n) * ence_bin
        bin_rmvs.append(rmv)
        bin_rmses.append(emp_rmse)

        bins.append(
            {
                "bin_index": b_idx,
                "count": cnt,
                "mean_pred_sigma": mean_sig,
                "rmv_mg_ha": rmv,
                "empirical_rmse_mg_ha": emp_rmse,
                "mean_abs_error_mg_ha": mae_b,
                "empirical_ci80_coverage": cov_b,
            }
        )

    bin_sp, _ = _safe_corr(np.asarray(bin_rmvs), np.asarray(bin_rmses))

    return {
        "num_bins": len(bins),
        "bins": bins,
        "spearman_r": spearman_r,
        "pearson_r": pearson_r,
        "bin_spearman_r": bin_sp,
        "ence": float(ence_weighted_sum),
        "num_valid_pixels": n,
    }


def evaluate_full_predictions(
    outputs_or_dict: Mapping[str, ArrayLike],
    y_true: ArrayLike,
    valid_mask: ArrayLike | None = None,
    *,
    num_calibration_bins: int = 10,
) -> dict[str, Any]:
    """Evaluate complete Gaussian and Non-Crossing Quantile AGB inversion & uncertainty predictions."""
    result: dict[str, Any] = {}

    has_gaussian = "mu" in outputs_or_dict and (
        "sigma" in outputs_or_dict or "log_var" in outputs_or_dict
    )
    has_quantile = all(k in outputs_or_dict for k in ("q10", "q50", "q90"))
    if not has_gaussian and not has_quantile:
        raise KeyError(
            "outputs_or_dict must contain Gaussian ('mu' + 'sigma'/'log_var') and/or Quantile ('q10','q50','q90') keys."
        )

    if has_gaussian:
        mu = _to_numpy_float64(outputs_or_dict["mu"])
        if "sigma" in outputs_or_dict:
            sigma = _to_numpy_float64(outputs_or_dict["sigma"])
        else:
            sigma = np.exp(0.5 * _to_numpy_float64(outputs_or_dict["log_var"]))

        if "gaussian_ci80_lower" in outputs_or_dict and "gaussian_ci80_upper" in outputs_or_dict:
            g_lo = _to_numpy_float64(outputs_or_dict["gaussian_ci80_lower"])
            g_hi = _to_numpy_float64(outputs_or_dict["gaussian_ci80_upper"])
        else:
            g_lo = np.maximum(mu - Z_SCORE_80_CI * sigma, 0.0)
            g_hi = mu + Z_SCORE_80_CI * sigma

        g_reg = compute_regression_metrics(mu, y_true, valid_mask=valid_mask)
        g_ci = compute_picp_and_mpiw(y_true, g_lo, g_hi, valid_mask=valid_mask, nominal_coverage=0.80)
        g_cal = compute_uncertainty_calibration_curve(
            y_true,
            mu,
            sigma,
            valid_mask=valid_mask,
            num_bins=num_calibration_bins,
            is_ci80_width=False,
        )
        g_strata = compute_stratified_agb_metrics(mu, y_true, valid_mask=valid_mask)

        result["num_valid_pixels"] = g_reg["num_valid_pixels"]
        result["gaussian"] = {
            "regression": g_reg,
            "interval_80": g_ci,
            "calibration": g_cal,
            "stratified_agb": g_strata,
        }
        result["stratified_agb"] = g_strata
    else:
        result["gaussian"] = None

    if has_quantile:
        q10 = _to_numpy_float64(outputs_or_dict["q10"])
        q50 = _to_numpy_float64(outputs_or_dict["q50"])
        q90 = _to_numpy_float64(outputs_or_dict["q90"])
        q_width = (
            _to_numpy_float64(outputs_or_dict["quantile_ci80_width"])
            if "quantile_ci80_width" in outputs_or_dict
            else (q90 - q10)
        )

        q_reg = compute_regression_metrics(q50, y_true, valid_mask=valid_mask)
        q_ci = compute_picp_and_mpiw(y_true, q10, q90, valid_mask=valid_mask, nominal_coverage=0.80)
        q_cal = compute_uncertainty_calibration_curve(
            y_true,
            q50,
            q_width,
            valid_mask=valid_mask,
            num_bins=num_calibration_bins,
            is_ci80_width=True,
        )
        q_strata = compute_stratified_agb_metrics(q50, y_true, valid_mask=valid_mask)

        true_v, q10_v, q50_v, q90_v = _extract_valid_vectors(
            (y_true, q10, q50, q90), valid_mask=valid_mask
        )
        if true_v.size > 0:
            tol = 1e-6
            violations = (q10_v < -tol) | (q10_v > q50_v + tol) | (q50_v > q90_v + tol)
            violation_rate = float(np.mean(violations))
            cov_q10 = float(np.mean(true_v <= q10_v))
            cov_q50 = float(np.mean(true_v <= q50_v))
            cov_q90 = float(np.mean(true_v <= q90_v))
        else:
            violation_rate = 0.0
            cov_q10 = 0.0
            cov_q50 = 0.0
            cov_q90 = 0.0

        if "num_valid_pixels" not in result:
            result["num_valid_pixels"] = q_reg["num_valid_pixels"]
            result["stratified_agb"] = q_strata

        result["quantile"] = {
            "regression": q_reg,
            "interval_80": q_ci,
            "calibration": q_cal,
            "stratified_agb": q_strata,
            "non_crossing_violation_rate": violation_rate,
            "q10_empirical_coverage": cov_q10,
            "q50_empirical_coverage": cov_q50,
            "q90_empirical_coverage": cov_q90,
        }
    else:
        result["quantile"] = None

    if "fusion_gate" in outputs_or_dict:
        (gate_v,) = _extract_valid_vectors((outputs_or_dict["fusion_gate"],), valid_mask=valid_mask)
        result["mean_fusion_gate"] = float(np.mean(gate_v)) if gate_v.size > 0 else 0.0
        result["std_fusion_gate"] = float(np.std(gate_v)) if gate_v.size > 0 else 0.0
    else:
        result["mean_fusion_gate"] = None
        result["std_fusion_gate"] = None

    return result
