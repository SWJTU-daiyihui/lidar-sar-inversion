"""Render publication-grade 300 DPI 2x2 quad figure for multi-temporal S1+S2 AGB inversion & uncertainty."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agb_inversion.data.schema import PIXEL_RESOLUTION_M, Z_SCORE_80_CI  # noqa: E402


def _squeeze_2d(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 2:
        raise ValueError(f"Expected 2D array (or (1,H,W)) for {name}, got shape {a.shape}")
    return a


def _compute_fallback_calibration_bins(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pred_sigma: np.ndarray,
    num_bins: int = 10,
) -> tuple[list[dict[str, float]], float, float]:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    sg = np.maximum(np.asarray(pred_sigma, dtype=np.float64).ravel(), 1e-6)
    finite = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(sg)
    yt, yp, sg = yt[finite], yp[finite], sg[finite]
    err = np.abs(yt - yp)

    quantiles = np.linspace(0.0, 1.0, num_bins + 1)
    edges = np.quantile(sg, quantiles)
    edges[0] -= 1e-7
    edges[-1] += 1e-7

    bins: list[dict[str, float]] = []
    ence_terms: list[float] = []
    bin_sigmas: list[float] = []
    bin_rmses: list[float] = []

    for b in range(num_bins):
        if b < num_bins - 1:
            m = (sg >= edges[b]) & (sg < edges[b + 1])
        else:
            m = (sg >= edges[b]) & (sg <= edges[b + 1])
        if not np.any(m):
            continue
        rmv = float(np.sqrt(np.mean(sg[m] ** 2)))
        mean_sig = float(np.mean(sg[m]))
        emp_rmse = float(np.sqrt(np.mean((yt[m] - yp[m]) ** 2)))
        bins.append(
            {
                "bin_index": float(b),
                "count": float(np.sum(m)),
                "mean_pred_sigma": mean_sig,
                "rmv_mg_ha": rmv,
                "empirical_rmse_mg_ha": emp_rmse,
            }
        )
        ence_terms.append(abs(rmv - emp_rmse) / max(rmv, 1e-6))
        bin_sigmas.append(rmv)
        bin_rmses.append(emp_rmse)

    if len(bin_sigmas) >= 3:
        sp_res = stats.spearmanr(bin_sigmas, bin_rmses)
        spearman_r = float(sp_res.statistic) if np.isfinite(sp_res.statistic) else 0.0
    elif len(err) >= 10:
        sp_res = stats.spearmanr(sg, err)
        spearman_r = float(sp_res.statistic) if np.isfinite(sp_res.statistic) else 0.0
    else:
        spearman_r = 0.0
    ence = float(np.mean(ence_terms)) if ence_terms else 0.0
    return bins, spearman_r, ence


def _extract_sweep_xy(records: Sequence[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sorted_recs = sorted(records, key=lambda r: float(r["occlusion_rate"]))
    rates_pct = np.array([100.0 * float(r["occlusion_rate"]) for r in sorted_recs], dtype=np.float64)
    rmses = np.array(
        [float(r.get("gaussian_rmse_mg_ha", r.get("rmse_mg_ha", 0.0))) for r in sorted_recs],
        dtype=np.float64,
    )
    gates = np.array([float(r.get("mean_fusion_gate", np.nan)) for r in sorted_recs], dtype=np.float64)
    return rates_pct, rmses, gates


def render_quad_figure(
    out_path: str | Path,
    *,
    agb_gt: np.ndarray,
    pred_mu: np.ndarray,
    pred_sigma: np.ndarray,
    cloud_sweep: dict[str, Sequence[dict[str, Any]]],
    scatter_y_true: np.ndarray,
    scatter_y_pred: np.ndarray,
    calibration_bins: Sequence[dict[str, Any]] | None = None,
    quantile_calibration_bins: Sequence[dict[str, Any]] | None = None,
    test_metrics: dict[str, Any] | None = None,
    chip_id: str = "heldout_test_chip",
    agb_valid_mask: np.ndarray | None = None,
    scatter_pred_sigma: np.ndarray | None = None,
    pixel_resolution_m: float = PIXEL_RESOLUTION_M,
    dpi: int = 300,
) -> Path:
    """Render 300 DPI 2x2 publication quad figure for multi-temporal S1+S2 AGB inversion."""
    gt_2d = _squeeze_2d(agb_gt, "agb_gt")
    mu_2d = _squeeze_2d(pred_mu, "pred_mu")
    sig_2d = _squeeze_2d(pred_sigma, "pred_sigma")
    if gt_2d.shape != mu_2d.shape or gt_2d.shape != sig_2d.shape:
        raise ValueError(f"Chip map shape mismatch: gt={gt_2d.shape}, mu={mu_2d.shape}, sigma={sig_2d.shape}")

    h_px, w_px = gt_2d.shape
    if agb_valid_mask is not None:
        vmask = _squeeze_2d(agb_valid_mask, "agb_valid_mask") > 0.5
    else:
        vmask = np.isfinite(gt_2d) & (gt_2d >= 0.0)
    if not np.any(vmask):
        vmask = np.ones_like(gt_2d, dtype=bool)

    abs_res_2d = np.abs(mu_2d - gt_2d)
    chip_diff = (mu_2d[vmask] - gt_2d[vmask]).astype(np.float64)
    chip_rmse = float(np.sqrt(np.mean(chip_diff ** 2)))
    chip_mae = float(np.mean(np.abs(chip_diff)))
    gt_var = float(np.var(gt_2d[vmask].astype(np.float64)))
    chip_r2 = float(1.0 - np.mean(chip_diff ** 2) / max(gt_var, 1e-6))
    chip_ci_low = np.maximum(mu_2d[vmask] - Z_SCORE_80_CI * sig_2d[vmask], 0.0)
    chip_ci_high = mu_2d[vmask] + Z_SCORE_80_CI * sig_2d[vmask]
    chip_picp = float(np.mean((gt_2d[vmask] >= chip_ci_low) & (gt_2d[vmask] <= chip_ci_high)))

    ext_w_km = (w_px * float(pixel_resolution_m)) / 1000.0
    ext_h_km = (h_px * float(pixel_resolution_m)) / 1000.0
    extent = [0.0, ext_w_km, 0.0, ext_h_km]

    # Scatter arrays & global metrics
    yt_all = np.asarray(scatter_y_true, dtype=np.float64).ravel()
    yp_all = np.asarray(scatter_y_pred, dtype=np.float64).ravel()
    valid_sc = np.isfinite(yt_all) & np.isfinite(yp_all)
    yt_all, yp_all = yt_all[valid_sc], yp_all[valid_sc]

    tm = dict(test_metrics or {})
    g_reg = tm.get("gaussian", {}).get("regression", tm)
    g_int = tm.get("gaussian", {}).get("interval_80", tm)
    g_cal = tm.get("gaussian", {}).get("calibration", tm)
    q_int = tm.get("quantile", {}).get("interval_80", {})

    n_total_px = int(g_reg.get("num_valid_pixels", tm.get("num_valid_pixels", len(yt_all))))
    test_rmse = float(g_reg.get("rmse_mg_ha", np.sqrt(np.mean((yt_all - yp_all) ** 2)) if len(yt_all) else chip_rmse))
    test_mae = float(g_reg.get("mae_mg_ha", np.mean(np.abs(yt_all - yp_all)) if len(yt_all) else chip_mae))
    yt_var = float(np.var(yt_all)) if len(yt_all) > 1 else 1.0
    test_r2 = float(g_reg.get("r2", 1.0 - np.mean((yt_all - yp_all) ** 2) / max(yt_var, 1e-6) if len(yt_all) else chip_r2))
    gauss_picp = float(g_int.get("picp", tm.get("gaussian_picp", chip_picp)))
    gauss_mpiw = float(
        g_int.get("mpiw_mg_ha", tm.get("gaussian_mpiw_mg_ha", float(np.mean(2.0 * Z_SCORE_80_CI * sig_2d[vmask]))))
    )
    quant_picp = float(q_int.get("picp", tm.get("quantile_picp", gauss_picp)))

    if calibration_bins is None:
        cal_from_tm = g_cal.get("bins")
        if cal_from_tm:
            calibration_bins = cal_from_tm

    if calibration_bins is None:
        sig_for_cal = (
            np.asarray(scatter_pred_sigma, dtype=np.float64).ravel()[valid_sc]
            if scatter_pred_sigma is not None
            else sig_2d[vmask].ravel()
        )
        yt_cal = yt_all if scatter_pred_sigma is not None else gt_2d[vmask].ravel()
        yp_cal = yp_all if scatter_pred_sigma is not None else mu_2d[vmask].ravel()
        cal_bins_list, fb_sp, fb_ence = _compute_fallback_calibration_bins(yt_cal, yp_cal, sig_for_cal)
    else:
        cal_bins_list = [dict(b) for b in calibration_bins]
        fb_sp, fb_ence = 0.0, 0.0

    spearman_r = float(g_cal.get("spearman_r", tm.get("spearman_r", fb_sp)))
    ence_val = float(g_cal.get("ence", tm.get("ence", fb_ence)))
    if ("spearman_r" not in g_cal and "spearman_r" not in tm) and len(cal_bins_list) >= 3:
        bx_tmp = [float(b.get("rmv_mg_ha", b.get("mean_pred_sigma", 0.0))) for b in cal_bins_list]
        by_tmp = [float(b.get("empirical_rmse_mg_ha", 0.0)) for b in cal_bins_list]
        sp_r = stats.spearmanr(bx_tmp, by_tmp).statistic
        spearman_r = float(sp_r) if np.isfinite(sp_r) else 0.0
        ence_val = float(np.mean([abs(x - y) / max(x, 1e-6) for x, y in zip(bx_tmp, by_tmp)]))

    if len(yt_all) > 300_000:
        rng = np.random.default_rng(2026)
        sub_idx = rng.choice(len(yt_all), size=300_000, replace=False)
        yt_plot, yp_plot = yt_all[sub_idx], yp_all[sub_idx]
    else:
        yt_plot, yp_plot = yt_all, yp_all

    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.85,
            "xtick.color": "#1E293B",
            "ytick.color": "#1E293B",
            "axes.labelcolor": "#1E293B",
        }
    )

    fig = plt.figure(figsize=(15.5, 11.8), dpi=dpi, facecolor="white")
    outer = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.0, 0.92],
        width_ratios=[1.0, 1.0],
        hspace=0.28,
        wspace=0.23,
        left=0.048,
        right=0.958,
        top=0.925,
        bottom=0.062,
    )

    short_chip = chip_id if len(chip_id) <= 16 else chip_id[:14] + "…"
    ticks_km = np.round(np.linspace(0.0, ext_w_km, 4), 2)
    if abs(ext_w_km - 2.56) < 0.05:
        ticks_km = np.array([0.0, 0.8, 1.6, 2.4])

    # =========================================================================
    # Panel (a) [Top-Left]: Airborne LiDAR Reference vs. Cross-Modal Fusion AGB
    # =========================================================================
    gs_a = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[0, 0], width_ratios=[1.0, 1.08], wspace=0.12
    )
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1])

    agb_concat = np.concatenate([gt_2d[vmask].ravel(), mu_2d[vmask].ravel()])
    vmax_agb = float(max(np.percentile(agb_concat, 99.2), 50.0))
    vmax_agb = float(np.ceil(vmax_agb / 10.0) * 10.0)

    ax_a1.imshow(gt_2d, cmap="YlGn", vmin=0.0, vmax=vmax_agb, extent=extent, interpolation="nearest")
    ax_a1.set_title("LiDAR Ground-Truth AGB", fontsize=9.6, fontweight="bold", color="#1E293B", pad=6)
    ax_a1.set_xlabel("East (km)", fontsize=9.0)
    ax_a1.set_ylabel("North (km)", fontsize=9.0)
    ax_a1.set_xticks(ticks_km)
    ax_a1.set_yticks(ticks_km)
    ax_a1.tick_params(labelsize=8.3)
    ax_a1.text(
        0.038,
        0.955,
        f"Mean: {float(np.mean(gt_2d[vmask])):.1f} Mg/ha\nP95: {float(np.percentile(gt_2d[vmask], 95)):.0f} Mg/ha",
        transform=ax_a1.transAxes,
        va="top",
        ha="left",
        fontsize=7.8,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "alpha": 0.90, "edgecolor": "#CBD5E1", "lw": 0.7},
    )

    im_a2 = ax_a2.imshow(mu_2d, cmap="YlGn", vmin=0.0, vmax=vmax_agb, extent=extent, interpolation="nearest")
    ax_a2.set_title("S1+S2 Fusion Predicted μ", fontsize=9.6, fontweight="bold", color="#1E293B", pad=6)
    ax_a2.set_xlabel("East (km)", fontsize=9.0)
    ax_a2.set_xticks(ticks_km)
    ax_a2.set_yticks(ticks_km)
    ax_a2.tick_params(labelsize=8.3, labelleft=False)
    ax_a2.text(
        0.038,
        0.955,
        f"RMSE: {chip_rmse:.1f} Mg/ha\nR²: {chip_r2:.3f}",
        transform=ax_a2.transAxes,
        va="top",
        ha="left",
        fontsize=7.8,
        fontweight="semibold",
        color="#065F46",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "alpha": 0.91, "edgecolor": "#A7F3D0", "lw": 0.8},
    )

    div_a = make_axes_locatable(ax_a2)
    cax_a = div_a.append_axes("right", size="5.6%", pad=0.10)
    cb_a = fig.colorbar(im_a2, cax=cax_a)
    cb_a.set_label("AGB (Mg/ha)", fontsize=8.8, color="#1E293B")
    cb_a.ax.tick_params(labelsize=8.0)

    # =========================================================================
    # Panel (b) [Top-Right]: Pixel-Wise Spatial Uncertainty & Error Structure
    # =========================================================================
    gs_b = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[0, 1], width_ratios=[1.0, 1.08], wspace=0.12
    )
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    err_concat = np.concatenate([sig_2d[vmask].ravel(), abs_res_2d[vmask].ravel()])
    vmax_err = float(max(np.percentile(err_concat, 98.5), 15.0))
    vmax_err = float(np.ceil(vmax_err / 5.0) * 5.0)

    ax_b1.imshow(sig_2d, cmap="magma", vmin=0.0, vmax=vmax_err, extent=extent, interpolation="nearest")
    ax_b1.set_title("Predicted Uncertainty σ", fontsize=9.6, fontweight="bold", color="#1E293B", pad=6)
    ax_b1.set_xlabel("East (km)", fontsize=9.0)
    ax_b1.set_ylabel("North (km)", fontsize=9.0)
    ax_b1.set_xticks(ticks_km)
    ax_b1.set_yticks(ticks_km)
    ax_b1.tick_params(labelsize=8.3)
    ax_b1.text(
        0.038,
        0.955,
        f"Mean σ: {float(np.mean(sig_2d[vmask])):.1f} Mg/ha\n80% CI: ±{Z_SCORE_80_CI:.2f}σ",
        transform=ax_b1.transAxes,
        va="top",
        ha="left",
        fontsize=7.8,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "alpha": 0.91, "edgecolor": "#CBD5E1", "lw": 0.7},
    )

    im_b2 = ax_b2.imshow(abs_res_2d, cmap="magma", vmin=0.0, vmax=vmax_err, extent=extent, interpolation="nearest")
    ax_b2.set_title("Absolute Residual |μ − AGB|", fontsize=9.6, fontweight="bold", color="#1E293B", pad=6)
    ax_b2.set_xlabel("East (km)", fontsize=9.0)
    ax_b2.set_xticks(ticks_km)
    ax_b2.set_yticks(ticks_km)
    ax_b2.tick_params(labelsize=8.3, labelleft=False)
    ax_b2.text(
        0.038,
        0.955,
        f"MAE: {chip_mae:.1f} Mg/ha\n80% PICP: {100.0 * chip_picp:.1f}%",
        transform=ax_b2.transAxes,
        va="top",
        ha="left",
        fontsize=7.8,
        fontweight="semibold",
        color="#7C2D12",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "alpha": 0.91, "edgecolor": "#FED7AA", "lw": 0.8},
    )

    div_b = make_axes_locatable(ax_b2)
    cax_b = div_b.append_axes("right", size="5.6%", pad=0.10)
    cb_b = fig.colorbar(im_b2, cax=cax_b)
    cb_b.set_label("σ / |μ − AGB| (Mg/ha)", fontsize=8.8, color="#1E293B")
    cb_b.ax.tick_params(labelsize=8.0)

    # =========================================================================
    # Panel (c) [Bottom-Left]: Controlled Cloud-Occlusion Degradation Curve
    # =========================================================================
    ax_c = fig.add_subplot(outer[1, 0])

    s1_recs = cloud_sweep.get("s1_only", [])
    s2_recs = cloud_sweep.get("s2_only", [])
    fu_recs = cloud_sweep.get("s1_s2_fusion", cloud_sweep.get("fusion", []))

    all_y_vals: list[float] = []
    ax_c.axvspan(75.0, 103.0, color="#F1F5F9", alpha=0.85, zorder=0)

    if s1_recs:
        x_s1, y_s1, _ = _extract_sweep_xy(s1_recs)
        all_y_vals.extend(y_s1.tolist())
        ax_c.plot(
            x_s1,
            y_s1,
            color="#0284C7",
            linestyle="--",
            linewidth=2.1,
            marker="s",
            markersize=5.8,
            label="(A) S1-SAR Only (All-Weather Baseline)",
            zorder=3,
        )
    if s2_recs:
        x_s2, y_s2, _ = _extract_sweep_xy(s2_recs)
        all_y_vals.extend(y_s2.tolist())
        ax_c.plot(
            x_s2,
            y_s2,
            color="#DC2626",
            linestyle="-.",
            linewidth=2.2,
            marker="^",
            markersize=6.4,
            label="(B) S2-Optical Only",
            zorder=4,
        )
    if fu_recs:
        x_fu, y_fu, g_fu = _extract_sweep_xy(fu_recs)
        all_y_vals.extend(y_fu.tolist())
        ax_c.plot(
            x_fu,
            y_fu,
            color="#059669",
            linestyle="-",
            linewidth=2.6,
            marker="o",
            markersize=6.4,
            label="(C) S1+S2 Cross-Modal Fusion (Ours)",
            zorder=5,
        )

    if s2_recs and fu_recs and len(x_s2) == len(x_fu) and np.allclose(x_s2, x_fu):
        ax_c.fill_between(
            x_fu,
            y_fu,
            y_s2,
            where=(y_s2 >= y_fu),
            color="#10B981",
            alpha=0.14,
            interpolate=True,
            label="SAR Cloud-Gap-Filling Gain",
            zorder=2,
        )
        idx_75 = int(np.argmin(np.abs(x_fu - 75.0)))
        idx_100 = int(np.argmin(np.abs(x_fu - 100.0)))
        gain_75 = float(y_s2[idx_75] - y_fu[idx_75])
        gain_100 = float(y_s2[idx_100] - y_fu[idx_100])
        gate_100 = float(g_fu[idx_100]) if np.isfinite(g_fu[idx_100]) else 0.0

        mid_y = 0.5 * float(y_s2[idx_75] + y_fu[idx_75])
        y_min_c = min(all_y_vals) if all_y_vals else 0.0
        y_max_c = max(all_y_vals) if all_y_vals else 100.0
        y_span_c = max(y_max_c - y_min_c, 10.0)

        ax_c.annotate(
            f"SAR Gap-Filling Gain:\n"
            f"−{gain_75:.1f} Mg/ha @ 75% cloud\n"
            f"−{gain_100:.1f} Mg/ha @ 100% blackout\n"
            f"(Optical gate g → {gate_100:.2f})",
            xy=(float(x_fu[idx_75]), mid_y),
            xytext=(33.0, y_min_c + 0.54 * y_span_c),
            fontsize=8.0,
            color="#064E3B",
            fontweight="medium",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ECFDF5", "edgecolor": "#6EE7B7", "alpha": 0.95},
            arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.3, "connectionstyle": "arc3,rad=-0.12"},
            zorder=6,
        )

    if all_y_vals:
        y_lo = min(all_y_vals)
        y_hi = max(all_y_vals)
        span = max(y_hi - y_lo, 8.0)
        ax_c.set_ylim(max(0.0, y_lo - 0.14 * span), y_hi + 0.30 * span)

    ax_c.text(
        88.0,
        ax_c.get_ylim()[0] + 0.03 * (ax_c.get_ylim()[1] - ax_c.get_ylim()[0]),
        "Heavy Cloud /\nBlackout Zone",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#475569",
        style="italic",
    )
    ax_c.set_xlim(-3.0, 103.0)
    ax_c.set_xticks([0, 25, 50, 75, 90, 100])
    ax_c.set_xticklabels(["0%", "25%", "50%", "75%", "90%", "100%"])
    ax_c.set_xlabel("Simulated Additional Optical Cloud Occlusion Rate (%)", fontsize=9.2)
    ax_c.set_ylabel("Held-Out Test RMSE (Mg/ha)", fontsize=9.2)
    ax_c.tick_params(labelsize=8.4)
    ax_c.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.65)
    ax_c.legend(loc="upper left", fontsize=8.1, framealpha=0.94, edgecolor="#CBD5E1")

    # =========================================================================
    # Panel (d) [Bottom-Right]: Held-Out Scatter & 10-Bin Uncertainty Calibration
    # =========================================================================
    gs_d = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1, 1], width_ratios=[1.14, 1.0], wspace=0.35
    )
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    if len(yt_plot) > 0:
        max_sc = float(max(np.percentile(np.concatenate([yt_plot, yp_plot]), 99.6), 260.0))
    else:
        max_sc = 320.0
    max_sc = float(np.ceil(max_sc / 50.0) * 50.0)

    ax_d1.axvspan(150.0, max_sc, color="#FEF3C7", alpha=0.40, zorder=0)
    ax_d1.axvline(150.0, color="#D97706", linestyle=":", linewidth=1.1, zorder=2)

    if len(yt_plot) > 0:
        hb = ax_d1.hexbin(
            yt_plot,
            yp_plot,
            gridsize=42,
            extent=(0.0, max_sc, 0.0, max_sc),
            cmap="YlGnBu",
            bins="log",
            mincnt=1,
            linewidths=0.1,
            zorder=2,
        )
        div_d1 = make_axes_locatable(ax_d1)
        cax_d1 = div_d1.append_axes("right", size="5.2%", pad=0.07)
        cb_hb = fig.colorbar(hb, cax=cax_d1)
        cb_hb.ax.set_title("px", fontsize=7.5, color="#334155", pad=4)
        cb_hb.ax.tick_params(labelsize=7.2)

    ax_d1.plot([0.0, max_sc], [0.0, max_sc], color="#0F172A", linestyle="--", linewidth=1.25, zorder=4)
    ax_d1.set_xlim(0.0, max_sc)
    ax_d1.set_ylim(0.0, max_sc)
    ax_d1.set_aspect("equal", adjustable="box")
    ax_d1.set_title("Fusion μ vs. LiDAR AGB", fontsize=9.5, fontweight="bold", color="#1E293B", pad=6)
    ax_d1.set_xlabel("LiDAR Reference AGB (Mg/ha)", fontsize=8.8)
    ax_d1.set_ylabel("Predicted AGB μ (Mg/ha)", fontsize=8.8)
    ax_d1.tick_params(labelsize=8.0)
    ax_d1.grid(True, linestyle="--", linewidth=0.45, color="#CBD5E1", alpha=0.55)

    ax_d1.text(
        0.038,
        0.962,
        f"N = {n_total_px:,} px\n"
        f"RMSE = {test_rmse:.2f} Mg/ha\n"
        f"MAE = {test_mae:.2f} Mg/ha\n"
        f"R² = {test_r2:.3f}\n"
        f"PICP₈₀ = {100.0 * gauss_picp:.1f}% / {100.0 * quant_picp:.1f}%",
        transform=ax_d1.transAxes,
        va="top",
        ha="left",
        fontsize=7.3,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "alpha": 0.92, "edgecolor": "#CBD5E1", "lw": 0.75},
        zorder=5,
    )
    if max_sc > 165.0:
        ax_d1.text(
            150.0 + 0.5 * (max_sc - 150.0),
            0.04 * max_sc,
            "C-band SAR\nsaturation\n>150 Mg/ha",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#92400E",
            fontweight="medium",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#FFFBEB", "alpha": 0.88, "edgecolor": "#FCD34D", "lw": 0.6},
            zorder=5,
        )

    bx = np.array(
        [float(b.get("rmv_mg_ha", b.get("mean_pred_sigma", 0.0))) for b in cal_bins_list],
        dtype=np.float64,
    )
    by = np.array(
        [float(b.get("empirical_rmse_mg_ha", 0.0)) for b in cal_bins_list],
        dtype=np.float64,
    )
    cal_vals = np.concatenate([bx, by]) if len(bx) > 0 else np.array([0.0, 50.0])
    if quantile_calibration_bins:
        qx = np.array(
            [float(b.get("rmv_mg_ha", b.get("mean_pred_sigma", 0.0))) for b in quantile_calibration_bins],
            dtype=np.float64,
        )
        qy = np.array(
            [float(b.get("empirical_rmse_mg_ha", 0.0)) for b in quantile_calibration_bins],
            dtype=np.float64,
        )
        cal_vals = np.concatenate([cal_vals, qx, qy])
    else:
        qx, qy = np.array([]), np.array([])

    max_cal = float(max(np.max(cal_vals) * 1.16, 20.0))
    max_cal = float(np.ceil(max_cal / 5.0) * 5.0)
    diag = np.linspace(0.0, max_cal, 100)
    ax_d2.fill_between(diag, 0.85 * diag, 1.15 * diag, color="#94A3B8", alpha=0.16, label="±15% Band")
    ax_d2.plot(diag, diag, color="#334155", linestyle="--", linewidth=1.25, label="Ideal (y = x)")

    if len(bx) > 0:
        ax_d2.plot(
            bx,
            by,
            color="#059669",
            linestyle="-",
            linewidth=2.2,
            marker="o",
            markersize=5.5,
            label="Gaussian σ̂",
            zorder=4,
        )
    if len(qx) > 0:
        ax_d2.plot(
            qx,
            qy,
            color="#2563EB",
            linestyle="-.",
            linewidth=1.8,
            marker="D",
            markersize=4.5,
            label="Quantile σ̂_q",
            zorder=3,
        )

    ax_d2.set_xlim(0.0, max_cal)
    ax_d2.set_ylim(0.0, max_cal)
    ax_d2.set_aspect("equal", adjustable="box")
    ax_d2.set_title("10-Bin Uncertainty Calibration", fontsize=9.5, fontweight="bold", color="#1E293B", pad=6)
    ax_d2.set_xlabel("Predicted Uncertainty σ̂ (Mg/ha)", fontsize=8.8)
    ax_d2.set_ylabel("Empirical Bin RMSE (Mg/ha)", fontsize=8.8)
    ax_d2.tick_params(labelsize=8.0)
    ax_d2.grid(True, linestyle="--", linewidth=0.45, color="#CBD5E1", alpha=0.55)

    ax_d2.text(
        0.04,
        0.962,
        f"Spearman r = {spearman_r:.3f}\n"
        f"ENCE = {ence_val:.3f}\n"
        f"MPIW₈₀ = {gauss_mpiw:.1f} Mg/ha",
        transform=ax_d2.transAxes,
        va="top",
        ha="left",
        fontsize=7.4,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "alpha": 0.92, "edgecolor": "#CBD5E1", "lw": 0.75},
        zorder=5,
    )
    ax_d2.legend(loc="lower right", fontsize=7.3, framealpha=0.92, edgecolor="#CBD5E1")

    # Force layout calculation so panel headers (a)-(d) align precisely above finalized subplot boxes
    fig.canvas.draw()
    pos_a1 = ax_a1.get_position()
    pos_b1 = ax_b1.get_position()
    pos_c = ax_c.get_position()
    pos_d1 = ax_d1.get_position()

    y_top_hdr = max(pos_a1.y1, pos_b1.y1) + 0.033
    y_bot_hdr = max(pos_c.y1, pos_d1.y1 + 0.025) + 0.012

    fig.text(
        pos_a1.x0,
        y_top_hdr,
        f"(a) Airborne LiDAR Reference vs. S1+S2 Fusion AGB (Chip {short_chip}, {ext_w_km:.2f}×{ext_h_km:.2f} km)",
        fontsize=10.8,
        fontweight="bold",
        color="#0F172A",
        ha="left",
        va="bottom",
    )
    fig.text(
        pos_b1.x0,
        y_top_hdr,
        "(b) Pixel-Wise Spatial Uncertainty σ & Empirical Residual Structure",
        fontsize=10.8,
        fontweight="bold",
        color="#0F172A",
        ha="left",
        va="bottom",
    )
    fig.text(
        pos_c.x0,
        y_bot_hdr,
        "(c) Controlled Cloud-Occlusion Degradation Curve (0% → 100% Blackout)",
        fontsize=10.8,
        fontweight="bold",
        color="#0F172A",
        ha="left",
        va="bottom",
    )
    fig.text(
        pos_d1.x0,
        y_bot_hdr,
        "(d) Held-Out Test Quantitative Scatter & 10-Bin Uncertainty Calibration",
        fontsize=10.8,
        fontweight="bold",
        color="#0F172A",
        ha="left",
        va="bottom",
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Render 300 DPI 2x2 quad figure from saved showcase .npz and benchmark JSON files."
    )
    ap.add_argument(
        "--showcase-npz",
        type=Path,
        required=True,
        help="Path to showcase_test_chip.npz containing agb_gt, pred_mu, pred_sigma, scatter_y_true, scatter_y_pred.",
    )
    ap.add_argument(
        "--cloud-json",
        type=Path,
        default=ROOT / "benchmarks" / "cloud_degradation_curve.json",
        help="Path to cloud_degradation_curve.json.",
    )
    ap.add_argument(
        "--metrics-json",
        type=Path,
        default=ROOT / "benchmarks" / "ablation_metrics.json",
        help="Path to ablation_metrics.json.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "assets" / "agb_inversion_and_uncertainty_quad.png",
        help="Output 300 DPI PNG path.",
    )
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--stdout-b64", action="store_true", help="Also emit base64 PNG JSON to stdout.")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    npz = np.load(args.showcase_npz, allow_pickle=False)
    chip_id = str(npz["chip_id"].item()) if "chip_id" in npz else args.showcase_npz.stem

    cloud_data = json.loads(args.cloud_json.read_text(encoding="utf-8"))
    cloud_sweep = cloud_data.get("models", cloud_data)

    metrics_data = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    models_dict = metrics_data.get("models", metrics_data)
    fusion_metrics = models_dict.get("s1_s2_fusion", models_dict.get("fusion", {}))
    cal_bins = fusion_metrics.get("gaussian", {}).get("calibration", {}).get("bins")
    q_cal_bins = fusion_metrics.get("quantile", {}).get("calibration", {}).get("bins")

    out = render_quad_figure(
        args.out,
        agb_gt=npz["agb_gt"],
        pred_mu=npz["pred_mu"],
        pred_sigma=npz["pred_sigma"],
        agb_valid_mask=npz["agb_valid_mask"] if "agb_valid_mask" in npz else None,
        cloud_sweep=cloud_sweep,
        scatter_y_true=npz["scatter_y_true"],
        scatter_y_pred=npz["scatter_y_pred"],
        scatter_pred_sigma=npz["scatter_pred_sigma"] if "scatter_pred_sigma" in npz else None,
        calibration_bins=cal_bins,
        quantile_calibration_bins=q_cal_bins,
        test_metrics=fusion_metrics,
        chip_id=chip_id,
        dpi=args.dpi,
    )
    if args.stdout_b64:
        buf = io.BytesIO(out.read_bytes())
        sys.stdout.write(json.dumps({"png_b64": base64.b64encode(buf.getvalue()).decode("ascii")}))
    else:
        print(f"[Rendered] {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
