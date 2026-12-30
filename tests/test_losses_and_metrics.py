"""Unit tests for probabilistic AGB uncertainty losses and calibration/stratification metrics."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agb_inversion.data.schema import Z_SCORE_80_CI  # noqa: E402
from agb_inversion.uncertainty import (  # noqa: E402
    CompositeAGBUncertaintyLoss,
    HeteroscedasticGaussianNLLLoss,
    QuantilePinballLoss,
    compute_picp_and_mpiw,
    compute_regression_metrics,
    compute_stratified_agb_metrics,
    compute_uncertainty_calibration_curve,
    evaluate_full_predictions,
)


class TestUncertaintyLosses(unittest.TestCase):
    """Numerical, analytical, and autograd gradcheck verification for uncertainty losses."""

    def test_gaussian_nll_gradcheck_float64(self) -> None:
        torch.manual_seed(2026)
        loss_fn = HeteroscedasticGaussianNLLLoss()
        mu = torch.randn(2, 1, 4, 4, dtype=torch.float64, requires_grad=True)
        log_var = torch.randn(2, 1, 4, 4, dtype=torch.float64, requires_grad=True)
        target = torch.randn(2, 1, 4, 4, dtype=torch.float64) + 15.0
        valid_mask = (torch.rand(2, 1, 4, 4) > 0.25).to(dtype=torch.float64)
        valid_mask[0, 0, 0, 0] = 1.0

        self.assertTrue(
            torch.autograd.gradcheck(
                lambda m, lv: loss_fn(m, lv, target, valid_mask),
                (mu, log_var),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )
        )

    def test_gaussian_nll_beta_gradcheck_float64(self) -> None:
        torch.manual_seed(7)
        loss_fn = HeteroscedasticGaussianNLLLoss(beta=0.5)
        mu = torch.randn(2, 1, 3, 3, dtype=torch.float64, requires_grad=True)
        log_var = torch.randn(2, 1, 3, 3, dtype=torch.float64, requires_grad=True)
        target = torch.randn(2, 1, 3, 3, dtype=torch.float64) + 5.0

        # Note: beta-NLL detaches log_var inside the beta weight by design, so gradcheck wrt mu is exact
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda m: loss_fn(m, log_var.detach(), target, None),
                (mu,),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )
        )

    def test_gaussian_nll_stationary_point(self) -> None:
        loss_fn = HeteroscedasticGaussianNLLLoss()
        target = torch.tensor([[[[25.0, 120.0], [80.0, 260.0]]]], dtype=torch.float64)

        # Case 1: At mu == target, dL/d(mu) == 0
        mu_exact = target.clone().detach().requires_grad_(True)
        lv_any = torch.full_like(target, 2.0, requires_grad=True)
        loss1 = loss_fn(mu_exact, lv_any, target)
        loss1.backward()
        self.assertIsNotNone(mu_exact.grad)
        self.assertLess(float(mu_exact.grad.abs().max().item()), 1e-12)

        # Case 2: At exp(log_var) == (target - mu)^2 (for target != mu), dL/d(log_var) == 0
        delta = torch.tensor([[[[4.0, -10.0], [6.5, -15.0]]]], dtype=torch.float64)
        mu_offset = (target + delta).detach().requires_grad_(True)
        lv_opt = torch.log(delta.pow(2)).detach().requires_grad_(True)
        loss2 = loss_fn(mu_offset, lv_opt, target)
        loss2.backward()
        self.assertIsNotNone(lv_opt.grad)
        self.assertLess(float(lv_opt.grad.abs().max().item()), 1e-12)

    def test_quantile_pinball_gradcheck_float64(self) -> None:
        torch.manual_seed(42)
        loss_fn = QuantilePinballLoss()
        target = torch.linspace(10.0, 100.0, 16, dtype=torch.float64).reshape(2, 1, 2, 4)
        # Keep predictions strictly away from target kinks so piecewise-linear pinball is C^inf locally
        q10 = (target - 12.3).clone().detach().requires_grad_(True)
        q50 = (target + 3.7).clone().detach().requires_grad_(True)
        q90 = (target + 18.9).clone().detach().requires_grad_(True)
        valid_mask = torch.ones_like(target)
        valid_mask[1, 0, 1, :] = 0.0

        self.assertTrue(
            torch.autograd.gradcheck(
                lambda a, b, c: loss_fn(a, b, c, target, valid_mask),
                (q10, q50, q90),
                eps=1e-6,
                atol=1e-6,
                rtol=1e-5,
            )
        )

    def test_composite_loss_modes_and_empty_mask_safety(self) -> None:
        outputs = {
            "mu": torch.full((2, 1, 4, 4), 50.0, requires_grad=True),
            "log_var": torch.full((2, 1, 4, 4), 3.0, requires_grad=True),
            "q10": torch.full((2, 1, 4, 4), 35.0, requires_grad=True),
            "q50": torch.full((2, 1, 4, 4), 50.0, requires_grad=True),
            "q90": torch.full((2, 1, 4, 4), 70.0, requires_grad=True),
        }
        target = torch.full((2, 1, 4, 4), 60.0)

        for mode in ("gaussian_nll", "pinball", "joint"):
            criterion = CompositeAGBUncertaintyLoss(
                mode=mode, gaussian_weight=1.0, pinball_weight=0.25, huber_aux_weight=0.05
            )
            res = criterion(outputs, target)
            for k in ("loss", "gaussian_nll", "pinball_loss", "rmse_monitor"):
                self.assertIn(k, res)
                self.assertTrue(torch.isfinite(res[k]).all(), f"Non-finite {k} in mode={mode}")
            self.assertAlmostEqual(float(res["rmse_monitor"].item()), 10.0, places=4)

        # Empty valid_mask == 0 everywhere must produce finite 0.0 loss and 0.0 gradients
        empty_mask = torch.zeros_like(target)
        criterion_joint = CompositeAGBUncertaintyLoss(mode="joint")
        for t in outputs.values():
            if t.grad is not None:
                t.grad.zero_()
        res_empty = criterion_joint(outputs, target, valid_mask=empty_mask)
        self.assertEqual(float(res_empty["loss"].item()), 0.0)
        res_empty["loss"].backward()
        for name, t in outputs.items():
            self.assertIsNotNone(t.grad, f"Missing grad for {name}")
            self.assertTrue(torch.isfinite(t.grad).all(), f"NaN/Inf grad for {name}")
            self.assertEqual(float(t.grad.abs().max().item()), 0.0)


class TestUncertaintyAndRegressionMetrics(unittest.TestCase):
    """Analytical and Monte Carlo verification for regression, PICP/MPIW, calibration, and strata."""

    def test_regression_metrics_exact(self) -> None:
        y_true = np.array([0.0, 20.0, 50.0, 130.0, 999.0], dtype=np.float32)
        y_pred = np.array([4.0, 16.0, 55.0, 125.0, -50.0], dtype=np.float32)
        mask = np.array([1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)

        # Valid errors: [+4, -4, +5, -5] -> sq=[16, 16, 25, 25] -> mean=20.5 -> rmse=sqrt(20.5)
        metrics_np = compute_regression_metrics(y_pred, y_true, valid_mask=mask)
        metrics_pt = compute_regression_metrics(
            torch.from_numpy(y_pred), torch.from_numpy(y_true), valid_mask=torch.from_numpy(mask)
        )

        expected_rmse = float(np.sqrt(20.5))
        self.assertEqual(metrics_np["num_valid_pixels"], 4)
        self.assertAlmostEqual(metrics_np["rmse_mg_ha"], expected_rmse, places=5)
        self.assertAlmostEqual(metrics_np["mae_mg_ha"], 4.5, places=5)
        self.assertAlmostEqual(metrics_np["bias_mg_ha"], 0.0, places=5)
        self.assertGreater(metrics_np["r2"], 0.99)
        self.assertAlmostEqual(metrics_np["rmse_mg_ha"], metrics_pt["rmse_mg_ha"], places=6)

        # Forested pixels >= 10 Mg/ha: [20, 50, 130] with abs rel errors [4/20, 5/50, 5/130]
        expected_mape = 100.0 * float(np.mean([4.0 / 20.0, 5.0 / 50.0, 5.0 / 130.0]))
        self.assertAlmostEqual(metrics_np["mape_forested_pct"], expected_mape, places=4)

    def test_synthetic_gaussian_picp_and_calibration(self) -> None:
        rng = np.random.default_rng(2026)
        n = 40_000
        mu = rng.uniform(80.0, 260.0, size=n)
        sigma = rng.uniform(3.0, 35.0, size=n)
        y_true = np.maximum(mu + sigma * rng.standard_normal(size=n), 0.0)

        ci_lower = np.maximum(mu - Z_SCORE_80_CI * sigma, 0.0)
        ci_upper = mu + Z_SCORE_80_CI * sigma

        ci_stats = compute_picp_and_mpiw(y_true, ci_lower, ci_upper, nominal_coverage=0.80)
        self.assertAlmostEqual(ci_stats["picp"], 0.80, delta=0.015)
        self.assertLess(ci_stats["coverage_error"], 0.015)
        self.assertAlmostEqual(
            ci_stats["mpiw_mg_ha"], float(np.mean(2.0 * Z_SCORE_80_CI * sigma)), delta=0.5
        )

        cal_sigma = compute_uncertainty_calibration_curve(
            y_true, mu, sigma, num_bins=10, is_ci80_width=False
        )
        cal_width = compute_uncertainty_calibration_curve(
            y_true, mu, ci_upper - ci_lower, num_bins=10, is_ci80_width=True
        )
        self.assertEqual(len(cal_sigma["bins"]), 10)
        self.assertGreater(cal_sigma["spearman_r"], 0.50)
        self.assertGreater(cal_sigma["bin_spearman_r"], 0.95)
        self.assertLess(cal_sigma["ence"], 0.06)
        self.assertAlmostEqual(cal_sigma["ence"], cal_width["ence"], delta=0.01)

    def test_stratified_agb_and_full_evaluation_json_clean(self) -> None:
        rng = np.random.default_rng(123)
        y_true = np.concatenate(
            [
                rng.uniform(0.0, 49.0, size=100),
                rng.uniform(50.0, 99.0, size=150),
                rng.uniform(100.0, 149.0, size=120),
                rng.uniform(150.0, 249.0, size=80),
                rng.uniform(250.0, 360.0, size=50),
            ]
        ).reshape(2, 1, 25, 10)
        sigma = 0.1 * y_true + 5.0
        mu = np.clip(y_true + rng.normal(0.0, sigma), 0.0, None)
        q50 = mu.copy()
        q10 = np.clip(q50 - Z_SCORE_80_CI * sigma, 0.0, q50)
        q90 = q50 + Z_SCORE_80_CI * sigma
        gate = np.full_like(mu, 0.65)

        strata = compute_stratified_agb_metrics(mu, y_true)
        self.assertEqual([row["stratum"] for row in strata], ["0-50", "50-100", "100-150", "150-250", ">=250"])
        self.assertEqual([row["pixel_count"] for row in strata], [100, 150, 120, 80, 50])
        self.assertAlmostEqual(sum(row["pixel_fraction"] for row in strata), 1.0, places=6)

        report = evaluate_full_predictions(
            {
                "mu": torch.from_numpy(mu),
                "sigma": torch.from_numpy(sigma),
                "q10": torch.from_numpy(q10),
                "q50": torch.from_numpy(q50),
                "q90": torch.from_numpy(q90),
                "fusion_gate": torch.from_numpy(gate),
            },
            torch.from_numpy(y_true),
        )
        self.assertEqual(report["quantile"]["non_crossing_violation_rate"], 0.0)
        self.assertAlmostEqual(report["mean_fusion_gate"], 0.65, places=5)

        # Must serialize cleanly under strict RFC-8259 JSON (no NaN / Infinity tokens)
        serialized = json.dumps(report, allow_nan=False)
        self.assertIsInstance(serialized, str)


if __name__ == "__main__":
    unittest.main()
