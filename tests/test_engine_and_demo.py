"""Integration tests for training engine, checkpointing, cloud sweeps, CLI, <5s demo, and 300 DPI quad figure."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
import tifffile
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for p in (SRC, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agb_inversion.cli import main as cli_main  # noqa: E402
from agb_inversion.data import (  # noqa: E402
    NUM_MONTHS,
    SyntheticBioMasstersDataset,
    TrainOnlyNormalizer,
    generate_synthetic_biomassters_samples,
)
from agb_inversion.engine import (  # noqa: E402
    TrainConfig,
    evaluate_model,
    load_checkpoint,
    run_cloud_degradation_sweep,
    train_agb_model,
)
from agb_inversion.models import CrossModalAGBFusionConfig, CrossModalAGBFusionNet  # noqa: E402
from render_quad_figure import render_quad_figure  # noqa: E402


class TestEngineCliAndDemo(unittest.TestCase):
    """End-to-end verification of AGB trainer, val-only CI calibration, cloud sweep, CLI, demo, and quad figure."""

    def test_two_epoch_train_checkpoint_roundtrip_and_cloud_sweep(self) -> None:
        samples = generate_synthetic_biomassters_samples(num_chips=6, height=32, width=32, seed=2026)
        train_samples = samples[:4]
        val_samples = samples[4:5]
        test_samples = samples[5:]

        normalizer = TrainOnlyNormalizer().fit_streaming(train_samples)
        train_ds = SyntheticBioMasstersDataset(samples=train_samples, normalizer=normalizer, random_flip=True)
        val_ds = SyntheticBioMasstersDataset(samples=val_samples, normalizer=normalizer)
        test_ds = SyntheticBioMasstersDataset(samples=test_samples, normalizer=normalizer)

        train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

        model = CrossModalAGBFusionNet(
            CrossModalAGBFusionConfig(base_channels=16, num_heads=4, temporal_layers=1)
        )
        cfg = TrainConfig(
            epochs=2,
            batch_size=2,
            lr=2e-3,
            modality_mode="fusion",
            loss_mode="joint",
            use_amp=False,
            warmup_mse_epochs=1,
            seed=2026,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "fusion_test.pt"
            res = train_agb_model(
                model,
                train_loader,
                val_loader=val_loader,
                config=cfg,
                normalizer=normalizer,
                checkpoint_path=ckpt_path,
                device="cpu",
                calibrate_on_val=True,
                verbose=False,
            )

            self.assertTrue(ckpt_path.is_file())
            self.assertEqual(len(res["history"]), 2)
            self.assertIsNotNone(res["calibration_scales"])
            scales = res["calibration_scales"]
            assert scales is not None
            self.assertGreater(scales["gaussian_scale"], 0.0)
            self.assertGreater(scales["quantile_scale"], 0.0)
            self.assertGreaterEqual(scales["val_calibrated_gaussian_picp"], 0.78)
            self.assertGreaterEqual(scales["val_calibrated_quantile_picp"], 0.78)

            loaded_model, loaded_norm, meta = load_checkpoint(ckpt_path, device="cpu")
            self.assertIsNotNone(loaded_norm)
            assert loaded_norm is not None
            self.assertTrue(loaded_norm.is_fitted)
            np.testing.assert_allclose(loaded_norm.s1_mean, normalizer.s1_mean, rtol=1e-6)
            np.testing.assert_allclose(loaded_norm.s2_mean, normalizer.s2_mean, rtol=1e-6)
            self.assertIn("calibration_scales", meta)

            test_metrics = evaluate_model(
                loaded_model,
                test_loader,
                modality_mode="fusion",
                device="cpu",
                calibration_scales=meta["calibration_scales"],
            )
            self.assertIn("raw_picp", test_metrics)
            self.assertIn("calibrated_picp", test_metrics)
            self.assertEqual(test_metrics["quantile"]["non_crossing_violation_rate"], 0.0)
            self.assertEqual(len(test_metrics["stratified_agb"]), 5)

            sweep = run_cloud_degradation_sweep(
                loaded_model,
                test_ds,
                occlusion_rates=(0.0, 0.50, 1.0),
                modality_mode="fusion",
                batch_size=1,
                device="cpu",
                calibration_scales=meta["calibration_scales"],
            )
            self.assertEqual(len(sweep), 3)
            self.assertGreater(sweep[0]["effective_s2_clear_fraction"], sweep[1]["effective_s2_clear_fraction"])
            self.assertAlmostEqual(sweep[2]["effective_s2_clear_fraction"], 0.0, places=6)
            self.assertAlmostEqual(sweep[2]["mean_fusion_gate"], 0.0, places=5)
            for rec in sweep:
                self.assertTrue(np.isfinite(rec["gaussian_rmse_mg_ha"]))
                self.assertTrue(np.isfinite(rec["quantile_rmse_mg_ha"]))

    def test_cli_infer_chip_and_evaluate_on_mock_directory(self) -> None:
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            root = tmp / "mock_bm"
            for sub in ("train_features", "train_agbm", "test_features", "test_agbm"):
                (root / sub).mkdir(parents=True, exist_ok=True)

            rows = ["chip_id,split,missing_s2_months"]
            for i in range(4):
                cid = f"tr_{i:02d}"
                rows.append(f"{cid},train,2")
                tifffile.imwrite(str(root / "train_agbm" / f"{cid}_agbm.tif"), rng.uniform(0, 220, (1, 32, 32)).astype(np.float32), photometric="minisblack")
                for m in range(NUM_MONTHS):
                    tifffile.imwrite(str(root / "train_features" / f"{cid}_S1_{m:02d}.tif"), rng.uniform(-22, -8, (4, 32, 32)).astype(np.float32), photometric="minisblack")
                    if m >= 2:
                        s2_arr = np.zeros((11, 32, 32), dtype=np.uint16)
                        s2_arr[:10] = rng.integers(200, 3200, (10, 32, 32), dtype=np.uint16)
                        s2_arr[10] = rng.integers(0, 25, (32, 32), dtype=np.uint16)
                        tifffile.imwrite(str(root / "train_features" / f"{cid}_S2_{m:02d}.tif"), s2_arr, photometric="minisblack")

            test_cid = "te_00"
            rows.append(f"{test_cid},test,1")
            tifffile.imwrite(str(root / "test_agbm" / f"{test_cid}_agbm.tif"), rng.uniform(0, 240, (1, 32, 32)).astype(np.float32), photometric="minisblack")
            for m in range(NUM_MONTHS):
                tifffile.imwrite(str(root / "test_features" / f"{test_cid}_S1_{m:02d}.tif"), rng.uniform(-22, -8, (4, 32, 32)).astype(np.float32), photometric="minisblack")
                s2_arr = np.zeros((11, 32, 32), dtype=np.uint16)
                s2_arr[:10] = rng.integers(200, 3200, (10, 32, 32), dtype=np.uint16)
                s2_arr[10] = 10
                tifffile.imwrite(str(root / "test_features" / f"{test_cid}_S2_{m:02d}.tif"), s2_arr, photometric="minisblack")

            (root / "selection.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

            # Save a quick checkpoint to test CLI evaluate and infer-chip
            synth = generate_synthetic_biomassters_samples(num_chips=2, height=32, width=32, seed=7)
            norm = TrainOnlyNormalizer().fit_streaming(synth)
            model = CrossModalAGBFusionNet(CrossModalAGBFusionConfig(base_channels=8, num_heads=2, temporal_layers=1))
            ckpt_path = tmp / "tiny.pt"
            from agb_inversion.engine import save_checkpoint

            save_checkpoint(ckpt_path, model, normalizer=norm, epoch=1)

            eval_json = tmp / "eval_out.json"
            with contextlib.redirect_stdout(io.StringIO()):
                cli_main(
                    [
                        "evaluate",
                        "--checkpoint",
                        str(ckpt_path),
                        "--data-root",
                        str(root),
                        "--split",
                        "test",
                        "--val-count",
                        "1",
                        "--device",
                        "cpu",
                        "--out-json",
                        str(eval_json),
                    ]
                )
            self.assertTrue(eval_json.is_file())
            parsed_eval = json.loads(eval_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed_eval["num_chips"], 1)

            infer_dir = tmp / "infer_out"
            with contextlib.redirect_stdout(io.StringIO()):
                cli_main(
                    [
                        "infer-chip",
                        "--checkpoint",
                        str(ckpt_path),
                        "--data-root",
                        str(root),
                        "--chip-id",
                        test_cid,
                        "--out-dir",
                        str(infer_dir),
                        "--format",
                        "both",
                        "--device",
                        "cpu",
                    ]
                )
            self.assertTrue((infer_dir / f"{test_cid}_mu.tif").is_file())
            self.assertTrue((infer_dir / f"{test_cid}_sigma.tif").is_file())
            self.assertTrue((infer_dir / f"{test_cid}_predictions.npz").is_file())
            self.assertTrue((infer_dir / f"{test_cid}_summary.json").is_file())

    def test_demo_script_executes_under_5_seconds(self) -> None:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(ROOT / "demo.py"), "--device", "cpu"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        wall_elapsed = time.perf_counter() - t0
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "OK")
        self.assertLess(float(payload["elapsed_sec"]), 5.0)
        self.assertLess(wall_elapsed, 8.0)  # including Python interpreter cold start on Windows
        sweep = payload["cloud_occlusion_sweep"]
        self.assertEqual(len(sweep), 3)
        self.assertAlmostEqual(float(sweep[-1]["mean_fusion_gate"]), 0.0, places=5)

    def test_render_quad_figure_smoke(self) -> None:
        rng = np.random.default_rng(2026)
        agb_gt = rng.uniform(0.0, 290.0, (64, 64)).astype(np.float32)
        pred_sigma = (10.0 + 0.12 * agb_gt).astype(np.float32)
        pred_mu = np.clip(agb_gt + rng.normal(0.0, 1.0, (64, 64)) * pred_sigma, 0.0, None).astype(np.float32)

        rates = [0.0, 0.25, 0.50, 0.75, 0.90, 1.0]
        sweep = {
            "s1_only": [{"occlusion_rate": r, "gaussian_rmse_mg_ha": 40.0, "mean_fusion_gate": 0.0} for r in rates],
            "s2_only": [
                {"occlusion_rate": r, "gaussian_rmse_mg_ha": 32.0 + 48.0 * (r ** 2), "mean_fusion_gate": 1.0 - r}
                for r in rates
            ],
            "s1_s2_fusion": [
                {"occlusion_rate": r, "gaussian_rmse_mg_ha": 28.5 + 11.5 * (r ** 2), "mean_fusion_gate": 0.65 * (1.0 - r)}
                for r in rates
            ],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            out_png = Path(tmpdir) / "quad_smoke.png"
            rendered = render_quad_figure(
                out_png,
                agb_gt=agb_gt,
                pred_mu=pred_mu,
                pred_sigma=pred_sigma,
                cloud_sweep=sweep,
                scatter_y_true=agb_gt.ravel(),
                scatter_y_pred=pred_mu.ravel(),
                scatter_pred_sigma=pred_sigma.ravel(),
                chip_id="smoke_chip",
                dpi=150,
            )
            self.assertTrue(rendered.is_file())
            self.assertGreater(rendered.stat().st_size, 50_000)

    def test_colab_ablation_driver_end_to_end_on_mock_data(self) -> None:
        from train_and_ablate_colab import main as colab_main

        rng = np.random.default_rng(99)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            root = tmp / "bm_mini"
            out_dir = tmp / "colab_out"
            for sub in ("train_features", "train_agbm", "test_features", "test_agbm"):
                (root / sub).mkdir(parents=True, exist_ok=True)

            rows = ["chip_id,split,missing_s2_months"]
            for i in range(4):
                cid = f"tr_{i:02d}"
                rows.append(f"{cid},train,{i % 2}")
                tifffile.imwrite(
                    str(root / "train_agbm" / f"{cid}_agbm.tif"),
                    rng.uniform(0, 260, (1, 32, 32)).astype(np.float32),
                    photometric="minisblack",
                )
                for m in range(NUM_MONTHS):
                    tifffile.imwrite(
                        str(root / "train_features" / f"{cid}_S1_{m:02d}.tif"),
                        rng.uniform(-22, -8, (4, 32, 32)).astype(np.float32),
                        photometric="minisblack",
                    )
                    if m >= (i % 2):
                        s2_arr = np.zeros((11, 32, 32), dtype=np.uint16)
                        s2_arr[:10] = rng.integers(200, 3200, (10, 32, 32), dtype=np.uint16)
                        s2_arr[10] = 10
                        tifffile.imwrite(
                            str(root / "train_features" / f"{cid}_S2_{m:02d}.tif"),
                            s2_arr,
                            photometric="minisblack",
                        )

            for i in range(2):
                cid = f"te_{i:02d}"
                rows.append(f"{cid},test,1")
                tifffile.imwrite(
                    str(root / "test_agbm" / f"{cid}_agbm.tif"),
                    rng.uniform(0, 280, (1, 32, 32)).astype(np.float32),
                    photometric="minisblack",
                )
                for m in range(NUM_MONTHS):
                    tifffile.imwrite(
                        str(root / "test_features" / f"{cid}_S1_{m:02d}.tif"),
                        rng.uniform(-22, -8, (4, 32, 32)).astype(np.float32),
                        photometric="minisblack",
                    )
                    s2_arr = np.zeros((11, 32, 32), dtype=np.uint16)
                    s2_arr[:10] = rng.integers(200, 3200, (10, 32, 32), dtype=np.uint16)
                    s2_arr[10] = 15
                    tifffile.imwrite(
                        str(root / "test_features" / f"{cid}_S2_{m:02d}.tif"),
                        s2_arr,
                        photometric="minisblack",
                    )

            (root / "selection.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

            with contextlib.redirect_stdout(io.StringIO()):
                colab_main(
                    [
                        "--data-root",
                        str(root),
                        "--out-dir",
                        str(out_dir),
                        "--epochs",
                        "2",
                        "--batch-size",
                        "2",
                        "--crop-size",
                        "16",
                        "--crops-per-chip",
                        "1",
                        "--base-channels",
                        "8",
                        "--num-heads",
                        "2",
                        "--temporal-layers",
                        "1",
                        "--val-count",
                        "1",
                        "--device",
                        "cpu",
                        "--skip-download",
                    ]
                )

            for ckpt_name in ("s1_only_best.pt", "s2_only_best.pt", "s1_s2_fusion_best.pt"):
                self.assertTrue((out_dir / "weights" / ckpt_name).is_file())
            for bench_name in (
                "split_manifest.json",
                "ablation_metrics.json",
                "cloud_degradation_curve.json",
                "train_history.json",
            ):
                self.assertTrue((out_dir / "benchmarks" / bench_name).is_file())
            self.assertTrue((out_dir / "showcase_test_chip.npz").is_file())
            self.assertTrue((out_dir / "assets" / "agb_inversion_and_uncertainty_quad.png").is_file())

            # Also verify --low-ram + --grad-accum-steps + --eval-batch-size produces identical normalizer & artifacts
            low_ram_out = tmp / "colab_out_low_ram"
            cache_dir = tmp / "fp16_cache"
            custom_npz = tmp / "scratch_showcase.npz"
            with contextlib.redirect_stdout(io.StringIO()):
                colab_main(
                    [
                        "--data-root",
                        str(root),
                        "--out-dir",
                        str(low_ram_out),
                        "--epochs",
                        "2",
                        "--batch-size",
                        "1",
                        "--grad-accum-steps",
                        "2",
                        "--eval-batch-size",
                        "1",
                        "--crop-size",
                        "16",
                        "--crops-per-chip",
                        "1",
                        "--base-channels",
                        "8",
                        "--num-heads",
                        "2",
                        "--temporal-layers",
                        "1",
                        "--val-count",
                        "1",
                        "--device",
                        "cpu",
                        "--skip-download",
                        "--low-ram",
                        "--cache-dir",
                        str(cache_dir),
                        "--showcase-npz-path",
                        str(custom_npz),
                        "--colab-note",
                        "unit-test-note",
                    ]
                )

            sm_preload = json.loads((out_dir / "benchmarks" / "split_manifest.json").read_text(encoding="utf-8"))
            sm_lowram = json.loads((low_ram_out / "benchmarks" / "split_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(sm_preload["splits"], sm_lowram["splits"])
            np.testing.assert_allclose(
                sm_preload["train_only_normalizer"]["s1_mean"],
                sm_lowram["train_only_normalizer"]["s1_mean"],
                rtol=1e-6,
            )
            np.testing.assert_allclose(
                sm_preload["train_only_normalizer"]["s2_mean"],
                sm_lowram["train_only_normalizer"]["s2_mean"],
                rtol=1e-6,
            )
            ab_lowram = json.loads((low_ram_out / "benchmarks" / "ablation_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(ab_lowram["training_protocol"]["effective_batch_size"], 2)
            self.assertEqual(ab_lowram["hardware"]["colab_provisioning_note"], "unit-test-note")
            self.assertTrue(custom_npz.is_file())


if __name__ == "__main__":
    unittest.main()
