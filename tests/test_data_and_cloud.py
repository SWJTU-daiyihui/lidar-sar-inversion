"""Unit tests for TrainOnlyNormalizer, optical cloud masking, cloud degradation, and BioMassters loader."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import time
import unittest
import warnings
from pathlib import Path

import numpy as np
import rasterio
import tifffile
import torch
from torch.utils.data import DataLoader

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from agb_inversion.data import (  # noqa: E402
    BioMasstersDataset,
    CloudMaskConfig,
    ControlledCloudDegradationSimulator,
    NUM_MONTHS,
    S1_MAX_PHYSICAL_DB,
    S1_MIN_PHYSICAL_DB,
    S1_NUM_BANDS,
    S2_NUM_RAW_BANDS,
    S2_NUM_SPECTRAL_BANDS,
    SyntheticBioMasstersDataset,
    TrainOnlyNormalizer,
    apply_optical_cloud_mask,
    build_zero_overlap_splits,
    compute_s1_valid_mask,
    degrade_batch,
    generate_synthetic_biomassters_samples,
    load_raw_chip,
)


class TestTrainOnlyNormalizer(unittest.TestCase):
    """Verify valid-pixel-only streaming stats, unfitted guards, serialization, and zero leakage."""

    def test_raises_when_unfitted_or_empty(self) -> None:
        norm = TrainOnlyNormalizer()
        self.assertFalse(norm.is_fitted)
        s1 = np.zeros((12, 4, 8, 8), dtype=np.float32)
        s1_mask = np.ones((12, 4, 8, 8), dtype=np.float32)
        s2 = np.zeros((12, 10, 8, 8), dtype=np.float32)
        s2_mask = np.ones((12, 1, 8, 8), dtype=np.float32)

        with self.assertRaises(RuntimeError):
            norm.transform_s1(s1, s1_mask)
        with self.assertRaises(RuntimeError):
            norm.transform_s2(s2, s2_mask)
        with self.assertRaises(RuntimeError):
            norm.transform_sample({"s1": s1, "s1_valid_mask": s1_mask})

        with self.assertRaises(ValueError):
            norm.fit_streaming([])

        all_masked_sample = {
            "s1": s1,
            "s1_valid_mask": np.zeros_like(s1_mask),
            "s2": s2,
            "s2_valid_mask": s2_mask,
        }
        with self.assertRaises(ValueError):
            norm.fit_streaming([all_masked_sample])

    def test_ignores_masked_pixels_and_roundtrips_dict(self) -> None:
        rng = np.random.default_rng(123)
        samples = []
        valid_s1_per_c: list[list[np.ndarray]] = [[] for _ in range(S1_NUM_BANDS)]
        valid_s2_per_c: list[list[np.ndarray]] = [[] for _ in range(S2_NUM_SPECTRAL_BANDS)]

        for i in range(3):
            s1 = rng.normal(loc=-12.0 + i, scale=2.5, size=(12, 4, 16, 16)).astype(np.float32)
            s1_mask = (rng.random((12, 4, 16, 16)) > 0.30).astype(np.float32)
            # Plant extreme sentinel -9999.0 and NaN in masked positions
            s1 = np.where(s1_mask > 0.5, s1, np.float32(-9999.0))
            s1[0, 0, 0, 0] = np.nan
            s1_mask[0, 0, 0, 0] = 0.0

            s2 = rng.uniform(0.02, 0.45, size=(12, 10, 16, 16)).astype(np.float32)
            s2_mask = (rng.random((12, 1, 16, 16)) > 0.35).astype(np.float32)
            # Plant huge corrupt cloud values in masked positions
            s2 = np.where(s2_mask > 0.5, s2, np.float32(999.0))

            for c in range(S1_NUM_BANDS):
                m = s1_mask[:, c] > 0.5
                valid_s1_per_c[c].append(s1[:, c][m].astype(np.float64))
            for c in range(S2_NUM_SPECTRAL_BANDS):
                m = s2_mask[:, 0] > 0.5
                valid_s2_per_c[c].append(s2[:, c][m].astype(np.float64))

            samples.append(
                {
                    "chip_id": f"train_{i}",
                    "s1": s1,
                    "s1_valid_mask": s1_mask,
                    "s2": s2,
                    "s2_valid_mask": s2_mask,
                }
            )

        # Val/test outlier sample that MUST NEVER be passed to fit_streaming
        val_sample = {
            "chip_id": "val_outlier",
            "s1": np.full((12, 4, 16, 16), 5000.0, dtype=np.float32),
            "s1_valid_mask": np.ones((12, 4, 16, 16), dtype=np.float32),
            "s2": np.full((12, 10, 16, 16), 5000.0, dtype=np.float32),
            "s2_valid_mask": np.ones((12, 1, 16, 16), dtype=np.float32),
        }

        norm = TrainOnlyNormalizer().fit_streaming(samples)
        self.assertTrue(norm.is_fitted)
        self.assertEqual(norm.num_train_chips, 3)

        expected_s1_mean = np.array([np.concatenate(v).mean() for v in valid_s1_per_c])
        expected_s1_std = np.array([np.concatenate(v).std(ddof=0) for v in valid_s1_per_c])
        expected_s2_mean = np.array([np.concatenate(v).mean() for v in valid_s2_per_c])
        expected_s2_std = np.array([np.concatenate(v).std(ddof=0) for v in valid_s2_per_c])

        np.testing.assert_allclose(norm.s1_mean, expected_s1_mean, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(norm.s1_std, expected_s1_std, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(norm.s2_mean, expected_s2_mean, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(norm.s2_std, expected_s2_std, rtol=1e-5, atol=1e-6)
        self.assertLess(float(np.abs(norm.s1_mean).max()), 20.0)
        self.assertNotIn("val_outlier", [s["chip_id"] for s in samples])
        self.assertGreater(float(val_sample["s1"].mean()), 1000.0)

        # Verify masked positions become exact 0.0 and no NaNs propagate
        transformed_np = norm.transform_sample(samples[0])
        self.assertTrue(np.isfinite(transformed_np["s1"]).all())
        self.assertTrue(np.isfinite(transformed_np["s2"]).all())
        np.testing.assert_array_equal(
            transformed_np["s1"][samples[0]["s1_valid_mask"] <= 0.5], 0.0
        )
        s2_invalid_b = np.broadcast_to(
            samples[0]["s2_valid_mask"] <= 0.5, transformed_np["s2"].shape
        )
        np.testing.assert_array_equal(transformed_np["s2"][s2_invalid_b], 0.0)

        # Verify torch.Tensor parity (including 5D batched shape) and JSON dict roundtrip
        payload = json.loads(json.dumps(norm.to_dict()))
        restored = TrainOnlyNormalizer.from_dict(payload)
        self.assertTrue(restored.is_fitted)
        self.assertEqual(restored.num_train_chips, norm.num_train_chips)
        self.assertEqual(restored.s1_valid_pixel_count, norm.s1_valid_pixel_count)
        self.assertEqual(restored.s2_valid_pixel_count, norm.s2_valid_pixel_count)

        s1_t = torch.from_numpy(samples[0]["s1"]).unsqueeze(0)
        s1_m_t = torch.from_numpy(samples[0]["s1_valid_mask"]).unsqueeze(0)
        out_t = restored.transform_s1(s1_t, s1_m_t)
        self.assertIsInstance(out_t, torch.Tensor)
        self.assertEqual(tuple(out_t.shape), (1, 12, 4, 16, 16))
        np.testing.assert_allclose(
            out_t.squeeze(0).numpy(), transformed_np["s1"], rtol=1e-5, atol=1e-5
        )


class TestCloudMaskingAndDegradation(unittest.TestCase):
    """Verify S1 missing-pass masking, S2 CLP frame/pixel masking, and cloud occlusion simulator."""

    def test_compute_s1_valid_mask(self) -> None:
        raw = np.full((12, 4, 8, 8), -11.5, dtype=np.float32)
        raw[0, :, :, :] = -9999.0
        raw[1, 0, 0, 0] = np.nan
        raw[2, 1, 0, 0] = -80.0  # Below physical min -45 dB, but > -9000 sentinel -> clamped
        raw[2, 2, 0, 0] = 32.0   # Above physical max +15 dB -> clamped

        clean, mask = compute_s1_valid_mask(raw)
        self.assertEqual(clean.dtype, np.float32)
        self.assertEqual(mask.dtype, np.float32)
        np.testing.assert_array_equal(mask[0], 0.0)
        np.testing.assert_array_equal(clean[0], 0.0)
        self.assertEqual(float(mask[1, 0, 0, 0]), 0.0)
        self.assertEqual(float(clean[1, 0, 0, 0]), 0.0)
        self.assertEqual(float(mask[2, 1, 0, 0]), 1.0)
        self.assertEqual(float(clean[2, 1, 0, 0]), S1_MIN_PHYSICAL_DB)
        self.assertEqual(float(clean[2, 2, 0, 0]), S1_MAX_PHYSICAL_DB)

    def test_apply_optical_cloud_mask_drops_high_cloud_frames_and_corrupt_clp(self) -> None:
        s2_raw = np.zeros((4, 11, 10, 10), dtype=np.float32)
        s2_raw[:, :10, :, :] = 2500.0  # Reflectance 0.25

        # Frame 0: clear frame with 2 corrupt pixels (CLP=255 and CLP=NaN) and 1 cloudy pixel (CLP=65)
        s2_raw[0, 10, :, :] = 10.0
        s2_raw[0, 10, 0, 0] = 255.0
        s2_raw[0, 10, 0, 1] = np.nan
        s2_raw[0, 10, 1, 0] = 65.0

        # Frame 1: missing winter month on disk -> entire frame dropped & CLP=1.0
        s2_raw[1, 10, :, :] = 0.0

        # Frame 2: >80% pixels exceed pixel_clp_threshold (40%), e.g. 85% at CLP=45%, 15% at CLP=5%
        s2_raw[2, 10, :, :] = 45.0
        s2_raw[2, 10, 0, :5] = 5.0  # Even these clear pixels must be dropped with the frame!

        # Frame 3: cloudy fraction is 75% (<= 80%), but frame mean CLP is 76% (> 70%) -> dropped!
        s2_raw[3, 10, :, :] = 98.0
        s2_raw[3, 10, 0, :] = 10.0
        s2_raw[3, 10, 1, :] = 10.0
        s2_raw[3, 10, 2, :5] = 10.0  # 25 clear pixels -> 75% cloudy, mean = 0.75*98 + 0.25*10 = 76%

        month_present = np.array([True, False, True, True], dtype=bool)
        s2_refl, s2_clp, s2_valid = apply_optical_cloud_mask(
            s2_raw, month_present, cfg=CloudMaskConfig()
        )

        # Frame 0 checks
        self.assertEqual(float(s2_clp[0, 0, 0, 0]), 1.0)
        self.assertEqual(float(s2_clp[0, 0, 0, 1]), 1.0)
        self.assertEqual(float(s2_valid[0, 0, 0, 0]), 0.0)
        self.assertEqual(float(s2_valid[0, 0, 0, 1]), 0.0)
        self.assertEqual(float(s2_valid[0, 0, 1, 0]), 0.0)
        self.assertEqual(float(s2_valid[0, 0, 5, 5]), 1.0)
        self.assertAlmostEqual(float(s2_refl[0, 0, 5, 5]), 0.25, places=6)
        np.testing.assert_array_equal(s2_refl[0, :, 0, 0], 0.0)

        # Frames 1, 2, 3 must be 100% dropped
        np.testing.assert_array_equal(s2_valid[1], 0.0)
        np.testing.assert_array_equal(s2_clp[1], 1.0)
        np.testing.assert_array_equal(s2_valid[2], 0.0)
        np.testing.assert_array_equal(s2_refl[2], 0.0)
        np.testing.assert_array_equal(s2_valid[3], 0.0)
        np.testing.assert_array_equal(s2_refl[3], 0.0)

    def test_controlled_cloud_degradation_determinism_endpoints_and_monotonicity(self) -> None:
        with self.assertRaises(ValueError):
            ControlledCloudDegradationSimulator(-0.05)
        with self.assertRaises(ValueError):
            ControlledCloudDegradationSimulator(1.01)

        sample = generate_synthetic_biomassters_samples(
            num_chips=1, height=64, width=64, seed=99
        )[0]
        s2_orig = sample["s2"].copy()
        clp_orig = sample["s2_clp"].copy()
        mask_orig = sample["s2_valid_mask"].copy()
        orig_valid_count = int((mask_orig > 0.5).sum())
        self.assertGreater(orig_valid_count, 5000)

        # Rate 0.0: exact identity without mutating originals
        sim0 = ControlledCloudDegradationSimulator(0.0, seed=42)
        s2_0, clp_0, mask_0 = sim0.degrade_sample(s2_orig, clp_orig, mask_orig, sample_key="c0")
        np.testing.assert_array_equal(s2_0, s2_orig)
        np.testing.assert_array_equal(clp_0, clp_orig)
        np.testing.assert_array_equal(mask_0, mask_orig)
        s2_0[0, 0, 0, 0] = -123.0
        self.assertNotEqual(float(s2_orig[0, 0, 0, 0]), -123.0)

        # Rate 1.0: 100% total optical blackout
        sim1 = ControlledCloudDegradationSimulator(1.0, seed=42)
        s2_1, clp_1, mask_1 = sim1.degrade_sample(s2_orig, clp_orig, mask_orig, sample_key="c0")
        np.testing.assert_array_equal(s2_1, 0.0)
        np.testing.assert_array_equal(mask_1, 0.0)
        np.testing.assert_array_equal(clp_1, 1.0)

        # Determinism & NumPy/PyTorch parity at rate 0.5
        sim_half = ControlledCloudDegradationSimulator(0.50, seed=42)
        a_s2, a_clp, a_m = sim_half.degrade_sample(s2_orig, clp_orig, mask_orig, sample_key="c0")
        b_s2, b_clp, b_m = sim_half.degrade_sample(s2_orig, clp_orig, mask_orig, sample_key="c0")
        np.testing.assert_array_equal(a_s2, b_s2)
        np.testing.assert_array_equal(a_clp, b_clp)
        np.testing.assert_array_equal(a_m, b_m)

        t_s2, t_clp, t_m = sim_half.degrade_sample(
            torch.from_numpy(s2_orig),
            torch.from_numpy(clp_orig),
            torch.from_numpy(mask_orig),
            sample_key="c0",
        )
        np.testing.assert_allclose(t_s2.numpy(), a_s2, atol=1e-6)
        np.testing.assert_allclose(t_clp.numpy(), a_clp, atol=1e-6)
        np.testing.assert_array_equal(t_m.numpy(), a_m)

        # Strict monotonicity and calibrated occlusion fraction across [0.0, 0.25, 0.5, 0.75, 1.0]
        rates = [0.0, 0.25, 0.50, 0.75, 1.0]
        valid_counts: list[int] = []
        prev_valid_bool = mask_orig > 0.5

        for r in rates:
            sim = ControlledCloudDegradationSimulator(r, seed=2026)
            t0 = time.perf_counter()
            ds2, dclp, dmask = sim.degrade_sample(s2_orig, clp_orig, mask_orig, sample_key="chipA")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(elapsed_ms, 25.0)

            cur_valid_bool = dmask > 0.5
            cur_count = int(cur_valid_bool.sum())
            valid_counts.append(cur_count)

            # Nested monotonicity: clear pixels at higher occlusion rate are a subset of lower rate
            self.assertTrue(np.all(cur_valid_bool <= prev_valid_bool))
            prev_valid_bool = cur_valid_bool

            empirical_occ = 1.0 - (cur_count / float(orig_valid_count))
            self.assertAlmostEqual(empirical_occ, r, delta=0.02)

            newly_masked = (mask_orig > 0.5) & (~cur_valid_bool)
            if np.any(newly_masked):
                self.assertTrue(np.all(dclp[newly_masked] >= 0.90 - 1e-6))
                newly_masked_10 = np.broadcast_to(newly_masked, ds2.shape)
                np.testing.assert_array_equal(ds2[newly_masked_10], 0.0)

        for earlier, later in zip(valid_counts[:-1], valid_counts[1:]):
            self.assertGreater(earlier, later)

        # Verify degrade_batch on 5D collated batch dictionary
        batch = {
            "chip_id": ["c0", "c1"],
            "s2": torch.from_numpy(np.stack([s2_orig, s2_orig], axis=0)),
            "s2_clp": torch.from_numpy(np.stack([clp_orig, clp_orig], axis=0)),
            "s2_valid_mask": torch.from_numpy(np.stack([mask_orig, mask_orig], axis=0)),
        }
        degraded_b = degrade_batch(batch, occlusion_rate=0.50, seed=42)
        self.assertEqual(tuple(degraded_b["s2"].shape), (2, 12, 10, 64, 64))
        np.testing.assert_array_equal(degraded_b["s2_valid_mask"][0].numpy(), a_m)


class TestBioMasstersSplitsAndDataset(unittest.TestCase):
    """Verify zero-overlap stratified splitting, GeoTIFF loading, and dataset pipeline."""

    def _create_mock_biomassters_dir(
        self,
        root: Path,
        num_train: int = 15,
        num_test: int = 5,
        chip_hw: int = 32,
    ) -> None:
        for sub in ("train_features", "train_agbm", "test_features", "test_agbm"):
            (root / sub).mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(77)
        selection_rows: list[dict[str, str | int]] = []
        feat_meta_rows: list[dict[str, str | int]] = []

        all_specs = [("train", f"trchip_{i:03d}", i % 4) for i in range(num_train)] + [
            ("test", f"techip_{j:03d}", j % 3) for j in range(num_test)
        ]

        for idx, (split, cid, missing_s2) in enumerate(all_specs):
            selection_rows.append(
                {"chip_id": cid, "split": split, "missing_s2_months": missing_s2}
            )
            feat_dir = root / f"{split}_features"
            agbm_dir = root / f"{split}_agbm"

            agb = rng.uniform(0.0, 310.0, size=(1, chip_hw, chip_hw)).astype(np.float32)
            tifffile.imwrite(
                str(agbm_dir / f"{cid}_agbm.tif"), agb, photometric="minisblack"
            )

            for m in range(NUM_MONTHS):
                s1 = rng.normal(-13.0, 2.0, size=(S1_NUM_BANDS, chip_hw, chip_hw)).astype(
                    np.float32
                )
                if m == 4:
                    s1[2:4] = -9999.0  # Missing descending orbit pass
                s1_path = feat_dir / f"{cid}_S1_{m:02d}.tif"
                # Exercise BOTH tifffile (C,H,W) and GDAL/rasterio pixel-interleaved (H,W,C) files!
                if idx == 0 and m == 0:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        with rasterio.open(
                            s1_path,
                            "w",
                            driver="GTiff",
                            height=chip_hw,
                            width=chip_hw,
                            count=S1_NUM_BANDS,
                            dtype="float32",
                        ) as dst:
                            dst.write(s1)
                else:
                    tifffile.imwrite(str(s1_path), s1, photometric="minisblack")

                feat_meta_rows.append(
                    {
                        "filename": s1_path.name,
                        "chip_id": cid,
                        "satellite": "S1",
                        "split": split,
                        "month": m,
                    }
                )

                if m >= missing_s2:
                    s2 = rng.integers(
                        150, 3500, size=(S2_NUM_RAW_BANDS, chip_hw, chip_hw), dtype=np.uint16
                    )
                    s2[10] = rng.integers(0, 35, size=(chip_hw, chip_hw), dtype=np.uint16)
                    if m == 11:
                        s2[10, 0, 0] = 255
                    s2_path = feat_dir / f"{cid}_S2_{m:02d}.tif"
                    if idx == 0 and m == missing_s2:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            with rasterio.open(
                                s2_path,
                                "w",
                                driver="GTiff",
                                height=chip_hw,
                                width=chip_hw,
                                count=S2_NUM_RAW_BANDS,
                                dtype="uint16",
                            ) as dst:
                                dst.write(s2)
                    else:
                        tifffile.imwrite(str(s2_path), s2, photometric="minisblack")

                    feat_meta_rows.append(
                        {
                            "filename": s2_path.name,
                            "chip_id": cid,
                            "satellite": "S2",
                            "split": split,
                            "month": m,
                        }
                    )

        with (root / "selection.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["chip_id", "split", "missing_s2_months"])
            writer.writeheader()
            writer.writerows(selection_rows)

        with (root / "biomassters_features_metadata.csv").open(
            "w", encoding="utf-8", newline=""
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=["filename", "chip_id", "satellite", "split", "month"]
            )
            writer.writeheader()
            writer.writerows(feat_meta_rows)

    def test_zero_overlap_splits_and_end_to_end_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._create_mock_biomassters_dir(root, num_train=15, num_test=5, chip_hw=32)

            splits_a = build_zero_overlap_splits(root, val_count=4, seed=2026)
            splits_b = build_zero_overlap_splits(root, val_count=4, seed=2026)
            self.assertEqual(splits_a, splits_b)

            train_ids = splits_a["train"]
            val_ids = splits_a["val"]
            test_ids = splits_a["test"]
            self.assertEqual(len(train_ids), 11)
            self.assertEqual(len(val_ids), 4)
            self.assertEqual(len(test_ids), 5)
            self.assertEqual(len(set(train_ids) & set(val_ids)), 0)
            self.assertEqual(len(set(train_ids) & set(test_ids)), 0)
            self.assertEqual(len(set(val_ids) & set(test_ids)), 0)
            self.assertTrue(all(cid.startswith("techip_") for cid in test_ids))

            # Test fallback to biomassters_features_metadata.csv when selection.csv is absent
            (root / "selection.csv").unlink()
            splits_fallback = build_zero_overlap_splits(root, val_count=4, seed=2026)
            self.assertEqual(splits_fallback, splits_a)

            # Verify raw chip loading (including GDAL/rasterio-written trchip_000)
            raw0 = load_raw_chip(root, "trchip_000")
            self.assertEqual(raw0["s1"].shape, (12, 4, 32, 32))
            self.assertEqual(raw0["s1_valid_mask"].shape, (12, 4, 32, 32))
            self.assertEqual(raw0["s2"].shape, (12, 10, 32, 32))
            self.assertEqual(raw0["s2_clp"].shape, (12, 1, 32, 32))
            self.assertEqual(raw0["s2_valid_mask"].shape, (12, 1, 32, 32))
            self.assertEqual(raw0["agb"].shape, (1, 32, 32))
            self.assertEqual(raw0["agb_valid_mask"].shape, (1, 32, 32))
            # Verify AGB is kept in Mg/ha (~0..310) and NOT scaled by 100
            self.assertLessEqual(float(raw0["agb"].max()), 350.0)
            self.assertGreater(float(raw0["agb"].mean()), 20.0)

            # Fit TrainOnlyNormalizer strictly on train_ids
            train_raw = [load_raw_chip(root, cid, split_dir="train") for cid in train_ids]
            norm = TrainOnlyNormalizer().fit_streaming(train_raw)

            train_ds = BioMasstersDataset(
                root=root,
                chip_ids=train_ids,
                normalizer=norm,
                crop_size=16,
                random_flip=True,
                preload=True,
                preload_dtype="float16",
            )
            test_ds = BioMasstersDataset(
                root=root,
                chip_ids=test_ids,
                normalizer=norm,
                crop_size=None,
                random_flip=False,
                preload=False,
            )

            loader = DataLoader(train_ds, batch_size=4, shuffle=False)
            batch = next(iter(loader))
            self.assertEqual(tuple(batch["s1"].shape), (4, 12, 4, 16, 16))
            self.assertEqual(tuple(batch["s2"].shape), (4, 12, 10, 16, 16))
            self.assertEqual(tuple(batch["s2_clp"].shape), (4, 12, 1, 16, 16))
            self.assertEqual(tuple(batch["agb"].shape), (4, 1, 16, 16))
            self.assertEqual(batch["s1"].dtype, torch.float32)
            self.assertTrue(torch.isfinite(batch["s1"]).all().item())
            self.assertTrue(torch.isfinite(batch["s2"]).all().item())

            test_item = test_ds[0]
            self.assertEqual(tuple(test_item["s1"].shape), (12, 4, 32, 32))
            self.assertEqual(tuple(test_item["agb"].shape), (1, 32, 32))

    def test_synthetic_generator_physics_and_speed(self) -> None:
        # Warmup call + timed call (< 0.2 s requirement)
        _ = generate_synthetic_biomassters_samples(num_chips=1, height=32, width=32, seed=1)
        t0 = time.perf_counter()
        samples = generate_synthetic_biomassters_samples(
            num_chips=6, height=64, width=64, seed=2026
        )
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.20, f"Synthetic generator took {elapsed:.3f}s (> 0.20s).")
        self.assertEqual(len(samples), 6)

        norm = TrainOnlyNormalizer().fit_streaming(samples[:4])
        synth_ds = SyntheticBioMasstersDataset(
            samples=samples[4:], normalizer=norm, crop_size=32, random_flip=True
        )
        self.assertEqual(len(synth_ds), 2)
        item = synth_ds[0]
        self.assertEqual(tuple(item["s1"].shape), (12, 4, 32, 32))
        self.assertEqual(tuple(item["s2"].shape), (12, 10, 32, 32))
        self.assertGreaterEqual(float(item["agb"].min().item()), 0.0)
        self.assertLessEqual(float(item["agb"].max().item()), 340.0 + 1e-4)


if __name__ == "__main__":
    unittest.main()
