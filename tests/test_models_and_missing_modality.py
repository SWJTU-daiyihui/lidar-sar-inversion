"""Unit tests for MaskedTemporalAttention, CrossModalAGBFusionNet, and 100% missing-modality safety."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import unittest

import torch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agb_inversion.data.schema import (  # noqa: E402
    NUM_MONTHS,
    S1_NUM_BANDS,
    S2_NUM_SPECTRAL_BANDS,
)
from agb_inversion.models import (  # noqa: E402
    CrossModalAGBFusionConfig,
    CrossModalAGBFusionNet,
    MaskedTemporalAttention,
    safe_masked_softmax,
)
from agb_inversion.uncertainty import CompositeAGBUncertaintyLoss  # noqa: E402


def _make_synthetic_batch(
    batch_size: int = 2,
    num_months: int = NUM_MONTHS,
    height: int = 32,
    width: int = 32,
    seed: int = 2026,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    s1 = torch.randn((batch_size, num_months, S1_NUM_BANDS, height, width), generator=g)
    s1_valid_mask = (
        torch.rand((batch_size, num_months, S1_NUM_BANDS, height, width), generator=g) > 0.15
    ).float()
    s2 = torch.rand((batch_size, num_months, S2_NUM_SPECTRAL_BANDS, height, width), generator=g)
    s2_clp = torch.rand((batch_size, num_months, 1, height, width), generator=g) * 0.6
    s2_valid_mask = (s2_clp <= 0.40).float()
    agb = torch.rand((batch_size, 1, height, width), generator=g) * 280.0
    agb_valid_mask = torch.ones((batch_size, 1, height, width), dtype=torch.float32)
    return {
        "s1": s1,
        "s1_valid_mask": s1_valid_mask,
        "s2": s2,
        "s2_clp": s2_clp,
        "s2_valid_mask": s2_valid_mask,
        "agb": agb,
        "agb_valid_mask": agb_valid_mask,
    }


class TestMaskedTemporalAttentionSafety(unittest.TestCase):
    """Verify NaN-free forward & backward behavior under partial and 100% temporal blackout."""

    def test_safe_masked_softmax_all_zero_mask_forward_and_backward(self) -> None:
        scores = torch.randn(4, 4, 12, 12, requires_grad=True)
        valid_mask = torch.zeros(4, 1, 1, 12, dtype=torch.bool)
        valid_mask[0, 0, 0, 3] = True
        valid_mask[1, 0, 0, :] = True
        # Batch items 2 and 3 have 100% False masks!

        probs = safe_masked_softmax(scores, valid_mask, dim=-1)
        self.assertTrue(torch.isfinite(probs).all())
        self.assertEqual(float(probs[2].abs().max().item()), 0.0)
        self.assertEqual(float(probs[3].abs().max().item()), 0.0)
        self.assertAlmostEqual(float(probs[0, 0, 0].sum().item()), 1.0, places=6)
        self.assertAlmostEqual(float(probs[1, 0, 0].sum().item()), 1.0, places=6)

        loss = (probs * torch.randn_like(probs)).sum()
        loss.backward()
        self.assertIsNotNone(scores.grad)
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertEqual(float(scores.grad[2].abs().max().item()), 0.0)
        self.assertEqual(float(scores.grad[3].abs().max().item()), 0.0)

    def test_temporal_attention_100_percent_masked_and_partial_holes(self) -> None:
        torch.manual_seed(99)
        attn = MaskedTemporalAttention(
            in_channels=10,
            out_channels=16,
            aux_channels=1,
            mask_channels=1,
            num_heads=4,
            num_layers=2,
            attn_downsample=4,
        )
        x = torch.randn(2, 12, 10, 24, 24, requires_grad=True)
        aux = torch.rand(2, 12, 1, 24, 24, requires_grad=True)

        # Case A: 100% zero valid_mask across entire batch
        zero_mask = torch.zeros(2, 12, 1, 24, 24)
        out_zero, info_zero = attn(x, zero_mask, aux=aux, return_attention=True)
        self.assertEqual(tuple(out_zero.shape), (2, 16, 24, 24))
        self.assertTrue(torch.isfinite(out_zero).all())
        self.assertEqual(float(out_zero.abs().max().item()), 0.0)
        self.assertTrue(torch.isfinite(info_zero["pool_weights"]).all())

        (out_zero.sum() + (out_zero ** 2).sum()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(aux.grad).all())
        for name, p in attn.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad on {name}")

        # Case B: Left half 100% cloudy across all 12 months, right half has 1 valid month (tests var==0 std safety)
        attn.zero_grad()
        x2 = torch.randn(2, 12, 10, 24, 24, requires_grad=True)
        mixed_mask = torch.zeros(2, 12, 1, 24, 24)
        mixed_mask[:, 5, :, :, 12:] = 1.0
        out_mixed = attn(x2, mixed_mask, aux=aux.detach())
        self.assertTrue(torch.isfinite(out_mixed).all())
        self.assertEqual(float(out_mixed[:, :, :, :12].abs().max().item()), 0.0)
        out_mixed.mean().backward()
        self.assertTrue(torch.isfinite(x2.grad).all())
        for name, p in attn.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad on {name}")


class TestCrossModalAGBFusionNet(unittest.TestCase):
    """End-to-end architecture, non-crossing quantile, reliability gate, and missing-modality tests."""

    def test_config_roundtrip(self) -> None:
        cfg = CrossModalAGBFusionConfig(base_channels=24, num_heads=4, temporal_layers=2, dropout=0.05)
        payload = cfg.to_dict()
        payload["legacy_unused_field"] = 123
        restored = CrossModalAGBFusionConfig.from_dict(payload)
        self.assertEqual(cfg, restored)

    def test_all_modality_regimes_forward_backward_and_gates(self) -> None:
        cfg = CrossModalAGBFusionConfig(base_channels=16, num_heads=4, temporal_layers=2, dropout=0.05)
        model = CrossModalAGBFusionNet(cfg)
        criterion = CompositeAGBUncertaintyLoss(mode="joint")
        base_batch = _make_synthetic_batch(batch_size=2, height=32, width=32)

        regimes = [
            ("fusion_normal", "fusion", False, False),
            ("mode_s1_only", "s1_only", False, False),
            ("mode_s2_only", "s2_only", False, False),
            ("missing_100pct_s2", "fusion", False, True),
            ("missing_100pct_s1", "fusion", True, False),
            ("missing_both_100pct", "fusion", True, True),
        ]

        expected_keys = {
            "mu",
            "log_var",
            "sigma",
            "gaussian_ci80_lower",
            "gaussian_ci80_upper",
            "gaussian_ci80_width",
            "q10",
            "q50",
            "q90",
            "quantile_ci80_width",
            "fusion_gate",
        }

        for label, mode, zero_s1, zero_s2 in regimes:
            with self.subTest(regime=label):
                model.zero_grad(set_to_none=True)
                s1 = base_batch["s1"].clone().detach().requires_grad_(True)
                s2 = base_batch["s2"].clone().detach().requires_grad_(True)
                s1_mask = torch.zeros_like(base_batch["s1_valid_mask"]) if zero_s1 else base_batch["s1_valid_mask"].clone()
                s2_mask = torch.zeros_like(base_batch["s2_valid_mask"]) if zero_s2 else base_batch["s2_valid_mask"].clone()
                s2_clp = torch.ones_like(base_batch["s2_clp"]) if zero_s2 else base_batch["s2_clp"].clone()

                if not zero_s1 and mode != "s2_only":
                    # Ensure at least one valid S1 pass at every pixel for exact gate assertion
                    s1_mask[:, 0, 0, :, :] = 1.0
                if not zero_s2 and mode != "s1_only":
                    s2_mask[:, 6, 0, :, :] = 1.0

                outputs = model(
                    s1=s1,
                    s1_valid_mask=s1_mask,
                    s2=s2,
                    s2_clp=s2_clp,
                    s2_valid_mask=s2_mask,
                    mode=mode,
                )
                self.assertEqual(set(outputs.keys()), expected_keys)

                for k, tensor in outputs.items():
                    self.assertEqual(tuple(tensor.shape), (2, 1, 32, 32), f"Bad shape for {k}")
                    self.assertTrue(torch.isfinite(tensor).all(), f"NaN/Inf in {k} under {label}")

                # Physical non-negativity and strict non-crossing quantiles: 0 <= q10 <= q50 <= q90
                self.assertTrue((outputs["mu"] >= 0.0).all())
                self.assertTrue((outputs["sigma"] > 0.0).all())
                self.assertTrue((outputs["gaussian_ci80_lower"] >= 0.0).all())
                self.assertTrue((outputs["log_var"] >= cfg.min_log_var).all())
                self.assertTrue((outputs["log_var"] <= cfg.max_log_var).all())
                self.assertTrue((outputs["q10"] >= 0.0).all())
                self.assertTrue((outputs["q10"] <= outputs["q50"] + 1e-6).all())
                self.assertTrue((outputs["q50"] <= outputs["q90"] + 1e-6).all())

                # Exact reliability gate verification
                gate = outputs["fusion_gate"]
                self.assertTrue(((gate >= 0.0) & (gate <= 1.0)).all())
                if label in ("mode_s1_only", "missing_100pct_s2"):
                    self.assertEqual(float(gate.abs().max().item()), 0.0)
                elif label in ("mode_s2_only", "missing_100pct_s1"):
                    self.assertTrue(torch.allclose(gate, torch.ones_like(gate), atol=1e-5))
                elif label == "missing_both_100pct":
                    self.assertEqual(float(gate.abs().max().item()), 0.0)
                else:
                    self.assertGreater(float(gate.min().item()), 0.0)
                    self.assertLess(float(gate.max().item()), 1.0)

                loss_dict = criterion(outputs, base_batch["agb"], base_batch["agb_valid_mask"])
                self.assertTrue(torch.isfinite(loss_dict["loss"]).all())
                loss_dict["loss"].backward()

                self.assertIsNotNone(s1.grad)
                self.assertIsNotNone(s2.grad)
                self.assertTrue(torch.isfinite(s1.grad).all())
                self.assertTrue(torch.isfinite(s2.grad).all())
                if label in ("mode_s1_only", "missing_100pct_s2", "missing_both_100pct"):
                    self.assertEqual(float(s2.grad.abs().max().item()), 0.0)
                if label in ("mode_s2_only", "missing_100pct_s1", "missing_both_100pct"):
                    self.assertEqual(float(s1.grad.abs().max().item()), 0.0)
                for pname, param in model.named_parameters():
                    self.assertIsNotNone(param.grad, f"Missing grad on {pname} in {label}")
                    self.assertTrue(
                        torch.isfinite(param.grad).all(), f"NaN/Inf grad on {pname} in {label}"
                    )

    def test_spatial_cloud_quadrant_gate_and_arbitrary_resolution(self) -> None:
        cfg = CrossModalAGBFusionConfig(base_channels=16, num_heads=4, temporal_layers=1)
        model = CrossModalAGBFusionNet(cfg).eval()
        batch = _make_synthetic_batch(batch_size=1, height=30, width=34)

        # Guarantee S1 valid everywhere; blank out S2 completely in top-left quadrant [0:15, 0:17]
        batch["s1_valid_mask"][:] = 1.0
        batch["s2_valid_mask"][:, :, :, :15, :17] = 0.0
        batch["s2_valid_mask"][:, 4, :, 15:, 17:] = 1.0

        with torch.no_grad():
            outputs = model.forward_batch(batch, mode="fusion")

        self.assertEqual(tuple(outputs["mu"].shape), (1, 1, 30, 34))
        cloud_hole_gate = outputs["fusion_gate"][:, :, :15, :17]
        clear_zone_gate = outputs["fusion_gate"][:, :, 15:, 17:]
        self.assertEqual(float(cloud_hole_gate.abs().max().item()), 0.0)
        self.assertGreater(float(clear_zone_gate.min().item()), 0.0)

    def test_full_256x256_chip_inference_and_amp_safety(self) -> None:
        model = CrossModalAGBFusionNet(CrossModalAGBFusionConfig(base_channels=32)).eval()
        batch = _make_synthetic_batch(batch_size=1, height=256, width=256, seed=7)

        t0 = time.perf_counter()
        with torch.no_grad():
            out_cpu = model.forward_batch(batch, mode="fusion")
        cpu_elapsed = time.perf_counter() - t0
        self.assertEqual(tuple(out_cpu["mu"].shape), (1, 1, 256, 256))
        self.assertTrue(torch.isfinite(out_cpu["mu"]).all())
        self.assertLess(cpu_elapsed, 3.0)

        if torch.cuda.is_available():
            device = torch.device("cuda")
            model_gpu = model.to(device).train()
            gpu_batch = {k: v.to(device) for k, v in batch.items()}
            criterion = CompositeAGBUncertaintyLoss(mode="joint")
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out_gpu = model_gpu.forward_batch(gpu_batch, mode="fusion")
                loss_gpu = criterion(out_gpu, gpu_batch["agb"], gpu_batch["agb_valid_mask"])
            self.assertTrue(torch.isfinite(loss_gpu["loss"]).all())
            loss_gpu["loss"].backward()
            for pname, p in model_gpu.named_parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all(), f"AMP NaN/Inf grad on {pname}")


if __name__ == "__main__":
    unittest.main()
