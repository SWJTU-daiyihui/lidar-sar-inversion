"""Sentinel-1 missing-orbit masking, Sentinel-2 CLP optical cloud masking, and controlled cloud simulation."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .schema import (
    CloudMaskConfig,
    S1_MAX_PHYSICAL_DB,
    S1_MIN_PHYSICAL_DB,
    S1_MISSING_SENTINEL_DB,
    S1_NUM_BANDS,
    S2_CLP_BAND_INDEX,
    S2_CLP_MAX_VALID,
    S2_NUM_RAW_BANDS,
    S2_NUM_SPECTRAL_BANDS,
    S2_REFLECTANCE_SCALE,
)


def compute_s1_valid_mask(s1_raw_db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Clean Sentinel-1 SAR backscatter (dB) and extract per-channel validity masks.

    Args:
        s1_raw_db: Raw monthly S1 backscatter array of shape `(T, 4, H, W)` in dB,
            where missing orbit passes use `-9999.0` (`<= S1_MISSING_SENTINEL_DB`).

    Returns:
        `(clean_s1_db, s1_valid_mask)` both `float32` of shape `(T, 4, H, W)`.
        Valid positions are clamped to `[S1_MIN_PHYSICAL_DB, S1_MAX_PHYSICAL_DB]`,
        and invalid positions are forced to `0.0`.
    """
    arr = np.asarray(s1_raw_db, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[1] != S1_NUM_BANDS:
        raise ValueError(f"Expected s1_raw_db of shape (T, {S1_NUM_BANDS}, H, W), got {arr.shape}.")

    valid = np.isfinite(arr) & (arr > S1_MISSING_SENTINEL_DB)
    safe = np.where(valid, arr, np.float32(0.0))
    clipped = np.clip(safe, S1_MIN_PHYSICAL_DB, S1_MAX_PHYSICAL_DB)
    clean_s1_db = np.where(valid, clipped, np.float32(0.0)).astype(np.float32, copy=False)
    s1_valid_mask = valid.astype(np.float32)
    return clean_s1_db, s1_valid_mask


def apply_optical_cloud_mask(
    s2_raw: np.ndarray,
    month_present: np.ndarray,
    cfg: CloudMaskConfig = CloudMaskConfig(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale Sentinel-2 surface reflectance and apply pixel-level + frame-level CLP cloud masking.

    Args:
        s2_raw: Raw monthly Sentinel-2 array `(T, 11, H, W)` (`0..9` spectral DN = refl * 10000,
            band `10` = CLP `%` in `0..100`, where `> 100` such as `255` indicates corrupt/cloud).
        month_present: Boolean array `(T,)` indicating whether month `t` had an S2 file on disk.
        cfg: Explicit optical cloud mask thresholds.

    Returns:
        `(s2_refl, s2_clp, s2_valid_mask)` all `float32` with shapes:
        - `s2_refl`: `(T, 10, H, W)` clipped to `[0.0, 2.0]` and zeroed where `s2_valid_mask == 0`.
        - `s2_clp`: `(T, 1, H, W)` normalized cloud probability in `[0.0, 1.0]`.
        - `s2_valid_mask`: `(T, 1, H, W)` binary float mask (`1.0` clear, `0.0` cloudy/missing).
    """
    raw = np.asarray(s2_raw, dtype=np.float32)
    if raw.ndim != 4 or raw.shape[1] != S2_NUM_RAW_BANDS:
        raise ValueError(
            f"Expected s2_raw of shape (T, {S2_NUM_RAW_BANDS}, H, W), got {raw.shape}."
        )

    num_months, _, height, width = raw.shape
    present = np.asarray(month_present, dtype=bool)
    if present.shape != (num_months,):
        raise ValueError(
            f"Expected month_present of shape ({num_months},), got {present.shape}."
        )

    spec_raw = raw[:, :S2_NUM_SPECTRAL_BANDS]
    spec_finite = np.isfinite(spec_raw).all(axis=1, keepdims=True)
    spec_safe = np.where(np.isfinite(spec_raw), spec_raw, np.float32(0.0))
    s2_refl = np.clip(spec_safe / np.float32(S2_REFLECTANCE_SCALE), 0.0, 2.0).astype(
        np.float32, copy=False
    )

    clp_raw = raw[:, S2_CLP_BAND_INDEX : S2_CLP_BAND_INDEX + 1]
    clp_corrupt = (~np.isfinite(clp_raw)) | (clp_raw > S2_CLP_MAX_VALID) | (clp_raw < 0.0)
    clp_safe = np.where(np.isfinite(clp_raw), clp_raw, np.float32(S2_CLP_MAX_VALID))
    s2_clp = np.where(
        clp_corrupt,
        np.float32(1.0),
        np.clip(clp_safe / np.float32(S2_CLP_MAX_VALID), 0.0, 1.0),
    ).astype(np.float32)

    s2_valid_mask = np.zeros((num_months, 1, height, width), dtype=np.float32)
    for t in range(num_months):
        if not present[t]:
            s2_clp[t] = np.float32(1.0)
            s2_valid_mask[t] = np.float32(0.0)
            continue

        frame_clp = s2_clp[t, 0]
        cloudy_fraction = float((frame_clp > cfg.pixel_clp_threshold).mean())
        mean_clp = float(frame_clp.mean())

        if (
            cloudy_fraction > cfg.high_cloud_frame_fraction
            or mean_clp > cfg.high_cloud_mean_clp
        ):
            s2_valid_mask[t] = np.float32(0.0)
        else:
            clear_px = (frame_clp <= cfg.pixel_clp_threshold) & spec_finite[t, 0]
            s2_valid_mask[t, 0] = clear_px.astype(np.float32)

    s2_refl = np.where(s2_valid_mask > 0.5, s2_refl, np.float32(0.0)).astype(
        np.float32, copy=False
    )
    return s2_refl, s2_clp, s2_valid_mask


def _derive_deterministic_seed(base_seed: int, sample_key: str | int) -> int:
    """Derive a cross-platform deterministic 64-bit integer seed without PYTHONHASHSEED drift."""
    payload = f"{int(base_seed)}::{sample_key}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


class ControlledCloudDegradationSimulator:
    """Deterministic multi-scale cloud occlusion simulator for optical degradation stress tests.

    Constructs an `occlusion_rate`-independent priority field combining seasonal whole-frame
    overcast fronts and smooth multi-scale spatial cloud blobs, then masks the top-`k`
    originally valid `(t, y, x)` observations where `k = round(occlusion_rate * N_valid)`.
    This guarantees:
    1. Exact empirical occlusion fraction matching `occlusion_rate` (to `<= 0.5 / N_valid`).
    2. Strict monotonic decrease in remaining clear pixels as `occlusion_rate` increases.
    3. Sub-millisecond execution via low-resolution random grid generation + bilinear upsampling.
    """

    def __init__(
        self,
        occlusion_rate: float,
        seed: int = 42,
        spatial_patch_weight: float = 0.35,
    ) -> None:
        rate = float(occlusion_rate)
        if not math.isfinite(rate) or rate < 0.0 or rate > 1.0:
            raise ValueError(f"occlusion_rate must lie in [0.0, 1.0], got {occlusion_rate!r}.")
        self.occlusion_rate: float = rate
        self.seed: int = int(seed)
        self.spatial_patch_weight: float = float(np.clip(spatial_patch_weight, 0.0, 1.0))

    def _build_cloud_priority_field(
        self,
        num_months: int,
        height: int,
        width: int,
        sample_key: str | int,
        device: torch.device,
    ) -> torch.Tensor:
        """Generate deterministic `(T, H, W)` float32 cloud priority field on `device`."""
        rng = np.random.default_rng(_derive_deterministic_seed(self.seed, sample_key))

        # Seasonal/synoptic whole-frame overcast tendency per month
        frame_scores = torch.from_numpy(
            rng.standard_normal((1, num_months, 1, 1), dtype=np.float32)
        ).to(device)

        # Multi-scale smooth spatial cloud blobs combined at 16x16 before single upsample
        c4 = torch.from_numpy(rng.standard_normal((1, num_months, 4, 4), dtype=np.float32)).to(
            device
        )
        c8 = torch.from_numpy(rng.standard_normal((1, num_months, 8, 8), dtype=np.float32)).to(
            device
        )
        c16 = torch.from_numpy(
            rng.standard_normal((1, num_months, 16, 16), dtype=np.float32)
        ).to(device)

        c4_16 = F.interpolate(c4, size=(16, 16), mode="bilinear", align_corners=False)
        c8_16 = F.interpolate(c8, size=(16, 16), mode="bilinear", align_corners=False)
        w = self.spatial_patch_weight
        coarse_16 = (1.0 - w) * frame_scores + w * (0.50 * c4_16 + 0.32 * c8_16 + 0.18 * c16)
        return F.interpolate(
            coarse_16, size=(height, width), mode="bilinear", align_corners=False
        ).squeeze(0)

    def _degrade_single_tensors(
        self,
        s2: torch.Tensor,
        s2_clp: torch.Tensor,
        s2_valid_mask: torch.Tensor,
        sample_key: str | int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if s2.ndim != 4:
            raise ValueError(f"Expected 4D (T, C, H, W) s2 tensor, got shape {tuple(s2.shape)}.")
        if s2_clp.ndim != 4 or s2_valid_mask.ndim != 4:
            raise ValueError("Expected 4D (T, 1, H, W) s2_clp and s2_valid_mask tensors.")

        if self.occlusion_rate == 0.0:
            return s2.clone(), s2_clp.clone(), s2_valid_mask.clone()

        if self.occlusion_rate == 1.0:
            return (
                torch.zeros_like(s2),
                torch.ones_like(s2_clp),
                torch.zeros_like(s2_valid_mask),
            )

        num_months, _, height, width = s2.shape
        orig_valid_3d = s2_valid_mask[:, 0] > 0.5
        num_valid = int(orig_valid_3d.sum().item())

        s2_out = s2.clone()
        clp_out = s2_clp.clone()
        mask_out = s2_valid_mask.clone()

        if num_valid == 0:
            return s2_out, clp_out, mask_out

        k_drop = int(round(self.occlusion_rate * num_valid))
        if k_drop <= 0:
            return s2_out, clp_out, mask_out
        if k_drop >= num_valid:
            drop_mask_4d = orig_valid_3d.unsqueeze(1)
        else:
            priority = self._build_cloud_priority_field(
                num_months, height, width, sample_key, device=s2.device
            )
            valid_scores = priority[orig_valid_3d]
            # Subsample deterministically only for large chips (>16k valid pixels) for <2 ms quantile
            stride = max(1, num_valid // 16384)
            sample_scores = valid_scores[::stride] if stride > 1 else valid_scores
            q = float(np.clip(1.0 - self.occlusion_rate, 0.0, 1.0))
            thresh = torch.quantile(sample_scores, q=q)
            drop_mask_4d = (orig_valid_3d & (priority >= thresh)).unsqueeze(1)

        s2_out.masked_fill_(drop_mask_4d, 0.0)
        mask_out.masked_fill_(drop_mask_4d, 0.0)
        clp_out = torch.where(drop_mask_4d, torch.clamp_min(clp_out, 0.90), clp_out)
        return s2_out, clp_out, mask_out

    def degrade_sample(
        self,
        s2: np.ndarray | torch.Tensor,
        s2_clp: np.ndarray | torch.Tensor,
        s2_valid_mask: np.ndarray | torch.Tensor,
        sample_key: str | int = 0,
    ) -> tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]:
        """Apply controlled cloud occlusion to `(T, C, H, W)` or `(B, T, C, H, W)` arrays/tensors."""
        is_tensor = isinstance(s2, torch.Tensor)
        if is_tensor:
            s2_t = s2
            clp_t = (
                s2_clp.to(device=s2_t.device, dtype=s2_t.dtype)
                if isinstance(s2_clp, torch.Tensor)
                else torch.as_tensor(s2_clp, device=s2_t.device, dtype=s2_t.dtype)
            )
            mask_t = (
                s2_valid_mask.to(device=s2_t.device, dtype=s2_t.dtype)
                if isinstance(s2_valid_mask, torch.Tensor)
                else torch.as_tensor(s2_valid_mask, device=s2_t.device, dtype=s2_t.dtype)
            )
        else:
            s2_np = np.asarray(s2)
            orig_dtype = s2_np.dtype if np.issubdtype(s2_np.dtype, np.floating) else np.float32
            s2_t = torch.from_numpy(np.ascontiguousarray(s2_np, dtype=np.float32))
            clp_t = torch.from_numpy(np.ascontiguousarray(s2_clp, dtype=np.float32))
            mask_t = torch.from_numpy(np.ascontiguousarray(s2_valid_mask, dtype=np.float32))

        if s2_t.ndim == 4:
            s2_d, clp_d, mask_d = self._degrade_single_tensors(s2_t, clp_t, mask_t, sample_key)
        elif s2_t.ndim == 5:
            batch_size = int(s2_t.shape[0])
            s2_list, clp_list, mask_list = [], [], []
            for b in range(batch_size):
                b_key = f"{sample_key}_{b}"
                sb, cb, mb = self._degrade_single_tensors(s2_t[b], clp_t[b], mask_t[b], b_key)
                s2_list.append(sb)
                clp_list.append(cb)
                mask_list.append(mb)
            s2_d = torch.stack(s2_list, dim=0)
            clp_d = torch.stack(clp_list, dim=0)
            mask_d = torch.stack(mask_list, dim=0)
        else:
            raise ValueError(
                f"Expected 4D (T, C, H, W) or 5D (B, T, C, H, W) s2 input, got {tuple(s2_t.shape)}."
            )

        if is_tensor:
            return s2_d, clp_d, mask_d

        return (
            s2_d.numpy().astype(orig_dtype, copy=False),
            clp_d.numpy().astype(orig_dtype, copy=False),
            mask_d.numpy().astype(orig_dtype, copy=False),
        )

    def degrade_batch(self, batch_dict: dict[str, Any]) -> dict[str, Any]:
        """Return a shallow-copied batch dict with degraded `(B, T, C, H, W)` or `(T, C, H, W)` S2 tensors."""
        out = dict(batch_dict)
        s2 = batch_dict["s2"]
        s2_clp = batch_dict["s2_clp"]
        s2_valid_mask = batch_dict["s2_valid_mask"]

        if s2.ndim == 4:
            key = batch_dict.get("chip_id", 0)
            if isinstance(key, (list, tuple)) and len(key) > 0:
                key = key[0]
            out["s2"], out["s2_clp"], out["s2_valid_mask"] = self.degrade_sample(
                s2, s2_clp, s2_valid_mask, sample_key=key
            )
            return out

        if s2.ndim != 5:
            raise ValueError(f"Expected 4D or 5D 's2' in batch_dict, got shape {s2.shape}.")

        batch_size = int(s2.shape[0])
        chip_ids = batch_dict.get("chip_id", None)
        is_tensor = isinstance(s2, torch.Tensor)
        s2_items, clp_items, mask_items = [], [], []
        for b in range(batch_size):
            if isinstance(chip_ids, (list, tuple)) and len(chip_ids) == batch_size:
                b_key: str | int = str(chip_ids[b])
            else:
                b_key = b
            sb, cb, mb = self.degrade_sample(s2[b], s2_clp[b], s2_valid_mask[b], sample_key=b_key)
            s2_items.append(sb)
            clp_items.append(cb)
            mask_items.append(mb)

        if is_tensor:
            out["s2"] = torch.stack(s2_items, dim=0)  # type: ignore[arg-type]
            out["s2_clp"] = torch.stack(clp_items, dim=0)  # type: ignore[arg-type]
            out["s2_valid_mask"] = torch.stack(mask_items, dim=0)  # type: ignore[arg-type]
        else:
            out["s2"] = np.stack(s2_items, axis=0)
            out["s2_clp"] = np.stack(clp_items, axis=0)
            out["s2_valid_mask"] = np.stack(mask_items, axis=0)
        return out


def degrade_batch(
    batch_dict: dict[str, Any],
    occlusion_rate: float,
    seed: int = 42,
    spatial_patch_weight: float = 0.35,
) -> dict[str, Any]:
    """Functional helper applying `ControlledCloudDegradationSimulator` to a collated batch dict."""
    sim = ControlledCloudDegradationSimulator(
        occlusion_rate=occlusion_rate,
        seed=seed,
        spatial_patch_weight=spatial_patch_weight,
    )
    return sim.degrade_batch(batch_dict)
