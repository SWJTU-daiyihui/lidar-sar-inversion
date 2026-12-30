"""Streaming train-only channel-wise normalizer with strict valid-pixel masking and zero leakage."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import torch

from .schema import S1_NUM_BANDS, S2_NUM_SPECTRAL_BANDS

_MIN_STD: float = 1e-6


def _as_float64_numpy(arr: np.ndarray | torch.Tensor) -> np.ndarray:
    """Convert a NumPy array or PyTorch tensor to a float64 NumPy view/copy on CPU."""
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(arr, dtype=np.float64)


def _update_chan_moments(
    count_a: float,
    mean_a: float,
    m2_a: float,
    values_b: np.ndarray,
) -> tuple[float, float, float]:
    """Numerically stable parallel Welford/Chan online update for count, mean, and M2."""
    count_b = float(values_b.size)
    if count_b == 0.0:
        return count_a, mean_a, m2_a
    mean_b = float(values_b.mean(dtype=np.float64))
    diff_b = values_b - mean_b
    m2_b = float(np.dot(diff_b, diff_b))
    if count_a == 0.0:
        return count_b, mean_b, m2_b
    count_total = count_a + count_b
    delta = mean_b - mean_a
    mean_total = mean_a + delta * (count_b / count_total)
    m2_total = m2_a + m2_b + (delta * delta) * (count_a * count_b / count_total)
    return count_total, mean_total, m2_total


class TrainOnlyNormalizer:
    """Channel-wise z-score normalizer fitted strictly on unmasked training pixels.

    Invalid/masked positions (`valid_mask <= 0.5`) are completely excluded during
    `fit_streaming` and explicitly forced to `0.0` during `transform_*`, preventing
    sentinel values (`-9999.0`) or cloudy reflectance pixels from corrupting feature
    statistics or leaking across train/val/test splits.
    """

    def __init__(self) -> None:
        self.is_fitted: bool = False
        self.s1_mean: np.ndarray = np.zeros((S1_NUM_BANDS,), dtype=np.float32)
        self.s1_std: np.ndarray = np.ones((S1_NUM_BANDS,), dtype=np.float32)
        self.s2_mean: np.ndarray = np.zeros((S2_NUM_SPECTRAL_BANDS,), dtype=np.float32)
        self.s2_std: np.ndarray = np.ones((S2_NUM_SPECTRAL_BANDS,), dtype=np.float32)
        self.num_train_chips: int = 0
        self.s1_valid_pixel_count: int = 0
        self.s2_valid_pixel_count: int = 0

    def fit_streaming(self, samples: Iterable[dict[str, Any]]) -> TrainOnlyNormalizer:
        """Fit exact float64 per-channel mean and std strictly over valid training pixels.

        Args:
            samples: Iterable of training sample dictionaries containing `"s1"`,
                `"s1_valid_mask"`, `"s2"`, and `"s2_valid_mask"` with shape `(..., C, H, W)`.

        Returns:
            `self` (fitted normalizer instance).

        Raises:
            ValueError: If `samples` is empty or contains zero valid S1 or S2 pixels.
        """
        s1_counts = np.zeros((S1_NUM_BANDS,), dtype=np.float64)
        s1_means = np.zeros((S1_NUM_BANDS,), dtype=np.float64)
        s1_m2s = np.zeros((S1_NUM_BANDS,), dtype=np.float64)

        s2_counts = np.zeros((S2_NUM_SPECTRAL_BANDS,), dtype=np.float64)
        s2_means = np.zeros((S2_NUM_SPECTRAL_BANDS,), dtype=np.float64)
        s2_m2s = np.zeros((S2_NUM_SPECTRAL_BANDS,), dtype=np.float64)

        num_chips = 0
        s2_valid_obs_total = 0

        for sample in samples:
            num_chips += 1
            s1 = _as_float64_numpy(sample["s1"])
            s1_mask = _as_float64_numpy(sample["s1_valid_mask"])
            s2 = _as_float64_numpy(sample["s2"])
            s2_mask = _as_float64_numpy(sample["s2_valid_mask"])

            if s1.ndim < 3 or s1.shape[-3] != S1_NUM_BANDS:
                raise ValueError(
                    f"Expected s1 shape (..., {S1_NUM_BANDS}, H, W), got {s1.shape}."
                )
            if s2.ndim < 3 or s2.shape[-3] != S2_NUM_SPECTRAL_BANDS:
                raise ValueError(
                    f"Expected s2 shape (..., {S2_NUM_SPECTRAL_BANDS}, H, W), got {s2.shape}."
                )

            s1_mask_b = np.broadcast_to(s1_mask > 0.5, s1.shape)
            for c in range(S1_NUM_BANDS):
                chan = np.take(s1, c, axis=-3)
                chan_valid = np.take(s1_mask_b, c, axis=-3) & np.isfinite(chan)
                if np.any(chan_valid):
                    vals = chan[chan_valid]
                    s1_counts[c], s1_means[c], s1_m2s[c] = _update_chan_moments(
                        s1_counts[c], s1_means[c], s1_m2s[c], vals
                    )

            if s2_mask.shape[-3] == 1:
                s2_obs_valid = np.take(s2_mask > 0.5, 0, axis=-3)
                s2_valid_obs_total += int(s2_obs_valid.sum())
            else:
                s2_valid_obs_total += int(np.any(s2_mask > 0.5, axis=-3).sum())

            s2_mask_b = np.broadcast_to(s2_mask > 0.5, s2.shape)
            for c in range(S2_NUM_SPECTRAL_BANDS):
                chan = np.take(s2, c, axis=-3)
                chan_valid = np.take(s2_mask_b, c, axis=-3) & np.isfinite(chan)
                if np.any(chan_valid):
                    vals = chan[chan_valid]
                    s2_counts[c], s2_means[c], s2_m2s[c] = _update_chan_moments(
                        s2_counts[c], s2_means[c], s2_m2s[c], vals
                    )

        if num_chips == 0:
            raise ValueError("Cannot fit TrainOnlyNormalizer on an empty sample iterable.")
        if float(s1_counts.sum()) <= 0.0:
            raise ValueError("Cannot fit TrainOnlyNormalizer: zero valid Sentinel-1 pixels found.")
        if float(s2_counts.sum()) <= 0.0:
            raise ValueError("Cannot fit TrainOnlyNormalizer: zero valid Sentinel-2 pixels found.")

        s1_mean_out = np.zeros((S1_NUM_BANDS,), dtype=np.float64)
        s1_std_out = np.ones((S1_NUM_BANDS,), dtype=np.float64)
        for c in range(S1_NUM_BANDS):
            if s1_counts[c] > 0.0:
                s1_mean_out[c] = s1_means[c]
                var = max(s1_m2s[c] / s1_counts[c], 0.0)
                s1_std_out[c] = max(float(np.sqrt(var)), _MIN_STD)

        s2_mean_out = np.zeros((S2_NUM_SPECTRAL_BANDS,), dtype=np.float64)
        s2_std_out = np.ones((S2_NUM_SPECTRAL_BANDS,), dtype=np.float64)
        for c in range(S2_NUM_SPECTRAL_BANDS):
            if s2_counts[c] > 0.0:
                s2_mean_out[c] = s2_means[c]
                var = max(s2_m2s[c] / s2_counts[c], 0.0)
                s2_std_out[c] = max(float(np.sqrt(var)), _MIN_STD)

        self.s1_mean = s1_mean_out.astype(np.float32)
        self.s1_std = s1_std_out.astype(np.float32)
        self.s2_mean = s2_mean_out.astype(np.float32)
        self.s2_std = s2_std_out.astype(np.float32)
        self.num_train_chips = int(num_chips)
        self.s1_valid_pixel_count = int(round(float(s1_counts.sum())))
        self.s2_valid_pixel_count = int(s2_valid_obs_total)
        self.is_fitted = True
        return self

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError(
                "TrainOnlyNormalizer is not fitted. Call fit_streaming(train_samples) first."
            )

    @staticmethod
    def _normalize_array_or_tensor(
        x: np.ndarray | torch.Tensor,
        valid_mask: np.ndarray | torch.Tensor,
        mean_1d: np.ndarray,
        std_1d: np.ndarray,
    ) -> np.ndarray | torch.Tensor:
        num_channels = int(mean_1d.shape[0])
        if x.ndim < 3 or x.shape[-3] != num_channels:
            raise ValueError(f"Expected input shape (..., {num_channels}, H, W), got {x.shape}.")

        if isinstance(x, torch.Tensor):
            dtype = x.dtype if x.is_floating_point() else torch.float32
            x_t = x.to(dtype=dtype)
            if isinstance(valid_mask, torch.Tensor):
                mask_t = valid_mask.to(device=x_t.device)
            else:
                mask_t = torch.as_tensor(valid_mask, device=x_t.device)
            valid = (mask_t > 0.5).expand_as(x_t)
            mean_t = torch.as_tensor(mean_1d, dtype=dtype, device=x_t.device).view(
                num_channels, 1, 1
            )
            std_t = torch.as_tensor(std_1d, dtype=dtype, device=x_t.device).view(
                num_channels, 1, 1
            )
            safe_x = torch.where(valid, x_t, torch.zeros_like(x_t))
            normed = (safe_x - mean_t) / std_t
            return torch.where(valid, normed, torch.zeros_like(normed))

        out_dtype = np.float64 if np.asarray(x).dtype == np.float64 else np.float32
        x_np = np.asarray(x, dtype=out_dtype)
        mask_np = (
            valid_mask.detach().cpu().numpy()
            if isinstance(valid_mask, torch.Tensor)
            else np.asarray(valid_mask)
        )
        valid_np = np.broadcast_to(mask_np > 0.5, x_np.shape)
        mean_np = mean_1d.astype(out_dtype).reshape(num_channels, 1, 1)
        std_np = np.maximum(std_1d.astype(out_dtype), _MIN_STD).reshape(num_channels, 1, 1)
        safe_np = np.where(valid_np, x_np, out_dtype(0.0))
        normed_np = (safe_np - mean_np) / std_np
        return np.where(valid_np, normed_np, out_dtype(0.0)).astype(out_dtype, copy=False)

    def transform_s1(
        self,
        s1_db: np.ndarray | torch.Tensor,
        s1_valid_mask: np.ndarray | torch.Tensor,
    ) -> np.ndarray | torch.Tensor:
        """Z-score normalize Sentinel-1 dB channels and force invalid positions to `0.0`."""
        self._check_fitted()
        return self._normalize_array_or_tensor(s1_db, s1_valid_mask, self.s1_mean, self.s1_std)

    def transform_s2(
        self,
        s2_refl: np.ndarray | torch.Tensor,
        s2_valid_mask: np.ndarray | torch.Tensor,
    ) -> np.ndarray | torch.Tensor:
        """Z-score normalize Sentinel-2 spectral channels and force cloudy/missing pixels to `0.0`."""
        self._check_fitted()
        return self._normalize_array_or_tensor(s2_refl, s2_valid_mask, self.s2_mean, self.s2_std)

    def transform_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Return a new sample dict with normalized `"s1"` and `"s2"` arrays/tensors."""
        self._check_fitted()
        out = dict(sample)
        if "s1" in out and "s1_valid_mask" in out:
            out["s1"] = self.transform_s1(out["s1"], out["s1_valid_mask"])
        if "s2" in out and "s2_valid_mask" in out:
            out["s2"] = self.transform_s2(out["s2"], out["s2_valid_mask"])
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalizer state into a JSON-compatible dictionary."""
        return {
            "is_fitted": bool(self.is_fitted),
            "s1_mean": [float(v) for v in self.s1_mean.tolist()],
            "s1_std": [float(v) for v in self.s1_std.tolist()],
            "s2_mean": [float(v) for v in self.s2_mean.tolist()],
            "s2_std": [float(v) for v in self.s2_std.tolist()],
            "num_train_chips": int(self.num_train_chips),
            "s1_valid_pixel_count": int(self.s1_valid_pixel_count),
            "s2_valid_pixel_count": int(self.s2_valid_pixel_count),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrainOnlyNormalizer:
        """Reconstruct a `TrainOnlyNormalizer` from `to_dict()` output."""
        inst = cls()
        inst.is_fitted = bool(d.get("is_fitted", False))
        s1_mean = np.asarray(d["s1_mean"], dtype=np.float32)
        s1_std = np.maximum(np.asarray(d["s1_std"], dtype=np.float32), _MIN_STD)
        s2_mean = np.asarray(d["s2_mean"], dtype=np.float32)
        s2_std = np.maximum(np.asarray(d["s2_std"], dtype=np.float32), _MIN_STD)

        if s1_mean.shape != (S1_NUM_BANDS,) or s1_std.shape != (S1_NUM_BANDS,):
            raise ValueError(
                f"Invalid S1 stats shape in normalizer dict: {s1_mean.shape}, {s1_std.shape}."
            )
        if s2_mean.shape != (S2_NUM_SPECTRAL_BANDS,) or s2_std.shape != (S2_NUM_SPECTRAL_BANDS,):
            raise ValueError(
                f"Invalid S2 stats shape in normalizer dict: {s2_mean.shape}, {s2_std.shape}."
            )

        inst.s1_mean = s1_mean
        inst.s1_std = s1_std
        inst.s2_mean = s2_mean
        inst.s2_std = s2_std
        inst.num_train_chips = int(d.get("num_train_chips", 0))
        inst.s1_valid_pixel_count = int(d.get("s1_valid_pixel_count", 0))
        inst.s2_valid_pixel_count = int(d.get("s2_valid_pixel_count", 0))
        return inst
