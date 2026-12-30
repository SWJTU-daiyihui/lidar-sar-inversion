"""Canonical sensor specifications, physical constants, and batch schema for BioMassters AGB inversion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ModalityMode = Literal["fusion", "s1_only", "s2_only"]
UncertaintyLossMode = Literal["gaussian_nll", "pinball", "joint"]

# Temporal & spatial grid specifications (BioMassters: 12 monthly composites Sep..Aug at 10 m GSD)
NUM_MONTHS: int = 12
MONTH_NAMES: tuple[str, ...] = (
    "Sep", "Oct", "Nov", "Dec", "Jan", "Feb",
    "Mar", "Apr", "May", "Jun", "Jul", "Aug",
)
CHIP_SIZE_PX: int = 256
PIXEL_RESOLUTION_M: float = 10.0

# Sentinel-1 C-band (5.405 GHz) SAR backscatter sigma^0 in dB
S1_BAND_NAMES: tuple[str, ...] = ("ASC_VV", "ASC_VH", "DSC_VV", "DSC_VH")
S1_NUM_BANDS: int = 4
S1_MISSING_SENTINEL_DB: float = -9000.0  # BioMassters uses -9999.0 for missing orbit passes
S1_MIN_PHYSICAL_DB: float = -45.0
S1_MAX_PHYSICAL_DB: float = 15.0

# Sentinel-2 MSI L2A spectral surface reflectance (DN = reflectance * 10000) + Cloud Probability (CLP %)
S2_SPECTRAL_BAND_NAMES: tuple[str, ...] = (
    "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12",
)
S2_NUM_SPECTRAL_BANDS: int = 10
S2_CLP_BAND_INDEX: int = 10
S2_ALL_BAND_NAMES: tuple[str, ...] = S2_SPECTRAL_BAND_NAMES + ("CLP",)
S2_NUM_RAW_BANDS: int = 11
S2_REFLECTANCE_SCALE: float = 10000.0
S2_CLP_MAX_VALID: float = 100.0  # Values > 100 (e.g. 255) indicate invalid/corrupt CLP -> 100% cloud

# Geodetic 80% central prediction interval normal quantile: Phi^{-1}(0.90)
Z_SCORE_80_CI: float = 1.2815515655446004
QUANTILE_LEVELS: tuple[float, float, float] = (0.10, 0.50, 0.90)

# Standard AGB strata (Mg/ha) for C-band SAR saturation boundary diagnostics
AGB_STRATA_MG_HA: tuple[tuple[float, float, str], ...] = (
    (0.0, 50.0, "0-50"),
    (50.0, 100.0, "50-100"),
    (100.0, 150.0, "100-150"),
    (150.0, 250.0, "150-250"),
    (250.0, float("inf"), ">=250"),
)

# Public subset archive verification (robmarkcole/BioMassters-100 on HuggingFace)
BIOMASSTERS_100_HF_URL: str = (
    "https://huggingface.co/datasets/robmarkcole/BioMassters-100/resolve/main/BioMassters-100.zip"
)
BIOMASSTERS_100_SHA256: str = (
    "49217bff0f803ab1f9b31e336ad8ef2c9c23a1a093d1e8382af5dfdb1fffb70a"
)


@dataclass(frozen=True)
class CloudMaskConfig:
    """Configuration for explicit Sentinel-2 optical cloud masking."""

    pixel_clp_threshold: float = 0.40  # Mask pixels where CLP > 40%
    high_cloud_frame_fraction: float = 0.80  # Drop entire S2 frame if >80% of pixels exceed threshold
    high_cloud_mean_clp: float = 0.70  # Or if frame-wide mean CLP exceeds 70%
