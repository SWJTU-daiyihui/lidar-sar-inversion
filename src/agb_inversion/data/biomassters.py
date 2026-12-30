"""BioMassters GeoTIFF loader, stratified zero-overlap split builder, and synthetic generator."""

from __future__ import annotations

import csv
import math
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .cloud_mask import apply_optical_cloud_mask, compute_s1_valid_mask
from .normalization import TrainOnlyNormalizer
from .schema import (
    CHIP_SIZE_PX,
    CloudMaskConfig,
    NUM_MONTHS,
    S1_MISSING_SENTINEL_DB,
    S1_NUM_BANDS,
    S2_NUM_RAW_BANDS,
    S2_REFLECTANCE_SCALE,
)

_SPATIAL_KEYS: tuple[str, ...] = (
    "s1",
    "s1_valid_mask",
    "s2",
    "s2_clp",
    "s2_valid_mask",
    "agb",
    "agb_valid_mask",
)


def resolve_biomassters_root(root: Path | str) -> Path:
    """Resolve BioMassters archive root directory, handling single-level zip extraction subfolders."""
    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(f"BioMassters root directory does not exist: {base}")

    markers = ("selection.csv", "biomassters_features_metadata.csv", "train_features")
    if any((base / m).exists() for m in markers):
        return base

    nested = base / "BioMassters-100"
    if nested.is_dir() and any((nested / m).exists() for m in markers):
        return nested

    subdirs = [p for p in base.iterdir() if p.is_dir()]
    for sub in subdirs:
        if any((sub / m).exists() for m in markers):
            return sub
    return base


def _read_tif_chw(path: Path, expected_channels: int) -> np.ndarray:
    """Read a single-band or multi-band GeoTIFF into canonical `(C, H, W)` memory layout.

    Handles both channel-first `(C, H, W)` arrays written by `tifffile.imwrite` and
    pixel-interleaved `(H, W, C)` GeoTIFFs written by GDAL/`rasterio`, falling back
    automatically to `rasterio` if a compression codec requires GDAL.
    """
    arr: np.ndarray | None = None
    try:
        arr = np.asarray(tifffile.imread(str(path)))
    except Exception:
        import rasterio

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with rasterio.open(path) as src:
                arr = src.read()

    if expected_channels == 1:
        if arr.ndim == 2:
            return np.ascontiguousarray(arr[np.newaxis, :, :])
        if arr.ndim == 3 and arr.shape[0] == 1:
            return np.ascontiguousarray(arr)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))
        raise ValueError(f"Expected 1-band GeoTIFF at {path}, got shape {arr.shape}.")

    if arr.ndim != 3:
        raise ValueError(
            f"Expected 3D ({expected_channels}, H, W) GeoTIFF at {path}, got shape {arr.shape}."
        )
    if arr.shape[0] == expected_channels and arr.shape[-1] != expected_channels:
        return np.ascontiguousarray(arr)
    if arr.shape[-1] == expected_channels and arr.shape[0] != expected_channels:
        return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))
    if arr.shape[0] == expected_channels:
        return np.ascontiguousarray(arr)
    raise ValueError(
        f"GeoTIFF band count mismatch at {path}: expected {expected_channels} channels, got {arr.shape}."
    )


def _count_missing_s2_on_disk(feat_dir: Path, chip_id: str) -> int:
    missing = 0
    for m in range(NUM_MONTHS):
        if not (feat_dir / f"{chip_id}_S2_{m:02d}.tif").exists():
            missing += 1
    return missing


def _parse_chip_inventory(root: Path) -> tuple[dict[str, int], list[str]]:
    """Return `(official_train_missing_s2_map, official_test_chip_ids)` from metadata CSVs or disk."""
    selection_csv = root / "selection.csv"
    features_csv = root / "biomassters_features_metadata.csv"

    train_missing: dict[str, int] = {}
    test_chips: set[str] = set()

    if selection_csv.exists():
        with selection_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                chip_id = str(row["chip_id"]).strip()
                if not chip_id:
                    continue
                split = str(row.get("split", "train")).strip().lower()
                raw_missing = row.get("missing_s2_months", "")
                if split == "test":
                    test_chips.add(chip_id)
                else:
                    if raw_missing is not None and str(raw_missing).strip() != "":
                        missing = int(float(str(raw_missing).strip()))
                    else:
                        missing = _count_missing_s2_on_disk(root / "train_features", chip_id)
                    train_missing[chip_id] = missing
        return train_missing, sorted(test_chips)

    if features_csv.exists():
        chip_splits: dict[str, str] = {}
        chip_s2_months: dict[str, set[int]] = defaultdict(set)
        with features_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                chip_id = str(row.get("chip_id", "")).strip()
                if not chip_id:
                    continue
                split = str(row.get("split", "train")).strip().lower()
                chip_splits[chip_id] = split
                sat = str(row.get("satellite", "")).strip().upper()
                if sat == "S2":
                    month_val = row.get("month", "")
                    if month_val is not None and str(month_val).strip() != "":
                        try:
                            chip_s2_months[chip_id].add(int(str(month_val).strip()))
                        except ValueError:
                            chip_s2_months[chip_id].add(len(chip_s2_months[chip_id]))
        for chip_id, split in chip_splits.items():
            if split == "test":
                test_chips.add(chip_id)
            else:
                if chip_id in chip_s2_months:
                    train_missing[chip_id] = max(0, NUM_MONTHS - len(chip_s2_months[chip_id]))
                else:
                    train_missing[chip_id] = _count_missing_s2_on_disk(
                        root / "train_features", chip_id
                    )
        return train_missing, sorted(test_chips)

    # Last-resort directory discovery for minimal test fixtures
    train_agbm_dir = root / "train_agbm"
    test_agbm_dir = root / "test_agbm"
    if train_agbm_dir.is_dir():
        for p in sorted(train_agbm_dir.glob("*_agbm.tif")):
            cid = p.name[: -len("_agbm.tif")]
            train_missing[cid] = _count_missing_s2_on_disk(root / "train_features", cid)
    if test_agbm_dir.is_dir():
        for p in sorted(test_agbm_dir.glob("*_agbm.tif")):
            cid = p.name[: -len("_agbm.tif")]
            test_chips.add(cid)

    if not train_missing and not test_chips:
        raise FileNotFoundError(
            f"Could not find selection.csv, biomassters_features_metadata.csv, or agbm dirs in {root}."
        )
    return train_missing, sorted(test_chips)


def build_zero_overlap_splits(
    root: Path | str,
    val_count: int = 16,
    seed: int = 2026,
) -> dict[str, list[str]]:
    """Build deterministic zero-overlap `train` / `val` / `test` chip splits.

    Keeps all official `test` chips in `"test"` and stratifies official `train` chips
    by `missing_s2_months` using largest-remainder quota allocation into `N - val_count`
    `"train"` chips and `val_count` `"val"` chips.
    """
    resolved = resolve_biomassters_root(root)
    train_missing_map, test_ids = _parse_chip_inventory(resolved)

    official_train_ids = sorted(train_missing_map.keys())
    total_train = len(official_train_ids)
    if total_train == 0:
        raise ValueError(f"No official training chips found in {resolved}.")
    if val_count < 0 or val_count >= total_train:
        raise ValueError(
            f"val_count must satisfy 0 <= val_count < {total_train}, got {val_count}."
        )

    # Ensure zero overlap between official train and test sets in metadata
    overlap_official = set(official_train_ids) & set(test_ids)
    if overlap_official:
        raise ValueError(f"Metadata contains overlapping train/test chips: {sorted(overlap_official)}")

    if val_count == 0:
        splits = {"train": official_train_ids, "val": [], "test": sorted(test_ids)}
    else:
        rng = np.random.default_rng(int(seed))
        strata_buckets: dict[int, list[str]] = defaultdict(list)
        for cid in official_train_ids:
            strata_buckets[int(train_missing_map[cid])].append(cid)

        sorted_strata = sorted(strata_buckets.keys())
        shuffled_buckets: dict[int, list[str]] = {}
        quotas: dict[int, int] = {}
        remainders: list[tuple[float, int, int]] = []

        for g in sorted_strata:
            bucket = list(strata_buckets[g])
            perm = rng.permutation(len(bucket))
            shuffled_buckets[g] = [bucket[int(i)] for i in perm]
            exact_q = val_count * (len(bucket) / float(total_train))
            base_q = min(int(math.floor(exact_q)), len(bucket))
            quotas[g] = base_q
            remainders.append((exact_q - base_q, len(bucket), g))

        shortfall = val_count - sum(quotas.values())
        remainders.sort(key=lambda item: (item[0], item[1], -item[2]), reverse=True)
        idx = 0
        while shortfall > 0 and remainders:
            _, _, g = remainders[idx % len(remainders)]
            if quotas[g] < len(shuffled_buckets[g]):
                quotas[g] += 1
                shortfall -= 1
            idx += 1

        train_ids: list[str] = []
        val_ids: list[str] = []
        for g in sorted_strata:
            k_val = quotas[g]
            val_ids.extend(shuffled_buckets[g][:k_val])
            train_ids.extend(shuffled_buckets[g][k_val:])

        splits = {
            "train": sorted(train_ids),
            "val": sorted(val_ids),
            "test": sorted(test_ids),
        }

    train_set = set(splits["train"])
    val_set = set(splits["val"])
    test_set = set(splits["test"])
    assert len(train_set & val_set) == 0, "Split overlap detected between train and val!"
    assert len(train_set & test_set) == 0, "Split overlap detected between train and test!"
    assert len(val_set & test_set) == 0, "Split overlap detected between val and test!"
    assert len(splits["val"]) == val_count
    assert len(splits["train"]) + len(splits["val"]) == total_train
    return splits


def _resolve_chip_dirs(root: Path, chip_id: str, split_dir: str) -> tuple[Path, Path]:
    mode = split_dir.strip().lower()
    candidates: list[tuple[Path, Path]] = []
    if mode in ("train", "val", "train_features"):
        candidates.append((root / "train_features", root / "train_agbm"))
        candidates.append((root / "test_features", root / "test_agbm"))
    elif mode in ("test", "test_features"):
        candidates.append((root / "test_features", root / "test_agbm"))
        candidates.append((root / "train_features", root / "train_agbm"))
    else:
        candidates.append((root / "train_features", root / "train_agbm"))
        candidates.append((root / "test_features", root / "test_agbm"))

    for feat_dir, agbm_dir in candidates:
        if (agbm_dir / f"{chip_id}_agbm.tif").exists() or (
            feat_dir / f"{chip_id}_S1_00.tif"
        ).exists():
            return feat_dir, agbm_dir
        if feat_dir.is_dir() and any(feat_dir.glob(f"{chip_id}_S*.tif")):
            return feat_dir, agbm_dir

    raise FileNotFoundError(
        f"Chip '{chip_id}' not found under train_features/ or test_features/ in {root}."
    )


def load_raw_chip(
    root: Path | str,
    chip_id: str,
    split_dir: str = "auto",
    cloud_cfg: CloudMaskConfig = CloudMaskConfig(),
    require_agb: bool = True,
) -> dict[str, Any]:
    """Load one multi-temporal BioMassters chip and apply physical S1 & S2 cloud masking.

    Returns a dictionary of raw clean `float32` NumPy arrays (unnormalized physical units:
    S1 in `dB`, S2 in surface reflectance `[0, 2]`, and AGB in `Mg/ha`).
    """
    resolved = resolve_biomassters_root(root)
    feat_dir, agbm_dir = _resolve_chip_dirs(resolved, chip_id, split_dir)

    agbm_path = agbm_dir / f"{chip_id}_agbm.tif"
    agb_arr: np.ndarray | None = None
    height = CHIP_SIZE_PX
    width = CHIP_SIZE_PX

    if agbm_path.exists():
        agb_raw = _read_tif_chw(agbm_path, expected_channels=1).astype(np.float32, copy=False)
        _, height, width = agb_raw.shape
        agb_valid = np.isfinite(agb_raw) & (agb_raw >= 0.0)
        agb_arr = np.where(agb_valid, agb_raw, np.float32(0.0)).astype(np.float32, copy=False)
        agb_valid_mask = agb_valid.astype(np.float32)
    elif require_agb:
        raise FileNotFoundError(f"Missing ground-truth AGBM GeoTIFF: {agbm_path}")
    else:
        for p in feat_dir.glob(f"{chip_id}_S*.tif"):
            probe = tifffile.imread(str(p))
            if probe.ndim == 2:
                height, width = probe.shape
            elif probe.shape[0] in (S1_NUM_BANDS, S2_NUM_RAW_BANDS):
                height, width = probe.shape[1], probe.shape[2]
            else:
                height, width = probe.shape[0], probe.shape[1]
            break
        agb_arr = np.zeros((1, height, width), dtype=np.float32)
        agb_valid_mask = np.zeros((1, height, width), dtype=np.float32)

    s1_raw = np.full(
        (NUM_MONTHS, S1_NUM_BANDS, height, width),
        fill_value=np.float32(-9999.0),
        dtype=np.float32,
    )
    for m in range(NUM_MONTHS):
        s1_path = feat_dir / f"{chip_id}_S1_{m:02d}.tif"
        if s1_path.exists():
            s1_raw[m] = _read_tif_chw(s1_path, expected_channels=S1_NUM_BANDS).astype(
                np.float32, copy=False
            )

    clean_s1_db, s1_valid_mask = compute_s1_valid_mask(s1_raw)

    s2_raw = np.zeros((NUM_MONTHS, S2_NUM_RAW_BANDS, height, width), dtype=np.float32)
    month_present = np.zeros((NUM_MONTHS,), dtype=bool)
    for m in range(NUM_MONTHS):
        s2_path = feat_dir / f"{chip_id}_S2_{m:02d}.tif"
        if s2_path.exists():
            s2_raw[m] = _read_tif_chw(s2_path, expected_channels=S2_NUM_RAW_BANDS).astype(
                np.float32, copy=False
            )
            month_present[m] = True

    s2_refl, s2_clp, s2_valid_mask = apply_optical_cloud_mask(s2_raw, month_present, cfg=cloud_cfg)

    return {
        "chip_id": str(chip_id),
        "s1": clean_s1_db,
        "s1_valid_mask": s1_valid_mask,
        "s2": s2_refl,
        "s2_clp": s2_clp,
        "s2_valid_mask": s2_valid_mask,
        "agb": agb_arr,
        "agb_valid_mask": agb_valid_mask,
    }


def preload_raw_chips(
    root: Path | str,
    chip_ids: Sequence[str],
    split_dir: str = "auto",
    cloud_cfg: CloudMaskConfig = CloudMaskConfig(),
    storage_dtype: str = "float32",
) -> list[dict[str, Any]]:
    """Preload a list of BioMassters chips into RAM once (`float32` or `float16` features)."""
    use_fp16 = str(storage_dtype).lower() in ("float16", "fp16", "half")
    samples: list[dict[str, Any]] = []
    for cid in chip_ids:
        raw = load_raw_chip(root, cid, split_dir=split_dir, cloud_cfg=cloud_cfg)
        if use_fp16:
            for key in ("s1", "s1_valid_mask", "s2", "s2_clp", "s2_valid_mask"):
                raw[key] = raw[key].astype(np.float16)
        samples.append(raw)
    return samples


class BioMasstersDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset for multi-temporal Sentinel-1 + Sentinel-2 + Airborne LiDAR AGB chips.

    Supports streaming from disk or zero-I/O RAM preloading (`preloaded_samples` / `preload=True`),
    random spatial sub-cropping (`crop_size`), dihedral $D_4$ spatial augmentations (`random_flip`),
    and leak-free z-score normalization (`normalizer`).
    """

    def __init__(
        self,
        root: Path | str | None = None,
        chip_ids: Sequence[str] | None = None,
        normalizer: TrainOnlyNormalizer | None = None,
        crop_size: int | None = None,
        random_flip: bool = False,
        preloaded_samples: Sequence[dict[str, Any]] | None = None,
        preload: bool = False,
        preload_dtype: str = "float32",
        split_dir: str = "auto",
        cloud_cfg: CloudMaskConfig = CloudMaskConfig(),
    ) -> None:
        self.root: Path | None = resolve_biomassters_root(root) if root is not None else None
        self.normalizer: TrainOnlyNormalizer | None = normalizer
        self.crop_size: int | None = int(crop_size) if crop_size is not None else None
        if self.crop_size is not None and self.crop_size <= 0:
            raise ValueError(f"crop_size must be positive when set, got {crop_size}.")
        self.random_flip: bool = bool(random_flip)
        self.split_dir: str = split_dir
        self.cloud_cfg: CloudMaskConfig = cloud_cfg

        self._preloaded: list[dict[str, Any]] | None = None
        if preloaded_samples is not None:
            self._preloaded = list(preloaded_samples)
            self.chip_ids: list[str] = [str(s["chip_id"]) for s in self._preloaded]
        else:
            if self.root is None or chip_ids is None:
                raise ValueError(
                    "Provide either `preloaded_samples` or both `root` and `chip_ids`."
                )
            self.chip_ids = [str(c) for c in chip_ids]
            if preload:
                self._preloaded = preload_raw_chips(
                    self.root,
                    self.chip_ids,
                    split_dir=self.split_dir,
                    cloud_cfg=self.cloud_cfg,
                    storage_dtype=preload_dtype,
                )

    @property
    def raw_samples(self) -> list[dict[str, Any]] | None:
        """Return preloaded raw samples list if cached in RAM, else `None`."""
        return self._preloaded

    def __len__(self) -> int:
        return len(self.chip_ids)

    def _fetch_raw(self, index: int) -> dict[str, Any]:
        if self._preloaded is not None:
            src = self._preloaded[index]
            out: dict[str, Any] = {"chip_id": str(src["chip_id"])}
            for k in _SPATIAL_KEYS:
                out[k] = np.asarray(src[k], dtype=np.float32)
            return out
        assert self.root is not None
        return load_raw_chip(
            self.root,
            self.chip_ids[index],
            split_dir=self.split_dir,
            cloud_cfg=self.cloud_cfg,
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self._fetch_raw(index)
        _, height, width = sample["agb"].shape

        if self.crop_size is not None and (self.crop_size < height or self.crop_size < width):
            ch = min(self.crop_size, height)
            cw = min(self.crop_size, width)
            top = int(torch.randint(0, height - ch + 1, (1,)).item())
            left = int(torch.randint(0, width - cw + 1, (1,)).item())
            for k in _SPATIAL_KEYS:
                sample[k] = sample[k][..., top : top + ch, left : left + cw]
            height, width = ch, cw

        if self.random_flip:
            do_hflip = bool(torch.randint(0, 2, (1,)).item())
            do_vflip = bool(torch.randint(0, 2, (1,)).item())
            rot_k = int(torch.randint(0, 4, (1,)).item()) if height == width else (
                2 * int(torch.randint(0, 2, (1,)).item())
            )
            if do_hflip or do_vflip or rot_k != 0:
                for k in _SPATIAL_KEYS:
                    arr = sample[k]
                    if do_hflip:
                        arr = np.flip(arr, axis=-1)
                    if do_vflip:
                        arr = np.flip(arr, axis=-2)
                    if rot_k != 0:
                        arr = np.rot90(arr, k=rot_k, axes=(-2, -1))
                    sample[k] = arr

        if self.normalizer is not None:
            sample = self.normalizer.transform_sample(sample)

        tensor_item: dict[str, Any] = {"chip_id": str(sample["chip_id"])}
        for k in _SPATIAL_KEYS:
            arr_f32 = np.ascontiguousarray(sample[k], dtype=np.float32)
            tensor_item[k] = torch.from_numpy(arr_f32)
        return tensor_item


def _upsample_smooth_field(
    rng: np.random.Generator,
    channels: int,
    height: int,
    width: int,
    grids: tuple[int, ...] = (3, 7, 15),
    weights: tuple[float, ...] = (0.55, 0.30, 0.15),
) -> np.ndarray:
    """Synthesize smooth multi-scale spatial fields `(C, H, W)` in sub-millisecond time."""
    acc = torch.zeros((1, channels, height, width), dtype=torch.float32)
    for g, w in zip(grids, weights):
        coarse = torch.from_numpy(rng.standard_normal((1, channels, g, g), dtype=np.float32))
        acc = acc + float(w) * F.interpolate(
            coarse, size=(height, width), mode="bilinear", align_corners=False
        )
    out = acc.squeeze(0).numpy()
    std = np.maximum(out.std(axis=(-2, -1), keepdims=True), 1e-5)
    mean = out.mean(axis=(-2, -1), keepdims=True)
    return ((out - mean) / std).astype(np.float32)


def generate_synthetic_biomassters_samples(
    num_chips: int = 6,
    height: int = 64,
    width: int = 64,
    seed: int = 2026,
    cloud_cfg: CloudMaskConfig = CloudMaskConfig(),
) -> list[dict[str, Any]]:
    """Synthesize physically grounded multi-temporal S1 SAR + S2 MSI + LiDAR AGB chips.

    Models:
    - Spatially correlated boreal forest stands (`0..340 Mg/ha`) with non-forest clearings.
    - C-band (`5.405 GHz`) Water-Cloud SAR backscatter $\\sigma^0$ (dB) exhibiting logarithmic
      saturation above `~140 Mg/ha`, winter dielectric freeze-thaw drops, speckle, and missing
      orbit passes (`-9999.0`).
    - 10-band Sentinel-2 L2A reflectance (`B2..B12`) capturing red-edge/NIR seasonal phenology
      and SWIR high-biomass canopy shadow, paired with realistic `CLP` cloud frames and missing
      boreal winter months (`Nov..Feb`).
    """
    if num_chips <= 0:
        raise ValueError(f"num_chips must be positive, got {num_chips}.")
    rng = np.random.default_rng(int(seed))

    # Month indices 0..11 correspond to Sep..Aug
    months = np.arange(NUM_MONTHS, dtype=np.float32)
    # Growing season factor peaking in Jun/Jul (months 9, 10) and troughing in Jan (month 4)
    phenology = (0.5 - 0.5 * np.cos(2.0 * np.pi * (months + 1.5) / 12.0)).astype(np.float32)
    # Winter freeze dielectric drop peaking in Dec..Feb (months 3, 4, 5)
    winter_freeze = np.exp(-0.5 * ((months - 4.0) / 1.35) ** 2).astype(np.float32)

    # Base clear-sky vegetation & bare-soil spectral endmembers across B2..B12
    soil_spec = np.array(
        [0.055, 0.075, 0.095, 0.125, 0.155, 0.175, 0.195, 0.205, 0.235, 0.195],
        dtype=np.float32,
    )
    canopy_dense_spec = np.array(
        [0.018, 0.032, 0.021, 0.072, 0.185, 0.235, 0.265, 0.280, 0.105, 0.052],
        dtype=np.float32,
    )
    pheno_amp_spec = np.array(
        [-0.004, 0.006, -0.006, 0.015, 0.045, 0.065, 0.075, 0.075, 0.012, 0.005],
        dtype=np.float32,
    )

    samples: list[dict[str, Any]] = []
    for idx in range(num_chips):
        chip_id = f"synth_{idx:04d}"
        stand_field = _upsample_smooth_field(rng, 2, height, width)
        # Non-linear mapping creating ~14% clearings/water (0 Mg/ha), mixed stands, and 300+ cores
        raw_potential = np.maximum(stand_field[0] + 0.65, 0.0)
        agb_2d = np.clip(58.0 * (raw_potential ** 1.68), 0.0, 340.0).astype(np.float32)
        agb = agb_2d[np.newaxis, :, :]
        agb_valid_mask = np.ones((1, height, width), dtype=np.float32)

        # --- Sentinel-1 C-band SAR physics (Water-Cloud saturation above ~140 Mg/ha) ---
        # Saturating volume response + slight orbital incidence angle offset between ASC and DSC
        sat_vv = np.tanh(agb_2d / 125.0)
        sat_vh = np.tanh(agb_2d / 145.0)
        hetero_speckle_scale = (0.70 + 0.45 * (agb_2d / 340.0)).astype(np.float32)

        asc_vv_base = -14.4 + 7.1 * sat_vv + 0.35 * stand_field[1]
        asc_vh_base = -21.4 + 8.5 * sat_vh + 0.30 * stand_field[1]
        dsc_vv_base = -14.8 + 6.9 * sat_vv - 0.25 * stand_field[1]
        dsc_vh_base = -21.8 + 8.3 * sat_vh - 0.20 * stand_field[1]

        base_s1 = np.stack(
            [asc_vv_base, asc_vh_base, dsc_vv_base, dsc_vh_base], axis=0
        )  # (4, H, W)
        freeze_drop = (-1.85 * winter_freeze)[:, np.newaxis, np.newaxis, np.newaxis]
        speckle = rng.standard_normal(
            (NUM_MONTHS, S1_NUM_BANDS, height, width), dtype=np.float32
        ) * hetero_speckle_scale[np.newaxis, np.newaxis, :, :]

        s1_raw = base_s1[np.newaxis, :, :, :] + freeze_drop + speckle
        # Inject missing ascending or descending pass on one winter month (-9999.0 sentinel)
        missing_s1_month = int((idx + 4) % NUM_MONTHS)
        if idx % 2 == 0:
            s1_raw[missing_s1_month, 2:4, :, :] = np.float32(-9999.0)
        else:
            s1_raw[missing_s1_month, 0:2, :, :] = np.float32(-9999.0)

        clean_s1_db, s1_valid_mask = compute_s1_valid_mask(s1_raw)

        # --- Sentinel-2 10-band reflectance + CLP cloud fields ---
        # Optical canopy cover + SWIR canopy shadow (retains sensitivity up to 340 Mg/ha)
        canopy_frac = (1.0 - np.exp(-agb_2d / 95.0)).astype(np.float32)
        swir_shadow = np.exp(-agb_2d / 260.0).astype(np.float32)

        # (10, H, W) spatial reflectance blend
        cf_3d = canopy_frac[np.newaxis, :, :]
        base_refl = (
            (1.0 - cf_3d) * soil_spec[:, np.newaxis, np.newaxis]
            + cf_3d * canopy_dense_spec[:, np.newaxis, np.newaxis]
        )
        # Apply deep-canopy SWIR shadow attenuation in B8/B8A/B11/B12 for high-biomass discrimination
        base_refl[8] *= 0.55 + 0.45 * swir_shadow
        base_refl[9] *= 0.50 + 0.50 * swir_shadow

        seasonal_mod = (
            phenology[:, np.newaxis, np.newaxis, np.newaxis]
            * pheno_amp_spec[np.newaxis, :, np.newaxis, np.newaxis]
            * (0.25 + 0.75 * cf_3d[np.newaxis, :, :, :])
        )
        sensor_noise = (
            rng.standard_normal((NUM_MONTHS, 10, height, width), dtype=np.float32) * np.float32(0.004)
        )
        refl_4d = np.clip(base_refl[np.newaxis, :, :, :] + seasonal_mod + sensor_noise, 0.005, 0.85)
        dn_spec = np.round(refl_4d * S2_REFLECTANCE_SCALE).astype(np.float32)

        # Generate smooth monthly CLP (0..100%), 2 missing winter months, and 1 overcast frame
        cloud_fields = _upsample_smooth_field(rng, NUM_MONTHS, height, width, grids=(3, 6, 12))
        clp_pct = np.clip(22.0 + 24.0 * cloud_fields, 0.0, 100.0).astype(np.float32)
        overcast_month = int((idx + 2) % NUM_MONTHS)
        clp_pct[overcast_month] = np.clip(84.0 + 10.0 * cloud_fields[overcast_month], 70.0, 100.0)
        # Include occasional corrupt CLP=255 pixel
        clp_pct[(idx + 7) % NUM_MONTHS, 0, 0] = 255.0

        month_present = np.ones((NUM_MONTHS,), dtype=bool)
        month_present[3] = False  # Dec dark winter gap
        month_present[4] = False  # Jan dark winter gap

        s2_raw = np.concatenate([dn_spec, clp_pct[:, np.newaxis, :, :]], axis=1)
        s2_refl, s2_clp, s2_valid_mask = apply_optical_cloud_mask(
            s2_raw, month_present, cfg=cloud_cfg
        )

        samples.append(
            {
                "chip_id": chip_id,
                "s1": clean_s1_db,
                "s1_valid_mask": s1_valid_mask,
                "s2": s2_refl,
                "s2_clp": s2_clp,
                "s2_valid_mask": s2_valid_mask,
                "agb": agb,
                "agb_valid_mask": agb_valid_mask,
            }
        )

    return samples


class SyntheticBioMasstersDataset(BioMasstersDataset):
    """Zero-disk in-memory synthetic dataset sharing the exact `BioMasstersDataset` schema."""

    def __init__(
        self,
        num_chips: int = 6,
        height: int = 64,
        width: int = 64,
        seed: int = 2026,
        normalizer: TrainOnlyNormalizer | None = None,
        crop_size: int | None = None,
        random_flip: bool = False,
        cloud_cfg: CloudMaskConfig = CloudMaskConfig(),
        samples: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        generated = (
            list(samples)
            if samples is not None
            else generate_synthetic_biomassters_samples(
                num_chips=num_chips,
                height=height,
                width=width,
                seed=seed,
                cloud_cfg=cloud_cfg,
            )
        )
        super().__init__(
            root=None,
            chip_ids=None,
            normalizer=normalizer,
            crop_size=crop_size,
            random_flip=random_flip,
            preloaded_samples=generated,
            cloud_cfg=cloud_cfg,
        )
