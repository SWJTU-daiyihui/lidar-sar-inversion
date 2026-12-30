"""Reproducible Colab Tesla T4 GPU multi-modal AGB training, ablation, and cloud-sweep driver.

Trains three controlled architectures under identical splits, parameter budget, and optimizer schedule:
  (A) `s1_only`: All-weather Sentinel-1 C-band SAR baseline + high-biomass saturation diagnostics.
  (B) `s2_only`: Pure Sentinel-2 MSI optical model + controlled cloud degradation curve.
  (C) `s1_s2_fusion`: Dual-stream temporal attention + reliability-gated SAR/Optical fusion with
      joint Heteroscedastic Gaussian NLL & non-crossing Quantile Pinball uncertainty heads.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import ssl
import sys
import time
from typing import Any, Iterator, Sequence
import urllib.request
import zipfile

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for p in (SRC, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agb_inversion.data import (  # noqa: E402
    AGB_STRATA_MG_HA,
    BIOMASSTERS_100_HF_URL,
    BIOMASSTERS_100_SHA256,
    BioMasstersDataset,
    ModalityMode,
    PIXEL_RESOLUTION_M,
    TrainOnlyNormalizer,
    build_zero_overlap_splits,
    load_raw_chip,
    preload_raw_chips,
    resolve_biomassters_root,
)
from agb_inversion.engine import (  # noqa: E402
    TrainConfig,
    apply_calibration_scales,
    evaluate_model,
    predict_dataset_outputs,
    resolve_device,
    run_cloud_degradation_sweep,
    set_reproducible_seed,
    train_agb_model,
)
from agb_inversion.models import CrossModalAGBFusionConfig, CrossModalAGBFusionNet  # noqa: E402
from render_quad_figure import render_quad_figure  # noqa: E402

OCCLUSION_SWEEP_RATES: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 0.90, 1.0)


def _compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_biomassters_100_archive(
    data_root: Path,
    *,
    url: str = BIOMASSTERS_100_HF_URL,
    expected_sha256: str = BIOMASSTERS_100_SHA256,
) -> Path:
    """Download, verify SHA-256, and extract `BioMassters-100.zip` if not already present."""
    data_root.mkdir(parents=True, exist_ok=True)
    try:
        resolved = resolve_biomassters_root(data_root)
        if any((resolved / m).exists() for m in ("selection.csv", "train_features", "test_features")):
            print(f"[Data] Found existing BioMassters dataset at {resolved}", flush=True)
            return resolved
    except FileNotFoundError:
        pass

    zip_path = data_root / "BioMassters-100.zip"
    if zip_path.is_file():
        digest = _compute_sha256(zip_path)
        if digest.lower() != expected_sha256.lower():
            print(f"[Data] Cached zip SHA-256 mismatch ({digest}); re-downloading...", flush=True)
            zip_path.unlink()

    if not zip_path.is_file():
        print(f"[Data] Downloading BioMassters-100 from {url} ...", flush=True)
        t0 = time.perf_counter()
        req = urllib.request.Request(url, headers={"User-Agent": "lidar-sar-inversion/0.1"})
        try:
            import certifi

            ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        except Exception:
            ssl_ctx = None
        with urllib.request.urlopen(req, context=ssl_ctx) as resp, zip_path.open("wb") as out_f:
            while True:
                buf = resp.read(8 * 1024 * 1024)
                if not buf:
                    break
                out_f.write(buf)
        mb = zip_path.stat().st_size / (1024.0 ** 2)
        print(f"[Data] Downloaded {mb:.1f} MB in {time.perf_counter() - t0:.1f}s", flush=True)

    digest = _compute_sha256(zip_path)
    if digest.lower() != expected_sha256.lower():
        raise RuntimeError(
            f"SHA-256 verification failed for {zip_path}: expected {expected_sha256}, got {digest}"
        )
    print(f"[Data] Verified SHA-256: {digest}", flush=True)

    print(f"[Data] Extracting {zip_path.name} into {data_root} ...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_root)

    return resolve_biomassters_root(data_root)


def _summarize_raw_split(samples: list[dict[str, Any]], root: Path, split_dir: str) -> dict[str, Any]:
    agb_vals: list[np.ndarray] = []
    s2_clear_fracs: list[float] = []
    s1_valid_fracs: list[float] = []
    missing_s2_counts: list[int] = []

    feat_sub = "test_features" if split_dir == "test" else "train_features"
    feat_dir = root / feat_sub

    for s in samples:
        cid = str(s["chip_id"])
        vm = s["agb_valid_mask"] > 0.5
        if np.any(vm):
            agb_vals.append(np.asarray(s["agb"], dtype=np.float32)[vm])
        s2_clear_fracs.append(float(np.mean(np.asarray(s["s2_valid_mask"], dtype=np.float32) > 0.5)))
        s1_valid_fracs.append(float(np.mean(np.asarray(s["s1_valid_mask"], dtype=np.float32) > 0.5)))
        if feat_dir.is_dir():
            missing = sum(
                1 for m in range(12) if not (feat_dir / f"{cid}_S2_{m:02d}.tif").exists()
            )
            missing_s2_counts.append(missing)

    all_agb = np.concatenate(agb_vals, axis=0) if agb_vals else np.zeros((0,), dtype=np.float32)
    n_px = int(all_agb.size)
    strata_summary = []
    for lo, hi, label in AGB_STRATA_MG_HA:
        cnt = int(np.sum((all_agb >= lo) & (all_agb < hi))) if n_px > 0 else 0
        strata_summary.append(
            {
                "stratum": label,
                "pixel_count": cnt,
                "pixel_fraction": round(float(cnt / max(n_px, 1)), 5),
            }
        )

    return {
        "num_chips": len(samples),
        "chip_ids": [str(s["chip_id"]) for s in samples],
        "num_valid_pixels": n_px,
        "area_ha_at_10m_gsd": round(n_px * (PIXEL_RESOLUTION_M ** 2) / 10_000.0, 2),
        "agb_distribution_mg_ha": (
            {
                "mean": round(float(np.mean(all_agb)), 3),
                "std": round(float(np.std(all_agb)), 3),
                "min": round(float(np.min(all_agb)), 3),
                "p25": round(float(np.percentile(all_agb, 25)), 3),
                "p50": round(float(np.percentile(all_agb, 50)), 3),
                "p75": round(float(np.percentile(all_agb, 75)), 3),
                "p90": round(float(np.percentile(all_agb, 90)), 3),
                "p99": round(float(np.percentile(all_agb, 99)), 3),
                "max": round(float(np.max(all_agb)), 3),
            }
            if n_px > 0
            else {}
        ),
        "agb_strata": strata_summary,
        "mean_s2_clear_pixel_fraction": round(float(np.mean(s2_clear_fracs)) if s2_clear_fracs else 0.0, 4),
        "mean_s1_valid_pixel_fraction": round(float(np.mean(s1_valid_fracs)) if s1_valid_fracs else 0.0, 4),
        "native_missing_s2_months": (
            {
                "mean": round(float(np.mean(missing_s2_counts)), 2),
                "min": int(min(missing_s2_counts)),
                "max": int(max(missing_s2_counts)),
            }
            if missing_s2_counts
            else None
        ),
    }


_CACHE_SPATIAL_KEYS: tuple[str, ...] = (
    "s1",
    "s1_valid_mask",
    "s2",
    "s2_clp",
    "s2_valid_mask",
    "agb",
    "agb_valid_mask",
)
_FP16_FEAT_KEYS: tuple[str, ...] = ("s1", "s1_valid_mask", "s2", "s2_clp", "s2_valid_mask")


def _write_fp16_chip_cache(raw_chip: dict[str, Any], cache_path: Path) -> None:
    payload: dict[str, torch.Tensor] = {}
    for k in _FP16_FEAT_KEYS:
        payload[k] = torch.from_numpy(np.ascontiguousarray(raw_chip[k], dtype=np.float16))
    for k in ("agb", "agb_valid_mask"):
        payload[k] = torch.from_numpy(np.ascontiguousarray(raw_chip[k], dtype=np.float32))
    torch.save(payload, cache_path)


def _prepare_low_ram_split_and_cache(
    root: Path,
    chip_ids: Sequence[str],
    *,
    split_tag: str,
    split_dir: str,
    cache_dir: Path,
    fit_normalizer: TrainOnlyNormalizer | None = None,
) -> tuple[list[tuple[str, Path]], dict[str, Any]]:
    """Stream chips one-by-one (<100 MB RAM), optionally fit `TrainOnlyNormalizer` on float32, and write fp16 `.pt` cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    agb_vals: list[np.ndarray] = []
    s2_clear_fracs: list[float] = []
    s1_valid_fracs: list[float] = []
    missing_s2_counts: list[int] = []
    entries: list[tuple[str, Path]] = []

    feat_sub = "test_features" if split_dir == "test" else "train_features"
    feat_dir = root / feat_sub

    def _stream_samples() -> Iterator[dict[str, Any]]:
        for cid in chip_ids:
            s = load_raw_chip(root, cid, split_dir=split_dir)
            vm = s["agb_valid_mask"] > 0.5
            if np.any(vm):
                agb_vals.append(np.asarray(s["agb"], dtype=np.float32)[vm].copy())
            s2_clear_fracs.append(float(np.mean(np.asarray(s["s2_valid_mask"], dtype=np.float32) > 0.5)))
            s1_valid_fracs.append(float(np.mean(np.asarray(s["s1_valid_mask"], dtype=np.float32) > 0.5)))
            if feat_dir.is_dir():
                missing = sum(
                    1 for m in range(12) if not (feat_dir / f"{cid}_S2_{m:02d}.tif").exists()
                )
                missing_s2_counts.append(missing)

            cpath = cache_dir / f"{split_tag}_{cid}.pt"
            if not cpath.is_file():
                _write_fp16_chip_cache(s, cpath)
            entries.append((str(cid), cpath))
            yield s

    if fit_normalizer is not None:
        fit_normalizer.fit_streaming(_stream_samples())
    else:
        for _ in _stream_samples():
            pass

    all_agb = np.concatenate(agb_vals, axis=0) if agb_vals else np.zeros((0,), dtype=np.float32)
    n_px = int(all_agb.size)
    strata_summary = []
    for lo, hi, label in AGB_STRATA_MG_HA:
        cnt = int(np.sum((all_agb >= lo) & (all_agb < hi))) if n_px > 0 else 0
        strata_summary.append(
            {
                "stratum": label,
                "pixel_count": cnt,
                "pixel_fraction": round(float(cnt / max(n_px, 1)), 5),
            }
        )

    summary = {
        "num_chips": len(chip_ids),
        "chip_ids": [str(c) for c in chip_ids],
        "num_valid_pixels": n_px,
        "area_ha_at_10m_gsd": round(n_px * (PIXEL_RESOLUTION_M ** 2) / 10_000.0, 2),
        "agb_distribution_mg_ha": (
            {
                "mean": round(float(np.mean(all_agb)), 3),
                "std": round(float(np.std(all_agb)), 3),
                "min": round(float(np.min(all_agb)), 3),
                "p25": round(float(np.percentile(all_agb, 25)), 3),
                "p50": round(float(np.percentile(all_agb, 50)), 3),
                "p75": round(float(np.percentile(all_agb, 75)), 3),
                "p90": round(float(np.percentile(all_agb, 90)), 3),
                "p99": round(float(np.percentile(all_agb, 99)), 3),
                "max": round(float(np.max(all_agb)), 3),
            }
            if n_px > 0
            else {}
        ),
        "agb_strata": strata_summary,
        "mean_s2_clear_pixel_fraction": round(float(np.mean(s2_clear_fracs)) if s2_clear_fracs else 0.0, 4),
        "mean_s1_valid_pixel_fraction": round(float(np.mean(s1_valid_fracs)) if s1_valid_fracs else 0.0, 4),
        "native_missing_s2_months": (
            {
                "mean": round(float(np.mean(missing_s2_counts)), 2),
                "min": int(min(missing_s2_counts)),
                "max": int(max(missing_s2_counts)),
            }
            if missing_s2_counts
            else None
        ),
    }
    return entries, summary


class _DiskCachedFp16Dataset(Dataset[dict[str, Any]]):
    """Low-RAM (<1.2 GB RSS) NVMe disk-cached fp16 dataset with identical crop/D4/normalization semantics."""

    def __init__(
        self,
        entries: Sequence[tuple[str, Path]],
        *,
        normalizer: TrainOnlyNormalizer | None = None,
        crop_size: int | None = None,
        random_flip: bool = False,
    ) -> None:
        self.entries: list[tuple[str, Path]] = list(entries)
        self.chip_ids: list[str] = [cid for cid, _ in self.entries]
        self.normalizer = normalizer
        self.crop_size = int(crop_size) if crop_size is not None else None
        self.random_flip = bool(random_flip)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, Any]:
        cid, pt_path = self.entries[index]
        cached: dict[str, torch.Tensor] = torch.load(pt_path, map_location="cpu", weights_only=True)
        _, height, width = cached["agb"].shape

        if self.crop_size is not None and (self.crop_size < height or self.crop_size < width):
            ch = min(self.crop_size, height)
            cw = min(self.crop_size, width)
            top = int(torch.randint(0, height - ch + 1, (1,)).item())
            left = int(torch.randint(0, width - cw + 1, (1,)).item())
            cropped = {
                k: cached[k][..., top : top + ch, left : left + cw] for k in _CACHE_SPATIAL_KEYS
            }
            height, width = ch, cw
        else:
            cropped = {k: cached[k] for k in _CACHE_SPATIAL_KEYS}

        del cached
        sample: dict[str, Any] = {
            "chip_id": str(cid),
            **{k: cropped[k].to(dtype=torch.float32).numpy() for k in _CACHE_SPATIAL_KEYS},
        }
        del cropped

        if self.random_flip:
            do_hflip = bool(torch.randint(0, 2, (1,)).item())
            do_vflip = bool(torch.randint(0, 2, (1,)).item())
            rot_k = int(torch.randint(0, 4, (1,)).item()) if height == width else (
                2 * int(torch.randint(0, 2, (1,)).item())
            )
            if do_hflip or do_vflip or rot_k != 0:
                for k in _CACHE_SPATIAL_KEYS:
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
        for k in _CACHE_SPATIAL_KEYS:
            tensor_item[k] = torch.from_numpy(np.ascontiguousarray(sample[k], dtype=np.float32))
        return tensor_item


@torch.no_grad()
def _measure_full_chip_latency_ms(
    model: CrossModalAGBFusionNet,
    test_loader: DataLoader[Any],
    modality_mode: ModalityMode,
    device: torch.device,
) -> float:
    model.eval()
    sample_batch = next(iter(test_loader))
    one_chip = {
        k: sample_batch[k][:1].to(device)
        for k in ("s1", "s1_valid_mask", "s2", "s2_clp", "s2_valid_mask")
    }
    # Warmup
    for _ in range(2):
        _ = model.forward_batch(one_chip, mode=modality_mode)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    n_runs = 8 if device.type == "cuda" else 2
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = model.forward_batch(one_chip, mode=modality_mode)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return float((time.perf_counter() - t0) * 1000.0 / n_runs)


def _select_representative_showcase_chip(
    agb_stack: np.ndarray,
    valid_stack: np.ndarray,
    chip_ids: list[str],
) -> int:
    """Pick the held-out test chip with richest physical forest stand diversity (clearings through 250+ Mg/ha).

    Selection is strictly prediction-blind (uses ground-truth LiDAR `agb_stack` only) and uses robust
    canopy spread while penalizing extreme >800 Mg/ha single-pixel LiDAR sensor spikes.
    """
    best_idx = 0
    best_score = -1e9
    for i in range(len(chip_ids)):
        vm = valid_stack[i, 0] > 0.5
        if not np.any(vm):
            continue
        vals = agb_stack[i, 0][vm]
        robust_std = float(np.std(np.clip(vals, 0.0, 500.0)))
        p95_val = float(np.percentile(vals, 95))
        p10_val = float(np.percentile(vals, 10))
        max_val = float(np.max(vals))
        high_frac = float(np.mean(vals >= 150.0))
        low_frac = float(np.mean(vals <= 40.0))
        diversity_bonus = 40.0 * min(high_frac, 0.25) + 25.0 * min(low_frac, 0.25)
        spike_penalty = 200.0 if max_val > 800.0 else 0.0
        score = robust_std + 0.35 * min(p95_val - p10_val, 350.0) + diversity_bonus - spike_penalty
        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx


def _build_saturation_comparison_table(
    ablation_test_metrics: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    s1_strata = {r["stratum"]: r for r in ablation_test_metrics["s1_only"]["stratified_agb"]}
    s2_strata = {r["stratum"]: r for r in ablation_test_metrics["s2_only"]["stratified_agb"]}
    fu_strata = {r["stratum"]: r for r in ablation_test_metrics["s1_s2_fusion"]["stratified_agb"]}

    rows: list[dict[str, Any]] = []
    for _, _, label in AGB_STRATA_MG_HA:
        r_s1 = s1_strata[label]
        r_s2 = s2_strata[label]
        r_fu = fu_strata[label]
        s1_rmse = float(r_s1["rmse_mg_ha"])
        fu_rmse = float(r_fu["rmse_mg_ha"])
        rows.append(
            {
                "stratum_mg_ha": label,
                "pixel_count": int(r_fu["pixel_count"]),
                "pixel_fraction": round(float(r_fu["pixel_fraction"]), 5),
                "s1_only_rmse_mg_ha": round(s1_rmse, 3),
                "s1_only_bias_mg_ha": round(float(r_s1["bias_mg_ha"]), 3),
                "s2_only_rmse_mg_ha": round(float(r_s2["rmse_mg_ha"]), 3),
                "s2_only_bias_mg_ha": round(float(r_s2["bias_mg_ha"]), 3),
                "s1_s2_fusion_rmse_mg_ha": round(fu_rmse, 3),
                "s1_s2_fusion_bias_mg_ha": round(float(r_fu["bias_mg_ha"]), 3),
                "fusion_gain_over_s1_mg_ha": round(s1_rmse - fu_rmse, 3),
            }
        )
    return rows


def run_ablation_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    t_pipeline_start = time.perf_counter()
    set_reproducible_seed(args.seed)
    dev = resolve_device(args.device)

    hw_info: dict[str, Any] = {
        "device": str(dev),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    if dev.type == "cuda":
        props = torch.cuda.get_device_properties(dev)
        hw_info["gpu_name"] = torch.cuda.get_device_name(dev)
        hw_info["gpu_total_vram_gb"] = round(props.total_memory / (1024.0 ** 3), 2)
        print(f"[Hardware] {hw_info['gpu_name']} ({hw_info['gpu_total_vram_gb']} GB VRAM)", flush=True)
    else:
        print(f"[Hardware] Running on {dev}", flush=True)

    if args.skip_download:
        resolved_root = resolve_biomassters_root(args.data_root)
    else:
        resolved_root = ensure_biomassters_100_archive(args.data_root)

    splits = build_zero_overlap_splits(resolved_root, val_count=args.val_count, seed=args.seed)
    print(
        f"[Splits] Zero-overlap split built: train={len(splits['train'])} | "
        f"val={len(splits['val'])} | test={len(splits['test'])}",
        flush=True,
    )

    t_preload = time.perf_counter()
    out_dir = Path(args.out_dir)
    weights_dir = out_dir / "weights"
    bench_dir = out_dir / "benchmarks"
    assets_dir = out_dir / "assets"
    for d in (weights_dir, bench_dir, assets_dir):
        d.mkdir(parents=True, exist_ok=True)

    normalizer = TrainOnlyNormalizer()
    train_ds: Dataset[dict[str, Any]]
    val_ds: Dataset[dict[str, Any]]
    test_ds: Dataset[dict[str, Any]]

    if args.low_ram:
        cache_dir = Path(args.cache_dir) if args.cache_dir is not None else (ROOT / "caches" / "biomassters100_fp16")
        train_entries, train_summary = _prepare_low_ram_split_and_cache(
            resolved_root,
            splits["train"],
            split_tag="train",
            split_dir="train",
            cache_dir=cache_dir,
            fit_normalizer=normalizer,
        )
        val_entries, val_summary = _prepare_low_ram_split_and_cache(
            resolved_root,
            splits["val"],
            split_tag="val",
            split_dir="train",
            cache_dir=cache_dir,
            fit_normalizer=None,
        )
        test_entries, test_summary = _prepare_low_ram_split_and_cache(
            resolved_root,
            splits["test"],
            split_tag="test",
            split_dir="test",
            cache_dir=cache_dir,
            fit_normalizer=None,
        )
        gc.collect()
        print(
            f"[Low-RAM Cache] Stream-fitted normalizer & cached {len(train_entries) + len(val_entries) + len(test_entries)} "
            f"fp16 chips at {cache_dir} in {time.perf_counter() - t_preload:.1f}s",
            flush=True,
        )
        expanded_train_entries = train_entries * max(int(args.crops_per_chip), 1)
        train_ds = _DiskCachedFp16Dataset(
            expanded_train_entries,
            normalizer=normalizer,
            crop_size=args.crop_size if args.crop_size > 0 else None,
            random_flip=True,
        )
        val_ds = _DiskCachedFp16Dataset(
            val_entries,
            normalizer=normalizer,
            crop_size=None,
            random_flip=False,
        )
        test_ds = _DiskCachedFp16Dataset(
            test_entries,
            normalizer=normalizer,
            crop_size=None,
            random_flip=False,
        )
        splits_summary_map = {
            "train": train_summary,
            "val": val_summary,
            "test": test_summary,
        }
    else:
        train_raw = preload_raw_chips(resolved_root, splits["train"], split_dir="train")
        val_raw = preload_raw_chips(resolved_root, splits["val"], split_dir="train")
        test_raw = preload_raw_chips(resolved_root, splits["test"], split_dir="test")
        print(
            f"[Preload] Loaded {len(train_raw) + len(val_raw) + len(test_raw)} chips into RAM in {time.perf_counter() - t_preload:.1f}s",
            flush=True,
        )

        # Fit TrainOnlyNormalizer STRICTLY on float32 training chips (zero val/test leakage)
        normalizer.fit_streaming(train_raw)

        # Compact preloaded feature tensors to float16 in RAM (~3.1 GB total across 100 chips, keeping AGB float32)
        for split_list in (train_raw, val_raw, test_raw):
            for chip_dict in split_list:
                for feat_key in ("s1", "s1_valid_mask", "s2", "s2_clp", "s2_valid_mask"):
                    chip_dict[feat_key] = np.asarray(chip_dict[feat_key], dtype=np.float16)

        splits_summary_map = {
            "train": _summarize_raw_split(train_raw, resolved_root, "train"),
            "val": _summarize_raw_split(val_raw, resolved_root, "train"),
            "test": _summarize_raw_split(test_raw, resolved_root, "test"),
        }

        # Repeat references to RAM-cached train dicts `crops_per_chip` times per epoch so random
        # 128x128 spatial crops cover the full 256x256 area per epoch without duplicating RAM!
        expanded_train_raw = train_raw * max(int(args.crops_per_chip), 1)
        train_ds = BioMasstersDataset(
            preloaded_samples=expanded_train_raw,
            normalizer=normalizer,
            crop_size=args.crop_size if args.crop_size > 0 else None,
            random_flip=True,
        )
        val_ds = BioMasstersDataset(
            preloaded_samples=val_raw,
            normalizer=normalizer,
            crop_size=None,
            random_flip=False,
        )
        test_ds = BioMasstersDataset(
            preloaded_samples=test_raw,
            normalizer=normalizer,
            crop_size=None,
            random_flip=False,
        )

    split_manifest = {
        "dataset": "BioMassters-100",
        "source_url": BIOMASSTERS_100_HF_URL,
        "expected_sha256": BIOMASSTERS_100_SHA256,
        "pixel_resolution_m": PIXEL_RESOLUTION_M,
        "seed": int(args.seed),
        "zero_overlap_verified": True,
        "splits": splits_summary_map,
        "train_only_normalizer": normalizer.to_dict(),
    }
    (bench_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    eval_bs = int(args.eval_batch_size) if int(args.eval_batch_size) > 0 else max(1, min(int(args.batch_size), 4))
    val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=eval_bs, shuffle=False, num_workers=0)

    ablation_specs: tuple[tuple[str, ModalityMode, str], ...] = (
        ("s1_only", "s1_only", "s1_only_best.pt"),
        ("s2_only", "s2_only", "s2_only_best.pt"),
        ("s1_s2_fusion", "fusion", "s1_s2_fusion_best.pt"),
    )

    model_cfg = CrossModalAGBFusionConfig(
        base_channels=args.base_channels,
        num_heads=args.num_heads,
        temporal_layers=args.temporal_layers,
        dropout=args.dropout,
    )

    train_histories: dict[str, Any] = {}
    ablation_test_metrics: dict[str, dict[str, Any]] = {}
    cloud_sweeps: dict[str, list[dict[str, Any]]] = {}
    trained_models: dict[str, CrossModalAGBFusionNet] = {}
    trained_scales: dict[str, dict[str, float] | None] = {}

    for exp_name, mode, ckpt_filename in ablation_specs:
        print(f"\n==================== Training ({exp_name} | mode={mode}) ====================", flush=True)
        set_reproducible_seed(args.seed)
        train_gen = torch.Generator()
        train_gen.manual_seed(args.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            generator=train_gen,
            drop_last=(len(train_ds) > args.batch_size),
        )

        model = CrossModalAGBFusionNet(model_cfg)
        tcfg = TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=max(int(args.grad_accum_steps), 1),
            lr=args.lr,
            weight_decay=args.weight_decay,
            modality_mode=mode,
            loss_mode="joint",
            gaussian_weight=1.0,
            pinball_weight=0.25,
            grad_clip_norm=2.0,
            use_amp=(not args.no_amp),
            fusion_cloud_aug_prob=0.35 if mode == "fusion" else 0.0,
            fusion_s2_blackout_prob=0.20 if mode == "fusion" else 0.0,
            warmup_mse_epochs=min(3, max(1, args.epochs // 4)),
            seed=args.seed,
        )

        ckpt_path = weights_dir / ckpt_filename
        train_res = train_agb_model(
            model,
            train_loader,
            val_loader=val_loader,
            config=tcfg,
            normalizer=normalizer,
            checkpoint_path=ckpt_path,
            device=dev,
            calibrate_on_val=True,
            verbose=True,
        )

        best_model: CrossModalAGBFusionNet = train_res["model"]
        cal_scales = train_res["calibration_scales"]
        trained_models[exp_name] = best_model
        trained_scales[exp_name] = cal_scales

        test_eval = evaluate_model(
            best_model,
            test_loader,
            modality_mode=mode,
            device=dev,
            calibration_scales=cal_scales,
            use_amp=False,
        )
        latency_ms = _measure_full_chip_latency_ms(best_model, test_loader, mode, dev)
        test_eval["inference_latency_ms_per_256x256_chip"] = round(latency_ms, 2)
        test_eval["num_parameters"] = train_res["num_parameters"]
        test_eval["train_wall_time_sec"] = train_res["wall_time_sec"]
        test_eval["peak_cuda_vram_mb"] = train_res["peak_cuda_vram_mb"]
        test_eval["best_epoch"] = train_res["best_epoch"]
        test_eval["checkpoint_file"] = f"weights/{ckpt_filename}"

        ablation_test_metrics[exp_name] = test_eval
        train_histories[exp_name] = {
            "best_epoch": train_res["best_epoch"],
            "best_val_rmse_mg_ha": train_res["best_val_rmse_mg_ha"],
            "wall_time_sec": train_res["wall_time_sec"],
            "peak_cuda_vram_mb": train_res["peak_cuda_vram_mb"],
            "num_parameters": train_res["num_parameters"],
            "calibration_scales": cal_scales,
            "train_config": train_res["train_config"],
            "epochs": train_res["history"],
        }

        print(f"[Cloud Sweep] Running 6-level controlled cloud sweep for {exp_name} ...", flush=True)
        sweep_recs = run_cloud_degradation_sweep(
            best_model,
            test_ds,
            occlusion_rates=OCCLUSION_SWEEP_RATES,
            modality_mode=mode,
            batch_size=eval_bs,
            device=dev,
            calibration_scales=cal_scales,
            seed=args.seed,
            use_amp=False,
        )
        cloud_sweeps[exp_name] = sweep_recs

        g_reg = test_eval["gaussian"]["regression"]
        g_ci = test_eval["gaussian"]["interval_80"]
        print(
            f"[Test {exp_name}] RMSE={g_reg['rmse_mg_ha']:.2f} Mg/ha | "
            f"MAE={g_reg['mae_mg_ha']:.2f} Mg/ha | R2={g_reg['r2']:.4f} | "
            f"PICP80={100.0 * g_ci['picp']:.1f}% (raw {100.0 * test_eval['raw_gaussian_picp']:.1f}%) | "
            f"100%-cloud RMSE={sweep_recs[-1]['gaussian_rmse_mg_ha']:.2f} Mg/ha",
            flush=True,
        )
        if exp_name != "s1_s2_fusion":
            # Move finished baseline models to CPU so free CUDA VRAM stays untouched for next run
            best_model.to("cpu")
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        gc.collect()

    saturation_table = _build_saturation_comparison_table(ablation_test_metrics)
    total_wall_sec = time.perf_counter() - t_pipeline_start
    eff_bs = int(args.batch_size) * max(int(args.grad_accum_steps), 1)
    if args.colab_note:
        hw_info["colab_provisioning_note"] = str(args.colab_note)

    ablation_payload = {
        "benchmark": "BioMassters-100 Held-Out Test Ablation & Uncertainty Evaluation",
        "hardware": hw_info,
        "total_pipeline_wall_time_sec": round(total_wall_sec, 2),
        "model_config": model_cfg.to_dict(),
        "training_protocol": {
            "train_chips": len(splits["train"]),
            "val_chips": len(splits["val"]),
            "test_chips": len(splits["test"]),
            "train_crop_size_px": args.crop_size,
            "crops_per_chip_per_epoch": args.crops_per_chip,
            "eval_chip_size_px": 256,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum_steps": max(int(args.grad_accum_steps), 1),
            "effective_batch_size": eff_bs,
            "eval_batch_size": eval_bs,
            "lr": args.lr,
            "interval_calibration": "Strictly validation-only conformal/scale calibration (target 80% CI)",
        },
        "models": ablation_test_metrics,
        "c_band_sar_saturation_table": saturation_table,
    }
    (bench_dir / "ablation_metrics.json").write_text(
        json.dumps(ablation_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    cloud_payload = {
        "benchmark": "Controlled Multi-Scale Optical Cloud-Occlusion Degradation Sweep",
        "occlusion_rates": list(OCCLUSION_SWEEP_RATES),
        "seed": int(args.seed),
        "models": cloud_sweeps,
    }
    (bench_dir / "cloud_degradation_curve.json").write_text(
        json.dumps(cloud_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    (bench_dir / "train_history.json").write_text(
        json.dumps(
            {
                "hardware": hw_info,
                "model_config": model_cfg.to_dict(),
                "models": train_histories,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Generate showcase_test_chip.npz and 300 DPI 2x2 publication quad figure
    fusion_model = trained_models["s1_s2_fusion"]
    fusion_scales = trained_scales["s1_s2_fusion"]
    pred_bundle = predict_dataset_outputs(
        fusion_model,
        test_loader,
        modality_mode="fusion",
        device=dev,
        use_amp=False,
    )
    cal_outputs = apply_calibration_scales(pred_bundle["outputs"], fusion_scales)
    agb_stack = pred_bundle["agb"]
    valid_stack = pred_bundle["agb_valid_mask"]
    test_chip_ids = pred_bundle["chip_ids"]

    best_chip_idx = _select_representative_showcase_chip(agb_stack, valid_stack, test_chip_ids)
    showcase_chip_id = test_chip_ids[best_chip_idx]

    vm_all = (valid_stack > 0.5) & np.isfinite(agb_stack)
    yt_flat = agb_stack[vm_all].astype(np.float32)
    yp_flat = np.broadcast_to(np.asarray(cal_outputs["mu"], dtype=np.float32), agb_stack.shape)[vm_all]
    ys_flat = np.broadcast_to(np.asarray(cal_outputs["sigma"], dtype=np.float32), agb_stack.shape)[vm_all]

    if yt_flat.size > 200_000:
        rng = np.random.default_rng(args.seed)
        keep = rng.choice(yt_flat.size, size=200_000, replace=False)
        sc_true, sc_pred, sc_sig = yt_flat[keep], yp_flat[keep], ys_flat[keep]
    else:
        sc_true, sc_pred, sc_sig = yt_flat, yp_flat, ys_flat

    showcase_npz_path = (
        Path(args.showcase_npz_path)
        if args.showcase_npz_path is not None
        else (out_dir / "showcase_test_chip.npz")
    )
    showcase_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        showcase_npz_path,
        chip_id=np.array(showcase_chip_id),
        agb_gt=agb_stack[best_chip_idx, 0].astype(np.float32),
        agb_valid_mask=valid_stack[best_chip_idx, 0].astype(np.float32),
        pred_mu=np.asarray(cal_outputs["mu"], dtype=np.float32)[best_chip_idx, 0],
        pred_sigma=np.asarray(cal_outputs["sigma"], dtype=np.float32)[best_chip_idx, 0],
        pred_q10=np.asarray(cal_outputs["q10"], dtype=np.float32)[best_chip_idx, 0],
        pred_q50=np.asarray(cal_outputs["q50"], dtype=np.float32)[best_chip_idx, 0],
        pred_q90=np.asarray(cal_outputs["q90"], dtype=np.float32)[best_chip_idx, 0],
        fusion_gate=np.asarray(cal_outputs["fusion_gate"], dtype=np.float32)[best_chip_idx, 0],
        scatter_y_true=sc_true,
        scatter_y_pred=sc_pred,
        scatter_pred_sigma=sc_sig,
    )

    fusion_test = ablation_test_metrics["s1_s2_fusion"]
    quad_path = render_quad_figure(
        assets_dir / "agb_inversion_and_uncertainty_quad.png",
        agb_gt=agb_stack[best_chip_idx, 0],
        pred_mu=np.asarray(cal_outputs["mu"])[best_chip_idx, 0],
        pred_sigma=np.asarray(cal_outputs["sigma"])[best_chip_idx, 0],
        agb_valid_mask=valid_stack[best_chip_idx, 0],
        cloud_sweep=cloud_sweeps,
        scatter_y_true=yt_flat,
        scatter_y_pred=yp_flat,
        scatter_pred_sigma=ys_flat,
        calibration_bins=fusion_test["gaussian"]["calibration"]["bins"],
        quantile_calibration_bins=fusion_test["quantile"]["calibration"]["bins"],
        test_metrics=fusion_test,
        chip_id=showcase_chip_id,
        dpi=300,
    )
    print(f"\n[Done] Rendered 300 DPI quad figure: {quad_path} ({quad_path.stat().st_size // 1024} KB)", flush=True)
    print(f"[Done] Saved artifacts in {out_dir} (total time: {total_wall_sec:.1f}s)", flush=True)
    return ablation_payload


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Reproducible Colab T4 GPU multi-modal S1+S2 AGB ablation & cloud-degradation benchmark."
    )
    ap.add_argument("--data-root", type=Path, default=Path("/content/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/agb_outputs"))
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum-steps", type=int, default=1)
    ap.add_argument("--eval-batch-size", type=int, default=0)
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--crops-per-chip", type=int, default=4)
    ap.add_argument("--base-channels", type=int, default=32)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--temporal-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-count", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--low-ram", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--showcase-npz-path", type=Path, default=None)
    ap.add_argument("--colab-note", type=str, default="")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    run_ablation_pipeline(args)


if __name__ == "__main__":
    main()
