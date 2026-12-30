"""Command-line interface (`agb-invert`) for multi-modal AGB inversion, evaluation, and chip inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np
import tifffile
import torch
from torch.utils.data import DataLoader

from agb_inversion.data import (
    BioMasstersDataset,
    ControlledCloudDegradationSimulator,
    SyntheticBioMasstersDataset,
    TrainOnlyNormalizer,
    build_zero_overlap_splits,
    generate_synthetic_biomassters_samples,
    load_raw_chip,
    resolve_biomassters_root,
)
from agb_inversion.engine import (
    apply_calibration_scales,
    evaluate_model,
    load_checkpoint,
    resolve_device,
    run_cloud_degradation_sweep,
)
from agb_inversion.models import CrossModalAGBFusionConfig, CrossModalAGBFusionNet
from agb_inversion.uncertainty import evaluate_full_predictions


def run_synthetic_quickstart(
    *,
    weights_path: Path | None = None,
    device: str = "cpu",
    num_chips: int = 6,
    chip_size: int = 64,
    seed: int = 2026,
) -> dict[str, Any]:
    """Execute zero-dataset multi-temporal S1+S2+LiDAR AGB quickstart & cloud-occlusion check."""
    t0 = time.perf_counter()
    dev = resolve_device(device)

    samples = generate_synthetic_biomassters_samples(
        num_chips=num_chips,
        height=chip_size,
        width=chip_size,
        seed=seed,
    )
    n_train = max(1, len(samples) - 2)
    train_samples = samples[:n_train]
    eval_samples = samples[n_train:]

    synth_normalizer = TrainOnlyNormalizer().fit_streaming(train_samples)
    synth_eval_ds = SyntheticBioMasstersDataset(samples=eval_samples, normalizer=synth_normalizer)

    fresh_model = CrossModalAGBFusionNet(
        CrossModalAGBFusionConfig(base_channels=16, num_heads=4, temporal_layers=1)
    ).to(dev)
    fresh_model.eval()

    cal_scales: dict[str, float] | None = None
    pretrained_verified = False
    if weights_path is not None and weights_path.is_file():
        ckpt_model, ckpt_norm, ckpt_meta = load_checkpoint(weights_path, device=dev)
        active_norm = ckpt_norm if (ckpt_norm is not None and ckpt_norm.is_fitted) else synth_normalizer
        active_eval_ds = SyntheticBioMasstersDataset(samples=eval_samples, normalizer=active_norm)
        active_model = ckpt_model
        cal_scales = ckpt_meta.get("calibration_scales")
        pretrained_verified = True
        model_note = f"Loaded pretrained checkpoint ({weights_path.name})"

        # Also verify fresh model forward pass on synthetic normalized feature space
        with torch.no_grad():
            probe_batch = next(iter(DataLoader(synth_eval_ds, batch_size=2, shuffle=False)))
            probe_on_dev = {
                k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                for k, v in probe_batch.items()
            }
            fresh_out = fresh_model.forward_batch(probe_on_dev, mode="fusion")
            assert torch.isfinite(fresh_out["mu"]).all(), "Non-finite output in fresh model probe"
    else:
        active_model = fresh_model
        active_eval_ds = synth_eval_ds
        model_note = (
            "No local .pt checkpoint found; verified randomly-initialized CrossModalAGBFusionNet"
        )

    sweep = run_cloud_degradation_sweep(
        active_model,
        active_eval_ds,
        occlusion_rates=(0.0, 0.75, 1.0),
        modality_mode="fusion",
        batch_size=len(eval_samples),
        device=dev,
        calibration_scales=cal_scales,
        seed=seed,
    )

    eval_loader = DataLoader(active_eval_ds, batch_size=len(eval_samples), shuffle=False)
    full_metrics = evaluate_model(
        active_model,
        eval_loader,
        modality_mode="fusion",
        device=dev,
        calibration_scales=cal_scales,
    )

    # Strict physical & numerical invariants
    assert abs(sweep[-1]["effective_s2_clear_fraction"]) < 1e-7, "100% cloud must zero S2 clear fraction"
    assert abs(sweep[-1]["mean_fusion_gate"]) < 1e-6, "100% cloud must drive optical fusion_gate to 0.0"
    assert float(full_metrics["quantile"]["non_crossing_violation_rate"]) == 0.0

    elapsed_sec = time.perf_counter() - t0
    g_reg = full_metrics["gaussian"]["regression"]
    g_ci = full_metrics["gaussian"]["interval_80"]
    q_ci = full_metrics["quantile"]["interval_80"]

    return {
        "status": "OK",
        "model_note": model_note,
        "pretrained_checkpoint_loaded": pretrained_verified,
        "device": str(dev),
        "synthetic_chips": {
            "train_chips": len(train_samples),
            "eval_chips": len(eval_samples),
            "spatial_shape_px": [chip_size, chip_size],
            "eval_valid_pixels": int(full_metrics["num_valid_pixels"]),
        },
        "clear_sky_metrics": {
            "gaussian_rmse_mg_ha": round(float(g_reg["rmse_mg_ha"]), 3),
            "gaussian_mae_mg_ha": round(float(g_reg["mae_mg_ha"]), 3),
            "gaussian_r2": round(float(g_reg["r2"]), 4),
            "gaussian_picp_80": round(float(g_ci["picp"]), 4),
            "gaussian_mpiw_80_mg_ha": round(float(g_ci["mpiw_mg_ha"]), 3),
            "quantile_picp_80": round(float(q_ci["picp"]), 4),
            "quantile_mpiw_80_mg_ha": round(float(q_ci["mpiw_mg_ha"]), 3),
            "quantile_non_crossing_violation_rate": float(
                full_metrics["quantile"]["non_crossing_violation_rate"]
            ),
        },
        "cloud_occlusion_sweep": [
            {
                "occlusion_rate": rec["occlusion_rate"],
                "effective_s2_clear_fraction": round(rec["effective_s2_clear_fraction"], 4),
                "mean_fusion_gate": round(rec["mean_fusion_gate"], 5),
                "gaussian_rmse_mg_ha": round(rec["gaussian_rmse_mg_ha"], 3),
                "mean_pred_sigma_mg_ha": round(rec["mean_pred_sigma_mg_ha"], 3),
                "gaussian_picp_80": round(rec["gaussian_picp"], 4),
                "quantile_picp_80": round(rec["quantile_picp"], 4),
            }
            for rec in sweep
        ],
        "within_5s_budget": bool(elapsed_sec < 5.0),
        "elapsed_sec": round(elapsed_sec, 3),
    }


def _find_reference_geotiff(root: Path, chip_id: str) -> Path | None:
    for subdir in ("test_agbm", "train_agbm", "test_features", "train_features"):
        d = root / subdir
        if not d.is_dir():
            continue
        for candidate in (d / f"{chip_id}_agbm.tif", d / f"{chip_id}_S1_00.tif"):
            if candidate.is_file():
                return candidate
    return None


def _write_single_band_geotiff(out_path: Path, array_2d: np.ndarray, ref_tif: Path | None) -> None:
    arr = np.ascontiguousarray(array_2d, dtype=np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if ref_tif is not None:
        try:
            import rasterio

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with rasterio.open(ref_tif) as src:
                    profile = src.profile.copy()
                profile.update(
                    driver="GTiff",
                    dtype="float32",
                    count=1,
                    height=arr.shape[0],
                    width=arr.shape[1],
                )
                with rasterio.open(out_path, "w", **profile) as dst:
                    dst.write(arr, 1)
                return
        except Exception:
            pass
    tifffile.imwrite(str(out_path), arr[np.newaxis, :, :], photometric="minisblack")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agb-invert",
        description="Multi-temporal Sentinel-1 SAR + Sentinel-2 optical AGB inversion & uncertainty CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. demo
    p_demo = sub.add_parser("demo", help="Run zero-dataset synthetic quickstart verification.")
    p_demo.add_argument("--weights", type=Path, default=Path("weights/s1_s2_fusion_best.pt"))
    p_demo.add_argument("--device", type=str, default="cpu", help="'cpu', 'cuda', or 'auto'.")
    p_demo.add_argument("--num-chips", type=int, default=6)
    p_demo.add_argument("--chip-size", type=int, default=64)
    p_demo.add_argument("--out-json", type=Path, default=None)

    # 2. evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate a trained .pt checkpoint on BioMassters chips.")
    p_eval.add_argument("--checkpoint", "-c", type=Path, required=True, help="Trained .pt checkpoint.")
    p_eval.add_argument("--data-root", "-d", type=Path, required=True, help="BioMassters root directory.")
    p_eval.add_argument("--split", choices=("test", "val", "train"), default="test")
    p_eval.add_argument("--mode", choices=("fusion", "s1_only", "s2_only"), default=None)
    p_eval.add_argument("--cloud-rate", type=float, default=0.0, help="Additional simulated cloud rate [0..1].")
    p_eval.add_argument("--batch-size", type=int, default=4)
    p_eval.add_argument("--val-count", type=int, default=16)
    p_eval.add_argument("--device", type=str, default="auto")
    p_eval.add_argument("--out-json", "-o", type=Path, default=None)

    # 3. infer-chip
    p_inf = sub.add_parser(
        "infer-chip",
        help="Run single-chip AGB & spatial uncertainty inference and export GeoTIFFs / .npz.",
    )
    p_inf.add_argument("--checkpoint", "-c", type=Path, required=True, help="Trained .pt checkpoint.")
    p_inf.add_argument("--data-root", "-d", type=Path, required=True, help="BioMassters root directory.")
    p_inf.add_argument("--chip-id", type=str, required=True, help="Target BioMassters chip_id.")
    p_inf.add_argument("--out-dir", "-o", type=Path, required=True, help="Directory for output rasters & JSON.")
    p_inf.add_argument("--format", choices=("geotiff", "npz", "both"), default="geotiff")
    p_inf.add_argument("--mode", choices=("fusion", "s1_only", "s2_only"), default=None)
    p_inf.add_argument("--cloud-rate", type=float, default=0.0)
    p_inf.add_argument("--device", type=str, default="auto")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        report = run_synthetic_quickstart(
            weights_path=args.weights,
            device=args.device,
            num_chips=args.num_chips,
            chip_size=args.chip_size,
        )
        text = json.dumps(report, indent=2, ensure_ascii=False)
        print(text)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(text, encoding="utf-8")
        return

    if args.command == "evaluate":
        dev = resolve_device(args.device)
        model, normalizer, meta = load_checkpoint(args.checkpoint, device=dev)
        tcfg = meta.get("train_config") or {}
        mode = args.mode or tcfg.get("modality_mode", "fusion")
        cal_scales = meta.get("calibration_scales")

        resolved_root = resolve_biomassters_root(args.data_root)
        splits = build_zero_overlap_splits(resolved_root, val_count=args.val_count)
        chip_ids = splits[args.split]
        if not chip_ids:
            raise ValueError(f"Split {args.split!r} is empty in {resolved_root}")

        ds = BioMasstersDataset(
            root=resolved_root,
            chip_ids=chip_ids,
            normalizer=normalizer,
            split_dir=args.split,
        )

        if float(args.cloud_rate) > 0.0:
            sweep = run_cloud_degradation_sweep(
                model,
                ds,
                occlusion_rates=(float(args.cloud_rate),),
                modality_mode=mode,
                batch_size=args.batch_size,
                device=dev,
                calibration_scales=cal_scales,
            )
            payload: dict[str, Any] = {
                "checkpoint": str(args.checkpoint),
                "split": args.split,
                "num_chips": len(chip_ids),
                "modality_mode": mode,
                "cloud_rate": float(args.cloud_rate),
                "sweep_result": sweep[0],
            }
        else:
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
            metrics = evaluate_model(
                model,
                loader,
                modality_mode=mode,
                device=dev,
                calibration_scales=cal_scales,
            )
            payload = {
                "checkpoint": str(args.checkpoint),
                "split": args.split,
                "num_chips": len(chip_ids),
                "modality_mode": mode,
                "cloud_rate": 0.0,
                "metrics": metrics,
            }

        text = json.dumps(payload, indent=2, ensure_ascii=False)
        print(text)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(text, encoding="utf-8")
        return

    if args.command == "infer-chip":
        t0 = time.perf_counter()
        dev = resolve_device(args.device)
        model, normalizer, meta = load_checkpoint(args.checkpoint, device=dev)
        tcfg = meta.get("train_config") or {}
        mode = args.mode or tcfg.get("modality_mode", "fusion")
        cal_scales = meta.get("calibration_scales")

        resolved_root = resolve_biomassters_root(args.data_root)
        raw = load_raw_chip(resolved_root, args.chip_id, require_agb=False)
        has_gt = bool(np.any(raw["agb_valid_mask"] > 0.5))

        sample = dict(raw)
        if float(args.cloud_rate) > 0.0:
            sim = ControlledCloudDegradationSimulator(occlusion_rate=float(args.cloud_rate), seed=2026)
            s2_d, clp_d, mask_d = sim.degrade_sample(
                sample["s2"], sample["s2_clp"], sample["s2_valid_mask"], sample_key=args.chip_id
            )
            sample["s2"], sample["s2_clp"], sample["s2_valid_mask"] = s2_d, clp_d, mask_d

        if normalizer is not None and normalizer.is_fitted:
            sample = normalizer.transform_sample(sample)

        with torch.no_grad():
            batch_tensors = {
                k: torch.from_numpy(np.ascontiguousarray(sample[k], dtype=np.float32)).unsqueeze(0).to(dev)
                for k in ("s1", "s1_valid_mask", "s2", "s2_clp", "s2_valid_mask")
            }
            raw_preds = model.forward_batch(batch_tensors, mode=mode)
            np_preds = {
                k: v.squeeze(0).detach().cpu().to(torch.float32).numpy()
                for k, v in raw_preds.items()
            }
            cal_preds = apply_calibration_scales(np_preds, cal_scales)

        layers_2d = {
            "mu": np.asarray(cal_preds["mu"])[0],
            "sigma": np.asarray(cal_preds["sigma"])[0],
            "ci80_width": np.asarray(cal_preds["gaussian_ci80_width"])[0],
            "q10": np.asarray(cal_preds["q10"])[0],
            "q50": np.asarray(cal_preds["q50"])[0],
            "q90": np.asarray(cal_preds["q90"])[0],
            "fusion_gate": np.asarray(cal_preds["fusion_gate"])[0],
        }

        args.out_dir.mkdir(parents=True, exist_ok=True)
        written_files: list[str] = []
        ref_tif = _find_reference_geotiff(resolved_root, args.chip_id)

        if args.format in ("geotiff", "both"):
            for layer_name in ("mu", "sigma", "ci80_width", "q10", "q50", "q90"):
                tif_path = args.out_dir / f"{args.chip_id}_{layer_name}.tif"
                _write_single_band_geotiff(tif_path, layers_2d[layer_name], ref_tif)
                written_files.append(str(tif_path))

        if args.format in ("npz", "both"):
            npz_path = args.out_dir / f"{args.chip_id}_predictions.npz"
            np.savez_compressed(npz_path, **layers_2d)
            written_files.append(str(npz_path))

        summary: dict[str, Any] = {
            "chip_id": args.chip_id,
            "checkpoint": str(args.checkpoint),
            "modality_mode": mode,
            "cloud_rate": float(args.cloud_rate),
            "shape_hw": list(layers_2d["mu"].shape),
            "mean_pred_agb_mg_ha": round(float(np.mean(layers_2d["mu"])), 3),
            "max_pred_agb_mg_ha": round(float(np.max(layers_2d["mu"])), 3),
            "mean_pred_sigma_mg_ha": round(float(np.mean(layers_2d["sigma"])), 3),
            "mean_ci80_width_mg_ha": round(float(np.mean(layers_2d["ci80_width"])), 3),
            "mean_fusion_gate": round(float(np.mean(layers_2d["fusion_gate"])), 4),
            "written_files": written_files,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
        if has_gt:
            chip_eval = evaluate_full_predictions(cal_preds, raw["agb"], valid_mask=raw["agb_valid_mask"])
            summary["ground_truth_metrics"] = {
                "gaussian_rmse_mg_ha": round(float(chip_eval["gaussian"]["regression"]["rmse_mg_ha"]), 3),
                "gaussian_mae_mg_ha": round(float(chip_eval["gaussian"]["regression"]["mae_mg_ha"]), 3),
                "gaussian_r2": round(float(chip_eval["gaussian"]["regression"]["r2"]), 4),
                "gaussian_picp_80": round(float(chip_eval["gaussian"]["interval_80"]["picp"]), 4),
                "quantile_picp_80": round(float(chip_eval["quantile"]["interval_80"]["picp"]), 4),
            }

        summary_path = args.out_dir / f"{args.chip_id}_summary.json"
        text = json.dumps(summary, indent=2, ensure_ascii=False)
        summary_path.write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
