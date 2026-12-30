"""Full-chip evaluation, conformal/scale interval application, and cloud-occlusion sweeps."""

from __future__ import annotations

from contextlib import nullcontext
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from agb_inversion.data.cloud_mask import ControlledCloudDegradationSimulator
from agb_inversion.data.schema import ModalityMode, Z_SCORE_80_CI
from agb_inversion.models.fusion_net import CrossModalAGBFusionNet
from agb_inversion.uncertainty.metrics import evaluate_full_predictions


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve `'auto'`, `'cuda'`, or `'cpu'` into a concrete `torch.device`."""
    if isinstance(device, torch.device):
        return device
    dev_str = str(device).strip().lower()
    if dev_str in ("", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def resolve_amp_dtype(device: torch.device, use_amp: bool) -> tuple[torch.dtype | None, bool]:
    """Return `(autocast_dtype, needs_grad_scaler)` for `device` (`float16` on T4, `bfloat16` on Ampere+)."""
    if not use_amp or device.type != "cuda":
        return None, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        return torch.bfloat16, False
    return torch.float16, True


def apply_calibration_scales(
    outputs: Mapping[str, np.ndarray | torch.Tensor],
    calibration_scales: Mapping[str, float] | None,
) -> dict[str, np.ndarray | torch.Tensor]:
    """Apply validation-derived scalar multipliers to Gaussian and Quantile prediction intervals.

    Preserves non-negativity (`>= 0 Mg/ha`) and strict quantile non-crossing (`0 <= q10 <= q50 <= q90`).
    """
    adjusted = dict(outputs)
    if calibration_scales is None:
        return adjusted

    g_scale = max(float(calibration_scales.get("gaussian_scale", 1.0)), 1e-4)
    q_scale = max(float(calibration_scales.get("quantile_scale", 1.0)), 1e-4)

    if "mu" in adjusted and "sigma" in adjusted:
        mu = adjusted["mu"]
        sigma_raw = adjusted["sigma"]
        if isinstance(mu, torch.Tensor):
            sigma_cal = sigma_raw * g_scale
            lo = torch.clamp_min(mu - Z_SCORE_80_CI * sigma_cal, 0.0)
            hi = mu + Z_SCORE_80_CI * sigma_cal
            adjusted["sigma"] = sigma_cal
            if "log_var" in adjusted and isinstance(adjusted["log_var"], torch.Tensor):
                adjusted["log_var"] = adjusted["log_var"] + 2.0 * math.log(g_scale)
            adjusted["gaussian_ci80_lower"] = lo
            adjusted["gaussian_ci80_upper"] = hi
            adjusted["gaussian_ci80_width"] = hi - lo
        else:
            mu_np = np.asarray(mu)
            sigma_cal_np = np.asarray(sigma_raw) * g_scale
            lo_np = np.maximum(mu_np - Z_SCORE_80_CI * sigma_cal_np, 0.0)
            hi_np = mu_np + Z_SCORE_80_CI * sigma_cal_np
            adjusted["sigma"] = sigma_cal_np
            if "log_var" in adjusted:
                adjusted["log_var"] = np.asarray(adjusted["log_var"]) + 2.0 * math.log(g_scale)
            adjusted["gaussian_ci80_lower"] = lo_np
            adjusted["gaussian_ci80_upper"] = hi_np
            adjusted["gaussian_ci80_width"] = hi_np - lo_np

    if all(k in adjusted for k in ("q10", "q50", "q90")):
        q10_raw = adjusted["q10"]
        q50 = adjusted["q50"]
        q90_raw = adjusted["q90"]
        if isinstance(q50, torch.Tensor):
            assert isinstance(q10_raw, torch.Tensor) and isinstance(q90_raw, torch.Tensor)
            half_low = torch.clamp_min(q50 - q10_raw, 1e-4)
            half_high = torch.clamp_min(q90_raw - q50, 1e-4)
            q10_cal = torch.clamp_min(q50 - q_scale * half_low, 0.0)
            q90_cal = q50 + q_scale * half_high
            adjusted["q10"] = q10_cal
            adjusted["q90"] = q90_cal
            adjusted["quantile_ci80_width"] = q90_cal - q10_cal
        else:
            q50_np = np.asarray(q50)
            q10_np = np.asarray(q10_raw)
            q90_np = np.asarray(q90_raw)
            half_low_np = np.maximum(q50_np - q10_np, 1e-4)
            half_high_np = np.maximum(q90_np - q50_np, 1e-4)
            q10_cal_np = np.maximum(q50_np - q_scale * half_low_np, 0.0)
            q90_cal_np = q50_np + q_scale * half_high_np
            adjusted["q10"] = q10_cal_np
            adjusted["q90"] = q90_cal_np
            adjusted["quantile_ci80_width"] = q90_cal_np - q10_cal_np

    return adjusted


@torch.no_grad()
def predict_dataset_outputs(
    model: CrossModalAGBFusionNet,
    dataloader: DataLoader[Any],
    *,
    modality_mode: ModalityMode = "fusion",
    device: str | torch.device = "auto",
    use_amp: bool = False,
) -> dict[str, Any]:
    """Run full inference across `dataloader` and return stacked CPU `float32` prediction arrays."""
    dev = resolve_device(device)
    was_training = model.training
    model.eval()

    amp_dtype, _ = resolve_amp_dtype(dev, use_amp)
    output_buckets: dict[str, list[np.ndarray]] = {}
    agb_list: list[np.ndarray] = []
    valid_list: list[np.ndarray] = []
    chip_ids: list[str] = []

    s2_valid_sum = 0.0
    s2_total_elem = 0
    s1_valid_sum = 0.0
    s1_total_elem = 0

    for batch in dataloader:
        s1 = batch["s1"].to(dev, non_blocking=True)
        s1_valid_mask = batch["s1_valid_mask"].to(dev, non_blocking=True)
        s2 = batch["s2"].to(dev, non_blocking=True)
        s2_clp = batch["s2_clp"].to(dev, non_blocking=True)
        s2_valid_mask = batch["s2_valid_mask"].to(dev, non_blocking=True)

        if modality_mode == "s1_only":
            eff_s2_valid = 0.0
            eff_s1_valid = float((s1_valid_mask > 0.5).to(torch.float32).sum().item())
        elif modality_mode == "s2_only":
            eff_s2_valid = float((s2_valid_mask > 0.5).to(torch.float32).sum().item())
            eff_s1_valid = 0.0
        else:
            eff_s2_valid = float((s2_valid_mask > 0.5).to(torch.float32).sum().item())
            eff_s1_valid = float((s1_valid_mask > 0.5).to(torch.float32).sum().item())

        s2_valid_sum += eff_s2_valid
        s2_total_elem += int(s2_valid_mask.numel())
        s1_valid_sum += eff_s1_valid
        s1_total_elem += int(s1_valid_mask.numel())

        actx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
        with actx:
            preds = model(
                s1=s1,
                s1_valid_mask=s1_valid_mask,
                s2=s2,
                s2_clp=s2_clp,
                s2_valid_mask=s2_valid_mask,
                mode=modality_mode,
            )

        for k, val in preds.items():
            output_buckets.setdefault(k, []).append(
                val.detach().cpu().to(dtype=torch.float32).numpy()
            )

        agb_list.append(batch["agb"].detach().cpu().to(dtype=torch.float32).numpy())
        valid_list.append(batch["agb_valid_mask"].detach().cpu().to(dtype=torch.float32).numpy())
        b_cids = batch.get("chip_id")
        if isinstance(b_cids, (list, tuple)):
            chip_ids.extend(str(c) for c in b_cids)
        elif b_cids is not None:
            chip_ids.append(str(b_cids))

    if was_training:
        model.train()

    if not agb_list:
        raise ValueError("Cannot evaluate on an empty DataLoader.")

    stacked_outputs = {k: np.concatenate(v, axis=0) for k, v in output_buckets.items()}
    return {
        "outputs": stacked_outputs,
        "agb": np.concatenate(agb_list, axis=0),
        "agb_valid_mask": np.concatenate(valid_list, axis=0),
        "chip_ids": chip_ids,
        "effective_s2_clear_fraction": float(s2_valid_sum / max(s2_total_elem, 1)),
        "effective_s1_valid_fraction": float(s1_valid_sum / max(s1_total_elem, 1)),
    }


@torch.no_grad()
def evaluate_model(
    model: CrossModalAGBFusionNet,
    dataloader: DataLoader[Any],
    modality_mode: ModalityMode = "fusion",
    device: str | torch.device = "auto",
    calibration_scales: Mapping[str, float] | None = None,
    *,
    use_amp: bool = False,
) -> dict[str, Any]:
    """Run full-chip inference and compute Gaussian + Quantile AGB regression & uncertainty metrics.

    Transparently reports both uncalibrated (`raw_picp`) and validation-calibrated (`calibrated_picp`)
    interval coverage metrics whenever `calibration_scales` are supplied.
    """
    pred_bundle = predict_dataset_outputs(
        model,
        dataloader,
        modality_mode=modality_mode,
        device=device,
        use_amp=use_amp,
    )
    raw_outputs = pred_bundle["outputs"]
    y_true = pred_bundle["agb"]
    valid_mask = pred_bundle["agb_valid_mask"]

    raw_eval = evaluate_full_predictions(raw_outputs, y_true, valid_mask=valid_mask)
    if calibration_scales is not None:
        cal_outputs = apply_calibration_scales(raw_outputs, calibration_scales)
        primary_eval = evaluate_full_predictions(cal_outputs, y_true, valid_mask=valid_mask)
    else:
        cal_outputs = raw_outputs
        primary_eval = raw_eval

    raw_g_picp = float(raw_eval["gaussian"]["interval_80"]["picp"])
    cal_g_picp = float(primary_eval["gaussian"]["interval_80"]["picp"])
    raw_q_picp = float(raw_eval["quantile"]["interval_80"]["picp"])
    cal_q_picp = float(primary_eval["quantile"]["interval_80"]["picp"])

    vmask_bool = (valid_mask > 0.5) & np.isfinite(y_true)
    sigma_arr = np.broadcast_to(np.asarray(cal_outputs["sigma"], dtype=np.float64), y_true.shape)
    mean_pred_sigma = float(np.mean(sigma_arr[vmask_bool])) if np.any(vmask_bool) else 0.0

    result = dict(primary_eval)
    result.update(
        {
            "modality_mode": modality_mode,
            "num_chips": len(pred_bundle["chip_ids"]),
            "effective_s2_clear_fraction": pred_bundle["effective_s2_clear_fraction"],
            "effective_s1_valid_fraction": pred_bundle["effective_s1_valid_fraction"],
            "mean_pred_sigma_mg_ha": mean_pred_sigma,
            "calibration_scales": (
                {k: float(v) for k, v in calibration_scales.items()}
                if calibration_scales is not None
                else None
            ),
            "raw_picp": {"gaussian": raw_g_picp, "quantile": raw_q_picp},
            "calibrated_picp": {"gaussian": cal_g_picp, "quantile": cal_q_picp},
            "raw_gaussian_picp": raw_g_picp,
            "calibrated_gaussian_picp": cal_g_picp,
            "raw_quantile_picp": raw_q_picp,
            "calibrated_quantile_picp": cal_q_picp,
            "uncalibrated": {
                "gaussian_interval_80": raw_eval["gaussian"]["interval_80"],
                "quantile_interval_80": raw_eval["quantile"]["interval_80"],
                "gaussian_calibration_ence": raw_eval["gaussian"]["calibration"]["ence"],
                "quantile_calibration_ence": raw_eval["quantile"]["calibration"]["ence"],
            },
        }
    )
    return result


class _CloudOccludedDataset(Dataset[dict[str, Any]]):
    """Deterministic dataset wrapper applying `ControlledCloudDegradationSimulator` per chip."""

    def __init__(self, base_dataset: Dataset[dict[str, Any]], simulator: ControlledCloudDegradationSimulator) -> None:
        self.base_dataset = base_dataset
        self.simulator = simulator

    def __len__(self) -> int:
        return len(self.base_dataset)  # type: ignore[arg-type]

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = dict(self.base_dataset[index])
        sample_key = sample.get("chip_id", index)
        s2_d, clp_d, mask_d = self.simulator.degrade_sample(
            sample["s2"],
            sample["s2_clp"],
            sample["s2_valid_mask"],
            sample_key=sample_key,
        )
        sample["s2"] = s2_d
        sample["s2_clp"] = clp_d
        sample["s2_valid_mask"] = mask_d
        return sample


@torch.no_grad()
def run_cloud_degradation_sweep(
    model: CrossModalAGBFusionNet,
    dataset: Dataset[dict[str, Any]],
    occlusion_rates: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 0.90, 1.0),
    modality_mode: ModalityMode = "fusion",
    batch_size: int = 4,
    device: str | torch.device = "auto",
    calibration_scales: Mapping[str, float] | None = None,
    seed: int = 2026,
    *,
    use_amp: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate `model` across controlled optical cloud occlusion rates `[0.0 .. 1.0]`."""
    records: list[dict[str, Any]] = []
    for rate in occlusion_rates:
        rate_f = float(rate)
        sim = ControlledCloudDegradationSimulator(occlusion_rate=rate_f, seed=seed)
        occluded_ds = _CloudOccludedDataset(dataset, sim)
        loader = DataLoader(occluded_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        metrics = evaluate_model(
            model,
            loader,
            modality_mode=modality_mode,
            device=device,
            calibration_scales=calibration_scales,
            use_amp=use_amp,
        )
        g_reg = metrics["gaussian"]["regression"]
        g_ci = metrics["gaussian"]["interval_80"]
        g_cal = metrics["gaussian"]["calibration"]
        q_reg = metrics["quantile"]["regression"]
        q_ci = metrics["quantile"]["interval_80"]

        records.append(
            {
                "occlusion_rate": rate_f,
                "effective_s2_clear_fraction": float(metrics["effective_s2_clear_fraction"]),
                "mean_fusion_gate": float(metrics["mean_fusion_gate"] or 0.0),
                "mean_pred_sigma_mg_ha": float(metrics["mean_pred_sigma_mg_ha"]),
                "gaussian_rmse_mg_ha": float(g_reg["rmse_mg_ha"]),
                "gaussian_mae_mg_ha": float(g_reg["mae_mg_ha"]),
                "gaussian_r2": float(g_reg["r2"]),
                "gaussian_picp": float(g_ci["picp"]),
                "gaussian_mpiw_mg_ha": float(g_ci["mpiw_mg_ha"]),
                "raw_gaussian_picp": float(metrics["raw_gaussian_picp"]),
                "gaussian_ence": float(g_cal["ence"]),
                "gaussian_spearman_r": float(g_cal["spearman_r"]),
                "quantile_rmse_mg_ha": float(q_reg["rmse_mg_ha"]),
                "quantile_mae_mg_ha": float(q_reg["mae_mg_ha"]),
                "quantile_r2": float(q_reg["r2"]),
                "quantile_picp": float(q_ci["picp"]),
                "quantile_mpiw_mg_ha": float(q_ci["mpiw_mg_ha"]),
                "raw_quantile_picp": float(metrics["raw_quantile_picp"]),
            }
        )

    return records
