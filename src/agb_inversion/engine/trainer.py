"""End-to-end multi-modal AGB trainer with variance warmup, cloud dropout, and val-only CI calibration."""

from __future__ import annotations

from contextlib import nullcontext
import copy
from dataclasses import asdict, dataclass, fields
import math
from pathlib import Path
import random
import time
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from agb_inversion.data.cloud_mask import ControlledCloudDegradationSimulator
from agb_inversion.data.normalization import TrainOnlyNormalizer
from agb_inversion.data.schema import ModalityMode, UncertaintyLossMode, Z_SCORE_80_CI
from agb_inversion.models.fusion_net import CrossModalAGBFusionConfig, CrossModalAGBFusionNet
from agb_inversion.uncertainty.losses import CompositeAGBUncertaintyLoss

from .evaluator import (
    apply_calibration_scales,
    evaluate_model,
    predict_dataset_outputs,
    resolve_amp_dtype,
    resolve_device,
)

CHECKPOINT_SCHEMA: str = "agb_inversion.cross_modal_fusion.v1"


@dataclass
class TrainConfig:
    """Configuration for `CrossModalAGBFusionNet` training and validation-only calibration."""

    epochs: int = 40
    batch_size: int = 8
    grad_accum_steps: int = 1
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    modality_mode: ModalityMode = "fusion"
    loss_mode: UncertaintyLossMode = "joint"
    gaussian_weight: float = 1.0
    pinball_weight: float = 0.25
    grad_clip_norm: float = 2.0
    use_amp: bool = True
    fusion_cloud_aug_prob: float = 0.35
    fusion_s2_blackout_prob: float = 0.20
    warmup_mse_epochs: int = 3
    seed: int = 2026
    min_lr: float = 1.5e-5
    lr_warmup_epochs: int = 2
    gaussian_beta: float = 0.5
    target_coverage: float = 0.80

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainConfig:
        valid_names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid_names})


def set_reproducible_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch CPU/CUDA RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cosine_lr(progress_epochs: float, cfg: TrainConfig) -> float:
    if cfg.lr_warmup_epochs > 0 and progress_epochs < cfg.lr_warmup_epochs:
        return cfg.lr * max(progress_epochs / float(cfg.lr_warmup_epochs), 0.15)
    denom = max(float(cfg.epochs - cfg.lr_warmup_epochs), 1.0)
    t = min(max((progress_epochs - cfg.lr_warmup_epochs) / denom, 0.0), 1.0)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * t))


def _masked_mse(pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    sq = (pred - target).pow(2)
    if valid_mask is None:
        return sq.mean()
    m = torch.broadcast_to(valid_mask > 0.5, sq.shape).to(dtype=sq.dtype)
    denom = m.sum()
    if denom <= 0.0:
        return (sq * 0.0).sum()
    return (sq * m).sum() / denom


def _apply_fusion_cloud_augmentation(
    s2: torch.Tensor,
    s2_clp: torch.Tensor,
    s2_valid_mask: torch.Tensor,
    cfg: TrainConfig,
    rng: np.random.Generator,
    step_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Randomly inject multi-scale cloud occlusion and 100% optical blackout during fusion training.

    Forces the cross-modal gated network to match/beat S2+S1 under clear sky while gracefully
    falling back to all-weather S1-SAR (`fusion_gate -> 0.0`) and widening uncertainty `sigma`
    under heavy cloud cover (`75%–100%`).
    """
    if cfg.modality_mode != "fusion":
        return s2, s2_clp, s2_valid_mask
    if cfg.fusion_cloud_aug_prob <= 0.0 and cfg.fusion_s2_blackout_prob <= 0.0:
        return s2, s2_clp, s2_valid_mask

    s2_aug = s2.clone()
    clp_aug = s2_clp.clone()
    mask_aug = s2_valid_mask.clone()

    bsz = int(s2_aug.shape[0])
    for b in range(bsz):
        u = float(rng.random())
        if u < cfg.fusion_s2_blackout_prob:
            s2_aug[b].zero_()
            mask_aug[b].zero_()
            clp_aug[b].fill_(1.0)
        elif u < (cfg.fusion_s2_blackout_prob + cfg.fusion_cloud_aug_prob):
            rate = float(rng.uniform(0.25, 0.90))
            sim = ControlledCloudDegradationSimulator(occlusion_rate=rate, seed=step_seed + b)
            sb, cb, mb = sim.degrade_sample(
                s2_aug[b], clp_aug[b], mask_aug[b], sample_key=b
            )
            assert isinstance(sb, torch.Tensor) and isinstance(cb, torch.Tensor) and isinstance(mb, torch.Tensor)
            s2_aug[b] = sb
            clp_aug[b] = cb
            mask_aug[b] = mb

    return s2_aug, clp_aug, mask_aug


@torch.no_grad()
def calibrate_interval_scales_on_val(
    model: CrossModalAGBFusionNet,
    val_loader: DataLoader[Any],
    modality_mode: ModalityMode = "fusion",
    device: str | torch.device = "auto",
    target_coverage: float = 0.80,
) -> dict[str, float]:
    """Fit post-hoc conformal/scale interval multipliers strictly on the validation split.

    Never touches the held-out test split. Computes:
      - `gaussian_scale`: scalar factor on predicted `sigma` so `[max(0, mu - z*s*sigma), mu + z*s*sigma]`
        attains `target_coverage` (`0.80`) on validation pixels.
      - `quantile_scale`: multiplicative half-width factor around median `q50` preserving
        `0 <= q10 <= q50 <= q90` and attaining `target_coverage` (`0.80`) on validation pixels.
    """
    if not (0.0 < float(target_coverage) < 1.0):
        raise ValueError(f"target_coverage must lie in (0, 1), got {target_coverage}")

    bundle = predict_dataset_outputs(
        model,
        val_loader,
        modality_mode=modality_mode,
        device=device,
        use_amp=False,
    )
    raw_out = bundle["outputs"]
    y_all = np.asarray(bundle["agb"], dtype=np.float64)
    m_all = np.asarray(bundle["agb_valid_mask"], dtype=np.float64)

    mu_all = np.broadcast_to(np.asarray(raw_out["mu"], dtype=np.float64), y_all.shape)
    sig_all = np.broadcast_to(np.asarray(raw_out["sigma"], dtype=np.float64), y_all.shape)
    q10_all = np.broadcast_to(np.asarray(raw_out["q10"], dtype=np.float64), y_all.shape)
    q50_all = np.broadcast_to(np.asarray(raw_out["q50"], dtype=np.float64), y_all.shape)
    q90_all = np.broadcast_to(np.asarray(raw_out["q90"], dtype=np.float64), y_all.shape)

    valid = (
        (m_all > 0.5)
        & np.isfinite(y_all)
        & np.isfinite(mu_all)
        & np.isfinite(sig_all)
        & np.isfinite(q10_all)
        & np.isfinite(q50_all)
        & np.isfinite(q90_all)
    )
    n = int(np.sum(valid))
    if n == 0:
        return {
            "gaussian_scale": 1.0,
            "quantile_scale": 1.0,
            "target_coverage": float(target_coverage),
            "val_raw_gaussian_picp": 0.0,
            "val_calibrated_gaussian_picp": 0.0,
            "val_raw_quantile_picp": 0.0,
            "val_calibrated_quantile_picp": 0.0,
        }

    y = y_all[valid]
    mu = mu_all[valid]
    sig = np.maximum(sig_all[valid], 1e-4)
    q10 = q10_all[valid]
    q50 = q50_all[valid]
    q90 = q90_all[valid]

    raw_g_lo = np.maximum(mu - Z_SCORE_80_CI * sig, 0.0)
    raw_g_hi = mu + Z_SCORE_80_CI * sig
    raw_g_picp = float(np.mean((y >= raw_g_lo) & (y <= raw_g_hi)))
    raw_q_picp = float(np.mean((y >= q10) & (y <= q90)))

    q_level = min(math.ceil((n + 1) * float(target_coverage)) / float(n), 1.0)

    # Exact split-conformal multiplicative score for non-negative Gaussian 80% interval (y >= 0)
    g_scores = np.abs(y - mu) / (Z_SCORE_80_CI * sig)
    gaussian_scale = float(np.clip(np.quantile(g_scores, q_level), 1e-2, 1e3))

    # Asymmetric directional split-conformal score around median q50
    half_low = np.maximum(q50 - q10, 1e-4)
    half_high = np.maximum(q90 - q50, 1e-4)
    q_scores = np.where(y >= q50, (y - q50) / half_high, (q50 - y) / half_low)
    quantile_scale = float(np.clip(np.quantile(q_scores, q_level), 1e-2, 1e3))

    scales = {
        "gaussian_scale": gaussian_scale,
        "quantile_scale": quantile_scale,
        "target_coverage": float(target_coverage),
    }
    cal_out = apply_calibration_scales(
        {"mu": mu, "sigma": sig, "q10": q10, "q50": q50, "q90": q90},
        scales,
    )
    cal_g_picp = float(
        np.mean((y >= np.asarray(cal_out["gaussian_ci80_lower"])) & (y <= np.asarray(cal_out["gaussian_ci80_upper"])))
    )
    cal_q_picp = float(
        np.mean((y >= np.asarray(cal_out["q10"])) & (y <= np.asarray(cal_out["q90"])))
    )

    return {
        "gaussian_scale": gaussian_scale,
        "quantile_scale": quantile_scale,
        "target_coverage": float(target_coverage),
        "val_raw_gaussian_picp": raw_g_picp,
        "val_calibrated_gaussian_picp": cal_g_picp,
        "val_raw_quantile_picp": raw_q_picp,
        "val_calibrated_quantile_picp": cal_q_picp,
    }


def save_checkpoint(
    ckpt_path: str | Path,
    model: CrossModalAGBFusionNet,
    *,
    normalizer: TrainOnlyNormalizer | None = None,
    train_config: TrainConfig | Mapping[str, Any] | None = None,
    calibration_scales: Mapping[str, float] | None = None,
    epoch: int = 0,
    val_metrics: Mapping[str, Any] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save self-describing checkpoint embedding model weights, `TrainOnlyNormalizer`, and val calibration scales."""
    out = Path(ckpt_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(train_config, TrainConfig):
        tcfg_dict: dict[str, Any] | None = train_config.to_dict()
    elif train_config is not None:
        tcfg_dict = dict(train_config)
    else:
        tcfg_dict = None

    payload: dict[str, Any] = {
        "schema": CHECKPOINT_SCHEMA,
        "epoch": int(epoch),
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "normalizer": normalizer.to_dict() if normalizer is not None else None,
        "train_config": tcfg_dict,
        "calibration_scales": (
            {k: float(v) for k, v in calibration_scales.items()}
            if calibration_scales is not None
            else None
        ),
        "val_metrics": dict(val_metrics) if val_metrics is not None else None,
        "extra_metadata": dict(extra_metadata) if extra_metadata is not None else None,
    }
    torch.save(payload, out)
    return out


def load_checkpoint(
    ckpt_path: str | Path,
    device: str | torch.device = "auto",
) -> tuple[CrossModalAGBFusionNet, TrainOnlyNormalizer | None, dict[str, Any]]:
    """Load `CrossModalAGBFusionNet`, embedded `TrainOnlyNormalizer`, and metadata from `ckpt_path`."""
    dev = resolve_device(device)
    ckpt = torch.load(Path(ckpt_path), map_location=dev, weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(
            f"Unsupported checkpoint schema at {ckpt_path}: {ckpt.get('schema') if isinstance(ckpt, dict) else type(ckpt)!r}"
        )

    mcfg = CrossModalAGBFusionConfig.from_dict(ckpt["model_config"])
    model = CrossModalAGBFusionNet(config=mcfg).to(dev)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    norm_dict = ckpt.get("normalizer")
    normalizer = TrainOnlyNormalizer.from_dict(norm_dict) if isinstance(norm_dict, dict) else None

    meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    return model, normalizer, meta


def train_agb_model(
    model: CrossModalAGBFusionNet,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any] | None = None,
    config: TrainConfig | None = None,
    *,
    normalizer: TrainOnlyNormalizer | None = None,
    checkpoint_path: str | Path | None = None,
    device: str | torch.device = "auto",
    calibrate_on_val: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train `CrossModalAGBFusionNet` with variance warmup, cloud dropout, and val-only interval calibration."""
    cfg = config if config is not None else TrainConfig()
    set_reproducible_seed(cfg.seed)
    dev = resolve_device(device)
    model = model.to(dev)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    criterion = CompositeAGBUncertaintyLoss(
        mode=cfg.loss_mode,
        gaussian_weight=cfg.gaussian_weight,
        pinball_weight=cfg.pinball_weight,
        beta=cfg.gaussian_beta,
    ).to(dev)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    amp_dtype, use_scaler = resolve_amp_dtype(dev, cfg.use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if dev.type == "cuda" else None

    t_start = time.perf_counter()
    history: list[dict[str, Any]] = []
    best_val_rmse = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_selected_post_warmup = False

    steps_per_epoch = max(len(train_loader), 1)
    accum_steps = max(int(cfg.grad_accum_steps), 1)
    rng = np.random.default_rng(cfg.seed)

    for epoch in range(1, cfg.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        is_warmup = epoch <= cfg.warmup_mse_epochs

        sum_loss = 0.0
        sum_nll = 0.0
        sum_pin = 0.0
        sum_rmse = 0.0
        num_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader):
            win_start = (step_idx // accum_steps) * accum_steps
            win_end = min(win_start + accum_steps, steps_per_epoch)
            win_size = max(win_end - win_start, 1)
            is_step_boundary = (step_idx + 1) == win_end

            if step_idx == win_start:
                progress = (epoch - 1) + win_start / float(steps_per_epoch)
                lr_now = _cosine_lr(progress, cfg)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

            s1 = batch["s1"].to(dev, non_blocking=True)
            s1_valid_mask = batch["s1_valid_mask"].to(dev, non_blocking=True)
            s2 = batch["s2"].to(dev, non_blocking=True)
            s2_clp = batch["s2_clp"].to(dev, non_blocking=True)
            s2_valid_mask = batch["s2_valid_mask"].to(dev, non_blocking=True)
            agb = batch["agb"].to(dev, non_blocking=True)
            agb_valid_mask = batch["agb_valid_mask"].to(dev, non_blocking=True)

            step_seed = int(cfg.seed * 100_003 + epoch * 1_009 + step_idx * 37)
            s2, s2_clp, s2_valid_mask = _apply_fusion_cloud_augmentation(
                s2, s2_clp, s2_valid_mask, cfg, rng, step_seed
            )

            actx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
            with actx:
                outputs = model(
                    s1=s1,
                    s1_valid_mask=s1_valid_mask,
                    s2=s2,
                    s2_clp=s2_clp,
                    s2_valid_mask=s2_valid_mask,
                    mode=cfg.modality_mode,
                )
                loss_dict = criterion(
                    outputs,
                    agb,
                    valid_mask=agb_valid_mask,
                    fixed_unit_variance=is_warmup,
                )
                loss = loss_dict["loss"]
                if is_warmup and "mu" in outputs and "log_var" in outputs:
                    # Pre-align log_var smoothly toward detached empirical residual log-variance
                    # without attenuating mu's fixed-variance MSE gradient during warmup!
                    target_lv = torch.log((agb.float() - outputs["mu"].detach().float()).pow(2) + 4.0)
                    target_lv = target_lv.clamp(model.config.min_log_var, model.config.max_log_var)
                    loss = loss + 0.10 * _masked_mse(
                        outputs["log_var"].float(), target_lv, agb_valid_mask
                    )
                scaled_loss = loss / float(win_size) if win_size > 1 else loss

            if scaler is not None and use_scaler:
                scaler.scale(scaled_loss).backward()
                if is_step_boundary:
                    scaler.unscale_(optimizer)
                    if cfg.grad_clip_norm > 0.0:
                        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            else:
                scaled_loss.backward()
                if is_step_boundary:
                    if cfg.grad_clip_norm > 0.0:
                        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            sum_loss += float(loss.detach().item())
            sum_nll += float(loss_dict["gaussian_nll"].detach().item())
            sum_pin += float(loss_dict["pinball_loss"].detach().item())
            sum_rmse += float(loss_dict["rmse_monitor"].detach().item())
            num_batches += 1

        denom = max(num_batches, 1)
        ep_rec: dict[str, Any] = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            "is_warmup_mse": bool(is_warmup),
            "train_loss": round(sum_loss / denom, 5),
            "train_gaussian_nll": round(sum_nll / denom, 5),
            "train_pinball_loss": round(sum_pin / denom, 5),
            "train_rmse_mg_ha": round(sum_rmse / denom, 4),
        }

        if val_loader is not None:
            val_eval = evaluate_model(
                model,
                val_loader,
                modality_mode=cfg.modality_mode,
                device=dev,
                calibration_scales=None,
                use_amp=cfg.use_amp,
            )
            val_rmse = float(val_eval["gaussian"]["regression"]["rmse_mg_ha"])
            val_mae = float(val_eval["gaussian"]["regression"]["mae_mg_ha"])
            val_r2 = float(val_eval["gaussian"]["regression"]["r2"])
            val_g_picp = float(val_eval["gaussian"]["interval_80"]["picp"])
            val_q_picp = float(val_eval["quantile"]["interval_80"]["picp"])
            val_gate = float(val_eval["mean_fusion_gate"] or 0.0)

            ep_rec.update(
                {
                    "val_rmse_mg_ha": round(val_rmse, 4),
                    "val_mae_mg_ha": round(val_mae, 4),
                    "val_r2": round(val_r2, 5),
                    "val_gaussian_picp": round(val_g_picp, 4),
                    "val_quantile_picp": round(val_q_picp, 4),
                    "val_mean_fusion_gate": round(val_gate, 4),
                }
            )

            post_warmup = not is_warmup
            if post_warmup and not best_selected_post_warmup:
                is_better = True
            elif post_warmup == best_selected_post_warmup:
                is_better = val_rmse < best_val_rmse
            else:
                is_better = False

            if is_better:
                best_val_rmse = val_rmse
                best_epoch = epoch
                best_selected_post_warmup = post_warmup
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            best_epoch = epoch
            best_val_rmse = sum_rmse / denom
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        ep_sec = time.perf_counter() - ep_t0
        ep_rec["epoch_sec"] = round(ep_sec, 3)
        history.append(ep_rec)

        if verbose:
            if val_loader is not None:
                print(
                    f"[{cfg.modality_mode} | Ep {epoch:02d}/{cfg.epochs:02d}] "
                    f"loss={ep_rec['train_loss']:.3f} | val_RMSE={ep_rec['val_rmse_mg_ha']:.2f} Mg/ha | "
                    f"val_R2={ep_rec['val_r2']:.3f} | PICP80={100.0 * ep_rec['val_gaussian_picp']:.1f}% | "
                    f"gate={ep_rec['val_mean_fusion_gate']:.2f} | {ep_sec:.2f}s",
                    flush=True,
                )
            else:
                print(
                    f"[{cfg.modality_mode} | Ep {epoch:02d}/{cfg.epochs:02d}] "
                    f"loss={ep_rec['train_loss']:.3f} | train_RMSE={ep_rec['train_rmse_mg_ha']:.2f} Mg/ha | {ep_sec:.2f}s",
                    flush=True,
                )

    if best_state is not None:
        model.load_state_dict(copy.deepcopy(best_state))
    model.eval()

    calibration_scales: dict[str, float] | None = None
    best_val_metrics: dict[str, Any] | None = None
    if val_loader is not None:
        if calibrate_on_val:
            calibration_scales = calibrate_interval_scales_on_val(
                model,
                val_loader,
                modality_mode=cfg.modality_mode,
                device=dev,
                target_coverage=cfg.target_coverage,
            )
        best_val_metrics = evaluate_model(
            model,
            val_loader,
            modality_mode=cfg.modality_mode,
            device=dev,
            calibration_scales=calibration_scales,
            use_amp=False,
        )

    wall_time_sec = time.perf_counter() - t_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
        if dev.type == "cuda"
        else 0.0
    )

    saved_path: Path | None = None
    if checkpoint_path is not None:
        saved_path = save_checkpoint(
            checkpoint_path,
            model,
            normalizer=normalizer,
            train_config=cfg,
            calibration_scales=calibration_scales,
            epoch=best_epoch,
            val_metrics=best_val_metrics,
            extra_metadata={
                "wall_time_sec": round(wall_time_sec, 3),
                "peak_cuda_vram_mb": round(peak_vram_mb, 2),
                "device": str(dev),
            },
        )

    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_rmse_mg_ha": round(float(best_val_rmse), 4),
        "best_val_metrics": best_val_metrics,
        "calibration_scales": calibration_scales,
        "best_checkpoint_path": str(saved_path) if saved_path is not None else None,
        "wall_time_sec": round(wall_time_sec, 3),
        "peak_cuda_vram_mb": round(peak_vram_mb, 2),
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "device": str(dev),
        "train_config": cfg.to_dict(),
    }
