"""Training script for `SmallAudioDiT` + Conditional Flow Matching on cached codec latents.

Configured via Hydra (`configs/dit/dit.yaml`) and uses the shared `src/monitoring/` package
for Weights & Biases metric and audio preview logging.

Example CLI usage (Hydra):
    python src/dit/trainer.py
    python src/dit/trainer.py wandb.enabled=true train.epochs=300
    python src/dit/trainer.py --config-name custom_dit
"""

import copy
import time
from pathlib import Path

from typing import Optional

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig

from codec import decode_latent, load_codec
from common.constants import CALL_TYPES, CLASSES
from dataset import CachedLatentDataset, make_balanced_loader, make_eval_loader
from dit import REPAProjector, SmallAudioDiT, augment_latent_batch, flow_matching_loss, sample_ode
from monitoring import WandbMonitor
from utils.types import ConfigSource, DeviceLike
from utils.utils import load_dict_config, resolve_device


def _scheduled_repa_lambda(
    epoch: int,
    total_epochs: int,
    lam_start: float,
    lam_end: float = 0.0,
    anneal_start_frac: float = 1.0,
) -> float:
    """Compute epoch-scheduled REPA weight (constant until `anneal_start_frac`, then linear decay)."""
    if anneal_start_frac >= 1.0 or total_epochs <= 1:
        return float(lam_start)
    progress = float(epoch - 1) / float(max(1, total_epochs - 1))
    if progress <= anneal_start_frac:
        return float(lam_start)
    frac = min(1.0, (progress - anneal_start_frac) / max(1e-8, 1.0 - anneal_start_frac))
    return float(lam_start + (lam_end - lam_start) * frac)


def _unpack_batch(
    batch,
    *,
    has_duration: bool,
    has_repa: bool,
    device: DeviceLike,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Unpack a DataLoader batch from `CachedLatentDataset` and move tensors to `device`."""
    x1 = batch[0].to(device, non_blocking=True)
    sp = batch[1].to(device, non_blocking=True)
    ct = batch[2].to(device, non_blocking=True)
    mask = batch[3].to(device, non_blocking=True)
    idx = 4
    dur = None
    if has_duration:
        dur = batch[idx].to(device, non_blocking=True)
        idx += 1
    repa = None
    if has_repa:
        repa = batch[idx].to(device, non_blocking=True)
    return x1, sp, ct, mask, dur, repa


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: DeviceLike,
    eval_seed: int = 42,
    t_sampling: str = "mixed",
    has_duration: bool = False,
    repa_projector: Optional[nn.Module] = None,
    repa_layer: Optional[int] = None,
    repa_t_min: float = 0.0,
    repa_t_weighting: str = "linear",
) -> tuple[float, Optional[float]]:
    """Compute deterministic validation OT-Flow Matching loss without CFG dropout.

    Always returns pure OT-CFM `val_loss` as the first element so validation curves remain
    directly comparable across REPA and non-REPA runs. When `repa_projector` is provided,
    also returns the validation REPA alignment loss as a diagnostic second element.
    """
    model.eval()
    if repa_projector is not None:
        repa_projector.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(eval_seed)

    has_repa = repa_projector is not None
    total_fm = 0.0
    total_repa = 0.0
    total_samples = 0
    for batch in loader:
        x1, sp, ct, mask, dur, repa = _unpack_batch(
            batch, has_duration=has_duration, has_repa=has_repa, device=device
        )
        if has_repa and repa is not None:
            _, comps = flow_matching_loss(
                model,
                x1,
                sp,
                ct,
                mask,
                cfg_drop=0.0,
                generator=gen,
                t_sampling=t_sampling,
                duration=dur,
                repa_target=repa,
                repa_projector=repa_projector,
                repa_layer=repa_layer,
                repa_lambda=1.0,
                repa_t_min=repa_t_min,
                repa_t_weighting=repa_t_weighting,
                repa_skip_uncond=False,
                return_components=True,
            )
            fm_val = comps["fm"].item()
            repa_val = comps["repa"].item()
        else:
            fm_val = flow_matching_loss(
                model,
                x1,
                sp,
                ct,
                mask,
                cfg_drop=0.0,
                generator=gen,
                t_sampling=t_sampling,
                duration=dur,
            ).item()
            repa_val = 0.0
        bs = x1.shape[0]
        total_fm += fm_val * bs
        total_repa += repa_val * bs
        total_samples += bs
    denom = max(1, total_samples)
    return total_fm / denom, (total_repa / denom if has_repa else None)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999) -> None:
    """Update Exponential Moving Average (EMA) weights in-place.

    Applies `p_ema = decay * p_ema + (1 - decay) * p` across all parameters to
    produce smoother, higher-fidelity weights for generation.

    References: 
        https://leimao.github.io/blog/Exponential-Moving-Average/
    """
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay) # in place operations


def train(cfg: ConfigSource) -> Path:
    """Train `SmallAudioDiT` with OT-Flow Matching, EMA weights, and cosine LR schedule.

    Accepts a Hydra `DictConfig` or a path to a YAML configuration file.

    Args:
        cfg (DictConfig | str | Path): Hydra configuration object or path to a `.yaml`
            config file with `device`, `model`, `train`, and `wandb` sections.

    Returns:
        Path: Path to the saved checkpoint file.
    """
    cfg = load_dict_config(cfg)

    dev = resolve_device(str(cfg.get("device", "auto")))
    print(f"Device: {dev}")

    model_cfg = cfg.model
    train_cfg = cfg.train
    wandb_cfg = cfg.get("wandb", {})
    repa_cfg = cfg.get("repa", {}) or {}
    aug_cfg = cfg.get("aug", {}) or {}

    use_duration_cond = bool(model_cfg.get("use_duration_cond", False))
    use_joint_cond_mlp = bool(model_cfg.get("use_joint_cond_mlp", False))
    repa_enabled = bool(repa_cfg.get("enabled", False))
    repa_cache_raw = repa_cfg.get("cache", None) if repa_enabled else None
    if repa_enabled:
        if not repa_cache_raw:
            raise ValueError(
                "repa.enabled=true requires `repa.cache` to point to a precomputed REPA cache. "
                f"Build one with: uv run python src/dataset/encode_repa.py --latent_cache {train_cfg.cache}"
            )
        if not Path(repa_cache_raw).exists():
            raise FileNotFoundError(
                f"REPA cache not found: {repa_cache_raw}. "
                f"Build it with: uv run python src/dataset/encode_repa.py "
                f"--latent_cache {train_cfg.cache} --out {repa_cache_raw}"
            )

    cache_path = Path(train_cfg.cache)
    batch_size = int(train_cfg.batch_size)
    try:
        dataset = CachedLatentDataset(
            cache_path,
            split="train",
            return_duration=use_duration_cond,
            repa_cache=repa_cache_raw,
        )
        val_dataset = CachedLatentDataset(
            cache_path,
            split="val",
            return_duration=use_duration_cond,
            repa_cache=repa_cache_raw,
        )
    except KeyError:
        print(
            f"Warning: {cache_path} has no 'splits' tensor; training on all cached clips "
            "without a validation split. Re-run `src/dataset/encode.py` to enable splits."
        )
        dataset = CachedLatentDataset(
            cache_path,
            split=None,
            return_duration=use_duration_cond,
            repa_cache=repa_cache_raw,
        )
        val_dataset = None

    sampler_alpha = float(train_cfg.get("sampler_alpha", 0.5))
    sampler_min_count = int(train_cfg.get("sampler_min_count", 10))
    balance_mode = str(train_cfg.get("balance_mode", "pair"))
    length_bucketed = bool(train_cfg.get("length_bucketed", False))
    bucket_pool_mult = int(train_cfg.get("bucket_pool_mult", 8))
    pad_multiple = int(train_cfg.get("pad_multiple", 8))
    cfg_num_workers = train_cfg.get("num_workers", None)
    num_workers = int(cfg_num_workers) if cfg_num_workers is not None else (2 if dev == "cuda" else 0)
    pin_memory = dev == "cuda"

    loader = make_balanced_loader(
        dataset,
        batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        min_count=sampler_min_count,
        alpha=sampler_alpha,
        balance_mode=balance_mode,
        length_bucketed=length_bucketed,
        bucket_pool_mult=bucket_pool_mult,
        pad_multiple=pad_multiple,
    )
    val_loader = (
        make_eval_loader(val_dataset, batch_size, num_workers=num_workers, pin_memory=pin_memory)
        if val_dataset is not None and len(val_dataset) > 0
        else None
    )
    d_lat = dataset.latents.shape[-1]

    d_model = int(model_cfg.d_model)
    n_layers = int(model_cfg.n_layers)
    n_heads = int(model_cfg.n_heads)
    dropout = float(model_cfg.get("dropout", 0.0))
    if d_lat > d_model:
        print(
            f"Warning: codec latent dim d_lat={d_lat} exceeds model.d_model={d_model} "
            f"(bottleneck ratio {d_lat / d_model:.1f}x). For high-dim codecs like DAC (d_lat=1024), "
            f"consider raising model.d_model (e.g., d_model=512, n_heads=8)."
        )

    arch_cfg = dict(
        d_lat=d_lat,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        n_species=len(CLASSES),
        n_calls=len(CALL_TYPES),
        dropout=dropout,
    )
    if use_duration_cond:
        arch_cfg["use_duration_cond"] = True
    if use_joint_cond_mlp:
        arch_cfg["use_joint_cond_mlp"] = True
    model = SmallAudioDiT(**arch_cfg).to(dev)

    # Exponential Moving Average smoothed copy of the model. 
    # Performs better since it smooth out imperfection compared to raw last-step weights, 
    # as they are subject to osciallation. 
    
    ema_model = copy.deepcopy(model).eval()

    for p in ema_model.parameters():
        p.requires_grad_(False)

    repa_projector: Optional[REPAProjector] = None
    repa_lambda = float(repa_cfg.get("lambda", 0.5))
    repa_lambda_end = float(repa_cfg.get("lambda_end", 0.0))
    repa_anneal_start_frac = float(repa_cfg.get("anneal_start_frac", 1.0))
    repa_layer_raw = repa_cfg.get("layer", None)
    repa_layer = int(repa_layer_raw) if repa_layer_raw is not None else max(0, n_layers // 2 - 1)
    repa_t_min = float(repa_cfg.get("t_min", 0.2))
    repa_t_weighting = str(repa_cfg.get("t_weighting", "linear"))
    repa_skip_uncond = bool(repa_cfg.get("skip_uncond", True))
    repa_proj_hidden_raw = repa_cfg.get("proj_hidden_dim", None)
    repa_proj_hidden = int(repa_proj_hidden_raw) if repa_proj_hidden_raw is not None else None
    if repa_enabled:
        assert dataset.repa_dim is not None
        repa_projector = REPAProjector(
            in_dim=d_model,
            out_dim=dataset.repa_dim,
            hidden_dim=repa_proj_hidden,
        ).to(dev)

    aug_enabled = bool(aug_cfg.get("enabled", False))
    aug_max_shift = int(aug_cfg.get("max_shift_frames", 0))
    aug_jitter_std = float(aug_cfg.get("jitter_std", 0.0))
    aug_mixup_prob = float(aug_cfg.get("mixup_prob", 0.0))
    aug_mixup_min_w = float(aug_cfg.get("mixup_min_w", 0.85))
    aug_active = aug_enabled and (aug_max_shift > 0 or aug_jitter_std > 0.0 or aug_mixup_prob > 0.0)

    n_params = sum(p.numel() for p in model.parameters())
    n_val = len(val_dataset) if val_dataset is not None else 0
    extras = []
    if balance_mode != "pair":
        extras.append(f"balance={balance_mode}")
    if use_duration_cond:
        extras.append("duration_cond=on")
    if use_joint_cond_mlp:
        extras.append("joint_cond_mlp=on")
    if length_bucketed:
        extras.append(f"length_bucketed=on(pool={bucket_pool_mult}x,mult={pad_multiple})")
    if aug_active:
        extras.append(
            f"aug=on(shift={aug_max_shift},jitter={aug_jitter_std},mixup={aug_mixup_prob})"
        )
    if repa_enabled and repa_projector is not None:
        n_proj = sum(p.numel() for p in repa_projector.parameters())
        anneal_s = (
            f"->{repa_lambda_end}@{repa_anneal_start_frac:.0%}"
            if repa_anneal_start_frac < 1.0
            else ""
        )
        extras.append(
            f"repa=on(mode={dataset.repa_mode},enc={dataset.repa_encoder},"
            f"layer={repa_layer},lam={repa_lambda}{anneal_s},t_min={repa_t_min},w={repa_t_weighting},"
            f"proj={n_proj / 1e6:.2f}M)"
        )
    extra_str = (" | " + " | ".join(extras)) if extras else ""
    print(
        f"SmallAudioDiT initialized: {n_params:,} params ({n_params / 1e6:.2f}M) | "
        f"codec={dataset.codec_name} (d_lat={d_lat}, sr={dataset.codec_sr} Hz) | "
        f"clips: train={len(dataset)}, val={n_val}{extra_str}"
    )

    epochs = int(train_cfg.epochs)
    lr = float(train_cfg.lr)
    weight_decay = float(train_cfg.get("weight_decay", 1e-2))
    betas = tuple(float(b) for b in train_cfg.get("betas", (0.9, 0.95)))
    eta_min = float(train_cfg.get("eta_min", 1e-6))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    cfg_drop = float(train_cfg.cfg_drop)
    ema_decay = float(train_cfg.ema_decay)
    t_sampling = str(train_cfg.get("t_sampling", "mixed"))
    preview_solver = str(wandb_cfg.get("preview_solver", "midpoint"))
    raw_prev_interval = wandb_cfg.get("preview_cfg_interval", (0.0, 1.0))
    preview_cfg_interval = (float(raw_prev_interval[0]), float(raw_prev_interval[1]))
    save_every = int(train_cfg.save_every)
    val_every = int(train_cfg.get("val_every", 1))
    val_seed = int(train_cfg.get("val_seed", 42))

    opt_params = list(model.parameters())
    if repa_projector is not None:
        opt_params += list(repa_projector.parameters())

    optimizer = torch.optim.AdamW(
        opt_params, lr=lr, weight_decay=weight_decay, betas=betas
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=eta_min
    )

    ckpt_path = Path(train_cfg.ckpt)
    last_ckpt_path = ckpt_path.with_name(f"{ckpt_path.stem}_last{ckpt_path.suffix}")
    ckpt_dir_raw = train_cfg.get("ckpt_dir", None)
    snapshot_dir = Path(ckpt_dir_raw) if ckpt_dir_raw else (ckpt_path.parent / "checkpoints")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    if save_every > 0:
        snapshot_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    start_epoch = 1

    resume_raw = train_cfg.get("resume", None)
    if resume_raw:
        resume_path = Path(resume_raw)
        resume_ckpt = torch.load(resume_path, map_location=dev, weights_only=True)
        model.load_state_dict(resume_ckpt["model"])
        if "ema" in resume_ckpt:
            ema_model.load_state_dict(resume_ckpt["ema"])
        if repa_projector is not None and "repa_projector" in resume_ckpt:
            repa_projector.load_state_dict(resume_ckpt["repa_projector"])
        if "optimizer" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
        if "scheduler" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler"])
            scheduler.T_max = epochs
        best_loss = float(resume_ckpt.get("best_loss", resume_ckpt.get("val_loss", resume_ckpt.get("loss", float("inf")))))
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        print(
            f"Resumed from {resume_path} (epoch {start_epoch - 1} -> {epochs}, "
            f"best_loss={best_loss:.5f})"
        )

    run_meta = {
        **arch_cfg,
        "use_duration_cond": use_duration_cond,
        "use_joint_cond_mlp": use_joint_cond_mlp,
        "codec": dataset.codec_name,
        "codec_sr": dataset.codec_sr,
        "codec_stride": dataset.codec_stride,
        "codec_kwargs": dataset.codec_kwargs,
        "max_frames": dataset.max_frames,
        "n_params": n_params,
        "n_clips": len(dataset),
        "n_train_clips": len(dataset),
        "n_val_clips": n_val,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "cfg_drop": cfg_drop,
        "ema_decay": ema_decay,
        "t_sampling": t_sampling,
        "sampler_alpha": sampler_alpha,
        "sampler_min_count": sampler_min_count,
        "balance_mode": balance_mode,
        "length_bucketed": length_bucketed,
        "bucket_pool_mult": bucket_pool_mult,
        "pad_multiple": pad_multiple,
        "aug_enabled": aug_active,
        "aug_max_shift": aug_max_shift if aug_active else 0,
        "aug_jitter_std": aug_jitter_std if aug_active else 0.0,
        "aug_mixup_prob": aug_mixup_prob if aug_active else 0.0,
        "repa_enabled": repa_enabled,
        "repa_mode": dataset.repa_mode,
        "repa_encoder": dataset.repa_encoder,
        "repa_lambda": repa_lambda if repa_enabled else 0.0,
        "repa_lambda_end": repa_lambda_end if repa_enabled else 0.0,
        "repa_anneal_start_frac": repa_anneal_start_frac if repa_enabled else 1.0,
        "repa_layer": repa_layer if repa_enabled else None,
        "repa_t_min": repa_t_min if repa_enabled else None,
        "repa_t_weighting": repa_t_weighting if repa_enabled else None,
    }
    default_run_name = f"dit-{dataset.codec_name}-d{d_model}-l{n_layers}"

    with WandbMonitor(wandb_cfg, run_config=run_meta, default_run_name=default_run_name) as monitor:
        preview_codec = None
        if monitor.previews_enabled:
            preview_codec = load_codec(dataset.codec_name, device=dev, **dataset.codec_kwargs)

        for epoch in range(start_epoch, epochs + 1):
            t0 = time.time()
            model.train()
            if repa_projector is not None:
                repa_projector.train()
            cur_repa_lambda = (
                _scheduled_repa_lambda(
                    epoch, epochs, repa_lambda, repa_lambda_end, repa_anneal_start_frac
                )
                if repa_enabled
                else 0.0
            )
            running_loss = 0.0
            running_fm = 0.0
            running_repa = 0.0
            running_gnorm = 0.0
            for batch in loader:
                x1, sp, ct, mask, dur, repa = _unpack_batch(
                    batch, has_duration=use_duration_cond, has_repa=repa_enabled, device=dev
                )
                if aug_active:
                    x1, mask, dur, repa = augment_latent_batch(
                        x1,
                        sp,
                        ct,
                        mask,
                        duration=dur,
                        repa_target=repa,
                        codec_sr=dataset.codec_sr,
                        codec_stride=dataset.codec_stride,
                        max_shift_frames=aug_max_shift,
                        jitter_std=aug_jitter_std,
                        mixup_prob=aug_mixup_prob,
                        mixup_min_w=aug_mixup_min_w,
                    )

                optimizer.zero_grad(set_to_none=True)
                if repa_enabled and cur_repa_lambda > 0.0:
                    loss, comps = flow_matching_loss(
                        model,
                        x1,
                        sp,
                        ct,
                        mask,
                        cfg_drop=cfg_drop,
                        t_sampling=t_sampling,
                        duration=dur,
                        repa_target=repa,
                        repa_projector=repa_projector,
                        repa_layer=repa_layer,
                        repa_lambda=cur_repa_lambda,
                        repa_t_min=repa_t_min,
                        repa_t_weighting=repa_t_weighting,
                        repa_skip_uncond=repa_skip_uncond,
                        return_components=True,
                    )
                    running_fm += comps["fm"].item()
                    running_repa += comps["repa"].item()
                else:
                    loss = flow_matching_loss(
                        model,
                        x1,
                        sp,
                        ct,
                        mask,
                        cfg_drop=cfg_drop,
                        t_sampling=t_sampling,
                        duration=dur,
                    )
                    running_fm += loss.item()
                loss.backward()
                gnorm = nn.utils.clip_grad_norm_(opt_params, max_norm=grad_clip)
                optimizer.step()

                # In place helding the EMA model updated
                update_ema(ema_model, model, decay=ema_decay)

                running_loss += loss.item()
                running_gnorm += float(gnorm)

            scheduler.step()
            n_batches = max(1, len(loader))
            avg_loss = running_loss / n_batches
            avg_fm = running_fm / n_batches
            avg_repa = running_repa / n_batches
            avg_gnorm = running_gnorm / n_batches

            val_loss = None
            val_repa_loss = None
            if val_loader is not None and (
                epoch == 1 or epoch == epochs or epoch % max(1, val_every) == 0
            ):
                val_loss, val_repa_loss = evaluate_loss(
                    ema_model,
                    val_loader,
                    dev,
                    eval_seed=val_seed,
                    t_sampling=t_sampling,
                    has_duration=use_duration_cond,
                    repa_projector=repa_projector,
                    repa_layer=repa_layer if repa_enabled else None,
                    repa_t_min=repa_t_min,
                    repa_t_weighting=repa_t_weighting,
                )

            epoch_sec = time.time() - t0
            cur_lr = scheduler.get_last_lr()[0]

            # Track best checkpoint by pure OT-CFM validation loss when available, else train FM loss
            tracked_loss = val_loss if val_loss is not None else avg_fm
            improved = tracked_loss < best_loss

            if epoch == 1 or epoch % 10 == 0 or improved:
                val_str = f" | val_loss={val_loss:.5f}" if val_loss is not None else ""
                repa_str = (
                    f" | fm={avg_fm:.5f} | repa={avg_repa:.4f}"
                    + (f" (val_repa={val_repa_loss:.4f})" if val_repa_loss is not None else "")
                    if repa_enabled
                    else ""
                )
                print(
                    f"Epoch {epoch:04d}/{epochs} | loss={avg_loss:.5f}{repa_str}{val_str} | "
                    f"gnorm={avg_gnorm:.3f} | lr={cur_lr:.2e} | {epoch_sec:.1f}s"
                )

            save_snapshot = save_every > 0 and (epoch % save_every == 0)
            save_last = save_snapshot or epoch == epochs
            if improved or save_last:
                if improved:
                    best_loss = tracked_loss
                ckpt_payload = {
                    "codec": dataset.codec_name,
                    "codec_sr": dataset.codec_sr,
                    "codec_stride": dataset.codec_stride,
                    "codec_kwargs": dataset.codec_kwargs,
                    "max_frames": dataset.max_frames,
                    "cfg": arch_cfg,
                    "model": model.state_dict(),
                    "ema": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "mean": dataset.mean,
                    "std": dataset.std,
                    "epoch": epoch,
                    "loss": avg_loss,
                    "fm_loss": avg_fm,
                    "best_loss": best_loss,
                }
                if repa_projector is not None:
                    ckpt_payload["repa_projector"] = repa_projector.state_dict()
                    ckpt_payload["repa_loss"] = avg_repa
                    ckpt_payload["repa_cfg"] = {
                        "encoder": dataset.repa_encoder,
                        "mode": dataset.repa_mode,
                        "embed_dim": dataset.repa_dim,
                        "layer": repa_layer,
                        "lambda": repa_lambda,
                        "t_min": repa_t_min,
                        "t_weighting": repa_t_weighting,
                        "skip_uncond": repa_skip_uncond,
                        "proj_hidden_dim": repa_proj_hidden,
                    }
                if val_loss is not None:
                    ckpt_payload["val_loss"] = val_loss
                if val_repa_loss is not None:
                    ckpt_payload["val_repa_loss"] = val_repa_loss
                if improved:
                    torch.save(ckpt_payload, ckpt_path)
                if save_snapshot:
                    ep_ckpt_path = snapshot_dir / f"{ckpt_path.stem}_ep{epoch:04d}{ckpt_path.suffix}"
                    torch.save(ckpt_payload, ep_ckpt_path)
                if save_last:
                    torch.save(ckpt_payload, last_ckpt_path)

            metrics = {
                "train/loss": avg_loss,
                "train/grad_norm": avg_gnorm,
                "train/lr": cur_lr,
                "train/epoch_sec": epoch_sec,
            }
            if repa_enabled:
                metrics["train/fm_loss"] = avg_fm
                metrics["train/repa_loss"] = avg_repa
                metrics["train/repa_lambda"] = cur_repa_lambda
            if val_loss is not None:
                metrics["val/loss"] = val_loss
                metrics["val/best_loss"] = best_loss
            else:
                metrics["train/best_loss"] = best_loss
            if val_repa_loss is not None:
                metrics["val/repa_loss"] = val_repa_loss
            monitor.log_metrics(metrics, step=epoch)

            if preview_codec is not None and monitor.should_sample(epoch):
                def _sample_preview(sp_t: torch.Tensor, ct_t: torch.Tensor) -> torch.Tensor:
                    n_fr = dataset.median_frames_for_pair(int(sp_t.item()), int(ct_t.item()))
                    dur_s = float(n_fr * dataset.codec_stride) / float(dataset.codec_sr)
                    return sample_ode(
                        ema_model,
                        shape=(1, n_fr, d_lat),
                        species=sp_t,
                        calltype=ct_t,
                        steps=monitor.preview_steps,
                        cfg_species=monitor.preview_cfg_species,
                        cfg_call=monitor.preview_cfg_call,
                        seed=monitor.preview_seed,
                        device=dev,
                        solver=preview_solver,
                        duration=dur_s if use_duration_cond else None,
                        cfg_interval=preview_cfg_interval,
                    )

                saved_previews = monitor.log_audio_previews(
                    sample_latent_fn=_sample_preview,
                    decode_fn=lambda z: decode_latent(preview_codec, z, mono=True),
                    mean=dataset.mean,
                    std=dataset.std,
                    device=dev,
                    step=epoch,
                )
                if saved_previews:
                    print(f"  Saved {len(saved_previews)} preview clips -> {saved_previews[0].parent}")

    print(
        f"Training done. Best loss={best_loss:.5f}. "
        f"Best: {ckpt_path} | Last: {last_ckpt_path} | Snapshots: {snapshot_dir}"
    )
    return ckpt_path


_CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "configs" / "dit")


@hydra.main(version_base=None, config_path=_CONFIG_DIR, config_name="dit")
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint for training `SmallAudioDiT`."""
    train(cfg)


if __name__ == "__main__":
    main()
