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

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig

from codec import decode_latent, load_codec
from common.constants import CALL_TYPES, CLASSES
from dataset import CachedLatentDataset, make_balanced_loader, make_eval_loader
from dit import SmallAudioDiT, flow_matching_loss, sample_ode
from monitoring import WandbMonitor
from utils.types import ConfigSource, DeviceLike
from utils.utils import load_dict_config, resolve_device


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: DeviceLike,
    eval_seed: int = 42,
    t_sampling: str = "mixed",
) -> float:
    """Compute deterministic validation OT-Flow Matching loss without CFG dropout."""
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(eval_seed)

    total_loss = 0.0
    total_samples = 0
    for x1, sp, ct, mask in loader:
        x1 = x1.to(device, non_blocking=True)
        sp = sp.to(device, non_blocking=True)
        ct = ct.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        loss = flow_matching_loss(
            model, x1, sp, ct, mask, cfg_drop=0.0, generator=gen, t_sampling=t_sampling
        )
        bs = x1.shape[0]
        total_loss += loss.item() * bs
        total_samples += bs
    return total_loss / max(1, total_samples)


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

    cache_path = Path(train_cfg.cache)
    batch_size = int(train_cfg.batch_size)
    try:
        dataset = CachedLatentDataset(cache_path, split="train")
        val_dataset = CachedLatentDataset(cache_path, split="val")
    except KeyError:
        print(
            f"Warning: {cache_path} has no 'splits' tensor; training on all cached clips "
            "without a validation split. Re-run `src/dataset/encode.py` to enable splits."
        )
        dataset = CachedLatentDataset(cache_path, split=None)
        val_dataset = None

    sampler_alpha = float(train_cfg.get("sampler_alpha", 0.5))
    sampler_min_count = int(train_cfg.get("sampler_min_count", 10))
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
    model = SmallAudioDiT(**arch_cfg).to(dev)

    # Exponential Moving Average smoothed copy of the model. 
    # Performs better since it smooth out imperfection compared to raw last-step weights, 
    # as they are subject to osciallation. 
    
    ema_model = copy.deepcopy(model).eval()

    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    n_val = len(val_dataset) if val_dataset is not None else 0
    print(
        f"SmallAudioDiT initialized: {n_params:,} params ({n_params / 1e6:.2f}M) | "
        f"codec={dataset.codec_name} (d_lat={d_lat}, sr={dataset.codec_sr} Hz) | "
        f"clips: train={len(dataset)}, val={n_val}"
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
    save_every = int(train_cfg.save_every)
    val_every = int(train_cfg.get("val_every", 1))
    val_seed = int(train_cfg.get("val_seed", 42))

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas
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
    }
    default_run_name = f"dit-{dataset.codec_name}-d{d_model}-l{n_layers}"

    with WandbMonitor(wandb_cfg, run_config=run_meta, default_run_name=default_run_name) as monitor:
        preview_codec = None
        if monitor.previews_enabled:
            preview_codec = load_codec(dataset.codec_name, device=dev, **dataset.codec_kwargs)

        for epoch in range(start_epoch, epochs + 1):
            t0 = time.time()
            model.train()
            running_loss = 0.0
            running_gnorm = 0.0
            for x1, sp, ct, mask in loader:
                x1 = x1.to(dev, non_blocking=True)
                sp = sp.to(dev, non_blocking=True)
                ct = ct.to(dev, non_blocking=True)
                mask = mask.to(dev, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                loss = flow_matching_loss(
                    model, x1, sp, ct, mask, cfg_drop=cfg_drop, t_sampling=t_sampling
                )
                loss.backward()
                gnorm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()

                # In place helding the EMA model updated
                update_ema(ema_model, model, decay=ema_decay)

                running_loss += loss.item()
                running_gnorm += float(gnorm)

            scheduler.step()
            n_batches = max(1, len(loader))
            avg_loss = running_loss / n_batches
            avg_gnorm = running_gnorm / n_batches

            val_loss = None
            if val_loader is not None and (
                epoch == 1 or epoch == epochs or epoch % max(1, val_every) == 0
            ):
                val_loss = evaluate_loss(
                    ema_model, val_loader, dev, eval_seed=val_seed, t_sampling=t_sampling
                )

            epoch_sec = time.time() - t0
            cur_lr = scheduler.get_last_lr()[0]

            # Track best checkpoint by validation loss when available, else train loss
            tracked_loss = val_loss if val_loss is not None else avg_loss
            improved = tracked_loss < best_loss

            if epoch == 1 or epoch % 10 == 0 or improved:
                val_str = f" | val_loss={val_loss:.5f}" if val_loss is not None else ""
                print(
                    f"Epoch {epoch:04d}/{epochs} | loss={avg_loss:.5f}{val_str} | "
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
                    "best_loss": best_loss,
                }
                if val_loss is not None:
                    ckpt_payload["val_loss"] = val_loss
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
            if val_loss is not None:
                metrics["val/loss"] = val_loss
                metrics["val/best_loss"] = best_loss
            else:
                metrics["train/best_loss"] = best_loss
            monitor.log_metrics(metrics, step=epoch)

            if preview_codec is not None and monitor.should_sample(epoch):
                saved_previews = monitor.log_audio_previews(
                    sample_latent_fn=lambda sp_t, ct_t: sample_ode(
                        ema_model,
                        shape=(
                            1,
                            dataset.median_frames_for_pair(int(sp_t.item()), int(ct_t.item())),
                            d_lat,
                        ),
                        species=sp_t,
                        calltype=ct_t,
                        steps=monitor.preview_steps,
                        cfg_species=monitor.preview_cfg_species,
                        cfg_call=monitor.preview_cfg_call,
                        seed=monitor.preview_seed,
                        device=dev,
                        solver=preview_solver,
                    ),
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
