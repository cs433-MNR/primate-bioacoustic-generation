"""Training script for `SmallAudioDiT` + Conditional Flow Matching on cached codec latents.

Configured via Hydra (`configs/dit.yaml`) and uses the shared `src/monitoring/` package
for Weights & Biases metric and audio preview logging.

Example CLI usage (Hydra):
    python src/dit/train.py
    python src/dit/train.py wandb.enabled=true train.epochs=300
    python src/dit/train.py --config-name custom_dit
"""

import copy
import sys
import time
from pathlib import Path

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig

from codec import decode_latent, load_codec
from common.constants import CALL_TYPES, CLASSES
from dataset import CachedLatentDataset, make_balanced_loader
from dit.dit import SmallAudioDiT, flow_matching_loss, sample_ode
from monitoring import WandbMonitor
from utils.utils import load_dict_config, resolve_device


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


def train(cfg: DictConfig | str | Path) -> Path:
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

    dataset = CachedLatentDataset(Path(train_cfg.cache))
    loader = make_balanced_loader(dataset, int(train_cfg.batch_size))
    d_lat = dataset.latents.shape[-1]

    d_model = int(model_cfg.d_model)
    n_layers = int(model_cfg.n_layers)
    n_heads = int(model_cfg.n_heads)

    arch_cfg = dict(
        d_lat=d_lat,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        n_species=len(CLASSES),
        n_calls=len(CALL_TYPES),
    )
    model = SmallAudioDiT(**arch_cfg).to(dev)

    # Exponential Moving Average smoothed copy of the model. 
    # Performs better since it smooth out imperfection compared to raw last-step weights, 
    # as they are subject to osciallation. 
    # see: 
    ema_model = copy.deepcopy(model).eval()

    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"SmallAudioDiT initialized: {n_params:,} params ({n_params / 1e6:.2f}M) | "
        f"codec={dataset.codec_name} (d_lat={d_lat}, sr={dataset.codec_sr} Hz)"
    )

    epochs = int(train_cfg.epochs)
    lr = float(train_cfg.lr)
    weight_decay = float(train_cfg.get("weight_decay", 1e-2))
    betas = tuple(float(b) for b in train_cfg.get("betas", (0.9, 0.95)))
    eta_min = float(train_cfg.get("eta_min", 1e-6))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    cfg_drop = float(train_cfg.cfg_drop)
    ema_decay = float(train_cfg.ema_decay)
    save_every = int(train_cfg.save_every)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=eta_min
    )

    ckpt_path = Path(train_cfg.ckpt)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    run_meta = {
        **arch_cfg,
        "codec": dataset.codec_name,
        "codec_sr": dataset.codec_sr,
        "codec_stride": dataset.codec_stride,
        "max_frames": dataset.max_frames,
        "n_params": n_params,
        "n_clips": len(dataset),
        "epochs": epochs,
        "batch_size": int(train_cfg.batch_size),
        "lr": lr,
        "cfg_drop": cfg_drop,
        "ema_decay": ema_decay,
    }
    default_run_name = f"dit-{dataset.codec_name}-d{d_model}-l{n_layers}"

    with WandbMonitor(wandb_cfg, run_config=run_meta, default_run_name=default_run_name) as monitor:
        preview_codec = None
        if monitor.active and monitor.sample_every > 0:
            preview_codec = load_codec(dataset.codec_name, device=dev)

        for epoch in range(1, epochs + 1):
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
                loss = flow_matching_loss(model, x1, sp, ct, mask, cfg_drop=cfg_drop)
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
            epoch_sec = time.time() - t0
            cur_lr = scheduler.get_last_lr()[0]

            if epoch == 1 or epoch % 10 == 0 or avg_loss < best_loss:
                print(
                    f"Epoch {epoch:04d}/{epochs} | loss={avg_loss:.5f} | "
                    f"gnorm={avg_gnorm:.3f} | lr={cur_lr:.2e} | {epoch_sec:.1f}s"
                )

            if avg_loss < best_loss or epoch % save_every == 0:
                if avg_loss < best_loss:
                    best_loss = avg_loss
                torch.save(
                    {
                        "codec": dataset.codec_name,
                        "codec_sr": dataset.codec_sr,
                        "codec_stride": dataset.codec_stride,
                        "max_frames": dataset.max_frames,
                        "cfg": arch_cfg,
                        "model": model.state_dict(),
                        "ema": ema_model.state_dict(),
                        "mean": dataset.mean,
                        "std": dataset.std,
                        "epoch": epoch,
                        "loss": avg_loss,
                    },
                    ckpt_path,
                )

            monitor.log_metrics(
                {
                    "train/loss": avg_loss,
                    "train/best_loss": best_loss,
                    "train/grad_norm": avg_gnorm,
                    "train/lr": cur_lr,
                    "train/epoch_sec": epoch_sec,
                },
                step=epoch,
            )

            if preview_codec is not None and monitor.should_sample(epoch):
                monitor.log_audio_previews(
                    sample_latent_fn=lambda sp_t, ct_t: sample_ode(
                        ema_model,
                        shape=(1, dataset.max_frames, d_lat),
                        species=sp_t,
                        call_type=ct_t,
                        steps=monitor.preview_steps,
                        cfg_species=monitor.preview_cfg_species,
                        cfg_call=monitor.preview_cfg_call,
                        seed=monitor.preview_seed,
                        device=dev,
                    ),
                    decode_fn=lambda z: decode_latent(preview_codec, z, mono=True),
                    sample_rate=preview_codec.sample_rate,
                    mean=dataset.mean,
                    std=dataset.std,
                    device=dev,
                    step=epoch,
                )

    print(f"Training done. Best loss={best_loss:.5f}. Checkpoint saved to {ckpt_path}")
    return ckpt_path


@hydra.main(version_base=None, config_path="../../configs", config_name="dit")
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint for training `SmallAudioDiT`."""
    train(cfg)


if __name__ == "__main__":
    main()
