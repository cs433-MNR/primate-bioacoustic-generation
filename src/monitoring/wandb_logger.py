"""Reusable Weights & Biases (W&B) experiment monitor for bioacoustic generation models.

Designed to be architecture-agnostic so it can be shared across any future generative architectures.
"""

from typing import Any, Callable, Mapping, Optional, Sequence

import torch
from omegaconf import DictConfig, OmegaConf

from utils.labels import is_valid_label, label_to_id
from utils.types import AudioTuple, ConfigMapping, DeviceLike


@torch.no_grad()
def log_wandb_audio_samples(
    wandb_mod: Any,
    sample_latent_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    decode_fn: Callable[[torch.Tensor], AudioTuple],
    mean: torch.Tensor,
    std: torch.Tensor,
    device: DeviceLike,
    step: int,
    preview_pairs: Sequence[Sequence[str]] = (
        ("Diana", "Alarm"),
        ("Badius", "Copulation"),
        ("Polykomus", "Alarm"),
    ),
) -> None:
    """Generate fixed-seed audio previews via `sample_latent_fn` and log them to W&B.

    Args:
        wandb_mod: Imported `wandb` module with an active run.
        sample_latent_fn: Callable `(species_idx_tensor, call_idx_tensor) -> z_norm` returning normalized latents of shape `(1, T_lat, D_lat)`.
        decode_fn: Callable `z -> AudioTuple` decoding un-normalized latents `(1, T_lat, D_lat)`
            into a `(waveform, sample_rate)` `AudioTuple`.
        mean (torch.Tensor): Per-channel latent mean `(D_lat,)`.
        std (torch.Tensor): Per-channel latent std `(D_lat,)`.
        device (str): Torch device string.
        step (int): Current training epoch or global step.
        preview_pairs (Sequence[Sequence[str]]): Pairs of `(species_name, calltype_name)`
            to synthesize and log.
    """
    mean_d = mean.to(device)
    std_d = std.to(device)
    audio_logs = {}

    for sp_name, ct_name in preview_pairs:
        if not is_valid_label((sp_name, ct_name), "both"):
            continue
        sp_id, ct_id = label_to_id((sp_name, ct_name), "both")  # type: ignore[misc]
        sp = torch.tensor([sp_id], dtype=torch.long, device=device)
        ct = torch.tensor([ct_id], dtype=torch.long, device=device)

        z_norm = sample_latent_fn(sp, ct)
        z = z_norm * std_d + mean_d
        wav_t, sr = decode_fn(z)
        wav = wav_t.squeeze().cpu().numpy() if isinstance(wav_t, torch.Tensor) else wav_t.squeeze()

        audio_logs[f"samples/{sp_name}_{ct_name}"] = wandb_mod.Audio(
            wav,
            sample_rate=int(sr),
            caption=f"step {step} — {sp_name} {ct_name}",
        )

    if audio_logs:
        wandb_mod.log(audio_logs, step=step)


class WandbMonitor:
    """Architecture-agnostic Weights & Biases session manager and metric/audio logger.

    Args:
        wandb_cfg (DictConfig | Mapping[str, Any]): W&B configuration section containing
            `enabled`, `project`, `entity`, `run_name`, `mode`, `sample_every`, and
            optional preview parameters (`preview_pairs`, `preview_steps`, etc.).
        run_config (Mapping[str, Any] | DictConfig | None): Full experiment hyperparameter
            dictionary to record in W&B.
        default_run_name (str | None): Fallback run name if `wandb_cfg.run_name` is null.
    """

    def __init__(
        self,
        wandb_cfg: ConfigMapping,
        run_config: Optional[ConfigMapping] = None,
        default_run_name: Optional[str] = None,
    ) -> None:
        if isinstance(wandb_cfg, DictConfig):
            cfg_dict = OmegaConf.to_container(wandb_cfg, resolve=True)
        else:
            cfg_dict = dict(wandb_cfg)

        self.enabled: bool = bool(cfg_dict.get("enabled", False))
        self.sample_every: int = int(cfg_dict.get("sample_every", 50))
        self.preview_pairs = cfg_dict.get(
            "preview_pairs", [("Diana", "Alarm"), ("Badius", "Copulation"), ("Polykomus", "Alarm")]
        )
        self.preview_steps: int = int(cfg_dict.get("preview_steps", 20))
        self.preview_cfg_species: float = float(cfg_dict.get("preview_cfg_species", 3.0))
        self.preview_cfg_call: float = float(cfg_dict.get("preview_cfg_call", 3.0))
        self.preview_seed: int = int(cfg_dict.get("preview_seed", 42))

        self._wandb = None
        if self.enabled:
            import wandb

            if isinstance(run_config, DictConfig):
                flat_config = OmegaConf.to_container(run_config, resolve=True)
            elif run_config is not None:
                flat_config = dict(run_config)
            else:
                flat_config = {}

            self._wandb = wandb
            self._wandb.init(
                project=cfg_dict.get("project", "taiprimates-dit"),
                entity=cfg_dict.get("entity"),
                name=cfg_dict.get("run_name") or default_run_name,
                mode=cfg_dict.get("mode", "online"),
                config=flat_config,
            )

    @property
    def active(self) -> bool:
        """Return True if W&B logging is enabled and initialized."""
        return self._wandb is not None

    def should_sample(self, epoch: int) -> bool:
        """Return True if audio previews should be logged at `epoch`."""
        return self.active and self.sample_every > 0 and (epoch == 1 or epoch % self.sample_every == 0)

    def log_metrics(self, metrics: Mapping[str, Any], step: int) -> None:
        """Log a dictionary of scalar metrics at `step`."""
        if self._wandb is not None:
            self._wandb.log(dict(metrics), step=step)

    def log_audio_previews(
        self,
        sample_latent_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        decode_fn: Callable[[torch.Tensor], AudioTuple],
        mean: torch.Tensor,
        std: torch.Tensor,
        device: DeviceLike,
        step: int,
    ) -> None:
        """Generate and log fixed-seed audio previews at `step` if enabled."""
        if self._wandb is None:
            return
        log_wandb_audio_samples(
            wandb_mod=self._wandb,
            sample_latent_fn=sample_latent_fn,
            decode_fn=decode_fn,
            mean=mean,
            std=std,
            device=device,
            step=step,
            preview_pairs=self.preview_pairs,
        )

    def finish(self) -> None:
        """Close the active W&B run if initialized."""
        if self._wandb is not None:
            self._wandb.finish()
            self._wandb = None

    def __enter__(self) -> "WandbMonitor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.finish()
