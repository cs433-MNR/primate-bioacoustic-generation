"""Reusable Weights & Biases (W&B) experiment monitor for bioacoustic generation models.

Designed to be architecture-agnostic so it can be shared across any future generative architectures.
"""

from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import torch
from omegaconf import DictConfig, OmegaConf

from utils.audio import save_audio
from utils.labels import is_valid_label, label_to_id
from utils.types import AudioTuple, ConfigMapping, DeviceLike, PathLike


@torch.no_grad()
def log_wandb_audio_samples(
    wandb_mod: Optional[Any],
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
    local_dir: Optional[PathLike] = None,
) -> list[Path]:
    """Generate fixed-seed audio previews via `sample_latent_fn`, save locally, and/or log to W&B.

    Args:
        wandb_mod: Imported `wandb` module with an active run, or `None` for local-only previews.
        sample_latent_fn: Callable `(species_idx_tensor, call_idx_tensor) -> z_norm` returning
            normalized latents of shape `(1, T_lat, D_lat)`.
        decode_fn: Callable `z -> AudioTuple` decoding un-normalized latents `(1, T_lat, D_lat)`
            into a `(waveform, sample_rate)` `AudioTuple`.
        mean (torch.Tensor): Per-channel latent mean `(D_lat,)`.
        std (torch.Tensor): Per-channel latent std `(D_lat,)`.
        device (str): Torch device string.
        step (int): Current training epoch or global step.
        preview_pairs (Sequence[Sequence[str]]): Pairs of `(species_name, calltype_name)`
            to synthesize and log.
        local_dir (PathLike | None, optional): If provided, writes `.wav` previews to
            `local_dir / f"ep{step:04d}_{sp}_{ct}.wav"`. Defaults to `None`.

    Returns:
        list[Path]: Paths to locally saved `.wav` preview files (empty if `local_dir` is `None`).
    """
    mean_d = mean.to(device)
    std_d = std.to(device)
    audio_logs = {}
    saved_paths: list[Path] = []
    out_dir = Path(local_dir) if local_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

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

        if out_dir is not None:
            safe_ct = ct_name.replace(" ", "_")
            wav_path = out_dir / f"ep{step:04d}_{sp_name}_{safe_ct}.wav"
            save_audio(wav_path, wav, int(sr))
            saved_paths.append(wav_path)

        if wandb_mod is not None:
            audio_logs[f"samples/{sp_name}_{ct_name}"] = wandb_mod.Audio(
                wav,
                sample_rate=int(sr),
                caption=f"step {step} — {sp_name} {ct_name}",
            )

    if wandb_mod is not None and audio_logs:
        wandb_mod.log(audio_logs, step=step)
    return saved_paths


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
        preview_dir_raw = cfg_dict.get("preview_dir", None)
        self.preview_dir: Optional[Path] = Path(preview_dir_raw) if preview_dir_raw else None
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

    @property
    def previews_enabled(self) -> bool:
        """Return True if audio previews should be generated (for W&B and/or local saving)."""
        return self.sample_every > 0 and (self.active or self.preview_dir is not None)

    def should_sample(self, epoch: int) -> bool:
        """Return True if audio previews should be generated at `epoch`."""
        return self.previews_enabled and (epoch == 1 or epoch % self.sample_every == 0)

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
    ) -> list[Path]:
        """Generate fixed-seed audio previews, saving locally and/or logging to W&B."""
        if not self.previews_enabled:
            return []
        return log_wandb_audio_samples(
            wandb_mod=self._wandb,
            sample_latent_fn=sample_latent_fn,
            decode_fn=decode_fn,
            mean=mean,
            std=std,
            device=device,
            step=step,
            preview_pairs=self.preview_pairs,
            local_dir=self.preview_dir,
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
