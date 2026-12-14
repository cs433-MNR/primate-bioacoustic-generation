"""Synthesis and attribute-manipulation module for `SmallAudioDiT`.

Supports three usage modes:
1. **Hydra CLI (YAML config + overrides)**:
       python src/dit/generation.py
       python src/dit/generation.py generation.species=Diana generation.n_samples=8
       python src/dit/generation.py --config-name custom_dit
2. **Full argparse CLI (explicit flags)**:
       python src/dit/generation.py --ckpt out/dit/dit_encodec.pt \\
           --species Diana --calltype Alarm --cfg_species 3.5 --n_samples 4
3. **Python / Notebook API**:
       # From a checkpoint or YAML config:
       audio, paths = synth(ckpt="out/dit/dit_encodec.pt", species="Diana", out_dir=None)
       audio, paths = synth(cfg="configs/dit/dit.yaml", species="Badius")
       # From an already-loaded model & codec in memory (audio is an AudioTuple `(wavs, sr)`):
       (wavs, sr), paths = synth(model=ema_model, codec=codec, mean=mean, std=std,
                                 species="Diana", calltype="Alarm", out_dir=None)
"""

import argparse
from dataclasses import dataclass
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from codec import AudioCodec, decode_latent, encode_audio, load_codec
from common.constants import CALL_TYPES, CLASSES
from dit import SmallAudioDiT, sample_ode
from utils.audio import load_audio, save_audio
from utils.labels import label_to_id
from utils.types import AudioInput, AudioTuple, ConfigSource, PathLike
from utils.utils import load_config_section, pick_config, resolve_device

_CLI_FLAGS = {
    "--ckpt",
    "--out_dir",
    "--device",
    "--species",
    "--calltype",
    "--n_samples",
    "--duration",
    "--steps",
    "--solver",
    "--cfg_species",
    "--cfg_call",
    "--cfg_t_min",
    "--cfg_t_max",
    "--source_wav",
    "--strength",
    "--seed",
    "--save_latents",
    "--latents_only",
}


@torch.no_grad()
def generate_latents(
    cfg: Optional[ConfigSource] = None,
    *,
    model: Optional[SmallAudioDiT] = None,
    codec: Optional[AudioCodec] = None,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
    max_frames: Optional[int] = None,
    codec_sr: Optional[int] = None,
    codec_stride: Optional[int] = None,
    ckpt: Optional[PathLike] = None,
    device: Optional[str] = None,
    species: Optional[str] = None,
    calltype: Optional[str] = None,
    n_samples: Optional[int] = None,
    duration: Optional[float] = None,
    steps: Optional[int] = None,
    solver: Optional[str] = None,
    cfg_species: Optional[float] = None,
    cfg_call: Optional[float] = None,
    cfg_interval: Optional[Sequence[float]] = None,
    source_wav: Optional[AudioInput] = None,
    strength: Optional[float] = None,
    seed: Optional[int] = None,
    out_latents: Optional[PathLike] = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Generate or edit codec latents with `SmallAudioDiT` without decoding to waveforms.

    Useful for latent-space evaluation (e.g., `eval.LatentGaussianMixture`), visualizations,
    or batching decoding separately. When `source_wav` is `None`, the audio codec is not
    loaded at all.

    Args:
        cfg: Optional Hydra `DictConfig` or YAML path.
        model: Optional preloaded `SmallAudioDiT` in eval mode (skips loading `ckpt`).
        codec: Optional preloaded `AudioCodec` (only needed when `source_wav` is set).
        mean: Per-channel latent mean `(D_lat,)` when `model` is passed.
        std: Per-channel latent std `(D_lat,)` when `model` is passed.
        max_frames: Maximum latent frame count when `model` is passed.
        codec_sr: Codec sample rate in Hz when `model` is passed without `codec`.
        codec_stride: Codec stride in samples when `model` is passed without `codec`.
        ckpt: Path to trained checkpoint `.pt` file.
        device: Torch device (`"auto"`, `"cuda"`, `"mps"`, or `"cpu"`).
        species: Target species in `CLASSES`, or `"none"` for unconstrained.
        calltype: Target call type in `CALL_TYPES`, or `"none"` for unconstrained.
        n_samples: Number of latent sequences to generate.
        duration: Target clip duration in seconds (ignored when `source_wav` is set).
        steps: Number of Euler ODE integration steps.
        cfg_species: Species Classifier-Free Guidance weight.
        cfg_call: Call-type Classifier-Free Guidance weight.
        source_wav: Optional real `.wav` clip for SDEdit-style latent editing.
        strength: Edit strength in `(0, 1]` when `source_wav` is provided.
        seed: Optional RNG seed for reproducible counterfactuals.
        out_latents: Optional `.pt` file path to save the generated latents and metadata.

    Returns:
        tuple[torch.Tensor, torch.Tensor, dict]: `(z, z_norm, meta)` where:
            - `z`: Un-normalized codec latents `(N, T_lat, D_lat)` on CPU (ready for `decode_latent`).
            - `z_norm`: Z-score normalized latents `(N, T_lat, D_lat)` on CPU (matching
              `CachedLatentDataset` / `LatentGaussianMixture`).
            - `meta`: Dictionary with `codec`, `codec_sr`, `codec_stride`, `species`,
              `calltype`, `source_wav`, `strength`, `n_samples`, `device`, and `_codec_obj`.
    """
    gen_cfg, loaded = load_config_section(cfg, section="generation")
    cfg_device = (
        loaded.get("device", gen_cfg.get("device", None)) if loaded is not None else None
    )

    resolved_device = resolve_device(device or cfg_device or "auto")
    resolved_ckpt = pick_config(ckpt, gen_cfg, "ckpt", "out/dit/dit_encodec.pt")
    resolved_species = str(pick_config(species, gen_cfg, "species", "Diana"))
    resolved_calltype = str(pick_config(calltype, gen_cfg, "calltype", "Alarm"))
    resolved_n_samples = int(pick_config(n_samples, gen_cfg, "n_samples", 4))
    resolved_duration = float(pick_config(duration, gen_cfg, "duration", 3.0))
    resolved_steps = int(pick_config(steps, gen_cfg, "steps", 40))
    resolved_solver = str(pick_config(solver, gen_cfg, "solver", "midpoint"))
    resolved_cfg_species = float(pick_config(cfg_species, gen_cfg, "cfg_species", 2.0))
    resolved_cfg_call = float(pick_config(cfg_call, gen_cfg, "cfg_call", 2.0))
    raw_interval = pick_config(cfg_interval, gen_cfg, "cfg_interval", (0.0, 1.0))
    resolved_cfg_interval = (float(raw_interval[0]), float(raw_interval[1]))
    resolved_source_wav = pick_config(source_wav, gen_cfg, "source_wav", None)
    resolved_strength = float(pick_config(strength, gen_cfg, "strength", 0.6))
    resolved_seed = pick_config(seed, gen_cfg, "seed", None)
    if resolved_seed is not None:
        resolved_seed = int(resolved_seed)

    if model is None:
        ckpt_data = torch.load(Path(resolved_ckpt), map_location=resolved_device, weights_only=True)
        codec_name = str(ckpt_data.get("codec", "encodec"))
        codec_kwargs = dict(ckpt_data.get("codec_kwargs", {}))
        resolved_sr = int(ckpt_data.get("codec_sr", codec.sample_rate if codec is not None else 24000))
        resolved_stride = int(ckpt_data.get("codec_stride", codec.stride if codec is not None else 320))
        model = SmallAudioDiT(**ckpt_data["cfg"]).to(resolved_device).eval()
        model.load_state_dict(ckpt_data["ema"])
        mean_t = ckpt_data["mean"].to(resolved_device)
        std_t = ckpt_data["std"].to(resolved_device)
        resolved_max_frames = int(
            ckpt_data.get("max_frames", int(round(3.0 * resolved_sr / resolved_stride)))
        )
        d_lat = int(ckpt_data["cfg"]["d_lat"])
    else:
        if mean is None or std is None:
            raise ValueError(
                "When passing a preloaded `model`, you must also provide `mean` and `std`."
            )
        codec_name = codec.name if codec is not None else "unknown"
        codec_kwargs = {}
        resolved_sr = int(codec_sr if codec_sr is not None else (codec.sample_rate if codec is not None else 24000))
        resolved_stride = int(codec_stride if codec_stride is not None else (codec.stride if codec is not None else 320))
        model = model.to(resolved_device).eval()
        mean_t = mean.to(resolved_device)
        std_t = std.to(resolved_device)
        resolved_max_frames = (
            int(max_frames)
            if max_frames is not None
            else max(1, int(round(resolved_duration * resolved_sr / resolved_stride)))
        )
        d_lat = int(mean_t.shape[0])

    sp_idx = model.n_species if resolved_species == "none" else int(label_to_id(resolved_species, "species"))
    ct_idx = model.n_calls if resolved_calltype == "none" else int(label_to_id(resolved_calltype, "calltype"))
    sp = torch.full((resolved_n_samples,), sp_idx, dtype=torch.long, device=resolved_device)
    ct = torch.full((resolved_n_samples,), ct_idx, dtype=torch.long, device=resolved_device)

    x_source = None
    if resolved_source_wav is not None:
        if codec is None:
            codec = load_codec(codec_name, device=resolved_device, **codec_kwargs)
        wav, _ = load_audio(resolved_source_wav, target_sr=codec.sample_rate, target_channels=1, ndim=2)
        max_samp = resolved_max_frames * codec.stride
        wav = wav[:, :max_samp]
        z_src = encode_audio(codec, (wav, codec.sample_rate)).squeeze(0).to(resolved_device)  # (T, D_lat)
        if z_src.shape[0] > resolved_max_frames:
            z_src = z_src[:resolved_max_frames]
        z_src_norm = (z_src - mean_t) / std_t
        x_source = z_src_norm.unsqueeze(0).expand(resolved_n_samples, -1, -1).contiguous()
        n_frames = x_source.shape[1]
    else:
        n_frames = max(
            1, min(resolved_max_frames, int(round(resolved_duration * resolved_sr / resolved_stride)))
        )

    eff_duration = float(n_frames * resolved_stride) / float(resolved_sr)

    z_norm = sample_ode(
        model,
        shape=(resolved_n_samples, n_frames, d_lat),
        species=sp,
        calltype=ct,
        steps=resolved_steps,
        cfg_species=resolved_cfg_species,
        cfg_call=resolved_cfg_call,
        x_source=x_source,
        strength=resolved_strength,
        seed=resolved_seed,
        device=resolved_device,
        solver=resolved_solver,
        duration=eff_duration if getattr(model, "use_duration_cond", False) else None,
        cfg_interval=resolved_cfg_interval,
    )
    z = (z_norm * std_t + mean_t).cpu()                             # (N, T, D_lat)
    z_norm_cpu = z_norm.cpu()

    if out_latents is not None:
        out_lat_path = Path(out_latents)
        out_lat_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "codec": codec_name,
                "codec_sr": resolved_sr,
                "codec_stride": resolved_stride,
                "latents": z,
                "latents_norm": z_norm_cpu,
                "species": resolved_species,
                "calltype": resolved_calltype,
                "mean": mean_t.cpu(),
                "std": std_t.cpu(),
            },
            out_lat_path,
        )

    meta = {
        "codec": codec_name,
        "codec_sr": resolved_sr,
        "codec_stride": resolved_stride,
        "codec_kwargs": codec_kwargs,
        "species": resolved_species,
        "calltype": resolved_calltype,
        "source_wav": resolved_source_wav,
        "strength": resolved_strength,
        "n_samples": resolved_n_samples,
        "device": resolved_device,
        "_codec_obj": codec,
    }
    return z, z_norm_cpu, meta


@torch.no_grad()
def synth(
    cfg: Optional[ConfigSource] = None,
    *, # only cfg can be passed positional
    model: Optional[SmallAudioDiT] = None,
    codec: Optional[AudioCodec] = None,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
    max_frames: Optional[int] = None,
    ckpt: Optional[PathLike] = None,
    out_dir: Optional[PathLike] = "out/dit/audio_out",
    device: Optional[str] = None,
    species: Optional[str] = None,
    calltype: Optional[str] = None,
    n_samples: Optional[int] = None,
    duration: Optional[float] = None,
    steps: Optional[int] = None,
    solver: Optional[str] = None,
    cfg_species: Optional[float] = None,
    cfg_call: Optional[float] = None,
    cfg_interval: Optional[Sequence[float]] = None,
    source_wav: Optional[AudioInput] = None,
    strength: Optional[float] = None,
    seed: Optional[int] = None,
    save_latents: bool = False,
) -> tuple[AudioTuple, list[Path]]:
    """Synthesize or edit primate call `.wav` files with `SmallAudioDiT`.

    Generates latents via `generate_latents(...)`, decodes them to waveforms with the
    audio codec, and optionally saves `.wav` files (and `.pt` latents when `save_latents=True`).
    For latent-only generation without decoding, call `generate_latents(...)` directly.

    Args:
        cfg (DictConfig | str | Path | None): Optional Hydra config or path to a YAML file.
        model (SmallAudioDiT | None): Preloaded model in eval mode (skips loading `ckpt`).
        codec (AudioCodec | None): Preloaded audio codec (skips loading from `ckpt["codec"]`).
        mean (torch.Tensor | None): Per-channel latent mean `(D_lat,)` when `model` is passed.
        std (torch.Tensor | None): Per-channel latent std `(D_lat,)` when `model` is passed.
        max_frames (int | None): Maximum latent frame count when `model` is passed.
        ckpt (str | Path | None): Path to trained checkpoint `.pt` file.
        out_dir (str | Path | None): Output folder for `.wav` files (`None` skips saving).
        device (str | None): Torch device (`"auto"`, `"cuda"`, `"mps"`, or `"cpu"`).
        species (str | None): Target species name in `CLASSES`, or `"none"` for unconstrained.
        calltype (str | None): Target call type in `CALL_TYPES`, or `"none"` for unconstrained.
        n_samples (int | None): Number of clips to generate.
        duration (float | None): Clip duration in seconds (ignored when `source_wav` is set).
        steps (int | None): Number of Euler ODE integration steps.
        cfg_species (float | None): Species Classifier-Free Guidance weight.
        cfg_call (float | None): Call-type Classifier-Free Guidance weight.
        source_wav (AudioInput | None): Optional real `.wav` path or `AudioTuple` for SDEdit transfer.
        strength (float | None): Edit strength in `(0, 1]` when `source_wav` is provided.
        seed (int | None): Optional RNG seed for reproducible counterfactual swaps.
        save_latents (bool, optional): If `True` and `out_dir` is set, also saves the
            generated latents to `out_dir / f"{tag}_latents.pt"`. Defaults to `False`.

    Returns:
        tuple[AudioTuple, list[Path]]: `((wavs, sample_rate), saved_paths)` where
            `wavs` has shape `(n_samples, 1, T_wav)` on CPU.
    """
    gen_cfg, _ = load_config_section(cfg, section="generation")
    resolved_out_dir = (
        out_dir
        if cfg is None
        else (out_dir if out_dir != "out/dit/audio_out" else gen_cfg.get("out_dir", out_dir))
    )

    z, z_norm, meta = generate_latents(
        cfg=cfg,
        model=model,
        codec=codec,
        mean=mean,
        std=std,
        max_frames=max_frames,
        ckpt=ckpt,
        device=device,
        species=species,
        calltype=calltype,
        n_samples=n_samples,
        duration=duration,
        steps=steps,
        solver=solver,
        cfg_species=cfg_species,
        cfg_call=cfg_call,
        cfg_interval=cfg_interval,
        source_wav=source_wav,
        strength=strength,
        seed=seed,
    )

    resolved_codec = meta["_codec_obj"]
    if resolved_codec is None:
        resolved_codec = load_codec(meta["codec"], device=meta["device"], **meta.get("codec_kwargs", {}))

    wavs, sr = decode_latent(resolved_codec, z.to(meta["device"]), mono=True)
    wavs = wavs.cpu()  # (N, 1, T_wav)

    saved_paths: list[Path] = []
    if resolved_out_dir is not None:
        out_path_dir = Path(resolved_out_dir)
        out_path_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{meta['species']}_{meta['calltype']}"
        if meta["source_wav"] is not None:
            src_name = (
                Path(meta["source_wav"]).stem
                if isinstance(meta["source_wav"], (str, Path))
                else "audio"
            )
            tag = f"edit_{src_name}_to_{tag}_s{meta['strength']:.2f}"
        for i in range(meta["n_samples"]):
            out_path = out_path_dir / f"{tag}_{i:02d}.wav"
            save_audio(out_path, (wavs[i], sr))
            saved_paths.append(out_path)
        if save_latents:
            lat_path = out_path_dir / f"{tag}_latents.pt"
            torch.save(
                {
                    "codec": meta["codec"],
                    "codec_sr": sr,
                    "codec_stride": resolved_codec.stride,
                    "codec_kwargs": meta.get("codec_kwargs", {}),
                    "latents": z,
                    "latents_norm": z_norm,
                    "species": meta["species"],
                    "calltype": meta["calltype"],
                },
                lat_path,
            )
        print(
            f"Generated {meta['n_samples']} clips in {out_path_dir} "
            f"(codec={resolved_codec.name}, sr={sr} Hz)"
        )
    return (wavs, sr), saved_paths


# ---------------------------------------------------------------------------
# Checkpoint discovery, loading, and generation evaluation / ablation helpers
# ---------------------------------------------------------------------------

DEFAULT_CKPT_ROOTS: tuple[str, ...] = (
    "out/dit",
    "out/dit_oobleck",
    "out/dit_oobleck_256",
    "out/dit_oobleck_repa",
    "out/dit_oobleck_v2",
    "out/dit_oobleck_v3",
    "out/dit_encodec",
    "out/dit_vocos",
    "out/dit2",
)


@dataclass
class LoadedDiT:
    """Self-contained bundle holding a loaded `SmallAudioDiT`, stats, and optional `AudioCodec`."""

    name: str
    ckpt_path: Path
    weight_key: str
    model: SmallAudioDiT
    codec: Optional[AudioCodec]
    mean: torch.Tensor
    std: torch.Tensor
    max_frames: int
    codec_name: str
    codec_sr: int
    codec_stride: int
    codec_kwargs: dict[str, Any]
    epoch: int
    train_loss: float
    val_loss: float
    cfg: dict[str, Any]
    device: str

    @property
    def frame_rate(self) -> float:
        """Latent frame rate in Hz."""
        return float(self.codec_sr) / float(self.codec_stride)

    @property
    def max_duration_s(self) -> float:
        """Maximum supported clip duration in seconds for this checkpoint."""
        return float(self.max_frames) / self.frame_rate

    @property
    def d_lat(self) -> int:
        """Codec latent feature dimension."""
        return int(self.cfg.get("d_lat", self.mean.shape[0]))

    def load_weights(self, weight_key: str = "ema") -> SmallAudioDiT:
        """Load a specific state dict (`"ema"` or `"model"`) from `self.ckpt_path`."""
        ckpt_data = torch.load(self.ckpt_path, map_location=self.device, weights_only=True)
        if weight_key not in ckpt_data:
            raise KeyError(
                f"Weight key {weight_key!r} not found in {self.ckpt_path}; "
                f"available: {[k for k in ('ema', 'model') if k in ckpt_data]}"
            )
        mdl = SmallAudioDiT(**self.cfg).to(self.device).eval()
        mdl.load_state_dict(ckpt_data[weight_key])
        return mdl


def discover_checkpoints(
    roots: PathLike | Sequence[PathLike] = DEFAULT_CKPT_ROOTS,
    *,
    include_snapshots: bool = True,
) -> list[dict[str, Any]]:
    """Scan one or more output directories (and their `checkpoints/` subdirs) for DiT `.pt` files.

    Args:
        roots: Directory path (or sequence of directories) to scan. Non-existent paths are skipped.
        include_snapshots: Whether to also scan `<root>/checkpoints/*.pt`. Defaults to `True`.

    Returns:
        list[dict[str, Any]]: Metadata rows suitable for `pd.DataFrame(...)`.
    """
    root_list = [roots] if isinstance(roots, (str, Path)) else list(roots)
    seen: set[Path] = set()
    ckpt_files: list[tuple[Path, Path]] = []

    for r in root_list:
        root_path = Path(r)
        if not root_path.exists():
            continue
        candidates = sorted(root_path.glob("*.pt"))
        if include_snapshots and (root_path / "checkpoints").is_dir():
            candidates += sorted((root_path / "checkpoints").glob("*.pt"))
        for p in candidates:
            resolved = p.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            ckpt_files.append((root_path, p))

    rows: list[dict[str, Any]] = []
    for root_path, p in ckpt_files:
        try:
            meta = torch.load(p, map_location="cpu", weights_only=True)
            if not isinstance(meta, dict) or "model" not in meta or "cfg" not in meta:
                continue
            role = "last" if p.stem.endswith("_last") else ("snapshot" if "_ep" in p.stem else "best")
            sr = int(meta.get("codec_sr", 24000))
            stride = int(meta.get("codec_stride", 320))
            max_frames = int(meta.get("max_frames", -1))
            max_dur = round(max_frames / (sr / stride), 2) if max_frames > 0 and stride > 0 else float("nan")
            rows.append(
                {
                    "run_dir": str(root_path),
                    "path": str(p),
                    "role": role,
                    "codec": str(meta.get("codec", "unknown")),
                    "epoch": int(meta.get("epoch", -1)),
                    "train_loss": round(float(meta.get("loss", float("nan"))), 4),
                    "val_loss": round(float(meta.get("val_loss", float("nan"))), 4),
                    "d_model": int(meta["cfg"].get("d_model", -1)),
                    "n_layers": int(meta["cfg"].get("n_layers", -1)),
                    "d_lat": int(meta["cfg"].get("d_lat", -1)),
                    "max_frames": max_frames,
                    "max_duration_s": max_dur,
                    "has_ema": "ema" in meta,
                }
            )
        except Exception as exc:
            print(f"Skipped {p}: {exc}")

    return rows


def load_dit_bundle(
    ckpt_path: PathLike,
    *,
    weight_key: str = "ema",
    device: str = "auto",
    codec: Optional[AudioCodec] = None,
    load_audio_codec: bool = True,
    name: Optional[str] = None,
) -> LoadedDiT:
    """Load a `SmallAudioDiT` checkpoint and its matching `AudioCodec` into a `LoadedDiT` bundle.

    Pass an already-loaded `codec` to avoid reloading weights when comparing multiple checkpoints
    from the same codec family (e.g., `best` vs `last` or two training runs).
    """
    dev = resolve_device(device)
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"DiT checkpoint not found: {path}")

    ckpt_data = torch.load(path, map_location=dev, weights_only=True)
    cfg = dict(ckpt_data["cfg"])
    resolved_key = weight_key if weight_key in ckpt_data else "model"

    model = SmallAudioDiT(**cfg).to(dev).eval()
    model.load_state_dict(ckpt_data[resolved_key])

    mean_t = ckpt_data["mean"].to(dev)
    std_t = ckpt_data["std"].to(dev)
    codec_name = str(ckpt_data.get("codec", "encodec"))
    codec_kwargs = dict(ckpt_data.get("codec_kwargs", {}))

    resolved_codec = codec
    if resolved_codec is None and load_audio_codec:
        resolved_codec = load_codec(codec_name, device=dev, **codec_kwargs)

    codec_sr = int(ckpt_data.get("codec_sr", resolved_codec.sample_rate if resolved_codec else 24000))
    codec_stride = int(ckpt_data.get("codec_stride", resolved_codec.stride if resolved_codec else 320))
    max_frames = int(ckpt_data.get("max_frames", int(round(3.0 * codec_sr / codec_stride))))

    label = name or f"{path.parent.name}/{path.stem} ({resolved_key})"
    return LoadedDiT(
        name=label,
        ckpt_path=path,
        weight_key=resolved_key,
        model=model,
        codec=resolved_codec,
        mean=mean_t,
        std=std_t,
        max_frames=max_frames,
        codec_name=codec_name,
        codec_sr=codec_sr,
        codec_stride=codec_stride,
        codec_kwargs=codec_kwargs,
        epoch=int(ckpt_data.get("epoch", -1)),
        train_loss=float(ckpt_data.get("loss", float("nan"))),
        val_loss=float(ckpt_data.get("val_loss", float("nan"))),
        cfg=cfg,
        device=dev,
    )


def _compute_latent_diversity(z_norm: torch.Tensor) -> float:
    """Mean pairwise cosine distance across temporally pooled `(mean, std)` generated latents.

    Values close to `0.0` indicate mode collapse across seeds; higher values indicate stronger
    sample diversity within the same `(species, calltype)` condition.
    """
    n = int(z_norm.shape[0])
    if n < 2:
        return float("nan")
    pooled = torch.cat([z_norm.mean(dim=1), z_norm.std(dim=1, unbiased=False)], dim=-1)  # (N, 2D)
    normed = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1, eps=1e-8)
    sim = normed @ normed.T
    triu = torch.triu(torch.ones((n, n), dtype=torch.bool, device=sim.device), diagonal=1)
    return float((1.0 - sim[triu]).mean().item())


def _compute_waveform_health(
    wavs: torch.Tensor,
    silence_thresh_db: float = -45.0,
) -> dict[str, float]:
    """Compute RMS (dBFS), peak amplitude, and silence fraction across `(N, 1, T)` waveforms."""
    w = wavs.detach().cpu().float()
    if w.ndim == 2:
        w = w.unsqueeze(1)
    rms = torch.sqrt(torch.clamp((w ** 2).mean(dim=(-2, -1)), min=1e-12))
    rms_db = 20.0 * torch.log10(rms)
    peak = w.abs().amax(dim=(-2, -1))
    silence_rate = (rms_db < silence_thresh_db).float().mean()
    return {
        "rms_db": float(rms_db.mean().item()),
        "peak_amp": float(peak.mean().item()),
        "silence_rate": float(silence_rate.item()),
    }


def _normalized_entropy(probs: np.ndarray) -> float:
    """Mean normalized Shannon entropy in `[0, 1]` across rows of a probability matrix."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    k = max(2, p.shape[-1])
    ent = -(p * np.log(p)).sum(axis=-1) / math.log(k)
    return float(ent.mean())


def _solver_nfe(steps: int, solver: str) -> int:
    """Return number of ODE vector-field evaluations (NFE) per trajectory."""
    return int(steps) * (2 if solver in ("midpoint", "heun") else 1)


@torch.no_grad()
def evaluate_generation(
    species: str,
    calltype: str,
    *,
    bundle: Optional[LoadedDiT] = None,
    model: Optional[SmallAudioDiT] = None,
    codec: Optional[AudioCodec] = None,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
    max_frames: Optional[int] = None,
    classifiers: Optional[Mapping[str, Any]] = None,
    device: Optional[str] = None,
    n_samples: int = 4,
    duration: Optional[float] = None,
    pair_median_dur: Optional[Mapping[tuple[str, str], float]] = None,
    steps: int = 40,
    solver: str = "midpoint",
    cfg_species: float = 2.0,
    cfg_call: float = 2.0,
    cfg_interval: tuple[float, float] = (0.0, 1.0),
    seed: Optional[int] = 42,
    source_wav: Optional[AudioInput] = None,
    strength: float = 0.6,
    model_name: Optional[str] = None,
    weight_key: Optional[str] = None,
) -> tuple[torch.Tensor, int, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Generate clips, decode to waveforms, compute latent/waveform health, and score with AVEX.

    Accepts either a `LoadedDiT` `bundle` (recommended for clean multi-model comparisons) or
    explicit `(model, codec, mean, std, max_frames)` objects. Pass `model=...` alongside `bundle`
    to swap weight variants (e.g., raw vs EMA) while reusing `bundle`'s codec and stats.

    Returns:
        tuple[torch.Tensor, int, torch.Tensor, torch.Tensor, dict]:
            `(wavs, sr, z, z_norm, metrics)` where `wavs` has shape `(n_samples, 1, T)` on CPU.
    """
    from eval.classification import load_avex_classifier_dict, paired_avex

    if bundle is not None:
        mdl = model if model is not None else bundle.model
        resolved_codec = codec if codec is not None else bundle.codec
        mean_t = mean if mean is not None else bundle.mean
        std_t = std if std is not None else bundle.std
        resolved_max_frames = max_frames if max_frames is not None else bundle.max_frames
        dev = resolve_device(device or bundle.device)
        resolved_name = model_name or bundle.name
        resolved_wkey = weight_key or bundle.weight_key
        codec_name = bundle.codec_name
        frame_rate = bundle.frame_rate
    else:
        if model is None or codec is None or mean is None or std is None:
            raise ValueError("Provide either `bundle` or all of (`model`, `codec`, `mean`, `std`).")
        mdl = model
        resolved_codec = codec
        mean_t = mean
        std_t = std
        dev = resolve_device(device or "auto")
        resolved_max_frames = (
            int(max_frames) if max_frames is not None else max(1, int(round(3.0 * codec.frame_rate)))
        )
        resolved_name = model_name or f"dit_{codec.name}"
        resolved_wkey = weight_key or "unknown"
        codec_name = codec.name
        frame_rate = codec.frame_rate

    if resolved_codec is None:
        raise ValueError("A loaded `AudioCodec` is required to decode waveforms for AVEX evaluation.")

    if classifiers is None:
        classifiers = load_avex_classifier_dict(device=dev)

    max_dur = resolved_max_frames / frame_rate
    if duration is not None:
        dur = float(min(duration, max_dur))
    elif pair_median_dur is not None:
        dur = float(min(pair_median_dur.get((species, calltype), 2.5), max_dur))
    else:
        dur = float(min(2.5, max_dur))

    t0 = time.perf_counter()
    z, z_norm, _ = generate_latents(
        model=mdl,
        codec=resolved_codec,
        mean=mean_t,
        std=std_t,
        max_frames=resolved_max_frames,
        device=dev,
        species=species,
        calltype=calltype,
        n_samples=n_samples,
        duration=dur,
        steps=steps,
        solver=solver,
        cfg_species=cfg_species,
        cfg_call=cfg_call,
        cfg_interval=cfg_interval,
        source_wav=source_wav,
        strength=strength,
        seed=seed,
    )
    wavs, sr = decode_latent(resolved_codec, z.to(dev), mono=True)
    wavs = wavs.cpu()  # (N, 1, T)
    elapsed = time.perf_counter() - t0

    clips_list = [(wavs[i], sr) for i in range(n_samples)]
    avex = paired_avex(audio=clips_list, classifiers=classifiers, device=dev)
    sp_probs, sp_pred, sp_names = avex["species"]
    ct_probs, ct_pred, ct_names = avex["calltype"]

    sp_tgt = int(label_to_id(species, "species"))
    ct_tgt = int(label_to_id(calltype, "calltype"))
    sp_p = sp_probs[:, sp_tgt]
    ct_p = ct_probs[:, ct_tgt]
    joint_p = sp_p * ct_p

    wav_health = _compute_waveform_health(wavs)
    actual_dur = float(wavs.shape[-1]) / float(sr)

    metrics: dict[str, Any] = {
        "model_name": resolved_name,
        "codec": codec_name,
        "weight_key": resolved_wkey,
        "species": species,
        "calltype": calltype,
        "duration_s": round(actual_dur, 2),
        "steps": int(steps),
        "solver": solver,
        "nfe": _solver_nfe(steps, solver),
        "cfg_species": float(cfg_species),
        "cfg_call": float(cfg_call),
        "z_norm_mean": float(z_norm.mean()),
        "z_norm_std": float(z_norm.std()),
        "z_norm_max_abs": float(z_norm.abs().max()),
        "z_pct_gt_3": float((z_norm.abs() > 3.0).float().mean() * 100.0),
        "latent_diversity": _compute_latent_diversity(z_norm),
        **wav_health,
        "sp_acc": float((sp_pred == sp_tgt).mean()),
        "ct_acc": float((ct_pred == ct_tgt).mean()),
        "joint_acc": float(((sp_pred == sp_tgt) & (ct_pred == ct_tgt)).mean()),
        "mean_sp_prob": float(sp_p.mean()),
        "mean_ct_prob": float(ct_p.mean()),
        "mean_joint_prob": float(joint_p.mean()),
        "sp_entropy": _normalized_entropy(sp_probs),
        "ct_entropy": _normalized_entropy(ct_probs),
        "sec_per_clip": elapsed / max(1, n_samples),
        "pred_pairs": list(zip(sp_names, ct_names)),
        "joint_probs": joint_p.tolist(),
        "sp_preds": [int(x) for x in sp_pred],
        "ct_preds": [int(x) for x in ct_pred],
        "sp_tgt": sp_tgt,
        "ct_tgt": ct_tgt,
    }
    return wavs, sr, z, z_norm, metrics


@torch.no_grad()
def evaluate_real_clips(
    df_clips: Any,
    clips_dir: PathLike,
    classifiers: Mapping[str, Any],
    *,
    split: str = "val",
    pairs: Optional[Sequence[tuple[str, str]]] = None,
    max_per_pair: Optional[int] = 16,
    device: str = "auto",
    seed: int = 42,
    model_name: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Compute real-clip AVEX upper-bound scores per `(species, calltype)` pair on a dataset split."""
    from eval.classification import paired_avex

    dev = resolve_device(device)
    base_dir = Path(clips_dir)
    sub_df = df_clips[df_clips["split"] == split] if split else df_clips
    if pairs is None:
        pairs = sorted(sub_df[["species", "calltype"]].drop_duplicates().itertuples(index=False, name=None))

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    label = model_name or f"Real ({split})"

    for sp, ct in pairs:
        grp = sub_df[(sub_df["species"] == sp) & (sub_df["calltype"] == ct)]
        if grp.empty:
            continue
        if max_per_pair is not None and len(grp) > max_per_pair:
            take = rng.choice(len(grp), size=max_per_pair, replace=False)
            grp = grp.iloc[take]

        wav_paths = [base_dir / str(p) for p in grp["path"]]
        avex = paired_avex(audio=wav_paths, classifiers=classifiers, device=dev)
        sp_probs, sp_pred, sp_names = avex["species"]
        ct_probs, ct_pred, ct_names = avex["calltype"]

        sp_tgt = int(label_to_id(sp, "species"))
        ct_tgt = int(label_to_id(ct, "calltype"))
        sp_p = sp_probs[:, sp_tgt]
        ct_p = ct_probs[:, ct_tgt]
        joint_p = sp_p * ct_p

        rows.append(
            {
                "model_name": label,
                "codec": "real",
                "weight_key": split,
                "species": sp,
                "calltype": ct,
                "n_eval": int(len(wav_paths)),
                "duration_s": round(float(grp["duration"].median()), 2) if "duration" in grp.columns else float("nan"),
                "sp_acc": float((sp_pred == sp_tgt).mean()),
                "ct_acc": float((ct_pred == ct_tgt).mean()),
                "joint_acc": float(((sp_pred == sp_tgt) & (ct_pred == ct_tgt)).mean()),
                "mean_sp_prob": float(sp_p.mean()),
                "mean_ct_prob": float(ct_p.mean()),
                "mean_joint_prob": float(joint_p.mean()),
                "sp_entropy": _normalized_entropy(sp_probs),
                "ct_entropy": _normalized_entropy(ct_probs),
                "pred_pairs": list(zip(sp_names, ct_names)),
                "sp_preds": [int(x) for x in sp_pred],
                "ct_preds": [int(x) for x in ct_pred],
                "sp_tgt": sp_tgt,
                "ct_tgt": ct_tgt,
            }
        )
    return rows


def benchmark_model_pairs(
    bundle: LoadedDiT,
    pairs: Sequence[tuple[str, str]],
    classifiers: Mapping[str, Any],
    *,
    pair_median_dur: Optional[Mapping[tuple[str, str], float]] = None,
    n_samples: int = 6,
    steps: int = 40,
    solver: str = "midpoint",
    cfg_species: float = 2.0,
    cfg_call: float = 2.0,
    max_duration: Optional[float] = 3.5,
    seed: int = 42,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Benchmark a `LoadedDiT` across all specified `(species, calltype)` pairs."""
    iterator = pairs
    if show_progress: # progress bar
        from tqdm.auto import tqdm
        iterator = tqdm(pairs, desc=f"Benchmark [{bundle.name}]")

    rows: list[dict[str, Any]] = []
    for sp, ct in iterator:
        dur_p = float(pair_median_dur.get((sp, ct), 2.5)) if pair_median_dur else 2.5
        if max_duration is not None:
            dur_p = min(dur_p, float(max_duration))
        dur_p = min(dur_p, bundle.max_duration_s)
        _, _, _, _, m = evaluate_generation(
            sp,
            ct,
            bundle=bundle,
            classifiers=classifiers,
            n_samples=n_samples,
            duration=dur_p,
            steps=steps,
            solver=solver,
            cfg_species=cfg_species,
            cfg_call=cfg_call,
            seed=seed,
        )
        m["epoch"] = bundle.epoch
        rows.append(m)
    return rows


def sweep_cfg(
    bundle: LoadedDiT,
    pairs: Sequence[tuple[str, str]],
    cfg_grid: Sequence[tuple[float, float]],
    classifiers: Mapping[str, Any],
    *,
    pair_median_dur: Optional[Mapping[tuple[str, str], float]] = None,
    n_samples: int = 6,
    steps: int = 40,
    solver: str = "midpoint",
    max_duration: float = 3.0,
    seed: int = 42,
    return_first_pair_audio: bool = True,
    show_progress: bool = True,
) -> tuple[list[dict[str, Any]], dict[tuple[float, float], tuple[torch.Tensor, int, dict[str, Any]]]]:
    """Sweep `(cfg_species, cfg_call)` combinations across `pairs` for a `LoadedDiT`."""
    iterator = cfg_grid
    if show_progress:
        from tqdm.auto import tqdm

        iterator = tqdm(cfg_grid, desc=f"CFG sweep [{bundle.name}]")

    records: list[dict[str, Any]] = []
    audio_bank: dict[tuple[float, float], tuple[torch.Tensor, int, dict[str, Any]]] = {}

    for cfg_sp, cfg_ct in iterator:
        for pair_idx, (sp, ct) in enumerate(pairs):
            dur_p = float(pair_median_dur.get((sp, ct), 2.5)) if pair_median_dur else 2.5
            dur_p = min(dur_p, max_duration, bundle.max_duration_s)
            wavs, sr, _, _, mc = evaluate_generation(
                sp,
                ct,
                bundle=bundle,
                classifiers=classifiers,
                n_samples=n_samples,
                duration=dur_p,
                steps=steps,
                solver=solver,
                cfg_species=cfg_sp,
                cfg_call=cfg_ct,
                seed=seed,
            )
            mc["cfg_label"] = f"{cfg_sp:.1f}/{cfg_ct:.1f}"
            records.append(mc)
            if return_first_pair_audio and pair_idx == 0:
                audio_bank[(float(cfg_sp), float(cfg_ct))] = (wavs[0], sr, mc)

    return records, audio_bank


def sweep_steps_and_solvers(
    bundle: LoadedDiT,
    pairs: Sequence[tuple[str, str]],
    steps_grid: Sequence[int],
    classifiers: Mapping[str, Any],
    *,
    solvers: Sequence[str] = ("euler", "midpoint"),
    weight_keys: Sequence[str] = ("ema", "model"),
    pair_median_dur: Optional[Mapping[tuple[str, str], float]] = None,
    n_samples: int = 4,
    cfg_species: float = 2.0,
    cfg_call: float = 2.0,
    max_duration: float = 3.0,
    seed: int = 42,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Sweep ODE step counts, ODE solvers, and weight variants (`ema` vs `model`) for a `LoadedDiT`."""
    models_by_key: dict[str, SmallAudioDiT] = {}
    for w_key in weight_keys:
        if w_key == bundle.weight_key:
            models_by_key[w_key] = bundle.model
        else:
            try:
                models_by_key[w_key] = bundle.load_weights(w_key)
            except KeyError:
                continue

    combos = [(w_key, slv, st) for w_key in models_by_key for slv in solvers for st in steps_grid]
    iterator = combos
    if show_progress:
        from tqdm.auto import tqdm

        iterator = tqdm(combos, desc=f"Steps/Solver sweep [{bundle.name}]")

    records: list[dict[str, Any]] = []
    for w_key, slv, st in iterator:
        mdl_w = models_by_key[w_key]
        for sp, ct in pairs:
            dur_p = float(pair_median_dur.get((sp, ct), 2.5)) if pair_median_dur else 2.5
            dur_p = min(dur_p, max_duration, bundle.max_duration_s)
            _, _, _, _, ms = evaluate_generation(
                sp,
                ct,
                bundle=bundle,
                model=mdl_w,
                weight_key=w_key,
                classifiers=classifiers,
                n_samples=n_samples,
                duration=dur_p,
                steps=st,
                solver=slv,
                cfg_species=cfg_species,
                cfg_call=cfg_call,
                seed=seed,
            )
            ms["weights"] = w_key
            records.append(ms)
    return records


def sweep_sdedit(
    bundle: LoadedDiT,
    source_wav: PathLike,
    target_species: str,
    target_calltype: str,
    strengths: Sequence[float],
    classifiers: Mapping[str, Any],
    *,
    n_samples: int = 2,
    steps: int = 40,
    solver: str = "midpoint",
    cfg_species: float = 2.0,
    cfg_call: float = 2.0,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[float, tuple[torch.Tensor, int, dict[str, Any]]]]:
    """Sweep SDEdit attribute-transfer strength on a real clip and measure SI-SDR + AVEX transfer."""
    from codec.codec_eval import compute_si_sdr

    if bundle.codec is None:
        raise ValueError("`bundle.codec` must be loaded for SDEdit evaluation.")

    src_wav_t, _ = load_audio(source_wav, target_sr=bundle.codec.sample_rate, target_channels=1, ndim=2)
    rows: list[dict[str, Any]] = []
    clips: dict[float, tuple[torch.Tensor, int, dict[str, Any]]] = {}

    for s_val in strengths:
        wavs_e, sr_e, _, _, me = evaluate_generation(
            target_species,
            target_calltype,
            bundle=bundle,
            classifiers=classifiers,
            n_samples=n_samples,
            steps=steps,
            solver=solver,
            cfg_species=cfg_species,
            cfg_call=cfg_call,
            source_wav=source_wav,
            strength=s_val,
            seed=seed,
        )
        n_min = min(src_wav_t.shape[-1], wavs_e.shape[-1])
        sdr = compute_si_sdr(src_wav_t[0, :n_min].numpy(), wavs_e[0, 0, :n_min].numpy())
        me["strength"] = float(s_val)
        me["si_sdr_vs_source_db"] = round(float(sdr), 2)
        rows.append(me)
        clips[float(s_val)] = (wavs_e[0], sr_e, me)

    return rows, clips


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Synthesize or edit primate calls with SmallAudioDiT"
    )
    parser.add_argument("--ckpt", type=str, default="out/dit/dit_encodec.pt")
    parser.add_argument("--out_dir", type=str, default="out/dit/audio_out")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--species", type=str, default="Diana", choices=CLASSES + ["none"])
    parser.add_argument("--calltype", type=str, default="Alarm", choices=CALL_TYPES + ["none"])
    parser.add_argument("--n_samples", type=int, default=4)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--solver", type=str, default="midpoint", choices=["euler", "midpoint", "heun"])
    parser.add_argument("--cfg_species", type=float, default=2.0)
    parser.add_argument("--cfg_call", type=float, default=2.0)
    parser.add_argument("--cfg_t_min", type=float, default=0.0, help="Interval CFG lower t bound")
    parser.add_argument("--cfg_t_max", type=float, default=1.0, help="Interval CFG upper t bound")
    parser.add_argument("--source_wav", type=str, default=None, help="Real clip to edit/transfer")
    parser.add_argument("--strength", type=float, default=0.6, help="Edit strength in (0, 1]")
    parser.add_argument("--seed", type=int, default=None, help="Fix noise seed for counterfactuals")
    parser.add_argument(
        "--save_latents",
        action="store_true",
        help="Also save generated latents as a .pt file alongside the .wav outputs",
    )
    parser.add_argument(
        "--latents_only",
        type=str,
        default=None,
        help="Generate latents without decoding to audio and save to this .pt path",
    )
    return parser


_CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "configs" / "dit")


@hydra.main(version_base=None, config_path=_CONFIG_DIR, config_name="dit")
def _hydra_main(cfg: DictConfig) -> None:
    synth(cfg=cfg)


def _uses_argparse_cli(argv: list[str]) -> bool:
    return any(arg.split("=", 1)[0] in _CLI_FLAGS for arg in argv)


if __name__ == "__main__":
    if _uses_argparse_cli(sys.argv[1:]):
        args = _build_arg_parser().parse_args()
        kwargs = vars(args)
        cfg_t_min = kwargs.pop("cfg_t_min")
        cfg_t_max = kwargs.pop("cfg_t_max")
        kwargs["cfg_interval"] = (cfg_t_min, cfg_t_max)
        latents_only_path = kwargs.pop("latents_only")
        if latents_only_path is not None:
            kwargs.pop("out_dir", None)
            kwargs.pop("save_latents", None)
            generate_latents(out_latents=latents_only_path, **kwargs)
        else:
            synth(**kwargs)
    else:
        _hydra_main()
