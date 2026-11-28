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
       audio, paths = synth(cfg="configs/dit.yaml", species="Badius")
       # From an already-loaded model & codec in memory (audio is an AudioTuple `(wavs, sr)`):
       (wavs, sr), paths = synth(model=ema_model, codec=codec, mean=mean, std=std,
                                 species="Diana", calltype="Alarm", out_dir=None)
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

import hydra
import torch
from omegaconf import DictConfig

from codec import AudioCodec, decode_latent, encode_audio, load_codec
from common.constants import CALL_TYPES, CLASSES
from dit.dit import SmallAudioDiT, sample_ode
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
    "--cfg_species",
    "--cfg_call",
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
    cfg_species: Optional[float] = None,
    cfg_call: Optional[float] = None,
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
    resolved_steps = int(pick_config(steps, gen_cfg, "steps", 20))
    resolved_cfg_species = float(pick_config(cfg_species, gen_cfg, "cfg_species", 3.0))
    resolved_cfg_call = float(pick_config(cfg_call, gen_cfg, "cfg_call", 3.0))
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
    cfg_species: Optional[float] = None,
    cfg_call: Optional[float] = None,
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
        cfg_species=cfg_species,
        cfg_call=cfg_call,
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
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--cfg_species", type=float, default=3.0)
    parser.add_argument("--cfg_call", type=float, default=3.0)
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


_CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "configs")


@hydra.main(version_base=None, config_path=_CONFIG_DIR, config_name="dit")
def _hydra_main(cfg: DictConfig) -> None:
    synth(cfg=cfg)


def _uses_argparse_cli(argv: list[str]) -> bool:
    return any(arg.split("=", 1)[0] in _CLI_FLAGS for arg in argv)


if __name__ == "__main__":
    if _uses_argparse_cli(sys.argv[1:]):
        args = _build_arg_parser().parse_args()
        kwargs = vars(args)
        latents_only_path = kwargs.pop("latents_only")
        if latents_only_path is not None:
            kwargs.pop("out_dir", None)
            kwargs.pop("save_latents", None)
            generate_latents(out_latents=latents_only_path, **kwargs)
        else:
            synth(**kwargs)
    else:
        _hydra_main()
