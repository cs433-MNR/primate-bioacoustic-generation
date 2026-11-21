"""Synthesis and attribute-manipulation module for `SmallAudioDiT`.

Supports three usage modes:
1. **Hydra CLI (YAML config + overrides)**:
       python src/dit/generation.py
       python src/dit/generation.py generation.species=Diana generation.n_samples=8
       python src/dit/generation.py --config-name custom_dit
2. **Full argparse CLI (explicit flags)**:
       python src/dit/generation.py --ckpt out/dit/dit_encodec.pt \\
           --species Diana --call_type Alarm --cfg_species 3.5 --n_samples 4
3. **Python / Notebook API**:
       # From a checkpoint or YAML config:
       wavs, sr, paths = synth(ckpt="out/dit/dit_encodec.pt", species="Diana", out_dir=None)
       wavs, sr, paths = synth(cfg="configs/dit.yaml", species="Badius")
       # From an already-loaded model & codec in memory:
       wavs, sr, paths = synth(model=ema_model, codec=codec, mean=mean, std=std,
                               species="Diana", call_type="Alarm", out_dir=None)
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

import hydra
import torch
import torchaudio
from omegaconf import DictConfig

from codec import AudioCodec, decode_latent, encode_audio, load_codec
from common.constants import CALL_TYPES, CLASSES
from dit.dit import SmallAudioDiT, sample_ode
from utils.audio import load_audio
from utils.utils import load_dict_config, resolve_device

_CLI_FLAGS = {
    "--ckpt",
    "--out_dir",
    "--device",
    "--species",
    "--call_type",
    "--n_samples",
    "--duration",
    "--steps",
    "--cfg_species",
    "--cfg_call",
    "--source_wav",
    "--strength",
    "--seed",
}


@torch.no_grad()
def synth(
    cfg: Optional[DictConfig | str | Path] = None,
    *, # only cfg can be passed positional
    model: Optional[SmallAudioDiT] = None,
    codec: Optional[AudioCodec] = None,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
    max_frames: Optional[int] = None,
    ckpt: Optional[str | Path] = None,
    out_dir: Optional[str | Path] = "out/dit/audio_out",
    device: Optional[str] = None,
    species: Optional[str] = None,
    call_type: Optional[str] = None,
    n_samples: Optional[int] = None,
    duration: Optional[float] = None,
    steps: Optional[int] = None,
    cfg_species: Optional[float] = None,
    cfg_call: Optional[float] = None,
    source_wav: Optional[str | Path] = None,
    strength: Optional[float] = None,
    seed: Optional[int] = None,
) -> tuple[torch.Tensor, int, list[Path]]:
    """Synthesize or edit primate call `.wav` files with `SmallAudioDiT`.

    Can be driven by a Hydra `DictConfig` / YAML path (`cfg`), explicit keyword arguments,
    and/or preloaded `(model, codec, mean, std)` objects in memory. Any explicit keyword
    argument overrides the corresponding value from `cfg`.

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
        call_type (str | None): Target call type in `CALL_TYPES`, or `"none"` for unconstrained.
        n_samples (int | None): Number of clips to generate.
        duration (float | None): Clip duration in seconds (ignored when `source_wav` is set).
        steps (int | None): Number of Euler ODE integration steps.
        cfg_species (float | None): Species Classifier-Free Guidance weight.
        cfg_call (float | None): Call-type Classifier-Free Guidance weight.
        source_wav (str | Path | None): Optional real `.wav` clip for SDEdit-style transfer.
        strength (float | None): Edit strength in `(0, 1]` when `source_wav` is provided.
        seed (int | None): Optional RNG seed for reproducible counterfactual swaps.

    Returns:
        tuple[torch.Tensor, int, list[Path]]: `(wavs, sample_rate, saved_paths)` where
            `wavs` has shape `(n_samples, 1, T_wav)` on CPU.
    """
    gen_cfg = {}
    cfg_device = None
    if cfg is not None:
        loaded = load_dict_config(cfg)
        gen_cfg = loaded.generation if "generation" in loaded else loaded
        cfg_device = loaded.get("device", gen_cfg.get("device", None))

    def _pick(val, key, default):
        if val is not None:
            return val
        if key in gen_cfg and gen_cfg[key] is not None:
            return gen_cfg[key]
        return default

    resolved_device = resolve_device(device or cfg_device or "auto")
    resolved_ckpt = _pick(ckpt, "ckpt", "out/dit/dit_encodec.pt")
    resolved_out_dir = out_dir if cfg is None else (out_dir if out_dir != "out/dit/audio_out" else gen_cfg.get("out_dir", out_dir))
    resolved_species = str(_pick(species, "species", "Diana"))
    resolved_call_type = str(_pick(call_type, "call_type", "Alarm"))
    resolved_n_samples = int(_pick(n_samples, "n_samples", 4))
    resolved_duration = float(_pick(duration, "duration", 3.0))
    resolved_steps = int(_pick(steps, "steps", 20))
    resolved_cfg_species = float(_pick(cfg_species, "cfg_species", 3.0))
    resolved_cfg_call = float(_pick(cfg_call, "cfg_call", 3.0))
    resolved_source_wav = _pick(source_wav, "source_wav", None)
    resolved_strength = float(_pick(strength, "strength", 0.6))
    resolved_seed = _pick(seed, "seed", None)
    if resolved_seed is not None:
        resolved_seed = int(resolved_seed)

    if model is None:
        ckpt_data = torch.load(Path(resolved_ckpt), map_location=resolved_device, weights_only=True)
        codec_name = ckpt_data.get("codec", "encodec")
        if codec is None:
            codec = load_codec(codec_name, device=resolved_device)
        model = SmallAudioDiT(**ckpt_data["cfg"]).to(resolved_device).eval()
        model.load_state_dict(ckpt_data["ema"])
        mean_t = ckpt_data["mean"].to(resolved_device)
        std_t = ckpt_data["std"].to(resolved_device)
        resolved_max_frames = int(
            ckpt_data.get("max_frames", int(3.0 * codec.sample_rate) // codec.stride)
        )
        d_lat = int(ckpt_data["cfg"]["d_lat"])
    else:
        if codec is None or mean is None or std is None:
            raise ValueError(
                "When passing a preloaded `model`, you must also provide `codec`, `mean`, and `std`."
            )
        model = model.to(resolved_device).eval()
        mean_t = mean.to(resolved_device)
        std_t = std.to(resolved_device)
        resolved_max_frames = (
            int(max_frames)
            if max_frames is not None
            else int(resolved_duration * codec.sample_rate) // codec.stride
        )
        d_lat = int(mean_t.shape[0])

    sp_idx = model.n_species if resolved_species == "none" else CLASSES.index(resolved_species)
    ct_idx = model.n_calls if resolved_call_type == "none" else CALL_TYPES.index(resolved_call_type)
    sp = torch.full((resolved_n_samples,), sp_idx, dtype=torch.long, device=resolved_device)
    ct = torch.full((resolved_n_samples,), ct_idx, dtype=torch.long, device=resolved_device)

    x_source = None
    if resolved_source_wav is not None:
        wav, _ = load_audio(resolved_source_wav,target_sr=codec.sample_rate,target_channels=1,ndim=2)
        max_samp = resolved_max_frames * codec.stride
        wav = wav[:, :max_samp]
        z_src = encode_audio(codec, wav, sr=codec.sample_rate).squeeze(0)  # (T, D_lat)
        z_src_norm = (z_src - mean_t) / std_t
        x_source = z_src_norm.unsqueeze(0).expand(resolved_n_samples, -1, -1).contiguous()
        n_frames = x_source.shape[1]
    else:
        n_frames = max(
            1, min(resolved_max_frames, int(resolved_duration * codec.sample_rate) // codec.stride)
        )

    z_norm = sample_ode(
        model,
        shape=(resolved_n_samples, n_frames, d_lat),
        species=sp,
        call_type=ct,
        steps=resolved_steps,
        cfg_species=resolved_cfg_species,
        cfg_call=resolved_cfg_call,
        x_source=x_source,
        strength=resolved_strength,
        seed=resolved_seed,
        device=resolved_device,
    )
    z = z_norm * std_t + mean_t                                     # (N, T, D_lat)
    wavs = decode_latent(codec, z, mono=True).cpu()                 # (N, 1, T_wav)

    saved_paths: list[Path] = []
    if resolved_out_dir is not None:
        out_path_dir = Path(resolved_out_dir)
        out_path_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{resolved_species}_{resolved_call_type}"
        if resolved_source_wav is not None:
            tag = f"edit_{Path(resolved_source_wav).stem}_to_{tag}_s{resolved_strength:.2f}"
        for i in range(resolved_n_samples):
            out_path = out_path_dir / f"{tag}_{i:02d}.wav"
            torchaudio.save(str(out_path), wavs[i], codec.sample_rate)
            saved_paths.append(out_path)
        print(
            f"Generated {resolved_n_samples} clips in {out_path_dir} "
            f"(codec={codec.name}, sr={codec.sample_rate} Hz)"
        )
    return wavs, codec.sample_rate, saved_paths


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Synthesize or edit primate calls with SmallAudioDiT"
    )
    parser.add_argument("--ckpt", type=str, default="out/dit/dit_encodec.pt")
    parser.add_argument("--out_dir", type=str, default="out/dit/audio_out")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--species", type=str, default="Diana", choices=CLASSES + ["none"])
    parser.add_argument("--call_type", type=str, default="Alarm", choices=CALL_TYPES + ["none"])
    parser.add_argument("--n_samples", type=int, default=4)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--cfg_species", type=float, default=3.0)
    parser.add_argument("--cfg_call", type=float, default=3.0)
    parser.add_argument("--source_wav", type=str, default=None, help="Real clip to edit/transfer")
    parser.add_argument("--strength", type=float, default=0.6, help="Edit strength in (0, 1]")
    parser.add_argument("--seed", type=int, default=None, help="Fix noise seed for counterfactuals")
    return parser


@hydra.main(version_base=None, config_path="../../configs", config_name="dit")
def _hydra_main(cfg: DictConfig) -> None:
    synth(cfg=cfg)


def _uses_argparse_cli(argv: list[str]) -> bool:
    return any(arg.split("=", 1)[0] in _CLI_FLAGS for arg in argv)


if __name__ == "__main__":
    if _uses_argparse_cli(sys.argv[1:]):
        args = _build_arg_parser().parse_args()
        synth(**vars(args))
    else:
        _hydra_main()
