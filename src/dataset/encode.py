"""Offline codec latent encoding script and API for primate bioacoustic datasets.

Supports three usage modes:
1. **Hydra CLI with per-codec YAML configs in `configs/encoding/`**:
       python src/dataset/encode.py                                  # encodec (default)
       python src/dataset/encode.py --config-name dac                # DAC full dataset
       python src/dataset/encode.py --config-name oobleck            # Oobleck full dataset
       python src/dataset/encode.py --config-name test_subset        # 20-item test subset
       python src/dataset/encode.py --config-name dac max_items=20   # override subset size
2. **Direct `argparse` CLI (explicit flags)**:
       python src/dataset/encode.py --codec encodec --clips_dir clips_denoised_075
       python src/dataset/encode.py --codec dac --max_items 20
       python src/dataset/encode.py --config configs/encoding/oobleck.yaml --max_items 20
3. **Python / Notebook API**:
       from dataset import encode_dataset
       encode_dataset("configs/encoding/encodec.yaml")
       encode_dataset(codec="dac", clips_dir="clips_denoised_075", max_items=20)
"""

import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hydra
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from codec import SUPPORTED_CODECS, encode_audio, load_codec
from common.constants import CALL_TYPES, CLASSES
from utils.audio import load_audio
from utils.utils import load_dict_config, resolve_device

_CLI_FLAGS = {
    "--config",
    "--codec",
    "--clips_dir",
    "--cache",
    "--max_sec",
    "--max_items",
    "--subset",
    "--seed",
    "--device",
    "--bandwidth",
    "--model_type",
    "--model_id",
    "--subfolder",
}


def _collect_valid_clips(
    clips_dir: Path,
    max_items: Optional[int] = None,
    seed: int = 42,
) -> List[Tuple[Path, str, str]]:
    """Read `clips_dir/index.csv`, filter valid rows, and optionally sample a stratified subset."""
    index_path = clips_dir / "index.csv"
    valid: List[Tuple[Path, str, str]] = []
    with open(index_path) as f:
        for row in csv.DictReader(f):
            sp = row.get("species", "")
            ct = row.get("call_type", "")
            if sp not in CLASSES or ct not in CALL_TYPES:
                continue
            wav_path = Path(row["path"])
            if not wav_path.is_absolute():
                wav_path = clips_dir / wav_path
            if wav_path.exists():
                valid.append((wav_path, sp, ct))

    if max_items is None or max_items <= 0 or len(valid) <= max_items:
        return valid

    # Round-robin across species (shuffled deterministically) so small test subsets cover all species
    rng = random.Random(seed)
    by_species: Dict[str, List[Tuple[Path, str, str]]] = defaultdict(list)
    for item in valid:
        by_species[item[1]].append(item)

    buckets = []
    for sp in sorted(by_species.keys()):
        items = by_species[sp]
        rng.shuffle(items)
        buckets.append(items)

    selected: List[Tuple[Path, str, str]] = []
    idx = 0
    while len(selected) < max_items:
        added = False
        for bucket in buckets:
            if idx < len(bucket) and len(selected) < max_items:
                selected.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


@torch.no_grad()
def encode_dataset(
    cfg: Optional[DictConfig | str | Path] = None,
    *,
    codec: Optional[str] = None,
    clips_dir: Optional[str | Path] = None,
    cache: Optional[str | Path] = None,
    max_sec: Optional[float] = None,
    max_items: Optional[int] = None,
    seed: Optional[int] = None,
    device: Optional[str] = None,
    codec_kwargs: Optional[Dict[str, Any]] = None,
    **extra_codec_kwargs: Any,
) -> Path:
    """Encode audio clips in `clips_dir/index.csv` with a frozen codec and save a `.pt` cache.

    Accepts a Hydra `DictConfig` / YAML path (`cfg`), explicit keyword arguments, or both
    (explicit keyword arguments override values from `cfg`).

    Args:
        cfg (DictConfig | str | Path | None): Optional Hydra config or path to a YAML config
            (either a flat encoding config from `configs/encoding/` or a full `configs/dit.yaml`).
        codec (str | None): Codec identifier (`"encodec"`, `"dac"`, or `"oobleck"`).
        clips_dir (str | Path | None): Directory containing `index.csv` and `.wav` clips.
        cache (str | Path | None): Destination `.pt` cache file path. If omitted, defaults to
            `out/latents_{codec}.pt` (or `out/latents_{codec}_subset{max_items}.pt` when
            `max_items` is set).
        max_sec (float | None): Maximum clip duration in seconds (crop/pad). Defaults to 3.0.
        max_items (int | None): If positive, encode a stratified subset of at most `max_items`
            clips (useful for quick smoke tests). `None` encodes the full dataset.
        seed (int | None): RNG seed used for subset sampling when `max_items` is set.
        device (str | None): Torch device (`"auto"`, `"cuda"`, `"mps"`, or `"cpu"`).
        codec_kwargs (dict | None): Extra loader kwargs passed to `load_codec` (e.g.
            `bandwidth=6.0`, `model_type="24khz"`, `model_id=...`).
        **extra_codec_kwargs: Additional loader kwargs merged into `codec_kwargs`.

    Returns:
        Path: Path to the saved `.pt` latent cache file.
    """
    data_cfg: Dict[str, Any] = {}
    cfg_device = None
    if cfg is not None:
        loaded = load_dict_config(cfg)
        raw_section = loaded.data if "data" in loaded else loaded
        data_cfg = OmegaConf.to_container(raw_section, resolve=True)  # type: ignore[assignment]
        cfg_device = loaded.get("device", data_cfg.get("device", None))

    def _pick(val, key, default):
        if val is not None:
            return val
        if key in data_cfg and data_cfg[key] is not None:
            return data_cfg[key]
        return default

    resolved_codec = str(_pick(codec, "codec", "encodec"))
    resolved_clips_dir = Path(_pick(clips_dir, "clips_dir", "clips_denoised_075"))
    resolved_max_sec = float(_pick(max_sec, "max_sec", 3.0))
    resolved_max_items = _pick(max_items, "max_items", None)
    if resolved_max_items is not None:
        resolved_max_items = int(resolved_max_items)
        if resolved_max_items <= 0:
            resolved_max_items = None
    resolved_seed = int(_pick(seed, "seed", 42))
    resolved_device = resolve_device(str(device or cfg_device or "auto"))

    resolved_cache_raw = _pick(cache, "cache", None)
    if resolved_cache_raw is not None:
        cache_path = Path(resolved_cache_raw)
    elif resolved_max_items is not None:
        cache_path = Path(f"out/latents_{resolved_codec}_subset{resolved_max_items}.pt")
    else:
        cache_path = Path(f"out/latents_{resolved_codec}.pt")

    merged_codec_kwargs: Dict[str, Any] = {}
    if isinstance(data_cfg.get("codec_kwargs"), dict):
        merged_codec_kwargs.update(data_cfg["codec_kwargs"])
    if codec_kwargs:
        merged_codec_kwargs.update(codec_kwargs)
    if extra_codec_kwargs:
        merged_codec_kwargs.update(extra_codec_kwargs)

    loaded_codec = load_codec(resolved_codec, device=resolved_device, **merged_codec_kwargs)

    max_samp = int(resolved_max_sec * loaded_codec.sample_rate)
    max_frames = max(1, math.ceil(max_samp / loaded_codec.stride))

    selected_clips = _collect_valid_clips(
        resolved_clips_dir, max_items=resolved_max_items, seed=resolved_seed
    )
    if not selected_clips:
        raise RuntimeError(f"No valid clips found in {resolved_clips_dir / 'index.csv'}")

    latents, masks, species_ids, call_ids = [], [], [], []
    for wav_path, sp, ct in selected_clips:
        wav, _ = load_audio(
            wav_path,
            target_sr=loaded_codec.sample_rate,
            target_channels=1,
            ndim=2,
        )

        wav = wav[:, :max_samp]
        valid_frames = min(max_frames, max(1, math.ceil(wav.shape[1] / loaded_codec.stride)))
        if wav.shape[1] < max_samp:
            wav = F.pad(wav, (0, max_samp - wav.shape[1]))

        z = encode_audio(loaded_codec, wav, sr=loaded_codec.sample_rate).squeeze(0).cpu()
        z = z[:max_frames]
        if z.shape[0] < max_frames:
            z = F.pad(z, (0, 0, 0, max_frames - z.shape[0]))

        mask = torch.zeros(max_frames, dtype=torch.bool)
        mask[:valid_frames] = True

        latents.append(z)
        masks.append(mask)
        species_ids.append(CLASSES.index(sp))
        call_ids.append(CALL_TYPES.index(ct))

    latents_t = torch.stack(latents)                                  # (N, T_lat, D_lat)
    masks_t = torch.stack(masks)                                      # (N, T_lat)
    species_t = torch.tensor(species_ids, dtype=torch.long)           # (N,)
    call_t = torch.tensor(call_ids, dtype=torch.long)                 # (N,)

    # Global per-channel statistics over valid (non-padded) frames only
    valid_vals = latents_t[masks_t]                                   # (N_valid, D_lat)
    mean = valid_vals.mean(dim=0)                                     # (D_lat,)
    std = valid_vals.std(dim=0).clamp(min=1e-5)                       # (D_lat,)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "codec": loaded_codec.name,
            "codec_sr": loaded_codec.sample_rate,
            "codec_stride": loaded_codec.stride,
            "max_frames": max_frames,
            "latents": latents_t,
            "masks": masks_t,
            "species": species_t,
            "call_types": call_t,
            "mean": mean,
            "std": std,
        },
        cache_path,
    )
    subset_note = f" (subset={resolved_max_items})" if resolved_max_items is not None else ""
    print(
        f"Saved {len(latents_t)} cached {loaded_codec.name} latents{subset_note} to {cache_path} "
        f"(shape={tuple(latents_t.shape)}, sr={loaded_codec.sample_rate} Hz)"
    )
    return cache_path


# Backward-compatible alias
precompute_latents = encode_dataset


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Encode primate audio clips into cached neural codec latents"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config file (e.g., configs/encoding/encodec.yaml)",
    )
    parser.add_argument(
        "--codec",
        type=str,
        default=None,
        choices=list(SUPPORTED_CODECS),
        help="Codec to use (encodec, dac, oobleck)",
    )
    parser.add_argument("--clips_dir", type=str, default=None, help="Directory containing index.csv")
    parser.add_argument("--cache", type=str, default=None, help="Output .pt cache path")
    parser.add_argument("--max_sec", type=float, default=None, help="Max clip duration in seconds")
    parser.add_argument(
        "--max_items",
        "--subset",
        dest="max_items",
        type=int,
        default=None,
        help="Encode only a stratified subset of N clips (e.g., 20) for quick testing",
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed for subset sampling")
    parser.add_argument("--device", type=str, default=None, help="Torch device (auto/cuda/mps/cpu)")

    # Optional codec-specific loader arguments
    parser.add_argument("--bandwidth", type=float, default=None, help="EnCodec bandwidth (kbps)")
    parser.add_argument("--model_type", type=str, default=None, help="DAC model type (16khz/24khz/44khz)")
    parser.add_argument("--model_id", type=str, default=None, help="Oobleck HuggingFace repo ID")
    parser.add_argument("--subfolder", type=str, default=None, help="Oobleck subfolder name")
    return parser


@hydra.main(version_base=None, config_path="../../configs/encoding", config_name="encodec")
def _hydra_main(cfg: DictConfig) -> None:
    encode_dataset(cfg=cfg)


def _uses_argparse_cli(argv: List[str]) -> bool:
    return any(arg.split("=", 1)[0] in _CLI_FLAGS for arg in argv)


if __name__ == "__main__":
    if _uses_argparse_cli(sys.argv[1:]):
        args = _build_arg_parser().parse_args()
        extra: Dict[str, Any] = {}
        for k in ("bandwidth", "model_type", "model_id", "subfolder"):
            v = getattr(args, k)
            if v is not None:
                extra[k] = v
        encode_dataset(
            cfg=args.config,
            codec=args.codec,
            clips_dir=args.clips_dir,
            cache=args.cache,
            max_sec=args.max_sec,
            max_items=args.max_items,
            seed=args.seed,
            device=args.device,
            codec_kwargs=extra or None,
        )
    else:
        _hydra_main()
