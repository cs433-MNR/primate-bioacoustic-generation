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
from omegaconf import DictConfig
from tqdm import tqdm

from codec import SUPPORTED_CODECS, encode_audio, load_codec
from dataset.split import (
    EXCLUDED_SPLIT,
    SPLIT_TO_ID,
    VALID_SPLITS,
    assign_splits,
    resolve_clip_id,
    resolve_row_path,
)
from utils.audio import load_audio
from utils.labels import is_valid_label, label_to_id
from utils.types import ConfigSource, PathLike
from utils.utils import load_config_section, pick_config, resolve_device

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_LATENTS_DIR = _PROJECT_ROOT / "data" / "latents"

_CLI_FLAGS = {
    "--config",
    "--codec",
    "--clips_dir",
    "--cache",
    "--max_sec",
    "--max_frames",
    "--max_items",
    "--subset",
    "--seed",
    "--val_ratio",
    "--test_ratio",
    "--no_group",
    "--delimiter",
    "--device",
    "--bandwidth",
    "--model_type",
    "--model_id",
    "--subfolder",
}


def _round_robin_by_species(
    items: List[Tuple[Path, str, str, str, str, str]],
    limit: int,
    rng: random.Random,
) -> List[Tuple[Path, str, str, str, str, str]]:
    """Sample up to `limit` items round-robin across species in deterministic order."""
    if limit <= 0 or not items:
        return []
    if len(items) <= limit:
        return list(items)

    by_species: Dict[str, List[Tuple[Path, str, str, str, str, str]]] = defaultdict(list)
    for item in items:
        by_species[item[1]].append(item)

    buckets = []
    for sp in sorted(by_species.keys()):
        sp_items = list(by_species[sp])
        rng.shuffle(sp_items)
        buckets.append(sp_items)

    selected: List[Tuple[Path, str, str, str, str, str]] = []
    idx = 0
    while len(selected) < limit:
        added = False
        for bucket in buckets:
            if idx < len(bucket) and len(selected) < limit:
                selected.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def _collect_valid_clips(
    clips_dir: Path,
    max_items: Optional[int] = None,
    seed: int = 42,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    group_by_source: bool = True,
    delimiter: Optional[str] = None,
) -> List[Tuple[Path, str, str, str, str, str]]:
    """Read `clips_dir/index.csv`, attach splits, and optionally sample a stratified subset.

    If `index.csv` already has a populated `split` column (`train`/`val`/`test`), those
    splits are used directly. Otherwise, deterministic grouped & stratified splits are
    assigned on the fly via `dataset.split.assign_splits`.
    """
    index_path = clips_dir / "index.csv"
    valid_rows: List[Dict[str, str]] = []
    valid_paths: List[Path] = []
    raw_splits: List[str] = []

    # Read each row, find the path to the wav file, maintain a valid_rows list if its valid
    with open(index_path, newline="") as f:
        if delimiter is not None:
            delim = delimiter
        else:
            header = f.readline()
            f.seek(0)
            delim = ";" if header.count(";") >= header.count(",") else ","
        for row in csv.DictReader(f, delimiter=delim):
            sp = (row.get("species") or "").strip()
            ct = (row.get("calltype") or "").strip()
            if not is_valid_label((sp, ct), "both"):
                continue
            row_split = (row.get("split") or "").strip().lower()
            if row_split == EXCLUDED_SPLIT:
                continue
            raw_path = resolve_row_path(row)
            if raw_path is None:
                continue
            wav_path = Path(raw_path)
            if not wav_path.is_absolute():
                wav_path = clips_dir / wav_path
            if wav_path.exists():
                valid_rows.append(row)
                valid_paths.append(wav_path)
                raw_splits.append(row_split) # check if there is already a split column

    if not valid_rows:
        return []

    if all(s in SPLIT_TO_ID for s in raw_splits): # check if the split are all valids train, val, test
        splits = raw_splits
    else:
        train_ratio = round(1.0 - float(val_ratio) - float(test_ratio), 10) # train ratio with little noises
        splits = assign_splits(
            valid_rows,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            group_by_source=group_by_source,
        )
        print(
            f"Note: {index_path} has no complete 'split' column; assigned grouped & stratified "
            f"splits on-the-fly (train={train_ratio:.2f}, val={val_ratio:.2f}, test={test_ratio:.2f}, "
            f"seed={seed}). Run `python src/dataset/split.py --clips_dir {clips_dir}` to persist them."
        )

    valid: List[Tuple[Path, str, str, str, str, str]] = []
    for p, r, s in zip(valid_paths, valid_rows, splits):
        try:
            rel_str = p.relative_to(clips_dir).as_posix()
        except ValueError:
            rel_str = p.as_posix()
        valid.append((p, (r["species"]).strip(), (r["calltype"]).strip(), s, rel_str, resolve_clip_id(r)))

    if max_items is None or max_items <= 0 or len(valid) <= max_items:
        return valid

    # Preserve split membership while sampling proportionally across splits and species
    rng = random.Random(seed)
    by_split: Dict[str, List[Tuple[Path, str, str, str, str, str]]] = defaultdict(list)
    for item in valid:
        by_split[item[3]].append(item)

    total = len(valid)
    quotas: Dict[str, int] = {}
    for s in VALID_SPLITS:
        if not by_split[s]:
            quotas[s] = 0
        else:
            quotas[s] = min(len(by_split[s]), max(1, round(max_items * len(by_split[s]) / total)))

    # Adjust quotas so their sum equals max_items without dropping train to 0
    while sum(quotas.values()) > max_items:
        for s in ("test", "val", "train"):
            if sum(quotas.values()) <= max_items:
                break
            min_keep = 1 if s == "train" else 0
            if quotas[s] > min_keep:
                quotas[s] -= 1
    while sum(quotas.values()) < max_items:
        added = False
        for s in VALID_SPLITS:
            if sum(quotas.values()) >= max_items:
                break
            if quotas[s] < len(by_split[s]):
                quotas[s] += 1
                added = True
        if not added:
            break

    selected: List[Tuple[Path, str, str, str, str, str]] = []
    for s in VALID_SPLITS:
        selected.extend(_round_robin_by_species(by_split[s], quotas[s], rng))
    return selected


@torch.no_grad()
def encode_dataset(
    cfg: Optional[ConfigSource] = None,
    *,
    codec: Optional[str] = None,
    clips_dir: Optional[PathLike] = None,
    cache: Optional[PathLike] = None,
    max_sec: Optional[float] = None,
    max_frames: Optional[int] = None,
    max_items: Optional[int] = None,
    seed: Optional[int] = None,
    val_ratio: Optional[float] = None,
    test_ratio: Optional[float] = None,
    group_by_source: Optional[bool] = None,
    delimiter: Optional[str] = None,
    device: Optional[str] = None,
    codec_kwargs: Optional[Dict[str, Any]] = None,
    **extra_codec_kwargs: Any,
) -> Path:
    """Encode audio clips in `clips_dir/index.csv` with a frozen codec and save a `.pt` cache.

    Stores a `splits` tensor (`0=train, 1=val, 2=test`) alongside the latents and computes
    normalization `mean` and `std` strictly over valid frames of the `train` split to avoid
    validation/test data leakage.

    Accepts a Hydra `DictConfig` / YAML path (`cfg`), explicit keyword arguments, or both
    (explicit keyword arguments override values from `cfg`).

    Args:
        cfg (DictConfig | str | Path | None): Optional Hydra config or path to a YAML config
            (either a flat encoding config from `configs/encoding/` or a full `configs/dit/dit.yaml`).
        codec (str | None): Codec identifier (`"encodec"`, `"dac"`, or `"oobleck"`).
        clips_dir (str | Path | None): Directory containing `index.csv` and `.wav` clips.
        cache (str | Path | None): Destination `.pt` cache file path. If omitted, defaults to
            `<repo_root>/data/latents/latents_{codec}.pt` (or
            `<repo_root>/data/latents/latents_{codec}_subset{max_items}.pt` when `max_items`
            is set).
        max_sec (float | None): Maximum clip duration in seconds (crop/pad). Defaults to 3.0
            when `max_frames` is not set. Ignored if `max_frames` is provided.
        max_frames (int | None): Optional exact latent frame length (takes priority over
            `max_sec` when both are set). Useful for pretrained models requiring fixed latent
            lengths (e.g., `645` for TangoFlux, `1024` for Stable Audio Open). Computes
            `max_samp = max_frames * codec.stride` for exact stride alignment.
        max_items (int | None): If positive, encode a stratified subset of at most `max_items`
            clips (useful for quick smoke tests). `None` encodes the full dataset.
        seed (int | None): RNG seed used for fallback splitting and subset sampling.
        val_ratio (float | None): Fallback validation split ratio when `index.csv` has no
            `split` column. Defaults to 0.15.
        test_ratio (float | None): Fallback test split ratio when `index.csv` has no
            `split` column. Defaults to 0.15.
        group_by_source (bool | None): Whether fallback splitting groups clips by source
            recording. Defaults to True.
        device (str | None): Torch device (`"auto"`, `"cuda"`, `"mps"`, or `"cpu"`).
        codec_kwargs (dict | None): Extra loader kwargs passed to `load_codec` (e.g.
            `bandwidth=6.0`, `model_type="24khz"`, `model_id=...`).
        **extra_codec_kwargs: Additional loader kwargs merged into `codec_kwargs`.
        delimiter (str | None): Delimiter used to split the `index.csv` file. Defaults to
            `","`.

    Returns:
        Path: Path to the saved `.pt` latent cache file.
    """
    data_cfg, loaded = load_config_section(cfg, section="data")
    cfg_device = (
        loaded.get("device", data_cfg.get("device", None)) if loaded is not None else None
    )

    resolved_codec = str(pick_config(codec, data_cfg, "codec", "encodec"))
    resolved_clips_dir = Path(
        pick_config(clips_dir, data_cfg, "clips_dir", "data/clips_mixit")
    )
    resolved_max_frames_raw = pick_config(max_frames, data_cfg, "max_frames", None)
    resolved_max_sec_raw = pick_config(max_sec, data_cfg, "max_sec", None)
    resolved_max_items = pick_config(max_items, data_cfg, "max_items", None)
    if resolved_max_items is not None:
        resolved_max_items = int(resolved_max_items)
        if resolved_max_items <= 0:
            resolved_max_items = None
    resolved_seed = int(pick_config(seed, data_cfg, "seed", 42))
    resolved_val_ratio = float(pick_config(val_ratio, data_cfg, "val_ratio", 0.15))
    resolved_test_ratio = float(pick_config(test_ratio, data_cfg, "test_ratio", 0.15))
    resolved_group_by_source = bool(
        pick_config(group_by_source, data_cfg, "group_by_source", True)
    )
    resolved_delimiter = pick_config(delimiter, data_cfg, "delimiter", None)
    resolved_device = resolve_device(str(device or cfg_device or "auto"))

    resolved_cache_raw = pick_config(cache, data_cfg, "cache", None)
    if resolved_cache_raw is not None:
        cache_path = Path(resolved_cache_raw)
    elif resolved_max_items is not None:
        cache_path = _DEFAULT_LATENTS_DIR / f"latents_{resolved_codec}_subset{resolved_max_items}.pt"
    else:
        cache_path = _DEFAULT_LATENTS_DIR / f"latents_{resolved_codec}.pt"

    merged_codec_kwargs: Dict[str, Any] = {}
    if isinstance(data_cfg.get("codec_kwargs"), dict):
        merged_codec_kwargs.update(data_cfg["codec_kwargs"])
    if codec_kwargs:
        merged_codec_kwargs.update(codec_kwargs)
    if extra_codec_kwargs:
        merged_codec_kwargs.update(extra_codec_kwargs)

    loaded_codec = load_codec(resolved_codec, device=resolved_device, **merged_codec_kwargs)

    if resolved_max_frames_raw is not None:
        resolved_max_frames = int(resolved_max_frames_raw)
        if resolved_max_frames <= 0:
            raise ValueError(f"`max_frames` must be > 0, got {resolved_max_frames}.")
        max_samp = resolved_max_frames * loaded_codec.stride
        resolved_max_sec = float(max_samp) / float(loaded_codec.sample_rate)
        if resolved_max_sec_raw is not None:
            print(
                f"Note: both max_frames={resolved_max_frames} and max_sec={resolved_max_sec_raw} "
                f"were provided; using exact max_frames={resolved_max_frames} ({resolved_max_sec:.3f}s)."
            )
    else:
        resolved_max_sec = float(resolved_max_sec_raw) if resolved_max_sec_raw is not None else 3.0
        if resolved_max_sec <= 0.0:
            raise ValueError(f"`max_sec` must be > 0, got {resolved_max_sec}.")
        max_samp = int(resolved_max_sec * loaded_codec.sample_rate)
        resolved_max_frames = max(1, math.ceil(max_samp / loaded_codec.stride))
    max_frames_out = resolved_max_frames

    selected_clips = _collect_valid_clips(
        resolved_clips_dir,
        max_items=resolved_max_items,
        seed=resolved_seed,
        val_ratio=resolved_val_ratio,
        test_ratio=resolved_test_ratio,
        group_by_source=resolved_group_by_source,
        delimiter=resolved_delimiter,
    )
    if not selected_clips:
        raise RuntimeError(f"No valid clips found in {resolved_clips_dir / 'index.csv'}")

    latents, masks, species_ids, call_ids, split_ids = [], [], [], [], []
    rel_paths: List[str] = []
    clip_ids: List[str] = []
    orig_num_samples: List[int] = []
    for wav_path, sp, ct, split_name, rel_str, cid in tqdm(
        selected_clips, desc=f"Encoding ({loaded_codec.name})", unit="clip"
    ):
        wav, _ = load_audio(
            wav_path,
            target_sr=loaded_codec.sample_rate,
            target_channels=1,
            ndim=2,
        )

        wav = wav[:, :max_samp]
        n_valid_samp = int(wav.shape[1])
        valid_frames = min(max_frames_out, max(1, math.ceil(n_valid_samp / loaded_codec.stride)))
        if n_valid_samp < max_samp:
            wav = F.pad(wav, (0, max_samp - n_valid_samp))

        z = encode_audio(loaded_codec, (wav, loaded_codec.sample_rate)).squeeze(0).cpu()
        z = z[:max_frames_out]
        if z.shape[0] < max_frames_out:
            z = F.pad(z, (0, 0, 0, max_frames_out - z.shape[0]))

        mask = torch.zeros(max_frames_out, dtype=torch.bool)
        mask[:valid_frames] = True

        latents.append(z)
        masks.append(mask)
        sp_id, ct_id = label_to_id((sp, ct), task="both")  # type: ignore[misc]
        species_ids.append(sp_id)
        call_ids.append(ct_id)
        split_ids.append(SPLIT_TO_ID[split_name])
        rel_paths.append(rel_str)
        clip_ids.append(cid)
        orig_num_samples.append(n_valid_samp)

    latents_t = torch.stack(latents)                                  # (N, T_lat, D_lat)
    masks_t = torch.stack(masks)                                      # (N, T_lat)
    species_t = torch.tensor(species_ids, dtype=torch.long)           # (N,)
    call_t = torch.tensor(call_ids, dtype=torch.long)                 # (N,)
    splits_t = torch.tensor(split_ids, dtype=torch.long)              # (N,)
    orig_samples_t = torch.tensor(orig_num_samples, dtype=torch.long) # (N,)

    # Per-channel statistics over valid (non-padded) frames of the TRAIN split only
    train_frame_mask = masks_t & (splits_t == SPLIT_TO_ID["train"]).unsqueeze(1)
    if train_frame_mask.any():
        stats_vals = latents_t[train_frame_mask]
    else:
        stats_vals = latents_t[masks_t]
    mean = stats_vals.mean(dim=0)                                     # (D_lat,)
    std = stats_vals.std(dim=0).clamp(min=1e-5)                       # (D_lat,)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "codec": loaded_codec.name,
            "codec_sr": loaded_codec.sample_rate,
            "codec_stride": loaded_codec.stride,
            "codec_kwargs": merged_codec_kwargs,
            "max_frames": max_frames_out,
            "max_sec": float(resolved_max_sec),
            "clips_dir": str(resolved_clips_dir),
            "paths": rel_paths,
            "clip_ids": clip_ids,
            "orig_num_samples": orig_samples_t,
            "latents": latents_t,
            "masks": masks_t,
            "species": species_t,
            "calltypes": call_t,
            "splits": splits_t,
            "split_names": list(VALID_SPLITS),
            "mean": mean,
            "std": std,
        },
        cache_path,
    )
    n_train = int((splits_t == SPLIT_TO_ID["train"]).sum())
    n_val = int((splits_t == SPLIT_TO_ID["val"]).sum())
    n_test = int((splits_t == SPLIT_TO_ID["test"]).sum())
    subset_note = f" (subset={resolved_max_items})" if resolved_max_items is not None else ""
    print(
        f"Saved {len(latents_t)} cached {loaded_codec.name} latents{subset_note} to {cache_path} "
        f"(shape={tuple(latents_t.shape)}, sr={loaded_codec.sample_rate} Hz | "
        f"train={n_train}, val={n_val}, test={n_test}; stats from train only)"
    )
    return cache_path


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
        "--max_frames",
        type=int,
        default=None,
        help="Exact latent frame count (takes priority over --max_sec; e.g. 645 for TangoFlux)",
    )
    parser.add_argument(
        "--max_items",
        "--subset",
        dest="max_items",
        type=int,
        default=None,
        help="Encode only a stratified subset of N clips (e.g., 20) for quick testing",
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed for splitting / subset sampling")
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=None,
        help="Fallback validation split ratio if index.csv has no 'split' column (default 0.15)",
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=None,
        help="Fallback test split ratio if index.csv has no 'split' column (default 0.15)",
    )
    parser.add_argument(
        "--no_group",
        action="store_true",
        help="Disable grouping by source recording for fallback splitting",
    )
    parser.add_argument(
        "--delimiter",
        type=str,
        default=None,
        help="CSV delimiter for index.csv (auto-detects ';' vs ',' if omitted)",
    )
    parser.add_argument("--device", type=str, default=None, help="Torch device (auto/cuda/mps/cpu)")

    # Optional codec-specific loader arguments
    parser.add_argument("--bandwidth", type=float, default=None, help="EnCodec bandwidth (kbps)")
    parser.add_argument("--model_type", type=str, default=None, help="DAC model type (16khz/24khz/44khz)")
    parser.add_argument("--model_id", type=str, default=None, help="Oobleck HuggingFace repo ID")
    parser.add_argument("--subfolder", type=str, default=None, help="Oobleck subfolder name")
    return parser


_CONFIG_DIR = str(_PROJECT_ROOT / "configs" / "encoding")


@hydra.main(version_base=None, config_path=_CONFIG_DIR, config_name="encodec")
def _hydra_main(cfg: DictConfig) -> None:
    encode_dataset(cfg=cfg)


def _uses_argparse_cli(argv: List[str]) -> bool:
    return any(arg.split("=", 1)[0] in _CLI_FLAGS for arg in argv)


def main() -> None:
    """CLI entrypoint dispatching between explicit `argparse` flags and Hydra configs."""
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
            max_frames=args.max_frames,
            max_items=args.max_items,
            seed=args.seed,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            group_by_source=False if args.no_group else None,
            delimiter=args.delimiter,
            device=args.device,
            codec_kwargs=extra or None,
        )
    else:
        _hydra_main()


if __name__ == "__main__":
    main()
