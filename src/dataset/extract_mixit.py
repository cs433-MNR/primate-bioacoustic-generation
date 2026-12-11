"""Extract and separate individual primate calls from `VocalSequences` using pretrained MixIT.

Reuses:
- `taiprimates.separation.MixITSeparator` (`mixit_m8_tai.pt`, including `read_window` and
  built-in spectral-subtraction `postfilter=True`) to isolate calls from 5–10 kHz insect
  choruses, birds, and steady wind directly on raw `VocalSequences`.
- Shared annotation scanning, cosine edge-fading, peak normalization, `index.csv` writing,
  and `raw_file`-grouped train/val/test splitting from `dataset.extract_denoise`.
- Unified `soundfile` I/O and resampling from `utils.audio` and config helpers from `utils.utils`.

Outputs clips tailored for `dataset.encode` -> `CachedLatentDataset` -> `SmallAudioDiT`:
- Clipped to `[begin - call_pad, end + call_pad]` (capped at `max_dur = 3.0s`)
- Optional cosine edge fade (`fade_sec = 0.1s`) so zero-padding in `encode.py` is click-free
- Float32 peak normalization to `0.9` (preventing quiet-clip quantization noise)
- Optional spectral-gating fallback for species/clips where MixIT over-suppresses the call
  (e.g., `Petaurista` or `keep_db < min_keep_db`)

Supports Hydra CLI (`configs/dataset/extract_mixit.yaml`), direct `argparse` CLI, and Python API.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import hydra
import numpy as np
from omegaconf import DictConfig

from dataset.extract_denoise import estimate_noise_and_denoise
from dataset.prep_utils import finalize_extracted_dataset, scan_annotations
from utils.audio import apply_cosine_edge_fade, get_audio_info, load_audio, peak_normalize, prepare_waveform, save_audio
from utils.types import ConfigSource, PathLike
from utils.utils import load_config_section, pick_config, resolve_device

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):  # type: ignore[misc]
        return iterable


_CLI_FLAGS = {
    "--config",
    "--annotations_csv",
    "--wav_root",
    "--out_dir",
    "--out_raw",
    "--save_raw",
    "--no_save_raw",
    "--model_name",
    "--window_sec",
    "--postfilter",
    "--no_postfilter",
    "--union_db",
    "--min_score",
    "--call_pad",
    "--fade_sec",
    "--max_dur",
    "--target_sr",
    "--peak_norm",
    "--min_keep_db",
    "--fallback_species",
    "--create_splits",
    "--no_splits",
    "--group_col",
    "--seed",
    "--exclude_pairs",
    "--min_groups_per_pair",
    "--min_clips_per_pair",
    "--split_restarts",
    "--manifest_csv",
    "--device",
}


def _fallback_denoise_clip(
    src_path: Path,
    begin: float,
    end: float,
    *,
    pad_s: float,
    max_clip_s: float,
    sr: int,
    fade_s: float = 0.1,
    ctx_s: float = 2.0,
    prop_decrease: float = 0.75,
) -> Tuple[Optional[np.ndarray], bool]:
    """Spectral-gating fallback for rare/low-energy calls where MixIT suppresses the call."""
    file_sr, file_frames = get_audio_info(src_path)
    file_dur = file_frames / float(file_sr)
    ctx_start = max(0.0, begin - ctx_s)
    ctx_end = min(file_dur, end + ctx_s)
    if ctx_end <= ctx_start:
        return None, False

    ctx_mono, _ = load_audio(
        src_path,
        target_sr=sr,
        target_channels=1,
        ndim=1,
        frame_offset=int(ctx_start * file_sr),
        num_frames=max(1, int((ctx_end - ctx_start) * file_sr)),
    )
    ctx_np = ctx_mono.numpy()
    call_s = max(0, int((begin - ctx_start) * sr))
    call_e = min(len(ctx_np), int((end - ctx_start) * sr))
    denoised = estimate_noise_and_denoise(
        ctx_np, sr, call_s, call_e, prop_decrease=prop_decrease
    )

    clip_start = max(0.0, begin - pad_s)
    clip_end = min(file_dur, end + pad_s)
    uncapped_dur = clip_end - clip_start
    was_truncated = max_clip_s > 0.0 and uncapped_dur > max_clip_s
    clip_dur = min(uncapped_dur, max_clip_s) if max_clip_s > 0.0 else uncapped_dur
    trim_s = max(0, int((clip_start - ctx_start) * sr))
    trim_e = min(len(denoised), trim_s + int(clip_dur * sr))
    if trim_e <= trim_s:
        return None, False
    clip = denoised[trim_s:trim_e]
    if fade_s > 0.0 and clip.size > 0:
        clip = apply_cosine_edge_fade(clip, sr, call_s - trim_s, call_e - trim_s, fade_sec=fade_s)
    return clip, was_truncated


def extract_and_separate_dataset(
    cfg: Optional[ConfigSource] = None,
    *,
    annotations_csv: Optional[PathLike] = None,
    wav_root: Optional[PathLike] = None,
    out_dir: Optional[PathLike] = None,
    out_raw: Optional[PathLike] = None,
    save_raw: Optional[bool] = None,
    delimiter: Optional[str] = None,
    model_name: Optional[str] = None,
    window_sec: Optional[float] = None,
    postfilter: Optional[bool] = None,
    union_db: Optional[float] = None,
    min_score: Optional[float] = None,
    call_pad: Optional[float] = None,
    fade_sec: Optional[float] = None,
    max_dur: Optional[float] = None,
    target_sr: Optional[int] = None,
    peak_norm: Optional[float] = None,
    fallback_species: Optional[Sequence[str]] = None,
    min_keep_db: Optional[float] = None,
    fallback_prop_decrease: Optional[float] = None,
    create_splits: Optional[bool] = None,
    train_ratio: Optional[float] = None,
    val_ratio: Optional[float] = None,
    test_ratio: Optional[float] = None,
    group_col: Optional[str] = None,
    seed: Optional[int] = None,
    exclude_pairs: Optional[Iterable[Sequence[str]]] = None,
    min_groups_per_pair: Optional[int] = None,
    min_clips_per_pair: Optional[int] = None,
    split_restarts: Optional[int] = None,
    manifest_csv: Optional[PathLike] = None,
    device: Optional[str] = None,
) -> Path:
    """Extract and separate individual primate calls using `taiprimates.separation.MixITSeparator`.

    Produces a drop-in clip folder + `index.csv` (with `clip_id`, `raw_duration`, `duration`,
    `keep_db`, `method`, and grouped/stratified splits) compatible with `src/dataset/encode.py`,
    `CachedLatentDataset`, `codec_eval.py`, and `viewer.dataset`.

    Args:
        cfg: Optional Hydra `DictConfig` or path to a YAML config file.
        annotations_csv: Path to `Annotations_VocalUnits.csv`.
        wav_root: Root directory containing `VocalSequences/<Species>/*.wav`.
        out_dir: Output directory for separated clips and `index.csv`. Defaults to `data/clips_mixit`.
        out_raw: Output directory for raw extracted clips when `save_raw=True`.
        save_raw: Whether to also save peak-normalized raw clips + mirrored `index.csv`.
        delimiter: CSV delimiter for reading annotations and writing `index.csv`. Defaults to `";"`.
        model_name: Pretrained `MixITSeparator` name (default `"tai-primates-m8"`).
        window_sec: Minimum separation window (seconds) centered on each call. Defaults to `4.0`.
        postfilter: Apply built-in spectral-subtraction post-filter after MixIT. Defaults to `True`.
        union_db: Keep sources within `union_db` dB of the best source. Defaults to `12.0`.
        min_score: Minimum call score (dB) for secondary union sources. Defaults to `3.0`.
        call_pad: Padding (seconds) kept before/after each call. Defaults to `0.2`.
        fade_sec: Cosine edge fade duration (seconds) outside `[call - 0.1s, call + 0.1s]`.
            Defaults to `0.1` (`0.0` disables fading).
        max_dur: Maximum saved clip duration in seconds (`<= 0` or `None` extracts uncapped).
            Defaults to `10.0`.
        target_sr: Output sample rate in Hz (`22050` matches MixIT's native rate). Defaults to `22050`.
        peak_norm: Target peak amplitude (`0.9` recommended for codec encoding). Defaults to `0.9`.
        fallback_species: Species routed to spectral-gating fallback instead of MixIT (default
            `("Petaurista",)`, since MixIT drops Petaurista calls). Pass `()` to disable.
        min_keep_db: If MixIT `keep_db < min_keep_db`, fall back to spectral gating (`None` disables).
            Defaults to `-20.0`.
        fallback_prop_decrease: `prop_decrease` used when falling back to spectral gating. Defaults to `0.75`.
        create_splits: Automatically assign grouped & stratified `train`/`val`/`test` splits.
        train_ratio: Target train split fraction. Defaults to `0.70`.
        val_ratio: Target validation split fraction. Defaults to `0.15`.
        test_ratio: Target test split fraction. Defaults to `0.15`.
        group_col: Grouping column for splits (e.g., `"source_file"` or `"raw_file"`).
            Defaults to `"raw_file"`.
        seed: Random seed for reproducible splitting. Defaults to `42`.
        exclude_pairs: Optional `(species, calltype)` pairs (or `"Species/CallType"` strings)
            to mark `split="excluded"`.
        min_groups_per_pair: Exclude pairs with fewer than this many distinct recording groups
            (`0` disables). Defaults to `0`.
        min_clips_per_pair: Exclude pairs with fewer than this many clips (`0` disables).
            Defaults to `0`.
        split_restarts: Number of multi-start restarts for the split solver. Defaults to `32`.
        manifest_csv: Optional path to export a canonical split manifest CSV + SHA-256 sidecar.
        device: Torch device (`"auto"`, `"cuda"`, `"mps"`, or `"cpu"`).

    Returns:
        Path: Path to the generated `out_dir/index.csv`.
    """
    from taiprimates.separation import MixITSeparator

    cfg_dict, loaded = load_config_section(cfg, section="extract_mixit")
    cfg_device = (
        loaded.get("device", cfg_dict.get("device", None)) if loaded is not None else None
    )

    csv_path = Path(
        pick_config(
            annotations_csv,
            cfg_dict,
            "annotations_csv",
            "data/DataTaiNationalPark/Annotations_VocalUnits.csv",
        )
    )
    wav_dir = Path(
        pick_config(wav_root, cfg_dict, "wav_root", "data/DataTaiNationalPark/VocalSequences")
    )
    sep_dir = Path(pick_config(out_dir, cfg_dict, "out_dir", "data/clips_mixit"))
    raw_dir = Path(pick_config(out_raw, cfg_dict, "out_raw", "data/clips_raw"))
    do_save_raw = bool(pick_config(save_raw, cfg_dict, "save_raw", False))
    csv_delim = str(pick_config(delimiter, cfg_dict, "delimiter", ";"))

    sep_model_name = str(pick_config(model_name, cfg_dict, "model_name", "tai-primates-m8"))
    win_s = float(pick_config(window_sec, cfg_dict, "window_sec", 4.0))
    use_postfilter = bool(pick_config(postfilter, cfg_dict, "postfilter", True))
    u_db = float(pick_config(union_db, cfg_dict, "union_db", 12.0))
    m_score = float(pick_config(min_score, cfg_dict, "min_score", 3.0))

    pad_s = float(pick_config(call_pad, cfg_dict, "call_pad", 0.2))
    fade_s = float(pick_config(fade_sec, cfg_dict, "fade_sec", 0.1))
    max_clip_raw = pick_config(max_dur, cfg_dict, "max_dur", None)
    max_clip_s = float(max_clip_raw) if max_clip_raw is not None else 0.0
    sr = int(pick_config(target_sr, cfg_dict, "target_sr", 22050))
    peak = float(pick_config(peak_norm, cfg_dict, "peak_norm", 0.9))

    fb_species_raw = pick_config(fallback_species, cfg_dict, "fallback_species", ["Petaurista"])
    fb_species = {str(s).strip() for s in fb_species_raw} if fb_species_raw else set()
    min_kdb_raw = pick_config(min_keep_db, cfg_dict, "min_keep_db", -20.0)
    min_kdb = float(min_kdb_raw) if min_kdb_raw is not None else None
    fb_prop_dec = float(
        pick_config(fallback_prop_decrease, cfg_dict, "fallback_prop_decrease", 0.75)
    )

    do_split = bool(pick_config(create_splits, cfg_dict, "create_splits", True))
    tr_ratio = float(pick_config(train_ratio, cfg_dict, "train_ratio", 0.70))
    va_ratio = float(pick_config(val_ratio, cfg_dict, "val_ratio", 0.15))
    te_ratio = float(pick_config(test_ratio, cfg_dict, "test_ratio", 0.15))
    split_group_col = pick_config(group_col, cfg_dict, "group_col", "raw_file")
    split_seed = int(pick_config(seed, cfg_dict, "seed", 42))
    excl_pairs = pick_config(exclude_pairs, cfg_dict, "exclude_pairs", None)
    min_grp = int(pick_config(min_groups_per_pair, cfg_dict, "min_groups_per_pair", 0))
    min_clp = int(pick_config(min_clips_per_pair, cfg_dict, "min_clips_per_pair", 0))
    n_rest = int(pick_config(split_restarts, cfg_dict, "split_restarts", 32))
    manifest_raw = pick_config(manifest_csv, cfg_dict, "manifest_csv", None)
    manifest_path = Path(manifest_raw) if manifest_raw else None
    dev = resolve_device(str(device or cfg_device or "auto"))

    wav_index, by_file = scan_annotations(csv_path, wav_dir, delimiter=csv_delim)

    print(f"Loading MixITSeparator ({sep_model_name!r}) on {dev} ...")
    separator = MixITSeparator.from_pretrained(sep_model_name, device=dev)

    sep_dir.mkdir(parents=True, exist_ok=True)
    if do_save_raw:
        raw_dir.mkdir(parents=True, exist_ok=True)

    index_rows: List[Dict[str, Any]] = []
    skipped = 0
    n_fallback = 0
    truncated = 0

    for fname in tqdm(sorted(by_file.keys()), desc="Separating (MixIT)"):
        annots = by_file[fname]
        src_path = wav_index[fname]

        for idx, ann in enumerate(annots):
            sp = ann["species"]
            begin = ann["begin"]
            end = ann["end"]

            stem = Path(fname).stem
            clip_id = f"{stem}_{idx:04d}"
            rel_path = Path(sp) / f"{clip_id}.wav"
            dst_sep = sep_dir / rel_path
            dst_raw = (raw_dir / rel_path) if do_save_raw else None

            try:
                method = "mixit"
                keep_db = float("nan")
                raw_clip: Optional[np.ndarray] = None
                was_truncated = False

                if sp in fb_species:
                    clip, was_truncated = _fallback_denoise_clip(
                        src_path,
                        begin,
                        end,
                        pad_s=pad_s,
                        max_clip_s=max_clip_s,
                        sr=sr,
                        fade_s=fade_s,
                        prop_decrease=fb_prop_dec,
                    )
                    method = "fallback_noisereduce"
                    n_fallback += 1
                else:
                    res = separator.isolate(
                        src_path,
                        span=(begin, end),
                        window=win_s,
                        postfilter=use_postfilter,
                        return_sources=False,
                        union_db=u_db,
                        min_score=m_score,
                    )
                    keep_db = float(res.keep_db)
                    win_sr = int(res.sample_rate)

                    # Resample to target_sr if needed
                    call_wav_t, _ = prepare_waveform(
                        (res.call, win_sr), target_sr=sr, target_channels=1, ndim=1
                    )
                    call_wav = call_wav_t.numpy()
                    if dst_raw is not None:
                        raw_full_t, _ = prepare_waveform(
                            (res.call + res.residual, win_sr),
                            target_sr=sr,
                            target_channels=1,
                            ndim=1,
                        )
                        raw_full = raw_full_t.numpy()
                    else:
                        raw_full = None

                    rel_b, rel_e = res.span
                    c0 = max(0, int(round(rel_b * sr)))
                    c1 = min(len(call_wav), int(round(rel_e * sr)))
                    s0 = max(0, int(round((rel_b - pad_s) * sr)))
                    s1 = min(len(call_wav), int(round((rel_e + pad_s) * sr)))
                    if max_clip_s > 0.0:
                        max_samples = int(round(max_clip_s * sr))
                        if s1 - s0 > max_samples:
                            s1 = s0 + max_samples
                            was_truncated = True

                    clip = call_wav[s0:s1]
                    if raw_full is not None:
                        raw_clip = raw_full[s0:s1]

                    if fade_s > 0.0 and clip.size > 0:
                        clip = apply_cosine_edge_fade(
                            clip, sr, c0 - s0, c1 - s0, fade_sec=fade_s
                        )

                    # Fallback if MixIT over-suppressed the call
                    too_quiet = clip.size == 0 or float(np.abs(clip).max()) < 1e-6
                    low_keep = min_kdb is not None and np.isfinite(keep_db) and keep_db < min_kdb
                    if too_quiet or low_keep:
                        clip, was_truncated = _fallback_denoise_clip(
                            src_path,
                            begin,
                            end,
                            pad_s=pad_s,
                            max_clip_s=max_clip_s,
                            sr=sr,
                            fade_s=fade_s,
                            prop_decrease=fb_prop_dec,
                        )
                        method = "fallback_noisereduce"
                        n_fallback += 1

                if clip is None:
                    skipped += 1
                    continue

                clip_norm = peak_normalize(clip, peak=peak)
                if clip_norm is None:
                    skipped += 1
                    continue
                save_audio(dst_sep, clip_norm, sr)

                raw_rel_str = ""
                if dst_raw is not None:
                    if raw_clip is None:
                        file_sr, file_frames = get_audio_info(src_path)
                        file_dur = file_frames / float(file_sr)
                        r0 = max(0.0, begin - pad_s)
                        r1 = min(file_dur, end + pad_s)
                        if max_clip_s > 0.0:
                            r1 = min(r1, r0 + max_clip_s)
                        raw_t, _ = load_audio(
                            src_path,
                            target_sr=sr,
                            target_channels=1,
                            ndim=1,
                            frame_offset=int(r0 * file_sr),
                            num_frames=max(1, int((r1 - r0) * file_sr)),
                        )
                        raw_clip = raw_t.numpy()
                    raw_norm = peak_normalize(raw_clip, peak=peak)
                    if raw_norm is not None:
                        save_audio(dst_raw, raw_norm, sr)
                        raw_rel_str = rel_path.as_posix()

                saved_dur = len(clip_norm) / float(sr)
                raw_dur = max(0.0, end - begin)
                if was_truncated:
                    truncated += 1
                index_rows.append(
                    {
                        "clip_id": clip_id,
                        "path": rel_path.as_posix(),
                        "path_raw": raw_rel_str,
                        "species": sp,
                        "calltype": ann["calltype"],
                        "source_file": ann["source_file"],
                        "raw_file": ann["raw_file"],
                        "date": ann["date"],
                        "time": ann["time"],
                        "zone": ann["zone"],
                        "begin": f"{begin:.6f}",
                        "end": f"{end:.6f}",
                        "raw_duration": f"{raw_dur:.4f}",
                        "duration": f"{saved_dur:.4f}",
                        "keep_db": f"{keep_db:.2f}" if np.isfinite(keep_db) else "",
                        "method": method,
                    }
                )
            except Exception as exc:
                print(f"  Skipped {fname}[{idx}]: {exc}")
                skipped += 1

    print(f"  MixIT clips : {len(index_rows) - n_fallback} | Fallback : {n_fallback}")
    return finalize_extracted_dataset(
        index_rows,
        sep_dir,
        delimiter=csv_delim,
        do_split=do_split,
        train_ratio=tr_ratio,
        val_ratio=va_ratio,
        test_ratio=te_ratio,
        group_col=split_group_col,
        seed=split_seed,
        exclude_pairs=excl_pairs,
        min_groups_per_pair=min_grp,
        min_clips_per_pair=min_clp,
        n_restarts=n_rest,
        manifest_csv=manifest_path,
        raw_dir=raw_dir if do_save_raw else None,
        skipped=skipped,
        truncated=truncated,
        max_dur=max_clip_s if max_clip_s > 0.0 else None,
        label="MixIT extraction & separation",
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract & separate individual primate call clips using MixITSeparator"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config file (e.g., configs/dataset/extract_mixit.yaml)",
    )
    parser.add_argument("--annotations_csv", type=str, default=None, help="Path to Annotations_VocalUnits.csv")
    parser.add_argument("--wav_root", type=str, default=None, help="Directory with VocalSequences/<Species>/*.wav")
    parser.add_argument("--out_dir", type=str, default=None, help="Output folder for separated clips & index.csv")
    parser.add_argument("--out_raw", type=str, default=None, help="Output folder for raw extracted clips")
    parser.add_argument("--save_raw", action="store_true", help="Also save raw extracted clips + index.csv")
    parser.add_argument("--no_save_raw", action="store_true", help="Do not save raw extracted clips")
    parser.add_argument("--model_name", type=str, default=None, help="Pretrained MixIT model name")
    parser.add_argument("--window_sec", type=float, default=None, help="Min separation window in seconds")
    parser.add_argument("--postfilter", action="store_true", help="Enable spectral-subtraction post-filter")
    parser.add_argument("--no_postfilter", action="store_true", help="Disable spectral-subtraction post-filter")
    parser.add_argument("--union_db", type=float, default=None, help="Source union threshold in dB")
    parser.add_argument("--min_score", type=float, default=None, help="Min call score (dB) for secondary sources")
    parser.add_argument("--call_pad", type=float, default=None, help="Padding around call in seconds")
    parser.add_argument("--fade_sec", type=float, default=None, help="Cosine edge fade in seconds (0 disables)")
    parser.add_argument("--max_dur", type=float, default=None, help="Max saved clip duration in seconds")
    parser.add_argument("--target_sr", type=int, default=None, help="Target sample rate in Hz")
    parser.add_argument("--peak_norm", type=float, default=None, help="Target peak amplitude (<=0 disables)")
    parser.add_argument("--min_keep_db", type=float, default=None, help="Fallback threshold on MixIT keep_db")
    parser.add_argument(
        "--fallback_species",
        nargs="*",
        default=None,
        help="Species routed to spectral-gating fallback (pass empty to disable)",
    )
    parser.add_argument("--create_splits", action="store_true", help="Generate train/val/test splits in index.csv")
    parser.add_argument("--no_splits", action="store_true", help="Skip generating train/val/test splits")
    parser.add_argument("--group_col", type=str, default=None, help="Column to group splits by (default: raw_file)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for splitting")
    parser.add_argument("--exclude_pairs", nargs="*", default=None, help="Optional 'Species/CallType' pairs to exclude")
    parser.add_argument("--min_groups_per_pair", type=int, default=None, help="Exclude pairs with fewer than N recording groups")
    parser.add_argument("--min_clips_per_pair", type=int, default=None, help="Exclude pairs with fewer than N clips")
    parser.add_argument("--split_restarts", type=int, default=None, help="Multi-start restarts for split solver")
    parser.add_argument("--manifest_csv", type=str, default=None, help="Optional path to export canonical split manifest")
    parser.add_argument("--device", type=str, default=None, help="Torch device (auto/cuda/mps/cpu)")
    return parser


_CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "configs" / "dataset")


@hydra.main(version_base=None, config_path=_CONFIG_DIR, config_name="extract_mixit")
def _hydra_main(cfg: DictConfig) -> None:
    extract_and_separate_dataset(cfg=cfg)


def _uses_argparse_cli(argv: List[str]) -> bool:
    return any(arg.split("=", 1)[0] in _CLI_FLAGS for arg in argv)


def main() -> None:
    """CLI entrypoint supporting both Hydra YAML overrides and explicit `--flag` arguments."""
    if _uses_argparse_cli(sys.argv[1:]):
        args = _build_arg_parser().parse_args()
        save_raw_val: Optional[bool] = True if args.save_raw else (False if args.no_save_raw else None)
        postfilter_val: Optional[bool] = True if args.postfilter else (False if args.no_postfilter else None)
        splits_val: Optional[bool] = True if args.create_splits else (False if args.no_splits else None)
        extract_and_separate_dataset(
            cfg=args.config,
            annotations_csv=args.annotations_csv,
            wav_root=args.wav_root,
            out_dir=args.out_dir,
            out_raw=args.out_raw,
            save_raw=save_raw_val,
            model_name=args.model_name,
            window_sec=args.window_sec,
            postfilter=postfilter_val,
            union_db=args.union_db,
            min_score=args.min_score,
            call_pad=args.call_pad,
            fade_sec=args.fade_sec,
            max_dur=args.max_dur,
            target_sr=args.target_sr,
            peak_norm=args.peak_norm,
            fallback_species=args.fallback_species,
            min_keep_db=args.min_keep_db,
            create_splits=splits_val,
            group_col=args.group_col,
            seed=args.seed,
            exclude_pairs=args.exclude_pairs,
            min_groups_per_pair=args.min_groups_per_pair,
            min_clips_per_pair=args.min_clips_per_pair,
            split_restarts=args.split_restarts,
            manifest_csv=args.manifest_csv,
            device=args.device,
        )
    else:
        _hydra_main()


if __name__ == "__main__":
    main()
