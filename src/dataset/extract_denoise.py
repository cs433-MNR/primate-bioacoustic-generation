"""Extract individual primate call clips from `VocalSequences` and denoise them via spectral gating.

Adapted from `external/bio-acoustics-main/data_preparation/extract_and_denoise.py` for this
repository's `data/` layout, preserving full sequence and raw-recording metadata (`source_file`,
`raw_file`, `date`, `time`, `zone`, `begin`, `end`, `duration`) in `index.csv` so downstream
splitting (`src/dataset/split.py`) can group by 30-minute raw recording to prevent background
noise leakage across train/val/test splits.

Supports three usage modes:
1. **Hydra CLI (YAML config + overrides)**:
       python src/dataset/extract_denoise.py
       python src/dataset/extract_denoise.py prop_decrease=0.85 out_denoised=data/clips_denoised_085
       python src/dataset/extract_denoise.py save_raw=false create_splits=true
2. **Direct `argparse` CLI (explicit flags)**:
       python src/dataset/extract_denoise.py --prop_decrease 0.75 --out_denoised data/clips_denoised_075
       python src/dataset/extract_denoise.py --config configs/dataset/extract_denoise.yaml --no_save_raw
3. **Python / Notebook API**:
       from dataset import extract_and_denoise_dataset
       index_path = extract_and_denoise_dataset("configs/dataset/extract_denoise.yaml")
       index_path = extract_and_denoise_dataset(prop_decrease=0.75, out_denoised="data/clips_denoised_075")
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from common.constants import CALL_TYPES, CLASSES
from dataset.split import split_index_csv
from utils.audio import get_audio_info, load_audio, save_audio
from utils.utils import load_config_section, pick_config
from tqdm import tqdm



_CLI_FLAGS = {
    "--config",
    "--annotations_csv",
    "--wav_root",
    "--out_denoised",
    "--out_raw",
    "--save_raw",
    "--no_save_raw",
    "--prop_decrease",
    "--call_pad",
    "--context_sec",
    "--max_dur",
    "--target_sr",
    "--peak_norm",
    "--create_splits",
    "--no_splits",
    "--group_col",
    "--seed",
}


def estimate_noise_and_denoise(
    wav_np: np.ndarray,
    sr: int,
    call_start_in_clip: int,
    call_end_in_clip: int,
    *,
    prop_decrease: float = 0.75,
    stationary: bool = False,
    n_fft: int = 1024,
    freq_mask_smooth_hz: int = 500,
    time_mask_smooth_ms: int = 50,
) -> np.ndarray:
    """Apply spectral-gating denoising using surrounding silent context as the noise profile.

        Function copied and slightly modified from `extract_of_denoise.py` of data_preparation

    Args:
        wav_np: 1D float32 context waveform `(T,)` containing the call plus surrounding context.
        sr: Sample rate in Hz.
        call_start_in_clip: Sample index where the annotated call starts inside `wav_np`.
        call_end_in_clip: Sample index where the annotated call ends inside `wav_np`.
        prop_decrease: Proportion to reduce noise by in `[0, 1]`. Defaults to 0.75.
        stationary: Whether to assume stationary background noise. Defaults to False.
        n_fft: FFT window size for spectral gating. Defaults to 1024.
        freq_mask_smooth_hz: Frequency smoothing bandwidth in Hz. Defaults to 500.
        time_mask_smooth_ms: Temporal smoothing window in ms. Defaults to 50.

    Returns:
        np.ndarray: Denoised 1D float32 waveform of the same length as `wav_np`.
    """
    try:
        import noisereduce as nr
    except ImportError as exc:
        raise ImportError("`noisereduce` is required for denoising. Install it with `uv sync` or `pip install noisereduce`.") from exc

    noise_samples: List[np.ndarray] = []
    min_ctx = int(sr * 0.1)  # require at least 100 ms of context
    if call_start_in_clip > min_ctx:
        noise_samples.append(wav_np[:call_start_in_clip])
    if call_end_in_clip < len(wav_np) - min_ctx:
        noise_samples.append(wav_np[call_end_in_clip:])

    noise_profile = np.concatenate(noise_samples) if noise_samples else wav_np

    denoised = nr.reduce_noise(
        y=wav_np,
        sr=sr,
        y_noise=noise_profile,
        prop_decrease=float(prop_decrease),
        stationary=bool(stationary),
        n_fft=int(n_fft),
        freq_mask_smooth_hz=int(freq_mask_smooth_hz),
        time_mask_smooth_ms=int(time_mask_smooth_ms),
    )
    return np.asarray(denoised, dtype=np.float32)


def extract_and_denoise_dataset(
    cfg: Optional[DictConfig | str | Path] = None,
    *,
    annotations_csv: Optional[str | Path] = None,
    wav_root: Optional[str | Path] = None,
    out_denoised: Optional[str | Path] = None,
    out_raw: Optional[str | Path] = None,
    save_raw: Optional[bool] = None,
    delimiter: Optional[str] = None,
    call_pad: Optional[float] = None,
    context_sec: Optional[float] = None,
    max_dur: Optional[float] = None,
    target_sr: Optional[int] = None,
    peak_norm: Optional[float] = None,
    prop_decrease: Optional[float] = None,
    stationary: Optional[bool] = None,
    n_fft: Optional[int] = None,
    freq_mask_smooth_hz: Optional[int] = None,
    time_mask_smooth_ms: Optional[int] = None,
    create_splits: Optional[bool] = None,
    train_ratio: Optional[float] = None,
    val_ratio: Optional[float] = None,
    test_ratio: Optional[float] = None,
    group_col: Optional[str] = None,
    seed: Optional[int] = None,
) -> Path:
    """Extract individual annotated calls from `VocalSequences`, denoise, and write `index.csv`.

    Each call is extracted with `context_sec` seconds of surrounding audio for spectral-gating
    noise estimation, trimmed to `[begin - call_pad, end + call_pad]` (capped at `max_dur`),
    peak-normalized, and saved under `out_denoised/<Species>/<stem>_<idx:04d>.wav`.

    The generated `out_denoised/index.csv` stores portable relative paths alongside full
    provenance metadata (`source_file`, `raw_file`, `date`, `time`, `zone`, `begin`, `end`,
    `duration`), and optionally assigns grouped & stratified `train`/`val`/`test` splits.

    Args:
        cfg: Optional Hydra `DictConfig` or path to a YAML config file.
        annotations_csv: Path to `Annotations_VocalUnits.csv`.
        wav_root: Root directory containing `VocalSequences/<Species>/*.wav`.
        out_denoised: Output directory for denoised clips and `index.csv`.
        out_raw: Optional output directory for matching un-denoised clips (when `save_raw=True`).
        save_raw: Whether to also save un-denoised extracted clips to `out_raw`. Defaults to False.
        delimiter: CSV delimiter for `annotations_csv`. Defaults to `";"`.
        call_pad: Padding (seconds) added before/after each call in the saved clip. Defaults to 0.2.
        context_sec: Extra context (seconds) loaded around each call to estimate the noise profile.
            Defaults to 2.0.
        max_dur: Maximum saved clip duration in seconds. Defaults to 3.0.
        target_sr: Output sample rate in Hz. Defaults to 22050.
        peak_norm: Target peak amplitude (`<= 0` disables peak normalization). Defaults to 0.9.
        prop_decrease: Spectral gating noise-reduction strength in `[0, 1]`. Defaults to 0.75.
        stationary: Spectral gating `stationary` flag. Defaults to False.
        n_fft: Spectral gating FFT window size. Defaults to 1024.
        freq_mask_smooth_hz: Spectral gating frequency smoothing in Hz. Defaults to 500.
        time_mask_smooth_ms: Spectral gating temporal smoothing in ms. Defaults to 50.
        create_splits: If `True`, automatically assign grouped & stratified `train`/`val`/`test`
            splits into `out_denoised/index.csv` via `dataset.split.split_index_csv`.
            Defaults to True.
        train_ratio: Train split fraction (used when `create_splits=True`). Defaults to 0.70.
        val_ratio: Validation split fraction (used when `create_splits=True`). Defaults to 0.15.
        test_ratio: Test split fraction (used when `create_splits=True`). Defaults to 0.15.
        group_col: Column to group splits by (e.g. `"raw_file"` to keep all sequences from the
            same 30-min recording in one split, or `"source_file"` for sequence-level grouping).
            Defaults to `"raw_file"`.
        seed: Random seed for reproducible splitting. Defaults to 42.

    Returns:
        Path: Path to the generated `out_denoised/index.csv`.
    """
    cfg_dict, _ = load_config_section(cfg, section="extract_denoise")

    csv_path = Path(
        pick_config(
            annotations_csv,
            cfg_dict,
            "annotations_csv",
            "data/DataTaiNationalPark/Annotations_VocalUnits.csv",
        )
    )
    wav_dir = Path(pick_config(wav_root, cfg_dict, "wav_root", "data/DataTaiNationalPark/VocalSequences"))
    denoised_dir = Path(pick_config(out_denoised, cfg_dict, "out_denoised", "data/clips_denoised_075"))
    raw_dir = Path(pick_config(out_raw, cfg_dict, "out_raw", "data/clips_raw"))
    do_save_raw = bool(pick_config(save_raw, cfg_dict, "save_raw", False))
    csv_delim = str(pick_config(delimiter, cfg_dict, "delimiter", ";"))

    pad_s = float(pick_config(call_pad, cfg_dict, "call_pad", 0.2))
    ctx_s = float(pick_config(context_sec, cfg_dict, "context_sec", 2.0))
    max_clip_s = float(pick_config(max_dur, cfg_dict, "max_dur", 3.0))
    sr = int(pick_config(target_sr, cfg_dict, "target_sr", 22050))
    peak = float(pick_config(peak_norm, cfg_dict, "peak_norm", 0.9))

    prop_dec = float(pick_config(prop_decrease, cfg_dict, "prop_decrease", 0.75))
    is_stationary = bool(pick_config(stationary, cfg_dict, "stationary", False))
    fft_size = int(pick_config(n_fft, cfg_dict, "n_fft", 1024))
    freq_smooth = int(pick_config(freq_mask_smooth_hz, cfg_dict, "freq_mask_smooth_hz", 500))
    time_smooth = int(pick_config(time_mask_smooth_ms, cfg_dict, "time_mask_smooth_ms", 50))

    do_split = bool(pick_config(create_splits, cfg_dict, "create_splits", True))
    tr_ratio = float(pick_config(train_ratio, cfg_dict, "train_ratio", 0.70))
    va_ratio = float(pick_config(val_ratio, cfg_dict, "val_ratio", 0.15))
    te_ratio = float(pick_config(test_ratio, cfg_dict, "test_ratio", 0.15))
    split_group_col = pick_config(group_col, cfg_dict, "group_col", "raw_file")
    split_seed = int(pick_config(seed, cfg_dict, "seed", 42))

    if not csv_path.exists():
        raise FileNotFoundError(f"Annotations CSV not found: {csv_path}")
    if not wav_dir.exists():
        raise FileNotFoundError(f"VocalSequences directory not found: {wav_dir}")

    print(f"Scanning annotations in {csv_path} ...")
    wav_index = {f.name: f for f in wav_dir.rglob("*.wav")}

    # Read CSV file and create a dictionary file -> list of calls in file
    # Note: Annotate_VocalUnits contains multiple row per file, here we merge them in a singel filename -> list
    by_file: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f, delimiter=csv_delim):
            sp = (row.get("Species") or "").strip()
            ct = (row.get("CallTypes") or "").strip()
            fname = (row.get("SequenceFile") or "").strip()
            if sp not in CLASSES or ct not in CALL_TYPES or fname not in wav_index:
                continue
            by_file[fname].append(
                {
                    "species": sp,
                    "call_type": ct,
                    "source_file": fname,
                    "raw_file": (row.get("RawFile") or "").strip(),
                    "date": (row.get("date") or "").strip(),
                    "time": (row.get("time") or "").strip(),
                    "zone": (row.get("Zones") or row.get("Zone") or "").strip(),
                    "begin": float(row["begin_time_s"]),
                    "end": float(row["end_time_s"]),
                }
            )

    total_segments = sum(len(v) for v in by_file.values()) # number of segmens, should be the same as CSV rows ideally
    print(f"  Sequence files : {len(by_file)}")
    print(f"  Total segments : {total_segments}")
    if total_segments == 0:
        raise RuntimeError(f"No matching annotated calls found in {csv_path} / {wav_dir}")

    denoised_dir.mkdir(parents=True, exist_ok=True)
    if do_save_raw:
        raw_dir.mkdir(parents=True, exist_ok=True)

    index_rows: List[Dict[str, Any]] = [] # list dictionary for each call, that will be compiled to CSV at the end
    skipped = 0

    for fname in tqdm(sorted(by_file.keys()), desc="Extracting & denoising"):
        annots = by_file[fname] # annotation list for file
        src_path = wav_index[fname]
        try:
            # get file duration, SR and frames. 
            file_sr, file_frames = get_audio_info(src_path)
            file_dur = file_frames / float(file_sr)
        except Exception as exc:
            print(f"  Skipped {fname}: {exc}")
            skipped += len(annots)
            continue

        for idx, ann in enumerate(annots):
            sp = ann["species"]
            begin = ann["begin"]
            end = ann["end"]

            # Find where call starts and end
            ctx_start = max(0.0, begin - ctx_s)
            ctx_end = min(file_dur, end + ctx_s)
            ctx_dur = ctx_end - ctx_start
            if ctx_dur <= 0.0:
                skipped += 1
                continue
            
            # Find clip stat and end with padding seconds.
            clip_start = max(0.0, begin - pad_s)
            clip_end = min(file_dur, end + pad_s)
            clip_dur = min(clip_end - clip_start, max_clip_s)
            if clip_dur <= 0.0:
                skipped += 1
                continue

            stem = Path(fname).stem # final path component without suffix
            out_name = f"{stem}_{idx:04d}.wav"
            rel_path = Path(sp) / out_name # separate by species the paths in the folder

            dst_den = denoised_dir / rel_path
            dst_raw: Optional[Path] = (raw_dir / rel_path) if do_save_raw else None

            try:
                ctx_mono, _ = load_audio(
                    src_path,
                    target_sr=sr,
                    target_channels=1,
                    ndim=1,
                    frame_offset=int(ctx_start * file_sr),
                    num_frames=max(1, int(ctx_dur * file_sr)),
                )
                ctx_np = ctx_mono.numpy()

                call_s = max(0, int((begin - ctx_start) * sr))
                call_e = min(len(ctx_np), int((end - ctx_start) * sr))

                denoised_np = estimate_noise_and_denoise(
                    ctx_np,
                    sr,
                    call_s,
                    call_e,
                    prop_decrease=prop_dec,
                    stationary=is_stationary,
                    n_fft=fft_size,
                    freq_mask_smooth_hz=freq_smooth,
                    time_mask_smooth_ms=time_smooth,
                )

                # Trim start and end in idx from SR + seconds 
                trim_s = max(0, int((clip_start - ctx_start) * sr))
                trim_e = min(len(denoised_np), trim_s + int(clip_dur * sr))
                if trim_e <= trim_s:
                    skipped += 1
                    continue

                clip_den = torch.from_numpy(denoised_np[trim_s:trim_e]).unsqueeze(0)
                # Normalize peak: clip / max_amplitude * target_amplitude
                if peak > 0.0:
                    max_amp = float(clip_den.abs().max())
                    if max_amp > 0.0:
                        clip_den = clip_den / max_amp * peak
                save_audio(dst_den, clip_den, sr)

                raw_rel_str = ""
                if dst_raw is not None:
                    clip_raw = torch.from_numpy(ctx_np[trim_s:trim_e]).unsqueeze(0)
                    if peak > 0.0:
                        max_amp_raw = float(clip_raw.abs().max())
                        if max_amp_raw > 0.0:
                            clip_raw = clip_raw / max_amp_raw * peak
                    save_audio(dst_raw, clip_raw, sr)
                    raw_rel_str = rel_path.as_posix()

                saved_dur = (trim_e - trim_s) / float(sr)
                index_rows.append(
                    {
                        "path": rel_path.as_posix(),
                        "path_raw": raw_rel_str,
                        "species": sp,
                        "call_type": ann["call_type"],
                        "source_file": ann["source_file"],
                        "raw_file": ann["raw_file"],
                        "date": ann["date"],
                        "time": ann["time"],
                        "zone": ann["zone"],
                        "begin": f"{begin:.6f}",
                        "end": f"{end:.6f}",
                        "duration": f"{saved_dur:.4f}",
                    }
                )
            except Exception as exc:
                print(f"  Skipped {fname}[{idx}]: {exc}")
                skipped += 1

    if not index_rows:
        raise RuntimeError("No clips were successfully extracted.")

    index_path = denoised_dir / "index.csv"
    fieldnames = list(index_rows[0].keys())
    with open(index_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=csv_delim)
        writer.writeheader()
        writer.writerows(index_rows)

    print(f"\nExtraction & denoising complete -> {denoised_dir}")
    print(f"  Saved   : {len(index_rows)}")
    print(f"  Skipped : {skipped}")
    print(f"  Index   : {index_path}")

    if do_split:
        print(f"\nAssigning grouped & stratified splits (group_col={split_group_col!r}) ...")
        split_index_csv(
            clips_dir=denoised_dir,
            index_csv=index_path,
            train_ratio=tr_ratio,
            val_ratio=va_ratio,
            test_ratio=te_ratio,
            seed=split_seed,
            group_by_source=True,
            group_col=split_group_col,
            check_files_exist=True,
            overwrite=True,
            csv_delimiter=csv_delim,
        )

    return index_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract and denoise individual primate call clips from VocalSequences"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config file (e.g., configs/dataset/extract_denoise.yaml)",
    )
    parser.add_argument("--annotations_csv", type=str, default=None, help="Path to Annotations_VocalUnits.csv")
    parser.add_argument("--wav_root", type=str, default=None, help="Directory with VocalSequences/<Species>/*.wav")
    parser.add_argument("--out_denoised", type=str, default=None, help="Output folder for denoised clips & index.csv")
    parser.add_argument("--out_raw", type=str, default=None, help="Output folder for raw extracted clips")
    parser.add_argument("--save_raw", action="store_true", help="Also save un-denoised extracted clips")
    parser.add_argument("--no_save_raw", action="store_true", help="Do not save un-denoised extracted clips")
    parser.add_argument("--prop_decrease", type=float, default=None, help="Spectral gating noise reduction (0..1)")
    parser.add_argument("--call_pad", type=float, default=None, help="Padding around call in seconds")
    parser.add_argument("--context_sec", type=float, default=None, help="Extra context for noise profile in seconds")
    parser.add_argument("--max_dur", type=float, default=None, help="Max saved clip duration in seconds")
    parser.add_argument("--target_sr", type=int, default=None, help="Target sample rate in Hz")
    parser.add_argument("--peak_norm", type=float, default=None, help="Target peak amplitude (<=0 disables)")
    parser.add_argument("--create_splits", action="store_true", help="Generate train/val/test splits in index.csv")
    parser.add_argument("--no_splits", action="store_true", help="Skip generating train/val/test splits")
    parser.add_argument(
        "--group_col",
        type=str,
        default=None,
        help="Column to group splits by (default: raw_file)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for splitting")
    return parser


@hydra.main(version_base=None, config_path="../../configs/dataset", config_name="extract_denoise")
def _hydra_main(cfg: DictConfig) -> None:
    extract_and_denoise_dataset(cfg=cfg)


def _uses_argparse_cli(argv: List[str]) -> bool:
    return any(arg.split("=", 1)[0] in _CLI_FLAGS for arg in argv)


if __name__ == "__main__":
    if _uses_argparse_cli(sys.argv[1:]):
        args = _build_arg_parser().parse_args()
        save_raw_val: Optional[bool] = None
        if args.save_raw:
            save_raw_val = True
        elif args.no_save_raw:
            save_raw_val = False

        create_splits_val: Optional[bool] = None
        if args.create_splits:
            create_splits_val = True
        elif args.no_splits:
            create_splits_val = False

        extract_and_denoise_dataset(
            cfg=args.config,
            annotations_csv=args.annotations_csv,
            wav_root=args.wav_root,
            out_denoised=args.out_denoised,
            out_raw=args.out_raw,
            save_raw=save_raw_val,
            prop_decrease=args.prop_decrease,
            call_pad=args.call_pad,
            context_sec=args.context_sec,
            max_dur=args.max_dur,
            target_sr=args.target_sr,
            peak_norm=args.peak_norm,
            create_splits=create_splits_val,
            group_col=args.group_col,
            seed=args.seed,
        )
    else:
        _hydra_main()
