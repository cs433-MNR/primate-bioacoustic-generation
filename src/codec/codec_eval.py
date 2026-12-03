"""Round-trip evaluation and benchmarking suite for neural audio codecs.

Compares original primate clips against codec-reconstructed clips (`wav -> encode -> decode`)
using the shared AVEX classification evaluators in `eval.classification` (`species`,
`calltype`, or `both` for singular + joint `(species, calltype)` reporting) and
Scale-Invariant SDR (SI-SDR).

Example CLI usage:
    uv run python src/codec/codec_eval.py --codecs encodec dac oobleck \\
        --clips_dir data/clips_denoised_075 --max_per_class 20 --task both
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from codec import SUPPORTED_CODECS, AudioCodec, decode_latent, load_codec, roundtrip_audio
from dataset.split import EXCLUDED_SPLIT, SPLIT_TO_ID, VALID_SPLITS, resolve_row_path
from eval.classification import (
    classify_avex,
    evaluate_joint_paired_classification,
    evaluate_paired_classification,
    load_avex_classifier,
    load_avex_classifier_dict,
    paired_avex,
    print_per_class_report,
)
from utils.audio import load_audio, save_audio
from utils.labels import get_label_names, id_to_label, is_valid_label, label_to_id, normalize_task
from utils.types import AudioTuple, PathLike, TaskArg
from utils.utils import resolve_device

EvalClip = Union[Tuple[Path, int], Tuple[Path, Tuple[int, int]]]


def compute_si_sdr(ref: np.ndarray, est: np.ndarray, eps: float = 1e-8) -> float:
    """Compute Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) in dB.

    Args:
        ref (np.ndarray): Reference 1D waveform (or squeezable single-channel array).
        est (np.ndarray): Reconstructed waveform with the same number of samples as `ref`.
        eps (float, optional): Numerical stability floor. Defaults to 1e-8.

    Returns:
        float: SI-SDR score in decibels (higher is better).
    """
    ref_1d = np.asarray(ref, dtype=np.float64).reshape(-1) # flattening (T,)
    est_1d = np.asarray(est, dtype=np.float64).reshape(-1)
    if ref_1d.shape != est_1d.shape:
        raise ValueError(f"SI-SDR requires matching lengths, got {ref_1d.shape} vs {est_1d.shape}.")
    ref_1d = ref_1d - np.mean(ref_1d) # o
    est_1d = est_1d - np.mean(est_1d) # s
    alpha = float(np.dot(est_1d, ref_1d) / (np.dot(ref_1d, ref_1d) + eps)) # a = os / ss
    target = alpha * ref_1d  # as, scaled target
    noise = est_1d - target # o - as, residual error
    return float(10.0 * np.log10((np.dot(target, target) + eps) / (np.dot(noise, noise) + eps))) # 10 * log10(||as||^2 / ||o - as||^2)


def load_eval_clips(
    clips_dir: PathLike,
    task: TaskArg = "species",
    max_per_class: int = 20,
    seed: int = 42,
    split: Optional[str] = None,
    csv_delimiter: str = ";",
    show_progress: bool = False,
    include_excluded: bool = False,
) -> List[EvalClip]:
    """Sample a balanced set of `(wav_path, label)` pairs from `clips_dir/index.csv`.

    When `task` is `"species"` or `"calltype"`, returns `(wav_path, class_idx)` balanced per
    class. When `task` is `"both"` (or `("species", "calltype")`), returns
    `(wav_path, (species_idx, calltype_idx))` balanced per `(species, calltype)` pair.

    Args:
        clips_dir (PathLike): Clip folder containing `index.csv` and species sub-folders.
        task (str | Sequence[str], optional): `"species"`, `"calltype"`, `"both"`, or
            `("species", "calltype")`. Defaults to `"species"`.
        max_per_class (int, optional): Maximum clips per class or `(species, calltype)` pair
            (`<= 0` uses all clips). Defaults to 20.
        seed (int, optional): Random seed for reproducible sampling. Defaults to 42.
        split (str | None, optional): Optional split filter (`"train"`, `"val"`, or `"test"`).
            Requires a `split` column in `index.csv`. Defaults to `None` (all clips).
        csv_delimiter (str, optional): Delimiter used in `index.csv`. Defaults to ";".
        show_progress (bool, optional): Show a tqdm progress bar while scanning `index.csv`.
            Defaults to `False`.
        include_excluded (bool, optional): If `True`, include rows marked `split="excluded"`.
            Defaults to `False`.

    Returns:
        list[tuple[Path, int] | tuple[Path, tuple[int, int]]]: Selected `(wav_path, label)` items.
    """
    if split is not None and split not in VALID_SPLITS:
        raise ValueError(f"Invalid split {split!r}. Expected one of {VALID_SPLITS} or None.")

    resolved_task = normalize_task(task)
    clips_root = Path(clips_dir)

    if resolved_task == "both":
        by_group: Dict[Any, List[Path]] = defaultdict(list)
    else:
        label_names = get_label_names(resolved_task)
        col = "species" if resolved_task == "species" else "calltype"
        by_group = {i: [] for i in range(len(label_names))}

    with open(clips_root / "index.csv", newline="") as f:
        reader = csv.DictReader(f, delimiter=csv_delimiter)
        if split is not None and (reader.fieldnames is None or "split" not in reader.fieldnames):
            raise KeyError(
                f"{clips_root / 'index.csv'} has no 'split' column. "
                f"Run `python src/dataset/split.py --clips_dir {clips_root}` first."
            )
        row_iter = tqdm(
            reader,
            desc="Indexing eval clips",
            unit="row",
            leave=False,
            disable=not show_progress,
        )
        for row in row_iter:
            row_split = (row.get("split") or "").strip().lower()
            if not include_excluded and row_split == EXCLUDED_SPLIT:
                continue
            if split is not None and row_split != split:
                continue
            raw_path = resolve_row_path(row)
            if raw_path is None:
                continue
            p = Path(raw_path)
            if not p.is_absolute() and not p.exists():
                p = clips_root / p
            if not p.exists():
                continue

            if resolved_task == "both":
                sp_lbl = (row.get("species") or "").strip()
                ct_lbl = (row.get("calltype") or "").strip()
                if not is_valid_label((sp_lbl, ct_lbl), "both"):
                    continue
                by_group[label_to_id((sp_lbl, ct_lbl), "both")].append(p)
            else:
                lbl = (row.get(col) or "").strip()
                if not is_valid_label(lbl, resolved_task):
                    continue
                by_group[label_to_id(lbl, resolved_task)].append(p)

    rng = np.random.default_rng(seed)
    items: List[EvalClip] = []
    for grp_key in sorted(by_group.keys()):
        paths = by_group[grp_key]
        if max_per_class > 0 and len(paths) > max_per_class:
            chosen = rng.choice(len(paths), size=max_per_class, replace=False)
            paths = [paths[int(i)] for i in sorted(chosen)]
        items.extend((p, grp_key) for p in paths)
    return items


def evaluate_codec(
    codec: AudioCodec,
    clips: Sequence[EvalClip],
    classifier: Any,
    task: TaskArg = "species",
    save_dir: Optional[PathLike] = None,
    max_save_per_class: int = 3,
    raw_clips: Optional[Sequence[AudioTuple]] = None,
    ref_preds: Optional[Any] = None,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Evaluate a codec's round-trip fidelity with AVEX classification and SI-SDR.

    Encodes and decodes every clip through `codec`, delegates AVEX classification metrics
    to `eval.classification.evaluate_paired_classification` (single task) or
    `eval.classification.evaluate_joint_paired_classification` (`task="both"`), and computes
    mean SI-SDR.

    Args:
        codec (AudioCodec): Loaded codec to test.
        clips (Sequence): `(wav_path, label_idx)` for single tasks, or
            `(wav_path, (species_idx, calltype_idx))` when `task="both"`.
        classifier: Fitted `LinearClassifier` for single tasks, or a dict
            `{"species": clf_sp, "calltype": clf_ct}` (or `None`) when `task="both"`.
        task (str | Sequence[str], optional): `"species"`, `"calltype"`, `"both"`, or
            `("species", "calltype")`. Defaults to `"species"`.
        save_dir (PathLike | None, optional): If given, saves up to `max_save_per_class`
            reconstructed `.wav` clips per class/pair into `save_dir / codec.name`.
        max_save_per_class (int, optional): Maximum reconstructed clips saved per class/pair
            when `save_dir` is set (`<= 0` saves all clips). Defaults to 3.
        raw_clips (Sequence[AudioTuple] | None, optional): Optional preloaded reference
            `(wav, sr)` tuples aligned 1-to-1 with `clips` to skip re-reading disk audio.
        ref_preds (Any | None, optional): Optional cached reference AVEX predictions
            (`classify_avex` tuple for single task or `paired_avex` dict for `"both"`)
            to avoid re-running AVEX on `raw_clips` across multiple codecs.
        show_progress (bool, optional): Display tqdm progress bars and stage updates.
            Defaults to `True`.

    Returns:
        dict: Evaluation summary. For single tasks, contains flat keys (`raw_acc`, `recon_acc`,
            `acc_drop`, `agreement`, `mean_prob_drop`, `mean_si_sdr`, `raw_macro_f1`,
            `recon_macro_f1`, `per_class`). For `task="both"`, contains `mean_si_sdr`, `n_clips`,
            and separate `"species"`, `"calltype"`, and `"joint"` metric dictionaries.
    """
    if not clips:
        raise ValueError("clips must not be empty.")
    if raw_clips is not None and len(raw_clips) != len(clips):
        raise ValueError(f"Length of raw_clips ({len(raw_clips)}) must match `clips` ({len(clips)}).")

    resolved_task = normalize_task(task)

    save_root = Path(save_dir) / codec.name if save_dir is not None else None
    if save_root is not None:
        save_root.mkdir(parents=True, exist_ok=True)

    y_single: List[int] = []
    y_sp: List[int] = []
    y_ct: List[int] = []
    loaded_raw: List[AudioTuple] = []
    recon_clips: List[AudioTuple] = []
    si_sdrs: List[float] = []
    saved_per_group: Dict[Any, int] = defaultdict(int)

    clip_bar = tqdm(
        enumerate(clips),
        total=len(clips),
        desc=f"[{codec.name}] Round-trip",
        unit="clip",
        disable=not show_progress,
    )
    for idx, (wav_path, lbl) in clip_bar:
        raw_clip = (
            raw_clips[idx]
            if raw_clips is not None
            else load_audio(wav_path, target_channels=1, ndim=2)
        )
        recon_clip = roundtrip_audio(codec, raw_clip)

        if resolved_task == "both":
            if not (isinstance(lbl, tuple) and len(lbl) == 2):
                raise ValueError("For task='both', each clip must provide a (species_idx, calltype_idx) label.")
            sp_idx, ct_idx = int(lbl[0]), int(lbl[1])
            y_sp.append(sp_idx)
            y_ct.append(ct_idx)
            sp_name, ct_name = id_to_label((sp_idx, ct_idx), "both")  # type: ignore[misc]
            save_prefix = f"{sp_name}_{ct_name}"
            group_key: Any = (sp_idx, ct_idx)
        else:
            cls_idx = int(lbl)  # type: ignore[arg-type]
            y_single.append(cls_idx)
            save_prefix = str(id_to_label(cls_idx, resolved_task))
            group_key = cls_idx

        if save_root is not None and (
            max_save_per_class <= 0 or saved_per_group[group_key] < max_save_per_class
        ):
            save_audio(save_root / f"{save_prefix}_{wav_path.name}", recon_clip)
            saved_per_group[group_key] += 1

        si_sdrs.append(
            compute_si_sdr(raw_clip[0].squeeze(0).numpy(), recon_clip[0].squeeze(0).numpy())
        )
        loaded_raw.append(raw_clip)
        recon_clips.append(recon_clip)
        if show_progress:
            clip_bar.set_postfix(si_sdr=f"{float(np.mean(si_sdrs)):.2f}dB", refresh=False)

    if show_progress:
        tqdm.write(
            f"  [{codec.name}] Running AVEX classification ({resolved_task}) on {len(recon_clips)} clips..."
        )

    if resolved_task == "both":
        clf_metrics = evaluate_joint_paired_classification(
            ref_audio=None if ref_preds is not None else loaded_raw,
            est_audio=recon_clips,
            species_labels=y_sp,
            calltype_labels=y_ct,
            classifiers=classifier,
            ref_preds=ref_preds,
        )
    else:
        clf_metrics = evaluate_paired_classification(
            ref_audio=None if ref_preds is not None else loaded_raw,
            est_audio=recon_clips,
            labels=y_single,
            task=resolved_task,
            classifier=classifier,
            ref_preds=ref_preds,
        )

    return {
        "codec": codec.name,
        "task": resolved_task,
        "sample_rate": codec.sample_rate,
        "d_lat": codec.d_lat,
        "frame_rate_hz": round(codec.frame_rate, 2),
        "mean_si_sdr": float(np.mean(si_sdrs)),
        **clf_metrics,
    }


def _print_metric_line(label: str, m: Dict[str, Any]) -> None:
    print(
        f"  [{label:<8s}] "
        f"raw_acc={m['raw_acc']:.3f} -> recon_acc={m['recon_acc']:.3f} "
        f"(drop={m['acc_drop']:+.3f}) | agree={m['agreement']:.3f} | "
        f"macro_f1={m['recon_macro_f1']:.3f}"
    )


def _print_codec_result(name: str, res: Dict[str, Any], resolved_task: str) -> None:
    if resolved_task == "both":
        print(
            f"  {name:8s} | sr={res['sample_rate']} Hz | d_lat={res['d_lat']:4d} | "
            f"rate={res['frame_rate_hz']:5.1f} Hz | SI-SDR={res['mean_si_sdr']:.2f} dB"
        )
        for section in ("species", "calltype", "joint"):
            _print_metric_line(section, res[section])
            print_per_class_report(res[section]["per_class"])
    else:
        print(
            f"  {name:8s} | sr={res['sample_rate']} Hz | d_lat={res['d_lat']:4d} | "
            f"rate={res['frame_rate_hz']:5.1f} Hz | "
            f"raw_acc={res['raw_acc']:.3f} -> recon_acc={res['recon_acc']:.3f} "
            f"(drop={res['acc_drop']:+.3f}) | agree={res['agreement']:.3f} | "
            f"macro_f1={res['recon_macro_f1']:.3f} | SI-SDR={res['mean_si_sdr']:.2f} dB"
        )
        print_per_class_report(res["per_class"])


def _print_comparison_summary(results: Sequence[Dict[str, Any]], resolved_task: str) -> None:
    if len(results) <= 1:
        return
    print("\n=== Codec Comparison Summary ===")
    if resolved_task == "both":
        for section in ("species", "calltype", "joint"):
            print(f"\n--- {section} ---")
            print(
                f"{'Codec':<10} {'ReconAcc':>9} {'AccDrop':>9} "
                f"{'Agree':>8} {'MacroF1':>9} {'SI-SDR(dB)':>11}"
            )
            for r in results:
                m = r[section]
                print(
                    f"{r['codec']:<10} {m['recon_acc']:>9.3f} {m['acc_drop']:>+9.3f} "
                    f"{m['agreement']:>8.3f} {m['recon_macro_f1']:>9.3f} {r['mean_si_sdr']:>11.2f}"
                )
    else:
        print(f"{'Codec':<10} {'ReconAcc':>9} {'AccDrop':>9} {'Agree':>8} {'MacroF1':>9} {'SI-SDR(dB)':>11}")
        for r in results:
            print(
                f"{r['codec']:<10} {r['recon_acc']:>9.3f} {r['acc_drop']:>+9.3f} "
                f"{r['agreement']:>8.3f} {r['recon_macro_f1']:>9.3f} {r['mean_si_sdr']:>11.2f}"
            )


def _select_cached_indices(
    data: Dict[str, Any],
    *,
    resolved_task: str,
    split: Optional[str],
    max_per_class: int,
    seed: int,
) -> List[int]:
    """Select deterministic cache row indices filtered by `split` and balanced by `max_per_class`."""
    species = data["species"].tolist()
    calltypes = data["calltypes"].tolist()
    splits = data["splits"].tolist() if "splits" in data and data["splits"] is not None else None
    n = len(species)

    if split is not None:
        if split not in SPLIT_TO_ID:
            raise ValueError(f"Invalid split {split!r}. Expected one of {VALID_SPLITS} or None.")
        if splits is None:
            raise KeyError("Latent cache has no 'splits' tensor; cannot filter by split.")
        target_split_id = SPLIT_TO_ID[split]
        cand_indices = [i for i in range(n) if splits[i] == target_split_id]
    else:
        cand_indices = list(range(n))

    by_group: Dict[Any, List[int]] = defaultdict(list)
    for i in cand_indices:
        if resolved_task == "both":
            key: Any = (int(species[i]), int(calltypes[i]))
        elif resolved_task == "species":
            key = int(species[i])
        else:
            key = int(calltypes[i])
        by_group[key].append(i)

    rng = np.random.default_rng(seed)
    selected: List[int] = []
    for grp_key in sorted(by_group.keys()):
        idxs = by_group[grp_key]
        if max_per_class > 0 and len(idxs) > max_per_class:
            chosen = rng.choice(len(idxs), size=max_per_class, replace=False)
            idxs = [idxs[int(k)] for k in sorted(chosen)]
        selected.extend(idxs)
    return selected


def evaluate_cached_latents(
    cache_path: PathLike,
    *,
    clips_dir: Optional[PathLike] = None,
    codec: Optional[AudioCodec] = None,
    classifier: Optional[Any] = None,
    task: TaskArg = "both",
    split: Optional[str] = "val",
    max_per_class: int = 0,
    seed: int = 42,
    device: str = "auto",
    save_dir: Optional[PathLike] = None,
    max_save_per_class: int = 3,
    raw_clips: Optional[Sequence[AudioTuple]] = None,
    ref_preds: Optional[Any] = None,
    show_progress: bool = True,
    codec_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate a precomputed `.pt` latent cache by decoding valid frames (skips re-encoding).

    Pairs each decoded latent against its original `.wav` clip (trimmed to the cache's
    `max_sec` window) for SI-SDR and paired AVEX classification (`species`, `calltype`,
    or `both`). Requires a cache created by `dataset.encode` containing `"paths"` metadata.

    Args:
        cache_path: Path to a `.pt` latent cache created by `dataset.encode`.
        clips_dir: Root directory containing the original `.wav` clips (defaults to `clips_dir`
            stored in the cache).
        codec: Optional preloaded `AudioCodec` (loaded automatically from cache metadata if `None`).
        classifier: Optional preloaded AVEX classifier or `{"species", "calltype"}` dict.
        task: `"species"`, `"calltype"`, `"both"`, or `("species", "calltype")`. Defaults to `"both"`.
        split: Optional split filter (`"train"`, `"val"`, `"test"`, or `None` for all). Defaults to `"val"`.
        max_per_class: Max clips sampled per class/pair (`<= 0` uses all). Defaults to `0`.
        seed: Random seed for reproducible subsampling. Defaults to `42`.
        device: Torch device (`"auto"`, `"cuda"`, `"mps"`, `"cpu"`). Defaults to `"auto"`.
        save_dir: Optional directory to export decoded `.wav` samples under `save_dir / codec.name`.
        max_save_per_class: Max reconstructed clips saved per class/pair when `save_dir` is set.
        raw_clips: Optional preloaded reference `(wav, sr)` tuples aligned with the selected indices.
        ref_preds: Optional cached reference AVEX predictions to skip re-running AVEX on raw audio.
        show_progress: Display tqdm progress bars and stage updates. Defaults to `True`.
        codec_kwargs: Optional extra kwargs passed to `load_codec` when `codec` is `None`.

    Returns:
        dict: Evaluation summary matching `evaluate_codec`, plus `"source": "cached_pt"`,
            `"cache_path"`, and `"max_sec"`.
    """
    cache_file = Path(cache_path)
    data = torch.load(cache_file, map_location="cpu", weights_only=True)
    if "paths" not in data:
        raise KeyError(
            f"Latent cache {cache_file} has no 'paths' metadata. "
            "Re-run `src/dataset/encode.py` to generate a traceable cache with clip paths."
        )

    resolved_task = normalize_task(task)
    dev = resolve_device(device)
    codec_name = str(data["codec"])
    merged_codec_kwargs = dict(data.get("codec_kwargs", {}))
    if codec_kwargs:
        merged_codec_kwargs.update(codec_kwargs)
    if codec is None:
        codec = load_codec(codec_name, device=dev, **merged_codec_kwargs)
    if classifier is None:
        classifier = (
            load_avex_classifier_dict(device=dev)
            if resolved_task == "both"
            else load_avex_classifier(resolved_task, device=dev)
        )

    clips_root = Path(clips_dir) if clips_dir is not None else Path(data.get("clips_dir", "data/clips_mixit"))
    max_sec = float(
        data.get("max_sec", data["max_frames"] * int(data["codec_stride"]) / float(data["codec_sr"]))
    )

    indices = _select_cached_indices(
        data,
        resolved_task=resolved_task,
        split=split,
        max_per_class=max_per_class,
        seed=seed,
    )
    if not indices:
        raise ValueError(f"No clips matched split={split!r} in {cache_file}.")
    if raw_clips is not None and len(raw_clips) != len(indices):
        raise ValueError(
            f"Length of raw_clips ({len(raw_clips)}) must match selected cached clips ({len(indices)})."
        )

    latents = data["latents"]
    masks = data["masks"]
    species = data["species"]
    calltypes = data["calltypes"]
    paths = data["paths"]

    save_root = Path(save_dir) / codec.name if save_dir is not None else None
    if save_root is not None:
        save_root.mkdir(parents=True, exist_ok=True)

    y_single: List[int] = []
    y_sp: List[int] = []
    y_ct: List[int] = []
    loaded_raw: List[AudioTuple] = []
    recon_clips: List[AudioTuple] = []
    si_sdrs: List[float] = []
    saved_per_group: Dict[Any, int] = defaultdict(int)

    clip_bar = tqdm(
        enumerate(indices),
        total=len(indices),
        desc=f"[{codec.name}] Decode .pt",
        unit="clip",
        disable=not show_progress,
    )
    for pos, idx in clip_bar:
        rel_p = Path(paths[idx])
        wav_path = rel_p if rel_p.is_absolute() else clips_root / rel_p

        if raw_clips is not None:
            raw_wav, raw_sr = raw_clips[pos]
        else:
            raw_wav, raw_sr = load_audio(wav_path, target_channels=1, ndim=2)
            max_raw_samp = int(round(max_sec * raw_sr))
            if raw_wav.shape[-1] > max_raw_samp:
                raw_wav = raw_wav[:, :max_raw_samp]

        orig_len = raw_wav.shape[-1]
        valid_mask = masks[idx]
        z_valid = latents[idx][valid_mask]  # (T_valid, D_lat) unnormalized
        recon_b, out_sr = decode_latent(codec, z_valid, target_sr=raw_sr, mono=True)
        recon_wav = recon_b.squeeze(0).cpu()
        if recon_wav.shape[-1] >= orig_len:
            recon_wav = recon_wav[:, :orig_len]
        else:
            recon_wav = F.pad(recon_wav, (0, orig_len - recon_wav.shape[-1]))
        recon_clip: AudioTuple = (recon_wav, out_sr)

        sp_idx = int(species[idx])
        ct_idx = int(calltypes[idx])
        if resolved_task == "both":
            y_sp.append(sp_idx)
            y_ct.append(ct_idx)
            sp_name, ct_name = id_to_label((sp_idx, ct_idx), "both")  # type: ignore[misc]
            save_prefix = f"{sp_name}_{ct_name}"
            group_key: Any = (sp_idx, ct_idx)
        else:
            cls_idx = sp_idx if resolved_task == "species" else ct_idx
            y_single.append(cls_idx)
            save_prefix = str(id_to_label(cls_idx, resolved_task))
            group_key = cls_idx

        if save_root is not None and (
            max_save_per_class <= 0 or saved_per_group[group_key] < max_save_per_class
        ):
            save_audio(save_root / f"{save_prefix}_{wav_path.name}", recon_clip)
            saved_per_group[group_key] += 1

        si_sdrs.append(
            compute_si_sdr(raw_wav.squeeze(0).numpy(), recon_wav.squeeze(0).numpy())
        )
        loaded_raw.append((raw_wav, raw_sr))
        recon_clips.append(recon_clip)
        if show_progress:
            clip_bar.set_postfix(si_sdr=f"{float(np.mean(si_sdrs)):.2f}dB", refresh=False)

    if show_progress:
        tqdm.write(
            f"  [{codec.name}] Running AVEX classification ({resolved_task}) on {len(recon_clips)} decoded clips..."
        )

    if resolved_task == "both":
        clf_metrics = evaluate_joint_paired_classification(
            ref_audio=None if ref_preds is not None else loaded_raw,
            est_audio=recon_clips,
            species_labels=y_sp,
            calltype_labels=y_ct,
            classifiers=classifier,
            ref_preds=ref_preds,
        )
    else:
        clf_metrics = evaluate_paired_classification(
            ref_audio=None if ref_preds is not None else loaded_raw,
            est_audio=recon_clips,
            labels=y_single,
            task=resolved_task,
            classifier=classifier,
            ref_preds=ref_preds,
        )

    return {
        "codec": codec.name,
        "task": resolved_task,
        "source": "cached_pt",
        "cache_path": str(cache_file),
        "max_sec": max_sec,
        "sample_rate": codec.sample_rate,
        "d_lat": codec.d_lat,
        "frame_rate_hz": round(codec.frame_rate, 2),
        "mean_si_sdr": float(np.mean(si_sdrs)),
        **clf_metrics,
    }


def benchmark_cached_latents(
    cache_paths: Sequence[PathLike],
    *,
    clips_dir: Optional[PathLike] = None,
    task: TaskArg = "both",
    split: Optional[str] = "val",
    max_per_class: int = 0,
    seed: int = 42,
    device: str = "auto",
    save_dir: Optional[PathLike] = None, # folder where to save the wavs examples
    save_json: Optional[PathLike] = None, # folder in which to save the json of the results
    max_save_per_class: int = 3,
    show_progress: bool = True,
) -> List[Dict[str, Any]]:
    """Benchmark multiple precomputed `.pt` latent caches without re-running codec encoders.

    Reuses preloaded reference `.wav` clips and AVEX reference predictions whenever caches
    share the same selected clip paths and `max_sec`.

    Args:
        cache_paths: Sequence of `.pt` latent cache paths created by `dataset.encode`.
        clips_dir: Optional root directory for original `.wav` clips (overrides cache metadata).
        task: `"species"`, `"calltype"`, `"both"`, or `("species", "calltype")`. Defaults to `"both"`.
        split: Optional split filter (`"train"`, `"val"`, `"test"`, or `None`). Defaults to `"val"`.
        max_per_class: Max clips per class/pair (`<= 0` uses all). Defaults to `0`.
        seed: Random seed for reproducible subsampling. Defaults to `42`.
        device: Torch device (`"auto"`, `"cuda"`, `"mps"`, `"cpu"`). Defaults to `"auto"`.
        save_dir: Optional folder to save decoded `.wav` examples.
        save_json: Optional folder where `benchmark_results.json` will be written.
        max_save_per_class: Max decoded clips saved per class/pair when `save_dir` is set.
        show_progress: Display tqdm progress bars and stage updates. Defaults to `True`.

    Returns:
        list[dict]: Per-codec evaluation result dictionaries matching `benchmark_codecs`.
    """
    resolved_task = normalize_task(task)
    dev = resolve_device(device)
    classifier: Any = (
        load_avex_classifier_dict(device=dev)
        if resolved_task == "both"
        else load_avex_classifier(resolved_task, device=dev)
    )

    ref_cache: Dict[Tuple[Tuple[str, ...], float], Tuple[List[AudioTuple], Any]] = {}
    results: List[Dict[str, Any]] = []
    total = len(cache_paths)

    for idx_c, cp in enumerate(cache_paths, start=1):
        cpath = Path(cp)
        print(f"\n[{idx_c}/{total}] Evaluating cached latents: {cpath} ...")
        try:
            meta = torch.load(cpath, map_location="cpu", weights_only=True)
            codec_name = str(meta["codec"])
            if "paths" not in meta:
                raise KeyError(f"{cpath} has no 'paths' metadata; re-run encode.py first.")
            clips_root = Path(clips_dir) if clips_dir is not None else Path(meta.get("clips_dir", "data/clips_mixit"))
            max_sec = float(
                meta.get("max_sec", meta["max_frames"] * int(meta["codec_stride"]) / float(meta["codec_sr"]))
            )
            indices = _select_cached_indices(
                meta,
                resolved_task=resolved_task,
                split=split,
                max_per_class=max_per_class,
                seed=seed,
            )
            sel_paths = tuple(str(meta["paths"][i]) for i in indices)
            ref_key = (sel_paths, round(max_sec, 4))

            if ref_key not in ref_cache:
                raw_clips: List[AudioTuple] = []
                for p_str in tqdm(
                    sel_paths,
                    desc="Loading reference clips",
                    unit="clip",
                    leave=False,
                    disable=not show_progress,
                ):
                    p = Path(p_str)
                    wav_p = p if p.is_absolute() else clips_root / p
                    wav, sr = load_audio(wav_p, target_channels=1, ndim=2)
                    max_samp = int(round(max_sec * sr))
                    if wav.shape[-1] > max_samp:
                        wav = wav[:, :max_samp]
                    raw_clips.append((wav, sr))
                if show_progress:
                    tqdm.write(f"Running reference AVEX classification ({resolved_task}) on {len(raw_clips)} clips...")
                ref_preds: Any = (
                    paired_avex(raw_clips, classifiers=classifier, device=dev)
                    if resolved_task == "both"
                    else classify_avex(raw_clips, task=resolved_task, classifier=classifier, device=dev)
                )
                ref_cache[ref_key] = (raw_clips, ref_preds)

            raw_clips, ref_preds = ref_cache[ref_key]
            cached_codec_kwargs = dict(meta.get("codec_kwargs", {}))
            del meta
            codec = load_codec(codec_name, device=dev, **cached_codec_kwargs)
        except Exception as exc:
            print(f"  [SKIPPED] Could not evaluate {cpath}: {exc}")
            continue

        res = evaluate_cached_latents(
            cpath,
            clips_dir=clips_dir,
            codec=codec,
            classifier=classifier,
            task=resolved_task,
            split=split,
            max_per_class=max_per_class,
            seed=seed,
            device=dev,
            save_dir=save_dir,
            max_save_per_class=max_save_per_class,
            raw_clips=raw_clips,
            ref_preds=ref_preds,
            show_progress=show_progress,
        )
        results.append(res)
        _print_codec_result(res["codec"], res, resolved_task)

    if save_json:
        json_dir = Path(save_json)
        json_dir.mkdir(parents=True, exist_ok=True)
        with open(json_dir / "benchmark_results.json", "w") as f:
            json.dump(results, f, indent=2)

    _print_comparison_summary(results, resolved_task)
    return results


def plot_codec_benchmark(
    results: Sequence[Dict[str, Any]],
    *,
    save_dir: Optional[PathLike] = None,
    show: bool = True,
) -> Tuple[Any, ...]:
    """Plot a multi-panel benchmark comparison from `benchmark_codecs` or `benchmark_cached_latents`.

    Generates an overview dashboard (round-trip accuracy vs raw AVEX ceiling, latent-bandwidth
    Pareto frontier, and accuracy drop) plus a per-class diagnostic view (per-pair Joint F1
    heatmap and per-species / per-calltype F1 bars when `task="both"`).

    Args:
        results: Non-empty sequence of per-codec result dicts from `benchmark_codecs` or
            `benchmark_cached_latents`.
        save_dir: Optional directory to save `codec_benchmark_overview.png` and
            `codec_benchmark_per_class.png`.
        show: Whether to call `plt.show()`. Defaults to `True`.

    Returns:
        tuple[matplotlib.figure.Figure, ...]: Created figure(s).
    """
    import matplotlib.pyplot as plt

    if not results:
        raise ValueError("`results` must not be empty.")

    out_root = Path(save_dir) if save_dir is not None else None
    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)

    is_both = "joint" in results[0]
    codecs = [r["codec"] for r in results]
    palette = ["#3182ce", "#2f855a", "#dd6b20", "#805ad5", "#e53e3e"]
    codec_colors = {c: palette[i % len(palette)] for i, c in enumerate(codecs)}

    # --- Figure 1: Overview Dashboard ---
    fig1, axes = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw={"width_ratios": [1.25, 1.05, 1.05]})
    sections = ("species", "calltype", "joint") if is_both else (results[0].get("task", "species"),)
    x = np.arange(len(sections))
    w = 0.72 / max(1, len(codecs))

    # Panel A: Recon Accuracy + Raw Ceiling
    for i, r in enumerate(results):
        vals = [r[s]["recon_acc"] if is_both else r["recon_acc"] for s in sections]
        offset = (i - (len(codecs) - 1) / 2.0) * w
        bars = axes[0].bar(x + offset, vals, width=w, label=r["codec"], color=codec_colors[r["codec"]], alpha=0.9)
        for b in bars:
            axes[0].text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 0.012,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    raw_accs = [results[0][s]["raw_acc"] if is_both else results[0]["raw_acc"] for s in sections]
    for xi, ra in zip(x, raw_accs):
        axes[0].hlines(
            ra,
            xi - 0.38,
            xi + 0.38,
            colors="#1a202c",
            linestyles="--",
            linewidth=1.6,
            label="Raw AVEX ceiling" if xi == 0 else None,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.title() for s in sections])
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("AVEX Classification Accuracy")
    axes[0].set_title("Round-Trip Accuracy vs Raw Ceiling")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Panel B: Pareto Frontier — Latent Bandwidth (floats/sec) vs Macro-F1
    for r in results:
        bw = float(r["d_lat"]) * float(r["frame_rate_hz"])
        target_sec = r["joint"] if is_both else r
        mf1 = float(target_sec["recon_macro_f1"])
        agree = float(target_sec["agreement"])
        axes[1].scatter(
            bw,
            mf1,
            s=max(120, agree * 420),
            color=codec_colors[r["codec"]],
            edgecolors="#1a202c",
            linewidth=1.2,
            alpha=0.88,
            zorder=3,
        )
        axes[1].annotate(
            f"{r['codec']}\n(d={r['d_lat']}, {r['frame_rate_hz']:.0f}Hz\nagree={agree:.2f}, SI-SDR={r['mean_si_sdr']:.1f}dB)",
            xy=(bw, mf1),
            xytext=(0, 14),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e0", alpha=0.9),
        )
    raw_mf1 = float(results[0]["joint"]["raw_macro_f1"] if is_both else results[0]["raw_macro_f1"])
    axes[1].axhline(raw_mf1, color="#1a202c", linestyle="--", linewidth=1.2, label=f"Raw Macro-F1 ({raw_mf1:.2f})")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Latent Bandwidth (d_lat x frame_rate_hz, log scale)")
    axes[1].set_ylabel("Joint Macro-F1" if is_both else "Macro-F1")
    axes[1].set_title("Semantic Fidelity vs Latent Compactness")
    axes[1].set_ylim(0, min(1.05, raw_mf1 + 0.18))
    axes[1].grid(True, which="both", alpha=0.22)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(loc="lower right", fontsize=8.5)

    # Panel C: Accuracy Drop & Mean Probability Drop (lower is better)
    for i, r in enumerate(results):
        drops = [r[s]["acc_drop"] if is_both else r["acc_drop"] for s in sections]
        offset = (i - (len(codecs) - 1) / 2.0) * w
        bars = axes[2].bar(x + offset, drops, width=w, label=r["codec"], color=codec_colors[r["codec"]], alpha=0.9)
        for b in bars:
            axes[2].text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 0.005,
                f"{b.get_height():+.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axes[2].axhline(0.0, color="#1a202c", linewidth=1.0)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([s.title() for s in sections])
    axes[2].set_ylabel("Accuracy Drop (raw - recon, lower is better)")
    axes[2].set_title("AVEX Accuracy Degradation per Codec")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)
    axes[2].legend(loc="upper left", fontsize=8.5)

    fig1.tight_layout()
    if out_root is not None:
        fig1.savefig(out_root / "codec_benchmark_overview.png", dpi=150, bbox_inches="tight")

    figs: List[Any] = [fig1]

    # --- Figure 2: Per-Class / Per-Pair Diagnostic View ---
    if is_both:
        joint_classes = sorted(
            {cls for r in results for cls, m in r["joint"]["per_class"].items() if m["support"] > 0}
        )
        mat = np.zeros((len(joint_classes), len(codecs)), dtype=float)
        supports = []
        for row_i, cls in enumerate(joint_classes):
            supports.append(int(results[0]["joint"]["per_class"].get(cls, {}).get("support", 0)))
            for col_j, r in enumerate(results):
                mat[row_i, col_j] = float(r["joint"]["per_class"].get(cls, {}).get("f1", 0.0))

        fig2, axes2 = plt.subplots(1, 2, figsize=(16.5, max(5.2, 0.48 * len(joint_classes) + 1.5)), gridspec_kw={"width_ratios": [1.1, 1.2]})

        # Panel A: Per-pair Joint F1 Heatmap
        im = axes2[0].imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
        axes2[0].set_xticks(np.arange(len(codecs)))
        axes2[0].set_xticklabels(codecs, fontsize=10, fontweight="bold")
        axes2[0].set_yticks(np.arange(len(joint_classes)))
        axes2[0].set_yticklabels([f"{cls} (n={n})" for cls, n in zip(joint_classes, supports)], fontsize=9)
        for row_i in range(len(joint_classes)):
            for col_j in range(len(codecs)):
                val = mat[row_i, col_j]
                txt_color = "white" if val < 0.28 or val > 0.82 else "#1a202c"
                axes2[0].text(col_j, row_i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")
        axes2[0].set_title("Per-(Species, Call Type) Joint F1 Heatmap")
        fig2.colorbar(im, ax=axes2[0], fraction=0.046, pad=0.04, label="Joint F1")

        # Panel B: Per-Species & Per-Calltype F1 side-by-side horizontal bars
        sp_classes = sorted(
            {cls for r in results for cls, m in r["species"]["per_class"].items() if m["support"] > 0}
        )
        ct_classes = sorted(
            {cls for r in results for cls, m in r["calltype"]["per_class"].items() if m["support"] > 0}
        )
        combined = [(f"[Sp] {c}", "species", c) for c in sp_classes] + [(f"[Ct] {c}", "calltype", c) for c in ct_classes]
        y_c = np.arange(len(combined))
        bh = 0.76 / max(1, len(codecs))
        for col_j, r in enumerate(results):
            vals = [float(r[sec]["per_class"].get(cls, {}).get("f1", 0.0)) for _, sec, cls in combined]
            offset = (col_j - (len(codecs) - 1) / 2.0) * bh
            axes2[1].barh(y_c + offset, vals, height=bh, label=r["codec"], color=codec_colors[r["codec"]], alpha=0.9)
        axes2[1].axhline(len(sp_classes) - 0.5, color="#4a5568", linestyle="--", linewidth=1.0)
        axes2[1].set_yticks(y_c)
        axes2[1].set_yticklabels([lbl for lbl, _, _ in combined], fontsize=9)
        axes2[1].invert_yaxis()
        axes2[1].set_xlim(0, 1.05)
        axes2[1].set_xlabel("F1 Score")
        axes2[1].set_title("Per-Species & Per-Call Type F1 Breakdown")
        axes2[1].grid(axis="x", alpha=0.25)
        axes2[1].spines["top"].set_visible(False)
        axes2[1].spines["right"].set_visible(False)
        axes2[1].legend(loc="lower right", fontsize=8.5)

        fig2.tight_layout()
        if out_root is not None:
            fig2.savefig(out_root / "codec_benchmark_per_class.png", dpi=150, bbox_inches="tight")
        figs.append(fig2)

    if show:
        plt.show()
    return tuple(figs)


def benchmark_codecs(
    codec_names: Sequence[str],
    clips_dir: PathLike,
    task: TaskArg = "species",
    max_per_class: int = 20,
    seed: int = 42,
    split: Optional[str] = None,
    device: str = "auto",
    save_dir: Optional[PathLike] = None,
    max_save_per_class: int = 3,
    show_progress: bool = True,
) -> List[Dict[str, Any]]:
    """Run `evaluate_codec` across multiple codecs and print a comparison table.

    Args:
        codec_names (Sequence[str]): List of codec names (subset of `SUPPORTED_CODECS`).
        clips_dir (PathLike): Directory with `index.csv` and primate `.wav` clips.
        task (str | Sequence[str], optional): `"species"`, `"calltype"`, `"both"`, or
            `("species", "calltype")`. Defaults to `"species"`.
        max_per_class (int, optional): Max clips sampled per class (or per pair for `"both"`).
            Defaults to 20.
        seed (int, optional): Random seed for clip sampling. Defaults to 42.
        split (str | None, optional): Optional split filter (`"train"`, `"val"`, or `"test"`).
            Defaults to `None` (all clips).
        device (str, optional): Torch device (`"auto"`, `"cuda"`, `"mps"`, `"cpu"`).
            Defaults to `"auto"`.
        save_dir (PathLike | None, optional): Optional folder to save reconstructed samples.
        max_save_per_class (int, optional): Max clips saved per class/pair when `save_dir` is set.
            Defaults to 3.
        show_progress (bool, optional): Display tqdm progress bars and stage updates.
            Defaults to `True`.

    Returns:
        list[dict]: Per-codec evaluation result dictionaries.
    """
    resolved_task = normalize_task(task)
    dev = resolve_device(device)
    clips_root = Path(clips_dir)
    clips = load_eval_clips(
        clips_root,
        task=resolved_task,
        max_per_class=max_per_class,
        seed=seed,
        split=split,
        show_progress=show_progress,
    )
    if not clips:
        raise FileNotFoundError(f"No valid clips found in {clips_root / 'index.csv'}")

    split_note = f", split={split}" if split is not None else ""
    print(f"Loaded {len(clips)} clips from {clips_root} (task={resolved_task}{split_note}, device={dev})")

    if resolved_task == "both":
        classifier: Any = load_avex_classifier_dict(device=dev)
    else:
        classifier = load_avex_classifier(resolved_task, device=dev)

    # Preload reference clips and compute raw AVEX predictions once across all codecs
    raw_clips: List[AudioTuple] = [
        load_audio(wav_path, target_channels=1, ndim=2)
        for wav_path, _ in tqdm(
            clips,
            desc="Loading reference clips",
            unit="clip",
            leave=False,
            disable=not show_progress,
        )
    ]
    if show_progress:
        tqdm.write(f"Running reference AVEX classification ({resolved_task}) on {len(raw_clips)} clips...")
    if resolved_task == "both":
        ref_preds: Any = paired_avex(raw_clips, classifiers=classifier, device=dev)
    else:
        ref_preds = classify_avex(raw_clips, task=resolved_task, classifier=classifier, device=dev)

    results: List[Dict[str, Any]] = []
    total_codecs = len(codec_names)
    for codec_idx, name in enumerate(codec_names, start=1):
        print(f"\n[{codec_idx}/{total_codecs}] Evaluating codec: {name} ...")
        try:
            codec = load_codec(name, device=dev)
        except Exception as exc:
            print(f"  [SKIPPED] Could not load {name!r}: {exc}")
            continue
        res = evaluate_codec(
            codec,
            clips,
            classifier,
            task=resolved_task,
            save_dir=save_dir,
            max_save_per_class=max_save_per_class,
            raw_clips=raw_clips,
            ref_preds=ref_preds,
            show_progress=show_progress,
        )
        results.append(res)
        _print_codec_result(name, res, resolved_task)

    _print_comparison_summary(results, resolved_task)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark neural audio codecs on primate calls")
    parser.add_argument(
        "--codecs",
        nargs="+",
        default=list(SUPPORTED_CODECS),
        choices=list(SUPPORTED_CODECS),
        help="Codecs to benchmark",
    )
    parser.add_argument("--clips_dir", type=str, default="data/clips_denoised_075")
    parser.add_argument("--task", choices=["species", "calltype", "both"], default="species")
    parser.add_argument("--max_per_class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split",
        choices=list(VALID_SPLITS),
        default=None,
        help="Optional split filter from index.csv (train/val/test)",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--caches",
        nargs="+",
        default=None,
        help="Optional precomputed .pt latent cache paths to evaluate decoder-only (skips encoding)",
    )
    parser.add_argument("--save_dir", type=str, default=None, help="Optional folder for reconstructed wavs")
    parser.add_argument("--max_save_per_class", type=int, default=3)
    parser.add_argument("--no_progress", action="store_true", help="Disable tqdm progress bars")
    args = parser.parse_args()

    if args.caches:
        benchmark_cached_latents(
            cache_paths=[Path(p) for p in args.caches],
            clips_dir=Path(args.clips_dir) if args.clips_dir else None,
            task=args.task,
            split=args.split,
            max_per_class=args.max_per_class,
            seed=args.seed,
            device=args.device,
            save_dir=Path(args.save_dir) if args.save_dir else None,
            max_save_per_class=args.max_save_per_class,
            show_progress=not args.no_progress,
        )
    else:
        benchmark_codecs(
            codec_names=args.codecs,
            clips_dir=Path(args.clips_dir),
            task=args.task,
            max_per_class=args.max_per_class,
            seed=args.seed,
            split=args.split,
            device=args.device,
            save_dir=Path(args.save_dir) if args.save_dir else None,
            max_save_per_class=args.max_save_per_class,
            show_progress=not args.no_progress,
        )
