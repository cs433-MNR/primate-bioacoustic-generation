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

import numpy as np

from codec import SUPPORTED_CODECS, AudioCodec, load_codec, roundtrip_audio
from dataset.split import VALID_SPLITS, resolve_row_path
from eval.classification import (
    classify_avex,
    evaluate_joint_paired_classification,
    evaluate_paired_classification,
    get_label_names,
    load_avex_classifier,
    load_avex_classifier_dict,
    paired_avex,
    print_per_class_report,
)
from utils.audio import load_audio, save_audio
from utils.types import AudioTuple, PathLike
from utils.utils import resolve_device

TaskArg = Union[str, Sequence[str]]
EvalClip = Union[Tuple[Path, int], Tuple[Path, Tuple[int, int]]]


def _normalize_task(task: TaskArg) -> str:
    """Normalize `task` into `"species"`, `"calltype"`, or `"both"`."""
    if isinstance(task, str):
        norm = task.strip().lower()
        if norm in ("species", "calltype", "both"):
            return norm
        raise ValueError(f"Unsupported task {task!r}. Expected 'species', 'calltype', or 'both'.")
    items = {str(t).strip().lower() for t in task} # use a set
    if items == {"species"}:
        return "species"
    if items == {"calltype"}:
        return "calltype"
    if items == {"species", "calltype"}:
        return "both"
    raise ValueError(
        f"Unsupported task sequence {list(task)!r}. "
    )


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
    csv_delimiter : str = ";"
) -> List[EvalClip]:
    """Sample a balanced set of `(wav_path, label)` pairs from `clips_dir/index.csv`.

    When `task` is `"species"` or `"calltype"`, returns `(wav_path, class_idx)` balanced per
    class. When `task` is `"both"` (or `("species", "calltype")`), returns
    `(wav_path, (species_idx, calltype_idx))` balanced per `(species, call_type)` pair.

    Args:
        clips_dir (PathLike): Clip folder containing `index.csv` and species sub-folders.
        task (str | Sequence[str], optional): `"species"`, `"calltype"`, `"both"`, or
            `("species", "calltype")`. Defaults to `"species"`.
        max_per_class (int, optional): Maximum clips per class or `(species, call_type)` pair
            (`<= 0` uses all clips). Defaults to 20.
        seed (int, optional): Random seed for reproducible sampling. Defaults to 42.
        split (str | None, optional): Optional split filter (`"train"`, `"val"`, or `"test"`).
            Requires a `split` column in `index.csv`. Defaults to `None` (all clips).
        csv_delimiter (str, optional): Delimiter used in `index.csv`. Defaults to ";".

    Returns:
        list[tuple[Path, int] | tuple[Path, tuple[int, int]]]: Selected `(wav_path, label)` items.
    """
    if split is not None and split not in VALID_SPLITS:
        raise ValueError(f"Invalid split {split!r}. Expected one of {VALID_SPLITS} or None.")

    resolved_task = _normalize_task(task)
    clips_root = Path(clips_dir)

    if resolved_task == "both":
        sp_names = get_label_names("species")
        ct_names = get_label_names("calltype")
        by_group: Dict[Any, List[Path]] = defaultdict(list)
    else:
        label_names = get_label_names(resolved_task)
        col = "species" if resolved_task == "species" else "call_type"
        by_group = {i: [] for i in range(len(label_names))}

    with open(clips_root / "index.csv", newline="") as f:
        reader = csv.DictReader(f, delimiter=csv_delimiter)
        if split is not None and (reader.fieldnames is None or "split" not in reader.fieldnames):
            raise KeyError(
                f"{clips_root / 'index.csv'} has no 'split' column. "
                f"Run `python src/dataset/split.py --clips_dir {clips_root}` first."
            )
        for row in reader:
            if split is not None and (row.get("split") or "").strip().lower() != split:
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
                ct_lbl = (row.get("call_type") or "").strip()
                if sp_lbl not in sp_names or ct_lbl not in ct_names:
                    continue
                by_group[(sp_names.index(sp_lbl), ct_names.index(ct_lbl))].append(p)
            else:
                lbl = (row.get(col) or "").strip()
                if lbl not in label_names:
                    continue
                by_group[label_names.index(lbl)].append(p)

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

    resolved_task = _normalize_task(task)
    sp_names = get_label_names("species")
    ct_names = get_label_names("calltype")
    single_names = get_label_names(resolved_task) if resolved_task != "both" else None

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

    for idx, (wav_path, lbl) in enumerate(clips):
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
            save_prefix = f"{sp_names[sp_idx]}_{ct_names[ct_idx]}"
            group_key: Any = (sp_idx, ct_idx)
        else:
            cls_idx = int(lbl)  # type: ignore[arg-type]
            y_single.append(cls_idx)
            save_prefix = single_names[cls_idx]  # type: ignore[index]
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

    Returns:
        list[dict]: Per-codec evaluation result dictionaries.
    """
    resolved_task = _normalize_task(task)
    dev = resolve_device(device)
    clips_root = Path(clips_dir)
    clips = load_eval_clips(clips_root, task=resolved_task, max_per_class=max_per_class, seed=seed, split=split)
    if not clips:
        raise FileNotFoundError(f"No valid clips found in {clips_root / 'index.csv'}")

    split_note = f", split={split}" if split is not None else ""
    print(f"Loaded {len(clips)} clips from {clips_root} (task={resolved_task}{split_note}, device={dev})")

    if resolved_task == "both":
        classifier: Any = load_avex_classifier_dict(device=dev)
    else:
        classifier = load_avex_classifier(resolved_task, device=dev)

    # Preload reference clips and compute raw AVEX predictions once across all codecs
    raw_clips: List[AudioTuple] = [load_audio(wav_path, target_channels=1, ndim=2) for wav_path, _ in clips]
    if resolved_task == "both":
        ref_preds: Any = paired_avex(raw_clips, classifiers=classifier, device=dev)
    else:
        ref_preds = classify_avex(raw_clips, task=resolved_task, classifier=classifier, device=dev)

    results: List[Dict[str, Any]] = []
    for name in codec_names:
        print(f"\nEvaluating codec: {name} ...")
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
        )
        results.append(res)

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

    if len(results) > 1:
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
    parser.add_argument("--save_dir", type=str, default=None, help="Optional folder for reconstructed wavs")
    parser.add_argument("--max_save_per_class", type=int, default=3)
    args = parser.parse_args()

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
    )
