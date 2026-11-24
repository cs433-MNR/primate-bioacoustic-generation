"""Round-trip evaluation and benchmarking suite for neural audio codecs.

Compares original primate clips against codec-reconstructed clips (`wav -> encode -> decode`)
using the shared AVEX classification evaluator in `eval.classification` and
Scale-Invariant SDR (SI-SDR).

Example CLI usage:
    python src/codec/codec_eval.py --codecs encodec dac oobleck \\
        --clips_dir clips_denoised_075 --max_per_class 20 --task species
"""

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from codec import SUPPORTED_CODECS, AudioCodec, load_codec, roundtrip_audio
from dataset.split import VALID_SPLITS, resolve_row_path
from eval.classification import (
    evaluate_paired_classification,
    get_label_names,
    load_avex_classifier,
    print_per_class_report,
)
from utils.audio import load_audio, save_audio
from utils.types import AudioTuple
from utils.utils import resolve_device


def compute_si_sdr(ref: np.ndarray, est: np.ndarray, eps: float = 1e-8) -> float:
    """Compute Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) in dB.

    Args:
        ref (np.ndarray): Reference 1D waveform.
        est (np.ndarray): Reconstructed 1D waveform of the same length.
        eps (float, optional): Numerical stability floor. Defaults to 1e-8.

    Returns:
        float: SI-SDR score in decibels (higher is better).
    """
    ref = ref - np.mean(ref)
    est = est - np.mean(est)
    alpha = float(np.dot(est, ref) / (np.dot(ref, ref) + eps))
    target = alpha * ref
    noise = est - target
    return float(10.0 * np.log10((np.dot(target, target) + eps) / (np.dot(noise, noise) + eps)))


def load_eval_clips(
    clips_dir: Path,
    task: str = "species",
    max_per_class: int = 20,
    seed: int = 42,
    split: Optional[str] = None,
) -> List[Tuple[Path, int]]:
    """Sample a balanced set of `(wav_path, label_idx)` pairs from `clips_dir/index.csv`.

    Args:
        clips_dir (Path): Clip folder containing `index.csv` and species sub-folders.
        task (str, optional): `"species"` or `"calltype"`. Defaults to `"species"`.
        max_per_class (int, optional): Maximum clips per class (`<= 0` uses all clips).
            Defaults to 20.
        seed (int, optional): Random seed for reproducible sampling. Defaults to 42.
        split (str | None, optional): Optional split filter (`"train"`, `"val"`, or `"test"`).
            Requires a `split` column in `index.csv`. Defaults to `None` (all clips).

    Returns:
        list[tuple[Path, int]]: Selected `(wav_path, class_index)` items.
    """
    if split is not None and split not in VALID_SPLITS:
        raise ValueError(f"Invalid split {split!r}. Expected one of {VALID_SPLITS} or None.")

    label_names = get_label_names(task)
    col = "species" if task == "species" else "call_type"

    by_class: Dict[int, List[Path]] = {i: [] for i in range(len(label_names))}
    with open(clips_dir / "index.csv", newline="") as f:
        header = f.readline()
        f.seek(0)
        delim = ";" if header.count(";") >= header.count(",") else ","
        reader = csv.DictReader(f, delimiter=delim)
        if split is not None and (reader.fieldnames is None or "split" not in reader.fieldnames):
            raise KeyError(
                f"{clips_dir / 'index.csv'} has no 'split' column. "
                f"Run `python src/dataset/split.py --clips_dir {clips_dir}` first."
            )
        for row in reader:
            if split is not None and (row.get("split") or "").strip().lower() != split:
                continue
            lbl = (row.get(col) or "").strip()
            if lbl not in label_names:
                continue
            raw_path = resolve_row_path(row)
            if raw_path is None:
                continue
            p = Path(raw_path)
            if not p.is_absolute():
                p = clips_dir / p
            if p.exists():
                by_class[label_names.index(lbl)].append(p)

    rng = np.random.default_rng(seed)
    items: List[Tuple[Path, int]] = []
    for cls_idx, paths in by_class.items():
        if max_per_class > 0 and len(paths) > max_per_class:
            chosen = rng.choice(len(paths), size=max_per_class, replace=False)
            paths = [paths[int(i)] for i in sorted(chosen)]
        items.extend((p, cls_idx) for p in paths)
    return items


def evaluate_codec(
    codec: AudioCodec,
    clips: Sequence[Tuple[Path, int]],
    classifier,
    task: str = "species",
    save_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Evaluate a codec's round-trip fidelity with an AVEX classifier and SI-SDR.

    Encodes and decodes every clip through `codec`, delegates AVEX classification metrics
    to `eval.classification.evaluate_paired_classification`, and computes mean SI-SDR.

    Args:
        codec (AudioCodec): Loaded codec to test.
        clips (Sequence[tuple[Path, int]]): `(wav_path, true_label_idx)` test clips.
        classifier: Fitted `LinearClassifier` (e.g., `load_avex_classifier("species")`).
        task (str, optional): `"species"` or `"calltype"`. Defaults to `"species"`.
        save_dir (Path | None, optional): If given, saves reconstructed `.wav` clips
            into `save_dir / codec.name` for manual listening. Defaults to None.

    Returns:
        dict: Evaluation summary containing `codec`, `n_clips`, `raw_acc`, `recon_acc`,
            `acc_drop`, `agreement`, `mean_prob_drop`, `mean_si_sdr`, `raw_macro_f1`,
            `recon_macro_f1`, and `per_class`.
    """
    label_names = get_label_names(task)

    y_true: List[int] = []
    raw_clips: List[AudioTuple] = []
    recon_clips: List[AudioTuple] = []
    si_sdrs: List[float] = []

    if save_dir is not None:
        (save_dir / codec.name).mkdir(parents=True, exist_ok=True)

    for idx, (wav_path, lbl) in enumerate(clips):
        raw_clip = load_audio(wav_path, target_channels=1, ndim=2)

        recon_clip = roundtrip_audio(codec, raw_clip)
        recon_wav, recon_sr = recon_clip

        if save_dir is not None and idx < 18:
            save_audio(
                save_dir / codec.name / f"{label_names[lbl]}_{wav_path.name}",
                recon_clip,
            )

        raw_np = raw_clip[0].squeeze(0).numpy()
        recon_np = recon_wav.squeeze(0).numpy()
        si_sdrs.append(compute_si_sdr(raw_np, recon_np))

        raw_clips.append((raw_np, raw_clip[1]))
        recon_clips.append((recon_np, recon_sr))
        y_true.append(lbl)

    clf_metrics = evaluate_paired_classification(
        ref_audio=raw_clips,
        est_audio=recon_clips,
        labels=y_true,
        task=task,
        classifier=classifier,
    )

    return {
        "codec": codec.name,
        "sample_rate": codec.sample_rate,
        "d_lat": codec.d_lat,
        "frame_rate_hz": round(codec.frame_rate, 2),
        "mean_si_sdr": float(np.mean(si_sdrs)),
        **clf_metrics,
    }


def benchmark_codecs(
    codec_names: Sequence[str],
    clips_dir: Path,
    task: str = "species",
    max_per_class: int = 20,
    split: Optional[str] = None,
    device: str = "auto",
    save_dir: Optional[Path] = None,
) -> List[Dict[str, object]]:
    """Run `evaluate_codec` across multiple codecs and print a comparison table.

    Args:
        codec_names (Sequence[str]): List of codec names (subset of `SUPPORTED_CODECS`).
        clips_dir (Path): Directory with `index.csv` and primate `.wav` clips.
        task (str, optional): Classifier head to evaluate (`"species"` or `"calltype"`).
            Defaults to `"species"`.
        max_per_class (int, optional): Max clips sampled per class. Defaults to 20.
        split (str | None, optional): Optional split filter (`"train"`, `"val"`, or `"test"`).
            Defaults to `None` (all clips).
        device (str, optional): Torch device (`"auto"`, `"cuda"`, `"mps"`, `"cpu"`).
            Defaults to `"auto"`.
        save_dir (Path | None, optional): Optional folder to save reconstructed samples.

    Returns:
        list[dict]: Per-codec evaluation result dictionaries.
    """
    dev = resolve_device(device)
    clips = load_eval_clips(clips_dir, task=task, max_per_class=max_per_class, split=split)
    if not clips:
        raise FileNotFoundError(f"No valid clips found in {clips_dir / 'index.csv'}")

    split_note = f", split={split}" if split is not None else ""
    print(f"Loaded {len(clips)} clips from {clips_dir} (task={task}{split_note}, device={dev})")
    classifier = load_avex_classifier(task, device=dev)

    results = []
    for name in codec_names:
        print(f"\nEvaluating codec: {name} ...")
        try:
            codec = load_codec(name, device=dev)
        except Exception as exc:
            print(f"  [SKIPPED] Could not load {name!r}: {exc}")
            continue
        res = evaluate_codec(codec, clips, classifier, task=task, save_dir=save_dir)
        results.append(res)

        print(
            f"  {name:8s} | sr={res['sample_rate']} Hz | d_lat={res['d_lat']:4d} | "
            f"rate={res['frame_rate_hz']:5.1f} Hz | "
            f"raw_acc={res['raw_acc']:.3f} -> recon_acc={res['recon_acc']:.3f} "
            f"(drop={res['acc_drop']:+.3f}) | agree={res['agreement']:.3f} | "
            f"macro_f1={res['recon_macro_f1']:.3f} | SI-SDR={res['mean_si_sdr']:.2f} dB"
        )
        print_per_class_report(res["per_class"])  # type: ignore[arg-type]

    if len(results) > 1:
        print("\n=== Codec Comparison Summary ===")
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
    parser.add_argument("--task", choices=["species", "calltype"], default="species")
    parser.add_argument("--max_per_class", type=int, default=20)
    parser.add_argument(
        "--split",
        choices=list(VALID_SPLITS),
        default=None,
        help="Optional split filter from index.csv (train/val/test)",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save_dir", type=str, default=None, help="Optional folder for reconstructed wavs")
    args = parser.parse_args()

    benchmark_codecs(
        codec_names=args.codecs,
        clips_dir=Path(args.clips_dir),
        task=args.task,
        max_per_class=args.max_per_class,
        split=args.split,
        device=args.device,
        save_dir=Path(args.save_dir) if args.save_dir else None,
    )
