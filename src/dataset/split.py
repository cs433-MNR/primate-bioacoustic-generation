"""Deterministic, grouped & stratified train/val/test splitting for primate audio datasets.

Defines splits once at the `index.csv` metadata level so every downstream component
(neural audio codecs, cached latent normalization, DiT training, and AVEX/GMM evaluation)
shares the exact same held-out validation and test sets without data leakage.

Key guarantees:
- **No recording leakage (default):** All clips originating from the same source recording
  (`source_file` / `SequenceFile` / `recording` / filename stem prefix) are assigned to
  the same split.
- **Stratified over `(species, call_type)`:** Uses greedy deficit balancing from rarest to
  most common `(species, call_type)` pair so rare classes are preserved in `train` first
  and balanced across `val` and `test` whenever multiple recordings exist.

Example CLI usage:
    python src/dataset/split.py --clips_dir clips_denoised_075
    python src/dataset/split.py --clips_dir clips_denoised_075 --train_ratio 0.7 --val_ratio 0.15 --test_ratio 0.15
    python src/dataset/split.py --index_csv data/clips/index.csv --out_csv data/clips/index_split.csv
"""

import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from common.constants import CALL_TYPES, CLASSES
from utils.types import PathLike

VALID_SPLITS: Tuple[str, str, str] = ("train", "val", "test")
SPLIT_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(VALID_SPLITS)} # map {0: train, 1: val, 2: test}
ID_TO_SPLIT: Dict[int, str] = {idx: name for idx, name in enumerate(VALID_SPLITS)} # map {train: 0, val: 1, test : 2}

_GROUP_CANDIDATE_COLS: Tuple[str, ...] = (
    "raw_file",
    "RawFile",
    "source_file",
    "SequenceFile",
    "recording",
)
_PATH_CANDIDATE_COLS: Tuple[str, ...] = ("path", "path_denoised", "clip", "path_raw")
_TRAILING_CLIP_IDX_RE = re.compile(r"_\d+$")


def resolve_row_path(row: Mapping[str, str]) -> Optional[str]:
    """Return the first non-empty audio path column from a metadata CSV row."""
    for col in _PATH_CANDIDATE_COLS:
        val = (row.get(col) or "").strip()
        if val:
            return val
    return None


def resolve_group_key(row: Mapping[str, str], group_col: Optional[str] = None) -> str:
    """Resolve the recording/session group identifier for a metadata row.

    Prevents clips extracted from the same long recording from leaking across splits.
    Checks `group_col` (if provided), then standard source-recording columns
    (`source_file`, `SequenceFile`, `recording`, `RawFile`), and finally falls back to
    the audio filename stem with any trailing `_0001` clip index stripped.
    """
    if group_col is not None:
        val = (row.get(group_col) or "").strip()
        if val:
            return val

    for col in _GROUP_CANDIDATE_COLS:
        val = (row.get(col) or "").strip()
        if val:
            return val

    raw_path = resolve_row_path(row)
    if raw_path:
        stem = Path(raw_path).stem
        stripped = _TRAILING_CLIP_IDX_RE.sub("", stem)
        return stripped or stem

    return ""


def _validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> Dict[str, float]:
    """ test if the ratios are such that they consider all the dataset. Return dictionary of ratios by split"""
    ratios = {
        "train": float(train_ratio),
        "val": float(val_ratio),
        "test": float(test_ratio),
    }
    for name, val in ratios.items():
        if val < 0.0 or val > 1.0:
            raise ValueError(f"{name}_ratio must be in [0, 1], got {val}")
    if ratios["train"] <= 0.0:
        raise ValueError(f"train_ratio must be > 0, got {ratios['train']}")
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got train={train_ratio}, val={val_ratio}, "
            f"test={test_ratio} (sum={total:.6f})"
        )
    return ratios


def assign_splits(
    rows: Sequence[Mapping[str, str]],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    group_by_source: bool = True,
    group_col: Optional[str] = None,
    species_col: str = "species",
    call_type_col: str = "call_type",
) -> List[str]:
    """Assign deterministic `train`/`val`/`test` labels to metadata rows.

    Uses grouped, stratified greedy deficit assignment over `(species, call_type)` pairs:
    1. Groups all rows sharing the same recording key (when `group_by_source=True`).
    2. Processes strata from rarest to most common `(species, call_type)` pair so small
       classes are always represented in `train` first and balanced across `val`/`test`.
    3. Places each group into the active split with the largest relative clip-count deficit
       for the pairs contained in that group.

    Args:
        rows: Sequence of row dictionaries containing species, call type, and optional
            recording/path columns.
        train_ratio: Fraction of clips targeted for `train`. Defaults to 0.70.
        val_ratio: Fraction of clips targeted for `val`. Defaults to 0.15.
        test_ratio: Fraction of clips targeted for `test`. Defaults to 0.15.
        seed: Random seed for deterministic group ordering. Defaults to 42.
        group_by_source: If `True`, keep all clips from the same source recording in the
            same split. Defaults to `True`.
        group_col: Optional explicit column name to group by. If `None`, auto-detects from
            standard recording columns or filename prefix.
        species_col: Column name for species labels. Defaults to `"species"`.
        call_type_col: Column name for call-type labels. Defaults to `"call_type"`.

    Returns:
        list[str]: Split label (`"train"`, `"val"`, or `"test"`) aligned 1-to-1 with `rows`.
    """
    n = len(rows)
    if n == 0:
        return []

    # Validate and create a list of splits that are active
    ratios = _validate_ratios(train_ratio, val_ratio, test_ratio)
    active_splits = [s for s in VALID_SPLITS if ratios[s] > 0.0]
    if len(active_splits) == 1:
        return [active_splits[0]] * n

    # Group row indices by recording key (or singleton index if group_by_source=False)
    groups: Dict[str, List[int]] = defaultdict(list)
    pair_total_clips: Counter[Tuple[str, str]] = Counter()
    row_pairs: List[Tuple[str, str]] = []

    # Scan all the rows to build a count of (species, call_type) and group clips by their source
    for idx, row in enumerate(rows):
        pair = ((row.get(species_col) or "").strip(), (row.get(call_type_col) or "").strip())
        row_pairs.append(pair)
        pair_total_clips[pair] += 1
        if group_by_source:
            gkey = resolve_group_key(row, group_col=group_col) or f"__row_{idx}"
        else:
            gkey = f"__row_{idx}"
        groups[gkey].append(idx)

    # Compute per-group pair histograms and how many groups contain each pair
    group_pair_counts: Dict[str, Counter[Tuple[str, str]]] = {}
    pair_group_counts: Counter[Tuple[str, str]] = Counter()
    for gkey, indices in groups.items():
        counts = Counter(row_pairs[i] for i in indices)
        group_pair_counts[gkey] = counts
        for pair in counts:
            pair_group_counts[pair] += 1

    # Assign each group a primary stratum = its rarest (species, call_type) pair
    strata_groups: Dict[Tuple[str, str], List[str]] = defaultdict(list) # dictionary (species, call_type) -> list of recording with those species and cal_type
    for gkey, counts in group_pair_counts.items():
        rarest_pair = min(
            counts.keys(),
            key=lambda p: (pair_group_counts[p], pair_total_clips[p], p),
        )
        strata_groups[rarest_pair].append(gkey)

    ordered_strata = sorted(
        strata_groups.keys(),
        key=lambda p: (pair_group_counts[p], pair_total_clips[p], p),
    )

    rng = random.Random(seed)
    total_clips = float(n)
    global_targets = {s: total_clips * ratios[s] for s in active_splits} # ideal number fo clips in each splits
    pair_targets: Dict[Tuple[str, str], Dict[str, float]] = { # ideal number of clips in each (species, call_type) pair in each spli 
        p: {s: cnt * ratios[s] for s in active_splits}
        for p, cnt in pair_total_clips.items()
    }

    # Maps of current counts
    global_counts: Dict[str, int] = {s: 0 for s in active_splits}
    pair_split_counts: Dict[Tuple[str, str], Dict[str, int]] = {
        p: {s: 0 for s in active_splits} for p in pair_total_clips
    }
    split_priority = {s: i for i, s in enumerate(VALID_SPLITS)}

    assignments = [""] * n

    for stratum in ordered_strata:
        gkeys = sorted(strata_groups[stratum])
        rng.shuffle(gkeys)
        # Process larger recordings first (seeded tie-breaking) so a single long
        # recording cannot overshoot small val/test targets.
        gkeys.sort(key=lambda g: sum(group_pair_counts[g].values()), reverse=True)
        for gkey in gkeys:
            counts = group_pair_counts[gkey]
            group_size = sum(counts.values())

            # Always ensure every stratum has at least one group in train first
            if pair_split_counts[stratum]["train"] == 0:
                chosen = "train"
            else:
                def _score(s: str) -> Tuple[float, float, int]:
                    # Weighted relative clip-count deficit across pairs in this group
                    pair_deficit = 0.0
                    for p, c in counts.items():
                        tgt = pair_targets[p][s]
                        cur = pair_split_counts[p][s]
                        pair_deficit += (c / group_size) * ((tgt - cur) / max(tgt, 1e-6))
                    global_deficit = (global_targets[s] - global_counts[s]) / max(
                        global_targets[s], 1e-6
                    )
                    return (
                        round(pair_deficit, 9),
                        round(global_deficit, 9),
                        -split_priority[s],
                    )

                chosen = max(active_splits, key=_score)

            for idx in groups[gkey]:
                assignments[idx] = chosen
            global_counts[chosen] += group_size
            for p, c in counts.items():
                pair_split_counts[p][chosen] += c

    return assignments


def split_index_csv(
    clips_dir: Optional[PathLike] = None,
    *,
    index_csv: Optional[PathLike] = None,
    out_csv: Optional[PathLike] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    group_by_source: bool = True,
    group_col: Optional[str] = None,
    check_files_exist: bool = True,
    overwrite: bool = False,
    csv_delimiter : str = ";"
) -> Path:
    """Add or update a deterministic `split` column (`train`/`val`/`test`) in `index.csv`.

    Args:
        clips_dir: Directory containing `index.csv` and audio clips. Required if `index_csv`
            is omitted.
        index_csv: Explicit path to `index.csv`. Defaults to `Path(clips_dir) / "index.csv"`.
        out_csv: Output CSV path. Defaults to updating `index_csv` in-place.
        train_ratio: Target fraction of clips in `train`. Defaults to 0.70.
        val_ratio: Target fraction of clips in `val`. Defaults to 0.15.
        test_ratio: Target fraction of clips in `test`. Defaults to 0.15.
        seed: Random seed for reproducible splitting. Defaults to 42.
        group_by_source: Keep clips from the same source recording in the same split.
            Defaults to `True`.
        group_col: Optional explicit column name for grouping.
        check_files_exist: If `True`, only assign splits to rows whose audio file exists on
            disk (matching `encode.py`). Defaults to `True`.
        overwrite: If `False` and `index_csv` already has a populated `split` column (when
            writing in-place), raises `FileExistsError` to protect existing splits.
        csv_delimiter: Delimiter used in CSV columns. Default to ";"

    Returns:
        Path: Path to the written CSV file.
    """
    if index_csv is None:
        if clips_dir is None:
            raise ValueError("Provide either `clips_dir` or `index_csv`.")
        index_path = Path(clips_dir) / "index.csv"
    else:
        index_path = Path(index_csv)

    base_dir = Path(clips_dir) if clips_dir is not None else index_path.parent
    dest_path = Path(out_csv) if out_csv is not None else index_path

    with open(index_path, newline="") as f:
        reader = csv.DictReader(f, delimiter=csv_delimiter)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV or missing header: {index_path}")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    has_existing_splits = "split" in fieldnames and any(
        (r.get("split") or "").strip().lower() in SPLIT_TO_ID for r in rows
    )
    if has_existing_splits and dest_path == index_path and not overwrite:
        raise FileExistsError(
            f"{index_path} already contains a populated 'split' column. "
            "Pass overwrite=True (or --overwrite) to regenerate splits."
        )

    valid_indices: List[int] = []
    valid_rows: List[Dict[str, str]] = []
    for idx, row in enumerate(rows):
        sp = (row.get("species") or "").strip()
        ct = (row.get("call_type") or "").strip()
        if sp not in CLASSES or ct not in CALL_TYPES:
            continue
        raw_path = resolve_row_path(row)
        if raw_path is None:
            continue
        if check_files_exist:
            wav_path = Path(raw_path)
            if not wav_path.is_absolute():
                wav_path = base_dir / wav_path
            if not wav_path.exists():
                continue
        valid_indices.append(idx)
        valid_rows.append(row)

    if not valid_rows:
        raise RuntimeError(f"No valid rows found in {index_path}")

    valid_splits = assign_splits(
        valid_rows,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        group_by_source=group_by_source,
        group_col=group_col,
    )

    all_splits = [""] * len(rows)
    for row_idx, sp_name in zip(valid_indices, valid_splits):
        all_splits[row_idx] = sp_name

    if "split" not in fieldnames:
        fieldnames.append("split")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=csv_delimiter)
        writer.writeheader()
        for row, sp_name in zip(rows, all_splits):
            out_row = dict(row)
            out_row["split"] = sp_name
            writer.writerow(out_row)

    from viewer.dataset import format_split_summary

    print(
        format_split_summary(
            valid_rows,
            splits=valid_splits,
            group_by_source=group_by_source,
            group_key_col=group_col,
        )
    )
    print(f"Wrote splits to {dest_path}")
    return dest_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Assign deterministic grouped & stratified train/val/test splits in index.csv"
    )
    parser.add_argument(
        "--clips_dir",
        type=str,
        default="data/clips_denoised_075",
        help="Directory containing index.csv and audio clips",
    )
    parser.add_argument(
        "--index_csv",
        type=str,
        default=None,
        help="Optional explicit path to index.csv (overrides --clips_dir/index.csv)",
    )
    parser.add_argument(
        "--out_csv",
        type=str,
        default=None,
        help="Optional output CSV path (defaults to updating index.csv in-place)",
    )
    parser.add_argument("--train_ratio", type=float, default=0.70, help="Train split ratio")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="Validation split ratio")
    parser.add_argument("--test_ratio", type=float, default=0.15, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--group_col",
        type=str,
        default=None,
        help="Optional explicit column to group recordings by (auto-detected if omitted)",
    )
    parser.add_argument(
        "--no_group",
        action="store_true",
        help="Disable grouping by source recording (clip-level stratified split instead)",
    )
    parser.add_argument(
        "--skip_file_check",
        action="store_true",
        help="Assign splits without checking whether audio files exist on disk",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing 'split' column in index.csv",
    )
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    split_index_csv(
        clips_dir=args.clips_dir,
        index_csv=args.index_csv,
        out_csv=args.out_csv,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        group_by_source=not args.no_group,
        group_col=args.group_col,
        check_files_exist=not args.skip_file_check,
        overwrite=args.overwrite,
    )
