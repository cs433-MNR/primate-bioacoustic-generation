import shutil
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from utils.labels import is_valid_label

from .split import split_index_csv


def scan_annotations(
    csv_path: Path,
    wav_dir: Path,
    delimiter: str = ";",
) -> Tuple[Dict[str, Path], Dict[str, List[Dict[str, Any]]]]:
    """Scan `Annotations_VocalUnits.csv` and group valid call annotations by `SequenceFile`.

    Args:
        csv_path: Path to `Annotations_VocalUnits.csv`.
        wav_dir: Root directory containing `VocalSequences/<Species>/*.wav`.
        delimiter: CSV field delimiter. Defaults to `";"`.

    Returns:
        tuple[dict[str, Path], dict[str, list[dict]]]: `(wav_index, by_file)` mapping each
            sequence filename to its `.wav` path and its list of normalized annotation dicts.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Annotations CSV not found: {csv_path}")
    if not wav_dir.exists():
        raise FileNotFoundError(f"VocalSequences directory not found: {wav_dir}")

    print(f"Scanning annotations in {csv_path} ...")
    wav_index = {f.name: f for f in wav_dir.rglob("*.wav")}

    by_file: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f, delimiter=delimiter):
            sp = (row.get("Species") or "").strip()
            ct = (row.get("CallTypes") or "").strip()
            fname = (row.get("SequenceFile") or "").strip()
            if not is_valid_label((sp, ct), "both") or fname not in wav_index:
                continue
            by_file[fname].append(
                {
                    "species": sp,
                    "calltype": ct,
                    "source_file": fname,
                    "raw_file": (row.get("RawFile") or "").strip(),
                    "date": (row.get("date") or "").strip(),
                    "time": (row.get("time") or "").strip(),
                    "zone": (row.get("Zones") or row.get("Zone") or "").strip(),
                    "begin": float(row["begin_time_s"]),
                    "end": float(row["end_time_s"]),
                }
            )

    total_segments = sum(len(v) for v in by_file.values())
    print(f"  Sequence files : {len(by_file)}")
    print(f"  Total segments : {total_segments}")
    if total_segments == 0:
        raise RuntimeError(f"No matching annotated calls found in {csv_path} / {wav_dir}")
    return wav_index, by_file


def finalize_extracted_dataset(
    index_rows: List[Dict[str, Any]],
    out_dir: Path,
    *,
    delimiter: str = ";",
    do_split: bool = True,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    group_col: Optional[str] = "raw_file",
    seed: int = 42,
    exclude_pairs: Optional[Iterable[Sequence[str]]] = None,
    min_groups_per_pair: int = 0,
    min_clips_per_pair: int = 0,
    n_restarts: int = 32,
    manifest_csv: Optional[Path] = None,
    raw_dir: Optional[Path] = None,
    skipped: int = 0,
    truncated: int = 0,
    max_dur: Optional[float] = None,
    label: str = "Extraction & denoising",
) -> Path:
    """Write `out_dir/index.csv`, optionally assign splits, export manifest, and mirror to `raw_dir`."""
    if not index_rows:
        raise RuntimeError("No clips were successfully extracted.")

    index_path = out_dir / "index.csv"
    fieldnames = list(index_rows[0].keys())
    with open(index_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(index_rows)

    print(f"\n{label} complete -> {out_dir}")
    print(f"  Saved     : {len(index_rows)}")
    print(f"  Skipped   : {skipped}")
    if max_dur is not None and max_dur > 0.0:
        trunc_pct = 100.0 * truncated / max(1, len(index_rows))
        print(f"  Truncated : {truncated} / {len(index_rows)} ({trunc_pct:.1f}%) exceeded max_dur={max_dur:.2f}s")
    elif truncated > 0:
        print(f"  Truncated : {truncated} / {len(index_rows)}")
    print(f"  Index     : {index_path}")

    if do_split:
        print(
            f"\nAssigning grouped & stratified splits "
            f"(group_col={group_col!r}, min_groups_per_pair={min_groups_per_pair}) ..."
        )
        split_index_csv(
            clips_dir=out_dir,
            index_csv=index_path,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            group_by_source=True,
            group_col=group_col,
            exclude_pairs=exclude_pairs,
            min_groups_per_pair=min_groups_per_pair,
            min_clips_per_pair=min_clips_per_pair,
            n_restarts=n_restarts,
            manifest_csv=manifest_csv,
            check_files_exist=True,
            overwrite=True,
            csv_delimiter=delimiter,
        )

    if raw_dir is not None:
        raw_index_path = raw_dir / "index.csv"
        shutil.copy2(index_path, raw_index_path)
        print(f"  Raw Index : {raw_index_path}")

    return index_path