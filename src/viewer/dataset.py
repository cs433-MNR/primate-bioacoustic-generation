"""Dataset inspection and split-summary utilities backed by `pandas`.

Provides a flexible, DataFrame-first layer for inspecting any primate audio metadata CSV
(e.g., `data/clips_denoised_075/index.csv`, `Annotations_VocalUnits.csv`,
`ModelAnnotations/hits_index.csv`) or in-memory row sequences:

- `load_dataset_df(...)`: loads a CSV / folder / DataFrame / list of dicts into a clean,
  standardized `pandas.DataFrame` ready for filtering, groupby, or plotting (histograms,
  bar charts, duration distributions, etc.).
- `split_summary_table(...)`: aggregates clip counts across splits and verifies recording-level
  group overlaps, returning a `(summary_df, stats)` tuple.
- `format_split_summary(...)`: renders a human-readable CLI summary table from any source.
- `summarize_dataset(...)`: notebook-friendly helper that prints the summary and returns
  `(df, summary_df)` for downstream analysis and visualization.
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from utils.audio import load_audio
from utils.types import AudioTuple, PathLike

DatasetSource = Union[PathLike, pd.DataFrame, Sequence[Mapping[str, Any]]]

DEFAULT_SPLIT_ORDER: Tuple[str, ...] = ("train", "val", "test")
_GROUP_CANDIDATE_COLS: Tuple[str, ...] = (
    "raw_file",
    "RawFile",
    "source_file",
    "SequenceFile",
    "recording",
)
_PATH_CANDIDATE_COLS: Tuple[str, ...] = ("path", "path_denoised", "clip", "path_raw")
_TRAILING_CLIP_IDX_RE = re.compile(r"_\d+$")

_COLUMN_ALIASES: Dict[str, str] = {
    "Species": "species",
    "CallTypes": "calltype",
    "CallType": "calltype",
    "SequenceFile": "source_file",
    "RawFile": "raw_file",
    "Zones": "zone",
    "Zone": "zone",
    "Duration": "duration",
    "begin_time_s": "begin",
    "end_time_s": "end",
}

_NUMERIC_COLS: Tuple[str, ...] = (
    "begin",
    "end",
    "raw_duration",
    "duration",
    "start_s",
    "end_s",
    "n_windows",
    "max_prob",
    "mean_prob",
)


def _detect_delimiter(csv_path: Path) -> str:
    """Auto-detect `,` vs `;` CSV delimiter from the header line."""
    with open(csv_path, encoding="utf-8", errors="replace") as f:
        header = f.readline()
    return ";" if header.count(";") > header.count(",") else ","


def _infer_group_series(
    df: pd.DataFrame,
    group_key_col: Optional[str] = None,
) -> Tuple[Optional[str], Optional[pd.Series]]:
    """Resolve a per-row recording group Series for leakage/overlap checks."""
    candidates = ([group_key_col] if group_key_col else []) + list(_GROUP_CANDIDATE_COLS)
    for col in candidates:
        if col and col in df.columns:
            s = df[col].fillna("").astype(str).str.strip()
            if (s != "").any():
                return col, s

    for col in _PATH_CANDIDATE_COLS:
        if col in df.columns:
            s = (
                df[col]
                .fillna("")
                .astype(str)
                .map(lambda p: _TRAILING_CLIP_IDX_RE.sub("", Path(p).stem) if p.strip() else "")
            )
            if (s != "").any():
                return f"{col}:stem", s

    return None, None


def load_dataset_df(
    source: DatasetSource,
    *,
    delimiter: Optional[str] = ";",
    normalize_columns: bool = True,
) -> pd.DataFrame:
    """Load a dataset CSV, directory containing `index.csv`, DataFrame, or row list into pandas.

    Args:
        source: Path to a `.csv` file, path to a directory containing `index.csv`, an existing
            `pd.DataFrame`, or a sequence of row dicts.
        delimiter: Explicit CSV delimiter (`","` or `";"`). Auto-detected if `None`.
        normalize_columns: If `True`, normalizes known raw-annotation column names
            (`Species -> species`, `CallTypes -> calltype`, `SequenceFile -> source_file`,
            `RawFile -> raw_file`, etc.), strips string whitespace, and coerces numeric
            columns (`duration`, `begin`, `end`, etc.) to numeric dtypes. Defaults to `True`.

    Returns:
        pd.DataFrame: Standardized dataset DataFrame ready for analysis or plotting.
    """

    # Detect type of source of the dataset that is input
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            path = path / "index.csv"
        if not path.exists():
            raise FileNotFoundError(f"Dataset CSV not found: {path}")
        sep = delimiter if delimiter is not None else _detect_delimiter(path)
        df = pd.read_csv(path, sep=sep)
    else:
        df = pd.DataFrame.from_records(list(source)) # sequence of row dicts converted to pd

    if df.empty or not normalize_columns:
        return df

    # Remap name to constant names as defined in _COLUMN_ALIASES
    rename_map = {src: dst for src, dst in _COLUMN_ALIASES.items() if src in df.columns and dst not in df.columns}
    if rename_map:
        df = df.rename(columns=rename_map)

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].fillna("").astype(str).str.strip() # Fill column that are left empty with ""

    # Convert argument to numeric type to assure that the column are numeric and not treated as str
    for col in _NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df

def _resolve_clip_path(rel_path: str, base_dir: Optional[Path]) -> Path:
    """Resolve a dataset CSV clip path against `base_dir` when it is relative."""
    p = Path(rel_path)
    if p.is_absolute() or base_dir is None:
        return p
    return base_dir / p


def dataset_load_filter(
    source: DatasetSource,
    *,
    output_raw: bool = False,
    species: Optional[str] = None,
    calltype: Optional[str] = None,
    idxs: Optional[Union[int, Sequence[int]]] = None,
    rnd_idxs: Optional[int] = None,
    rnd_seed: Optional[int] = None,
    delimiter: Optional[str] = ";",
    audio_dir: Optional[PathLike] = None,
    raw_dir: Optional[PathLike] = None,
    target_sr: Optional[int] = None,
) -> Union[List[AudioTuple], List[Tuple[AudioTuple, AudioTuple]]]:
    """Filter a dataset by species/calltype and load the selected clips as `AudioTuple`s.

    Args:
        source: CSV path, clip directory containing `index.csv`, DataFrame, or row sequence.
        output_raw: If `True`, also load the corresponding raw clip and return
            `[(clip_audio, raw_audio), ...]`. Defaults to `False`.
        specie: Optional species name filter (e.g. `"Diana"`). `None` keeps all species.
        calltype: Optional call-type filter (e.g. `"Alarm"`). `None` keeps all call types.
        idxs: Explicit integer index or sequence of positional indices into the filtered rows.
            Ignored if `rnd_idxs` is set.
        rnd_idxs: If provided and > 0, randomly sample up to `rnd_idxs` rows without replacement.
        rnd_seed: Optional random seed for reproducible `rnd_idxs` sampling.
        delimiter: CSV delimiter passed to `load_dataset_df`. Auto-detected if `None`.
        audio_dir: Optional base directory for resolving relative `path` entries. Inferred from
            `source` when `source` is a path.
        raw_dir: Optional base directory for resolving relative `path_raw` entries. Defaults to
            `<audio_dir>/../clips_raw` when that directory exists, otherwise `audio_dir`.
        target_sr: Optional target sample rate for resampling loaded audio.

    Returns:
        list[AudioTuple] | list[tuple[AudioTuple, AudioTuple]]: Loaded `(waveform, sr)` tuples,
        or pairs of `(processed_audio, raw_audio)` tuples when `output_raw=True`.
    """
    df = load_dataset_df(source, delimiter=delimiter, normalize_columns=True)

    df_selection = df
    if species is not None:
        df_selection = df_selection[df_selection["species"] == species]
    if calltype is not None:
        df_selection = df_selection[df_selection["calltype"] == calltype]

    if df_selection.empty:
        return []

    if rnd_idxs is not None and rnd_idxs > 0:
        rng = np.random.default_rng(rnd_seed)
        k = min(int(rnd_idxs), len(df_selection))
        selected_idxs = rng.choice(len(df_selection), size=k, replace=False).tolist()
        df_selection = df_selection.iloc[selected_idxs]
    elif idxs is not None:
        idx_list = [idxs] if isinstance(idxs, (int, np.integer)) else list(idxs)
        df_selection = df_selection.iloc[idx_list]

    if audio_dir is not None:
        base_dir: Optional[Path] = Path(audio_dir)
    elif isinstance(source, (str, Path)):
        src_path = Path(source)
        base_dir = src_path if src_path.is_dir() else src_path.parent
    else:
        base_dir = None

    if raw_dir is not None:
        resolved_raw_dir: Optional[Path] = Path(raw_dir)
    elif base_dir is not None and (base_dir.parent / "clips_raw").is_dir():
        resolved_raw_dir = base_dir.parent / "clips_raw"
    else:
        resolved_raw_dir = base_dir

    if output_raw:
        pairs: List[Tuple[AudioTuple, AudioTuple]] = []
        has_raw_col = "path_raw" in df_selection.columns
        for _, row in df_selection.iterrows():
            clip_rel = str(row["path"]).strip()
            raw_rel = str(row["path_raw"]).strip() if has_raw_col else ""
            if not raw_rel:
                raw_rel = clip_rel

            clip_path = _resolve_clip_path(clip_rel, base_dir)
            raw_path = _resolve_clip_path(raw_rel, resolved_raw_dir)

            clip_audio = load_audio(clip_path, target_sr=target_sr)
            raw_audio = load_audio(raw_path, target_sr=target_sr)
            pairs.append((clip_audio, raw_audio))
        return pairs

    outputs: List[AudioTuple] = []
    for rel in df_selection["path"]:
        clip_path = _resolve_clip_path(str(rel).strip(), base_dir)
        outputs.append(load_audio(clip_path, target_sr=target_sr))
    return outputs

    
    


def split_summary_table(
    source: DatasetSource,
    *,
    splits: Optional[Sequence[str]] = None,
    group_cols: Sequence[str] = ("species", "calltype"),
    split_col: str = "split",
    group_key_col: Optional[str] = None,
    group_by_source: bool = True,
    delimiter: Optional[str] = ";",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build a `pandas.DataFrame` summary table of clip counts across splits and check overlaps.

    Works on any dataset CSV/DataFrame with arbitrary grouping columns (e.g., `("species",)`,
    `("species", "calltype")`, `("zone", "species")`) and optional `split` column.

    Args:
        source: CSV path, clip directory, `pd.DataFrame`, or sequence of row mappings.
        splits: Optional explicit split labels aligned with `source` (overrides `split_col`).
        group_cols: One or more column names to aggregate rows by. Defaults to
            `("species", "calltype")`.
        split_col: Column name holding split labels. Defaults to `"split"`.
        group_key_col: Optional recording-group column for checking cross-split overlaps
            (auto-detected from `raw_file` / `source_file` / filename stem if `None`).
        group_by_source: Whether to compute unique recording-group counts and overlaps.
            Defaults to `True`.
        delimiter: Optional CSV delimiter (auto-detected if `None`).

    Returns:
        tuple[pd.DataFrame, dict[str, Any]]:
            - `summary_df`: DataFrame indexed by `group_cols` with columns `["Total", ...splits]`.
            - `stats`: Dictionary with `total_clips`, `split_names`, `split_counts`,
              `split_pcts`, `group_col`, `unique_groups`, and `group_overlaps`.
    """
    df = load_dataset_df(source, delimiter=delimiter)

    if splits is not None: # Override the split column if a list of of splits is given!
        df = df.copy()
        df[split_col] = [str(s).strip().lower() for s in splits]

    active_group_cols = [c for c in group_cols if c in df.columns] # column to use for aggregation! 
    if not active_group_cols:
        raise KeyError(
            f"None of group_cols={tuple(group_cols)} found in dataset columns: {list(df.columns)}"
        )

    has_splits = split_col in df.columns and (df[split_col].fillna("").astype(str).str.strip() != "").any()
    if has_splits:
        df = df.copy()
        df[split_col] = df[split_col].fillna("").astype(str).str.strip().str.lower()
        df = df[df[split_col] != ""]

        present = list(df[split_col].unique())
        ordered_splits = [s for s in DEFAULT_SPLIT_ORDER if s in present] + sorted(
            s for s in present if s not in DEFAULT_SPLIT_ORDER
        )
        # Ensure standard train/val/test columns appear if any standard split is used
        if any(s in DEFAULT_SPLIT_ORDER for s in ordered_splits):
            for std in DEFAULT_SPLIT_ORDER:
                if std not in ordered_splits:
                    ordered_splits.append(std)
            ordered_splits = [s for s in DEFAULT_SPLIT_ORDER if s in ordered_splits] + [
                s for s in ordered_splits if s not in DEFAULT_SPLIT_ORDER
            ]

        ct = pd.crosstab(
            [df[c] for c in active_group_cols],
            df[split_col],
        ).reindex(columns=ordered_splits, fill_value=0)
        summary_df = ct.copy()
        summary_df.insert(0, "Total", summary_df.sum(axis=1))
        summary_df = summary_df.sort_index()
    else:
        ordered_splits = []
        counts = df.groupby(active_group_cols, dropna=False).size().rename("Total")
        summary_df = counts.to_frame().sort_index()

    total_clips = int(len(df))
    split_counts = {
        s: int(summary_df[s].sum()) if s in summary_df.columns else 0 for s in ordered_splits
    }
    split_pcts = {
        s: (100.0 * c / total_clips) if total_clips > 0 else 0.0
        for s, c in split_counts.items()
    }

    resolved_gcol: Optional[str] = None
    unique_groups: Dict[str, int] = {}
    group_overlaps = 0

    if group_by_source and not df.empty:
        resolved_gcol, gseries = _infer_group_series(df, group_key_col=group_key_col)
        if gseries is not None:
            if has_splits:
                groups_by_split: Dict[str, set[str]] = {}
                for s in ordered_splits:
                    vals = gseries[df[split_col] == s]
                    groups_by_split[s] = {v for v in vals if v}
                    unique_groups[s] = len(groups_by_split[s])
                active_for_overlap = [s for s in ordered_splits if s in DEFAULT_SPLIT_ORDER] or ordered_splits
                for i, s1 in enumerate(active_for_overlap):
                    for s2 in active_for_overlap[i + 1 :]:
                        group_overlaps += len(groups_by_split[s1] & groups_by_split[s2])
            else:
                unique_groups["all"] = int(gseries[gseries != ""].nunique())

    stats: Dict[str, Any] = {
        "total_clips": total_clips,
        "group_cols": active_group_cols,
        "split_names": ordered_splits,
        "split_counts": split_counts,
        "split_pcts": split_pcts,
        "group_col": resolved_gcol,
        "unique_groups": unique_groups,
        "group_overlaps": group_overlaps,
    }
    return summary_df, stats


def format_split_summary(
    source: DatasetSource,
    *,
    splits: Optional[Sequence[str]] = None,
    group_cols: Sequence[str] = ("species", "calltype"),
    split_col: str = "split",
    group_key_col: Optional[str] = None,
    group_by_source: bool = True,
    delimiter: Optional[str] = ";",
) -> str:
    """Format a human-readable summary table of clip and recording-group counts."""
    summary_df, stats = split_summary_table(
        source,
        splits=splits,
        group_cols=group_cols,
        split_col=split_col,
        group_key_col=group_key_col,
        group_by_source=group_by_source,
        delimiter=delimiter,
    )

    total_clips = stats["total_clips"]
    split_names = stats["split_names"]
    split_counts = stats["split_counts"]
    split_pcts = stats["split_pcts"]

    header_label = " / ".join(c.replace("_", " ").title() for c in stats["group_cols"])
    col_headers = "".join(f" {s.title():>7}" for s in split_names)
    lines = [
        f"Dataset summary ({total_clips} valid clips):",
        f"  {header_label:<26} {'Total':>6}{col_headers}",
    ]

    for idx_key, row in summary_df.iterrows():
        label = (
            " / ".join(str(x) for x in idx_key)
            if isinstance(idx_key, tuple)
            else str(idx_key)
        )
        split_vals = "".join(f" {int(row[s]):>7d}" for s in split_names)
        lines.append(f"  {label:<26} {int(row['Total']):>6d}{split_vals}")

    if split_names:
        totals_str = " | ".join(
            f"{s}={split_counts[s]} ({split_pcts[s]:.1f}%)" for s in split_names
        )
        lines.append(f"  {'TOTAL':<26} {total_clips:>6d}  [{totals_str}]")
    else:
        lines.append(f"  {'TOTAL':<26} {total_clips:>6d}")

    if group_by_source and stats["unique_groups"]:
        gcol = stats["group_col"] or "group"
        grp_str = ", ".join(f"{k}={v}" for k, v in stats["unique_groups"].items())
        overlap_note = (
            f" | overlaps={stats['group_overlaps']}" if split_names else ""
        )
        lines.append(f"  Unique groups ({gcol}): {grp_str}{overlap_note}")

    return "\n".join(lines)


def summarize_dataset(
    source: DatasetSource,
    *,
    splits: Optional[Sequence[str]] = None,
    group_cols: Sequence[str] = ("species", "calltype"),
    split_col: str = "split",
    group_key_col: Optional[str] = None,
    group_by_source: bool = True,
    delimiter: Optional[str] = ";",
    print_summary: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load a dataset into pandas, optionally print its summary, and return `(df, summary_df)`.

    Ideal for notebooks: gives you both the per-clip `df` (for histograms, duration plots,
    filtering, etc.) and the aggregated `summary_df` (for stacked bar plots or tables).
    """
    df = load_dataset_df(source, delimiter=delimiter)
    if splits is not None:
        df[split_col] = [str(s).strip().lower() for s in splits]

    summary_df, _ = split_summary_table(
        df,
        group_cols=group_cols,
        split_col=split_col,
        group_key_col=group_key_col,
        group_by_source=group_by_source,
    )
    if print_summary:
        print(
            format_split_summary(
                df,
                group_cols=group_cols,
                split_col=split_col,
                group_key_col=group_key_col,
                group_by_source=group_by_source,
            )
        )
    return df, summary_df


def clip_duration_by_type(
    source: DatasetSource,
    *,
    group_cols: Sequence[str] = ("species", "calltype"),
    duration_col: Optional[str] = None,
    split: Optional[str] = None,
    include_excluded: bool = False,
    delimiter: Optional[str] = None,
    plot: bool = False,
    max_dur_line: Optional[float] = None,
    jitter: float = 0.24,
    alpha: float = 0.45,
    point_size: float = 18.0,
    seed: int = 42,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    ax: Optional[Any] = None,
    save_path: Optional[PathLike] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load clip durations grouped by type (`species` / `calltype`) and optionally scatter-plot them.

    Works seamlessly on both raw annotation CSVs (`data/DataTaiNationalPark/Annotations_VocalUnits.csv`)
    and generated clip `index.csv` files (or clip directories / DataFrames).

    Args:
        source: Path to a `.csv` file, a clip directory containing `index.csv`, a `pd.DataFrame`,
            or a sequence of row dicts.
        group_cols: Columns defining the vocalization type. Defaults to `("species", "calltype")`.
        duration_col: Explicit duration column name (`"duration"`, `"raw_duration"`, etc.).
            If `None`, automatically uses `"duration"`, falls back to `"raw_duration"`, or
            computes `end - begin`.
        split: Optional split filter (`"train"`, `"val"`, `"test"`). Defaults to `None` (all active).
        include_excluded: If `True`, keeps rows with `split == "excluded"`. Defaults to `False`.
        delimiter: Explicit CSV delimiter (`";"` or `","`). Auto-detected when `None`.
        plot: If `True`, renders a jittered scatter plot of clip duration by type with median markers.
            Defaults to `False`.
        max_dur_line: Optional horizontal reference line in seconds (e.g., `3.0` or `10.0`) showing
            a `max_dur` cutoff; also adds `n_above_max_dur` / `pct_above_max_dur` columns to
            `summary_df`.
        jitter: Horizontal jitter half-width for scatter points. Defaults to `0.24`.
        alpha: Scatter point opacity. Defaults to `0.45`.
        point_size: Scatter point marker area. Defaults to `18.0`.
        seed: Random seed for reproducible scatter jitter. Defaults to `42`.
        figsize: Optional `(width, height)` figure size in inches.
        title: Optional plot title.
        ax: Optional existing matplotlib `Axes` to draw onto.
        save_path: Optional file path to save the rendered figure.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]:
            - `clips_df`: Per-clip DataFrame with `[*group_cols, "group_label", "duration_s"]`
              (plus `"raw_duration"` / `"split"` if present in `source`).
            - `summary_df`: Per-type summary statistics (`count`, `min_s`, `median_s`, `mean_s`,
              `p95_s`, `max_s`, plus `n_above_max_dur` / `pct_above_max_dur` if `max_dur_line` is set).
    """
    import numpy as np

    df = load_dataset_df(source, delimiter=delimiter)
    if df.empty:
        raise ValueError("Dataset is empty.")

    active_group_cols = [c for c in group_cols if c in df.columns]
    if not active_group_cols:
        raise KeyError(
            f"None of group_cols={tuple(group_cols)} found in dataset columns: {list(df.columns)}"
        )

    if "split" in df.columns:
        split_norm = df["split"].fillna("").astype(str).str.strip().str.lower()
        if split is not None:
            df = df[split_norm == split.strip().lower()].copy()
        elif not include_excluded:
            df = df[split_norm != "excluded"].copy()

    if duration_col is not None:
        if duration_col not in df.columns:
            raise KeyError(f"Column {duration_col!r} not found in dataset columns: {list(df.columns)}")
        dur_series = pd.to_numeric(df[duration_col], errors="coerce")
        resolved_dur_col = duration_col
    elif "duration" in df.columns and df["duration"].notna().any():
        dur_series = pd.to_numeric(df["duration"], errors="coerce")
        resolved_dur_col = "duration"
    elif "raw_duration" in df.columns and df["raw_duration"].notna().any():
        dur_series = pd.to_numeric(df["raw_duration"], errors="coerce")
        resolved_dur_col = "raw_duration"
    elif "begin" in df.columns and "end" in df.columns:
        dur_series = pd.to_numeric(df["end"], errors="coerce") - pd.to_numeric(df["begin"], errors="coerce")
        resolved_dur_col = "end - begin"
    else:
        raise KeyError(
            f"No duration column ('duration', 'raw_duration', or 'begin'/'end') found in {list(df.columns)}"
        )

    df = df.copy()
    df["duration_s"] = dur_series
    df = df[df["duration_s"].notna() & (df["duration_s"] >= 0.0)].copy()
    if df.empty:
        raise ValueError(f"No valid non-negative durations found in column {resolved_dur_col!r}.")

    if len(active_group_cols) == 1:
        df["group_label"] = df[active_group_cols[0]].astype(str)
    else:
        df["group_label"] = df[active_group_cols].astype(str).agg(" / ".join, axis=1)

    keep_cols = list(active_group_cols) + ["group_label", "duration_s"]
    for extra in ("raw_duration", "split"):
        if extra in df.columns and extra not in keep_cols:
            keep_cols.append(extra)
    clips_df = df[keep_cols].reset_index(drop=True)

    summary_rows = []
    for key, grp in clips_df.groupby(active_group_cols, sort=True):
        vals = grp["duration_s"].to_numpy(dtype=float)
        key_tuple = key if isinstance(key, tuple) else (key,)
        row: Dict[str, Any] = {col: val for col, val in zip(active_group_cols, key_tuple)}
        row.update(
            {
                "count": int(len(vals)),
                "min_s": float(np.min(vals)),
                "median_s": float(np.median(vals)),
                "mean_s": float(np.mean(vals)),
                "p95_s": float(np.percentile(vals, 95)),
                "max_s": float(np.max(vals)),
            }
        )
        if max_dur_line is not None:
            n_above = int(np.sum(vals > float(max_dur_line)))
            row["n_above_max_dur"] = n_above
            row["pct_above_max_dur"] = round(100.0 * n_above / len(vals), 1)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).set_index(active_group_cols)

    if plot:
        import matplotlib.pyplot as plt

        ordered_labels = [
            " / ".join(str(x) for x in idx) if isinstance(idx, tuple) else str(idx)
            for idx in summary_df.index
        ]
        n_groups = len(ordered_labels)
        rng = np.random.default_rng(seed)

        created_fig = ax is None
        if created_fig:
            fig_size = figsize or (max(11.0, 0.95 * n_groups + 2.5), 5.6)
            fig, ax = plt.subplots(figsize=fig_size)
        else:
            fig = ax.figure

        cmap = plt.get_cmap("tab20" if n_groups > 10 else "tab10")
        medians = []
        for idx_g, label in enumerate(ordered_labels):
            vals = clips_df.loc[clips_df["group_label"] == label, "duration_s"].to_numpy(dtype=float)
            xs = idx_g + rng.uniform(-jitter, jitter, size=len(vals))
            color = cmap(idx_g / max(1, n_groups - 1) if n_groups > 10 else idx_g % 10)
            ax.scatter(xs, vals, s=point_size, alpha=alpha, color=color, edgecolors="none", zorder=2)
            med = float(np.median(vals))
            medians.append(med)
            ax.hlines(med, idx_g - jitter * 1.15, idx_g + jitter * 1.15, color="#1a202c", linewidth=2.0, zorder=3)

        ax.scatter(
            np.arange(n_groups),
            medians,
            marker="D",
            s=36,
            color="#1a202c",
            zorder=4,
            label="Median duration",
        )

        if max_dur_line is not None:
            n_cut = int((clips_df["duration_s"] > float(max_dur_line)).sum())
            pct_cut = 100.0 * n_cut / len(clips_df)
            ax.axhline(
                float(max_dur_line),
                color="#e53e3e",
                linestyle="--",
                linewidth=1.4,
                label=f"max_dur = {max_dur_line:.1f}s ({n_cut} / {len(clips_df)} = {pct_cut:.1f}% above)",
                zorder=5,
            )

        counts = [int(summary_df["count"].iloc[i]) for i in range(n_groups)]
        tick_labels = [f"{lbl}\n(n={cnt})" for lbl, cnt in zip(ordered_labels, counts)]
        ax.set_xticks(np.arange(n_groups))
        ax.set_xticklabels(tick_labels, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel(f"Clip Duration (s) [{resolved_dur_col}]")
        ax.set_title(title or f"Clip Duration Distribution by {' / '.join(active_group_cols).title()}")
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", frameon=True)

        if created_fig:
            fig.tight_layout()
            if save_path is not None:
                fig.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.show()

    return clips_df, summary_df