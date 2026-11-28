"""Deterministic, grouped & stratified train/val/test splitting for primate audio datasets.

Defines splits once at the `index.csv` metadata level so every downstream component
(neural audio codecs, cached latent normalization, DiT training, pretrained fine-tuning,
and AVEX/GMM evaluation) shares the exact same held-out validation and test sets without
data leakage.

Key guarantees:
- **No recording leakage (default):** All clips originating from the same source recording
  (`raw_file` / `RawFile` / `source_file` / `SequenceFile` / `recording` / filename stem)
  are assigned to the same active split.
- **Explicit rare-pair exclusion (`split="excluded"`):** Pairs with fewer than
  `min_groups_per_pair` independent recordings (or listed in `exclude_pairs`) can be marked
  `"excluded"` rather than deleted, preserving traceability while guaranteeing every active
  `(species, calltype)` pair can populate `train`, `val`, and `test`.
- **Stratified over `(species, calltype)` with post-placement optimization:** Uses
  stratum-count-sorted multi-start greedy placement minimizing post-placement squared
  relative error, followed by deterministic local move/swap refinement over atomic groups.
- **Cross-directory canonical synchronization:** `export_split_manifest`,
  `apply_split_manifest`, and `sync_splits_across_dirs` keep `clips_raw`,
  `clips_denoised_075`, and `clips_mixit` locked to the exact same `clip_id -> split`
  assignment with a SHA-256 manifest checksum.

Example CLI usage:
    python src/dataset/split.py --clips_dir data/clips_mixit --min_groups_per_pair 3 --overwrite
    python src/dataset/split.py --clips_dir data/clips_mixit --min_groups_per_pair 3 \\
        --manifest_csv data/canonical_splits_v1.csv \\
        --sync_dirs data/clips_raw data/clips_denoised_075 --overwrite
"""

import argparse
import csv
import hashlib
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from utils.labels import is_valid_label
from utils.types import PathLike

VALID_SPLITS: Tuple[str, str, str] = ("train", "val", "test")
EXCLUDED_SPLIT: str = "excluded"
SPLIT_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(VALID_SPLITS)}
ID_TO_SPLIT: Dict[int, str] = {idx: name for idx, name in enumerate(VALID_SPLITS)}

_GROUP_CANDIDATE_COLS: Tuple[str, ...] = (
    "raw_file",
    "RawFile",
    "source_file",
    "SequenceFile",
    "recording",
)
_PATH_CANDIDATE_COLS: Tuple[str, ...] = ("path", "path_denoised", "clip", "path_raw")
_TRAILING_CLIP_IDX_RE = re.compile(r"_\d+$")
_MANIFEST_FIELDS: Tuple[str, ...] = (
    "clip_id",
    "path",
    "species",
    "calltype",
    "source_file",
    "raw_file",
    "split",
)


def resolve_row_path(row: Mapping[str, str]) -> Optional[str]:
    """Return the first non-empty audio path column from a metadata CSV row."""
    for col in _PATH_CANDIDATE_COLS:
        val = (row.get(col) or "").strip()
        if val:
            return val
    return None


def resolve_clip_id(row: Mapping[str, str]) -> str:
    """Return a stable clip identifier (`clip_id` column or audio filename stem)."""
    explicit = (row.get("clip_id") or "").strip()
    if explicit:
        return explicit
    raw_path = resolve_row_path(row)
    if raw_path:
        return Path(raw_path).stem
    return ""


def resolve_group_key(row: Mapping[str, str], group_col: Optional[str] = None) -> str:
    """Resolve the recording/session group identifier for a metadata row.

    Checks `group_col` (if provided), then standard recording columns
    (`raw_file`, `RawFile`, `source_file`, `SequenceFile`, `recording`), and finally falls
    back to the audio filename stem with any trailing `_0001` clip index stripped.

    Args:
        row: Metadata CSV row mapping.
        group_col: Optional explicit column name to group by (e.g., `"source_file"` or `"raw_file"`).

    Returns:
        str: Group key string, or `""` if no grouping column or audio path is present.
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


def _normalize_exclude_pairs(
    exclude_pairs: Optional[Iterable[Sequence[str]]],
) -> Set[Tuple[str, str]]:
    """Normalize `(species, calltype)` exclusion specifications into a canonical set."""
    result: Set[Tuple[str, str]] = set()
    if not exclude_pairs:
        return result
    for item in exclude_pairs:
        if isinstance(item, str):
            for sep in ("/", ":", ","):
                if sep in item:
                    sp, ct = item.split(sep, 1)
                    result.add((sp.strip(), ct.strip()))
                    break
            else:
                raise ValueError(
                    f"Invalid exclude_pairs string {item!r}. Expected 'Species/CallType' or a 2-tuple."
                )
        elif len(item) == 2:
            result.add((str(item[0]).strip(), str(item[1]).strip()))
        else:
            raise ValueError(f"Expected (species, calltype) pair, got {item!r}")
    return result


def _validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> Dict[str, float]:
    """Validate that split ratios lie in `[0, 1]`, have positive train ratio, and sum to 1.0."""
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


def _global_objective(
    pair_split_counts: Mapping[Tuple[str, str], Mapping[str, int]],
    pair_targets: Mapping[Tuple[str, str], Mapping[str, float]],
    pair_group_counts: Mapping[Tuple[str, str], int],
    global_counts: Mapping[str, int],
    global_targets: Mapping[str, float],
    active_splits: Sequence[str],
) -> float:
    """Evaluate total + worst-case relative squared error plus empty-split coverage penalties."""
    n_splits = len(active_splits)
    total_pair_err = 0.0
    max_pair_err = 0.0
    coverage_penalty = 0.0

    for p, split_cnts in pair_split_counts.items():
        tgts = pair_targets[p]
        n_groups = pair_group_counts[p]
        pair_err = 0.0
        populated = 0
        for s in active_splits:
            cur = split_cnts[s]
            tgt = tgts[s]
            denom = max(tgt, 1.0)
            err = ((cur - tgt) / denom) ** 2
            pair_err += err
            if cur > 0:
                populated += 1
            elif s == "train":
                coverage_penalty += 1000.0
            elif n_groups >= n_splits:
                coverage_penalty += 50.0
        if n_groups >= 2 and populated < min(n_groups, n_splits):
            coverage_penalty += 50.0 * (min(n_groups, n_splits) - populated)
        total_pair_err += pair_err
        if pair_err > max_pair_err:
            max_pair_err = pair_err

    global_err = sum(
        ((global_counts[s] - global_targets[s]) / max(global_targets[s], 1.0)) ** 2
        for s in active_splits
    )
    return coverage_penalty + total_pair_err + 0.5 * max_pair_err + 2.0 * global_err


def _greedy_assign(
    ordered_strata: Sequence[Tuple[str, str]],
    strata_groups: Mapping[Tuple[str, str], Sequence[str]],
    group_pair_counts: Mapping[str, Counter[Tuple[str, str]]],
    group_sizes: Mapping[str, int],
    pair_targets: Mapping[Tuple[str, str], Mapping[str, float]],
    global_targets: Mapping[str, float],
    active_splits: Sequence[str],
    split_priority: Mapping[str, int],
    rng: random.Random,
    jitter: float = 0.0,
) -> Tuple[Dict[str, str], Dict[str, int], Dict[Tuple[str, str], Dict[str, int]]]:
    """Run one post-placement error-minimizing greedy pass over atomic recording groups."""
    global_counts: Dict[str, int] = {s: 0 for s in active_splits}
    pair_split_counts: Dict[Tuple[str, str], Dict[str, int]] = {
        p: {s: 0 for s in active_splits} for p in pair_targets
    }
    group_assignment: Dict[str, str] = {}

    for stratum in ordered_strata:
        gkeys = sorted(strata_groups[stratum])
        rng.shuffle(gkeys)
        if jitter > 0.0:
            weights = {
                g: group_pair_counts[g][stratum] * rng.uniform(1.0 - jitter, 1.0 + jitter)
                for g in gkeys
            }
            gkeys.sort(key=lambda g: (weights[g], group_sizes[g]), reverse=True)
        else:
            # Sort by the group's count for THIS stratum first, then total group size
            gkeys.sort(key=lambda g: (group_pair_counts[g][stratum], group_sizes[g]), reverse=True)

        for gkey in gkeys:
            counts = group_pair_counts[gkey]
            gsize = group_sizes[gkey]

            # Always ensure every active stratum has at least one group in train first
            if pair_split_counts[stratum]["train"] == 0:
                chosen = "train"
            else:
                def _cost(s: str) -> Tuple[float, float, int]:
                    # Post-placement marginal change in weighted squared relative error
                    delta_pair = 0.0
                    for p, c in counts.items():
                        tgt = pair_targets[p][s]
                        cur = pair_split_counts[p][s]
                        denom = max(tgt, 1.0)
                        before = ((cur - tgt) / denom) ** 2
                        after = ((cur + c - tgt) / denom) ** 2
                        w = c / gsize
                        delta_pair += w * (after - before)
                        # Reward filling an empty val/test split ONLY when group doesn't massively overshoot it
                        if cur == 0 and c <= 1.75 * max(tgt, 1.0):
                            delta_pair -= 0.5 * w

                    g_denom = max(global_targets[s], 1.0)
                    g_before = ((global_counts[s] - global_targets[s]) / g_denom) ** 2
                    g_after = ((global_counts[s] + gsize - global_targets[s]) / g_denom) ** 2
                    delta_global = g_after - g_before
                    return (
                        round(delta_pair, 9),
                        round(delta_global, 9),
                        split_priority[s],
                    )

                chosen = min(active_splits, key=_cost)

            group_assignment[gkey] = chosen
            global_counts[chosen] += gsize
            for p, c in counts.items():
                pair_split_counts[p][chosen] += c

    return group_assignment, global_counts, pair_split_counts


def _refine_local_search(
    group_assignment: Dict[str, str],
    global_counts: Dict[str, int],
    pair_split_counts: Dict[Tuple[str, str], Dict[str, int]],
    ordered_strata: Sequence[Tuple[str, str]],
    strata_groups: Mapping[Tuple[str, str], Sequence[str]],
    group_pair_counts: Mapping[str, Counter[Tuple[str, str]]],
    group_sizes: Mapping[str, int],
    pair_targets: Mapping[Tuple[str, str], Mapping[str, float]],
    pair_group_counts: Mapping[Tuple[str, str], int],
    global_targets: Mapping[str, float],
    active_splits: Sequence[str],
    max_passes: int = 20,
) -> float:
    """Deterministically refine group assignments with single-group moves and within-stratum swaps."""
    best_loss = _global_objective(
        pair_split_counts, pair_targets, pair_group_counts, global_counts, global_targets, active_splits
    )
    all_groups = [g for st in ordered_strata for g in sorted(strata_groups[st])]

    def _apply_move(gkey: str, src: str, dst: str) -> None:
        gsize = group_sizes[gkey]
        global_counts[src] -= gsize
        global_counts[dst] += gsize
        for p, c in group_pair_counts[gkey].items():
            pair_split_counts[p][src] -= c
            pair_split_counts[p][dst] += c
        group_assignment[gkey] = dst

    for _ in range(max_passes):
        improved = False

        # 1. Single-group moves
        for gkey in all_groups:
            cur_s = group_assignment[gkey]
            best_s = cur_s
            for cand_s in active_splits:
                if cand_s == cur_s:
                    continue
                _apply_move(gkey, cur_s, cand_s)
                cand_loss = _global_objective(
                    pair_split_counts,
                    pair_targets,
                    pair_group_counts,
                    global_counts,
                    global_targets,
                    active_splits,
                )
                _apply_move(gkey, cand_s, cur_s)
                if cand_loss + 1e-12 < best_loss:
                    best_loss = cand_loss
                    best_s = cand_s
            if best_s != cur_s:
                _apply_move(gkey, cur_s, best_s)
                improved = True

        # 2. Within-stratum pairwise swaps
        for st in ordered_strata:
            gkeys = sorted(strata_groups[st])
            m = len(gkeys)
            if m < 2:
                continue
            for i in range(m):
                g1 = gkeys[i]
                for j in range(i + 1, m):
                    g2 = gkeys[j]
                    s1 = group_assignment[g1]
                    s2 = group_assignment[g2]
                    if s1 == s2:
                        continue
                    _apply_move(g1, s1, s2)
                    _apply_move(g2, s2, s1)
                    cand_loss = _global_objective(
                        pair_split_counts,
                        pair_targets,
                        pair_group_counts,
                        global_counts,
                        global_targets,
                        active_splits,
                    )
                    if cand_loss + 1e-12 < best_loss:
                        best_loss = cand_loss
                        improved = True
                    else:
                        _apply_move(g1, s2, s1)
                        _apply_move(g2, s1, s2)

        if not improved:
            break

    return best_loss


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
    calltype_col: str = "calltype",
    exclude_pairs: Optional[Iterable[Sequence[str]]] = None,
    min_groups_per_pair: int = 0,
    min_clips_per_pair: int = 0,
    n_restarts: int = 32,
    local_search: bool = True,
) -> List[str]:
    """Assign deterministic `train`/`val`/`test` (and optional `excluded`) labels to rows.

    Uses grouped, stratified multi-start post-placement error minimization with local
    move/swap refinement over `(species, calltype)` pairs:
    1. Marks pairs in `exclude_pairs` or below `min_groups_per_pair` / `min_clips_per_pair`
       as `"excluded"` (without deleting rows).
    2. Groups all active rows sharing the same recording key (when `group_by_source=True`).
    3. Sorts each stratum's recordings by that stratum's clip count descending so dominant
       recordings enter `train` first, and evaluates post-placement squared relative error.
    4. Runs `n_restarts` seeded passes plus deterministic single-group move and within-stratum
       swap refinement to minimize global + worst-case per-pair ratio error while preserving
       zero recording leakage.

    Args:
        rows: Sequence of row dictionaries containing species, calltype, and optional
            recording/path columns.
        train_ratio: Fraction of clips targeted for `train`. Defaults to 0.70.
        val_ratio: Fraction of clips targeted for `val`. Defaults to 0.15.
        test_ratio: Fraction of clips targeted for `test`. Defaults to 0.15.
        seed: Random seed for deterministic group ordering. Defaults to 42.
        group_by_source: Keep all clips from the same source recording in the same split.
            Defaults to `True`.
        group_col: Optional explicit column name to group by. Auto-detected if `None`.
        species_col: Column name for species labels. Defaults to `"species"`.
        calltype_col: Column name for calltype labels. Defaults to `"calltype"`.
        exclude_pairs: Optional collection of `(species, calltype)` tuples (or `"Species/CallType"`
            strings) to mark `"excluded"`.
        min_groups_per_pair: Exclude any `(species, calltype)` pair with fewer than this many
            distinct recording groups (`0` disables; `3` guarantees every active pair can populate
            `train`, `val`, and `test` without leakage). Defaults to `0`.
        min_clips_per_pair: Exclude any `(species, calltype)` pair with fewer than this many
            total clips (`0` disables). Defaults to `0`.
        n_restarts: Number of seeded constructive restarts to explore. Defaults to `32`.
        local_search: Whether to run deterministic local move/swap refinement. Defaults to `True`.

    Returns:
        list[str]: Split label (`"train"`, `"val"`, `"test"`, or `"excluded"`) aligned 1-to-1
            with `rows`.
    """
    n = len(rows)
    if n == 0:
        return []
    if min_groups_per_pair < 0:
        raise ValueError(f"min_groups_per_pair must be >= 0, got {min_groups_per_pair}")
    if min_clips_per_pair < 0:
        raise ValueError(f"min_clips_per_pair must be >= 0, got {min_clips_per_pair}")

    ratios = _validate_ratios(train_ratio, val_ratio, test_ratio)
    active_splits = [s for s in VALID_SPLITS if ratios[s] > 0.0]

    # First pass: compute pair & group membership across all rows to determine exclusions
    row_pairs: List[Tuple[str, str]] = []
    row_gkeys: List[str] = []
    raw_pair_clips: Counter[Tuple[str, str]] = Counter()
    raw_pair_groups: Dict[Tuple[str, str], Set[str]] = defaultdict(set)

    for idx, row in enumerate(rows):
        pair = ((row.get(species_col) or "").strip(), (row.get(calltype_col) or "").strip())
        gkey = (
            resolve_group_key(row, group_col=group_col) or f"__row_{idx}"
            if group_by_source
            else f"__row_{idx}"
        )
        row_pairs.append(pair)
        row_gkeys.append(gkey)
        raw_pair_clips[pair] += 1
        raw_pair_groups[pair].add(gkey)

    excluded_pairs = _normalize_exclude_pairs(exclude_pairs)
    for pair in raw_pair_clips:
        if min_groups_per_pair > 0 and len(raw_pair_groups[pair]) < min_groups_per_pair:
            excluded_pairs.add(pair)
        if min_clips_per_pair > 0 and raw_pair_clips[pair] < min_clips_per_pair:
            excluded_pairs.add(pair)

    assignments = [""] * n
    groups: Dict[str, List[int]] = defaultdict(list)
    pair_total_clips: Counter[Tuple[str, str]] = Counter()
    active_count = 0

    for idx in range(n):
        pair = row_pairs[idx]
        if pair in excluded_pairs:
            assignments[idx] = EXCLUDED_SPLIT
            continue
        active_count += 1
        pair_total_clips[pair] += 1
        groups[row_gkeys[idx]].append(idx)

    if active_count == 0:
        return assignments
    if len(active_splits) == 1:
        for idx in range(n):
            if assignments[idx] != EXCLUDED_SPLIT:
                assignments[idx] = active_splits[0]
        return assignments

    group_pair_counts: Dict[str, Counter[Tuple[str, str]]] = {}
    group_sizes: Dict[str, int] = {}
    pair_group_counts: Counter[Tuple[str, str]] = Counter()
    for gkey, indices in groups.items():
        counts = Counter(row_pairs[i] for i in indices)
        group_pair_counts[gkey] = counts
        group_sizes[gkey] = len(indices)
        for pair in counts:
            pair_group_counts[pair] += 1

    # Assign each active group a primary stratum = its rarest active (species, calltype) pair
    strata_groups: Dict[Tuple[str, str], List[str]] = defaultdict(list)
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

    global_targets = {s: float(active_count) * ratios[s] for s in active_splits}
    pair_targets: Dict[Tuple[str, str], Dict[str, float]] = {
        p: {s: cnt * ratios[s] for s in active_splits}
        for p, cnt in pair_total_clips.items()
    }
    split_priority = {s: i for i, s in enumerate(VALID_SPLITS)}

    best_loss = float("inf")
    best_group_assignment: Optional[Dict[str, str]] = None
    restarts = max(1, int(n_restarts))

    for r in range(restarts):
        rng = random.Random(seed + r * 1009)
        cand_assign, cand_global, cand_pair = _greedy_assign(
            ordered_strata=ordered_strata,
            strata_groups=strata_groups,
            group_pair_counts=group_pair_counts,
            group_sizes=group_sizes,
            pair_targets=pair_targets,
            global_targets=global_targets,
            active_splits=active_splits,
            split_priority=split_priority,
            rng=rng,
            jitter=0.0 if r == 0 else 0.25,
        )
        if local_search:
            loss = _refine_local_search(
                cand_assign,
                cand_global,
                cand_pair,
                ordered_strata=ordered_strata,
                strata_groups=strata_groups,
                group_pair_counts=group_pair_counts,
                group_sizes=group_sizes,
                pair_targets=pair_targets,
                pair_group_counts=pair_group_counts,
                global_targets=global_targets,
                active_splits=active_splits,
            )
        else:
            loss = _global_objective(
                cand_pair, pair_targets, pair_group_counts, cand_global, global_targets, active_splits
            )

        if loss + 1e-12 < best_loss:
            best_loss = loss
            best_group_assignment = cand_assign

    assert best_group_assignment is not None
    for gkey, chosen in best_group_assignment.items():
        for idx in groups[gkey]:
            assignments[idx] = chosen

    return assignments


def compute_manifest_sha256(manifest_path: PathLike) -> str:
    """Return the hex SHA-256 checksum of a split manifest CSV."""
    h = hashlib.sha256()
    with open(Path(manifest_path), "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_split_manifest(
    index_csv: PathLike,
    manifest_csv: PathLike,
    *,
    csv_delimiter: str = ";",
    write_sha256: bool = True,
) -> Tuple[Path, str]:
    """Export a lightweight canonical split manifest (`clip_id -> split`) and SHA-256 checksum."""
    src = Path(index_csv)
    dst = Path(manifest_csv)
    with open(src, newline="") as f:
        reader = csv.DictReader(f, delimiter=csv_delimiter)
        if reader.fieldnames is None or "split" not in reader.fieldnames:
            raise KeyError(f"{src} has no 'split' column to export.")
        rows = list(reader)

    manifest_rows: List[Dict[str, str]] = []
    seen_ids: Set[str] = set()
    for row in rows:
        cid = resolve_clip_id(row)
        if not cid:
            continue
        if cid in seen_ids:
            raise ValueError(f"Duplicate clip_id {cid!r} found in {src}")
        seen_ids.add(cid)
        manifest_rows.append(
            {
                "clip_id": cid,
                "path": resolve_row_path(row) or "",
                "species": (row.get("species") or "").strip(),
                "calltype": (row.get("calltype") or "").strip(),
                "source_file": (row.get("source_file") or "").strip(),
                "raw_file": (row.get("raw_file") or "").strip(),
                "split": (row.get("split") or "").strip().lower(),
            }
        )

    manifest_rows.sort(key=lambda r: r["clip_id"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(_MANIFEST_FIELDS), delimiter=csv_delimiter)
        writer.writeheader()
        writer.writerows(manifest_rows)

    digest = compute_manifest_sha256(dst)
    if write_sha256:
        sha_path = dst.with_suffix(dst.suffix + ".sha256")
        sha_path.write_text(f"{digest}  {dst.name}\n", encoding="utf-8")

    print(f"Exported canonical split manifest ({len(manifest_rows)} clips) -> {dst}")
    print(f"  SHA-256 : {digest}")
    return dst, digest


def apply_split_manifest(
    manifest_csv: PathLike,
    target_index_csv: PathLike,
    *,
    out_csv: Optional[PathLike] = None,
    csv_delimiter: str = ";",
    strict: bool = True,
) -> Path:
    """Apply a canonical split manifest (`clip_id -> split`) onto another `index.csv`."""
    manifest_path = Path(manifest_csv)
    target_path = Path(target_index_csv)
    dest_path = Path(out_csv) if out_csv is not None else target_path

    with open(manifest_path, newline="") as f:
        manifest_map = {
            resolve_clip_id(r): (r.get("split") or "").strip().lower()
            for r in csv.DictReader(f, delimiter=csv_delimiter)
            if resolve_clip_id(r)
        }

    with open(target_path, newline="") as f:
        reader = csv.DictReader(f, delimiter=csv_delimiter)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV or missing header: {target_path}")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    if "clip_id" not in fieldnames:
        fieldnames.insert(0, "clip_id")
    if "split" not in fieldnames:
        fieldnames.append("split")

    missing: List[str] = []
    updated_rows: List[Dict[str, str]] = []
    for row in rows:
        cid = resolve_clip_id(row)
        out_row = dict(row)
        out_row["clip_id"] = cid
        if cid in manifest_map:
            out_row["split"] = manifest_map[cid]
        else:
            missing.append(cid)
            out_row["split"] = (row.get("split") or "").strip().lower()
        updated_rows.append(out_row)

    if strict and missing:
        raise KeyError(
            f"{len(missing)} clips in {target_path} were not found in manifest {manifest_path} "
            f"(first 5: {missing[:5]})"
        )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=csv_delimiter)
        writer.writeheader()
        writer.writerows(updated_rows)

    print(f"Synced {len(updated_rows)} rows from {manifest_path.name} -> {dest_path}")
    return dest_path


def sync_splits_across_dirs(
    canonical_source: PathLike,
    target_dirs: Sequence[PathLike],
    *,
    manifest_csv: Optional[PathLike] = None,
    csv_delimiter: str = ";",
    strict: bool = True,
) -> Tuple[Optional[Path], List[Path]]:
    """Export/use a canonical split manifest and synchronize splits across multiple clip folders."""
    src_path = Path(canonical_source)
    src_csv = src_path / "index.csv" if src_path.is_dir() else src_path

    if manifest_csv is not None:
        manifest_path, _ = export_split_manifest(
            src_csv, manifest_csv, csv_delimiter=csv_delimiter, write_sha256=True
        )
    else:
        manifest_path = src_csv

    synced: List[Path] = []
    for target in target_dirs:
        tpath = Path(target)
        tcsv = tpath / "index.csv" if tpath.is_dir() else tpath
        if not tcsv.exists():
            if strict:
                raise FileNotFoundError(f"Target index.csv not found: {tcsv}")
            continue
        if tcsv.resolve() == src_csv.resolve():
            continue
        synced.append(
            apply_split_manifest(
                manifest_path, tcsv, csv_delimiter=csv_delimiter, strict=strict
            )
        )
    return (manifest_path if manifest_csv is not None else None), synced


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
    exclude_pairs: Optional[Iterable[Sequence[str]]] = None,
    min_groups_per_pair: int = 0,
    min_clips_per_pair: int = 0,
    n_restarts: int = 32,
    local_search: bool = True,
    manifest_csv: Optional[PathLike] = None,
    sync_dirs: Optional[Sequence[PathLike]] = None,
    check_files_exist: bool = True,
    overwrite: bool = False,
    csv_delimiter: str = ";",
) -> Path:
    """Add or update a deterministic `split` column (`train`/`val`/`test`/`excluded`) in `index.csv`.

    Populates a stable `clip_id` column if missing, optionally exports a versioned canonical
    manifest + SHA-256 checksum (`manifest_csv`), and optionally synchronizes the exact same
    splits across sibling clip directories (`sync_dirs`).

    Args:
        clips_dir: Directory containing `index.csv` and audio clips. Required if `index_csv` is omitted.
        index_csv: Explicit path to `index.csv` (defaults to `Path(clips_dir) / "index.csv"`).
        out_csv: Output CSV path (defaults to updating `index_csv` in-place).
        train_ratio: Target fraction of active clips in `train`. Defaults to `0.70`.
        val_ratio: Target fraction of active clips in `val`. Defaults to `0.15`.
        test_ratio: Target fraction of active clips in `test`. Defaults to `0.15`.
        seed: Random seed for reproducible splitting. Defaults to `42`.
        group_by_source: Keep all clips sharing the same group key in one split. Defaults to `True`.
        group_col: Optional column name to group by (e.g., `"source_file"` or `"raw_file"`).
        exclude_pairs: Optional `(species, calltype)` pairs to mark `split="excluded"`.
        min_groups_per_pair: Mark pairs with fewer than N recording groups as `"excluded"` (`0` disables).
        min_clips_per_pair: Mark pairs with fewer than N clips as `"excluded"` (`0` disables).
        n_restarts: Number of seeded multi-start restarts for the split solver. Defaults to `32`.
        local_search: Refine group assignments with deterministic move/swap search. Defaults to `True`.
        manifest_csv: Optional path to write the canonical split manifest + `.sha256` sidecar.
        sync_dirs: Optional sibling clip directories whose `index.csv` files receive the same splits.
        check_files_exist: Only assign splits to rows whose `.wav` file exists on disk. Defaults to `True`.
        overwrite: Allow overwriting an existing populated `split` column in-place. Defaults to `False`.
        csv_delimiter: CSV field delimiter. Defaults to `";"`.

    Returns:
        Path: Path to the written `index.csv`.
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
        ct = (row.get("calltype") or "").strip()
        if not is_valid_label((sp, ct), "both"):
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
        exclude_pairs=exclude_pairs,
        min_groups_per_pair=min_groups_per_pair,
        min_clips_per_pair=min_clips_per_pair,
        n_restarts=n_restarts,
        local_search=local_search,
    )

    all_splits = [""] * len(rows)
    for row_idx, sp_name in zip(valid_indices, valid_splits):
        all_splits[row_idx] = sp_name

    if "clip_id" not in fieldnames:
        fieldnames.insert(0, "clip_id")
    if "split" not in fieldnames:
        fieldnames.append("split")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=csv_delimiter)
        writer.writeheader()
        for row, sp_name in zip(rows, all_splits):
            out_row = dict(row)
            out_row["clip_id"] = resolve_clip_id(row)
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

    if manifest_csv is not None or sync_dirs:
        sync_splits_across_dirs(
            dest_path,
            target_dirs=list(sync_dirs or ()),
            manifest_csv=manifest_csv,
            csv_delimiter=csv_delimiter,
        )

    return dest_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Assign deterministic grouped & stratified train/val/test splits in index.csv"
    )
    parser.add_argument(
        "--clips_dir",
        type=str,
        default="data/clips_mixit",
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
        "--exclude_pairs",
        nargs="*",
        default=None,
        help="Optional 'Species/CallType' pairs to mark as split='excluded'",
    )
    parser.add_argument(
        "--min_groups_per_pair",
        type=int,
        default=0,
        help="Exclude pairs with fewer than N distinct recording groups (e.g., 3)",
    )
    parser.add_argument(
        "--min_clips_per_pair",
        type=int,
        default=0,
        help="Exclude pairs with fewer than N total clips (0 disables)",
    )
    parser.add_argument(
        "--n_restarts",
        type=int,
        default=32,
        help="Number of multi-start greedy restarts (default: 32)",
    )
    parser.add_argument(
        "--no_local_search",
        action="store_true",
        help="Disable local move/swap refinement after multi-start greedy assignment",
    )
    parser.add_argument(
        "--manifest_csv",
        type=str,
        default=None,
        help="Optional path to export canonical split manifest + SHA-256 checksum",
    )
    parser.add_argument(
        "--sync_dirs",
        nargs="*",
        default=None,
        help="Optional sibling clip directories to sync with the exact same splits",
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
        exclude_pairs=args.exclude_pairs,
        min_groups_per_pair=args.min_groups_per_pair,
        min_clips_per_pair=args.min_clips_per_pair,
        n_restarts=args.n_restarts,
        local_search=not args.no_local_search,
        manifest_csv=args.manifest_csv,
        sync_dirs=args.sync_dirs,
        check_files_exist=not args.skip_file_check,
        overwrite=args.overwrite,
    )
