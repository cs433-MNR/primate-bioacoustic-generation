"""Waveform-level clip datasets shared by the pretrained-model fine-tuning modules.

F5-TTS (mel spectrograms) and VampNet (LAC codec tokens) cannot use the Oobleck / EnCodec /
DAC latent caches, so they read the extracted clips directly. Clip selection and splits go
through `dataset.encode._collect_valid_clips`, the exact function that builds the latent
caches, so every model in the repo sees the same `train` / `val` / `test` clips.
"""

import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from utils.audio import load_audio
from utils.labels import get_label_names
from utils.types import PathLike


@dataclass(frozen=True)
class ClipItem:
    """One extracted call clip from a `clips_*/index.csv`."""

    path: Path
    species: str
    calltype: str
    split: str
    rel_path: str
    clip_id: str

    @property
    def pair(self) -> Tuple[str, str]:
        return (self.species, self.calltype)


def label_ids(species: str, calltype: str) -> Tuple[int, int]:
    """`(species_id, calltype_id)` in the canonical `CLASSES` / `CALL_TYPES` order."""
    sp_names, ct_names = get_label_names("both")
    return sp_names.index(species), ct_names.index(calltype)


def load_clip_items(
    clips_dir: PathLike,
    splits: Optional[Sequence[str]] = ("train",),
    min_pair_count: int = 0,
) -> List[ClipItem]:
    """Read `clips_dir/index.csv` exactly like `dataset.encode` does and filter by split.

    Args:
        clips_dir: Extracted clips folder (e.g. `data/clips_mixit`) containing `index.csv`.
        splits: Splits to keep (`None` keeps all of `train`/`val`/`test`).
        min_pair_count: Drop `(species, calltype)` pairs with fewer clips than this across all
            splits (same semantics as `CachedLatentDataset(min_pair_count=...)`).
    """
    from dataset.encode import _collect_valid_clips

    clips_dir = Path(clips_dir)
    if not (clips_dir / "index.csv").exists():
        raise FileNotFoundError(
            f"{clips_dir / 'index.csv'} not found. Run `uv run primate-extract` / `uv run primate-mixit` first."
        )
    rows = _collect_valid_clips(clips_dir)
    items = [ClipItem(p, sp, ct, s, rel, cid) for (p, sp, ct, s, rel, cid) in rows]
    if min_pair_count > 0:
        counts = Counter(it.pair for it in items)
        items = [it for it in items if counts[it.pair] >= min_pair_count]
    if splits is not None:
        keep = set(splits)
        items = [it for it in items if it.split in keep]
    return items


def balanced_weights(items: Sequence[ClipItem], min_count: int = 10, alpha: float = 0.5) -> List[float]:
    """Tempered class-balanced weights `1 / max(c, min_count) ** alpha`, as `make_balanced_loader`."""
    counts = Counter(it.pair for it in items)
    return [1.0 / (max(counts[it.pair], int(min_count)) ** float(alpha)) for it in items]


def make_balanced_sampler(items: Sequence[ClipItem], min_count: int = 10, alpha: float = 0.5) -> WeightedRandomSampler:
    return WeightedRandomSampler(balanced_weights(items, min_count, alpha), num_samples=len(items), replacement=True)


class ClipWaveDataset(Dataset):
    """Mono waveforms of extracted clips at `target_sr`, cached in memory after first load.

    `__getitem__` returns a dict with `wav` `(T,)`, `species_id`, `calltype_id`, `index`.
    Clips longer than `max_sec` are center-cropped (calls are short, this is a safety net).
    """

    def __init__(self, items: Sequence[ClipItem], target_sr: int, max_sec: Optional[float] = None, cache: bool = True):
        self.items = list(items)
        self.target_sr = int(target_sr)
        self.max_len = int(round(max_sec * target_sr)) if max_sec else None
        self.cache = cache
        self._cache: Dict[int, torch.Tensor] = {}
        self.ids = [label_ids(it.species, it.calltype) for it in self.items]

    def __len__(self) -> int:
        return len(self.items)

    def load(self, i: int) -> torch.Tensor:
        if i in self._cache:
            return self._cache[i]
        wav, _ = load_audio(self.items[i].path, target_sr=self.target_sr, target_channels=1, ndim=1)
        wav = wav.float()
        if self.max_len is not None and wav.shape[-1] > self.max_len:
            start = (wav.shape[-1] - self.max_len) // 2
            wav = wav[start : start + self.max_len]
        if self.cache:
            self._cache[i] = wav
        return wav

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        sp, ct = self.ids[i]
        return {"wav": self.load(i), "species_id": sp, "calltype_id": ct, "index": i}

    def durations(self) -> List[float]:
        return [self.load(i).shape[-1] / self.target_sr for i in range(len(self))]


def pad_collate(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Right-pad waveforms with zeros; returns `wav (B, T)`, `lengths (B,)` and label ids."""
    lengths = torch.tensor([b["wav"].shape[-1] for b in batch], dtype=torch.long)
    wav = torch.zeros(len(batch), int(lengths.max()))
    for i, b in enumerate(batch):
        wav[i, : b["wav"].shape[-1]] = b["wav"]
    return {
        "wav": wav,
        "lengths": lengths,
        "species_id": torch.tensor([b["species_id"] for b in batch], dtype=torch.long),
        "calltype_id": torch.tensor([b["calltype_id"] for b in batch], dtype=torch.long),
        "index": torch.tensor([b["index"] for b in batch], dtype=torch.long),
    }


def durations_by_pair(dataset: ClipWaveDataset) -> Dict[Tuple[str, str], List[float]]:
    """Real clip durations (s) grouped by `(species, calltype)`."""
    out: Dict[Tuple[str, str], List[float]] = {}
    for i, it in enumerate(dataset.items):
        out.setdefault(it.pair, []).append(dataset.load(i).shape[-1] / dataset.target_sr)
    return out


def items_by_pair(items: Sequence[ClipItem]) -> Dict[Tuple[str, str], List[int]]:
    out: Dict[Tuple[str, str], List[int]] = {}
    for i, it in enumerate(items):
        out.setdefault(it.pair, []).append(i)
    return out


def pick_durations(
    durations: Dict[Tuple[str, str], List[float]], pair: Tuple[str, str], n: int, rng: random.Random, fallback: float
) -> List[float]:
    pool = durations.get(pair) or [fallback]
    return [rng.choice(pool) for _ in range(n)]
