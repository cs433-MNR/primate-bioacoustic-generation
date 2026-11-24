"""PyTorch Dataset and DataLoaders for precomputed codec latents."""

from collections import Counter
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from utils.types import PathLike

from .split import SPLIT_TO_ID, VALID_SPLITS


class CachedLatentDataset(Dataset):
    """Dataset serving z-score normalized precomputed codec latents and metadata.

    Normalization uses the training-split `mean` and `std` stored in the `.pt` cache,
    preventing validation/test leakage even when loading `split="val"` or `split="test"`.

    Args:
        cache_path (PathLike): Path to the `.pt` cache created by `dataset.encode`.
        split (str | None, optional): Optional split filter (`"train"`, `"val"`, or `"test"`).
            If `None`, loads all clips in the cache. Defaults to `None`.
    """

    def __init__(self, cache_path: PathLike, split: Optional[str] = None):
        if split is not None and split not in SPLIT_TO_ID:
            raise ValueError(
                f"Invalid split {split!r}. Expected one of {VALID_SPLITS} or None."
            )

        data = torch.load(Path(cache_path), map_location="cpu", weights_only=True)
        self.codec_name = data["codec"]
        self.codec_sr = int(data["codec_sr"])
        self.codec_stride = int(data["codec_stride"])
        self.max_frames = int(data["max_frames"])
        self.mean = data["mean"]
        self.std = data["std"]
        self.split = split

        latents = (data["latents"] - self.mean) / self.std
        masks = data["masks"]
        species = data["species"]
        call_types = data["call_types"]
        splits = data.get("splits", None)

        if split is not None:
            if splits is None:
                raise KeyError(
                    f"Cache {cache_path} does not contain a 'splits' tensor. "
                    "Re-run `src/dataset/encode.py` to generate a split-aware cache."
                )
            keep = splits == SPLIT_TO_ID[split]
            latents = latents[keep]
            masks = masks[keep]
            species = species[keep]
            call_types = call_types[keep]
            splits = splits[keep]

        self.latents = latents
        self.masks = masks
        self.species = species
        self.call_types = call_types
        self.splits = splits

    def __len__(self) -> int:
        return len(self.latents)

    def __getitem__(self, index: int):
        return self.latents[index], self.species[index], self.call_types[index], self.masks[index]


def make_balanced_loader(
    dataset: CachedLatentDataset,
    batch_size: int,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> DataLoader:
    """Build a training DataLoader with inverse-frequency sampling over `(species, call_type)`.

    Args:
        dataset (CachedLatentDataset): Training dataset of cached primate latents.
        batch_size (int): Batch size.
        num_workers (int, optional): DataLoader worker count. Defaults to 2.
        pin_memory (bool, optional): Pin memory for faster GPU transfer. Defaults to True.

    Returns:
        DataLoader: Class-balanced PyTorch DataLoader.
    """
    pairs = list(zip(dataset.species.tolist(), dataset.call_types.tolist()))
    counts = Counter(pairs)
    weights = [1.0 / counts[p] for p in pairs] # TODO: implement tempered power-law sampling and a cap
    sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def make_eval_loader(
    dataset: CachedLatentDataset,
    batch_size: int,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> DataLoader:
    """Build a sequential, non-resampled DataLoader for validation or testing.

    Every clip in `dataset` is evaluated exactly once in deterministic order.

    Args:
        dataset (CachedLatentDataset): Validation or test dataset of cached latents.
        batch_size (int): Batch size.
        num_workers (int, optional): DataLoader worker count. Defaults to 2.
        pin_memory (bool, optional): Pin memory for faster GPU transfer. Defaults to True.

    Returns:
        DataLoader: Deterministic sequential PyTorch DataLoader.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
