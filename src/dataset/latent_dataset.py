"""PyTorch Dataset and balanced DataLoader for precomputed codec latents."""

from collections import Counter
from pathlib import Path
from typing import Union

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


class CachedLatentDataset(Dataset):
    """Dataset serving z-score normalized precomputed codec latents and metadata.

    Args:
        cache_path (str | Path): Path to the `.pt` cache created by `dataset.encode`.
    """

    def __init__(self, cache_path: Union[str, Path]):
        data = torch.load(Path(cache_path), map_location="cpu", weights_only=True)
        self.codec_name = data["codec"]
        self.codec_sr = int(data["codec_sr"])
        self.codec_stride = int(data["codec_stride"])
        self.max_frames = int(data["max_frames"])
        self.mean = data["mean"]
        self.std = data["std"]
        self.latents = (data["latents"] - self.mean) / self.std
        self.masks = data["masks"]
        self.species = data["species"]
        self.call_types = data["call_types"]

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
    """Build a DataLoader with inverse-frequency sampling over `(species, call_type)` pairs.

    Args:
        dataset (CachedLatentDataset): Dataset of cached primate latents.
        batch_size (int): Batch size.
        num_workers (int, optional): DataLoader worker count. Defaults to 2.
        pin_memory (bool, optional): Pin memory for faster GPU transfer. Defaults to True.

    Returns:
        DataLoader: Class-balanced PyTorch DataLoader.
    """
    pairs = list(zip(dataset.species.tolist(), dataset.call_types.tolist()))
    counts = Counter(pairs)
    weights = [1.0 / counts[p] for p in pairs]
    sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
