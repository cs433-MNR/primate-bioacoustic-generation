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

    When `min_pair_count > 0`, rare `(species, calltype)` pairs whose total count across
    the full cache is below `min_pair_count` are excluded *before* applying `split`, so
    `train`, `val`, and `test` always share the same active set of pairs.

    Args:
        cache_path (PathLike): Path to the `.pt` cache created by `dataset.encode`.
        split (str | None, optional): Optional split filter (`"train"`, `"val"`, or `"test"`).
            If `None`, loads all clips in the cache. Defaults to `None`.
        min_pair_count (int, optional): Minimum total number of clips a `(species, calltype)`
            pair must have in the cache to be kept (`0` keeps all pairs). Defaults to `0`.
        normalize (bool, optional): If `True`, z-score normalizes latents using the cached
            training `mean` and `std`. Set to `False` when fine-tuning pretrained models
            (such as TangoFlux / Stable Audio Open) that expect raw VAE latents.
            Defaults to `True`.
        return_duration (bool, optional): If `True`, `__getitem__` yields a 5-tuple
            `(latent, species, calltype, mask, duration_sec)` instead of a 4-tuple.
            Defaults to `False`.

    Attributes:
        codec_name (str): Name of the codec used to create the cache.
        codec_sr (int): Codec native sample rate in Hz.
        codec_stride (int): Codec downsampling stride in samples per latent frame.
        max_frames (int): Padded latent sequence length.
        mean (torch.Tensor): Per-channel training latent mean `(D_lat,)`.
        std (torch.Tensor): Per-channel training latent std `(D_lat,)`.
        split (str | None): Active split filter.
        min_pair_count (int): Minimum total-cache count threshold applied per pair.
        normalize (bool): Whether latents are z-score normalized.
        return_duration (bool): Whether `__getitem__` includes clip duration in seconds.
        excluded_pairs (list[tuple[int, int]]): Sorted `(species_id, calltype_id)` pairs
            removed by `min_pair_count`.
        latents (torch.Tensor): Latent tensors `(N, max_frames, D_lat)` (normalized or raw).
        masks (torch.Tensor): Boolean valid-frame masks `(N, max_frames)`.
        species (torch.Tensor): Species class indices `(N,)`.
        calltypes (torch.Tensor): Calltype class indices `(N,)`.
        durations (torch.Tensor): Unpadded clip durations in seconds `(N,)`.
        splits (torch.Tensor | None): Split IDs `(N,)` if present in the cache.
    """

    def __init__(
        self,
        cache_path: PathLike,
        split: Optional[str] = None,
        min_pair_count: int = 0,
        normalize: bool = True,
        return_duration: bool = False,
    ):
        if split is not None and split not in SPLIT_TO_ID:
            raise ValueError(
                f"Invalid split {split!r}. Expected one of {VALID_SPLITS} or None."
            )
        if min_pair_count < 0:
            raise ValueError(f"`min_pair_count` must be >= 0, got {min_pair_count}.")

        data = torch.load(Path(cache_path), map_location="cpu", weights_only=True) # previously built with encode_dataset in encode.py
        self.codec_name = data["codec"]
        self.codec_sr = int(data["codec_sr"])
        self.codec_stride = int(data["codec_stride"])
        self.codec_kwargs = dict(data.get("codec_kwargs", {}))
        self.max_frames = int(data["max_frames"])
        self.mean = data["mean"]
        self.std = data["std"]
        self.split = split
        self.min_pair_count = int(min_pair_count)
        self.normalize = bool(normalize)
        self.return_duration = bool(return_duration)

        raw_latents = data["latents"]
        latents = (raw_latents - self.mean) / self.std if self.normalize else raw_latents # (N, max_frames, D_lat)
        masks = data["masks"]
        species = data["species"]
        calltypes = data["calltypes"]
        splits = data.get("splits", None)
        orig_num_samples = data.get("orig_num_samples", None)
        if orig_num_samples is not None:
            durations = orig_num_samples.float() / float(self.codec_sr)
        else:
            durations = masks.sum(dim=1).float() * float(self.codec_stride) / float(self.codec_sr)

        keep = torch.ones(len(latents), dtype=torch.bool) # will act as a mask on the latents (N,)

        self.excluded_pairs: list[tuple[int, int]] = []
        if self.min_pair_count > 0:
            all_pairs = list(zip(species.tolist(), calltypes.tolist()))
            total_counts = Counter(all_pairs)
            self.excluded_pairs = sorted(pair for pair, cnt in total_counts.items() if cnt < self.min_pair_count)
            pair_keep = torch.tensor([total_counts[p] >= self.min_pair_count for p in all_pairs], dtype=torch.bool,) # mask
            keep &= pair_keep #(N, )

        if split is not None:
            if splits is None:
                raise KeyError(f"Cache {cache_path} does not contain a 'splits' tensor. Re-run `src/dataset/encode.py` to generate a split-aware cache.")
            keep &= (splits == SPLIT_TO_ID[split]) # keep only the requested split

        if not keep.any():
            raise ValueError(f"No clips remaining in {cache_path} after filtering (split={split!r}, min_pair_count={self.min_pair_count}).")

        self.latents = latents[keep]
        self.masks = masks[keep]
        self.species = species[keep]
        self.calltypes = calltypes[keep]
        self.durations = durations[keep]
        self.splits = splits[keep] if splits is not None else None

    def __len__(self) -> int:
        return len(self.latents)

    def __getitem__(self, index: int):
        if self.return_duration:
            return (
                self.latents[index],
                self.species[index],
                self.calltypes[index],
                self.masks[index],
                self.durations[index],
            )
        return self.latents[index], self.species[index], self.calltypes[index], self.masks[index]

    def median_frames_for_pair(self, species_id: int, calltype_id: int) -> int:
        """Return the median valid latent frame count for `(species_id, calltype_id)` in this dataset."""
        pair_mask = (self.species == int(species_id)) & (self.calltypes == int(calltype_id))
        if pair_mask.any():
            lengths = self.masks[pair_mask].sum(dim=1)
        else:
            lengths = self.masks.sum(dim=1)
        med = int(torch.median(lengths.float()).round().item())
        return max(1, min(self.max_frames, med))

    def median_duration_for_pair(self, species_id: int, calltype_id: int) -> float:
        """Return the median unpadded clip duration in seconds for `(species_id, calltype_id)`."""
        pair_mask = (self.species == int(species_id)) & (self.calltypes == int(calltype_id))
        durs = self.durations[pair_mask] if pair_mask.any() else self.durations
        max_sec = float(self.max_frames * self.codec_stride) / float(self.codec_sr)
        med = float(torch.median(durs.float()).item())
        return max(0.05, min(max_sec, med))


def make_balanced_loader(
    dataset: CachedLatentDataset,
    batch_size: int,
    num_workers: int = 2,
    pin_memory: bool = True,
    min_count: int = 10,
    alpha: float = 0.5,
    exclude_below: int = 0,
) -> DataLoader:
    """Build a training DataLoader with tempered power-law sampling over `(species, calltype)`.

    Each clip from a `(species, calltype)` pair with count `c` receives sampling weight
    `1 / (max(c, min_count) ** alpha)`, preventing ultra-rare pairs from being oversampled
    to the point of exact memorization while still boosting mid/tail classes.

    - `alpha = 0.0`: natural / instance-balanced sampling (every clip equally likely).
    - `alpha = 0.5`: square-root tempered sampling (default).
    - `alpha = 1.0` (with `min_count = 1`): full inverse-frequency class-balanced sampling.

    Pairs with `c < exclude_below` in `dataset` are assigned weight `0.0` and never sampled.
    For consistent filtering across `train`/`val`/`test`, prefer `min_pair_count` on
    `CachedLatentDataset`.

    Args:
        dataset (CachedLatentDataset): Training dataset of cached primate latents.
        batch_size (int): Batch size.
        num_workers (int, optional): DataLoader worker count. Defaults to `2`.
        pin_memory (bool, optional): Pin memory for faster GPU transfer. Defaults to `True`.
        min_count (int, optional): Minimum count floor in the weighting denominator to cap
            the repeat multiplier of very small pairs. Defaults to `10`.
        alpha (float, optional): Tempering exponent in `[0.0, 1.0]`. Defaults to `0.5`.
        exclude_below (int, optional): Exclude pairs with fewer than `exclude_below` clips
            in `dataset` by assigning weight `0.0` (`0` keeps all pairs). Defaults to `0`.

    Returns:
        DataLoader: Tempered class-balanced PyTorch DataLoader.
    """
    if min_count < 1:
        raise ValueError(f"`min_count` must be >= 1, got {min_count}.")
    if alpha < 0.0:
        raise ValueError(f"`alpha` must be >= 0.0, got {alpha}.")
    if exclude_below < 0:
        raise ValueError(f"`exclude_below` must be >= 0, got {exclude_below}.")

    pairs = list(zip(dataset.species.tolist(), dataset.calltypes.tolist()))
    counts = Counter(pairs)
    weights = [0.0 if counts[p] < exclude_below else 1.0 / (max(counts[p], min_count) ** alpha) for p in pairs] # sample weight dataset with cap
    n_active = sum(1 for w in weights if w > 0.0) # check if there is at least one. 
    if n_active == 0:
        raise ValueError(f"All clips were excluded by `exclude_below={exclude_below}`")

    sampler = WeightedRandomSampler(weights, num_samples=n_active, replacement=True)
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
