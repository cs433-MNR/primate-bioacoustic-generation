"""PyTorch Dataset and DataLoaders for precomputed codec latents."""

from collections import Counter
import math
from pathlib import Path
from typing import Iterator, Optional

import torch
from torch.utils.data import DataLoader, Dataset, Sampler, WeightedRandomSampler
from torch.utils.data._utils.collate import default_collate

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
        repa_cache (PathLike | None, optional): Optional path to a `.pt` bioacoustic teacher
            embedding cache built by `src/dataset/encode_repa.py`. When provided, validates
            1-to-1 `clip_ids` alignment with `cache_path` and appends the clip's teacher
            embedding `(max_frames, D_repa)` or `(D_repa,)` as the final item returned by
            `__getitem__`. Defaults to `None`.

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
        repa_cache: Optional[PathLike] = None,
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

        repa_embeddings: Optional[torch.Tensor] = None
        self.repa_dim: Optional[int] = None
        self.repa_mode: Optional[str] = None
        self.repa_encoder: Optional[str] = None
        if repa_cache is not None:
            repa_data = torch.load(Path(repa_cache), map_location="cpu", weights_only=True)
            repa_emb = repa_data["embeddings"]
            if len(repa_emb) != len(latents):
                raise ValueError(
                    f"REPA cache {repa_cache} has {len(repa_emb)} clips, "
                    f"but latent cache {cache_path} has {len(latents)} clips."
                )
            lat_ids = data.get("clip_ids", None)
            repa_ids = repa_data.get("clip_ids", None)
            if lat_ids is not None and repa_ids is not None and list(lat_ids) != list(repa_ids):
                raise ValueError(
                    f"REPA cache {repa_cache} clip_ids do not match latent cache {cache_path}. "
                    "Re-run `src/dataset/encode_repa.py --latent_cache ...`."
                )
            if repa_emb.ndim == 3 and repa_emb.shape[1] != self.max_frames:
                raise ValueError(
                    f"Frame-level REPA cache has T={repa_emb.shape[1]}, expected max_frames={self.max_frames}."
                )
            repa_embeddings = repa_emb
            self.repa_dim = int(repa_data.get("embed_dim", repa_emb.shape[-1]))
            self.repa_mode = str(repa_data.get("mode", "frame" if repa_emb.ndim == 3 else "clip"))
            self.repa_encoder = str(repa_data.get("encoder", "unknown"))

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
        self.repa_embeddings = repa_embeddings[keep] if repa_embeddings is not None else None

    def __len__(self) -> int:
        return len(self.latents)

    def __getitem__(self, index: int):
        items = [
            self.latents[index],
            self.species[index],
            self.calltypes[index],
            self.masks[index],
        ]
        if self.return_duration:
            items.append(self.durations[index])
        if self.repa_embeddings is not None:
            items.append(self.repa_embeddings[index])
        return tuple(items)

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


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Class-balanced megabatch length-bucketing batch sampler.

    Each epoch:
    1. Draws `num_samples` indices using tempered class-balanced weights (`torch.multinomial`
       with replacement), preserving exact `(species, calltype)` sampling probabilities.
    2. Groups indices into megabatches of `batch_size * pool_mult`, sorts each megabatch by
       valid latent length (with mild random jitter to vary batch pairings across epochs),
       and slices into mini-batches of `batch_size`.
    3. Randomly shuffles the order of mini-batches so short and long batches are interleaved.

    Paired with `make_trim_pad_collate`, this eliminates 60–80% of wasted attention compute
    on padded frames (e.g., 1–3s calls inside a 10s Oobleck cache).
    """

    def __init__(
        self,
        lengths: torch.Tensor,
        weights: list[float],
        batch_size: int,
        num_samples: int,
        pool_mult: int = 8,
        length_jitter: float = 0.05,
        drop_last: bool = False,
    ):
        if batch_size < 1:
            raise ValueError(f"`batch_size` must be >= 1, got {batch_size}.")
        if pool_mult < 1:
            raise ValueError(f"`pool_mult` must be >= 1, got {pool_mult}.")
        self.lengths = lengths.detach().cpu().float()
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.batch_size = int(batch_size)
        self.num_samples = int(num_samples)
        self.pool_mult = int(pool_mult)
        self.length_jitter = float(length_jitter)
        self.drop_last = bool(drop_last)

    def __len__(self) -> int:
        if self.drop_last:
            return self.num_samples // self.batch_size
        return math.ceil(self.num_samples / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        drawn = torch.multinomial(self.weights, self.num_samples, replacement=True)
        pool_size = self.batch_size * self.pool_mult
        batches: list[list[int]] = []

        for start in range(0, self.num_samples, pool_size):
            pool = drawn[start : start + pool_size]
            pool_lens = self.lengths[pool]
            if self.length_jitter > 0.0:
                noise = 1.0 + (torch.rand_like(pool_lens) * 2.0 - 1.0) * self.length_jitter
                sort_keys = pool_lens * noise
            else:
                sort_keys = pool_lens
            order = torch.argsort(sort_keys)
            sorted_pool = pool[order].tolist()
            for b_start in range(0, len(sorted_pool), self.batch_size):
                batch = sorted_pool[b_start : b_start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                batches.append(batch)

        perm = torch.randperm(len(batches)).tolist()
        for idx in perm:
            yield batches[idx]


def make_trim_pad_collate(pad_multiple: int = 8):
    """Build a DataLoader `collate_fn` that trims trailing padding to each batch's max valid length.

    Expects items of shape `(latent, species, calltype, mask, ...)` where `latent` has shape
    `(T, D_lat)` and `mask` has shape `(T,)`. Any extra 3D temporal tensor (such as frame-level
    REPA embeddings `(T, D_repa)`) is trimmed along axis 1 to the same `T_trim`.

    Args:
        pad_multiple (int, optional): Round `T_trim` up to a multiple of this value (clamped to
            the full sequence length `T`) for GPU/MPS kernel efficiency. Use `1` for exact trim.
            Defaults to `8`.
    """
    mult = max(1, int(pad_multiple))

    def _collate(batch):
        collated = list(default_collate(batch))
        latents = collated[0]  # (B, T, D_lat)
        masks = collated[3]    # (B, T)
        max_t = int(masks.shape[1])
        max_valid = max(1, int(masks.sum(dim=1).max().item()))
        t_trim = min(max_t, math.ceil(max_valid / mult) * mult)
        if t_trim < max_t:
            collated[0] = latents[:, :t_trim].contiguous()
            collated[3] = masks[:, :t_trim].contiguous()
            for i in range(4, len(collated)):
                t_extra = collated[i]
                if isinstance(t_extra, torch.Tensor) and t_extra.ndim == 3 and t_extra.shape[1] == max_t:
                    collated[i] = t_extra[:, :t_trim].contiguous()
        return tuple(collated)

    return _collate


def make_balanced_loader(
    dataset: CachedLatentDataset,
    batch_size: int,
    num_workers: int = 2,
    pin_memory: bool = True,
    min_count: int = 10,
    alpha: float = 0.5,
    exclude_below: int = 0,
    balance_mode: str = "pair",
    length_bucketed: bool = False,
    bucket_pool_mult: int = 8,
    trim_pad: Optional[bool] = None,
    pad_multiple: int = 8,
) -> DataLoader:
    """Build a training DataLoader with tempered power-law sampling over `(species, calltype)`.

    Supports two balancing modes (`balance_mode`):
    - `"pair"` *(default, legacy)*: Each clip from a `(species, calltype)` pair with count `c`
      receives sampling weight `1 / (max(c, min_count) ** alpha)`.
    - `"hierarchical"`: Balances across `calltype` first (assigning calltype `ct` total mass
      `N_ct / (max(N_ct, min_count) ** alpha)`), then distributes each calltype's mass across
      its species proportionally to `c / (max(c, min_count) ** alpha)`. Prevents calltypes that
      appear in many species (e.g., `Alarm` across 6/10 pairs) from dominating >55% of batches.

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
        balance_mode (str, optional): `"pair"` (flat pair weighting) or `"hierarchical"`
            (calltype-first, then species within calltype). Defaults to `"pair"`.
        length_bucketed (bool, optional): If `True`, groups class-balanced samples into
            similar-length batches via `LengthBucketBatchSampler` and trims trailing padding.
            Defaults to `False` (preserves exact legacy behavior).
        bucket_pool_mult (int, optional): Megabatch multiplier (`batch_size * bucket_pool_mult`)
            used for length sorting when `length_bucketed=True`. Defaults to `8`.
        trim_pad (bool | None, optional): Trim each batch to its max valid frame count.
            Defaults to `True` when `length_bucketed=True`, `False` otherwise.
        pad_multiple (int, optional): Multiple to round trimmed sequence lengths up to.
            Defaults to `8`.

    Returns:
        DataLoader: Tempered class-balanced PyTorch DataLoader.
    """
    if min_count < 1:
        raise ValueError(f"`min_count` must be >= 1, got {min_count}.")
    if alpha < 0.0:
        raise ValueError(f"`alpha` must be >= 0.0, got {alpha}.")
    if exclude_below < 0:
        raise ValueError(f"`exclude_below` must be >= 0, got {exclude_below}.")
    if balance_mode not in ("pair", "hierarchical"):
        raise ValueError(f"Unsupported balance_mode={balance_mode!r}. Expected 'pair' or 'hierarchical'.")

    pairs = list(zip(dataset.species.tolist(), dataset.calltypes.tolist()))
    counts = Counter(pairs)
    if balance_mode == "pair":
        weights = [
            0.0 if counts[p] < exclude_below else 1.0 / (max(counts[p], min_count) ** alpha)
            for p in pairs
        ]
    else:
        active_counts = {p: c for p, c in counts.items() if c >= exclude_below}
        ct_totals: Counter[int] = Counter()
        for (_sp, ct), c in active_counts.items():
            ct_totals[ct] += c
        ct_mass = {
            ct: float(n_ct) / (max(n_ct, min_count) ** alpha)
            for ct, n_ct in ct_totals.items()
        }
        sp_raw = {
            p: float(c) / (max(c, min_count) ** alpha)
            for p, c in active_counts.items()
        }
        ct_sp_sum: dict[int, float] = {}
        for (_sp, ct), raw_w in sp_raw.items():
            ct_sp_sum[ct] = ct_sp_sum.get(ct, 0.0) + raw_w
        pair_clip_weight = {
            p: (ct_mass[p[1]] * (sp_raw[p] / ct_sp_sum[p[1]])) / float(c)
            for p, c in active_counts.items()
        }
        weights = [pair_clip_weight.get(p, 0.0) for p in pairs]

    n_active = sum(1 for w in weights if w > 0.0) # check if there is at least one. 
    if n_active == 0:
        raise ValueError(f"All clips were excluded by `exclude_below={exclude_below}`")

    do_trim = bool(length_bucketed) if trim_pad is None else bool(trim_pad)
    collate_fn = make_trim_pad_collate(pad_multiple=pad_multiple) if do_trim else None

    if length_bucketed:
        lengths = dataset.masks.sum(dim=1)
        batch_sampler = LengthBucketBatchSampler(
            lengths=lengths,
            weights=weights,
            batch_size=batch_size,
            num_samples=n_active,
            pool_mult=bucket_pool_mult,
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
        )

    sampler = WeightedRandomSampler(weights, num_samples=n_active, replacement=True)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )


def make_eval_loader(
    dataset: CachedLatentDataset,
    batch_size: int,
    num_workers: int = 2,
    pin_memory: bool = True,
    trim_pad: bool = False,
    pad_multiple: int = 8,
) -> DataLoader:
    """Build a sequential, non-resampled DataLoader for validation or testing.

    Every clip in `dataset` is evaluated exactly once in deterministic order.

    Args:
        dataset (CachedLatentDataset): Validation or test dataset of cached latents.
        batch_size (int): Batch size.
        num_workers (int, optional): DataLoader worker count. Defaults to 2.
        pin_memory (bool, optional): Pin memory for faster GPU transfer. Defaults to True.
        trim_pad (bool, optional): If `True`, trims trailing padding per batch. Defaults to `False`.
        pad_multiple (int, optional): Multiple to round trimmed lengths up to. Defaults to `8`.

    Returns:
        DataLoader: Deterministic sequential PyTorch DataLoader.
    """
    collate_fn = make_trim_pad_collate(pad_multiple=pad_multiple) if trim_pad else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )
