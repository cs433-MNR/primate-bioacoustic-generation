# Dataset Pipeline (`src/dataset/`)

End-to-end data preparation for primate vocalizations: extracting single-call clips from raw field recordings, assigning `train` / `val` / `test` splits, precomputing [codec](../codec) latents, and producing normalized batches to [`dit`](../dit).

For the full CLI flag reference of every runnable script, see [`docs/dataset.md`](../../docs/dataset.md).

```text
src/dataset/
├── __init__.py          # Package exports
├── extract_denoise.py   # Spectral-gating extraction (`noisereduce`) + auto-splitting
├── extract_mixit.py     # Pretrained MixIT source separation (`tai-primates-m8`) + fallback
├── split.py             # Recording-grouped, `(species, call_type)`-stratified splitting
├── encode.py            # Codec latent precomputation & train-only z-score stats (`.pt` cache)
├── latent_dataset.py    # `CachedLatentDataset`, `make_balanced_loader`, `make_eval_loader`
├── prep_utils.py        # Shared annotation scanning and post-extraction helpers
└── README.md            # This file
```

## Pipeline Stages

| Stage | Command / Script | Default Config | Output |
|---|---|---|---|
| **1a. Denoise** | `uv run primate-extract` (`extract_denoise.py`) | `configs/dataset/extract_denoise.yaml` | `data/clips_denoised_075/` + `index.csv` |
| **1b. MixIT** | `uv run primate-mixit` (`extract_mixit.py`) | `configs/dataset/extract_mixit.yaml` | `data/clips_mixit/` + `index.csv` |
| **2. Split** | `uv run python src/dataset/split.py` | *(CLI flags; auto-run in Stage 1)* | Adds `split` (`train`/`val`/`test`) to `index.csv` |
| **3. Encode** | `uv run python src/dataset/encode.py` | `configs/encoding/{encodec,dac,oobleck}.yaml` | `data/latents/latents_<codec>.pt` |

- **Leakage-free splitting:** `split.py` groups clips by `raw_file` (30-min audio recording) and stratifies across `(species, call_type)` pairs (default `70/15/15`, `;`-delimited CSV).
- **Train-only normalization:** `encode.py` computes per-channel latent `mean` and `std` strictly over valid (non-padded) frames of `train` clips and stores them inside the `.pt` cache.

## Commands

```bash
# 1. Extract & clean calls (choose spectral gating or MixIT separation)
uv run primate-extract
uv run primate-mixit

# 2. (Optional) Re-generate splits in-place
uv run python src/dataset/split.py --clips_dir data/clips_mixit --overwrite

# 3. Precompute codec latents into a .pt cache
uv run python src/dataset/encode.py --config-name encodec clips_dir=data/clips_mixit
uv run python src/dataset/encode.py --config-name dac
uv run python src/dataset/encode.py --config-name oobleck
```

## Latent Dataset & Imbalance Handling (`latent_dataset.py`)

`CachedLatentDataset` loads a split from the `.pt` cache using the stored training `mean`/`std`. Because `(species, call_type)` counts are heavily long-tailed, `make_balanced_loader` uses tempered power-law sampling with a cap: `weight = 1 / (max(count, min_count) ** alpha)` (default `alpha=0.5`, `min_count=10`) instead of raw `1 / count`.

```python
from dataset import CachedLatentDataset, make_balanced_loader, make_eval_loader

# Optional: exclude ultra-rare pairs consistently across train/val/test via min_pair_count
train_ds = CachedLatentDataset("data/latents/latents_encodec.pt", split="train", min_pair_count=15)
val_ds   = CachedLatentDataset("data/latents/latents_encodec.pt", split="val",   min_pair_count=15)

train_loader = make_balanced_loader(train_ds, batch_size=32, alpha=0.5, min_count=10)
val_loader   = make_eval_loader(val_ds, batch_size=32)  # deterministic, non-resampled
```

- `min_pair_count` (`CachedLatentDataset`): hard cutoff on total cache count applied *before* splitting so `train`/`val`/`test` share the exact same active pairs.
- `min_count` (`make_balanced_loader`): soft cap on per-clip oversampling weight for small kept pairs.
- `exclude_below` (`make_balanced_loader`): sampler-only hard cutoff (`weight = 0.0`) for pairs with fewer than `exclude_below` clips in the training split.
