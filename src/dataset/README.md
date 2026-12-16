# Dataset Pipeline (`src/dataset/`)

End-to-end data preparation for primate vocalizations: extracting single-call clips from raw field recordings, assigning `train` / `val` / `test` splits, precomputing [codec](../codec/README.md) latents (and optional REPA teacher embeddings), and serving balanced batches to [`dit`](../dit/README.md).

For the full CLI flag reference, see [`docs/dataset.md`](../../docs/dataset.md).

```text
src/dataset/
├── __init__.py          # Package exports
├── extract_denoise.py   # Spectral-gating extraction (`noisereduce`) + auto-splitting
├── extract_mixit.py     # Pretrained MixIT source separation (`tai-primates-m8`) + fallback
├── split.py             # Recording-grouped, stratified splitting & cross-dir manifest sync
├── encode.py            # Codec latent precomputation & train-only z-score stats (`.pt` cache)
├── encode_repa.py       # Offline AVEX / AVES teacher embeddings aligned 1-to-1 with a latent cache
├── latent_dataset.py    # `CachedLatentDataset`, `LengthBucketBatchSampler`, balanced/eval loaders
├── prep_utils.py        # Shared annotation scanning and post-extraction helpers
└── README.md
```

## Pipeline Stages

| Stage | Command / Script | Default Config | Output |
|---|---|---|---|
| **1a. Denoise** | `uv run primate-extract` (`extract_denoise.py`) | `configs/dataset/extract_denoise.yaml` | `data/clips_denoised_075/` + `index.csv` |
| **1b. MixIT** | `uv run primate-mixit` (`extract_mixit.py`) | `configs/dataset/extract_mixit.yaml` | `data/clips_mixit/` + `index.csv` |
| **2. Split** | `uv run python src/dataset/split.py` | *(CLI flags; auto-run in Stage 1)* | Adds `split` (`train`/`val`/`test`) to `index.csv` |
| **3. Encode** | `uv run primate-encode` (`encode.py`) | `configs/encoding/{encodec,dac,oobleck,oobleck_10s,vocos}.yaml` | `data/latents/latents_<codec>.pt` |
| **4. REPA *(optional)*** | `uv run python src/dataset/encode_repa.py` | *(CLI flags)* | `data/latents/repa_<codec>_<mode>.pt` |

- **Leak-free splitting:** `split.py` groups clips by `raw_file` (30-min recording) and stratifies across `(species, calltype)` pairs (default `70/15/15`, `;`-delimited CSV). Supports exporting/syncing a split manifest across clip directories so every model sees identical splits.
- **Train-only normalization:** `encode.py` computes per-channel `mean` and `std` strictly over valid (non-padded) `train` frames and stores them in the `.pt` cache.
- **REPA teacher cache:** `encode_repa.py` extracts frozen AVEX / AVES representations (`esp_aves2_sl_beats_all` default) aligned to an existing latent cache (`--mode frame` recommended, or compact `--mode clip`).

## Quickstart Commands

```bash
# 1. Extract & clean calls (MixIT separation recommended, or spectral gating)
uv run primate-mixit
# uv run primate-extract

# 2. (Optional) Re-generate splits in-place
uv run python src/dataset/split.py --clips_dir data/clips_mixit --overwrite

# 3. Precompute codec latents into a .pt cache
uv run primate-encode --config-name oobleck_10s
uv run primate-encode --config-name vocos
# also available: encodec, dac, oobleck

# 4. (Optional) Precompute frame-level AVEX/AVES teacher embeddings for REPA training
uv run python src/dataset/encode_repa.py --latent_cache data/latents/latents_oobleck_10s.pt --mode frame
uv run python src/dataset/encode_repa.py --latent_cache data/latents/latents_vocos_5s.pt --mode frame
```

## Loading Latents & Imbalance Handling (`latent_dataset.py`)

`CachedLatentDataset` loads a split from a `.pt` cache using its stored train `mean`/`std`, with optional clip durations (`return_duration=True`) and aligned REPA embeddings (`repa_cache=...`).

Because `(species, calltype)` counts are long-tailed, `make_balanced_loader` supports tempered power-law sampling (`alpha`, `min_count`) with two modes:
- `balance_mode="pair"` *(default)*: balances directly across `(species, calltype)` pairs.
- `balance_mode="hierarchical"`: balances across call types first, then species within each call type (prevents `Alarm` from dominating batches).

Enable `length_bucketed=True` to group similar-length clips into megabatches and dynamically trim trailing padding per batch (essential for 5s–10s caches).

```python
from dataset import CachedLatentDataset, make_balanced_loader, make_eval_loader

train_ds = CachedLatentDataset(
    "data/latents/latents_oobleck_10s.pt",
    split="train",
    return_duration=True,
    repa_cache="data/latents/repa_oobleck_10s_frame.pt",
)
val_ds = CachedLatentDataset("data/latents/latents_oobleck_10s.pt", split="val", return_duration=True)

train_loader = make_balanced_loader(
    train_ds,
    batch_size=32,
    alpha=0.6,
    min_count=10,
    balance_mode="hierarchical",
    length_bucketed=True,
)
val_loader = make_eval_loader(val_ds, batch_size=32, trim_pad=True)  # deterministic, non-resampled
```
