# Dataset Pipeline Reference (`src/dataset/`)

Command and parameter reference for the dataset pipeline in `src/dataset/`. For a short package overview see [`src/dataset/README.md`](../src/dataset/README.md); for generated Python API docs see `docs/api/dataset.html`.

| Stage / Command | Module | Config |
|---|---|---|
| `uv run primate-extract` | `src/dataset/extract_denoise.py` | `configs/dataset/extract_denoise.yaml` |
| `uv run primate-mixit` | `src/dataset/extract_mixit.py` | `configs/dataset/extract_mixit.yaml` |
| `uv run python src/dataset/split.py` | `src/dataset/split.py` | *(CLI flags only)* |
| `uv run python src/dataset/encode.py` | `src/dataset/encode.py` | `configs/encoding/{encodec,dac,oobleck,test_subset}.yaml` |
| *(Python API)* | `src/dataset/latent_dataset.py` | *(consumed by `dit.trainer`)* |

---

## 1. Extract & Denoise Calls (`src/dataset/extract_denoise.py`)

Cuts each annotated call in `Annotations_VocalUnits.csv` out of `VocalSequences/`, applies spectral-gating denoising (`noisereduce`) using surrounding audio context as the noise profile, saves single-call `.wav` files to `out_denoised/<Species>/<stem>_<idx:04d>.wav`, writes `out_denoised/index.csv`, and optionally assigns `train`/`val`/`test` splits.

- **Default config:** `configs/dataset/extract_denoise.yaml`
- **Shortcut:** `uv run primate-extract`
- **Precedence:** explicit Python keyword / CLI argument > YAML config value > built-in default

### Arguments Reference

#### Paths & I/O
| Parameter / Hydra key | CLI Flag (`argparse`) | Type | Default | Description |
|---|---|---|---|---|
| `cfg` | `--config` | `ConfigSource \| None` | `None` | Optional Hydra `DictConfig` or YAML path (unwraps `extract_denoise` section if present) |
| `annotations_csv` | `--annotations_csv` | `PathLike` | `data/DataTaiNationalPark/Annotations_VocalUnits.csv` | Path to vocal-unit annotations CSV |
| `wav_root` | `--wav_root` | `PathLike` | `data/DataTaiNationalPark/VocalSequences` | Root folder containing `<Species>/*.wav` sequence files |
| `delimiter` | *(Hydra / Python only)* | `str` | `";"` | Column delimiter used to read `annotations_csv`, write `out_denoised/index.csv`, and run `split_index_csv` |
| `out_denoised` | `--out_denoised` | `PathLike` | `data/clips_denoised_075` | Output directory for denoised clips and `index.csv` |
| `out_raw` | `--out_raw` | `PathLike` | `data/clips_raw` | Output directory for matching un-denoised clips (used when `save_raw=True`) |
| `save_raw` | `--save_raw` / `--no_save_raw` | `bool` | `False` | Also save peak-normalized raw clips and a mirrored `index.csv` (with identical splits) to `out_raw` |

#### Clip Extraction & Audio Formatting
| Parameter / Hydra key | CLI Flag (`argparse`) | Type | Default | Description |
|---|---|---|---|---|
| `call_pad` | `--call_pad` | `float` | `0.2` | Padding (seconds) added before and after `[begin, end]` in each saved clip |
| `fade_sec` | `--fade_sec` | `float` | `0.1` | Cosine edge fade duration (seconds) outside `[call - 0.1s, call + 0.1s]` (`0.0` disables) |
| `context_sec` | `--context_sec` | `float` | `2.0` | Extra context (seconds) loaded before/after the call to estimate the noise profile |
| `max_dur` | `--max_dur` | `float` | `3.0` | Maximum saved clip duration in seconds |
| `target_sr` | `--target_sr` | `int` | `22050` | Output sample rate in Hz (mono) |
| `peak_norm` | `--peak_norm` | `float` | `0.9` | Target peak amplitude (`<= 0` disables peak normalization) |

#### Spectral Gating (`noisereduce`)
| Parameter / Hydra key | CLI Flag (`argparse`) | Type | Default | Description |
|---|---|---|---|---|
| `prop_decrease` | `--prop_decrease` | `float` | `0.75` | Noise reduction strength in `[0, 1]` (`0.75` = moderate, `0.85` = stronger) |
| `stationary` | *(Hydra / Python only)* | `bool` | `False` | Assume stationary background noise (`False` = non-stationary gating) |
| `n_fft` | *(Hydra / Python only)* | `int` | `1024` | FFT window size for spectral gating |
| `freq_mask_smooth_hz` | *(Hydra / Python only)* | `int` | `500` | Frequency mask smoothing bandwidth in Hz |
| `time_mask_smooth_ms` | *(Hydra / Python only)* | `int` | `50` | Temporal mask smoothing window in ms |

#### Automatic Train / Val / Test Splitting
| Parameter / Hydra key | CLI Flag (`argparse`) | Type | Default | Description |
|---|---|---|---|---|
| `create_splits` | `--create_splits` / `--no_splits` | `bool` | `True` | Automatically run `split_index_csv` on the generated `index.csv` |
| `train_ratio` | *(Hydra / Python only)* | `float` | `0.70` | Target fraction of clips in `train` (must sum to `1.0` with `val_ratio` + `test_ratio`) |
| `val_ratio` | *(Hydra / Python only)* | `float` | `0.15` | Target fraction of clips in `val` |
| `test_ratio` | *(Hydra / Python only)* | `float` | `0.15` | Target fraction of clips in `test` |
| `group_col` | `--group_col` | `str \| None` | `"raw_file"` | Column to group splits by (`"raw_file"` = 30-min AudioMoth recording; `"source_file"` = sequence file) |
| `seed` | `--seed` | `int` | `42` | Random seed for deterministic splitting |

### Output `index.csv` Columns
`path`, `path_raw`, `species`, `call_type`, `source_file`, `raw_file`, `date`, `time`, `zone`, `begin`, `end`, `duration` (plus `split` when `create_splits=True`).

### Usage
```bash
# Hydra CLI
uv run primate-extract
uv run python src/dataset/extract_denoise.py prop_decrease=0.85 out_denoised=data/clips_denoised_085
uv run python src/dataset/extract_denoise.py save_raw=true train_ratio=0.8 val_ratio=0.1 test_ratio=0.1

# Direct CLI (argparse)
uv run python src/dataset/extract_denoise.py --prop_decrease 0.75 --out_denoised data/clips_denoised_075
uv run python src/dataset/extract_denoise.py --config configs/dataset/extract_denoise.yaml --save_raw --no_splits
```
```python
from dataset import extract_and_denoise_dataset

index_path = extract_and_denoise_dataset("configs/dataset/extract_denoise.yaml")
```

---

## 2. Extract & Separate Calls with MixIT (`src/dataset/extract_mixit.py`)

Extracts calls from raw `VocalSequences/` using the pretrained `taiprimates.separation.MixITSeparator` (`tai-primates-m8`) with optional spectral-subtraction post-filtering (`postfilter=True`) to remove 5–10 kHz insect choruses, birds, and steady wind. Automatically falls back to spectral gating for configured `fallback_species` or over-suppressed clips (`keep_db < min_keep_db`).

- **Default config:** `configs/dataset/extract_mixit.yaml`
- **Shortcut:** `uv run primate-mixit`
- **Precedence:** explicit Python keyword / CLI argument > YAML config value > built-in default

### Arguments Reference

#### Paths, Device & Splitting
| Parameter / Hydra key | CLI Flag (`argparse`) | Type | Default | Description |
|---|---|---|---|---|
| `cfg` | `--config` | `ConfigSource \| None` | `None` | Optional Hydra `DictConfig` or YAML path (unwraps `extract_mixit` section if present) |
| `annotations_csv` | `--annotations_csv` | `PathLike` | `data/DataTaiNationalPark/Annotations_VocalUnits.csv` | Path to vocal-unit annotations CSV |
| `wav_root` | `--wav_root` | `PathLike` | `data/DataTaiNationalPark/VocalSequences` | Root folder containing `<Species>/*.wav` sequence files |
| `delimiter` | *(Hydra / Python only)* | `str` | `";"` | Column delimiter for reading annotations and writing `index.csv` |
| `out_dir` | `--out_dir` | `PathLike` | `data/clips_mixit` | Output directory for separated clips and `index.csv` |
| `out_raw` | `--out_raw` | `PathLike` | `data/clips_raw` | Output directory for raw clips when `save_raw=True` |
| `save_raw` | `--save_raw` / `--no_save_raw` | `bool` | `False` | Also save peak-normalized raw clips and a mirrored `index.csv` to `out_raw` |
| `device` | `--device` | `str` | `"auto"` | Torch device (`"auto"`, `"cuda"`, `"mps"`, or `"cpu"`) |
| `create_splits` | `--create_splits` / `--no_splits` | `bool` | `True` | Automatically assign `train`/`val`/`test` splits (`train_ratio=0.70`, `val_ratio=0.15`, `test_ratio=0.15`) |
| `group_col` | `--group_col` | `str \| None` | `"raw_file"` | Column to group splits by |
| `seed` | `--seed` | `int` | `42` | Random seed for deterministic splitting |

#### MixIT Separation, Clip Formatting & Fallback
| Parameter / Hydra key | CLI Flag (`argparse`) | Type | Default | Description |
|---|---|---|---|---|
| `model_name` | `--model_name` | `str` | `"tai-primates-m8"` | Pretrained `MixITSeparator` checkpoint name |
| `window_sec` | `--window_sec` | `float` | `4.0` | Minimum separation window (seconds) centered on each call |
| `postfilter` | `--postfilter` / `--no_postfilter` | `bool` | `True` | Apply built-in spectral-subtraction post-filter after MixIT |
| `union_db` | `--union_db` | `float` | `12.0` | Include secondary sources within `union_db` dB of the best source |
| `min_score` | `--min_score` | `float` | `3.0` | Minimum call score (dB) required for secondary union sources |
| `call_pad` | `--call_pad` | `float` | `0.2` | Padding (seconds) kept before and after `[begin, end]` |
| `fade_sec` | `--fade_sec` | `float` | `0.1` | Cosine edge fade duration (seconds) (`0.0` disables) |
| `max_dur` | `--max_dur` | `float` | `3.0` | Maximum saved clip duration in seconds |
| `target_sr` | `--target_sr` | `int` | `22050` | Output sample rate in Hz (mono) |
| `peak_norm` | `--peak_norm` | `float` | `0.9` | Target peak amplitude (`<= 0` disables) |
| `fallback_species` | `--fallback_species` | `Sequence[str]` | `["Petaurista"]` | Species routed directly to spectral-gating fallback (pass `[]` to disable) |
| `min_keep_db` | `--min_keep_db` | `float \| None` | `-20.0` | Fall back to spectral gating if MixIT `keep_db < min_keep_db` (`None` disables) |
| `fallback_prop_decrease` | *(Hydra / Python only)* | `float` | `0.75` | `prop_decrease` used when spectral-gating fallback triggers |

### Output `index.csv` Columns
Same as `extract_denoise.py`, plus `keep_db` (dB retained inside the call span) and `method` (`"mixit"` or `"fallback_noisereduce"`).

### Usage
```bash
# Hydra CLI
uv run primate-mixit
uv run python src/dataset/extract_mixit.py postfilter=true fade_sec=0.1
uv run python src/dataset/extract_mixit.py fallback_species=[] min_keep_db=null

# Direct CLI (argparse)
uv run python src/dataset/extract_mixit.py --out_dir data/clips_mixit --window_sec 4.0 --no_postfilter
```
```python
from dataset import extract_and_separate_dataset

index_path = extract_and_separate_dataset("configs/dataset/extract_mixit.yaml")
```

---

## 3. Assign Train / Val / Test Splits (`src/dataset/split.py`)

Standalone CLI to assign or regenerate deterministic, recording-grouped, `(species, call_type)`-stratified `train` / `val` / `test` splits in an existing `index.csv` (already called automatically when `create_splits=True` in Sections 1–2).

### Arguments Reference
| Parameter | CLI Flag (`argparse`) | Type | Default | Description |
|---|---|---|---|---|
| `clips_dir` | `--clips_dir` | `PathLike \| None` | `data/clips_denoised_075` | Directory containing `index.csv` and `.wav` clips |
| `index_csv` | `--index_csv` | `PathLike \| None` | `None` | Explicit path to `index.csv` (overrides `--clips_dir/index.csv`) |
| `out_csv` | `--out_csv` | `PathLike \| None` | `None` | Output CSV path (defaults to updating `index.csv` in-place) |
| `train_ratio` | `--train_ratio` | `float` | `0.70` | Target train split fraction |
| `val_ratio` | `--val_ratio` | `float` | `0.15` | Target validation split fraction |
| `test_ratio` | `--test_ratio` | `float` | `0.15` | Target test split fraction |
| `seed` | `--seed` | `int` | `42` | Random seed for deterministic group ordering |
| `group_col` | `--group_col` | `str \| None` | `None` | Explicit grouping column (auto-detects `raw_file` -> `source_file` -> filename stem if `None`) |
| `group_by_source` | `--no_group` | `bool` | `True` | Keep clips from the same recording in one split (`--no_group` enables clip-level splitting) |
| `check_files_exist` | `--skip_file_check` | `bool` | `True` | Only split rows whose `.wav` file exists on disk (`--skip_file_check` disables) |
| `overwrite` | `--overwrite` | `bool` | `False` | Required to overwrite an already-populated `split` column in-place |
| `csv_delimiter` | *(Python only)* | `str` | `";"` | CSV delimiter used for reading and writing `index.csv` |

### Usage
```bash
uv run python src/dataset/split.py --clips_dir data/clips_denoised_075
uv run python src/dataset/split.py --clips_dir data/clips_mixit --group_col source_file --overwrite
uv run python src/dataset/split.py --clips_dir data/clips_denoised_075 --no_group --overwrite
```
```python
from dataset import split_index_csv

split_index_csv(clips_dir="data/clips_denoised_075", overwrite=True)
```

---

## 4. Encode Codec Latents (`src/dataset/encode.py`)

Encodes the `.wav` clips in `clips_dir/index.csv` with a frozen neural audio codec (`encodec`, `dac`, or `oobleck`) and saves a split-aware `.pt` latent cache (`tqdm` progress bar included). Normalization `mean` and `std` are computed **strictly over valid (non-padded) frames of `train` clips**.

- **Default configs:** `configs/encoding/encodec.yaml` (default), `dac.yaml`, `oobleck.yaml`, `test_subset.yaml`
- **Precedence:** explicit Python keyword / CLI argument > YAML config value > built-in default

### Arguments Reference

#### Paths, I/O & Execution
| Parameter / Hydra key | CLI Flag (`argparse`) | Type | Default | Description |
|---|---|---|---|---|
| `cfg` | `--config` | `ConfigSource \| None` | `None` | Optional Hydra `DictConfig` or YAML path (unwraps `data` section if present) |
| `codec` | `--codec` | `str` | `"encodec"` | Codec identifier: `"encodec"`, `"dac"`, or `"oobleck"` |
| `clips_dir` | `--clips_dir` | `PathLike` | `data/clips_denoised_075` | Directory containing `index.csv` and `<Species>/*.wav` clips |
| `delimiter` | `--delimiter` | `str \| None` | `None` (`";"` in YAML) | CSV delimiter for `index.csv` (`None` auto-detects `";"` vs `","`) |
| `cache` | `--cache` | `PathLike \| None` | `<root>/data/latents/latents_{codec}.pt` (`_subset{max_items}.pt` if `max_items` set) | Destination `.pt` cache file path |
| `max_sec` | `--max_sec` | `float` | `3.0` | Maximum clip duration in seconds (crop/zero-pad) |
| `max_items` | `--max_items` / `--subset` | `int \| None` | `None` | If positive, encode a stratified subset of `N` clips preserving split proportions |
| `device` | `--device` | `str` | `"auto"` | Torch device (`"auto"`, `"cuda"`, `"mps"`, or `"cpu"`) |

#### Fallback Splitting *(used only if `index.csv` lacks a complete `split` column)*
| Parameter / Hydra key | CLI Flag (`argparse`) | Type | Default | Description |
|---|---|---|---|---|
| `val_ratio` | `--val_ratio` | `float` | `0.15` | Fallback validation split fraction |
| `test_ratio` | `--test_ratio` | `float` | `0.15` | Fallback test split fraction (`train_ratio = 1 - val_ratio - test_ratio`) |
| `group_by_source` | `--no_group` | `bool` | `True` | Group fallback splits by source recording (`--no_group` disables) |
| `seed` | `--seed` | `int` | `42` | RNG seed for fallback splitting and `max_items` subset sampling |

#### Codec-Specific Loader Kwargs (`codec_kwargs` / `**extra_codec_kwargs`)
| Parameter / Hydra key | CLI Flag (`argparse`) | Codec | Description |
|---|---|---|---|
| `bandwidth` | `--bandwidth` | `encodec` | Target bandwidth in kbps (e.g. `6.0`) |
| `model_type` | `--model_type` | `dac` | DAC pretrained variant (`"16khz"`, `"24khz"`, `"44khz"`) |
| `model_id` | `--model_id` | `oobleck` | HuggingFace repo ID (e.g. `"stabilityai/stable-audio-open-1.0"`) |
| `subfolder` | `--subfolder` | `oobleck` | Subfolder within `model_id` (e.g. `"vae"`) |

### Output `.pt` Cache Schema
`weights_only=True` compatible dict containing:
- **Metadata:** `codec`, `codec_sr`, `codec_stride`, `max_frames`, `split_names` (`["train", "val", "test"]`)
- **Tensors:** `latents (N, T_lat, D_lat)`, `masks (N, T_lat)`, `species (N,)`, `call_types (N,)`, `splits (N,)` (`0=train, 1=val, 2=test`), `mean (D_lat,)`, `std (D_lat,)`

### Usage
```bash
# Hydra CLI
uv run python src/dataset/encode.py                                  # encodec (default)
uv run python src/dataset/encode.py --config-name dac                # DAC full dataset
uv run python src/dataset/encode.py --config-name oobleck            # Oobleck full dataset
uv run python src/dataset/encode.py --config-name test_subset        # 20-clip stratified subset
uv run python src/dataset/encode.py --config-name encodec clips_dir=data/clips_mixit cache=data/latents/latents_encodec_mixit.pt

# Direct CLI (argparse)
uv run python src/dataset/encode.py --codec encodec --clips_dir data/clips_denoised_075 --cache data/latents/latents_encodec.pt
```
```python
from dataset import encode_dataset

cache_path = encode_dataset("configs/encoding/encodec.yaml")
```

---

## 5. Latent Dataset & Rare-Class DataLoaders (`src/dataset/latent_dataset.py`)

Loads split-aware `.pt` caches produced by `encode.py` into PyTorch `Dataset` / `DataLoader` objects using the stored training-split `mean` and `std` (preventing validation/test leakage). Supports rare `(species, call_type)` pair exclusion and **tempered power-law sampling with a cap** (`weight = 1 / (max(count, min_count) ** alpha)`) to prevent memorizing ultra-rare pairs.

### `CachedLatentDataset` Arguments
| Parameter | Type | Default | Description |
|---|---|---|---|
| `cache_path` | `PathLike` | *(required)* | Path to the `.pt` cache created by `dataset.encode` |
| `split` | `str \| None` | `None` | Optional split filter (`"train"`, `"val"`, or `"test"`; `None` loads all clips) |
| `min_pair_count` | `int` | `0` | Exclude `(species, call_type)` pairs with fewer than `min_pair_count` **total** clips in the full cache (applied *before* `split` so `train`/`val`/`test` share the exact same active pairs; excluded IDs are stored in `dataset.excluded_pairs`) |

### `make_balanced_loader` & `make_eval_loader` Arguments
| Parameter | Function | Type | Default | Description |
|---|---|---|---|---|
| `dataset` | Both | `CachedLatentDataset` | *(required)* | Dataset instance to wrap |
| `batch_size` | Both | `int` | *(required)* | Batch size |
| `num_workers` | Both | `int` | `2` | DataLoader worker processes |
| `pin_memory` | Both | `bool` | `True` | Pin CPU memory for faster GPU transfer |
| `min_count` | `make_balanced_loader` | `int` | `10` | Soft floor in `max(count, min_count)` capping the oversampling weight of small kept pairs (`>= 1`) |
| `alpha` | `make_balanced_loader` | `float` | `0.5` | Power-law tempering exponent (`0.0` = natural, `0.5` = square-root, `1.0` with `min_count=1` = full `1 / count` class balance) |
| `exclude_below` | `make_balanced_loader` | `int` | `0` | Sampler-only hard cutoff (`weight = 0.0`) skipping pairs with fewer than `exclude_below` clips in `dataset` (`0` keeps all) |

### Usage
```python
from dataset import CachedLatentDataset, make_balanced_loader, make_eval_loader

# Consistent rare-pair filtering across train/val/test
train_ds = CachedLatentDataset("data/latents/latents_encodec.pt", split="train", min_pair_count=15)
val_ds   = CachedLatentDataset("data/latents/latents_encodec.pt", split="val",   min_pair_count=15)

# Tempered power-law sampling with oversampling cap (or add exclude_below=5 for sampler-only holdout)
train_loader = make_balanced_loader(train_ds, batch_size=32, alpha=0.5, min_count=10)
val_loader   = make_eval_loader(val_ds, batch_size=32)  # sequential, non-resampled
```
