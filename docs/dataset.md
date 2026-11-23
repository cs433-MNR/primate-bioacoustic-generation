# Dataset Pipeline (`src/dataset/`)

Handles end-to-end preparation from `data/DataTaiNationalPark/VocalSequences/` to leak-free, split-aware cached codec latents.

---

## 1. Extract & Denoise Calls (`src/dataset/extract_denoise.py`)

Cuts each annotated call in `Annotations_VocalUnits.csv` out of `VocalSequences/`, applies spectral-gating denoising (`noisereduce`) using surrounding audio context as the noise profile, saves single-call `.wav` files to `out_denoised/<Species>/<stem>_<idx:04d>.wav`, writes `out_denoised/index.csv`, and optionally assigns `train`/`val`/`test` splits.

- **Default config:** `configs/dataset/extract_denoise.yaml`
- **Precedence:** explicit Python keyword / CLI argument > YAML config value > built-in default

### Arguments Reference

#### Paths & I/O
| Parameter / Hydra key | CLI Flag (`argparse`) | Type | Default | Description |
|---|---|---|---|---|
| `cfg` | `--config` | `DictConfig \| str \| Path \| None` | `None` | Optional Hydra `DictConfig` or path to a YAML config file (unwraps `extract_denoise` section if present) |
| `annotations_csv` | `--annotations_csv` | `str \| Path` | `data/DataTaiNationalPark/Annotations_VocalUnits.csv` | Path to vocal-unit annotations CSV |
| `wav_root` | `--wav_root` | `str \| Path` | `data/DataTaiNationalPark/VocalSequences` | Root folder containing `<Species>/*.wav` sequence files |
| `delimiter` | *(Hydra / Python only)* | `str` | `";"` | Column delimiter used to read `annotations_csv`, write `out_denoised/index.csv`, and run `split_index_csv` |
| `out_denoised` | `--out_denoised` | `str \| Path` | `data/clips_denoised_075` | Output directory for denoised clips and `index.csv` |
| `out_raw` | `--out_raw` | `str \| Path` | `data/clips_raw` | Output directory for matching un-denoised clips (used only when `save_raw=True`) |
| `save_raw` | `--save_raw` / `--no_save_raw` | `bool` | `False` | Whether to also save peak-normalized un-denoised clips and a matching `index.csv` (with identical splits) to `out_raw` |

#### Clip Extraction & Audio Formatting
| Parameter / Hydra key | CLI Flag (`argparse`) | Type | Default | Description |
|---|---|---|---|---|
| `call_pad` | `--call_pad` | `float` | `0.2` | Padding (seconds) added before and after `[begin, end]` in each saved clip |
| `fade_sec` | `--fade_sec` | `float` | `0.1` | Cosine edge fade duration (seconds) outside `[call - 0.1s, call + 0.1s]` (`0.0` disables) |
| `context_sec` | `--context_sec` | `float` | `2.0` | Extra context (seconds) loaded before/after the call to estimate the background noise profile |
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
`path`, `path_raw`, `species`, `call_type`, `source_file`, `raw_file`, `date`, `time`, `zone`, `begin`, `end`, `duration` (plus `split` when `create_splits=True`). Paths in `path` and `path_raw` are portable relative paths (`<Species>/<stem>_<idx:04d>.wav`).

### Hydra CLI
```bash
python src/dataset/extract_denoise.py
python src/dataset/extract_denoise.py prop_decrease=0.85 out_denoised=data/clips_denoised_085
python src/dataset/extract_denoise.py save_raw=true train_ratio=0.8 val_ratio=0.1 test_ratio=0.1
```

### Direct CLI (`argparse`)
```bash
python src/dataset/extract_denoise.py --prop_decrease 0.75 --out_denoised data/clips_denoised_075
python src/dataset/extract_denoise.py --config configs/dataset/extract_denoise.yaml --save_raw --no_splits
```

### Python API
```python
from dataset import extract_and_denoise_dataset, estimate_noise_and_denoise

index_path = extract_and_denoise_dataset("configs/dataset/extract_denoise.yaml")
index_path = extract_and_denoise_dataset(
    annotations_csv="data/DataTaiNationalPark/Annotations_VocalUnits.csv",
    wav_root="data/DataTaiNationalPark/VocalSequences",
    out_denoised="data/clips_denoised_075",
    save_raw=False,
    prop_decrease=0.75,
    create_splits=True,
    group_col="raw_file",
    seed=42,
)
```

---

## 2. Encode Codec Latents (`src/dataset/encode.py`)

Encodes the extracted single-call `.wav` clips listed in `clips_dir/index.csv` with a frozen neural audio codec (`encodec`, `dac`, or `oobleck`) and saves a split-aware `.pt` latent cache.

- **Default configs:** `configs/encoding/encodec.yaml` (default), `dac.yaml`, `oobleck.yaml`, `test_subset.yaml`
- **Precedence:** explicit Python keyword / CLI argument > YAML config value > built-in default
- **Leak-free normalization:** per-channel `mean` and `std` are computed **strictly over valid (non-padded) frames of `train` clips** only.
- **Progress tracking:** displays a `tqdm` progress bar per clip.

### Arguments Reference

#### Paths, I/O & Execution
| Parameter / Hydra key | CLI Flag (`argparse`) | Type | Default | Description |
|---|---|---|---|---|
| `cfg` | `--config` | `DictConfig \| str \| Path \| None` | `None` | Optional Hydra `DictConfig` or YAML path (unwraps `data` section if present) |
| `codec` | `--codec` | `str` | `"encodec"` | Codec identifier: `"encodec"`, `"dac"`, or `"oobleck"` |
| `clips_dir` | `--clips_dir` | `str \| Path` | `data/clips_denoised_075` | Directory containing `index.csv` and `<Species>/*.wav` clips |
| `delimiter` | `--delimiter` | `str \| None` | `None` (`";"` in YAML configs) | CSV delimiter for `index.csv` (`None` auto-detects `";"` vs `","`) |
| `cache` | `--cache` | `str \| Path \| None` | `out/latents_{codec}.pt` (`data/latents/...` in YAML configs) | Destination `.pt` cache file path |
| `max_sec` | `--max_sec` | `float` | `3.0` | Maximum clip duration in seconds (longer clips cropped, shorter clips zero-padded) |
| `max_items` | `--max_items` / `--subset` | `int \| None` | `None` | If positive, encode a stratified subset of `N` clips preserving split proportions (for quick smoke tests) |
| `device` | `--device` | `str` | `"auto"` | Torch device (`"auto"`, `"cuda"`, `"mps"`, or `"cpu"`) |

#### Fallback Splitting *(used only if `index.csv` lacks a complete `split` column)*
| Parameter / Hydra key | CLI Flag (`argparse`) | Type | Default | Description |
|---|---|---|---|---|
| `val_ratio` | `--val_ratio` | `float` | `0.15` | Fallback validation split fraction |
| `test_ratio` | `--test_ratio` | `float` | `0.15` | Fallback test split fraction (`train_ratio = 1 - val_ratio - test_ratio`) |
| `group_by_source` | `--no_group` | `bool` | `True` | Group fallback splits by source recording (`--no_group` disables grouping) |
| `seed` | `--seed` | `int` | `42` | RNG seed for fallback splitting and `max_items` subset sampling |

#### Codec-Specific Loader Kwargs (`codec_kwargs` / `**extra_codec_kwargs`)
| Parameter / Hydra key | CLI Flag (`argparse`) | Codec | Description |
|---|---|---|---|
| `bandwidth` | `--bandwidth` | `encodec` | Target bandwidth in kbps (e.g. `6.0`) |
| `model_type` | `--model_type` | `dac` | DAC pretrained variant (`"16khz"`, `"24khz"`, `"44khz"`) |
| `model_id` | `--model_id` | `oobleck` | HuggingFace repo ID (e.g. `"stabilityai/stable-audio-open-1.0"`) |
| `subfolder` | `--subfolder` | `oobleck` | Subfolder within `model_id` (e.g. `"vae"`) |

### Output `.pt` Cache Contents
Saved as a `weights_only=True`-compatible dictionary:
- **Metadata:** `codec` (`str`), `codec_sr` (`int`), `codec_stride` (`int`), `max_frames` (`int`), `split_names` (`["train", "val", "test"]`)
- **Tensors:** `latents` `(N, T_lat, D_lat)`, `masks` `(N, T_lat)` (`bool`), `species` `(N,)`, `call_types` `(N,)`, `splits` `(N,)` (`0=train, 1=val, 2=test`), `mean` `(D_lat,)`, `std` `(D_lat,)`

### Hydra CLI
```bash
python src/dataset/encode.py                                  # encodec (default)
python src/dataset/encode.py --config-name dac                # DAC full dataset
python src/dataset/encode.py --config-name oobleck            # Oobleck full dataset
python src/dataset/encode.py --config-name test_subset        # 20-clip stratified subset
python src/dataset/encode.py --config-name encodec max_items=50
```

### Direct CLI (`argparse`)
```bash
python src/dataset/encode.py --codec encodec --clips_dir data/clips_denoised_075 --cache data/latents/latents_encodec.pt
python src/dataset/encode.py --codec dac --model_type 24khz --max_items 20 --delimiter ";"
```

### Python API
```python
from dataset import encode_dataset

cache_path = encode_dataset("configs/encoding/encodec.yaml")
cache_path = encode_dataset(
    codec="encodec",
    clips_dir="data/clips_denoised_075",
    cache="data/latents/latents_encodec.pt",
    delimiter=";",
    max_sec=3.0,
    bandwidth=6.0,
)
```

---

## 3. Latent Dataset & DataLoaders (`src/dataset/latent_dataset.py`)

PyTorch `Dataset` and `DataLoader` builders for reading the `.pt` cache produced by `encode.py`.

### `CachedLatentDataset`
Loads the `.pt` cache, z-score normalizes all latents using the **training-split** `mean` and `std` stored in the cache, and optionally filters to a single split.

| Argument | Type | Default | Description |
|---|---|---|---|
| `cache_path` | `str \| Path` | *(required)* | Path to the `.pt` latent cache file |
| `split` | `str \| None` | `None` | Split filter: `"train"`, `"val"`, `"test"`, or `None` (all clips). Raises `KeyError` if the cache lacks `"splits"` |

- **`__getitem__(index)` returns:** `(latent, species, call_type, mask)` with shapes `(T_lat, D_lat)`, `()`, `()`, `(T_lat,)`.
- **Exposed attributes:** `codec_name`, `codec_sr`, `codec_stride`, `max_frames`, `mean`, `std`, `split`, `latents`, `masks`, `species`, `call_types`, `splits`.

### DataLoader Builders

#### `make_balanced_loader` *(for training)*
Uses `WeightedRandomSampler(replacement=True)` with inverse-frequency weights over `(species, call_type)` pairs so rare primate species/call types are sampled equally during training.

| Argument | Type | Default | Description |
|---|---|---|---|
| `dataset` | `CachedLatentDataset` | *(required)* | Training split dataset |
| `batch_size` | `int` | *(required)* | Batch size |
| `num_workers` | `int` | `2` | PyTorch DataLoader worker count |
| `pin_memory` | `bool` | `True` | Pin host memory for faster GPU transfer |

#### `make_eval_loader` *(for validation & testing)*
Standard sequential `DataLoader(..., shuffle=False)` without replacement so every held-out clip is evaluated exactly once in deterministic order. Accepts the same arguments `(dataset, batch_size, num_workers=2, pin_memory=True)`.

### Python API
```python
from dataset import CachedLatentDataset, make_balanced_loader, make_eval_loader

train_ds = CachedLatentDataset("data/latents/latents_encodec.pt", split="train")
val_ds = CachedLatentDataset("data/latents/latents_encodec.pt", split="val")
test_ds = CachedLatentDataset("data/latents/latents_encodec.pt", split="test")

train_loader = make_balanced_loader(train_ds, batch_size=32)
val_loader = make_eval_loader(val_ds, batch_size=32)
test_loader = make_eval_loader(test_ds, batch_size=32)
```


---

## 2. Encode Codec Latents (`src/dataset/encode.py`)

Encodes the extracted single-call `.wav` clips listed in `clips_dir/index.csv` with a frozen neural audio codec (`encodec`, `dac`, or `oobleck`) and saves a split-aware `.pt` latent cache.

- **Default configs:** `configs/encoding/encodec.yaml` (default), `dac.yaml`, `oobleck.yaml`, `test_subset.yaml`
- **Precedence:** explicit Python keyword / CLI argument > YAML config value > built-in default
- **Leak-free normalization:** per-channel `mean` and `std` are computed **strictly over valid (non-padded) frames of `train` clips** only.
- **Progress tracking:** displays a `tqdm` progress bar per clip.

### Arguments Reference

#### Paths, I/O & Execution
| Parameter / Hydra key | CLI Flag (`argparse`) | Type | Default | Description |
|---|---|---|---|---|
| `cfg` | `--config` | `DictConfig \| str \| Path \| None` | `None` | Optional Hydra `DictConfig` or YAML path (unwraps `data` section if present) |
| `codec` | `--codec` | `str` | `"encodec"` | Codec identifier: `"encodec"`, `"dac"`, or `"oobleck"` |
| `clips_dir` | `--clips_dir` | `str \| Path` | `data/clips_denoised_075` | Directory containing `index.csv` and `<Species>/*.wav` clips |
| `delimiter` | `--delimiter` | `str \| None` | `None` (`";"` in YAML configs) | CSV delimiter for `index.csv` (`None` auto-detects `";"` vs `","`) |
| `cache` | `--cache` | `str \| Path \| None` | `out/latents_{codec}.pt` (`data/latents/...` in YAML configs) | Destination `.pt` cache file path |
| `max_sec` | `--max_sec` | `float` | `3.0` | Maximum clip duration in seconds (longer clips cropped, shorter clips zero-padded) |
| `max_items` | `--max_items` / `--subset` | `int \| None` | `None` | If positive, encode a stratified subset of `N` clips preserving split proportions (for quick smoke tests) |
| `device` | `--device` | `str` | `"auto"` | Torch device (`"auto"`, `"cuda"`, `"mps"`, or `"cpu"`) |

#### Fallback Splitting *(used only if `index.csv` lacks a complete `split` column)*
| Parameter / Hydra key | CLI Flag (`argparse`) | Type | Default | Description |
|---|---|---|---|---|
| `val_ratio` | `--val_ratio` | `float` | `0.15` | Fallback validation split fraction |
| `test_ratio` | `--test_ratio` | `float` | `0.15` | Fallback test split fraction (`train_ratio = 1 - val_ratio - test_ratio`) |
| `group_by_source` | `--no_group` | `bool` | `True` | Group fallback splits by source recording (`--no_group` disables grouping) |
| `seed` | `--seed` | `int` | `42` | RNG seed for fallback splitting and `max_items` subset sampling |

#### Codec-Specific Loader Kwargs (`codec_kwargs` / `**extra_codec_kwargs`)
| Parameter / Hydra key | CLI Flag (`argparse`) | Codec | Description |
|---|---|---|---|
| `bandwidth` | `--bandwidth` | `encodec` | Target bandwidth in kbps (e.g. `6.0`) |
| `model_type` | `--model_type` | `dac` | DAC pretrained variant (`"16khz"`, `"24khz"`, `"44khz"`) |
| `model_id` | `--model_id` | `oobleck` | HuggingFace repo ID (e.g. `"stabilityai/stable-audio-open-1.0"`) |
| `subfolder` | `--subfolder` | `oobleck` | Subfolder within `model_id` (e.g. `"vae"`) |

### Output `.pt` Cache Contents
Saved as a `weights_only=True`-compatible dictionary:
- **Metadata:** `codec` (`str`), `codec_sr` (`int`), `codec_stride` (`int`), `max_frames` (`int`), `split_names` (`["train", "val", "test"]`)
- **Tensors:** `latents` `(N, T_lat, D_lat)`, `masks` `(N, T_lat)` (`bool`), `species` `(N,)`, `call_types` `(N,)`, `splits` `(N,)` (`0=train, 1=val, 2=test`), `mean` `(D_lat,)`, `std` `(D_lat,)`

### Hydra CLI
```bash
python src/dataset/encode.py                                  # encodec (default)
python src/dataset/encode.py --config-name dac                # DAC full dataset
python src/dataset/encode.py --config-name test_subset        # 20-clip stratified subset
python src/dataset/encode.py --config-name oobleck            # Oobleck full dataset
python src/dataset/encode.py --config-name encodec max_items=50
```

### Direct CLI (`argparse`)
```bash
python src/dataset/encode.py --codec encodec --clips_dir data/clips_denoised_075 --cache data/latents/latents_encodec.pt
python src/dataset/encode.py --codec dac --model_type 24khz --max_items 20 --delimiter ";"
```

### Python API
```python
from dataset import encode_dataset

cache_path = encode_dataset("configs/encoding/encodec.yaml")
cache_path = encode_dataset(
    codec="encodec",
    clips_dir="data/clips_denoised_075",
    cache="data/latents/latents_encodec.pt",
    delimiter=";",
    max_sec=3.0,
    bandwidth=6.0,
)
```

---

## 3. Latent Dataset & DataLoaders (`src/dataset/latent_dataset.py`)

PyTorch `Dataset` and `DataLoader` builders for reading the `.pt` cache produced by `encode.py`.

### `CachedLatentDataset`
Loads the `.pt` cache, z-score normalizes all latents using the **training-split** `mean` and `std` stored in the cache, and optionally filters to a single split.

| Argument | Type | Default | Description |
|---|---|---|---|
| `cache_path` | `str \| Path` | *(required)* | Path to the `.pt` latent cache file |
| `split` | `str \| None` | `None` | Split filter: `"train"`, `"val"`, `"test"`, or `None` (all clips). Raises `KeyError` if the cache lacks `"splits"` |

- **`__getitem__(index)` returns:** `(latent, species, call_type, mask)` with shapes `(T_lat, D_lat)`, `()`, `()`, `(T_lat,)`.
- **Exposed attributes:** `codec_name`, `codec_sr`, `codec_stride`, `max_frames`, `mean`, `std`, `split`, `latents`, `masks`, `species`, `call_types`, `splits`.

### DataLoader Builders

#### `make_balanced_loader` *(for training)*
Uses `WeightedRandomSampler(replacement=True)` with inverse-frequency weights over `(species, call_type)` pairs so rare primate species/call types are sampled equally during training.

| Argument | Type | Default | Description |
|---|---|---|---|
| `dataset` | `CachedLatentDataset` | *(required)* | Training split dataset |
| `batch_size` | `int` | *(required)* | Batch size |
| `num_workers` | `int` | `2` | PyTorch DataLoader worker count |
| `pin_memory` | `bool` | `True` | Pin host memory for faster GPU transfer |

#### `make_eval_loader` *(for validation & testing)*
Standard sequential `DataLoader(..., shuffle=False)` without replacement so every held-out clip is evaluated exactly once in deterministic order. Accepts the same arguments `(dataset, batch_size, num_workers=2, pin_memory=True)`.

### Python API
```python
from dataset import CachedLatentDataset, make_balanced_loader, make_eval_loader

train_ds = CachedLatentDataset("data/latents/latents_encodec.pt", split="train")
val_ds = CachedLatentDataset("data/latents/latents_encodec.pt", split="val")
test_ds = CachedLatentDataset("data/latents/latents_encodec.pt", split="test")

train_loader = make_balanced_loader(train_ds, batch_size=32)
val_loader = make_eval_loader(val_ds, batch_size=32)
test_loader = make_eval_loader(test_ds, batch_size=32)
```