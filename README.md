# Bioacoustic Generation of Primate Calls

## Current Implemented Methods

* [Diffusion Transformer (DiT) (`src/dit/`)](src/dit/README.md): a from-scratch Diffusion Transformer (`SmallAudioDiT`) trained with Optimal-Transport Conditional Flow Matching on continuous codec latents (Oobleck / EnCodec).
* [TangoFlux LoRA Fine-Tuning (`src/tangoflux/`)](src/tangoflux/README.md): parameter-efficient LoRA fine-tuning of Declare Labs' 44.1 kHz TangoFlux MMDiT (~515M) on Oobleck latents with text + optional hybrid `(species, calltype)` conditioning.

## Trained Models Overview

## Repository Organization

The following file structure is used:

```text
.
├── configs/            # YAML configuration files (Hydra / OmegaConf)
├── data/               # Local datasets (gitignored, e.g. data/DataTaiNationalPark/)
├── external/           # External repositories (gitignored, e.g. external/bio-acoustics-main/)
├── notebooks/          # End-to-end analysis, verification, and cross-model eval notebooks (01..08)
├── out/                # Generated outputs, checkpoints, and artifacts (gitignored)
└── src/                # Python package source
    ├── codec/          # Setup of multiple audio codecs for latent representation
    ├── dataset/        # All code related to the preparation of the dataset
    ├── dit/            # From-scratch Diffusion Transformer (SmallAudioDiT)
    ├── eval/           # Evaluation metrics and AVEX classification utilities
    ├── monitoring/     # Experiment tracking and W&B logging (wandb_logger.py)
    ├── tangoflux/      # TangoFlux LoRA fine-tuning, flow matching, and synthesis
    ├── utils/          # Shared audio and general utilities (audio.py, utils.py)
    └── viewer/         # Audio plotting and visualization helpers (audio_plots.py)
```

### Setup Notes
- **`external/`**: Place the external `taiprimates` repository at `external/bio-acoustics-main/` before installing dependencies (`pyproject.toml` references it as an editable local source).
- **`data/`**: Store raw and processed datasets here (e.g., `data/DataTaiNationalPark/`).
- **`configs/`**: Place your YAML config files here for running experiments.


## Installation

Requires **Python 3.12** and the external `taiprimates` repository placed in `external/bio-acoustics-main/`.

#### Option 1: Using `uv` (Recommended)

```bash
uv venv --python 3.12
uv sync
```

Optional extras can be installed all at once or combined together (note: `uv sync` is exact, so pass `--all-extras` or list every `--extra` you want active):

```bash
uv sync --all-extras       # install all optional extras (eval, notebooks, dac, dev)
uv sync --extra eval       # AVEX pretrained classifier evaluation
uv sync --extra notebooks  # Jupyter kernel (ipykernel) for notebooks/
uv sync --extra dac        # Descript Audio Codec (DAC)
uv sync --extra dev        # pytest
```

> **Note:** `pyproject.toml` forces `protobuf>=3.20.2` via `[tool.uv] override-dependencies` to resolve a version conflict between `descript-audiotools` (`protobuf<3.20`) and `avex` (`protobuf>=3.20.2`).

#### Option 2: Without `uv` (`pip`)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```


## Run 

### 1. Extract & Prepare Dataset

Denoising code, pipelines, and setup are adapted from the **taiprimates bio-acoustics codebase**, with all original training work and setup developed by its authors.


#### a. Denoising
To extract and denoise from the DataTaiNationalPark VocalSequence dataset use:

```bash
primate-extract # or
python src/dataset/extract_denoise.py 
```

The default configuration returns a dataset called `clips_denoised_075` in `data/` according to the configuration in[`config/dataset/extract_denoised`](./configs/dataset/extract_denoise.yaml).

Note that it creates already train, test and validation splits (as a column in the CSV) according to stratified greedy deficit assignment, such that all `(species, calltype)` are represented in each split of the dataset.

Refer to [docs/dataset.md](./docs/dataset.md) for more information.

#### b. MixIt Audio separation

Denoisign alone some general noise, but it is insufficient to remove stationary frequency bands from other animal sounds or the wind. 

Run the `mixit_m8_tai` sound separator from `TaiPrimates` on the entire dataset using

```bash
primate-mixit # or
python src/dataset/extract_mixit.py 
```

The default configuration returns a the sound-separated dataset in  `clips_mixit` in `data/` according to the configuration in[`config/dataset/extract_mixit`](./configs/dataset/extract_mixit.yaml).

Refer to [docs/dataset.md](./docs/dataset.md) for more information. 


## Documentation 

Check [docs](docs/) for full code documentation with implementations details and usage of commands.

> Use [Google styleguide](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) formatting for docstrings

Produce the HTML docs in `docs/api` by running

```bash 
uv run --with pdoc pdoc --docformat google -o docs/api codec dataset dit eval monitoring utils viewer    
```


## Tests

A series of smoke tests to run before execution of the codebase to assure correct working can be found in `tests/` folder. To run all of them use:

```bash
uv run pytest
```

