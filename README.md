# Generative Audio Synthesis for Primate Vocalizations

**Authors**: Mohamed Amine Dafer, Nicola Rauseo,  Ruhao Tian

---

Conditional generative audio synthesis across 6 Taï National Park primate species and 5 behavioral call types (10 active pairs, 2,686 annotated calls), developed for **EPFL CS-433 (Machine Learning — ML4Science)** in collaboration with the **Machine Learning Systems Lab (University of Neuchâtel, UNINE)**.

We compare four generative audio paradigms under identical bout-grouped splits (`70 / 15 / 15`), MixIT-cleaned inputs, and a four-axis evaluation suite (16 kHz AVEX, 32 kHz Google Perch 2.0, distribution/memorization metrics, and full-band acoustics).

---

## Methods & Models Overview

| Track / Model | Pre-training Prior | Frozen Audio Representation | Conditioning | Trainable / Total Params | Module & Configs |
|---|---|---|---|---|---|
| **SmallAudioDiT (v0–v3)** | None (from scratch) | Oobleck VAE (44.1 kHz, 21.5 Hz, 64-d) | Sp/Ct emb (`JointCondMLP` + `Duration`) + REPA | 2.8M–7.6M (100%) | [`src/dit/`](src/dit/README.md) · [`configs/dit/`](configs/dit/) |
| **SmallAudioDiT (Vocos)** | None (from scratch) | Log-Mel + Vocos (24 kHz, 93.8 Hz, 100-d) | Sp/Ct emb + `Duration` + REPA | 7.5M (100%) | [`src/dit/`](src/dit/README.md) · [`dit_vocos.yaml`](configs/dit/dit_vocos.yaml) |
| **TangoFlux (LoRA / Full FT)** | General audio (515M) | Oobleck VAE (44.1 kHz, 21.5 Hz, 64-d) | Flan-T5 + hybrid `ClassResidualAdapter` + Dur | 4.1M / 36.3M / 403.9M | [`src/tangoflux/`](src/tangoflux/README.md) · [`configs/tangoflux/`](configs/tangoflux/) |
| **F5-TTS (Full FT)** | Human speech (337M) | Log-Mel + Vocos (24 kHz, 93.8 Hz, 100-d) | Char text (`species calltype`) + infilling | 337.1M (100%) | [`src/f5tts/`](src/f5tts/README.md) · [`configs/f5tts/`](configs/f5tts/) |
| **VampNet (Coarse + C2F)** | Music audio (609M) | LAC RVQ (44.1 kHz, 57.4 Hz, 14 codebooks) | Per-frame one-hot Sp/Ct + active mask | 608.5M (100%) | [`src/vampnet/`](src/vampnet/README.md) · [`configs/vampnet/`](configs/vampnet/) |

---

## Repository Organization

```text
.
├── configs/                 # Hydra YAML configs (dataset, encoding, dit, tangoflux, f5tts, vampnet)
├── data/                    # Local datasets & precomputed caches (gitignored)
├── docs/                    # Detailed CLI docs & per-model results
├── external/                # External repos (gitignored: external/bio-acoustics-main/)
├── models/                  # Downloaded final checkpoints (.pt gitignored; see models/README.md)
├── notebooks/               # Analysis, ablations, and cross-model evaluation notebooks (01..08)
├── out/                     # Checkpoints, generated audio, and logs (gitignored)
├── tests/                   # Smoke & unit tests (pytest)
└── src/
    ├── codec/               # Unified continuous latent wrappers (EnCodec, DAC, Oobleck, Vocos)
    ├── dataset/             # Extraction (denoise/MixIT), bout-grouped splitting, latent & REPA caches
    ├── dit/                 # From-scratch SmallAudioDiT (OT-CFM + REPA + Interval CFG)
    ├── tangoflux/           # TangoFlux MMDiT LoRA & audio-stream full fine-tuning
    ├── f5tts/               # F5-TTS v1 Base full fine-tuning & inference
    ├── vampnet/             # VampNet coarse + c2f masked token fine-tuning & inference
    ├── finetune_common/     # Shared utilities for F5-TTS and VampNet fine-tuning
    ├── eval/                # AVEX, Perch 2.0 (ONNX), FD/MMD/PRDC, memorization, acoustics & plots
    ├── monitoring/          # W&B logging utilities
    ├── utils/               # Shared audio, label, and device utilities
    └── viewer/              # Spectrogram & waveform plotting helpers
```

---

## Installation & External Assets

Requires **Python 3.12** (`.python-version`).

### 1. External Data & Repositories (Not Tracked in Git)
Full end-to-end reproduction requires two **non-public assets** from the **Institute of Biology** and/or the **Machine Learning Systems** Lab (University of Neuchâtel, UNINE), both excluded from this repository (access must be requested directly from UNINE):
- **Taï Primate Corpus (`data/DataTaiNationalPark/`):** Non-public 48 kHz field recordings and annotations owned by UNINE and field collaborators.
- **TaiPrimates Codebase (`external/bio-acoustics-main/`):** Currently non-public UNINE `taiprimates` repository, placed at `external/bio-acoustics-main/` before syncing dependencies (`pyproject.toml` installs it as an editable local source for the `tai-primate-m8` MixIT separator and pretrained 16 kHz AVEX probes).
- **Open-Source Hugging Face Models:** AutoencoderOobleck (`stabilityai/stable-audio-open-1.0`) is gated — accept its terms on Hugging Face and authenticate via `uv run hf auth login`. Vocos (`charactr/vocos-mel-24khz`), TangoFlux (`declare-lab/TangoFlux`), F5-TTS (`SWivid/F5-TTS`), VampNet (`hugggof/vampnet`), and Perch 2.0 ONNX (`justinchuby/Perch-onnx`) download automatically on first run.
- **Trained Model Checkpoints (`models/`):** The 6 final benchmarked models are hosted on [EPFL OneDrive](https://epflch-my.sharepoint.com/:f:/g/personal/nicola_rauseo_epfl_ch/IgBk9PPBSDtYS7ZBIClyjb4aARvNcyNb_e-BRJ2-G2MIht8?e=v0xyHK) (restricted to `@epfl.ch` accounts for academic review and conservation precautions). Download the `.pt` files into `models/` (see [`models/README.md`](models/README.md)); [`notebooks/08_eval.ipynb`](notebooks/08_eval.ipynb) automatically uses `models/` before falling back to local training runs in `out/`. Older intermediate ablation checkpoints (`04_dit.ipynb`, `05_tangoflux.ipynb`) are not hosted to save space and are available on request (or reproducible via [`docs/reproducibility.md`](docs/reproducibility.md)).

### 2. Python Environment

**Option 1 — `uv` (Recommended, exact lockfile via `uv.lock`):**
```bash
uv venv --python 3.12
uv sync --all-extras       # installs base + eval, notebooks, dac, f5tts, vampnet, dev
```
Or install only the extras you need (`--extra eval`, `--extra notebooks`, `--extra dac`, `--extra f5tts`, `--extra vampnet`, `--extra dev`).

**Option 2 — `pip` fallback:**
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```
*(Note: `uv sync` is strongly recommended because `pip` ignores `[tool.uv] override-dependencies` resolving `protobuf` and `encodec` conflicts across extras.)*

---

## End-to-End Reproduction

Full reproduction instruction in [docs/repdoducibility.md](docs/reproducibility.md).

### Step 1: Extract & Split Dataset
Runs 22.05 kHz MixIT source separation (`tai-primate-m8`) with automatic spectral-gating fallback and generates the canonical bout-grouped stratified `70 / 15 / 15` split in `data/clips_mixit/index.csv` (see [`src/dataset/README.md`](src/dataset/README.md)):
```bash
uv run primate-mixit
# Spectral-gating baseline (optional):
# uv run primate-extract
```

### Step 2: Precompute Latent & REPA Caches
Encode frozen codec latents and frame-level AVEX/AVES teacher embeddings (see [`src/codec/README.md`](src/codec/README.md)):
```bash
uv run primate-encode --config-name oobleck_10s
uv run primate-encode --config-name vocos
uv run python src/dataset/encode_repa.py --latent_cache data/latents/latents_oobleck_10s.pt --mode frame
uv run python src/dataset/encode_repa.py --latent_cache data/latents/latents_vocos_5s.pt --mode frame
```

### Step 3: Train Models
Each model shares the exact same `train / val / test` split. See each module's README for full presets and Hydra overrides:
```bash
# 1. From-scratch SmallAudioDiT (Oobleck v3 or Mel+Vocos)
uv run python src/dit/trainer.py --config-name dit_oobleck_v3
uv run python src/dit/trainer.py --config-name dit_vocos

# 2. TangoFlux (Expanded Audio LoRA r=64 or Audio-Stream Full FT)
uv run python src/tangoflux/trainer.py --config-name tangoflux_lora_large
uv run python src/tangoflux/trainer.py --config-name tangoflux_full_finetune

# 3. F5-TTS Full FT
uv run python src/f5tts/train.py

# 4. VampNet Full FT (coarse then coarse-to-fine)
uv run python src/vampnet/train.py
uv run python src/vampnet/train.py stage=c2f
```

### Step 4: Synthesize & Evaluate
Generate conditioned clips via each model's CLI (`src/dit/generation.py`, `src/tangoflux/generation.py`, `src/f5tts/generate.py`, `src/vampnet/generate.py`) and run the unified four-axis evaluation suite ([`src/eval/README.md`](src/eval/README.md)) via [`notebooks/08_eval.ipynb`](notebooks/08_eval.ipynb).

### Notebooks Map (`notebooks/`)
| Notebook | Purpose |
|---|---|
| `01_dataset.ipynb` | Corpus EDA, duration profiles, 48 kHz spectral audit, and bout-grouped split verification |
| `02_preprocessing.ipynb` | Raw vs. spectral gating vs. MixIT comparison (spectrograms & validation AVEX benchmark) |
| `03_codecs.ipynb` | Frozen codec round-trip audit (`EnCodec`, `DAC`, `Oobleck`, `Vocos`) & latency/footprint analysis |
| `04_dit.ipynb` | `SmallAudioDiT` ablations (`v0`–`v3`, `Vocos`), CFG/solver sweeps, and validation diagnostics |
| `05_tangoflux.ipynb` | TangoFlux fine-tuning trajectory (zero-shot, `v1`–`v4` LoRA / Full FT) and diagnostics |
| `08_eval.ipynb` | Final held-out `test` cross-model benchmark (AVEX, Perch 2.0, FD/MMD/PRDC, memorization, acoustics, spectrograms) |

---

## Tests & Documentation

```bash
# Run all smoke & unit tests
uv run pytest

# Generate HTML API documentation in docs/api/ (Google docstring style)
uv run --with pdoc pdoc --docformat google -o docs/api \
  codec dataset dit eval f5tts finetune_common monitoring tangoflux utils vampnet viewer
```

See [`docs/reproducibility.md`](docs/reproducibility.md) for the complete from-zero reproduction playbook covering every model version and config.

---

## Acknowledgements & External Resources

- **Collaborators & Data:** We thank Prof.~Lydia~Y.~Chen and the Machine Learning Systems Lab at the University of Neuch{\^a}tel (UNINE) for hosting this project, and in particular Malan Abele and Zixuan Xia for their guidance, insights, and feedback during the project. Bastien Gosse and the field team for collecting and annotating the Taï National Park primate vocalization corpus, the authors of the UNINE `taiprimates` codebase (MixIT separation, preprocessing, and pretrained AVEX probes), and the EPFL CS-433 teaching staff.
- **External Models & Libraries:** Built with PyTorch, Hydra/OmegaConf, Hugging Face `diffusers`/`peft`, [EnCodec](https://github.com/facebookresearch/encodec), [DAC](https://github.com/descriptinc/descript-audio-codec), [Stable Audio Open / AutoencoderOobleck](https://huggingface.co/stabilityai/stable-audio-open-1.0), [Vocos](https://huggingface.co/charactr/vocos-mel-24khz), [TangoFlux](https://huggingface.co/declare-lab/TangoFlux), [F5-TTS](https://github.com/SWivid/F5-TTS), [VampNet](https://github.com/hugofloresgarcia/vampnet), [AVEX / AVES](https://github.com/earthspecies/aves), and [Google Perch 2.0 ONNX](https://huggingface.co/justinchuby/Perch-onnx).
