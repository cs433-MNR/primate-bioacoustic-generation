# End-to-End Reproducibility Guide

Step-by-step instructions to reproduce every dataset artifact, model version, and evaluation benchmark from zero.

> **Config convention:** This guide summarizes only the decisive hyperparameters that differentiate each model version. For complete parameter lists (optimizer betas, schedulers, W&B preview settings, logging paths), refer directly to the linked Hydra YAML files under [`configs/`](../configs/).

---

## Stage 0 — Environment & External Assets

Requires **Python 3.12** (`.python-version`).

1. **Obtain & place non-public UNINE assets (gitignored; access must be requested from the Institute of Biology or the Machine Learning Systems Lab, University of Neuchâtel):**
   - Non-public 48 kHz Taï primate corpus & annotations (excluded for data-sharing and wildlife-conservation reasons) -> `data/DataTaiNationalPark/`
   - Currently non-public UNINE `taiprimates` repository (`tai-primate-m8` MixIT separator + pretrained AVEX probes) -> `external/bio-acoustics-main/`
2. **Authenticate Hugging Face** (required for gated `stabilityai/stable-audio-open-1.0` / AutoencoderOobleck):
   ```bash
   uv run hf auth login
   ```
3. **Install exact locked environment (`uv.lock`) and run smoke tests:**
   ```bash
   uv venv --python 3.12
   uv sync --all-extras
   uv run pytest
   ```

---

## Stage 1 — Dataset Extraction & Canonical Splits

All models share the exact same **MixIT-cleaned clips** (`data/clips_mixit/`) and **bout-grouped stratified `70 / 15 / 15` split** (`1,879 train / 404 val / 403 test`, 10 active `(species, calltype)` pairs, zero recording-bout overlap, `seed=42`).

```bash
# Primary generative dataset: 22.05 kHz MixIT separation (tai-primate-m8) + spectral-gating fallback + auto-split
uv run primate-mixit

# Optional baseline used in preprocessing audit (notebooks/02_preprocessing.ipynb):
uv run primate-extract
```

- **Configs:** [`configs/dataset/extract_mixit.yaml`](../configs/dataset/extract_mixit.yaml), [`configs/dataset/extract_denoise.yaml`](../configs/dataset/extract_denoise.yaml)
- **Outputs:** `data/clips_mixit/*.wav` + `data/clips_mixit/index.csv` (with `split` column)

---

## Stage 2 — Precomputed Representations & REPA Caches

Precompute frozen codec latents (with train-only per-channel z-score stats) and aligned frame-level AVEX/AVES teacher embeddings (`esp_aves2_sl_beats_all`, 768-d) once before training DiT or TangoFlux:

```bash
# Codec latent caches (configs/encoding/*.yaml)
uv run primate-encode --config-name encodec       # -> data/latents/latents_encodec.pt      (24 kHz, 75.0 Hz, d=128, 3s)
uv run primate-encode --config-name oobleck_10s   # -> data/latents/latents_oobleck_10s.pt  (44.1 kHz, 21.5 Hz, d=64, 10s)
uv run primate-encode --config-name vocos         # -> data/latents/latents_vocos_5s.pt     (24 kHz, 93.8 Hz, d=100, 5s)
# Optional codec audit only:
uv run primate-encode --config-name dac           # -> data/latents/latents_dac.pt          (24 kHz, 75.0 Hz, d=1024, 3s)

# Frame-level REPA teacher caches (required for SmallAudioDiT v1, v2, v3, and Vocos)
uv run python src/dataset/encode_repa.py --latent_cache data/latents/latents_oobleck_10s.pt --mode frame
uv run python src/dataset/encode_repa.py --latent_cache data/latents/latents_vocos_5s.pt --mode frame
```

*(F5-TTS computes 24 kHz log-mel spectrograms on the fly; VampNet auto-encodes and caches 44.1 kHz LAC RVQ tokens to `data/vampnet_tokens/` on first run.)*

---

## Stage 3 — Model-by-Model Pipelines

### Track A — `SmallAudioDiT` (From Scratch)

All variants share: `AdamW` (`lr=3e-4`, `wd=0.05`), `CosineAnnealingLR` (`eta_min=1e-6`), `batch_size=32`, `t_sampling=mixed`, `cfg_drop=0.15`, `ema_decay=0.995`, `val_seed=42`, and 40-step `midpoint` ODE inference. Full configs live in [`configs/dit/`](../configs/dit/).

| Version | Config | Required Caches | Arch (`D/L/H`, Params) | Key Differentiating Settings | Best Checkpoint |
|---|---|---|---|---|---|
| **v0 EnCodec** | [`dit_encodec.yaml`](../configs/dit/dit_encodec.yaml) | `latents_encodec.pt` | `192/4/4` (2.85M) | 3s, additive cond, `pair` `alpha=0.5`, 400 ep | `out/dit_encodec/dit_encodec.pt` |
| **v0 Oobleck 192** | [`dit_oobleck.yaml`](../configs/dit/dit_oobleck.yaml) | `latents_oobleck_10s.pt` | `192/4/4` (2.82M) | 10s, additive cond, `pair` `alpha=0.5`, 400 ep | `out/dit_oobleck/dit_oobleck.pt` |
| **v0 Oobleck 256** | [`dit_oobleck_256.yaml`](../configs/dit/dit_oobleck_256.yaml) | `latents_oobleck_10s.pt` | `256/6/8` (7.35M) | 10s, additive cond, `pair` `alpha=0.75`, 400 ep | `out/dit_oobleck_256/dit_oobleck.pt` |
| **v1 REPA** | [`dit_oobleck_repa.yaml`](../configs/dit/dit_oobleck_repa.yaml) | `latents_oobleck_10s.pt` + `repa_oobleck_10s_frame.pt` | `192/4/4` (2.87M) | + Duration cond, length-bucketed, const REPA `0.5`, 400 ep | `out/dit_oobleck_repa/dit_oobleck.pt` |
| **v2 Anti-Collapse** | [`dit_oobleck_v2.yaml`](../configs/dit/dit_oobleck_v2.yaml) | `latents_oobleck_10s.pt` + `repa_oobleck_10s_frame.pt` | `256/6/8` (7.44M) | + `hierarchical` `alpha=0.6`, aug (`shift=4, jit=0.03, mixup=0.15`), REPA `0.25->0.0`, Interval CFG `[0.15, 0.80]` (`1.8/2.5`), 300 ep | `out/dit_oobleck_v2/dit_oobleck.pt` |
| **v3 Oobleck *(main)*** | [`dit_oobleck_v3.yaml`](../configs/dit/dit_oobleck_v3.yaml) | `latents_oobleck_10s.pt` + `repa_oobleck_10s_frame.pt` | `256/6/8` (7.63M) | v2 + **`JointCondMLP`** + REPA floor `0.30->0.10`, 300 ep | `out/dit_oobleck_v3/dit_oobleck.pt` |
| **Vocos *(main)*** | [`dit_vocos.yaml`](../configs/dit/dit_vocos.yaml) | `latents_vocos_5s.pt` + `repa_vocos_5s_frame.pt` | `256/6/8` (7.46M) | 5s log-mel, additive + Duration, `hierarchical` `alpha=0.6`, bucketed, aug (`shift=8, jit=0.02, mixup=0.0`), REPA `0.30->0.10`, 250 ep | `out/dit_vocos/dit_vocos.pt` |

```bash
# Train any version (replace <preset> with any config name in the table above)
uv run python src/dit/trainer.py --config-name <preset>

# Example — reproduce the two main test-benchmark DiT models:
uv run python src/dit/trainer.py --config-name dit_oobleck_v3
uv run python src/dit/trainer.py --config-name dit_vocos

# Synthesize from any trained preset:
uv run python src/dit/generation.py --config-name dit_vocos \
  generation.species=Diana generation.calltype=Contact generation.n_samples=4 generation.seed=42
```

---

### Track B — `TangoFlux` (General-Audio Pretrained, 515M)

All variants inherit [`tangoflux_base.yaml`](../configs/tangoflux/tangoflux_base.yaml) and use `data/latents/latents_oobleck_10s.pt` padded to `T=645` (30s), per-clip MSE (`pad_loss_weight=0.15`), `t_sampling=logit_normal`, `sampler_alpha=0.75`, effective `batch_size=32`, `ema_decay=0.995`, `bf16`, frozen text stream (`freeze_text_stream=true`), and 40-step `euler` ODE (`cfg_scale=3.5`). Full configs live in [`configs/tangoflux/`](../configs/tangoflux/).

| Version | Config | Adaptation Scope & Trainable Params | Conditioning | LR (`class_mult`) & Epochs | Best Checkpoint |
|---|---|---|---|---|---|
| **Zero-Shot** | `tangoflux_base.yaml` (`zero_shot=true`) | None (0.0M) | Pretrained Flan-T5 only | — | *(pretrained HF weights)* |
| **v2 Text-Only LoRA** | [`tangoflux_lora_text_only.yaml`](../configs/tangoflux/tangoflux_lora_text_only.yaml) | Audio Attn LoRA `r=16` (3.60M / 0.70%) | Flan-T5 + `fc` | `1e-4` / 80 ep | `out/tangoflux/tangoflux_lora.pt` |
| **v2 Hybrid LoRA** | [`tangoflux_lora.yaml`](../configs/tangoflux/tangoflux_lora.yaml) | Audio Attn LoRA `r=16` (4.13M / 0.79%) | Hybrid (Flan-T5 + class residuals & tokens) | `1e-4` (`5x`) / 80 ep | `out/tangoflux_hybrid/tangoflux_hybrid.pt` |
| **v3 Expanded LoRA *(main)*** | [`tangoflux_lora_large.yaml`](../configs/tangoflux/tangoflux_lora_large.yaml) | Audio Attn + FFN/MLP + AdaLN LoRA `r=64` (36.25M / 6.55%) | Hybrid | `5e-5` (`6x`) / 80 ep | `out/tangoflux_hybrid_large/tangoflux_hybrid_large.pt` |
| **v4 Audio Full FT *(main)*** | [`tangoflux_full_finetune.yaml`](../configs/tangoflux/tangoflux_full_finetune.yaml) | All audio-stream weights (`lora_r=0`, 403.88M / 77.89%) | Hybrid | `1e-5` (`25x`), `wd=0.05` / 50 ep | `out/tangoflux_hybrid_fullft/tangoflux_hybrid_fullft.pt` |

*(On 32 GB GPUs, use `tangoflux_5090_lora_large` / `tangoflux_5090_full_finetune` for identical hyperparameters with higher throughput.)*

```bash
# Train main TangoFlux models
uv run python src/tangoflux/trainer.py --config-name tangoflux_lora_large
uv run python src/tangoflux/trainer.py --config-name tangoflux_full_finetune

# Synthesize (zero-shot or fine-tuned)
uv run python src/tangoflux/generation.py generation.zero_shot=true generation.species=Diana generation.calltype=Alarm
uv run python src/tangoflux/generation.py --config-name tangoflux_lora_large generation.species=Diana generation.calltype=Contact
```

---

### Track C — `F5-TTS` (Human-Speech Pretrained, 337.1M)

Full fine-tuning of `SWivid/F5-TTS` v1 Base on 24 kHz 100-bin log-mel spectrograms (`charactr/vocos-mel-24khz`). Base config: [`configs/f5tts/f5tts.yaml`](../configs/f5tts/f5tts.yaml).

- **Reported run hyperparameters** (matches `out/f5tts_model/config.yaml`, trained on an 8 GB RTX 4060): `max_sec=3.0`, `template="{species} {calltype}"`, `lr=1e-5`, `wd=1e-2`, `warmup_steps=200`, `epochs=50`, `batch_size=16`, `optimizer=adamw8bit`, `ema_decay=0`, `grad_checkpointing=true`, `precision=bf16`, `infill_frac=[0.7, 1.0]`, `audio_drop_prob=0.3`, `cond_drop_prob=0.2`, `balanced_alpha=0.5`, `seed=42`.
- **Inference defaults:** `prompt_mode=none` (fair label-only comparison; `clip` optional), `steps=32`, `cfg_strength=2.0`, `sway_sampling_coef=-1.0`.

```bash
# Zero-shot original F5-TTS baseline
uv run python src/f5tts/generate.py generation.ckpt=null generation.tag=original generation.prompt_mode=none

# Reproduce reported Full FT run (8 GB VRAM settings; omit overrides on >=24 GB GPUs to use fp32 AdamW + EMA)
uv run python src/f5tts/train.py \
  train.optimizer=adamw8bit train.batch_size=16 train.ema_decay=0 train.grad_checkpointing=true

# Generate label-only samples (best.pt selected by lowest val_loss, epoch 36)
uv run python src/f5tts/generate.py generation.prompt_mode=none
```

---

### Track D — `VampNet` (Music-Pretrained Masked Tokens, 608.5M)

Two-stage full fine-tuning (`coarse` codebooks 0–3, then `c2f` codebooks 4–13) on frozen 44.1 kHz LAC RVQ tokens (`hugggof/vampnet`, 14 codebooks, 57.4 Hz) with learned per-frame `(species, calltype, active)` label control. Base config: [`configs/vampnet/vampnet.yaml`](../configs/vampnet/vampnet.yaml).

- **Reported run hyperparameters** (matches `out/vampnet_coarse/config.yaml` and `out/vampnet_c2f/config.yaml`): `window_sec=3.0`, `label_ctrl=true`, `cfg_dropout_prob=0.2`, `optimizer=adamw`, `lr=1e-5`, `wd=1e-2`, `warmup_steps=200`, `epochs=50`, `ema_decay=0.999`, `label_smoothing=0.1`, `balanced_alpha=0.5`, `precision=bf16`, `seed=42`, with `batch_size=16` (`coarse`) and `batch_size=20` (`c2f`).
- **Inference defaults:** `prompt_mode=none` (label-only; `vamp` optional), `coarse_steps=24`, `c2f_steps=2`, `cfg_scale=3.0`, `temperature=1.0`.

```bash
# Zero-shot original VampNet baseline
uv run python src/vampnet/generate.py generation.coarse_ckpt=null generation.c2f_ckpt=null generation.tag=original

# Stage 1: Coarse transformer (auto-builds data/vampnet_tokens/ cache)
uv run python src/vampnet/train.py stage=coarse train.batch_size=16

# Stage 2: Coarse-to-fine transformer
uv run python src/vampnet/train.py stage=c2f train.batch_size=20

# Generate label-only samples using both best checkpoints
uv run python src/vampnet/generate.py generation.prompt_mode=none
```

---

## Stage 4 — Unified Evaluation & Report Figures

All final numbers and plots in the report are produced via the notebooks in [`notebooks/`](../notebooks/) using the shared metrics in [`src/eval/`](../src/eval/README.md):

1. **Data, preprocessing & codec audits:** Run `01_dataset.ipynb`, `02_preprocessing.ipynb`, and `03_codecs.ipynb`.
2. **Model-family validation ablations (80 clips/model on `val`):** Run `04_dit.ipynb` and `05_tangoflux.ipynb`.
3. **Final held-out `test` benchmark:** Run [`notebooks/08_eval.ipynb`](../notebooks/08_eval.ipynb) — generates/loads `200` clips per model (`10 active pairs x 20 clips`, duration-matched to `test`, fixed seed) and evaluates against `Real (test)` (`N=163`, capped at 30/pair) and `Real (train)` (`N=307`, capped at 40/pair) across 16 kHz AVEX, 32 kHz Perch 2.0 ONNX, cosine FD/MMD/PRDC/NDB/JSD, memorization diagnostics, and native-SR acoustic Wasserstein-1 drift.
   - To skip retraining the 6 final models, download the pre-trained `.pt` weights into [`models/`](../models/README.md) from [EPFL OneDrive](https://epflch-my.sharepoint.com/:f:/g/personal/nicola_rauseo_epfl_ch/IgBk9PPBSDtYS7ZBIClyjb4aARvNcyNb_e-BRJ2-G2MIht8?e=v0xyHK) (`@epfl.ch` access); `08_eval.ipynb` detects `models/*.pt` automatically and falls back to `out/` otherwise. Intermediate ablation checkpoints (`04_dit.ipynb`, `05_tangoflux.ipynb`) are available on request. A databank of clips is already present in [`notebooks/eval/samples`](../notebooks/eval/samples/)
