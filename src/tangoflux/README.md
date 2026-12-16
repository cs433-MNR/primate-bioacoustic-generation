# TangoFlux Fine-Tuning (`src/tangoflux/`)

Fine-tuning pipeline for [Declare Labs' TangoFlux](https://huggingface.co/declare-lab/TangoFlux) (~515M-parameter Flux MMDiT, 44.1 kHz stereo, up to 30s) on primate vocalizations using Rectified Flow Matching. Reuses the precomputed `AutoencoderOobleck` latent cache from [`src/dataset/`](../dataset/README.md).

```text
src/tangoflux/
├── __init__.py    # Public exports
├── backbone.py    # Vendored TangoFlux backbone + strict safetensors loader
├── prompts.py     # Canonical primate prompts + cached frozen Flan-T5-large embeddings
├── model.py       # PEFT LoRA / audio-stream full-FT wrapper, ClassResidualAdapter, TrainableEMA
├── flow.py        # Rectified Flow loss (t=0 data -> t=1 noise) & Euler/Midpoint ODE sampler (+ SDEdit)
├── trainer.py     # Hydra training loop (grad accum, bf16, CPU-offloaded EMA, W&B previews, resume)
├── generation.py  # Zero-shot & fine-tuned synthesis, SDEdit, CLI, and evaluation helpers
└── README.md
```

---

## Architecture

TangoFlux operates in continuous `AutoencoderOobleck` latent space (`D_lat = 64`, `stride = 2048`, `21.53 Hz`, padded to `T = 645` frames):

- **Frozen Audio VAE (`AutoencoderOobleck`):** Encodes/decodes 44.1 kHz stereo waveforms to/from 64-channel latents (decoded only at preview/generation time).
- **Hybrid Conditioning (default):**
  - **Frozen `Flan-T5-large` + `duration_embedder`:** Encodes canonical text prompts (`encoder_hidden_states`) and clip duration (concatenated as a duration token); mean-pooled text features pass through trainable `fc` into `pooled_projections`.
  - **Trainable `ClassResidualAdapter` (`use_class_residuals=true`, `use_class_tokens=true`):** Zero-initialized `(species, calltype)` embeddings (with CFG null rows) added to both `pooled_projections` (global AdaLN modulation) and `encoder_hidden_states` (2 extra tokens for joint attention). Contributes exact `0.0` at step 0, preserving pretrained behavior while enabling explicit class separation and decomposed CFG.
- **Flux MMDiT Backbone (`FluxTransformer2DModel`, 6 dual-stream + 18 single-stream blocks):** Predicts the rectified-flow velocity field (`v = x_1 - x_0`, `t=0` data -> `t=1` noise). **Text-stream projections (`add_*`, `ff_context`, `norm1_context`, `context_embedder`, 114.4M params) are always kept frozen** to prevent conditioning collapse; only the audio stream is adapted via LoRA or full fine-tuning.

```mermaid
flowchart TD
    subgraph Inputs["Inputs"]
        XT["Noisy Oobleck Latent x_t: (B, 645, 64)"]
        T["Timestep t in [0, 1]"]
        TXT["Primate Prompt (text)"]
        DUR["Duration (sec)"]
        CLS["Species & CallType IDs"]
    end

    subgraph Cond["Hybrid Conditioning"]
        T5["Frozen Flan-T5-large"]
        DEMB["Frozen duration_embedder"]
        FC["Trainable fc (mean-pool -> pooled_proj)"]
        CRES["Trainable ClassResidualAdapter (zero-init)"]
        POOLED["pooled_projections (Global AdaLN)"]
        TOKENS["encoder_hidden_states [text; dur; sp; ct]"]

        TXT --> T5 --> FC --> POOLED
        T5 --> TOKENS
        DUR --> DEMB --> TOKENS
        CLS --> CRES
        CRES -- "extra_pooled" --> POOLED
        CRES -- "extra_tokens (2)" --> TOKENS
    end

    subgraph Backbone["FluxTransformer2DModel (6 Dual + 18 Single Blocks)"]
        TSTREAM["Text Stream (114.4M): FROZEN (add_*, ff_context, norm1_context)"]
        ASTREAM["Audio Stream (402.3M): TRAINABLE (LoRA r=16/64 or Full FT)"]
        JATTN["Joint Attention + Audio FFN/MLP + AdaLN"]
        TSTREAM --> JATTN
        ASTREAM --> JATTN
    end

    XT --> ASTREAM
    TOKENS --> TSTREAM
    POOLED -. "AdaLN" .-> Backbone
    T -. "timestep" .-> Backbone

    VPRED["Predicted Velocity v_pred: (B, 645, 64)"]
    LFM["Train Loss: Per-Clip Rectified Flow MSE (valid:1.0, pad:0.15)"]
    INF["Inference: Euler / Midpoint ODE + CFG -> Frozen Oobleck VAE -> 44.1 kHz Audio"]

    JATTN --> VPRED
    VPRED --> LFM
    VPRED -. "eval / synth" .-> INF
```

---

## Configurations & Presets (`configs/tangoflux/`)

All presets inherit from [`tangoflux_base.yaml`](../../configs/tangoflux/tangoflux_base.yaml) (per-clip normalized MSE with `pad_loss_weight=0.15`, `t_sampling=logit_normal`, `cfg_drop=0.15`, `sampler_alpha=0.75`, effective `batch_size=32`, `ema_decay=0.995`, `bf16`).

| Preset (`configs/tangoflux/`) | Adaptation Scope | Trainable Params | Conditioning | LR / Class Mult | Epochs |
|---|---|---:|---|---|---:|
| `tangoflux_lora_text_only.yaml` | Audio Attn LoRA (`to_q/k/v`, `to_out.0`), `r=16` | 3.60M (0.70%) | Text only (`Flan-T5` + `fc`) | `1e-4` / — | 80 |
| `tangoflux_lora.yaml` | Audio Attn LoRA (`to_q/k/v`, `to_out.0`), `r=16` | 4.13M (0.79%) | Hybrid (Text + Class residuals & tokens) | `1e-4` / `5x` | 80 |
| `tangoflux_lora_large.yaml` | Audio Attn + FFN/MLP + AdaLN LoRA (151 modules), `r=64` | 36.25M (6.55%) | Hybrid (Text + Class residuals & tokens) | `5e-5` / `6x` | 80 |
| `tangoflux_full_finetune.yaml` | Full Audio-Stream FT (`freeze_text_stream=true`) | 403.88M (77.89%) | Hybrid (Text + Class residuals & tokens) | `1e-5` / `25x` | 50 |

> **Hardware overrides:** `tangoflux_5090_lora_large.yaml` and `tangoflux_5090_full_finetune.yaml` keep identical hyperparameters to the presets above while adjusting `gradient_checkpointing`, `batch_size`, and `grad_accum_steps` for 32 GB GPUs.

**Key design choices:**
- **Frozen text stream (`freeze_text_stream=true`):** Adapting `add_*` text projections causes conditioning collapse into a single class average; freezing the text stream preserves prompt/class separation across both LoRA and Full FT.
- **Audio FFN + AdaLN adaptation (`lora_large` / `full_finetune`):** Attention-only LoRA (`r=16`) routes timing but leaves timbral FFN layers and per-block AdaLN frozen; expanding to FFN/MLP + AdaLN unlocks acoustic expressivity.
- **24 GB VRAM & disk safeguards (`full_finetune`):** `ema_offload_cpu=true` keeps fp32 EMA shadows in host RAM, `ckpt_dtype=bf16` halves checkpoint size (~1.6 GB), and `save_optimizer_in_best=false` writes AdamW state only to `*_last.pt`.

---

## Training

Prerequisite: precompute the Oobleck latent cache (`uv run primate-encode --config-name oobleck_10s`).

```bash
# Offline smoke tests
uv run pytest tests/test_tangoflux_smoke.py

# Standard LoRA (hybrid default) or text-only ablation
uv run python src/tangoflux/trainer.py --config-name tangoflux_lora
uv run python src/tangoflux/trainer.py --config-name tangoflux_lora_text_only

# Expanded-Capacity LoRA (r=64, Attn + FFN + AdaLN, 36.25M trainable)
uv run python src/tangoflux/trainer.py --config-name tangoflux_lora_large

# Audio-Stream Full Fine-Tuning (403.9M trainable, frozen text stream)
uv run python src/tangoflux/trainer.py --config-name tangoflux_full_finetune

# Resume from a checkpoint or override Hydra settings
uv run python src/tangoflux/trainer.py --config-name tangoflux_lora_large \
  train.resume=out/tangoflux_hybrid_large/tangoflux_hybrid_large_last.pt wandb.enabled=false
```

---

## Generation

`src/tangoflux/generation.py` supports zero-shot TangoFlux, LoRA checkpoints, and full-FT checkpoints using `euler` (default) or `midpoint` ODE sampling, standard or decomposed CFG (`cfg_species`, `cfg_call`), and SDEdit audio-to-audio editing (`source_wav`, `strength`).

```bash
# Zero-shot pretrained TangoFlux
uv run python src/tangoflux/generation.py generation.zero_shot=true \
  generation.species=Diana generation.calltype=Alarm

# Fine-tuned synthesis (Expanded LoRA or Full FT)
uv run python src/tangoflux/generation.py --config-name tangoflux_lora_large \
  generation.species=Diana generation.calltype=Contact generation.n_samples=4

uv run python src/tangoflux/generation.py --config-name tangoflux_full_finetune \
  generation.species=Badius generation.calltype=Copulation generation.cfg_scale=3.5
```

### Key Generation Settings (`generation:` in `configs/tangoflux/*.yaml`)

| Key | Default | Description |
|---|---|---|
| `ckpt`, `zero_shot` | `${train.ckpt}`, `false` | Fine-tuned checkpoint path; set `zero_shot=true` to sample base TangoFlux. |
| `species`, `calltype` | `Diana`, `Alarm` | Target class labels (mapped to canonical prompt + class adapter IDs). |
| `n_samples`, `duration` | `4`, `3.0` | Batch size and target clip duration in seconds. |
| `gen_frames` | `645` | Fixed latent length (`645` = 30s TangoFlux window; `null` = `ceil(duration * sr / stride)`). |
| `steps`, `solver` | `40`, `euler` | ODE steps and solver (`euler` or `midpoint`). |
| `cfg_scale` | `3.5` | Standard CFG weight (`cfg_species` / `cfg_call` override for decomposed CFG). |
| `source_wav`, `strength` | `null`, `0.6` | Optional input `.wav` for SDEdit editing (`1.0` = full regeneration). |
| `seed` | `null` | Optional RNG seed for reproducible synthesis. |
