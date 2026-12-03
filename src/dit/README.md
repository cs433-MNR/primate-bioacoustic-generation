# Diffusion Transformer (`src/dit/`)

This folder contains the implementation of a small Diffusion Transformer (`SmallAudioDiT`) trained with Optimal-Transport Conditional Flow Matching (OT-CFM) on continuous neural-codec latents.

See [Codec](../codec) to check out the neural-codec latents that could be used. 

The files are:

```text
src/dit
├── __init__.py   # public exports (SmallAudioDiT, flow_matching_loss, sample_ode, train, synth, eval helpers)
├── dit.py        # main PyTorch implementation of `SmallAudioDiT`, OT-CFM loss, and ODE sampling
├── generation.py # synthesizer, SDEdit editing, and evaluation/ablation helpers
├── README.md     # the current file
├── train_all.sh  # sequential training launcher for Oobleck and EnCodec DiT configs
└── trainer.py    # Hydra training loop for `SmallAudioDiT`
```

## Architecture

`SmallAudioDiT` takes a noisy latent sequence `x_t` of shape `(B, T, D_lat)` and predicts the velocity field `v_pred` of the same shape, conditioned on flow timestep `t`, `species`, and `calltype`:

* **Global Conditioning**: The conditioning vector `cond` `(B, D)` is the sum of:
  * the continuous timestep `t` in `[0, 1]` encoded via sinusoidal features and a 2-layer SiLU MLP (`TimestepEmbedder`).
  * learnable embeddings for `species` and `calltype`, each with an extra null token for independent Classifier-Free Guidance dropout. Both accept either hard integer class IDs `(B,)` or soft probability distributions `(B, S)` / `(B, C)` (e.g., for AVEX soft-labeling, where all-zero rows map to the learnable null token).

* **Input projection** & `DiTBlock`: Projects `x_t` from `D_lat -> D`, then passes it through `L` Transformer blocks, each built according to:
  * `adaLN-Zero modulation:` A zero-initialized `SiLU -> Linear(D -> 6D)` layer predicts scale, shift, and residual gate parameters `(γ1, β1, α1, γ2, β2, α2)` from `cond`, so each block initializes near the identity.
  * Masked 1D RoPE Self-Attention: `RMSNorm` multi-head scaled dot-product attention with **1D Rotary Positional Embeddings (RoPE)** applied to `(q, k)` for relative temporal awareness and variable clip lengths, `pad_mask` to ignore padded frames, and optional `dropout` (attention + output projection).
  * SwiGLU Feed-Forward Network: `RMSNorm` SwiGLU MLP with `D -> 2H -> H -> D` with optional `dropout` and residual gating.
  * Optional intermediate feature hook (`return_hidden_layer=k`): `forward` can return `(v_pred, h_k)` from block `k` for representation alignment losses (e.g., REPA).

* **Output Head:** `RMSNorm` + zero-initialized adaptive modulation (`final_adaLN`) + zero-initialized linear projection (`out_proj`, `D -> D_lat`) to recover the latent representation and produce `v_pred`.

The architecture is inspired by:
* Y. Chen et al., “F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching,” May 20, 2025, arXiv: arXiv:2410.06885. doi: [10.48550/arXiv.2410.06885](https://doi.org/10.48550/arXiv.2410.06885).
* W. Peebles and S. Xie, “Scalable Diffusion Models with Transformers,” Mar. 02, 2023, arXiv: arXiv:2212.09748. doi: [10.48550/arXiv.2212.09748](https://doi.org/10.48550/arXiv.2212.09748).

Refer to the diagram below for a representation of the `SmallAudioDiT` architecture:

```mermaid
flowchart TD
    subgraph Inputs["Inputs"]
        XT["Noisy Latent x_t: (B, T, D_lat)"]
        T["Timestep t: (B,) in [0, 1]"]
        SP["Species: (B,) IDs or (B, S) soft probs"]
        CT["Call Type: (B,) IDs or (B, C) soft probs"]
        MASK["pad_mask: (B, T)"]
    end

    subgraph CondBranch["Global Conditioning Branch"]
        SIN["Sinusoidal Encoding: (B, F)"]
        TMLP["2-Layer SiLU MLP: F -> D -> D"]
        SPEMB["Embedding(S+1, D)"]
        CTEMB["Embedding(C+1, D)"]
        CSUM(("Sum -> cond: (B, D)"))
    end

    T --> SIN --> TMLP --> CSUM
    SP --> SPEMB --> CSUM
    CT --> CTEMB --> CSUM

    INP["in_proj: Linear(D_lat -> D)"]
    XT --> INP

    subgraph Block["DiTBlock (repeated L times)"]
        ADALN["adaLN-Zero: SiLU -> Linear(D -> 6D, zero-init)"]
        SPLIT["Split -> (γ1, β1, α1, γ2, β2, α2)"]

        N1["RMSNorm(D)"]
        MOD1["Modulate: h * (1 + γ1) + β1"]
        QKV["qkv: Linear(D -> 3D, no bias)"]
        ROPE["1D RoPE on (q, k)"]
        SDPA["Scaled Dot-Product Attention"]
        OPROJ["proj: Linear(D -> D, no bias)"]
        G1["Gate & Residual: x + α1 * attn_out"]

        N2["RMSNorm(D)"]
        MOD2["Modulate: h * (1 + γ2) + β2"]
        SWIGLU["SwiGLU MLP: D -> 2H -> H -> D"]
        G2["Gate & Residual: x + α2 * mlp_out"]
        ADALN --> SPLIT
        N1 --> MOD1 --> QKV --> ROPE --> SDPA --> OPROJ --> G1
        G1 --> N2 --> MOD2 --> SWIGLU --> G2
        SPLIT -. "γ1, β1" .-> MOD1
        SPLIT -. "α1" .-> G1
        SPLIT -. "γ2, β2" .-> MOD2
        SPLIT -. "α2" .-> G2
        G1 -. + .-> G2
    end
    
		INP -. + .-> G1
    INP --> N1
    CSUM --> ADALN
    MASK -. "attn_mask" .-> SDPA

    subgraph OutHead["Output Head"]
        FADALN["final_adaLN: SiLU -> Linear(D -> 2D, zero-init)"]
        FNORM["final_norm: RMSNorm(D)"]
        FMOD["Modulate: h * (1 + γ) + β"]
        OUTP["out_proj: Linear(D -> D_lat, zero-init)"]
        VPRED["Predicted Velocity v_pred: (B, T, D_lat)"]

        FADALN -. "γ, β" .-> FMOD
        FNORM --> FMOD --> OUTP --> VPRED
    end

    G2 --> FNORM
    CSUM --> FADALN
```

### Parameters

The model has the following parameters:
- $D$ = hidden dimensions of the Transformer (default 256)
- $L$ = number of DiT layers (default 6)
- $d_l$ = latent dimensions (from the codec) (default 128)
- $F$ = frequency dimensions (default 128)
- $S$ = number of species (6), $C$ = number of calls  (5)
- $H$ = hidden dimension of SwiGLU ($\frac{2}{3}mD$), with $m$ the multiplication factor of normally 4.


| Component | Formula   | Notes  |     
|---|---|---|
| Input Projection (`in_proj`) | $d_lD + D$   |   | 
| Timestep MLP| $D^2 + FD + 2D$ |   |   
| Class Embeddings | $(S+C+2) * D$| 2 unconditional CFG null-token|
| Per DiTBlock | $DiT = 10 * D^2 + 3DH + 8D$ ||
| Output Head (`final_norm`, `final_adaLN`, `out_proj`)| $2 D^2 + (d_l + 3)D + d_l$||

This sums to: 

$\text{Parameters}= L(10*D^2 + 2mD^2 + 8D) + 3D^2 + (2 d_l + S + C+ F + 8)D + d_l \approx 7.39\text{M}$

In Kaplan et al. (2020), "Scaling Laws for Neural Language Models" ([arXiv:2001.08361](https://arxiv.org/abs/2001.08361)), it is estimated that the forward + backward pass of a Transformer with $N$ non-embedding parameters, given $B$ batch size and $T$ tokens, would take around $6 NBT$ FLOPs per step. 

Thus in our case this would amount to $6 * 7.39M * B * T \approx 44.34BT$ FLOPs per step. With $B = 32$ and $T \approx 225$ (for Endodec 3.0s), then $7\,200$ tokens\step and $0.32$ TFLOPs/step.

With $58$ steps/epoch times $300$ epochs is $17\,400$ steps -> $5.5$ PFLOPs total training

> **Note on default configs:** The calculation above reflects the `SmallAudioDiT` class defaults (`d_model=256`, `n_layers=6`, `d_lat=128` -> ~7.39M params).

## Training

`src/dit/trainer.py` trains `SmallAudioDiT` on precomputed codec latents using **Optimal-Transport Conditional Flow Matching (OT-CFM)** with:
- **Masked MSE velocity loss** (`flow_matching_loss`) computed only over valid (non-padded) latent frames.
- **Independent CFG dropout** (`cfg_drop: 0.15`) on `species` and `calltype`, enabling independent guidance weights at inference.
- **Configurable timestep sampling** (`t_sampling: mixed` = 50% Uniform `[0, 1]` + 50% Logit-Normal; also supports `uniform` and `logit_normal`).
- **Class-balanced batching** (`make_balanced_loader` with `sampler_alpha` and `sampler_min_count`) to prevent rare `(species, calltype)` pairs from being drowned out.
- **Optimization & EMA:** `AdamW` + `CosineAnnealingLR` + gradient clipping (`grad_clip`) + **Exponential Moving Average (`ema_decay`)** weights evaluated on the `val` split with a fixed `val_seed`.
- **Checkpointing & previews:** Saves the best checkpoint (`train.ckpt`, tracked by `val_loss` when available), latest checkpoint (`*_last.pt`), and periodic snapshots (`train.ckpt_dir/*_epXXXX.pt` every `save_every` epochs), all resumable via `train.resume`. Periodic audio previews are logged to W&B and saved locally to `wandb.preview_dir` (even when `wandb.enabled=false`).

### Prerequisites

Precompute the codec latent cache before training (see [Dataset README](../dataset/README.md)):

```bash
uv run python src/dataset/encode.py --config-name oobleck
# or for EnCodec:
uv run python src/dataset/encode.py --config-name encodec
```

### Training Commands

```bash
# Train on Oobleck latents (default config: configs/dit/dit.yaml)
uv run python src/dit/trainer.py

# Train on EnCodec latents (configs/dit/dit_encodec.yaml)
uv run python src/dit/trainer.py --config-name dit_encodec

# Override hyperparameters via Hydra (e.g. DAC needs wider d_model, disable W&B)
uv run python src/dit/trainer.py data.codec=dac model.d_model=512 model.n_heads=8 wandb.enabled=false

# Resume training from a saved snapshot or *_last.pt checkpoint
uv run python src/dit/trainer.py train.resume=out/dit_oobleck/checkpoints/dit_oobleck_ep0150.pt train.epochs=500

# Train both Oobleck and EnCodec DiT sequentially
bash src/dit/train_all.sh
# With custom batch sizes, cooldown, or trailing Hydra overrides:
OOBLECK_BATCH_SIZE=32 ENCODEC_BATCH_SIZE=24 COOLDOWN_SEC=120 bash src/dit/train_all.sh wandb.enabled=false
```

### Key Config Settings (`configs/dit/dit.yaml` / `configs/dit/dit_encodec.yaml`)

| Section | Key | Default (`dit.yaml`) | Notes |
|---|---|---|---|
| `data` | `codec`, `cache`, `max_sec` | `oobleck`, `latents_oobleck.pt`, `10.0` | Selects the precomputed latent cache and max clip duration (`3.0` for EnCodec). |
| `model` | `d_model`, `n_layers`, `n_heads`, `dropout` | `192`, `4`, `4`, `0.1` | Keep `d_model >= d_lat` (e.g., raise to `512` / `8` heads for DAC `d_lat=1024` to avoid a rank bottleneck) and `head_dim = d_model // n_heads` even for 1D RoPE. |
| `train` | `epochs`, `batch_size`, `lr`, `weight_decay` | `400`, `32`, `3e-4`, `5e-2` | Core optimization budget. |
| `train` | `cfg_drop`, `t_sampling`, `ema_decay` | `0.15`, `mixed`, `0.995` | Controls CFG null-token rate, flow timestep distribution, and EMA smoothing. |
| `train` | `sampler_alpha`, `sampler_min_count` | `0.5`, `10` | Power-law class reweighting (`0.0` = uniform, `1.0` = full inverse frequency) with floor `min_count` to protect rare classes from over-repetition. |
| `train` | `save_every`, `val_every`, `resume` | `50`, `1`, `null` | Periodic snapshot frequency, validation cadence, and checkpoint path for resuming. |
| `wandb` | `enabled`, `sample_every`, `preview_dir`, `preview_pairs` | `true`, `50`, `out/.../previews/...` | Logs training/val curves and generates `.wav` audio previews during training (`preview_dir` writes locally even if `enabled=false`). |

---

## Generation

`src/dit/generation.py` loads the trained EMA weights and integrates the learned velocity field via `sample_ode` (`t: 0 -> 1` for from-scratch synthesis, or `t: (1 - strength) -> 1` for SDEdit-style audio-to-audio editing):
- **Decomposed CFG (`cfg_species`, `cfg_call`):** Guides `species` and `calltype` independently (2 NFE/step when `cfg_species == cfg_call`, 3 NFE/step when distinct). Pass `"none"` to leave either attribute unconstrained.
- **ODE solvers:** Supports `midpoint` (default, 2nd-order), `heun` (2nd-order), and `euler` (1st-order).
- **Latent-only mode:** `generate_latents` (or `--latents_only`) skips loading the audio codec when evaluating directly in latent space.
- **Evaluation & ablation utilities:** `load_dit_bundle`, `discover_checkpoints`, `evaluate_generation`, `benchmark_model_pairs`, `sweep_cfg`, `sweep_steps_and_solvers`, and `sweep_sdedit` for benchmarking.

### Generation Commands

`src/dit/generation.py` supports three interfaces:

**1. Hydra CLI (YAML config + overrides)**
```bash
# Default config (configs/dit/dit.yaml -> Oobleck)
uv run python src/dit/generation.py generation.species=Diana generation.calltype=Alarm generation.n_samples=4

# EnCodec checkpoint with custom CFG & solver
uv run python src/dit/generation.py --config-name dit_encodec \
  generation.species=Badius generation.calltype=Copulation \
  generation.cfg_species=2.5 generation.cfg_call=2.0 generation.solver=midpoint generation.steps=40
```

**2. Argparse CLI**
```bash
# From-scratch synthesis
uv run python src/dit/generation.py \
  --ckpt out/dit_oobleck/dit_oobleck.pt \
  --species Diana --calltype Alarm \
  --n_samples 4 --duration 3.0 --steps 40 --solver midpoint \
  --cfg_species 2.0 --cfg_call 2.0 --seed 42

# SDEdit audio-to-audio editing (e.g., shift species/calltype while keeping temporal structure)
uv run python src/dit/generation.py \
  --ckpt out/dit_oobleck/dit_oobleck.pt \
  --source_wav data/clips_mixit/example.wav --strength 0.6 \
  --species Campbelli --calltype Alarm --seed 42

# Generate and save latents only (no codec decoding)
uv run python src/dit/generation.py \
  --ckpt out/dit_oobleck/dit_oobleck.pt \
  --species Diana --calltype Alarm --latents_only --save_latents out/latents_gen.pt
```

**3. Python / Notebook API**
```python
from dit import synth, generate_latents, load_dit_bundle

# Quick synthesis from a checkpoint (returns ((wavs, sr), saved_paths))
(wavs, sr), paths = synth(
    ckpt="out/dit_oobleck/dit_oobleck.pt",
    species="Diana",
    calltype="Alarm",
    n_samples=4,
    duration=3.0,
    steps=40,
    solver="midpoint",
    cfg_species=2.0,
    cfg_call=2.0,
    seed=42,
    out_dir=None,  # keep in memory without writing .wav files
)

# Reuse a loaded model + codec across many calls/sweeps
bundle = load_dit_bundle("out/dit_oobleck/dit_oobleck.pt", device="auto")
z, z_norm, meta = generate_latents(
    model=bundle.model, mean=bundle.mean, std=bundle.std,
    max_frames=bundle.max_frames, codec_sr=bundle.codec_sr, codec_stride=bundle.codec_stride,
    species="Polykomus", calltype="Alarm", n_samples=8, seed=42,
)
```

### Key Generation Config Settings (`generation:` in `configs/dit/dit.yaml`)

| Key | Default | Description |
|---|---|---|
| `ckpt`, `out_dir` | `${train.ckpt}`, `out/dit_${data.codec}/audio_out` | Checkpoint to sample from (loads `ema` weights + normalization stats) and output directory for `.wav` files. |
| `species`, `calltype` | `Diana`, `Alarm` | Target conditioning labels (or `"none"` for unconditional along that axis). |
| `n_samples`, `duration` | `4`, `3.0` | Batch size and target clip length in seconds (clamped to `max_frames`; ignored when `source_wav` is set). |
| `steps`, `solver` | `40`, `midpoint` | ODE integration steps and solver (`midpoint`, `heun`, or `euler`). |
| `cfg_species`, `cfg_call` | `2.0`, `2.0` | Independent Classifier-Free Guidance weights for species and call type. |
| `source_wav`, `strength` | `null`, `0.6` | Optional input `.wav` for SDEdit-style editing; `strength` in `(0, 1]` controls noise/edit level (`1.0` = full regeneration). |
| `seed` | `null` | Optional RNG seed for reproducible synthesis and paired counterfactuals. |