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
  * *(Optional, `use_duration_cond=True`)* clip duration in seconds encoded via `DurationEmbedder` (sinusoidal features on `log1p(duration_sec)` + zero-initialized 2-layer SiLU MLP). Kept fixed across conditional and unconditional CFG branches at inference so guidance preserves the requested length.

* **Input projection** & `DiTBlock`: Projects `x_t` from `D_lat -> D`, then passes it through `L` Transformer blocks, each built according to:
  * `adaLN-Zero modulation:` A zero-initialized `SiLU -> Linear(D -> 6D)` layer predicts scale, shift, and residual gate parameters `(γ1, β1, α1, γ2, β2, α2)` from `cond`, so each block initializes near the identity.
  * Masked 1D RoPE Self-Attention: `RMSNorm` multi-head scaled dot-product attention with **1D Rotary Positional Embeddings (RoPE)** applied to `(q, k)` for relative temporal awareness and variable clip lengths, `pad_mask` to ignore padded frames, and optional `dropout` (attention + output projection).
  * SwiGLU Feed-Forward Network: `RMSNorm` SwiGLU MLP with `D -> 2H -> H -> D` with optional `dropout` and residual gating.
  * Optional intermediate feature hook (`return_hidden_layer=k`): `forward` can return `(v_pred, h_k)` from block `k` for representation alignment losses (e.g., REPA).

* **Output Head:** `RMSNorm` + zero-initialized adaptive modulation (`final_adaLN`) + zero-initialized linear projection (`out_proj`, `D -> D_lat`) to recover the latent representation and produce `v_pred`.

The architecture and training objective are inspired by:
* Y. Chen et al., “F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching,” May 20, 2025, arXiv: arXiv:2410.06885. doi: [10.48550/arXiv.2410.06885](https://doi.org/10.48550/arXiv.2410.06885).
* W. Peebles and S. Xie, “Scalable Diffusion Models with Transformers,” Mar. 02, 2023, arXiv: arXiv:2212.09748. doi: [10.48550/arXiv.2212.09748](https://doi.org/10.48550/arXiv.2212.09748).
* S. Yu et al., “Representation Alignment for Generation: Training Diffusion Transformers Is Easier Than You Think” (REPA), ICLR 2025, arXiv:2410.06940. doi: [10.48550/arXiv.2410.06940](https://doi.org/10.48550/arXiv.2410.06940).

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

> **Note on model sizes:** The formula above evaluates to **~7.39M** at the class defaults (`d_model=256`, `n_layers=6`, `d_lat=128`). For the actual codecs trained below, the exact parameter counts are **2.82M** (`dit_oobleck`), **7.35M** (`dit_oobleck_256`), and **2.85M** (`dit_encodec`).

---

## Trained Models

Three `SmallAudioDiT` models have been trained from scratch on the Tai Primates dataset (`data/clips_mixit`: 1,879 `train` / 404 `val` clips, 59 steps/epoch at `batch_size=32`). Each model has a dedicated Hydra preset in `configs/dit/` so its exact training configuration can be reproduced or resumed.

| Model Directory | Config (`configs/dit/`) | Codec & Latent Shape (`T × d_lat`) | Architecture (`D / L / H`, `dropout`) | Params | `sampler_alpha` | Epochs (Best Ep) | Best `val_loss` | W&B Run |
|---|---|---|---|---:|---:|---|---:|---|
| `out/dit_oobleck` | `dit_oobleck.yaml` | Oobleck (`44.1 kHz`, `21.53 Hz`, `10.0s`, `216 × 64`) | `192 / 4 / 4`, `0.1` | 2.82M (`2,823,808`) | `0.50` | 400 (`ep 390`) | **1.13845** | `dit-oobleck-d192-l4` (`r3dcs8ag`) |
| `out/dit_oobleck_256` | `dit_oobleck_256.yaml` | Oobleck (`44.1 kHz`, `21.53 Hz`, `10.0s`, `216 × 64`) | `256 / 6 / 8`, `0.1` | 7.35M (`7,354,176`) | `0.75` | 200 / 400 (`ep 108`) | 1.15596 | `dit-oobleck-d256-l6` (`bg8vcz8f`) |
| `out/dit_encodec` | `dit_encodec.yaml` | EnCodec (`24 kHz`, `75.0 Hz`, `3.0s`, `225 × 128`) | `192 / 4 / 4`, `0.1` | 2.85M (`2,848,448`) | `0.50` | 400 (`ep 380`) | **0.63241** | `dit-encodec-d192-l4` (`2jbj1gja`) |

### Shared Training Setup

All three runs share the same OT-CFM objective and optimizer settings:
- **Latent caches:** `data/latents/latents_oobleck_10s.pt` for both Oobleck runs; `data/latents/latents_encodec.pt` for EnCodec.
- **Optimization:** `AdamW` (`lr=3e-4`, `weight_decay=5e-2`, `betas=[0.9, 0.95]`), `CosineAnnealingLR` (`eta_min=1e-6`, `T_max=400`), `grad_clip=1.0`, `batch_size=32`.
- **Flow Matching & Regularization:** `t_sampling=mixed` (50% Uniform `[0, 1]` + 50% Logit-Normal), `cfg_drop=0.15`, `ema_decay=0.995` (~2.3-epoch half-life at 59 steps/epoch), `sampler_min_count=10`, fixed `val_seed=42`.
- **Checkpoints & Previews:** Best EMA checkpoint (`dit_<codec>.pt`), latest state (`*_last.pt`), periodic snapshots every 50 epochs (`checkpoints/*_epXXXX.pt`), and local `.wav` previews every 50 epochs (`40`-step `midpoint` ODE, `cfg_species=2.0`, `cfg_call=2.0`).

### What We Observed Across the Three Runs

1. **`out/dit_oobleck` (Compact 2.82M Oobleck Baseline — Best Oobleck Generalization):**
   - Trained cleanly for the full 400 epochs without overfitting: validation loss continued improving until **epoch 390** (`train_loss=1.08535`, `val_loss=1.13845`; final epoch 400 `val_loss=1.13851`).
   - On the held-out evaluation benchmark (`out/final_eval/master_scorecard.csv`, 80 generated clips across target pairs), this from-scratch 2.82M DiT reached **52.5% AVEX species accuracy**, **62.5% call-type accuracy**, **32.5% joint accuracy** (`macro_joint_f1=0.255`), `fd_cos=0.4564`, `precision=0.713`, `recall=0.148`, and `coverage=0.328`.
2. **`out/dit_oobleck_256` (Larger 7.35M Oobleck Capacity Ablation):**
   - Scaled up `2.6×` in parameters (`d=256, L=6, H=8`) with more aggressive minority-class upsampling (`sampler_alpha=0.75`).
   - Achieved lower training loss (`1.03418` at epoch 108, `0.99012` at epoch 200) but peaked much earlier on validation (**epoch 108**, `val_loss=1.15596`) and drifted upward to `1.16394` by epoch 200 (where the run was stopped). On ~1.9k clips without a pretrained prior or auxiliary representation loss, extra DiT capacity memorizes training clips faster than it improves generalization.
3. **`out/dit_encodec` (Compact 2.85M EnCodec Comparison):**
   - Matched in architecture and hyperparameters to `out/dit_oobleck` (`d=192, L=4, H=4`, `sampler_alpha=0.5`), trained for 400 epochs with steady convergence to **epoch 380** (`train_loss=0.60683`, `val_loss=0.63241`; final epoch 400 `val_loss=0.63253`).
   - Note that EnCodec's raw flow-matching MSE (`~0.63`) is **not directly comparable** to Oobleck's (`~1.14`): EnCodec uses deterministic continuous pre-RVQ encoder features (`d_lat=128`) at `75 Hz` over `3.0s`, whereas Oobleck is a highly compressed `44.1 kHz` stochastic VAE latent (`d_lat=64`) at `21.53 Hz` over `10.0s` (with higher per-dimension variance and higher entropy per token). Always compare codecs via downstream audio metrics (AVEX accuracy, `fd_cos`, precision/recall) rather than raw latent MSE.

---

## Training

`src/dit/trainer.py` trains `SmallAudioDiT` on precomputed codec latents using **Optimal-Transport Conditional Flow Matching (OT-CFM)** with:
- **Masked MSE velocity loss** (`flow_matching_loss`) computed only over valid (non-padded) latent frames.
- **Independent CFG dropout** (`cfg_drop: 0.15`) on `species` and `calltype`, enabling independent guidance weights at inference.
- **Configurable timestep sampling** (`t_sampling: mixed` = 50% Uniform `[0, 1]` + 50% Logit-Normal; also supports `uniform` and `logit_normal`).
- **Class-balanced batching** (`make_balanced_loader` with `sampler_alpha` and `sampler_min_count`) to prevent rare `(species, calltype)` pairs from being drowned out.
- **Optimization & EMA:** `AdamW` + `CosineAnnealingLR` + gradient clipping (`grad_clip`) + **Exponential Moving Average (`ema_decay`)** weights evaluated on the `val` split with a fixed `val_seed`.
- **Optional enhancements (opt-in, off by default for backward compatibility):**
  - **AVEX / AVES REPA loss (`repa.enabled=true`):** Precompute frozen teacher features via `src/dataset/encode_repa.py` (`--mode frame` or `--mode clip`), attach a training-only `REPAProjector` to the middle `DiTBlock`, and optimize `L_fm + lambda * L_repa` with timestep gating (`t_min`, `t_weighting="linear"`). Discarded at inference; `val/loss` remains pure OT-CFM MSE for apples-to-apples comparison.
  - **Explicit duration conditioning (`model.use_duration_cond=true`):** Adds a zero-initialized `DurationEmbedder(log1p(duration_sec))` to the global conditioning vector (kept fixed across CFG branches at inference).
  - **Length-bucketed batching (`train.length_bucketed=true`):** Preserves tempered class-balanced sampling while grouping similar-length clips into megabatches and trimming trailing padding per batch.
- **Checkpointing & previews:** Saves the best checkpoint (`train.ckpt`, tracked by `val_loss` when available), latest checkpoint (`*_last.pt`), and periodic snapshots (`train.ckpt_dir/*_epXXXX.pt` every `save_every` epochs), all resumable via `train.resume`. Periodic audio previews are logged to W&B and saved locally to `wandb.preview_dir` (even when `wandb.enabled=false`).

### REPA Alignment, Duration Conditioning & Length-Bucketed Batching

All three upgrades are **opt-in** (disabled by default in `dit_oobleck.yaml`, `dit_oobleck_256.yaml`, `dit_encodec.yaml`, and `dit.yaml`, and enabled together in `configs/dit/dit_oobleck_repa.yaml`) so earlier baselines remain 100% reproducible.

#### 1. Bioacoustic Representation Alignment (REPA)
Pure flow-matching MSE treats all latent channels equally and can spend capacity on background forest noise or memorize clips on ~1.9k training examples. **REPA** aligns an intermediate `DiTBlock` representation $h_k$ with a frozen bioacoustic foundation encoder (AVEX / AVES, default `esp_aves2_sl_beats_all`, 768-d):

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{FM}} + \lambda_{\text{REPA}} \cdot \mathcal{L}_{\text{REPA}}, \qquad \mathcal{L}_{\text{REPA}} = -\frac{\sum_i w_i \, \cos\big(P(h_k^{(i)}),\, \text{sg}(e_{\text{bio}}^{(i)})\big)}{\sum_i w_i}$$

- **Offline teacher cache (`src/dataset/encode_repa.py`):** Precomputes frozen teacher embeddings once per latent cache, aligned 1-to-1 via `clip_ids` and `masks`:
  - `--mode frame` *(recommended)*: Pools BEATs' 8 frequency patches per time step into 1D temporal frames, linearly interpolates to each clip's valid codec frame count $T_{\text{valid}}$, and stores `(N, max_frames, 768)` in `float16`.
  - `--mode clip`: Stores clip-level mean-pooled `(N, 768)` embeddings in `float32` (~8 MB) and aligns against masked-mean-pooled $h_k$.
- **Zero inference overhead:** The 2-layer SiLU `REPAProjector` $P: D \to 768$ is trained jointly with `SmallAudioDiT` (and saved in checkpoints for `train.resume`), but kept outside `SmallAudioDiT` / `ema_model` and discarded at generation time.
- **Timestep gating & weighting:** Samples with $t < t_{\min}$ (default `0.2`, near pure noise) and fully unconditional CFG-dropped samples (`skip_uncond=true`) are masked out; active samples are weighted linearly by $t$ (`t_weighting="linear"`).
- **Comparable validation metric:** `val/loss` always measures **pure OT-CFM MSE** (never adding REPA), while `train/fm_loss`, `train/repa_loss`, and `val/repa_loss` are logged separately.

#### 2. Explicit Duration Conditioning (`model.use_duration_cond=true`)
Adds `DurationEmbedder` (`log1p(duration_sec)` sinusoidal encoding + zero-initialized 2-layer MLP) to `cond`. At generation time, `sample_ode` passes the target duration identically to both conditional and unconditional CFG branches so guidance preserves clip length.

#### 3. Length-Bucketed Batching (`train.length_bucketed=true`)
Most primate vocalizations are 1–3s inside a 10s Oobleck cache (`T=216`). `LengthBucketBatchSampler` preserves the exact tempered class-balanced sampling distribution (`sampler_alpha`, `sampler_min_count`), sorts megabatches of `batch_size * bucket_pool_mult` clips by length (with 5% jitter), shuffles batch order, and trims each batch's `latents`, `masks`, and 3D frame-level `repa_embeddings` to `ceil(max_valid / pad_multiple) * pad_multiple`.

#### 4. Anti-Collapse & Diversity Controls (`configs/dit/dit_oobleck_v2.yaml`)
- **Hierarchical calltype-balanced sampling (`train.balance_mode=hierarchical`):** Balances across the 5 call types first, then across species within each call type — reducing `Alarm`'s batch share from ~57–60% (6 of 10 pairs) down to ~28% at `alpha=0.6` so `Contact`, `Copulation`, `Watch Call`, and `Trill` are not drowned out.
- **REPA annealing (`repa.anneal_start_frac=0.6`, `repa.lambda_end=0.0`):** Keeps REPA active in early/mid training to form clean semantic clusters, then linearly decays `lambda` to `0` over the final 40% of epochs so pure flow matching recovers intra-class diversity and lowers `copy_rate`.
- **On-the-fly latent augmentation (`aug.enabled=true`):** Train-only random temporal trim/shift (`max_shift_frames=4`, keeping `pad_mask`, `duration`, and 3D `repa_target` synced), small VAE posterior Gaussian jitter (`jitter_std=0.03`), and optional gentle same-class Mixup (`mixup_prob=0.15`, `mixup_min_w=0.85`).
- **Interval CFG (`generation.cfg_interval=[0.15, 0.80]`):** Applies CFG only on mid-timesteps `[t_lo, t_hi]` and uses plain conditional velocity (`cfg=1.0`) outside that window, increasing sample diversity (`recall`, `gen_div`) while saving NFE.

| Section | Key | `dit_oobleck_repa.yaml` | `dit_oobleck_v2.yaml` | Notes |
|---|---|---|---|---|
| `model` | `d_model / n_layers / n_heads`, `use_duration_cond` | `192 / 4 / 4`, `true` | `256 / 6 / 8`, `true` | `use_duration_cond=false` keeps legacy `state_dict`. |
| `train` | `balance_mode`, `sampler_alpha` | `pair`, `0.5` | `hierarchical`, `0.6` | `hierarchical` prevents `Alarm` from dominating >55% of batches. |
| `train` | `length_bucketed`, `bucket_pool_mult`, `pad_multiple` | `true`, `8`, `8` | `true`, `8`, `8` | Class-balanced megabatch bucketing + dynamic trailing-pad trimming. |
| `repa` | `enabled`, `lambda`, `anneal_start_frac -> lambda_end` | `true`, `0.5`, `1.0` (const) | `true`, `0.25`, `0.6 -> 0.0` | Linearly decays REPA weight over the final 40% of epochs. |
| `aug` | `enabled`, `max_shift_frames`, `jitter_std`, `mixup_prob` | `false` | `true`, `4`, `0.03`, `0.15` | Train-only on-the-fly latent augmentation. |
| `generation` | `cfg_species`, `cfg_call`, `cfg_interval` | `2.0`, `2.0`, `[0.0, 1.0]` | `1.8`, `2.5`, `[0.15, 0.80]` | Asymmetric Interval CFG boosts diversity and non-`Alarm` call fidelity. |

---

### Prerequisites

Precompute the codec latent cache before training (see [Dataset README](../dataset/README.md)):

```bash
uv run python src/dataset/encode.py --config-name oobleck
# or for EnCodec:
uv run python src/dataset/encode.py --config-name encodec
```

### Training Commands

```bash
# Reproduce out/dit_oobleck (compact 2.82M Oobleck DiT, d=192, L=4, H=4, alpha=0.5)
uv run python src/dit/trainer.py --config-name dit_oobleck

# Reproduce out/dit_oobleck_256 (larger 7.35M Oobleck DiT, d=256, L=6, H=8, alpha=0.75)
uv run python src/dit/trainer.py --config-name dit_oobleck_256

# Reproduce out/dit_encodec (compact 2.85M EnCodec DiT, d=192, L=4, H=4, alpha=0.5)
uv run python src/dit/trainer.py --config-name dit_encodec

# Train Oobleck DiT with AVEX/AVES REPA + duration conditioning + length-bucketed batching:
uv run python src/dataset/encode_repa.py --latent_cache data/latents/latents_oobleck_10s.pt --mode frame
uv run python src/dit/trainer.py --config-name dit_oobleck_repa

# Train Oobleck DiT v2 (d=256 + hierarchical sampling + annealed REPA + latent aug + Interval CFG):
uv run python src/dit/trainer.py --config-name dit_oobleck_v2

# Override hyperparameters via Hydra (e.g. DAC needs wider d_model, disable W&B)
uv run python src/dit/trainer.py --config-name dit_oobleck data.codec=dac data.cache=data/latents/latents_dac.pt model.d_model=512 model.n_heads=8 wandb.enabled=false

# Resume training from a saved snapshot or *_last.pt checkpoint
uv run python src/dit/trainer.py --config-name dit_oobleck train.resume=out/dit_oobleck/checkpoints/dit_oobleck_ep0200.pt train.epochs=500

# Train both Oobleck and EnCodec DiT sequentially
bash src/dit/train_all.sh
# With custom batch sizes, cooldown, or trailing Hydra overrides:
OOBLECK_BATCH_SIZE=32 ENCODEC_BATCH_SIZE=24 COOLDOWN_SEC=120 bash src/dit/train_all.sh wandb.enabled=false
```

### Key Config Settings (`configs/dit/dit_oobleck.yaml`, `dit_oobleck_256.yaml`, `dit_encodec.yaml`)

| Section | Key | `dit_oobleck` | `dit_oobleck_256` | `dit_encodec` | Notes |
|---|---|---|---|---|---|
| `data` | `codec`, `cache`, `max_sec` | `oobleck`, `latents_oobleck_10s.pt`, `10.0` | `oobleck`, `latents_oobleck_10s.pt`, `10.0` | `encodec`, `latents_encodec.pt`, `3.0` | Selects the precomputed latent cache and max clip duration. |
| `model` | `d_model`, `n_layers`, `n_heads`, `dropout` | `192`, `4`, `4`, `0.1` | `256`, `6`, `8`, `0.1` | `192`, `4`, `4`, `0.1` | Keep `d_model >= d_lat` (e.g. `512` / `8` heads for DAC `d_lat=1024`) and `head_dim = d_model // n_heads` even for 1D RoPE. |
| `train` | `epochs`, `batch_size`, `lr`, `weight_decay` | `400`, `32`, `3e-4`, `5e-2` | `400` (stopped @ 200), `32`, `3e-4`, `5e-2` | `400`, `32`, `3e-4`, `5e-2` | Core optimization budget (`CosineAnnealingLR` with `eta_min=1e-6`). |
| `train` | `cfg_drop`, `t_sampling`, `ema_decay` | `0.15`, `mixed`, `0.995` | `0.15`, `mixed`, `0.995` | `0.15`, `mixed`, `0.995` | Controls CFG null-token rate, flow timestep distribution, and EMA smoothing. |
| `train` | `sampler_alpha`, `sampler_min_count` | `0.5`, `10` | `0.75`, `10` | `0.5`, `10` | Power-law class reweighting (`0.0` = uniform, `1.0` = full inverse frequency) with floor `min_count`. |
| `train` | `save_every`, `val_every`, `resume` | `50`, `1`, `null` | `50`, `1`, `null` | `50`, `1`, `null` | Periodic snapshot frequency, validation cadence, and checkpoint path for resuming. |
| `wandb` | `enabled`, `sample_every`, `preview_dir` | `true`, `50`, `out/dit_oobleck/previews/...` | `true`, `50`, `out/dit_oobleck_256/previews/...` | `true`, `50`, `out/dit_encodec/previews/...` | Logs training/val curves and saves local `.wav` previews (even when `enabled=false`). |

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
# Compact 2.82M Oobleck checkpoint (configs/dit/dit_oobleck.yaml)
uv run python src/dit/generation.py --config-name dit_oobleck generation.species=Diana generation.calltype=Alarm generation.n_samples=4

# REPA + duration-conditioned Oobleck checkpoint (configs/dit/dit_oobleck_repa.yaml)
uv run python src/dit/generation.py --config-name dit_oobleck_repa generation.species=Diana generation.calltype=Alarm generation.n_samples=4

# Larger 7.35M Oobleck checkpoint (configs/dit/dit_oobleck_256.yaml)
uv run python src/dit/generation.py --config-name dit_oobleck_256 generation.species=Diana generation.calltype=Alarm generation.n_samples=4

# EnCodec checkpoint with custom CFG & solver (configs/dit/dit_encodec.yaml)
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