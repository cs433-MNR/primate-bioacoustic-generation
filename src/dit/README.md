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
    * **v0 / v1 / v2 (`use_joint_cond_mlp=False`):** Combined additively (`sp_emb + ct_emb`).
    * **v3 (`use_joint_cond_mlp=True`):** Concatenated `[sp_emb; ct_emb]` (`2D`) and passed through a 2-layer SiLU MLP (`cond_mlp`: `2D -> D -> D`), allowing nonlinear `(species, calltype)` interactions so species-level `Alarm` bias does not bleed additively into rarer call types (`Contact`, `Copulation`, `Watch Call`, `Trill`).
  * *(Optional, `use_duration_cond=True`, v1+)* clip duration in seconds encoded via `DurationEmbedder` (sinusoidal features on `log1p(duration_sec)` + zero-initialized 2-layer SiLU MLP). Kept fixed across conditional and unconditional CFG branches at inference so guidance preserves the requested length.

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

### Original Architecture (`SmallAudioDiT` v0 — `dit_oobleck`, `dit_oobleck_256`, `dit_encodec`)

Refer to the diagram below for the original `SmallAudioDiT` architecture (additive class conditioning, pure OT-CFM MSE loss):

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

### Modified Architecture (`SmallAudioDiT` v3 — `dit_oobleck_v3`)

Compared to v0 above, **v3** introduces three architectural / training-graph additions (all opt-in via config flags so v0/v1/v2 remain fully runnable):
1. **Joint Conditioning MLP (`use_joint_cond_mlp=True`):** Replaces additive `sp_emb + ct_emb` with `cond_mlp(Concat([sp_emb, ct_emb]))` (`2D -> D -> D`), still supporting hard IDs, soft labels, and independent CFG null tokens.
2. **Explicit Duration Branch (`use_duration_cond=True`, introduced in v1):** Adds `DurationEmbedder(log1p(duration_sec))` (zero-initialized) into `cond`.
3. **Training-Only REPA Branch (`repa.enabled=True`, introduced in v1, annealed in v2/v3):** Taps intermediate hidden states `h_k` from the middle `DiTBlock` (`k = L // 2 - 1`), projects via `REPAProjector` (`D -> max(2D, 768) -> 768`), and aligns with frozen AVEX/AVES teacher embeddings `e_bio` using annealed weight `lambda(epoch): 0.30 -> 0.10`. `REPAProjector` is discarded at inference (zero inference overhead).

```mermaid
flowchart TD
    subgraph Inputs["Inputs (Train: Length-Bucketed + Latent-Augmented)"]
        XT["Noisy Latent x_t: (B, T_trim, D_lat)"]
        T["Timestep t: (B,) in [0, 1]"]
        SP["Species: (B,) IDs or (B, S) soft probs"]
        CT["Call Type: (B,) IDs or (B, C) soft probs"]
        DUR["Duration (v1+): dur_sec (B,)"]
        MASK["pad_mask: (B, T_trim)"]
    end

    subgraph CondBranch["Global Conditioning Branch (v3)"]
        SIN["Sinusoidal Encoding: (B, 128)"]
        TMLP["Timestep MLP: 128 -> D -> D"]

        SPEMB["Embedding(S+1, D)"]
        CTEMB["Embedding(C+1, D)"]
        CONCAT["Concat [sp_vec; ct_vec]: (B, 2D)"]
        JCMLP["Joint Cond MLP (v3): 2D -> D -> SiLU -> D"]

        DSIN["Duration Sinusoidal on log1p(dur): (B, 64)"]
        DMLP["Duration MLP (v1+, zero-init): 64 -> D -> D"]

        CSUM(("Sum -> cond: (B, D)"))
    end

    T --> SIN --> TMLP --> CSUM
    SP --> SPEMB --> CONCAT
    CT --> CTEMB --> CONCAT
    CONCAT --> JCMLP --> CSUM
    DUR --> DSIN --> DMLP --> CSUM

    INP["in_proj: Linear(D_lat -> D)"]
    XT --> INP

    subgraph Backbone["DiT Backbone (L = 6 Blocks, D = 256, H = 8)"]
        B1["DiTBlocks 0 .. k (k = L//2 - 1 = 2): adaLN-Zero + 1D RoPE SDPA + SwiGLU"]
        HK["Intermediate Hidden State h_k: (B, T_trim, D)"]
        B2["DiTBlocks k+1 .. L-1: adaLN-Zero + 1D RoPE SDPA + SwiGLU"]
        B1 --> HK --> B2
    end

    INP --> B1
    CSUM -. "adaLN-Zero" .-> B1
    CSUM -. "adaLN-Zero" .-> B2
    MASK -. "attn_mask" .-> B1
    MASK -. "attn_mask" .-> B2

    subgraph REPA["Training-Only REPA Branch (v1+, Annealed 0.30 -> 0.10 in v3; Discarded at Inference)"]
        PROJ["REPAProjector: Linear(D -> 768) -> SiLU -> Linear(768 -> 768)"]
        EBIO["Frozen AVEX / AVES Teacher e_bio: (B, T_trim, 768)"]
        LREPA["L_REPA: Masked -cos_sim(P(h_k), sg(e_bio)) | t >= 0.2, linear t-weight, skip uncond"]
        PROJ --> LREPA
        EBIO --> LREPA
    end

    HK -. "train only" .-> PROJ

    subgraph OutHead["Output Head"]
        FADALN["final_adaLN: SiLU -> Linear(D -> 2D, zero-init)"]
        FNORM["final_norm: RMSNorm(D)"]
        FMOD["Modulate: h * (1 + γ) + β"]
        OUTP["out_proj: Linear(D -> D_lat, zero-init)"]
        VPRED["Predicted Velocity v_pred: (B, T_trim, D_lat)"]

        FADALN -. "γ, β" .-> FMOD
        FNORM --> FMOD --> OUTP --> VPRED
    end

    B2 --> FNORM
    CSUM --> FADALN

    LFM["L_FM: Masked OT-CFM MSE(v_pred, x1 - x0)"]
    LTOT["Total Train Loss: L_FM + λ(epoch) * L_REPA"]
    INF["Inference: Midpoint ODE + Interval CFG [0.15, 0.80] (cfg_sp=1.8, cfg_ct=2.5, dur fixed)"]

    VPRED --> LFM --> LTOT
    LREPA --> LTOT
    VPRED -. "eval / synth" .-> INF

    style JCMLP fill:#fff3cd,stroke:#d97706,stroke-width:2px
    style CONCAT fill:#fff3cd,stroke:#d97706
    style DSIN fill:#e0f2fe,stroke:#0284c7
    style DMLP fill:#e0f2fe,stroke:#0284c7,stroke-width:2px
    style PROJ fill:#dcfce7,stroke:#16a34a,stroke-width:2px
    style LREPA fill:#dcfce7,stroke:#16a34a
    style INF fill:#f3e8ff,stroke:#7c3aed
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
| *(Optional v1+)* Duration MLP (`dur_emb`) | $D^2 + 64D + 2D$ | Only when `use_duration_cond=True` (+82k @ $D=256$) |
| *(Optional v3)* Joint Cond MLP (`cond_mlp`) | $3D^2 + 2D$ | Only when `use_joint_cond_mlp=True` (+197k @ $D=256$) |
| Per DiTBlock | $DiT = 10 * D^2 + 3DH + 8D$ ||
| Output Head (`final_norm`, `final_adaLN`, `out_proj`)| $2 D^2 + (d_l + 3)D + d_l$||

This sums to: 

$\text{Parameters}= L(10*D^2 + 2mD^2 + 8D) + 3D^2 + (2 d_l + S + C+ F + 8)D + d_l \approx 7.39\text{M}$

In Kaplan et al. (2020), "Scaling Laws for Neural Language Models" ([arXiv:2001.08361](https://arxiv.org/abs/2001.08361)), it is estimated that the forward + backward pass of a Transformer with $N$ non-embedding parameters, given $B$ batch size and $T$ tokens, would take around $6 NBT$ FLOPs per step. 

Thus in our case this would amount to $6 * 7.39M * B * T \approx 44.34BT$ FLOPs per step. With $B = 32$ and $T \approx 225$ (for Endodec 3.0s), then $7\,200$ tokens\step and $0.32$ TFLOPs/step.

With $58$ steps/epoch times $300$ epochs is $17\,400$ steps -> $5.5$ PFLOPs total training

> **Exact inference parameter counts (excluding training-only `REPAProjector`):** **2.82M** (`dit_oobleck`), **2.85M** (`dit_encodec`), **2.87M** (`dit_oobleck_repa`), **7.35M** (`dit_oobleck_256`), **7.44M** (`dit_oobleck_v2`), and **7.63M** (`dit_oobleck_v3`).

---

## Model Evolution & Trained Runs

All `SmallAudioDiT` generations are trained from scratch on the Tai Primates dataset (`data/clips_mixit`: 1,879 `train` / 404 `val` clips, 59 steps/epoch at `batch_size=32`). Every generation has its own immutable Hydra preset in `configs/dit/` so any version (from v0 to v3) can be reproduced, resumed, or evaluated independently.

### Architecture & Training Progression (v0 → v1 REPA → v2 → v3)

| Generation | Preset (`configs/dit/`) | Key Changes vs. Previous Generation | Params | Best Ep (`val_loss`) | AVEX `sp / ct / joint` (F1) | AVEX `recall` / `copy` | Perch 2.0 `joint` / `cov` / `FD` |
|---|---|---|---:|---|---|---|---|
| **v0** (EnCodec) | `dit_encodec.yaml` | Baseline OT-CFM DiT (`192/4/4`, additive cond, pair `alpha=0.5`, EnCodec 3s 75 Hz) | 2.85M | `ep 380` (`0.63241`) | *(pending eval)* | — | — |
| **v0** (Oobleck 192) | `dit_oobleck.yaml` | Baseline OT-CFM DiT (`192/4/4`, additive cond, pair `alpha=0.5`, Oobleck 10s 21.5 Hz) | 2.82M | `ep 390` (`1.13845`) | `52.5 / 62.5 / 32.5%` (`0.255`) | `0.148` / `0.100` | `72.5%` / `0.262` / `0.2460` |
| **v0** (Oobleck 256) | `dit_oobleck_256.yaml` | Scaled capacity (`256/6/8`, pair `alpha=0.75`); better recall/coverage/FD, earlier val peak | 7.35M | `ep 108` (`1.15596`) | `52.5 / 60.0 / 31.2%` (`0.248`) | `0.238` / `0.125` | `73.8%` / `0.213` / `0.2520` |
| **v1** (REPA) | `dit_oobleck_repa.yaml` | + **Frame-level AVEX REPA** (`lambda=0.5` const) + **DurationEmbedder** + **length-bucketed batching** (`192/4/4`) | 2.87M | `ep 213` (`1.16476`) | **`62.5 / 66.2 / 45.0%`** (**`0.398`**) | `0.082` / `0.175` | `80.0%` / `0.246` / `0.2717` |
| **v2** (Anti-Collapse) | `dit_oobleck_v2.yaml` | `256/6/8` + **hierarchical calltype sampling** (`alpha=0.6`) + **annealed REPA** (`0.25 -> 0.0`) + **latent aug** + **Interval CFG** `[0.15, 0.80]` | 7.44M | `ep 153` (`1.16919`) | `56.2 / 71.3 / 40.0%` (`0.371`) | `0.156` / `0.113` | **`85.0%`** / **`0.303`** / **`0.2381`** |
| **v3** (Joint Cond + REPA Floor) | `dit_oobleck_v3.yaml` | v2 + **`JointCondMLP([sp_emb; ct_emb])`** (`2D -> D -> D`) + **non-zero REPA floor** (`0.30 -> 0.10` from 60% epochs) | 7.63M | *(ready to train)* | — | — | — |

### Shared Training Setup

All runs share the same core OT-CFM optimizer and evaluation protocol:
- **Latent caches:** `data/latents/latents_oobleck_10s.pt` for all Oobleck runs; `data/latents/latents_encodec.pt` for EnCodec; `data/latents/repa_oobleck_10s_frame.pt` for REPA runs (v1/v2/v3).
- **Optimization:** `AdamW` (`lr=3e-4`, `weight_decay=5e-2`, `betas=[0.9, 0.95]`), `CosineAnnealingLR` (`eta_min=1e-6`, `T_max=400`), `grad_clip=1.0`, `batch_size=32`.
- **Flow Matching & Regularization:** `t_sampling=mixed` (50% Uniform `[0, 1]` + 50% Logit-Normal), `cfg_drop=0.15`, `ema_decay=0.995` (~2.3-epoch half-life at 59 steps/epoch), `sampler_min_count=10`, fixed `val_seed=42` on pure OT-CFM `val/loss`.
- **Checkpoints & Previews:** Best EMA checkpoint (`dit_<codec>.pt`), latest state (`*_last.pt`), periodic snapshots every 50 epochs (`checkpoints/*_epXXXX.pt`), and local `.wav` previews every 50 epochs (`40`-step `midpoint` ODE).

### Key Takeaways Across Generations

1. **v0 (`dit_oobleck` vs. `dit_oobleck_256`):** The compact 2.82M model generalized cleanly to epoch 390 (`val_loss=1.13845`), whereas scaling to 7.35M without extra regularization peaked early (epoch 108) on `val_loss`, though `dit_oobleck_256` showed noticeably stronger diversity (`recall=0.238`, `coverage=0.377`). Note that `dit_encodec`'s lower raw MSE (`0.63241`) is not directly comparable to Oobleck's (`~1.14`) because EnCodec uses deterministic pre-RVQ 75 Hz encoder features over 3s whereas Oobleck is a compressed 21.53 Hz stochastic VAE latent over 10s.
2. **v1 (`dit_oobleck_repa`):** Adding frame-level AVEX REPA (`lambda=0.5`), `DurationEmbedder`, and length-bucketed batching boosted AVEX joint accuracy by **+12.5%** (`32.5% -> 45.0%`, macro F1 `0.255 -> 0.398`) and Perch 2.0 joint accuracy (`72.5% -> 80.0%`), but constant `lambda=0.5` pulled hidden representations tightly toward memorized training clips (`recall` dropped `0.148 -> 0.082`, `copy_rate` rose `0.100 -> 0.175`).
3. **v2 (`dit_oobleck_v2`):** Combining `256/6/8` capacity with hierarchical calltype-balanced sampling (reducing `Alarm`'s batch share from ~58% to ~28%), on-the-fly latent augmentation, annealed REPA (`0.25 -> 0.0`), and asymmetric Interval CFG `[0.15, 0.80]` lifted AVEX `ct_acc` to **71.3%**, doubled AVEX `recall` (`0.082 -> 0.156`), cut `copy_rate` (`0.175 -> 0.113`), and reached **#1 overall on Perch 2.0** (`85.0%` joint accuracy matching real test audio, `0.303` coverage, `0.2381` FD, `0.0209` MMD — outperforming `AudioLDM2`).
4. **v3 (`dit_oobleck_v3`):** Targets the remaining gap between Perch 2.0 (`85.0%`) and AVEX (`40.0%`) by (a) replacing additive `sp_emb + ct_emb` with `JointCondMLP([sp_emb; ct_emb])` so non-`Alarm` pairs get orthogonal conditioning directions free from species-level `Alarm` bias, and (b) annealing REPA to a non-zero floor (`0.30 -> 0.10` from 60% epochs) instead of `0.0`. *(Tip: also evaluate later snapshots like `ep0300` / `_last.pt` alongside best `val_loss`, since pure FM MSE often plateaus around epochs 150–220 while semantic conditioning and annealed diversity continue refining through epoch 400.)*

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

| Section | Key | `dit_oobleck_repa.yaml` (v1) | `dit_oobleck_v2.yaml` (v2) | `dit_oobleck_v3.yaml` (v3) | Notes |
|---|---|---|---|---|---|
| `model` | `d_model / n_layers / n_heads` | `192 / 4 / 4` | `256 / 6 / 8` | `256 / 6 / 8` | Capacity matched to v0 baselines. |
| `model` | `use_duration_cond`, `use_joint_cond_mlp` | `true`, `false` | `true`, `false` | `true`, `true` | Both default `false` to preserve legacy `state_dict`. |
| `train` | `balance_mode`, `sampler_alpha` | `pair`, `0.5` | `hierarchical`, `0.6` | `hierarchical`, `0.6` | `hierarchical` prevents `Alarm` from dominating >55% of batches. |
| `train` | `length_bucketed`, `bucket_pool_mult`, `pad_multiple` | `true`, `8`, `8` | `true`, `8`, `8` | `true`, `8`, `8` | Class-balanced megabatch bucketing + dynamic trailing-pad trimming. |
| `repa` | `enabled`, `lambda`, `anneal_start_frac -> lambda_end` | `true`, `0.5`, `1.0` (const) | `true`, `0.25`, `0.6 -> 0.0` | `true`, `0.30`, `0.6 -> 0.10` | Non-zero `0.10` floor keeps AVEX alignment without prototype collapse. |
| `aug` | `enabled`, `max_shift_frames`, `jitter_std`, `mixup_prob` | `false` | `true`, `4`, `0.03`, `0.15` | `true`, `4`, `0.03`, `0.15` | Train-only on-the-fly latent augmentation. |
| `generation` | `cfg_species`, `cfg_call`, `cfg_interval` | `2.0`, `2.0`, `[0.0, 1.0]` | `1.8`, `2.5`, `[0.15, 0.80]` | `1.8`, `2.5`, `[0.15, 0.80]` | Asymmetric Interval CFG boosts diversity and non-`Alarm` call fidelity. |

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

# Train Oobleck DiT v3 (v2 + JointCondMLP([sp_emb; ct_emb]) + non-zero REPA floor 0.30 -> 0.10):
uv run python src/dit/trainer.py --config-name dit_oobleck_v3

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

# v3 checkpoint with JointCondMLP + asymmetric Interval CFG (configs/dit/dit_oobleck_v3.yaml)
uv run python src/dit/generation.py --config-name dit_oobleck_v3 generation.species=Diana generation.calltype=Contact generation.n_samples=4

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