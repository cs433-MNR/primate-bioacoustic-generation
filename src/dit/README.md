# Diffusion Transformer (`src/dit/`)

`SmallAudioDiT` is a compact Diffusion Transformer trained from scratch with **Optimal-Transport Conditional Flow Matching (OT-CFM)** on continuous neural-codec or log-mel latents (see [`src/codec/`](../codec/README.md)).

```text
src/dit/
├── __init__.py   # Public exports (SmallAudioDiT, flow_matching_loss, sample_ode, train, synth, eval helpers)
├── dit.py        # SmallAudioDiT, DurationEmbedder, REPAProjector, OT-CFM loss, latent aug, ODE sampler
├── generation.py # Synthesizer, SDEdit audio-to-audio editing, and evaluation/sweep helpers
├── trainer.py    # Hydra training loop (EMA, class-balanced/bucketed loading, REPA, W&B previews)
├── train_all.sh  # Sequential training launcher for Oobleck and EnCodec baselines
└── README.md
```

---

## Architecture

`SmallAudioDiT` predicts the velocity field `v_pred` of shape `(B, T, D_lat)` from a noisy latent sequence `x_t` `(B, T, D_lat)`, conditioned on timestep `t`, `species`, `calltype`, and (optionally) clip duration:

- **Global Conditioning (`cond: (B, D)`):** Sum of:
  - **Timestep (`TimestepEmbedder`):** Sinusoidal features on `t in [0, 1]` + 2-layer SiLU MLP.
  - **Species & Call Type:** Learnable embeddings with extra null tokens for independent CFG dropout (accepting hard IDs or soft probability vectors). Combined either additively (`sp_emb + ct_emb`, default) or via a 2-layer SiLU **Joint Conditioning MLP** (`use_joint_cond_mlp=True`, `2D -> D -> D`) for nonlinear `(species, calltype)` interactions.
  - **Duration (`use_duration_cond=True`):** `DurationEmbedder` on `log1p(duration_sec)` with a zero-initialized MLP, kept fixed across CFG branches at inference.
- **Transformer Backbone (`L` × `DiTBlock`):** Projects `x_t` (`D_lat -> D`), then applies `L` blocks of `adaLN-Zero` modulation (`SiLU -> Linear(D -> 6D)`, zero-init), masked 1D RoPE multi-head self-attention (`RMSNorm` + `pad_mask`), and `RMSNorm` SwiGLU FFN.
- **Output Head:** `RMSNorm` + zero-initialized `final_adaLN` + zero-initialized `out_proj` (`D -> D_lat`).
- **Training-Only REPA Branch (`repa.enabled=True`):** Aligns hidden states `h_k` from the middle block (`k = L // 2 - 1`) via a 2-layer `REPAProjector` (`D -> max(2D, 768) -> 768`) against frozen frame-level AVEX/AVES teacher embeddings (`e_bio`) using masked cosine similarity. Discarded at inference (zero runtime overhead).

```mermaid
flowchart TD
    subgraph Inputs["Inputs"]
        XT["x_t: (B, T, D_lat)"]
        T["t in [0, 1]"]
        SP["Species (ID / soft)"]
        CT["Call Type (ID / soft)"]
        DUR["Duration (sec)"]
        MASK["pad_mask: (B, T)"]
    end

    subgraph Cond["Global Conditioning -> cond: (B, D)"]
        TMLP["TimestepEmbedder (Sinusoidal + MLP)"]
        CEMB["Species & CallType Embeddings"]
        JCMLP["Additive or JointCondMLP (2D -> D -> D)"]
        DMLP["DurationEmbedder (log1p, zero-init)"]
        CSUM(("Sum"))
        T --> TMLP --> CSUM
        SP --> CEMB
        CT --> CEMB
        CEMB --> JCMLP --> CSUM
        DUR --> DMLP --> CSUM
    end

    INP["in_proj: Linear(D_lat -> D)"]
    XT --> INP

    subgraph Backbone["DiT Backbone (L Blocks, e.g. D=256, L=6, H=8)"]
        B1["DiTBlocks 0 .. k (adaLN-Zero + 1D RoPE SDPA + SwiGLU)"]
        HK["Hidden State h_k (k = L//2 - 1)"]
        B2["DiTBlocks k+1 .. L-1 (adaLN-Zero + 1D RoPE SDPA + SwiGLU)"]
        B1 --> HK --> B2
    end

    INP --> B1
    CSUM -. "adaLN-Zero" .-> B1
    CSUM -. "adaLN-Zero" .-> B2
    MASK -. "attn_mask" .-> B1
    MASK -. "attn_mask" .-> B2

    subgraph REPA["Training-Only REPA (Discarded at Inference)"]
        PROJ["REPAProjector (D -> 768)"]
        EBIO["Frozen AVEX/AVES e_bio: (B, T, 768)"]
        LREPA["L_REPA: Masked -cos_sim (t >= 0.2, linear t-weight)"]
        PROJ --> LREPA
        EBIO --> LREPA
    end

    HK -. "train only" .-> PROJ

    subgraph Out["Output Head"]
        HEAD["RMSNorm + final_adaLN + out_proj (D -> D_lat)"]
        VPRED["Predicted Velocity v_pred: (B, T, D_lat)"]
        HEAD --> VPRED
    end

    B2 --> HEAD
    CSUM -. "final_adaLN" .-> HEAD

    LFM["L_FM: Masked OT-CFM MSE(v_pred, x1 - x0)"]
    LTOT["Train Loss: L_FM + lambda(ep) * L_REPA"]
    INF["Inference: Midpoint ODE + Interval CFG [0.15, 0.80]"]

    VPRED --> LFM --> LTOT
    LREPA --> LTOT
    VPRED -. "eval / synth" .-> INF
```

### Inside a `DiTBlock`

Each of the `L` backbone blocks applies `adaLN-Zero` modulation, masked 1D RoPE multi-head self-attention, and a SwiGLU feed-forward network with gated residuals:

```mermaid
flowchart TD
    XIN["x: (B, T, D)"]
    COND["cond: (B, D)"]
    MASK["pad_mask: (B, T)"]

    subgraph AdaLN["adaLN-Zero"]
        ADALN["SiLU -> Linear(D -> 6D, zero-init)"]
        SPLIT["Chunk 6 -> (γ1, β1, α1, γ2, β2, α2)"]
        COND --> ADALN --> SPLIT
    end

    subgraph Attn["1. Masked 1D RoPE Self-Attention"]
        N1["norm1: RMSNorm(D)"]
        MOD1["Modulate: h * (1 + γ1) + β1"]
        QKV["qkv: Linear(D -> 3D, no bias)"]
        ROPE["1D RoPE on (q, k)"]
        SDPA["Scaled Dot-Product Attention"]
        OPROJ["proj: Linear(D -> D, no bias) + Dropout"]
        G1["Gate & Residual: x + α1 * attn_out"]

        N1 --> MOD1 --> QKV --> ROPE --> SDPA --> OPROJ --> G1
    end

    subgraph FFN["2. SwiGLU Feed-Forward"]
        N2["norm2: RMSNorm(D)"]
        MOD2["Modulate: h * (1 + γ2) + β2"]
        SWIGLU["SwiGLU MLP: D -> 2H -> H -> D + Dropout"]
        G2["Gate & Residual: x + α2 * mlp_out"]

        N2 --> MOD2 --> SWIGLU --> G2
    end

    XOUT["x_out: (B, T, D)"]

    XIN --> N1
    XIN -. "+" .-> G1
    MASK -. "attn_mask" .-> SDPA
    G1 --> N2
    G1 -. "+" .-> G2
    G2 --> XOUT

    SPLIT -. "γ1, β1" .-> MOD1
    SPLIT -. "α1" .-> G1
    SPLIT -. "γ2, β2" .-> MOD2
    SPLIT -. "α2" .-> G2
```

Inspired by [F5-TTS](https://doi.org/10.48550/arXiv.2410.06885), [DiT](https://doi.org/10.48550/arXiv.2212.09748), and [REPA](https://doi.org/10.48550/arXiv.2410.06940).

---

## Configurations & Presets (`configs/dit/`)

All presets inherit the same core OT-CFM training setup (`AdamW` lr `3e-4`, `weight_decay=5e-2`, `CosineAnnealingLR` to `1e-6`, `batch_size=32`, `grad_clip=1.0`, `cfg_drop=0.15`, `t_sampling=mixed`, `ema_decay=0.995`, fixed `val_seed=42` on pure OT-CFM MSE).

| Preset (`configs/dit/`) | Codec / Max Sec | Arch (`D / L / H`) | Params | Conditioning | Sampling & Aug | REPA (`lambda` schedule) | Epochs |
|---|---|---|---:|---|---|---|---:|
| `dit_encodec.yaml` | EnCodec / 3s (`d_lat=128`) | `192 / 4 / 4` | 2.85M | Additive | `pair` (`alpha=0.5`) | Off | 400 |
| `dit_oobleck.yaml` | Oobleck / 10s (`d_lat=64`) | `192 / 4 / 4` | 2.82M | Additive | `pair` (`alpha=0.5`) | Off | 400 |
| `dit_oobleck_256.yaml` | Oobleck / 10s (`d_lat=64`) | `256 / 6 / 8` | 7.35M | Additive | `pair` (`alpha=0.75`) | Off | 400 |
| `dit_oobleck_repa.yaml` | Oobleck / 10s (`d_lat=64`) | `192 / 4 / 4` | 2.87M | Additive + Duration | `pair` (`alpha=0.5`), bucketed | Const `0.5` | 400 |
| `dit_oobleck_v2.yaml` | Oobleck / 10s (`d_lat=64`) | `256 / 6 / 8` | 7.44M | Additive + Duration | `hierarchical` (`alpha=0.6`), bucketed, aug | `0.25 -> 0.0` (from 60%) | 300 |
| `dit_oobleck_v3.yaml` | Oobleck / 10s (`d_lat=64`) | `256 / 6 / 8` | 7.63M | **JointMLP** + Duration | `hierarchical` (`alpha=0.6`), bucketed, aug | `0.30 -> 0.10` (from 60%) | 300 |
| `dit_vocos.yaml` | **Vocos Log-Mel** / 5s (`d_lat=100`) | `256 / 6 / 8` | 7.46M | Additive + Duration | `hierarchical` (`alpha=0.6`), bucketed, aug (no mixup) | `0.30 -> 0.10` (from 60%) | 250 |

**Key training techniques in the latest presets (`dit_oobleck_v3`, `dit_vocos`):**
- **Annealed REPA (`repa.anneal_start_frac=0.6`):** Anchors hidden features to frozen frame-level AVEX/AVES embeddings (`lambda=0.30`) during early/mid training, then decays linearly to a `0.10` floor to preserve semantic alignment without prototype collapse.
- **Hierarchical & Length-Bucketed Batching:** Balances across call types first, then species within each call type (preventing `Alarm` dominance), while grouping similar-length clips and trimming trailing padding per batch.
- **Train-Only Latent Augmentation (`aug.enabled=true`):** Applies synced random temporal shifts (`max_shift_frames`), Gaussian jitter (`jitter_std`), and optional same-class Mixup (`mixup_prob`, enabled on Oobleck VAE latents and disabled on Vocos log-mel).

---

## Training

### 1. Precompute Latent & REPA Caches

```bash
# Codec latents (see src/dataset/README.md)
uv run python src/dataset/encode.py --config-name oobleck   # or: vocos, encodec

# Frame-level AVEX/AVES teacher embeddings (required when repa.enabled=true)
uv run python src/dataset/encode_repa.py --latent_cache data/latents/latents_oobleck_10s.pt --mode frame
uv run python src/dataset/encode_repa.py --latent_cache data/latents/latents_vocos_5s.pt --mode frame
```

### 2. Launch Training

```bash
# Latest Oobleck DiT (v3: JointCondMLP + REPA 0.30->0.10 floor)
uv run python src/dit/trainer.py --config-name dit_oobleck_v3

# Log-Mel + Vocos DiT (24 kHz mono, 93.75 Hz)
uv run python src/dit/trainer.py --config-name dit_vocos

# Override any Hydra parameter (e.g. enable JointCondMLP on Vocos or disable W&B)
uv run python src/dit/trainer.py --config-name dit_vocos model.use_joint_cond_mlp=true wandb.enabled=false

# Resume from a checkpoint snapshot or *_last.pt
uv run python src/dit/trainer.py --config-name dit_oobleck_v3 train.resume=out/dit_oobleck_v3/checkpoints/dit_oobleck_ep0150.pt
```

Training saves the best EMA checkpoint (`train.ckpt`, tracked by pure OT-CFM `val/loss`), the latest state (`*_last.pt`), periodic snapshots (`checkpoints/*_epXXXX.pt` every `save_every` epochs), and local `.wav` previews in `wandb.preview_dir` (even when `wandb.enabled=false`).

---

## Generation

`src/dit/generation.py` loads EMA weights and integrates the velocity field via `sample_ode` (`midpoint` default, `heun`, or `euler`):
- **Decomposed & Interval CFG:** Independent guidance (`cfg_species`, `cfg_call`; pass `"none"` for unconstrained) applied within `cfg_interval` (e.g. `[0.15, 0.80]`, plain conditional outside for better diversity).
- **SDEdit Audio-to-Audio:** Pass `source_wav` + `strength` in `(0, 1]` to edit species/calltype while preserving temporal structure.
- **Latent-Only & Benchmarking:** `--latents_only` skips codec decoding; `load_dit_bundle`, `evaluate_generation`, and `sweep_*` helpers support notebook evaluation.

### CLI & Python Examples

```bash
# Hydra CLI
uv run python src/dit/generation.py --config-name dit_oobleck_v3 \
  generation.species=Diana generation.calltype=Contact generation.n_samples=4

# Argparse CLI (from-scratch)
uv run python src/dit/generation.py \
  --ckpt out/dit_vocos/dit_vocos.pt \
  --species Diana --calltype Alarm --n_samples 4 --duration 3.0 \
  --steps 40 --solver midpoint --cfg_species 1.8 --cfg_call 2.5 --seed 42

# Argparse CLI (SDEdit audio-to-audio)
uv run python src/dit/generation.py \
  --ckpt out/dit_oobleck_v3/dit_oobleck.pt \
  --source_wav data/clips_mixit/example.wav --strength 0.6 \
  --species Campbelli --calltype Alarm --seed 42
```

```python
from dit import synth

(wavs, sr), paths = synth(
    ckpt="out/dit_oobleck_v3/dit_oobleck.pt",
    species="Diana",
    calltype="Contact",
    n_samples=4,
    duration=3.0,
    steps=40,
    solver="midpoint",
    cfg_species=1.8,
    cfg_call=2.5,
    seed=42,
    out_dir=None,  # keep in memory without writing .wav files
)
```

### Key Generation Settings (`generation:` in `configs/dit/*.yaml`)

| Key | Default (`v3` / `vocos`) | Description |
|---|---|---|
| `ckpt`, `out_dir` | `${train.ckpt}`, `out/<run>/audio_out` | Checkpoint path (loads EMA weights + stats) and `.wav` output directory. |
| `species`, `calltype` | `Diana`, `Alarm` | Target conditioning labels (or `"none"` for unconditional along that axis). |
| `n_samples`, `duration` | `4`, `3.0` | Batch size and target clip length in seconds (clamped to `max_frames`). |
| `steps`, `solver` | `40`, `midpoint` | ODE integration steps and solver (`midpoint`, `heun`, or `euler`). |
| `cfg_species`, `cfg_call` | `1.8`, `2.5` | Independent CFG weights (`2.0 / 2.0` in v0/v1 baselines). |
| `cfg_interval` | `[0.15, 0.80]` | Timestep window for applying CFG (`[0.0, 1.0]` = every step). |
| `source_wav`, `strength` | `null`, `0.6` | Optional input `.wav` for SDEdit editing (`1.0` = full regeneration). |
| `seed` | `null` | Optional RNG seed for reproducible sampling. |
