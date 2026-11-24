# Diffusion Transformer (`src/dit/`)

This folder contains the implementation of a small Diffusion Transformer (`SmallAudioDiT`) trained with Optimal-Transport Conditional Flow Matching (OT-CFM) on continuous neural-codec latents.

See [Codec](../codec) to check out the neural-codec latents that could be used. 

The file are:

```text
src/dit
├── dit.py # main Pytorch implementatino of `SmallAudioDiT`
├── generation.py # sythethizer module
├── README.md # the current file
└── trainer.py # code for training `SmallAudioDiT`
```

## Architecture

`SmallAudioDiT` takes a noisy latent sequence `x_t` of shape `(B, T, D_lat)` and predicts the velocity field `v_pred` of the same shape, conditioned on flow timestep `t`, `species`, and `call_type`:

* **Global Conditioning**: The conditioning vector `cond` `(B, D)` is the sum of:
  * the continuous timeset `t` is encoded in `[0, 1]` via sinusoidal featrues and a 2-layer SiLU MLP (`TimestepEmbedder`). 
  * learnable embeddings for `species` and `calltype`, each with a extra null token for independent Classifier-Free Guidance dropout.

* **Input projection** & `DiTBlock`: Projects `x_t` from `D_lat -> D`, then passes it through `L` Transformer blocks, each build according to:
  * `adaLN-Zero modulation:` A zero-initialized `SiLU -> Linear(D -> 6D)` layer predicts scale, shift, and residual gate parameters `(γ1, β1, α1, γ2, β2, α2)` from `cond`, so each block initializes near the identity.
  * Masked 1D RoPE Self-Attention: `RMSNorm` multi-head scaled dot-product attention with **1D Rotary Positional Embeddings (RoPE)** applied to `(q, k)` for relative temporal awareness and variable clip lengths, plus `pad_mask` to ignore padded frames.
  * SwiGLU Feed-Forward Network: `RMSNorm` SwiGLU MLP with `D -> 2H -> H -> D` with residual gating.
 
* **Output Head:** `RMSNorm` linear projection with zero-initialized adaptive modulation `adaLN` afrom `D -> D_lat` to recover the latent representation and produce `v_pred`.

The architecture is inspired by:
* Y. Chen et al., “F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching,” May 20, 2025, arXiv: arXiv:2410.06885. doi: [10.48550/arXiv.2410.06885](https://doi.org/10.48550/arXiv.2410.06885).
* W. Peebles and S. Xie, “Scalable Diffusion Models with Transformers,” Mar. 02, 2023, arXiv: arXiv:2212.09748. doi: [10.48550/arXiv.2212.09748](https://doi.org/10.48550/arXiv.2212.09748).

Refer to the diagram below for a representation of the `SmallAudioDiT` architecture:

```mermaid
flowchart TD
    subgraph Inputs["Inputs"]
        XT["Noisy Latent x_t: (B, T, D_lat)"]
        T["Timestep t: (B,) in [0, 1]"]
        SP["Species ID: (B,) 0..S"]
        CT["Call Type ID: (B,) 0..C"]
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
        OPROJ -. + .-> G2
    end
    
		INP -. + .-> G1
    INP --> N1
    CSUM --> ADALN
    MASK -. "attn_mask" .-> SDPA

    subgraph OutHead["Output Head"]
        FADALN["final_adaLN: SiLU -> Linear(D -> 2D, zero-init)"]
        FNORM["final_norm: RMSNorm(D)"]
        FMOD["Modulate: h * (1 + γ) + β"]
        OUTP["out_proj: Linear(D -> D_lat)"]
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

## Training

TODO



## Generation

TODO