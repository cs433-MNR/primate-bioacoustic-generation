"""Small Diffusion Transformer (DiT) architecture and Conditional Flow Matching core.

Contains only pure PyTorch modules and Flow Matching math (no file I/O or CLI):
- `apply_rope`: 1D Rotary Positional Embedding (RoPE)
- `SwiGLU`: Swish-Gated Linear Unit MLP
- `TimestepEmbedder`: Sinusoidal encoding + 2-layer SiLU MLP for flow timestep `t`
- `DiTBlock`: RMSNorm + RoPE Self-Attention + SwiGLU + zero-initialized `adaLN-Zero`
- `SmallAudioDiT`: Full 1D conditional velocity prediction network
- `flow_matching_loss`: OT-CFM masked MSE loss with independent CFG dropout & logit-normal `t`
- `sample_ode`: Decomposed multi-condition CFG Euler ODE integrator (synthesis & editing)

References:
    - DiT / adaLN-Zero: W. Peebles & S. Xie, "Scalable Diffusion Models with Transformers,"
      ICCV 2023. https://arxiv.org/abs/2212.09748
    - Flow Matching: Y. Lipman et al., "Flow Matching for Generative Modeling,"
      ICLR 2023. https://arxiv.org/abs/2210.02747
    - Rectified Flow: X. Liu et al., "Flow Straight and Fast," ICLR 2023.
      https://arxiv.org/abs/2209.03003
    - Logit-Normal Sampling: P. Esser et al., "Scaling Rectified Flow Transformers" (SD3),
      2024. https://arxiv.org/abs/2403.03206
    - Audio DiT + Flow Matching: Y. Chen et al., "F5-TTS," 2024. https://arxiv.org/abs/2410.06885
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_rope(q, k):
    """Apply 1D Rotary Positional Embedding (RoPE) to query and key tensors.

    Rotates pairs of feature dimensions by angles proportional to frame index so
    attention dot products depend only on relative temporal distance `(m - n)`,
    giving time-shift invariance and variable-length support with 0 parameters.

    Args:
        q (torch.Tensor): Query tensor of shape `(B, n_heads, T, head_dim)`.
            `head_dim` must be even.
        k (torch.Tensor): Key tensor of shape `(B, n_heads, T, head_dim)`.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Rotated `(q_rot, k_rot)`, each of
            shape `(B, n_heads, T, head_dim)`.

    References:
        - J. Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding,"
          2021. https://arxiv.org/pdf/2104.09864
    """
    B, H, T, D = q.shape
    half = D // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=q.device) / half)
    pos = torch.arange(T, device=q.device).float()[:, None] * freqs[None, :]  # (T, D/2)
    cos, sin = pos.cos()[None, None].to(dtype=q.dtype), pos.sin()[None, None].to(dtype=q.dtype)

    def rotate(x):
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return rotate(q), rotate(k)


class SwiGLU(nn.Module):
    """Swish-Gated Linear Unit feed-forward block.

    Computes `SwiGLU(x) = (SiLU(x W_1) * (x W_2)) W_3` with hidden width
    `H = int(dim * mult * 2 / 3)` so the 3-matrix block matches the parameter
    budget (`2 * mult * dim^2`) of a standard 2-matrix Transformer FFN.

    Args:
        dim (int): Input and output feature dimension (D).
        mult (int, optional): Base MLP expansion ratio. Defaults to 4.

    References:
        - N. Shazeer, "GLU Variants Improve Transformer," Feb. 2020.
          https://arxiv.org/abs/2002.05202 (doi: 10.48550/arXiv.2002.05202)
    """

    def __init__(self, dim, mult=4):
        super().__init__()
        hidden = int(dim * mult * 2 / 3)
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        """Apply SwiGLU projection to token sequence `(B, T, D)` -> `(B, T, D)`."""
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class TimestepEmbedder(nn.Module):
    """Embed continuous flow timestep `t` in [0, 1] into a dense conditioning vector.

    Applies deterministic multi-frequency sinusoidal encoding (`t` scaled by 1000 so
    frequencies oscillate across [0, 1]) followed by a learnable 2-layer SiLU MLP.

    Args:
        dim (int): Output embedding dimension (`d_model`).
        freq_dim (int, optional): Number of sinusoidal sin/cos features (even). Defaults to 128.

    References:
        - W. Peebles & S. Xie, "Scalable Diffusion Models with Transformers," 2023.
          https://arxiv.org/abs/2212.09748
    """

    def __init__(self, dim, freq_dim=128):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t):
        """Encode a batch of flow timesteps `t` of shape `(B,)` -> `(B, dim)`."""
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        args = (t[:, None] * 1000.0) * freqs[None, :]
        emb = torch.cat([args.sin(), args.cos()], dim=-1).to(dtype=self.mlp[0].weight.dtype)
        return self.mlp(emb)


class DiTBlock(nn.Module):
    """Single Diffusion Transformer block with 1D RoPE, SwiGLU, and adaLN-Zero.

    Args:
        dim (int): Hidden feature dimension (`d_model`).
        n_heads (int): Number of self-attention heads (must divide `dim` with even `head_dim`).

    References:
        - W. Peebles & S. Xie, "Scalable Diffusion Models with Transformers," 2023.
          https://arxiv.org/abs/2212.09748
        - adaLN overview: https://www.emergentmind.com/topics/adaptive-layer-normalization-adaln
        - adaLN-Zero figure reference: https://arxiv.org/pdf/2608.09438
    """

    def __init__(self, dim, n_heads):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"d_model ({dim}) must be divisible by n_heads ({n_heads}).")
        if (dim // n_heads) % 2 != 0:
            raise ValueError(f"head_dim ({dim // n_heads}) must be even for 1D RoPE.")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim)
        self.mlp = SwiGLU(dim)

        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(self, x, cond, pad_mask=None):
        """Run one conditioned Transformer block on `(B, T, D)` -> `(B, T, D)`."""
        g1, b1, a1, g2, b2, a2 = self.adaLN(cond).unsqueeze(1).chunk(6, dim=-1)

        # 1. Self-Attention with 1D RoPE
        h = self.norm1(x) * (1.0 + g1) + b1
        B, T, D = h.shape
        q, k, v = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, k)
        attn_mask = pad_mask[:, None, None, :] if pad_mask is not None else None
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = self.proj(attn_out.transpose(1, 2).contiguous().view(B, T, D))
        # Adding residual + Gate
        x = x + a1 * attn_out

        # 2. SwiGLU MLP
        h = self.norm2(x) * (1.0 + g2) + b2
        x = x + a2 * self.mlp(h)
        return x


class SmallAudioDiT(nn.Module):
    """Compact 1D Diffusion Transformer for conditional audio latent velocity prediction.

    Args:
        d_lat (int, optional): Codec latent channel dimension. Defaults to 128.
        d_model (int, optional): Internal Transformer width. Defaults to 256.
        n_layers (int, optional): Number of stacked `DiTBlock` layers. Defaults to 6.
        n_heads (int, optional): Number of attention heads per block. Defaults to 4.
        n_species (int, optional): Number of species classes (`n_species` = null CFG token).
            Defaults to 6.
        n_calls (int, optional): Number of call-type classes (`n_calls` = null CFG token).
            Defaults to 5.
    """

    def __init__(self, d_lat=128, d_model=256, n_layers=6, n_heads=4, n_species=6, n_calls=5):
        super().__init__()
        self.n_species = n_species
        self.n_calls = n_calls
        self.in_proj = nn.Linear(d_lat, d_model, bias=True)
        self.t_emb = TimestepEmbedder(d_model)
        self.sp_emb = nn.Embedding(n_species + 1, d_model)
        self.ct_emb = nn.Embedding(n_calls + 1, d_model)
        self.blocks = nn.ModuleList([DiTBlock(d_model, n_heads) for _ in range(n_layers)])
        self.final_norm = nn.RMSNorm(d_model)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)
        self.out_proj = nn.Linear(d_model, d_lat)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def _embed_class(emb: nn.Embedding, label: torch.Tensor, n_classes: int) -> torch.Tensor:
        """Embed either hard integer class IDs `(B,)` or soft probability vectors `(B, n_classes)`.
        
        This allow AVEX soft-labeling.

        All-zero soft-label rows (from CFG dropout) map to the learnable null embedding
        `emb.weight[n_classes]`, matching hard-label CFG null tokens at inference.
        """
        if label.is_floating_point():
            if label.ndim != 2 or label.shape[1] != n_classes:
                raise ValueError(
                    f"Soft label tensor must have shape (B, {n_classes}), got {tuple(label.shape)}."
                )
            weights = emb.weight
            label_cast = label.to(dtype=weights.dtype)
            vec = label_cast @ weights[:n_classes]
            is_null = label_cast.abs().sum(dim=-1, keepdim=True) < 1e-6
            return torch.where(is_null, weights[n_classes].unsqueeze(0), vec)
        return emb(label)

    def forward(self, x_t, t, species, calltype, pad_mask=None, return_hidden_layer=None):
        """Predict velocity `v_pred` of shape `(B, T_lat, d_lat)` from noisy latent `x_t`.

        Accepts either hard integer indices `(B,)` or soft probability distributions
        `(B, n_classes)` for `species` and `calltype`. When `return_hidden_layer` is an
        integer `0 <= k < n_layers`, returns `(v_pred, h_k)` for intermediate-feature
        alignment losses (e.g., AVEX REPA).
        """
        sp_vec = self._embed_class(self.sp_emb, species, self.n_species)
        ct_vec = self._embed_class(self.ct_emb, calltype, self.n_calls)
        cond = self.t_emb(t) + sp_vec + ct_vec
        h = self.in_proj(x_t)
        hidden_out = None
        for idx, block in enumerate(self.blocks):
            h = block(h, cond, pad_mask=pad_mask)
            if return_hidden_layer is not None and idx == return_hidden_layer:
                hidden_out = h
        g, b = self.final_adaLN(cond).unsqueeze(1).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + g) + b
        v_pred = self.out_proj(h)
        if return_hidden_layer is not None:
            if hidden_out is None:
                raise ValueError(f"return_hidden_layer={return_hidden_layer} out of range [0, {len(self.blocks) - 1}].")
            return v_pred, hidden_out
        return v_pred


def flow_matching_loss(model, x1, species, calltype, pad_mask, cfg_drop=0.15, generator=None):
    """Compute Optimal-Transport Conditional Flow Matching (OT-CFM) masked MSE loss.

    Uses independent CFG dropout for `species` and `calltype` and logit-normal
    timestep sampling (`t = sigmoid(N(0, 1))`).

    Args:
        model (SmallAudioDiT): Velocity prediction network.
        x1 (torch.Tensor): Normalized clean codec latents, shape `(B, T_lat, d_lat)`.
        species (torch.Tensor): Species class indices, shape `(B,)`.
        calltype (torch.Tensor): Call-type class indices, shape `(B,)`.
        pad_mask (torch.Tensor): Boolean mask of valid frames, shape `(B, T_lat)`.
        cfg_drop (float, optional): Independent dropout probability for species and
            call-type labels. Defaults to 0.15.
        generator (torch.Generator | None, optional): Optional RNG generator for
            deterministic validation loss evaluation. Defaults to None.

    Returns:
        torch.Tensor: Scalar masked MSE loss.

    References:
        Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, and M. Le, “Flow Matching for Generative Modeling,” Feb. 08, 2023, arXiv: arXiv:2210.02747. doi: 10.48550/arXiv.2210.02747.
    """
    B = x1.shape[0]
    device = x1.device

    # Independent CFG dropout for species and calltype (supports hard IDs and soft probabilities)
    if cfg_drop > 0.0:
        drop_sp = torch.rand(B, device=device, generator=generator) < cfg_drop
        drop_ct = torch.rand(B, device=device, generator=generator) < cfg_drop
        if species.is_floating_point(): # soft embedding
            sp = torch.where(drop_sp[:, None], torch.zeros_like(species), species)
        else:
            sp = torch.where(drop_sp, model.n_species, species)
        if calltype.is_floating_point():
            ct = torch.where(drop_ct[:, None], torch.zeros_like(calltype), calltype)
        else:
            ct = torch.where(drop_ct, model.n_calls, calltype)
    else:
        sp = species
        ct = calltype

    t = torch.sigmoid(torch.randn(B, device=device, generator=generator)) # (B, ) idea: in place of using just uniform [0, 1] use random distribution, such that the clustering is more around 0.5, where the path is harder to learn sigmoid squish to 0-1
    x0 = torch.randn(x1.shape, device=device, dtype=x1.dtype, generator=generator) # normal distributed according to N(0, 1) of shape (B, T_lat, d_lat)
    t_view = t[:, None, None] # (B, 1, 1)
    x_t = (1.0 - t_view) * x0 + t_view * x1 # straight path at each t position from x0 to x_1, with mu_min = 0 
    v_target = x1 - x0 
    v_pred = model(x_t, t, sp, ct, pad_mask=pad_mask)

    sq_err = (v_pred - v_target).pow(2)
    mask = pad_mask.unsqueeze(-1).float()
    return (sq_err * mask).sum() / (mask.sum() * x1.shape[-1]).clamp(min=1.0)


@torch.no_grad()
def sample_ode(
    model,
    shape,
    species,
    calltype,
    steps=20,
    cfg_species=3.0,
    cfg_call=3.0,
    x_source=None,
    strength=1.0,
    seed=None,
    device="cuda",
):
    """Generate or edit normalized codec latents by Euler ODE integration with decomposed CFG.

    Supports both from-scratch synthesis (`x_source=None`, `t: 0 -> 1`) and SDEdit-style
    editing (`x_source` provided, `t: (1 - strength) -> 1`).

    Args:
        model (SmallAudioDiT): Trained (EMA) model in eval mode.
        shape (tuple[int, int, int]): Output latent shape `(B, T_lat, d_lat)`.
        species (torch.Tensor): Target species indices (`model.n_species` = null), shape `(B,)`.
        calltype (torch.Tensor): Target call-type indices (`model.n_calls` = null), shape `(B,)`.
        steps (int, optional): Number of Euler steps. Defaults to 20.
        cfg_species (float, optional): Species guidance weight. Defaults to 3.0.
        cfg_call (float, optional): Call-type guidance weight. Defaults to 3.0.
        x_source (torch.Tensor | None, optional): Normalized latent of a real clip for editing.
        strength (float, optional): Edit strength in `(0, 1]` when `x_source` is given. Defaults to 1.0.
        seed (int | None, optional): Optional RNG seed for reproducible counterfactuals.
        device (str, optional): Torch device. Defaults to `"cuda"`.

    Returns:
        torch.Tensor: Generated normalized latents of shape `shape`.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}.")

    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    x0 = torch.randn(shape, generator=gen, device=device)
    if x_source is not None and strength < 1.0:
        t_start = max(0.0, min(0.99, 1.0 - strength))
        x = (1.0 - t_start) * x0 + t_start * x_source
    else:
        t_start = 0.0
        x = x0

    dt = (1.0 - t_start) / steps
    B = shape[0]
    null_sp = torch.full((B,), model.n_species, dtype=torch.long, device=device)
    null_ct = torch.full((B,), model.n_calls, dtype=torch.long, device=device)

    for i in range(steps):
        t = torch.full((B,), t_start + i * dt, device=device)
        v_uncond = model(x, t, null_sp, null_ct)
        v_both = model(x, t, species, calltype)
        if abs(cfg_species - cfg_call) < 1e-6:
            v = v_uncond + cfg_species * (v_both - v_uncond)
        else:
            v_sp = model(x, t, species, null_ct)
            v = v_uncond + cfg_species * (v_sp - v_uncond) + cfg_call * (v_both - v_sp)
        x = x + dt * v
    return x
