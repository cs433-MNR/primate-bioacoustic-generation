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

from typing import Optional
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


class DurationEmbedder(nn.Module):
    """Embed clip duration in seconds into a dense conditioning vector.

    Applies sinusoidal encoding to `log1p(duration_sec)` followed by a zero-initialized
    2-layer SiLU MLP so enabling duration conditioning starts smoothly without disrupting
    early flow-matching dynamics.

    Args:
        dim (int): Output embedding dimension (`d_model`).
        freq_dim (int, optional): Number of sinusoidal sin/cos features (even). Defaults to 64.
    """

    def __init__(self, dim: int, freq_dim: int = 64):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, duration_sec: torch.Tensor) -> torch.Tensor:
        """Encode a batch of clip durations `(B,)` in seconds -> `(B, dim)`."""
        dur = duration_sec.float().clamp(min=0.0)
        log_dur = torch.log1p(dur)
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=dur.device) / half)
        args = (log_dur[:, None] * 100.0) * freqs[None, :]
        emb = torch.cat([args.sin(), args.cos()], dim=-1).to(dtype=self.mlp[0].weight.dtype)
        return self.mlp(emb)


class REPAProjector(nn.Module):
    """Training-only MLP projecting DiT hidden states into a frozen bioacoustic encoder space.

    Used with Representation Alignment (REPA) loss during training and discarded at inference
    so `SmallAudioDiT` keeps zero extra inference overhead.

    Args:
        in_dim (int): DiT hidden width (`d_model`).
        out_dim (int): Frozen teacher embedding width (e.g., 768 for AVEX / AVES).
        hidden_dim (int | None, optional): Intermediate MLP width. Defaults to `max(in_dim * 2, out_dim)`.
    """

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        h = int(hidden_dim) if hidden_dim is not None else max(int(in_dim) * 2, int(out_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.SiLU(),
            nn.Linear(h, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project `(..., in_dim)` DiT hidden features to `(..., out_dim)`."""
        return self.net(x)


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

    def __init__(self, dim, n_heads, dropout=0.0):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"d_model ({dim}) must be divisible by n_heads ({n_heads}).")
        if (dim // n_heads) % 2 != 0:
            raise ValueError(f"head_dim ({dim // n_heads}) must be even for 1D RoPE.")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.dropout_p = float(dropout)
        self.norm1 = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.attn_drop = nn.Dropout(self.dropout_p)
        self.norm2 = nn.RMSNorm(dim)
        self.mlp = SwiGLU(dim)
        self.mlp_drop = nn.Dropout(self.dropout_p)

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
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout_p if self.training else 0.0
        )
        attn_out = self.attn_drop(self.proj(attn_out.transpose(1, 2).contiguous().view(B, T, D)))
        # Adding residual + Gate
        x = x + a1 * attn_out

        # 2. SwiGLU MLP
        h = self.norm2(x) * (1.0 + g2) + b2
        x = x + a2 * self.mlp_drop(self.mlp(h))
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
        dropout (float, optional): Attention and MLP dropout probability. Defaults to 0.0.
        use_duration_cond (bool, optional): If `True`, adds a zero-initialized
            `DurationEmbedder` on clip duration in seconds. Defaults to `False`.
        use_joint_cond_mlp (bool, optional): If `True`, combines species and call-type
            embeddings via a 2-layer SiLU MLP on `[sp_emb; ct_emb]` (`2D -> D -> D`)
            instead of additive `sp_emb + ct_emb`, enabling nonlinear `(species, calltype)`
            interactions without species-level `Alarm` bias leaking into rare call types.
            Defaults to `False`.
    """

    def __init__(
        self,
        d_lat=128,
        d_model=256,
        n_layers=6,
        n_heads=4,
        n_species=6,
        n_calls=5,
        dropout=0.0,
        use_duration_cond=False,
        use_joint_cond_mlp=False,
    ):
        super().__init__()
        self.n_species = n_species
        self.n_calls = n_calls
        self.use_duration_cond = bool(use_duration_cond)
        self.use_joint_cond_mlp = bool(use_joint_cond_mlp)
        self.in_proj = nn.Linear(d_lat, d_model, bias=True)
        self.t_emb = TimestepEmbedder(d_model)
        self.sp_emb = nn.Embedding(n_species + 1, d_model)
        self.ct_emb = nn.Embedding(n_calls + 1, d_model)
        nn.init.normal_(self.sp_emb.weight, std=0.02)
        nn.init.normal_(self.ct_emb.weight, std=0.02)
        if self.use_joint_cond_mlp:
            self.cond_mlp = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
        if self.use_duration_cond:
            self.dur_emb = DurationEmbedder(d_model)
        self.blocks = nn.ModuleList(
            [DiTBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)]
        )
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
                raise ValueError(f"Soft label tensor must have shape (B, {n_classes}), got {tuple(label.shape)}.")
            weights = emb.weight
            label_cast = label.to(dtype=weights.dtype)
            vec = label_cast @ weights[:n_classes]
            is_null = label_cast.abs().sum(dim=-1, keepdim=True) < 1e-6
            return torch.where(is_null, weights[n_classes].unsqueeze(0), vec)
        return emb(label)

    def forward(
        self,
        x_t,
        t,
        species,
        calltype,
        pad_mask=None,
        duration: Optional[torch.Tensor] = None,
        return_hidden_layer: Optional[int] = None,
    ):
        """Predict velocity `v_pred` of shape `(B, T_lat, d_lat)` from noisy latent `x_t`.

        Accepts either hard integer indices `(B,)` or soft probability distributions
        `(B, n_classes)` for `species` and `calltype`. When `self.use_duration_cond` is
        `True`, adds a learned embedding of clip `duration` (in seconds, shape `(B,)`) to
        the global conditioning vector. When `return_hidden_layer` is an integer
        `0 <= k < n_layers`, returns `(v_pred, h_k)` for intermediate-feature alignment
        losses (e.g., AVEX / AVES REPA).
        """
        sp_vec = self._embed_class(self.sp_emb, species, self.n_species)
        ct_vec = self._embed_class(self.ct_emb, calltype, self.n_calls)
        if self.use_joint_cond_mlp:
            class_cond = self.cond_mlp(torch.cat([sp_vec, ct_vec], dim=-1))
        else:
            class_cond = sp_vec + ct_vec
        cond = self.t_emb(t) + class_cond
        if self.use_duration_cond:
            if duration is None:
                raise ValueError(
                    "`duration` (seconds, shape (B,)) must be provided when `use_duration_cond=True`."
                )
            cond = cond + self.dur_emb(duration)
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

    def parameter_counts(self) -> dict[str, int]:
        """Summarize total, trainable, and per-submodule parameter counts."""
        counts: dict[str, int] = {
            "total": sum(p.numel() for p in self.parameters()), # full count
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
        for name, mod in self.named_children(): # submodules count
            counts[name] = sum(p.numel() for p in mod.parameters())
        return counts


def augment_latent_batch(
    x1: torch.Tensor,
    species: torch.Tensor,
    calltype: torch.Tensor,
    pad_mask: torch.Tensor,
    *,
    duration: Optional[torch.Tensor] = None,
    repa_target: Optional[torch.Tensor] = None,
    codec_sr: int = 44100,
    codec_stride: int = 2048,
    max_shift_frames: int = 0,
    jitter_std: float = 0.0,
    mixup_prob: float = 0.0,
    mixup_min_w: float = 0.8,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Apply train-only on-the-fly latent-space augmentations while keeping masks,
    durations, and REPA teacher targets strictly aligned.

    Supports three composable augmentations (all disabled when their strength is 0):
    1. **Random temporal shift / trim (`max_shift_frames > 0`)**: crops up to
       `min(max_shift_frames, L // 10)` frames from the start/end of clips with `L >= 12`
       valid frames, left-aligns the cropped sequence, updates `pad_mask` and `duration`,
       and slices 3D frame-level `repa_target` with the exact same indices.
    2. **Same-class latent Mixup (`mixup_prob > 0`)**: blends clips sharing the same
       `(species, calltype)` within the batch using `w in [mixup_min_w, 1.0]` over their
       overlapping valid frames (and blends `repa_target` with the same `w`).
    3. **Clean-latent Gaussian jitter (`jitter_std > 0`)**: adds `N(0, jitter_std^2)` noise
       to valid frames only (approximating VAE posterior re-sampling on cached latents).

    Returns:
        tuple: `(x1_aug, pad_mask_aug, duration_aug, repa_target_aug)`.
    """
    x_out = x1.clone()
    mask_out = pad_mask.clone()
    dur_out = duration.clone() if duration is not None else None
    repa_out = repa_target.clone() if repa_target is not None else None

    B, T = x_out.shape[0], x_out.shape[1]
    device = x_out.device
    frame_sec = float(codec_stride) / float(codec_sr)

    # 1. Random temporal trim / shift (left-aligned)
    if max_shift_frames > 0:
        lengths = mask_out.sum(dim=1).tolist()
        for i, L in enumerate(lengths):
            L_int = int(L)
            if L_int < 12:
                continue
            k = min(int(max_shift_frames), L_int // 10)
            if k <= 0:
                continue
            left = int(torch.randint(0, k + 1, (1,), device=device).item())
            right = int(torch.randint(0, k + 1, (1,), device=device).item())
            min_len = max(8, int(round(0.8 * L_int)))
            if L_int - left - right < min_len:
                right = max(0, L_int - left - min_len)
            new_len = L_int - left - right
            if left == 0 and new_len == L_int:
                continue
            sl = x_out[i, left : left + new_len].clone()
            x_out[i].zero_()
            x_out[i, :new_len] = sl
            mask_out[i].fill_(False)
            mask_out[i, :new_len] = True
            if dur_out is not None:
                dur_out[i] = float(new_len) * frame_sec
            if repa_out is not None and repa_out.ndim == 3:
                r_sl = repa_out[i, left : left + new_len].clone()
                repa_out[i].zero_()
                repa_out[i, :new_len] = r_sl

    # 2. Gentle same-class latent Mixup (hard class IDs only)
    if mixup_prob > 0.0 and not species.is_floating_point() and not calltype.is_floating_point():
        w_min = max(0.5, min(0.99, float(mixup_min_w)))
        sp_list = species.tolist()
        ct_list = calltype.tolist()
        by_pair: dict[tuple[int, int], list[int]] = {}
        for i, pair in enumerate(zip(sp_list, ct_list)):
            by_pair.setdefault(pair, []).append(i)

        x_src = x_out.clone()
        mask_src = mask_out.clone()
        repa_src = repa_out.clone() if repa_out is not None else None
        lengths_src = mask_src.sum(dim=1).tolist()

        for i in range(B):
            peers = by_pair[(sp_list[i], ct_list[i])]
            if len(peers) < 2:
                continue
            if float(torch.rand(1, device=device).item()) >= mixup_prob:
                continue
            # Pick a distinct partner from the same (species, calltype)
            j = peers[int(torch.randint(0, len(peers), (1,), device=device).item())]
            if j == i:
                j = peers[(peers.index(i) + 1) % len(peers)]
            L_ov = min(int(lengths_src[i]), int(lengths_src[j]))
            if L_ov < 4:
                continue
            # Draw w uniformly in [w_min, 1.0] so dominant clip stays close to the VAE manifold
            w = w_min + (1.0 - w_min) * float(torch.rand(1, device=device).item())
            x_out[i].zero_()
            x_out[i, :L_ov] = w * x_src[i, :L_ov] + (1.0 - w) * x_src[j, :L_ov]
            mask_out[i].fill_(False)
            mask_out[i, :L_ov] = True
            if dur_out is not None:
                dur_out[i] = float(L_ov) * frame_sec
            if repa_out is not None and repa_src is not None:
                if repa_out.ndim == 3:
                    repa_out[i].zero_()
                    repa_out[i, :L_ov] = w * repa_src[i, :L_ov] + (1.0 - w) * repa_src[j, :L_ov]
                else:
                    repa_out[i] = w * repa_src[i] + (1.0 - w) * repa_src[j]

    # 3. Small clean-latent Gaussian jitter on valid frames only
    if jitter_std > 0.0:
        noise = torch.randn_like(x_out) * float(jitter_std)
        x_out = x_out + noise * mask_out.unsqueeze(-1).to(dtype=x_out.dtype)

    return x_out, mask_out, dur_out, repa_out


def repa_alignment_loss(
    hidden: torch.Tensor,
    target_emb: torch.Tensor,
    pad_mask: torch.Tensor,
    projector: nn.Module,
    *,
    t: Optional[torch.Tensor] = None,
    t_min: float = 0.0,
    t_weighting: str = "linear",
    valid_sample_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute Representation Alignment (REPA) negative cosine similarity loss.

    Aligns intermediate `SmallAudioDiT` hidden states `(B, T, D)` (projected via
    `projector`) with frozen bioacoustic teacher embeddings in either:
    - **Frame mode**: `target_emb` has shape `(B, T, D_teacher)` (frame-by-frame alignment
      masked by `pad_mask`), or
    - **Clip mode**: `target_emb` has shape `(B, D_teacher)` (masked mean-pooled `hidden`
      aligned to clip-level teacher embeddings).

    Args:
        hidden (torch.Tensor): Intermediate DiT hidden states, shape `(B, T, D)`.
        target_emb (torch.Tensor): Frozen teacher features, `(B, T, D_t)` or `(B, D_t)`.
        pad_mask (torch.Tensor): Boolean mask of valid latent frames, shape `(B, T)`.
        projector (nn.Module): Trainable `REPAProjector` mapping `D -> D_t`.
        t (torch.Tensor | None, optional): Flow timesteps `(B,)` in `[0, 1]` for gating/weighting.
        t_min (float, optional): Minimum timestep required to apply REPA (`0.0` disables gating).
            Defaults to `0.0`.
        t_weighting (str, optional): Per-sample timestep weight (`"linear"` multiplies by `t`,
            `"none"` uses uniform weight `1.0`). Defaults to `"linear"`.
        valid_sample_mask (torch.Tensor | None, optional): Optional boolean mask `(B,)`
            indicating which batch items should receive REPA supervision (e.g., excluding
            fully unconditional CFG-dropped samples).

    Returns:
        torch.Tensor: Scalar REPA alignment loss (in `[-1, 1]`, lower is better).

    References:
        - S. Yu et al., "Representation Alignment for Generation: Training Diffusion
          Transformers Is Easier Than You Think," ICLR 2025. https://arxiv.org/abs/2410.06940
    """
    if t_weighting not in ("none", "linear"):
        raise ValueError(f"Unsupported repa t_weighting={t_weighting!r}. Expected 'linear' or 'none'.")

    B = hidden.shape[0]
    device = hidden.device
    sample_w = torch.ones(B, device=device, dtype=hidden.dtype)
    if t is not None:
        if t_min > 0.0:
            sample_w = sample_w * (t >= t_min).to(dtype=hidden.dtype)
        if t_weighting == "linear":
            sample_w = sample_w * t.to(dtype=hidden.dtype)
    if valid_sample_mask is not None:
        sample_w = sample_w * valid_sample_mask.to(device=device, dtype=hidden.dtype)

    if target_emb.ndim == 3:
        # Frame-level REPA: (B, T, D) -> (B, T, D_teacher)
        T = hidden.shape[1]
        tgt = target_emb[:, :T].to(device=device, dtype=hidden.dtype)
        proj = projector(hidden)
        cos = F.cosine_similarity(proj, tgt, dim=-1, eps=1e-8)  # (B, T)
        frame_mask = pad_mask[:, :T].to(dtype=hidden.dtype)
        # Per-sample mean over valid frames, then weighted mean across active samples
        per_sample_loss = -((cos * frame_mask).sum(dim=1) / frame_mask.sum(dim=1).clamp(min=1.0))
    elif target_emb.ndim == 2:
        # Clip-level REPA: masked mean-pool (B, T, D) -> (B, D) -> (B, D_teacher)
        frame_mask = pad_mask.unsqueeze(-1).to(dtype=hidden.dtype)
        pooled = (hidden * frame_mask).sum(dim=1) / frame_mask.sum(dim=1).clamp(min=1.0)
        proj = projector(pooled)
        tgt = target_emb.to(device=device, dtype=hidden.dtype)
        per_sample_loss = -F.cosine_similarity(proj, tgt, dim=-1, eps=1e-8)
    else:
        raise ValueError(
            f"Expected `target_emb` of shape (B, T, D_t) or (B, D_t), got {tuple(target_emb.shape)}."
        )

    denom = sample_w.sum()
    if denom.item() <= 1e-8:
        return (per_sample_loss * 0.0).sum()
    return (per_sample_loss * sample_w).sum() / denom


def flow_matching_loss(
    model,
    x1,
    species,
    calltype,
    pad_mask,
    cfg_drop=0.15,
    generator=None,
    t_sampling="mixed",
    duration=None,
    repa_target=None,
    repa_projector=None,
    repa_layer=None,
    repa_lambda=0.5,
    repa_t_min=0.0,
    repa_t_weighting="linear",
    repa_skip_uncond=True,
    return_components=False,
):
    """Compute Optimal-Transport Conditional Flow Matching (OT-CFM) masked MSE loss,
    optionally combined with Representation Alignment (REPA) loss.

    Uses independent CFG dropout for `species` and `calltype` and configurable timestep
    sampling (`"mixed"` = 50% Uniform + 50% Logit-Normal, `"uniform"`, or `"logit_normal"`).

    Args:
        model (SmallAudioDiT): Velocity prediction network.
        x1 (torch.Tensor): Normalized clean codec latents, shape `(B, T_lat, d_lat)`.
        species (torch.Tensor): Species class indices `(B,)` or soft probs `(B, n_species)`.
        calltype (torch.Tensor): Call-type indices `(B,)` or soft probs `(B, n_calls)`.
        pad_mask (torch.Tensor): Boolean mask of valid frames, shape `(B, T_lat)`.
        cfg_drop (float, optional): Independent dropout probability for species and
            call-type labels. Defaults to 0.15.
        generator (torch.Generator | None, optional): Optional RNG generator for
            deterministic validation loss evaluation. Defaults to None.
        t_sampling (str, optional): Timestep distribution (`"mixed"`, `"uniform"`, or
            `"logit_normal"`). Defaults to `"mixed"`.
        duration (torch.Tensor | None, optional): Unpadded clip durations in seconds `(B,)`
            for models with `use_duration_cond=True`. Ignored otherwise.
        repa_target (torch.Tensor | None, optional): Frozen bioacoustic teacher features
            `(B, T_lat, D_t)` or `(B, D_t)`. When `None`, computes pure OT-CFM loss.
        repa_projector (nn.Module | None, optional): Trainable `REPAProjector` (required
            when `repa_target` is provided).
        repa_layer (int | None, optional): 0-based `DiTBlock` index to align. Defaults to
            `len(model.blocks) // 2 - 1` (middle block) when `repa_target` is provided.
        repa_lambda (float, optional): Weight multiplying the REPA alignment loss. Defaults to 0.5.
        repa_t_min (float, optional): Minimum flow timestep `t` for applying REPA. Defaults to 0.0.
        repa_t_weighting (str, optional): Per-sample timestep weight (`"linear"` or `"none"`).
            Defaults to `"linear"`.
        repa_skip_uncond (bool, optional): Exclude samples where both `species` and `calltype`
            were dropped by CFG from REPA alignment. Defaults to `True`.
        return_components (bool, optional): If `True`, returns `(total_loss, {"fm": ..., "repa": ...})`.
            Defaults to `False`.

    Returns:
        torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]: Scalar total loss, or
            `(total_loss, components)` when `return_components=True`.

    References:
        Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, and M. Le, “Flow Matching for Generative Modeling,” Feb. 08, 2023, arXiv: arXiv:2210.02747. doi: 10.48550/arXiv.2210.02747.
    """
    B = x1.shape[0]
    device = x1.device

    # Independent CFG dropout for species and calltype (supports hard IDs and soft probabilities)
    if cfg_drop > 0.0:
        drop_sp = torch.rand(B, device=device, generator=generator) < cfg_drop
        drop_ct = torch.rand(B, device=device, generator=generator) < cfg_drop
        if species.is_floating_point():  # soft embedding
            sp = torch.where(drop_sp[:, None], torch.zeros_like(species), species)
        else:
            sp = torch.where(drop_sp, model.n_species, species)
        if calltype.is_floating_point():
            ct = torch.where(drop_ct[:, None], torch.zeros_like(calltype), calltype)
        else:
            ct = torch.where(drop_ct, model.n_calls, calltype)
        both_dropped = drop_sp & drop_ct
    else:
        sp = species
        ct = calltype
        both_dropped = torch.zeros(B, device=device, dtype=torch.bool)

    if t_sampling == "uniform":
        t = torch.rand(B, device=device, generator=generator)
    elif t_sampling == "logit_normal":
        t = torch.sigmoid(torch.randn(B, device=device, generator=generator))
    elif t_sampling == "mixed":
        u = torch.rand(B, device=device, generator=generator)
        ln = torch.sigmoid(torch.randn(B, device=device, generator=generator))
        use_u = torch.rand(B, device=device, generator=generator) < 0.5
        t = torch.where(use_u, u, ln)
    else:
        raise ValueError(
            f"Unsupported t_sampling={t_sampling!r}. Expected 'mixed', 'uniform', or 'logit_normal'."
        )

    x0 = torch.randn(x1.shape, device=device, dtype=x1.dtype, generator=generator)
    t_view = t[:, None, None]
    x_t = (1.0 - t_view) * x0 + t_view * x1
    v_target = x1 - x0

    use_repa = repa_target is not None and float(repa_lambda) > 0.0
    if use_repa:
        if repa_projector is None:
            raise ValueError("`repa_projector` must be provided when `repa_target` is set.")
        layer_idx = (
            int(repa_layer)
            if repa_layer is not None
            else max(0, len(model.blocks) // 2 - 1)
        )
        v_pred, hidden = model(
            x_t, t, sp, ct, pad_mask=pad_mask, duration=duration, return_hidden_layer=layer_idx
        )
    else:
        v_pred = model(x_t, t, sp, ct, pad_mask=pad_mask, duration=duration)
        hidden = None

    sq_err = (v_pred - v_target).pow(2)
    mask = pad_mask.unsqueeze(-1).float()
    loss_fm = (sq_err * mask).sum() / (mask.sum() * x1.shape[-1]).clamp(min=1.0)

    if use_repa:
        valid_mask = (~both_dropped) if repa_skip_uncond else None
        loss_repa = repa_alignment_loss(
            hidden,
            repa_target,
            pad_mask,
            repa_projector,
            t=t,
            t_min=repa_t_min,
            t_weighting=repa_t_weighting,
            valid_sample_mask=valid_mask,
        )
        total_loss = loss_fm + float(repa_lambda) * loss_repa
    else:
        loss_repa = torch.zeros((), device=device, dtype=loss_fm.dtype)
        total_loss = loss_fm

    if return_components:
        return total_loss, {"fm": loss_fm.detach(), "repa": loss_repa.detach()}
    return total_loss


@torch.no_grad()
def sample_ode(
    model,
    shape,
    species,
    calltype,
    steps=40,
    cfg_species=2.0,
    cfg_call=2.0,
    x_source=None,
    strength=1.0,
    seed=None,
    device="cuda",
    solver="midpoint",
    duration=None,
    cfg_interval=(0.0, 1.0),
):
    """Generate or edit normalized codec latents by ODE integration with decomposed CFG.

    Supports both from-scratch synthesis (`x_source=None`, `t: 0 -> 1`) and SDEdit-style
    editing (`x_source` provided, `t: (1 - strength) -> 1`), as well as **Interval CFG**
    (applying CFG only for `t in [cfg_interval[0], cfg_interval[1]]` to preserve sample
    diversity at early/late timesteps).

    Args:
        model (SmallAudioDiT): Trained (EMA) model in eval mode.
        shape (tuple[int, int, int]): Output latent shape `(B, T_lat, d_lat)`.
        species (torch.Tensor): Target species indices (`model.n_species` = null) or soft probs.
        calltype (torch.Tensor): Target call-type indices (`model.n_calls` = null) or soft probs.
        steps (int, optional): Number of ODE integration steps. Defaults to 40.
        cfg_species (float, optional): Species guidance weight. Defaults to 2.0.
        cfg_call (float, optional): Call-type guidance weight. Defaults to 2.0.
        x_source (torch.Tensor | None, optional): Normalized latent of a real clip for editing.
        strength (float, optional): Edit strength in `(0, 1]` when `x_source` is given. Defaults to 1.0.
        seed (int | None, optional): Optional RNG seed for reproducible counterfactuals.
        device (str, optional): Torch device. Defaults to `"cuda"`.
        solver (str, optional): ODE solver (`"midpoint"`, `"heun"`, or `"euler"`).
            Defaults to `"midpoint"`.
        duration (torch.Tensor | float | None, optional): Target clip duration in seconds
            (scalar float or `(B,)` tensor) for models with `use_duration_cond=True`. Kept
            fixed across conditional and unconditional CFG branches so guidance preserves length.
        cfg_interval (tuple[float, float], optional): `(t_lo, t_hi)` timestep window in `[0, 1]`
            where CFG is active. Outside this window, standard conditional velocity (`cfg=1.0`)
            is used, improving sample diversity (`recall`, `gen_div`) and saving NFE.
            Defaults to `(0.0, 1.0)` (CFG active at every step).

    Returns:
        torch.Tensor: Generated normalized latents of shape `shape`.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}.")
    if solver not in ("euler", "midpoint", "heun"):
        raise ValueError(f"Unsupported solver={solver!r}. Expected 'midpoint', 'heun', or 'euler'.")
    cfg_lo, cfg_hi = float(cfg_interval[0]), float(cfg_interval[1])
    if not (0.0 <= cfg_lo <= cfg_hi <= 1.0):
        raise ValueError(f"cfg_interval must satisfy 0.0 <= lo <= hi <= 1.0, got {cfg_interval!r}.")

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

    dur_vec = None
    if duration is not None:
        if isinstance(duration, torch.Tensor):
            dur_vec = duration.to(device=device, dtype=torch.float32)
            if dur_vec.ndim == 0:
                dur_vec = dur_vec.expand(B)
        else:
            dur_vec = torch.full((B,), float(duration), device=device, dtype=torch.float32)

    def _guided_v(x_cur: torch.Tensor, t_scalar: float) -> torch.Tensor:
        t_vec = torch.full((B,), t_scalar, device=device, dtype=x_cur.dtype)
        # Interval CFG: outside [cfg_lo, cfg_hi] (or when cfg_species==cfg_call==1.0), use plain conditional velocity
        if t_scalar < cfg_lo or t_scalar > cfg_hi or (
            abs(cfg_species - 1.0) < 1e-6 and abs(cfg_call - 1.0) < 1e-6
        ):
            return model(x_cur, t_vec, species, calltype, duration=dur_vec)
        v_uncond = model(x_cur, t_vec, null_sp, null_ct, duration=dur_vec)
        v_both = model(x_cur, t_vec, species, calltype, duration=dur_vec)
        if abs(cfg_species - cfg_call) < 1e-6:
            return v_uncond + cfg_species * (v_both - v_uncond)
        v_sp = model(x_cur, t_vec, species, null_ct, duration=dur_vec)
        return v_uncond + cfg_species * (v_sp - v_uncond) + cfg_call * (v_both - v_sp)

    for i in range(steps):
        t_i = t_start + i * dt
        v1 = _guided_v(x, t_i)
        if solver == "euler":
            x = x + dt * v1
        elif solver == "midpoint":
            x_mid = x + 0.5 * dt * v1
            v2 = _guided_v(x_mid, t_i + 0.5 * dt)
            x = x + dt * v2
        else:  # heun
            x_e = x + dt * v1
            v2 = _guided_v(x_e, min(1.0, t_i + dt))
            x = x + 0.5 * dt * (v1 + v2)
    return x
