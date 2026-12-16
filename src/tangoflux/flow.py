"""Rectified Flow Matching loss and ODE sampling for TangoFlux.

Follows `declare-lab/TangoFlux`'s `FlowMatchEulerDiscreteScheduler` convention:
- `t = 0`: clean raw Oobleck latent `x0`
- `t = 1`: standard Gaussian noise `eps ~ N(0, I)`
- Forward interpolation: `x_t = (1 - t) * x0 + t * eps`
- Velocity target: `v_target = eps - x0`
- Inference integrates backwards from `t = 1 -> 0` (or `t = strength -> 0` for SDEdit).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from .model import TangoFluxLoRAModel
from .prompts import PromptEmbeddingCache


def sample_timesteps(
    batch_size: int,
    device: torch.device | str,
    *,
    t_sampling: str = "logit_normal",
    generator: Optional[torch.Generator] = None,
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Sample continuous flow timesteps `t` in `[eps, 1 - eps]` of shape `(batch_size,)`."""
    if t_sampling == "uniform":
        t = torch.rand(batch_size, device=device, generator=generator)
    elif t_sampling == "logit_normal":
        u = torch.randn(batch_size, device=device, generator=generator) * logit_std + logit_mean
        t = torch.sigmoid(u)
    elif t_sampling == "mixed":
        u_norm = torch.randn(batch_size, device=device, generator=generator) * logit_std + logit_mean
        t_ln = torch.sigmoid(u_norm)
        t_u = torch.rand(batch_size, device=device, generator=generator)
        use_u = torch.rand(batch_size, device=device, generator=generator) < 0.5
        t = torch.where(use_u, t_u, t_ln)
    else:
        raise ValueError(
            f"Unsupported t_sampling={t_sampling!r}. Expected 'logit_normal', 'mixed', or 'uniform'."
        )
    return t.clamp(min=eps, max=1.0 - eps)


def maybe_pad_latents(
    x0: torch.Tensor,
    mask: torch.Tensor,
    pad_to_max_seq_len: Optional[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optionally zero-pad `(B, T, C)` latents and `(B, T)` mask up to `pad_to_max_seq_len`."""
    if pad_to_max_seq_len is None or x0.shape[1] >= pad_to_max_seq_len:
        return x0, mask
    pad_len = int(pad_to_max_seq_len) - x0.shape[1]
    x0_pad = F.pad(x0, (0, 0, 0, pad_len))
    mask_pad = F.pad(mask, (0, pad_len), value=False)
    return x0_pad, mask_pad


def tangoflux_flow_loss(
    model: TangoFluxLoRAModel,
    x0: torch.Tensor,
    species: torch.Tensor,
    calltype: torch.Tensor,
    mask: torch.Tensor,
    durations: torch.Tensor,
    prompt_cache: PromptEmbeddingCache,
    *,
    cfg_drop: float = 0.15,
    pad_loss_weight: float = 0.0,
    t_sampling: str = "logit_normal",
    pad_to_max_seq_len: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Compute TangoFlux rectified flow matching MSE loss on raw Oobleck latents.

    Args:
        model: `TangoFluxLoRAModel` (Option A text-only or Option B hybrid class residuals).
        x0: Raw (unnormalized) Oobleck latents of shape `(B, T_lat, C_lat)`.
        species: Species class IDs `(B,)`.
        calltype: Calltype class IDs `(B,)`.
        mask: Boolean valid-frame mask `(B, T_lat)` (`True` on vocalization, `False` on padding).
        durations: Unpadded clip durations in seconds `(B,)`.
        prompt_cache: Precomputed Flan-T5 `PromptEmbeddingCache` on `x0.device`.
        cfg_drop: Classifier-free guidance dropout probability in `[0, 1]`.
        pad_loss_weight: Relative loss weight on padded frames (`0.0` = strict masked loss;
            small values like `0.05` encourage silence after `durations`).
        t_sampling: Timestep distribution (`"logit_normal"`, `"mixed"`, or `"uniform"`).
        pad_to_max_seq_len: Optional target latent sequence length (e.g. `645` for 30 s).
            `None` trains at the cache's native `T_lat` (e.g. `216` for 10 s).
        generator: Optional `torch.Generator` for deterministic validation loss.

    Returns:
        torch.Tensor: Scalar MSE loss tensor.
    """
    x0, mask = maybe_pad_latents(x0, mask, pad_to_max_seq_len)
    B = x0.shape[0]
    dev = x0.device

    t = sample_timesteps(B, dev, t_sampling=t_sampling, generator=generator)
    eps = torch.randn(x0.shape, device=dev, dtype=x0.dtype, generator=generator)

    t_col = t.view(B, 1, 1).to(dtype=x0.dtype)
    x_t = (1.0 - t_col) * x0 + t_col * eps
    v_target = eps - x0

    sp_in = species
    ct_in = calltype
    if cfg_drop > 0.0:
        if model.use_class_residuals:
            # Independent species/calltype dropout plus joint full-unconditional dropout
            # so both standard and decomposed CFG are well calibrated.
            joint_drop = torch.rand(B, device=dev, generator=generator) < cfg_drop
            drop_sp = (torch.rand(B, device=dev, generator=generator) < cfg_drop) | joint_drop
            drop_ct = (torch.rand(B, device=dev, generator=generator) < cfg_drop) | joint_drop
            sp_in = torch.where(drop_sp, torch.full_like(species, model.n_species), species)
            ct_in = torch.where(drop_ct, torch.full_like(calltype, model.n_calls), calltype)
            enc_hidden, enc_mask = prompt_cache.lookup(sp_in, ct_in)
        else:
            drop_txt = torch.rand(B, device=dev, generator=generator) < cfg_drop
            enc_hidden, enc_mask = prompt_cache.lookup(species, calltype, drop_mask=drop_txt)
    else:
        enc_hidden, enc_mask = prompt_cache.lookup(species, calltype)

    v_pred = model(
        hidden_states=x_t,
        timestep=t,
        encoder_hidden_states=enc_hidden,
        boolean_encoder_mask=enc_mask,
        duration=durations,
        species=sp_in if model.use_class_residuals else None,
        calltype=ct_in if model.use_class_residuals else None,
    )

    sq_err = (v_pred.float() - v_target.float()).pow(2).mean(dim=-1)  # (B, T_lat), https://github.com/declare-lab/TangoFlux/blob/164420faa2b3f8a28bb013ccde7006422a616fc7/tangoflux/model.py#L467-L473
    # Normalize per clip first so short vocalizations  receive the same gradient weight as long vocalizations within the same batch.
    valid_f = mask.float()
    valid_mse = (sq_err * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
    if pad_loss_weight <= 0.0:
        return valid_mse.mean()

    # Combine per-clip valid MSE and per-clip silence/padding MSE with constant ratio 
    # 1 : pad_loss_weight regardless of clip length, so 600+ silence frames never drown
    # out a short 15-frame vocalization while still anchoring frames [valid:645] to silence.
    pad_f = (~mask).float()
    pad_count = pad_f.sum(dim=1)
    pad_mse = (sq_err * pad_f).sum(dim=1) / pad_count.clamp(min=1.0)
    w = float(pad_loss_weight)
    per_clip = torch.where(
        pad_count > 0,
        (valid_mse + w * pad_mse) / (1.0 + w),
        valid_mse,
    )
    return per_clip.mean()


@torch.no_grad()
def sample_tangoflux_ode(
    model: torch.nn.Module,
    shape: tuple[int, int, int],
    *,
    duration: float | torch.Tensor,
    species: Optional[torch.Tensor] = None,
    calltype: Optional[torch.Tensor] = None,
    prompt_cache: Optional[PromptEmbeddingCache] = None,
    encoder_hidden_states: Optional[torch.Tensor] = None,
    boolean_encoder_mask: Optional[torch.Tensor] = None,
    uncond_hidden_states: Optional[torch.Tensor] = None,
    uncond_mask: Optional[torch.Tensor] = None,
    steps: int = 40,
    solver: str = "euler",
    cfg_scale: float = 3.5,
    cfg_species: Optional[float] = None,
    cfg_call: Optional[float] = None,
    x_source: Optional[torch.Tensor] = None,
    strength: float = 0.6,
    seed: Optional[int] = None,
    device: torch.device | str = "cpu",
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Integrate the TangoFlux rectified flow ODE from `t = 1 -> 0` (or `strength -> 0`).

    Supports:
    - Cached taxonomy conditioning via `(species, calltype, prompt_cache)`
    - Free-text conditioning via explicit `(encoder_hidden_states, boolean_encoder_mask)`
    - Standard 2-pass CFG (`cfg_scale`) and decomposed 3-pass CFG (`cfg_species != cfg_call`)
    - SDEdit-style latent editing when `x_source` is supplied
    - Both `"euler"` (equivalent to `FlowMatchEulerDiscreteScheduler`) and `"midpoint"` solvers
    """
    if solver not in ("euler", "midpoint"):
        raise ValueError(f"Unsupported solver={solver!r}. Expected 'euler' or 'midpoint'.")
    if steps < 1:
        raise ValueError(f"`steps` must be >= 1, got {steps}.")

    model.eval()
    B, T_lat, C_lat = shape
    dev = torch.device(device)
    model_dtype = dtype or next(model.parameters()).dtype

    use_class_residuals = bool(getattr(model, "use_class_residuals", False))
    n_species = int(getattr(model, "n_species", prompt_cache.n_species if prompt_cache else 0))
    n_calls = int(getattr(model, "n_calls", prompt_cache.n_calls if prompt_cache else 0))

    if isinstance(duration, torch.Tensor):
        dur_t = duration.to(device=dev, dtype=torch.float32)
        if dur_t.ndim == 0:
            dur_t = dur_t.expand(B)
    else:
        dur_t = torch.full((B,), float(duration), device=dev, dtype=torch.float32)

    # Resolve conditioning tensors
    decomposed = (
        prompt_cache is not None
        and species is not None
        and calltype is not None
        and cfg_species is not None
        and cfg_call is not None
        and abs(float(cfg_species) - float(cfg_call)) > 1e-6
    )

    if prompt_cache is not None and species is not None and calltype is not None:
        sp_t = species.to(device=dev, dtype=torch.long)
        ct_t = calltype.to(device=dev, dtype=torch.long)
        null_sp = torch.full_like(sp_t, n_species)
        null_ct = torch.full_like(ct_t, n_calls)

        cond_h, cond_m = prompt_cache.lookup(sp_t, ct_t)
        uncond_h, uncond_m = prompt_cache.lookup_unconditional(B)
        if decomposed:
            sp_only_h, sp_only_m = prompt_cache.lookup(sp_t, null_ct)
            ct_only_h, ct_only_m = prompt_cache.lookup(null_sp, ct_t)
    elif encoder_hidden_states is not None and boolean_encoder_mask is not None:
        sp_t = None
        ct_t = None
        null_sp = None
        null_ct = None
        cond_h = encoder_hidden_states.to(device=dev)
        cond_m = boolean_encoder_mask.to(device=dev, dtype=torch.bool)
        if cond_h.shape[0] == 1 and B > 1:
            cond_h = cond_h.expand(B, -1, -1)
            cond_m = cond_m.expand(B, -1)
        if uncond_hidden_states is not None and uncond_mask is not None:
            uncond_h = uncond_hidden_states.to(device=dev)
            uncond_m = uncond_mask.to(device=dev, dtype=torch.bool)
            if uncond_h.shape[0] == 1 and B > 1:
                uncond_h = uncond_h.expand(B, -1, -1)
                uncond_m = uncond_m.expand(B, -1)
        else:
            uncond_h = torch.zeros_like(cond_h)
            uncond_m = torch.zeros_like(cond_m)
            uncond_m[:, 0] = True
    else:
        raise ValueError(
            "Provide either `(species, calltype, prompt_cache)` or explicit "
            "`(encoder_hidden_states, boolean_encoder_mask)`."
        )

    effective_cfg = float(cfg_species) if (cfg_species is not None and not decomposed) else float(cfg_scale)

    gen = torch.Generator(device="cpu") # assure cross-device reproducibility and compatibility with MPS -> little costs 
    if seed is not None:
        gen.manual_seed(int(seed))
    eps = torch.randn((B, T_lat, C_lat), generator=gen, dtype=torch.float32).to(device=dev, dtype=model_dtype)

    if x_source is not None:
        t_start = max(1e-3, min(1.0, float(strength)))
        x_src = x_source.to(device=dev, dtype=model_dtype)
        x = (1.0 - t_start) * x_src + t_start * eps
    else:
        t_start = 1.0
        x = eps

    def _call_model(
        x_in: torch.Tensor,
        t_in: torch.Tensor,
        h_in: torch.Tensor,
        m_in: torch.Tensor,
        d_in: torch.Tensor,
        sp_in: Optional[torch.Tensor],
        ct_in: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if isinstance(model, TangoFluxLoRAModel):
            return model(
                hidden_states=x_in,
                timestep=t_in,
                encoder_hidden_states=h_in,
                boolean_encoder_mask=m_in,
                duration=d_in,
                species=sp_in if use_class_residuals else None,
                calltype=ct_in if use_class_residuals else None,
            )
        return model(
            hidden_states=x_in,
            timestep=t_in,
            encoder_hidden_states=h_in,
            boolean_encoder_mask=m_in,
            duration=d_in,
        )

    def _velocity(x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
        t_b = torch.full((B,), t_val, device=dev, dtype=model_dtype)
        if decomposed:
            x_3 = torch.cat([x_cur, x_cur, x_cur], dim=0)
            t_3 = torch.cat([t_b, t_b, t_b], dim=0)
            h_3 = torch.cat([uncond_h, sp_only_h, ct_only_h], dim=0)
            m_3 = torch.cat([uncond_m, sp_only_m, ct_only_m], dim=0)
            d_3 = torch.cat([dur_t, dur_t, dur_t], dim=0)
            sp_3 = torch.cat([null_sp, sp_t, null_sp], dim=0)  # type: ignore[list-item]
            ct_3 = torch.cat([null_ct, null_ct, ct_t], dim=0)  # type: ignore[list-item]
            v_all = _call_model(x_3, t_3, h_3, m_3, d_3, sp_3, ct_3)
            v_u, v_s, v_c = v_all.chunk(3, dim=0)
            return v_u + float(cfg_species) * (v_s - v_u) + float(cfg_call) * (v_c - v_u)  # type: ignore[arg-type]

        if abs(effective_cfg - 1.0) <= 1e-6:
            return _call_model(x_cur, t_b, cond_h, cond_m, dur_t, sp_t, ct_t)

        x_2 = torch.cat([x_cur, x_cur], dim=0)
        t_2 = torch.cat([t_b, t_b], dim=0)
        h_2 = torch.cat([uncond_h, cond_h], dim=0)
        m_2 = torch.cat([uncond_m, cond_m], dim=0)
        d_2 = torch.cat([dur_t, dur_t], dim=0)
        sp_2 = torch.cat([null_sp, sp_t], dim=0) if (sp_t is not None and null_sp is not None) else None
        ct_2 = torch.cat([null_ct, ct_t], dim=0) if (ct_t is not None and null_ct is not None) else None
        v_all = _call_model(x_2, t_2, h_2, m_2, d_2, sp_2, ct_2)
        v_u, v_c = v_all.chunk(2, dim=0)
        return v_u + effective_cfg * (v_c - v_u)

    sigmas = torch.linspace(t_start, 0.0, steps + 1, device=dev, dtype=torch.float32)
    for i in range(steps):
        t_cur = float(sigmas[i].item())
        t_next = float(sigmas[i + 1].item())
        dt = t_cur - t_next

        if solver == "euler":
            v = _velocity(x, t_cur)
            x = x - dt * v
        else:  # midpoint
            v1 = _velocity(x, t_cur)
            x_mid = x - 0.5 * dt * v1
            v2 = _velocity(x_mid, 0.5 * (t_cur + t_next))
            x = x - dt * v2

    return x
