"""Vendored TangoFlux backbone wrapper built on top of `diffusers` and `safetensors`.

Matches `declare-lab/TangoFlux`'s `config.json` and `tangoflux.safetensors` parameter names
verbatim so pretrained weights load cleanly without pulling in upstream `tangoflux` version pins.
Flan-T5 (`prompts.py`) and `AutoencoderOobleck` (`codec.oobleck`) are kept external so training
can run purely on cached raw Oobleck latents and cached text embeddings.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
from diffusers import FlowMatchEulerDiscreteScheduler, FluxTransformer2DModel

from utils.types import DeviceLike, PathLike
from utils.utils import resolve_device

try:
    from diffusers.models.condition_embedders.condition_embedder_stable_audio import (
        StableAudioPositionalEmbedding,
    )
except ImportError:  # pragma: no cover,  fallback if diffusers moves internal module
    class StableAudioPositionalEmbedding(nn.Module):
        """Continuous-time Fourier positional embedding matching Stable Audio / TangoFlux."""

        def __init__(self, dim: int) -> None:
            super().__init__()
            if dim % 2 != 0:
                raise ValueError(f"`dim` must be even, got {dim}.")
            self.weights = nn.Parameter(torch.randn(dim // 2))

        def forward(self, times: torch.Tensor) -> torch.Tensor:
            times = times[..., None]
            freqs = times * self.weights[None] * 2.0 * math.pi
            fouriered = torch.cat((freqs.sin(), freqs.cos()), dim=-1)
            return torch.cat((times, fouriered), dim=-1)


def _resolve_axes_dims_rope(
    attention_head_dim: int,
    axes_dims_rope: Optional[tuple[int, int, int]] = None,
) -> tuple[int, int, int]:
    """Return 3-axis RoPE dimensions summing to `attention_head_dim` (all even)."""
    if axes_dims_rope is not None:
        resolved = tuple(int(x) for x in axes_dims_rope)
        if len(resolved) != 3 or sum(resolved) != attention_head_dim or any(x % 2 != 0 for x in resolved):
            raise ValueError(
                f"`axes_dims_rope` must be 3 even ints summing to attention_head_dim={attention_head_dim}, "
                f"got {resolved}."
            )
        return resolved  # type: ignore[return-value]

    if attention_head_dim == 128:
        return (16, 56, 56)

    if attention_head_dim % 2 != 0 or attention_head_dim < 6:
        raise ValueError(
            f"`attention_head_dim` must be an even integer >= 6 to build 3-axis RoPE, got {attention_head_dim}."
        )
    # Split evenly into 3 even integers summing to attention_head_dim (used for tiny test models).
    half_total = attention_head_dim // 2
    a0 = max(1, half_total // 8)
    rem = half_total - a0
    a1 = rem // 2
    a2 = rem - a1
    return (2 * a0, 2 * a1, 2 * a2)


class DurationEmbedder(nn.Module):
    """Continuous duration embedder matching `declare-lab/TangoFlux`'s `DurationEmbedder`.

    Maps scalar durations in `[min_value, max_value]` (seconds) into `(B, 1, number_embedding_dim)`
    tokens concatenated onto `encoder_hidden_states`.

    See: https://github.com/declare-lab/TangoFlux/blob/main/tangoflux/model.py
    """

    def __init__(
        self,
        number_embedding_dim: int,
        min_value: float = 0.0,
        max_value: float = 30.0,
        internal_dim: int = 256,
    ) -> None:
        super().__init__()
        self.time_positional_embedding = nn.Sequential(
            StableAudioPositionalEmbedding(internal_dim),
            nn.Linear(in_features=internal_dim + 1, out_features=number_embedding_dim),
        )
        self.number_embedding_dim = int(number_embedding_dim)
        self.min_value = float(min_value)
        self.max_value = float(max_value)
        # dtype not necessary

    def forward(self, floats: torch.Tensor) -> torch.Tensor:
        """Embed a 1D tensor of clip durations `(B,)` -> `(B, 1, number_embedding_dim)`."""
        floats = floats.clamp(self.min_value, self.max_value)
        denom = max(self.max_value - self.min_value, 1e-6)
        normalized_floats = (floats - self.min_value) / denom
        embedder_dtype = next(self.time_positional_embedding.parameters()).dtype
        normalized_floats = normalized_floats.to(dtype=embedder_dtype)
        embedding = self.time_positional_embedding(normalized_floats)
        return embedding.view(-1, 1, self.number_embedding_dim)


@dataclass
class TangoFluxConfig:
    """Architecture configuration mirroring `declare-lab/TangoFlux/config.json`."""

    num_layers: int = 6
    num_single_layers: int = 18
    in_channels: int = 64
    attention_head_dim: int = 128
    joint_attention_dim: int = 1024
    num_attention_heads: int = 8
    text_embedding_dim: int = 1024
    audio_seq_len: int = 645
    max_duration: float = 30.0
    max_text_seq_len: int = 64
    text_encoder_name: str = "google/flan-t5-large"
    uncondition: bool = False
    axes_dims_rope: Optional[tuple[int, int, int]] = None

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> TangoFluxConfig:
        """Build a `TangoFluxConfig` from a Hugging Face `config.json` mapping."""
        joint_dim = int(cfg.get("joint_attention_dim", 1024))
        axes = cfg.get("axes_dims_rope", None)
        axes_tuple = tuple(int(x) for x in axes) if axes is not None else None
        return cls(
            num_layers=int(cfg.get("num_layers", 6)),
            num_single_layers=int(cfg.get("num_single_layers", 18)),
            in_channels=int(cfg.get("in_channels", 64)),
            attention_head_dim=int(cfg.get("attention_head_dim", 128)),
            joint_attention_dim=joint_dim,
            num_attention_heads=int(cfg.get("num_attention_heads", 8)),
            text_embedding_dim=int(cfg.get("text_embedding_dim", joint_dim)),
            audio_seq_len=int(cfg.get("audio_seq_len", 645)),
            max_duration=float(cfg.get("max_duration", 30.0)),
            max_text_seq_len=int(cfg.get("max_text_seq_len", 64)),
            text_encoder_name=str(cfg.get("text_encoder_name", "google/flan-t5-large")),
            uncondition=bool(cfg.get("uncondition", False)),
            axes_dims_rope=axes_tuple,  # type: ignore[arg-type]
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON/checkpoint-friendly dictionary."""
        return asdict(self)


class TangoFluxBackbone(nn.Module):
    """TangoFlux latent rectified-flow transformer without bundled VAE or text encoder.

    Preserves the exact submodule attribute names (`fc`, `duration_emebdder`, `transformer`)
    used by `declare-lab/TangoFlux`'s `tangoflux.safetensors`.
    
    Reference:
        https://github.com/declare-lab/TangoFlux/blob/main/tangoflux/model.py
    """

    def __init__(self, config: TangoFluxConfig | Mapping[str, Any]) -> None:
        super().__init__()
        if not isinstance(config, TangoFluxConfig):
            config = TangoFluxConfig.from_dict(config) # build TangoFluxConfig from the mapping
        self.config = config
        self.in_channels = config.in_channels
        self.audio_seq_len = config.audio_seq_len
        self.max_duration = config.max_duration
        self.text_embedding_dim = config.text_embedding_dim
        self.joint_attention_dim = config.joint_attention_dim

        axes_dims_rope = _resolve_axes_dims_rope(
            config.attention_head_dim, config.axes_dims_rope
        )
        self.fc = nn.Sequential(
            nn.Linear(self.text_embedding_dim, self.joint_attention_dim),
            nn.ReLU(),
        )
        # Keep exact upstream spelling (`duration_emebdder`) so safetensors keys match 1:1.
        self.duration_emebdder = DurationEmbedder(
            self.text_embedding_dim,
            min_value=0.0,
            max_value=self.max_duration,
        )
        self.transformer = FluxTransformer2DModel(
            in_channels=config.in_channels,
            num_layers=config.num_layers,
            num_single_layers=config.num_single_layers,
            attention_head_dim=config.attention_head_dim,
            num_attention_heads=config.num_attention_heads,
            joint_attention_dim=config.joint_attention_dim,
            pooled_projection_dim=config.text_embedding_dim,
            guidance_embeds=False,
            axes_dims_rope=axes_dims_rope,
        )
        self.noise_scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)
        self.load_report: dict[str, Any] = {}

    @staticmethod
    def masked_mean_pool(
        encoder_hidden_states: torch.Tensor,
        boolean_encoder_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked mean over valid text tokens (MPS-safe equivalent of `nanmean`)."""
        mask_f = boolean_encoder_mask.unsqueeze(-1).to(dtype=encoder_hidden_states.dtype)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        return (encoder_hidden_states * mask_f).sum(dim=1) / denom

    @staticmethod
    def build_rotary_ids(
        audio_seq_len: int,
        text_seq_len: int,
        device: torch.device | str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build 2D `(txt_ids, audio_ids)` rotary position coordinate tensors. 3 coordintes columns since FluxTransformer2DModel is designed for 2D images."""
        txt_ids = torch.zeros(text_seq_len, 3, device=device, dtype=torch.float32) # (text_seq_len, 3)
        audio_ids = (
            torch.arange(audio_seq_len, device=device, dtype=torch.float32)
            .unsqueeze(-1) # (audio_seq_len, 1)
            .repeat(1, 3) # (audio_seq_len, 3) with rows [i, i, i]
        )
        return txt_ids, audio_ids

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        boolean_encoder_mask: torch.Tensor,
        duration: torch.Tensor,
        *,
        extra_pooled: Optional[torch.Tensor] = None,
        extra_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict latent velocity `v = eps - x0` for noisy Oobleck latents.

        Args:
            hidden_states: Noisy latents `x_t` of shape `(B, T_lat, C_lat)`.
            timestep: Continuous flow timesteps `t` in `[0, 1]` of shape `(B,)`.
                (`FluxTransformer2DModel` multiplies by 1000 internally.)
            encoder_hidden_states: Text token embeddings `(B, L_txt, D_txt)`.
            boolean_encoder_mask: Boolean valid-token mask `(B, L_txt)`.
            duration: Clip durations in seconds `(B,)`.
            extra_pooled: Optional additive residual `(B, D_txt)` added to `pooled_projections`
                after `self.fc(...)` (used by hybrid Option B class conditioning).
            extra_tokens: Optional extra conditioning tokens `(B, K, D_txt)` concatenated
                between text tokens and the duration token.

        Returns:
            torch.Tensor: Predicted velocity of shape `(B, T_lat, C_lat)`.
        """
        target_dtype = hidden_states.dtype
        encoder_hidden_states = encoder_hidden_states.to(dtype=target_dtype)
        pooled_raw = self.masked_mean_pool(encoder_hidden_states, boolean_encoder_mask)
        pooled_projections = self.fc(pooled_raw)
        if extra_pooled is not None:
            pooled_projections = pooled_projections + extra_pooled.to(dtype=pooled_projections.dtype)

        duration_hidden = self.duration_emebdder(duration).to(dtype=target_dtype)
        parts = [encoder_hidden_states]
        if extra_tokens is not None:
            parts.append(extra_tokens.to(dtype=target_dtype))
        parts.append(duration_hidden) # parts = (hidden_states, extra_tokens, duration_embed)
        cond_hidden = torch.cat(parts, dim=1)

        txt_ids, audio_ids = self.build_rotary_ids(
            audio_seq_len=hidden_states.shape[1],
            text_seq_len=cond_hidden.shape[1],
            device=hidden_states.device,
        )

        out = self.transformer(
            hidden_states=hidden_states,
            encoder_hidden_states=cond_hidden,
            pooled_projections=pooled_projections,
            timestep=timestep.to(dtype=target_dtype),
            img_ids=audio_ids,
            txt_ids=txt_ids,
            guidance=None,
            return_dict=False,
        )[0]
        return out


def load_pretrained_tangoflux(
    repo_id: str = "declare-lab/TangoFlux",
    device: DeviceLike = "auto",
    dtype: Optional[torch.dtype] = None,
    local_dir: Optional[PathLike] = None,
    strict: bool = True,
    weights_filename: str = "tangoflux.safetensors",
    config_filename: str = "config.json",
) -> TangoFluxBackbone:
    """Download (or read locally) and strictly load pretrained TangoFlux weights.

    Any `text_encoder.*` keys present in `tangoflux.safetensors` are intentionally skipped
    because Flan-T5 embeddings are precomputed and cached separately via `tangoflux.prompts`.

    Args:
        repo_id: Hugging Face repository ID (`"declare-lab/TangoFlux"`).
        device: Target torch device (`"auto"`, `"cuda"`, `"mps"`, or `"cpu"`).
        dtype: Optional weight dtype override (defaults to `torch.float32`).
        local_dir: Optional local folder containing `config.json` and `tangoflux.safetensors`.
        strict: If `True`, raises `RuntimeError` if any non-`text_encoder` keys are missing
            or unexpected. Defaults to `True`.
        weights_filename: Safetensors filename inside `repo_id` or `local_dir`.
        config_filename: Config JSON filename inside `repo_id` or `local_dir`.

    Returns:
        TangoFluxBackbone: Loaded backbone with `load_report` populated.
    """
    from safetensors.torch import load_file

    if local_dir is not None:
        base_dir = Path(local_dir)
        cfg_path = base_dir / config_filename
        weights_path = base_dir / weights_filename
    else:
        from huggingface_hub import hf_hub_download

        cfg_path = Path(hf_hub_download(repo_id=repo_id, filename=config_filename))
        weights_path = Path(hf_hub_download(repo_id=repo_id, filename=weights_filename))

    with open(cfg_path, encoding="utf-8") as f:
        cfg_dict = json.load(f)

    backbone = TangoFluxBackbone(TangoFluxConfig.from_dict(cfg_dict))
    raw_sd = load_file(str(weights_path), device="cpu")

    filtered_sd: dict[str, torch.Tensor] = {}
    skipped_text_keys: list[str] = []
    for k, v in raw_sd.items():
        if k.startswith("text_encoder."):
            skipped_text_keys.append(k)
        else:
            filtered_sd[k] = v

    incompatible = backbone.load_state_dict(filtered_sd, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    backbone.load_report = {
        "repo_id": repo_id,
        "config_path": str(cfg_path),
        "weights_path": str(weights_path),
        "loaded_keys": len(filtered_sd) - len(unexpected),
        "skipped_text_encoder_keys": len(skipped_text_keys),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"Strict TangoFlux state_dict check failed for {weights_path}: "
            f"missing={missing[:10]} (total {len(missing)}), "
            f"unexpected={unexpected[:10]} (total {len(unexpected)})."
        )

    dev = resolve_device(str(device))
    if dtype is not None:
        backbone = backbone.to(device=dev, dtype=dtype)
    else:
        backbone = backbone.to(device=dev)
    return backbone
