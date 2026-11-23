"""Small Diffusion Transformer (DiT) with Conditional Flow Matching for bioacoustics."""

from .dit import (
    DiTBlock,
    SmallAudioDiT,
    SwiGLU,
    TimestepEmbedder,
    apply_rope,
    flow_matching_loss,
    sample_ode,
)
from .generation import generate_latents, synth
from .trainer import train

__all__ = [
    "SmallAudioDiT",
    "DiTBlock",
    "SwiGLU",
    "TimestepEmbedder",
    "apply_rope",
    "flow_matching_loss",
    "sample_ode",
    "train",
    "generate_latents",
    "synth",
]
