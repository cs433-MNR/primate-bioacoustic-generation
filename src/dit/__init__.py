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
from .generation import (
    DEFAULT_CKPT_ROOTS,
    LoadedDiT,
    benchmark_model_pairs,
    discover_checkpoints,
    evaluate_generation,
    evaluate_real_clips,
    generate_latents,
    load_dit_bundle,
    sweep_cfg,
    sweep_sdedit,
    sweep_steps_and_solvers,
    synth,
)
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
    "DEFAULT_CKPT_ROOTS",
    "LoadedDiT",
    "discover_checkpoints",
    "load_dit_bundle",
    "evaluate_generation",
    "evaluate_real_clips",
    "benchmark_model_pairs",
    "sweep_cfg",
    "sweep_steps_and_solvers",
    "sweep_sdedit",
]
