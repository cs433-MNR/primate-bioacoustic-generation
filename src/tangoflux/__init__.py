"""TangoFlux LoRA fine-tuning, rectified flow matching, and generation package."""

from .backbone import (
    DurationEmbedder,
    TangoFluxBackbone,
    TangoFluxConfig,
    load_pretrained_tangoflux,
)
from .flow import maybe_pad_latents, sample_tangoflux_ode, sample_timesteps, tangoflux_flow_loss
from .generation import (
    LoadedTangoFlux,
    benchmark_model_pairs,
    discover_tangoflux_checkpoints,
    evaluate_generation,
    generate_latents,
    load_tangoflux_bundle,
    synth,
)
from .model import (
    DEFAULT_LORA_TARGET_MODULES,
    ClassResidualAdapter,
    TangoFluxLoRAModel,
    TrainableEMA,
    load_adapter_checkpoint,
    save_adapter_checkpoint,
)
from .prompts import (
    DEFAULT_PROMPT_TEMPLATE,
    DEFAULT_SPECIES_PROMPTS,
    PromptEmbeddingCache,
    build_or_load_prompt_cache,
    encode_free_prompts,
    enumerate_taxonomy_prompts,
    make_primate_prompt,
    resolve_condition_ids,
)
from .trainer import measure_conditioning_sensitivity, train

__all__ = [
    "DurationEmbedder",
    "TangoFluxConfig",
    "TangoFluxBackbone",
    "load_pretrained_tangoflux",
    "DEFAULT_SPECIES_PROMPTS",
    "DEFAULT_PROMPT_TEMPLATE",
    "make_primate_prompt",
    "enumerate_taxonomy_prompts",
    "PromptEmbeddingCache",
    "build_or_load_prompt_cache",
    "encode_free_prompts",
    "resolve_condition_ids",
    "DEFAULT_LORA_TARGET_MODULES",
    "ClassResidualAdapter",
    "TangoFluxLoRAModel",
    "TrainableEMA",
    "save_adapter_checkpoint",
    "load_adapter_checkpoint",
    "sample_timesteps",
    "maybe_pad_latents",
    "tangoflux_flow_loss",
    "sample_tangoflux_ode",
    "measure_conditioning_sensitivity",
    "train",
    "LoadedTangoFlux",
    "load_tangoflux_bundle",
    "generate_latents",
    "synth",
    "evaluate_generation",
    "benchmark_model_pairs",
    "discover_tangoflux_checkpoints",
]
