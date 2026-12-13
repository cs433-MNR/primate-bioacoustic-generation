"""LoRA adapter wrapper, optional hybrid class conditioning, and trainable-only EMA for TangoFlux."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator, Mapping, Optional, Sequence

import torch
import torch.nn as nn
from peft import LoraConfig

from common.constants import CALL_TYPES, CLASSES
from utils.types import PathLike

from .backbone import TangoFluxBackbone

# Target audio-stream attention projections only (not `add_*` text-stream projections)
# so LoRA adapts acoustic synthesis without suppressing pretrained text/class conditioning.
DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
)

# Text-stream parameter name markers inside `FluxTransformer2DModel`.
# Kept frozen when `freeze_text_stream=True` during full fine-tuning to prevent
# the conditioning stream from collapsing into an unconditional class average.
TEXT_STREAM_PARAM_MARKERS: tuple[str, ...] = (
    "add_q_proj",
    "add_k_proj",
    "add_v_proj",
    "to_add_out",
    "norm_added_q",
    "norm_added_k",
    "ff_context",
    "norm1_context",
    "context_embedder",
)


def _is_text_stream_param(name: str) -> bool:
    """Return True if a transformer parameter belongs to the text conditioning stream."""
    return any(marker in name for marker in TEXT_STREAM_PARAM_MARKERS)


class ClassResidualAdapter(nn.Module):
    """Zero-initialized `(species, calltype)` residual conditioning for TangoFlux (Option B).

    Adds learned species and calltype embeddings into `pooled_projections` (and optionally
    as 2 extra tokens into `encoder_hidden_states`). Because projections are zero-initialized
    and null class IDs use `padding_idx`, the adapter contributes exact `0.0` at step 0
    (and whenever a class is dropped for CFG), preserving pretrained TangoFlux behavior.

    Extra pooled: added to pooled_projections -> AdaLN, shift-scale every layer unformly across time frames
    Extra Tokens: appended to encoder_hidden_states -> joint attention, seelctive at specific points in time
    """

    def __init__(
        self,
        n_species: int,
        n_calls: int,
        pooled_dim: int,
        text_dim: int,
        cond_dim: int = 128,
        use_class_tokens: bool = False,
    ) -> None:
        super().__init__()
        self.n_species = int(n_species)
        self.n_calls = int(n_calls)
        self.pooled_dim = int(pooled_dim)
        self.text_dim = int(text_dim)
        self.cond_dim = int(cond_dim)
        self.use_class_tokens = bool(use_class_tokens)

        self.species_emb = nn.Embedding(self.n_species + 1, self.cond_dim, padding_idx=self.n_species) # embeddings + 1 CFG dimension
        self.calltype_emb = nn.Embedding(self.n_calls + 1, self.cond_dim, padding_idx=self.n_calls)
        nn.init.normal_(self.species_emb.weight, std=0.02) # avoids dLoss/demb to be stuck at zero -> zero-gradient
        nn.init.normal_(self.calltype_emb.weight, std=0.02)
        with torch.no_grad(): # zero-intialize the CFG null row
            self.species_emb.weight[self.n_species].zero_()
            self.calltype_emb.weight[self.n_calls].zero_()

        self.species_pooled_proj = nn.Linear(self.cond_dim, self.pooled_dim, bias=False)
        self.calltype_pooled_proj = nn.Linear(self.cond_dim, self.pooled_dim, bias=False)
        nn.init.zeros_(self.species_pooled_proj.weight)
        nn.init.zeros_(self.calltype_pooled_proj.weight)

        if self.use_class_tokens: # sequence attention token, on when using extra tokens, like duration tokens (see src/tangoflux/backbone.py/ TangoFluxBackbone::forward(), extra_tokens there)
            self.species_token_proj = nn.Linear(self.cond_dim, self.text_dim, bias=False)
            self.calltype_token_proj = nn.Linear(self.cond_dim, self.text_dim, bias=False)
            nn.init.zeros_(self.species_token_proj.weight)
            nn.init.zeros_(self.calltype_token_proj.weight)
        else:
            self.species_token_proj = None
            self.calltype_token_proj = None

    def forward(
        self,
        species: torch.Tensor,
        calltype: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute `(extra_pooled, extra_tokens)` for integer IDs `(B,)`."""
        sp_h = self.species_emb(species)
        ct_h = self.calltype_emb(calltype)
        extra_pooled = self.species_pooled_proj(sp_h) + self.calltype_pooled_proj(ct_h)

        extra_tokens: Optional[torch.Tensor] = None
        if self.use_class_tokens and self.species_token_proj is not None and self.calltype_token_proj is not None:
            sp_tok = self.species_token_proj(sp_h).unsqueeze(1)
            ct_tok = self.calltype_token_proj(ct_h).unsqueeze(1)
            extra_tokens = torch.cat([sp_tok, ct_tok], dim=1)
        return extra_pooled, extra_tokens


class TangoFluxLoRAModel(nn.Module):
    """Parameter-efficient LoRA fine-tuning wrapper around `TangoFluxBackbone`.

    Supports:
    - **Option A (default)**: Frozen base transformer + LoRA adapters + unfrozen `fc`
      conditioned on cached Flan-T5 text prompts and clip duration.
    - **Option B (`use_class_residuals=True`)**: Adds zero-initialized `(species, calltype)`
      residual conditioning onto `pooled_projections` (and optionally extra tokens) for
      stronger species separation and decomposed CFG.
    """

    def __init__(
        self,
        backbone: TangoFluxBackbone,
        *,
        lora_r: int = 16,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lora_target_modules: Sequence[str] = DEFAULT_LORA_TARGET_MODULES,
        full_finetune: bool = False,
        freeze_text_stream: bool = True,
        unfreeze_fc: bool = True,
        unfreeze_duration_embedder: bool = False,
        use_class_residuals: bool = False,
        class_cond_dim: int = 128,
        use_class_tokens: bool = False,
        n_species: int = len(CLASSES),
        n_calls: int = len(CALL_TYPES),
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.full_finetune = bool(full_finetune)
        self.freeze_text_stream = bool(freeze_text_stream)
        self.lora_r = 0 if self.full_finetune else int(lora_r)
        self.lora_alpha = int(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.lora_target_modules = tuple(str(m) for m in lora_target_modules)
        self.unfreeze_fc = bool(unfreeze_fc)
        self.unfreeze_duration_embedder = bool(unfreeze_duration_embedder)
        self.use_class_residuals = bool(use_class_residuals)
        self.class_cond_dim = int(class_cond_dim)
        self.use_class_tokens = bool(use_class_tokens)
        self.n_species = int(n_species)
        self.n_calls = int(n_calls)

        # Freeze entire base backbone first, then selectively enable trainable subsets.
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        if self.full_finetune:
            # Full fine-tuning of `FluxTransformer2DModel` (skip PEFT LoRA adapters).
            # When `freeze_text_stream=True` (recommended), text-stream projections stay
            # anchored while all ~402M audio-stream transformer weights train directly.
            self.has_lora = False
            for name, p in self.backbone.transformer.named_parameters():
                if self.freeze_text_stream and _is_text_stream_param(name):
                    p.requires_grad_(False)
                else:
                    p.requires_grad_(True)
        else:
            # PEFT LoRA adapter directly onto FluxTransformer2DModel via PeftAdapterMixin.
            self.has_lora = self.lora_r > 0
            if self.has_lora:
                lora_cfg = LoraConfig(  # see https://huggingface.co/docs/peft/v0.22.0/en/package_reference/lora
                    r=self.lora_r,
                    lora_alpha=self.lora_alpha,
                    lora_dropout=self.lora_dropout,
                    target_modules=list(self.lora_target_modules),
                    init_lora_weights="gaussian",
                )
                self.backbone.transformer.add_adapter(lora_cfg, adapter_name="default")
                # Enforce exact trainability: only LoRA weights inside transformer require grad.
                for name, p in self.backbone.transformer.named_parameters():
                    p.requires_grad_("lora_" in name)

        if self.unfreeze_fc:
            for p in self.backbone.fc.parameters():
                p.requires_grad_(True)

        if self.unfreeze_duration_embedder:
            for p in self.backbone.duration_emebdder.parameters():
                p.requires_grad_(True)

        # Option B
        if self.use_class_residuals:
            ref_param = next(self.backbone.parameters())
            self.class_adapter: Optional[ClassResidualAdapter] = ClassResidualAdapter(
                n_species=self.n_species,
                n_calls=self.n_calls,
                pooled_dim=self.backbone.joint_attention_dim,
                text_dim=self.backbone.text_embedding_dim,
                cond_dim=self.class_cond_dim,
                use_class_tokens=self.use_class_tokens,
            ).to(device=ref_param.device, dtype=ref_param.dtype)
        else:
            self.class_adapter = None

        if gradient_checkpointing:
            self.enable_gradient_checkpointing()

    def enable_gradient_checkpointing(self) -> None:
        """Enable non-reentrant gradient checkpointing compatible with frozen base + LoRA."""
        self.backbone.transformer.enable_gradient_checkpointing()
        if hasattr(self.backbone.transformer, "_gradient_checkpointing_func"):
            from functools import partial
            from torch.utils.checkpoint import checkpoint

            self.backbone.transformer._gradient_checkpointing_func = partial(
                checkpoint, use_reentrant=False
            )

    def adapter_config(self) -> dict[str, Any]:
        """Return JSON/checkpoint-serializable adapter configuration."""
        return {
            "full_finetune": self.full_finetune,
            "freeze_text_stream": self.freeze_text_stream,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "lora_target_modules": list(self.lora_target_modules),
            "unfreeze_fc": self.unfreeze_fc,
            "unfreeze_duration_embedder": self.unfreeze_duration_embedder,
            "use_class_residuals": self.use_class_residuals,
            "class_cond_dim": self.class_cond_dim,
            "use_class_tokens": self.use_class_tokens,
            "n_species": self.n_species,
            "n_calls": self.n_calls,
        }

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return list of all trainable parameters (LoRA/transformer + unfrozen conditioning heads)."""
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_counts(self) -> dict[str, int]:
        """Summarize total, trainable, LoRA, transformer, `fc`, duration, and class-adapter parameter counts."""
        total = 0
        trainable = 0
        lora = 0
        transformer = 0
        fc = 0
        duration = 0
        class_adapter = 0
        for name, p in self.named_parameters():
            n = p.numel()
            total += n
            if p.requires_grad:
                trainable += n
                if "lora_" in name:
                    lora += n
                elif name.startswith("backbone.transformer."):
                    transformer += n
                elif name.startswith("backbone.fc."):
                    fc += n
                elif name.startswith("backbone.duration_emebdder."):
                    duration += n
                elif name.startswith("class_adapter."):
                    class_adapter += n
        return {
            "total": total,
            "trainable": trainable,
            "lora": lora,
            "transformer": transformer,
            "fc": fc,
            "duration_embedder": duration,
            "class_adapter": class_adapter,
        }

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        boolean_encoder_mask: torch.Tensor,
        duration: torch.Tensor,
        *,
        species: Optional[torch.Tensor] = None,
        calltype: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass predicting latent velocity `(B, T_lat, C_lat)`."""
        extra_pooled: Optional[torch.Tensor] = None
        extra_tokens: Optional[torch.Tensor] = None
        if self.class_adapter is not None and species is not None and calltype is not None:
            extra_pooled, extra_tokens = self.class_adapter(species, calltype)

        return self.backbone(
            hidden_states=hidden_states,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            boolean_encoder_mask=boolean_encoder_mask,
            duration=duration,
            extra_pooled=extra_pooled,
            extra_tokens=extra_tokens,
        )

    def get_trainable_state_dict(
        self, *, dtype: Optional[torch.dtype] = None
    ) -> dict[str, torch.Tensor]:
        """Extract only trainable tensors on CPU for checkpoints (optionally cast to `dtype`)."""
        out: dict[str, torch.Tensor] = {}
        for name, p in self.named_parameters():
            if p.requires_grad:
                t = p.detach().cpu()
                out[name] = t.to(dtype=dtype) if dtype is not None else t.clone()
        return out

    def load_trainable_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        *,
        strict: bool = True,
    ) -> None:
        """Load compact trainable-only tensors into this model."""
        named = dict(self.named_parameters())
        expected_trainable = {k for k, p in named.items() if p.requires_grad}
        provided = set(state_dict.keys())
        missing = sorted(expected_trainable - provided)
        unexpected = sorted(provided - set(named.keys()))

        if strict and (missing or unexpected):
            raise RuntimeError(
                f"Trainable state_dict mismatch: missing={missing[:8]} (total {len(missing)}), "
                f"unexpected={unexpected[:8]} (total {len(unexpected)})."
            )

        with torch.no_grad():
            for name, tensor in state_dict.items():
                if name in named:
                    target = named[name]
                    target.copy_(tensor.to(device=target.device, dtype=target.dtype))


class TrainableEMA:
    """Memory-efficient Exponential Moving Average tracking only `requires_grad=True` tensors.

    Avoids duplicating frozen backbone tensors in VRAM while giving smooth EMA weights
    for validation and generation. Set `offload_to_cpu=True` during full fine-tuning
    to keep fp32 shadow tensors (and temporary swap backups) in host RAM instead of VRAM.
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.995,
        *,
        offload_to_cpu: bool = False,
    ) -> None:
        self.decay = float(decay)
        self.offload_to_cpu = bool(offload_to_cpu)
        self.shadow: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                t = p.detach().float()
                self.shadow[name] = t.cpu().clone() if self.offload_to_cpu else t.clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update shadow tensors in-place from `model`'s trainable parameters."""
        for name, p in model.named_parameters():
            if name in self.shadow:
                src = p.detach().float()
                if self.offload_to_cpu:
                    src = src.cpu()
                self.shadow[name].mul_(self.decay).add_(src, alpha=1.0 - self.decay)

    @contextmanager
    def apply_to(self, model: nn.Module) -> Generator[None, None, None]:
        """Temporarily swap EMA weights into `model`, restoring live weights on exit."""
        named = dict(model.named_parameters())
        backup: dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for name, shadow_val in self.shadow.items():
                    if name in named:
                        param = named[name]
                        backup[name] = (
                            param.detach().cpu().clone()
                            if self.offload_to_cpu
                            else param.detach().clone()
                        )
                        param.copy_(shadow_val.to(device=param.device, dtype=param.dtype))
            yield
        finally:
            with torch.no_grad():
                for name, orig_val in backup.items():
                    param = named[name]
                    param.copy_(orig_val.to(device=param.device, dtype=param.dtype))

    def state_dict(
        self, *, dtype: Optional[torch.dtype] = None
    ) -> dict[str, torch.Tensor]:
        """Return CPU copy of EMA shadow weights for checkpointing."""
        out: dict[str, torch.Tensor] = {}
        for name, t in self.shadow.items():
            cpu_t = t.detach().cpu()
            out[name] = cpu_t.to(dtype=dtype) if dtype is not None else cpu_t.clone()
        return out

    def load_state_dict(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        """Restore EMA shadow weights from a checkpoint dict."""
        for name, tensor in state_dict.items():
            if name in self.shadow:
                self.shadow[name].copy_(
                    tensor.to(device=self.shadow[name].device, dtype=self.shadow[name].dtype)
                )


def save_adapter_checkpoint(
    path: PathLike,
    model: TangoFluxLoRAModel,
    *,
    ema: Optional[TrainableEMA] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    extra_meta: Optional[Mapping[str, Any]] = None,
    ckpt_dtype: Optional[torch.dtype] = None,
) -> Path:
    """Save a trainable-weights checkpoint with optional EMA and training state."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "backbone_config": model.backbone.config.to_dict(),  # TangoFluxBackbone to dictionary
        "adapter_config": model.adapter_config(),  # TangoFluxLoRAModel to dictionary
        "trainable": model.get_trainable_state_dict(dtype=ckpt_dtype),
    }
    if ema is not None:
        payload["ema"] = ema.state_dict(dtype=ckpt_dtype)
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if extra_meta:
        payload.update(dict(extra_meta))
    torch.save(payload, out)
    return out


def load_adapter_checkpoint(
    backbone: TangoFluxBackbone,
    ckpt_path: PathLike,
    *,
    use_ema: bool = True,
    gradient_checkpointing: bool = False,
) -> tuple[TangoFluxLoRAModel, dict[str, Any]]:
    """Attach LoRA/adapter layers defined in `ckpt_path` onto `backbone` and load weights."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
    adapter_cfg = dict(ckpt["adapter_config"])
    model = TangoFluxLoRAModel(
        backbone,
        **adapter_cfg,
        gradient_checkpointing=gradient_checkpointing,
    )
    weights_key = "ema" if (use_ema and "ema" in ckpt) else "trainable"
    model.load_trainable_state_dict(ckpt[weights_key], strict=True)
    return model, ckpt
