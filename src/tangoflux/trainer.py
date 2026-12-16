"""Training script for TangoFlux LoRA fine-tuning on cached raw Oobleck latents.

Configured via Hydra (`configs/tangoflux/tangoflux_base.yaml` and preset configs) and reuses:
- `src/dataset/` (`CachedLatentDataset(normalize=False, return_duration=True)`,
  `make_balanced_loader`, `make_eval_loader`)
- `src/codec/` (`load_codec("oobleck")`, `decode_latent`)
- `src/monitoring/` (`WandbMonitor`)

Example CLI usage:
    uv run python src/tangoflux/trainer.py
    uv run python src/tangoflux/trainer.py train.batch_size=8 train.grad_accum_steps=4 train.mixed_precision=bf16
    uv run python src/tangoflux/trainer.py model.use_class_residuals=true
"""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

from codec import decode_latent, load_codec
from common.constants import CALL_TYPES, CLASSES
from dataset import CachedLatentDataset, make_balanced_loader, make_eval_loader
from monitoring import WandbMonitor
from utils.types import ConfigSource, DeviceLike
from utils.utils import load_dict_config, resolve_device


from tangoflux.backbone import TangoFluxBackbone, load_pretrained_tangoflux
from tangoflux.flow import sample_tangoflux_ode, tangoflux_flow_loss
from tangoflux.model import (
    DEFAULT_LORA_TARGET_MODULES,
    TangoFluxLoRAModel,
    TrainableEMA,
    save_adapter_checkpoint,
)
from tangoflux.prompts import (
    DEFAULT_PROMPT_TEMPLATE,
    PromptEmbeddingCache,
    build_or_load_prompt_cache,
)


def _resolve_amp_context(mixed_precision: str, device: str):
    """Return `(autocast_factory, grad_scaler, resolved_mode)` for `device`."""
    mode = str(mixed_precision).strip().lower()
    if mode == "auto":
        if device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            mode = "bf16"
        else:
            mode = "no"

    if mode in ("no", "none", "fp32", "false"):
        return nullcontext, None, "fp32"

    if mode == "bf16":
        if device == "cuda":
            return (lambda: torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)), None, "bf16"
        if device == "mps":
            return (lambda: torch.amp.autocast(device_type="mps", dtype=torch.bfloat16)), None, "bf16"
        return (lambda: torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16)), None, "bf16"

    if mode == "fp16":
        if device == "cuda":
            return (
                (lambda: torch.amp.autocast(device_type="cuda", dtype=torch.float16)),
                torch.amp.GradScaler("cuda"),
                "fp16",
            )
        if device == "mps":
            return (lambda: torch.amp.autocast(device_type="mps", dtype=torch.float16)), None, "fp16"
        raise ValueError("`mixed_precision='fp16'` is only supported on CUDA or MPS devices.")

    raise ValueError(
        f"Unsupported mixed_precision={mixed_precision!r}. Expected 'no', 'fp32', 'bf16', 'fp16', or 'auto'."
    )


def _resolve_ckpt_dtype(ckpt_dtype: Any) -> Optional[torch.dtype]:
    """Resolve optional checkpoint tensor dtype string ('bf16', 'fp16', 'fp32', or None)."""
    if ckpt_dtype is None:
        return None
    val = str(ckpt_dtype).strip().lower()
    if val in ("", "none", "null", "auto"):
        return None
    if val in ("bf16", "bfloat16"):
        return torch.bfloat16
    if val in ("fp16", "float16"):
        return torch.float16
    if val in ("fp32", "float32"):
        return torch.float32
    raise ValueError(
        f"Unsupported ckpt_dtype={ckpt_dtype!r}. Expected None, 'bf16', 'fp16', or 'fp32'."
    )


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to `min_lr_ratio * base_lr`."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), total_steps - 1))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate_loss(
    model: TangoFluxLoRAModel,
    loader: torch.utils.data.DataLoader,
    prompt_cache: PromptEmbeddingCache,
    device: DeviceLike,
    *,
    eval_seed: int = 42,
    t_sampling: str = "logit_normal",
    pad_loss_weight: float = 0.0,
    pad_to_max_seq_len: Optional[int] = None,
    autocast_ctx=nullcontext,
) -> float:
    """Compute deterministic validation rectified-flow MSE loss without CFG dropout."""
    model.eval()
    dev = str(device)
    # Use a CPU generator when running on MPS (MPS generator support varies across ops).
    gen_device = dev if dev == "cuda" else "cpu"
    gen = torch.Generator(device=gen_device)
    gen.manual_seed(eval_seed)

    total_loss = 0.0
    total_samples = 0
    for x0, sp, ct, mask, durations in loader:
        x0 = x0.to(dev, non_blocking=True)
        sp = sp.to(dev, non_blocking=True)
        ct = ct.to(dev, non_blocking=True)
        mask = mask.to(dev, non_blocking=True)
        durations = durations.to(dev, non_blocking=True)

        # Keep generator device consistent with tensors passed into flow loss.
        if gen_device != dev:
            # Generate reproducible seed per batch via CPU generator.
            batch_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=gen).item())
            batch_gen = torch.Generator(device=dev).manual_seed(batch_seed)
        else:
            batch_gen = gen

        with autocast_ctx():
            loss = tangoflux_flow_loss(
                model,
                x0,
                sp,
                ct,
                mask,
                durations,
                prompt_cache,
                cfg_drop=0.0,
                pad_loss_weight=pad_loss_weight,
                t_sampling=t_sampling,
                pad_to_max_seq_len=pad_to_max_seq_len,
                generator=batch_gen,
            )
        bs = x0.shape[0]
        total_loss += float(loss.item()) * bs
        total_samples += bs
    return total_loss / max(1, total_samples)


@torch.no_grad()
def measure_conditioning_sensitivity(
    model: TangoFluxLoRAModel,
    prompt_cache: PromptEmbeddingCache,
    *,
    seq_len: int,
    d_lat: int,
    device: DeviceLike,
    seed: int = 42,
    autocast_ctx=nullcontext,
) -> dict[str, float]:
    """Measure relative velocity difference across distinct classes and vs. unconditional.

    Guards against conditioning collapse during fine-tuning:
    - `cond_sep_rel`: `||v(Diana/Alarm) - v(Badius/Copulation)|| / ||v(Diana/Alarm)||`
      on the first vocalization window (`min(65, seq_len)` frames).
    - `cond_cfg_rel`: `||v(Diana/Alarm) - v(uncond)|| / ||v(Diana/Alarm)||`.
    """
    model.eval()
    dev = str(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x_t = torch.randn((1, int(seq_len), int(d_lat)), generator=gen, dtype=torch.float32).to(dev)
    t = torch.tensor([0.5], device=dev, dtype=torch.float32)
    dur = torch.tensor([3.0], device=dev, dtype=torch.float32)

    sp_a_idx = CLASSES.index("Diana") if "Diana" in CLASSES else 0
    ct_a_idx = CALL_TYPES.index("Alarm") if "Alarm" in CALL_TYPES else 0
    sp_b_idx = CLASSES.index("Badius") if "Badius" in CLASSES else min(1, model.n_species - 1)
    ct_b_idx = CALL_TYPES.index("Copulation") if "Copulation" in CALL_TYPES else min(2, model.n_calls - 1)

    sp_a = torch.tensor([sp_a_idx], device=dev, dtype=torch.long)
    ct_a = torch.tensor([ct_a_idx], device=dev, dtype=torch.long)
    sp_b = torch.tensor([sp_b_idx], device=dev, dtype=torch.long)
    ct_b = torch.tensor([ct_b_idx], device=dev, dtype=torch.long)
    sp_u = torch.tensor([model.n_species], device=dev, dtype=torch.long)
    ct_u = torch.tensor([model.n_calls], device=dev, dtype=torch.long)

    h_a, m_a = prompt_cache.lookup(sp_a, ct_a)
    h_b, m_b = prompt_cache.lookup(sp_b, ct_b)
    h_u, m_u = prompt_cache.lookup_unconditional(1)

    x_3 = x_t.expand(3, -1, -1)
    t_3 = t.expand(3)
    d_3 = dur.expand(3)
    h_3 = torch.cat([h_a, h_b, h_u], dim=0)
    m_3 = torch.cat([m_a, m_b, m_u], dim=0)
    sp_3 = torch.cat([sp_a, sp_b, sp_u], dim=0) if model.use_class_residuals else None
    ct_3 = torch.cat([ct_a, ct_b, ct_u], dim=0) if model.use_class_residuals else None

    with autocast_ctx():
        v_all = model(
            hidden_states=x_3,
            timestep=t_3,
            encoder_hidden_states=h_3,
            boolean_encoder_mask=m_3,
            duration=d_3,
            species=sp_3,
            calltype=ct_3,
        ).float()

    win = min(65, int(seq_len))
    v_a, v_b, v_u = v_all[0, :win], v_all[1, :win], v_all[2, :win]
    denom = float(v_a.norm().item()) + 1e-8
    return {
        "cond_sep_rel": float((v_a - v_b).norm().item()) / denom,
        "cond_cfg_rel": float((v_a - v_u).norm().item()) / denom,
    }


def train(
    cfg: ConfigSource,
    *,
    backbone: Optional[TangoFluxBackbone] = None,
    prompt_cache: Optional[PromptEmbeddingCache] = None,
    preview_codec: Optional[Any] = None,
) -> Path:
    """Fine-tune TangoFlux with LoRA on cached raw Oobleck primate latents.

    Args:
        cfg: Hydra `DictConfig` or path to a `.yaml` config (`configs/tangoflux/tangoflux_base.yaml`).
        backbone: Optional preloaded `TangoFluxBackbone` (useful for tests or notebooks).
        prompt_cache: Optional preloaded `PromptEmbeddingCache` (skips Flan-T5 loading).
        preview_codec: Optional preloaded `OobleckCodec` for periodic audio previews.

    Returns:
        Path: Path to the best saved lightweight LoRA adapter checkpoint.
    """
    cfg = load_dict_config(cfg)

    dev = resolve_device(str(cfg.get("device", "auto")))
    data_cfg = cfg.get("data", {})
    prompts_cfg = cfg.get("prompts", {})
    model_cfg = cfg.model
    train_cfg = cfg.train
    wandb_cfg = cfg.get("wandb", {})

    autocast_ctx, scaler, amp_mode = _resolve_amp_context(
        str(train_cfg.get("mixed_precision", "no")), dev
    )
    print(f"Device: {dev} | precision: {amp_mode}")

    cache_path = Path(train_cfg.cache)
    min_pair_count = int(data_cfg.get("min_pair_count", 0))
    pad_to_max_seq_len_raw = data_cfg.get("pad_to_max_seq_len", None)
    pad_to_max_seq_len = int(pad_to_max_seq_len_raw) if pad_to_max_seq_len_raw is not None else None

    try:
        dataset = CachedLatentDataset(
            cache_path,
            split="train",
            min_pair_count=min_pair_count,
            normalize=False,
            return_duration=True,
        )
        val_dataset = CachedLatentDataset(
            cache_path,
            split="val",
            min_pair_count=min_pair_count,
            normalize=False,
            return_duration=True,
        )
    except KeyError:
        print(
            f"Warning: {cache_path} has no 'splits' tensor; training on all cached clips "
            "without a validation split."
        )
        dataset = CachedLatentDataset(
            cache_path,
            split=None,
            min_pair_count=min_pair_count,
            normalize=False,
            return_duration=True,
        )
        val_dataset = None

    batch_size = int(train_cfg.batch_size)
    grad_accum_steps = max(1, int(train_cfg.get("grad_accum_steps", 1)))
    sampler_alpha = float(train_cfg.get("sampler_alpha", 0.5))
    sampler_min_count = int(train_cfg.get("sampler_min_count", 10))
    cfg_num_workers = train_cfg.get("num_workers", None)
    num_workers = int(cfg_num_workers) if cfg_num_workers is not None else (2 if dev == "cuda" else 0)
    cfg_pin_memory = train_cfg.get("pin_memory", None)
    pin_memory = bool(cfg_pin_memory) if cfg_pin_memory is not None else (dev == "cuda")

    loader = make_balanced_loader(
        dataset,
        batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        min_count=sampler_min_count,
        alpha=sampler_alpha,
    )
    val_loader = (
        make_eval_loader(val_dataset, batch_size, num_workers=num_workers, pin_memory=pin_memory)
        if val_dataset is not None and len(val_dataset) > 0
        else None
    )

    if prompt_cache is None:
        species_map_raw = prompts_cfg.get("species_map", None)
        species_map = (
            OmegaConf.to_container(species_map_raw, resolve=True)
            if isinstance(species_map_raw, DictConfig)
            else species_map_raw
        )
        prompt_cache = build_or_load_prompt_cache(
            cache_path=prompts_cfg.get("cache", "data/latents/tangoflux_prompts_flan_t5.pt"),
            text_encoder_name=str(prompts_cfg.get("text_encoder_name", "google/flan-t5-large")),
            template=str(prompts_cfg.get("template", DEFAULT_PROMPT_TEMPLATE)),
            max_text_seq_len=int(prompts_cfg.get("max_text_seq_len", 64)),
            species_map=species_map,  # type: ignore[arg-type]
            device=dev,
        )
    prompt_cache.to(dev, dtype=torch.float32)

    if backbone is None:
        local_dir = model_cfg.get("local_dir", None)
        backbone = load_pretrained_tangoflux(
            repo_id=str(model_cfg.get("repo_id", "declare-lab/TangoFlux")),
            device=dev,
            dtype=torch.float32,
            local_dir=local_dir,
            strict=True,
        )
    else:
        backbone = backbone.to(dev)

    target_modules_raw = model_cfg.get("lora_target_modules", list(DEFAULT_LORA_TARGET_MODULES))
    target_modules = [str(m) for m in target_modules_raw]
    full_finetune = bool(model_cfg.get("full_finetune", False))
    freeze_text_stream = bool(model_cfg.get("freeze_text_stream", True))
    model = TangoFluxLoRAModel( #initialize model
        backbone,
        lora_r=int(model_cfg.get("lora_r", 16)),
        lora_alpha=int(model_cfg.get("lora_alpha", 16)),
        lora_dropout=float(model_cfg.get("lora_dropout", 0.05)),
        lora_target_modules=target_modules,
        full_finetune=full_finetune,
        freeze_text_stream=freeze_text_stream,
        unfreeze_fc=bool(model_cfg.get("unfreeze_fc", True)),
        unfreeze_duration_embedder=bool(model_cfg.get("unfreeze_duration_embedder", False)),
        use_class_residuals=bool(model_cfg.get("use_class_residuals", False)),
        class_cond_dim=int(model_cfg.get("class_cond_dim", 128)),
        use_class_tokens=bool(model_cfg.get("use_class_tokens", False)),
        n_species=len(CLASSES),
        n_calls=len(CALL_TYPES),
        gradient_checkpointing=bool(model_cfg.get("gradient_checkpointing", True)),
    ).to(dev)

    ema_decay = float(train_cfg.get("ema_decay", 0.995))
    ema_offload_raw = train_cfg.get("ema_offload_cpu", None)
    ema_offload_cpu = full_finetune if ema_offload_raw is None else bool(ema_offload_raw)
    ema = TrainableEMA(model, decay=ema_decay, offload_to_cpu=ema_offload_cpu)

    ckpt_dtype = _resolve_ckpt_dtype(train_cfg.get("ckpt_dtype", None))
    save_opt_best_raw = train_cfg.get("save_optimizer_in_best", None)
    save_optimizer_in_best = (not full_finetune) if save_opt_best_raw is None else bool(save_opt_best_raw)

    counts = model.parameter_counts()
    n_val = len(val_dataset) if val_dataset is not None else 0
    mode_tag = "FullFT" if full_finetune else f"LoRA(r={model.lora_r})"
    core_detail = (
        f"transformer={counts['transformer']:,}"
        if full_finetune
        else f"lora={counts['lora']:,}"
    )
    print(
        f"TangoFlux [{mode_tag}] ready: total={counts['total']:,} | "
        f"trainable={counts['trainable']:,} ({100.0 * counts['trainable'] / max(1, counts['total']):.2f}%) "
        f"[{core_detail}, fc={counts['fc']:,}, class_adapter={counts['class_adapter']:,}] | "
        f"ema_cpu={ema_offload_cpu} | clips: train={len(dataset)}, val={n_val} | eff_batch={batch_size * grad_accum_steps}"
    )

    epochs = int(train_cfg.epochs)
    lr = float(train_cfg.lr)
    class_adapter_lr_mult = float(train_cfg.get("class_adapter_lr_mult", 5.0))
    weight_decay = float(train_cfg.get("weight_decay", 1e-2))
    betas = tuple(float(b) for b in train_cfg.get("betas", (0.9, 0.999)))
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.05))
    eta_min = float(train_cfg.get("eta_min", 1e-6))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    cfg_drop = float(train_cfg.get("cfg_drop", 0.15))
    pad_loss_weight = float(train_cfg.get("pad_loss_weight", 0.15))
    t_sampling = str(train_cfg.get("t_sampling", "logit_normal"))
    save_every = int(train_cfg.get("save_every", 10))
    val_every = int(train_cfg.get("val_every", 1))
    val_seed = int(train_cfg.get("val_seed", 42))

    base_trainable: list[nn.Parameter] = []
    class_trainable: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("class_adapter."):
            class_trainable.append(p)
        else:
            base_trainable.append(p)
    trainable_params = base_trainable + class_trainable

    param_groups: list[dict[str, Any]] = []
    if base_trainable:
        param_groups.append({"params": base_trainable, "lr": lr})
    if class_trainable:
        param_groups.append({"params": class_trainable, "lr": lr * class_adapter_lr_mult})
    optimizer = torch.optim.AdamW(
        param_groups, lr=lr, weight_decay=weight_decay, betas=betas
    )
    steps_per_epoch = max(1, math.ceil(len(loader) / grad_accum_steps))
    total_optim_steps = epochs * steps_per_epoch
    warmup_steps = int(round(total_optim_steps * warmup_ratio))
    scheduler = _build_warmup_cosine_scheduler(
        optimizer,
        total_steps=total_optim_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=eta_min / max(lr, 1e-12),
    )

    ckpt_path = Path(train_cfg.ckpt)
    last_ckpt_path = ckpt_path.with_name(f"{ckpt_path.stem}_last{ckpt_path.suffix}")
    ckpt_dir_raw = train_cfg.get("ckpt_dir", None)
    snapshot_dir = Path(ckpt_dir_raw) if ckpt_dir_raw else (ckpt_path.parent / "checkpoints")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    if save_every > 0:
        snapshot_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    start_epoch = 1

    resume_raw = train_cfg.get("resume", None)
    if resume_raw:
        resume_path = Path(resume_raw)
        resume_ckpt = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_trainable_state_dict(resume_ckpt["trainable"], strict=True)
        if "ema" in resume_ckpt:
            ema.load_state_dict(resume_ckpt["ema"])
        if "optimizer" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
        if "scheduler" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler"])
        best_loss = float(
            resume_ckpt.get(
                "best_loss",
                resume_ckpt.get("val_loss", resume_ckpt.get("loss", float("inf"))),
            )
        )
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        print(
            f"Resumed from {resume_path} (epoch {start_epoch - 1} -> {epochs}, "
            f"best_loss={best_loss:.5f})"
        )

    preview_solver = str(wandb_cfg.get("preview_solver", "euler"))
    preview_cfg_scale = float(wandb_cfg.get("preview_cfg_scale", 3.5))
    d_lat = int(dataset.latents.shape[-1])
    zero_mean = torch.zeros(d_lat, dtype=torch.float32)
    unit_std = torch.ones(d_lat, dtype=torch.float32)

    run_meta = {
        **model.adapter_config(),
        "repo_id": str(model_cfg.get("repo_id", "declare-lab/TangoFlux")),
        "codec": dataset.codec_name,
        "codec_sr": dataset.codec_sr,
        "codec_stride": dataset.codec_stride,
        "max_frames": dataset.max_frames,
        "pad_to_max_seq_len": pad_to_max_seq_len,
        "prompt_template": prompt_cache.template,
        "text_encoder_name": prompt_cache.text_encoder_name,
        "n_params_total": counts["total"],
        "n_params_trainable": counts["trainable"],
        "n_train_clips": len(dataset),
        "n_val_clips": n_val,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": batch_size * grad_accum_steps,
        "mixed_precision": amp_mode,
        "lr": lr,
        "class_adapter_lr_mult": class_adapter_lr_mult,
        "cfg_drop": cfg_drop,
        "pad_loss_weight": pad_loss_weight,
        "ema_decay": ema_decay,
        "t_sampling": t_sampling,
        "sampler_alpha": sampler_alpha,
        "sampler_min_count": sampler_min_count,
    }
    default_run_name = (
        f"tangoflux-fullft-res{int(model.use_class_residuals)}"
        if full_finetune
        else f"tangoflux-lora-r{model.lora_r}-res{int(model.use_class_residuals)}"
    )

    with WandbMonitor(wandb_cfg, run_config=run_meta, default_run_name=default_run_name) as monitor:
        if monitor.previews_enabled and preview_codec is None:
            preview_codec = load_codec(dataset.codec_name, device=dev, **dataset.codec_kwargs)

        for epoch in range(start_epoch, epochs + 1):
            t0 = time.time()
            model.train()
            running_loss = 0.0
            running_gnorm = 0.0
            n_batches = 0
            n_optim_steps = 0

            optimizer.zero_grad(set_to_none=True)
            total_loader_batches = len(loader)
            for step_idx, (x0, sp, ct, mask, durations) in enumerate(loader, start=1):
                x0 = x0.to(dev, non_blocking=True)
                sp = sp.to(dev, non_blocking=True)
                ct = ct.to(dev, non_blocking=True)
                mask = mask.to(dev, non_blocking=True)
                durations = durations.to(dev, non_blocking=True)

                with autocast_ctx():
                    loss = tangoflux_flow_loss(
                        model,
                        x0,
                        sp,
                        ct,
                        mask,
                        durations,
                        prompt_cache,
                        cfg_drop=cfg_drop,
                        pad_loss_weight=pad_loss_weight,
                        t_sampling=t_sampling,
                        pad_to_max_seq_len=pad_to_max_seq_len,
                    )

                is_accum_boundary = (step_idx % grad_accum_steps == 0) or (
                    step_idx == total_loader_batches
                )
                # Normalize by actual microbatches in this accumulation window.
                rem = total_loader_batches % grad_accum_steps
                in_tail = rem != 0 and step_idx > (total_loader_batches - rem)
                denom = rem if in_tail else grad_accum_steps
                scaled_loss = loss / float(denom)

                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                running_loss += float(loss.item())
                n_batches += 1

                if is_accum_boundary:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    gnorm = nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    ema.update(model)

                    running_gnorm += float(gnorm)
                    n_optim_steps += 1

            avg_loss = running_loss / max(1, n_batches)
            avg_gnorm = running_gnorm / max(1, n_optim_steps)

            val_loss = None
            if val_loader is not None and (
                epoch == 1 or epoch == epochs or epoch % max(1, val_every) == 0
            ):
                with ema.apply_to(model):
                    val_loss = evaluate_loss(
                        model,
                        val_loader,
                        prompt_cache,
                        dev,
                        eval_seed=val_seed,
                        t_sampling=t_sampling,
                        pad_loss_weight=pad_loss_weight,
                        pad_to_max_seq_len=pad_to_max_seq_len,
                        autocast_ctx=autocast_ctx,
                    )

            cond_diag: Optional[dict[str, float]] = None
            diag_every = max(1, save_every) if save_every > 0 else 10
            if epoch == 1 or epoch == epochs or epoch % diag_every == 0:
                diag_seq_len = pad_to_max_seq_len if pad_to_max_seq_len is not None else dataset.max_frames
                with ema.apply_to(model):
                    cond_diag = measure_conditioning_sensitivity(
                        model,
                        prompt_cache,
                        seq_len=diag_seq_len,
                        d_lat=d_lat,
                        device=dev,
                        seed=val_seed,
                        autocast_ctx=autocast_ctx,
                    )

            epoch_sec = time.time() - t0
            cur_lr = scheduler.get_last_lr()[0]
            tracked_loss = val_loss if val_loss is not None else avg_loss
            improved = tracked_loss < best_loss

            if epoch == 1 or epoch % 5 == 0 or improved or cond_diag is not None:
                val_str = f" | val_loss={val_loss:.5f}" if val_loss is not None else ""
                cond_str = (
                    f" | cond_sep={cond_diag['cond_sep_rel']:.3f} cfg_rel={cond_diag['cond_cfg_rel']:.3f}"
                    if cond_diag is not None
                    else ""
                )
                print(
                    f"Epoch {epoch:04d}/{epochs} | loss={avg_loss:.5f}{val_str}{cond_str} | "
                    f"gnorm={avg_gnorm:.3f} | lr={cur_lr:.2e} | {epoch_sec:.1f}s"
                )

            save_snapshot = save_every > 0 and (epoch % save_every == 0)
            save_last = save_snapshot or epoch == epochs
            if improved or save_last:
                if improved:
                    best_loss = tracked_loss
                extra_meta: dict[str, Any] = {
                    "repo_id": str(model_cfg.get("repo_id", "declare-lab/TangoFlux")),
                    "codec": dataset.codec_name,
                    "codec_sr": dataset.codec_sr,
                    "codec_stride": dataset.codec_stride,
                    "codec_kwargs": dataset.codec_kwargs,
                    "max_frames": dataset.max_frames,
                    "pad_to_max_seq_len": pad_to_max_seq_len,
                    "prompt_cache_path": str(
                        prompts_cfg.get("cache", "data/latents/tangoflux_prompts_flan_t5.pt")
                    ),
                    "prompt_template": prompt_cache.template,
                    "text_encoder_name": prompt_cache.text_encoder_name,
                    "max_text_seq_len": prompt_cache.max_text_seq_len,
                    "species_map": prompt_cache.species_map,
                    "epoch": epoch,
                    "loss": avg_loss,
                    "best_loss": best_loss,
                }
                if val_loss is not None:
                    extra_meta["val_loss"] = val_loss

                if improved:
                    save_adapter_checkpoint(
                        ckpt_path,
                        model,
                        ema=ema,
                        optimizer=optimizer if save_optimizer_in_best else None,
                        scheduler=scheduler if save_optimizer_in_best else None,
                        extra_meta=extra_meta,
                        ckpt_dtype=ckpt_dtype,
                    )
                if save_snapshot:
                    ep_ckpt_path = snapshot_dir / f"{ckpt_path.stem}_ep{epoch:04d}{ckpt_path.suffix}"
                    save_adapter_checkpoint(
                        ep_ckpt_path,
                        model,
                        ema=ema,
                        optimizer=optimizer if save_optimizer_in_best else None,
                        scheduler=scheduler if save_optimizer_in_best else None,
                        extra_meta=extra_meta,
                        ckpt_dtype=ckpt_dtype,
                    )
                if save_last:
                    save_adapter_checkpoint(
                        last_ckpt_path,
                        model,
                        ema=ema,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        extra_meta=extra_meta,
                        ckpt_dtype=ckpt_dtype,
                    )

            metrics = {
                "train/loss": avg_loss,
                "train/grad_norm": avg_gnorm,
                "train/lr": cur_lr,
                "train/epoch_sec": epoch_sec,
            }
            if val_loss is not None:
                metrics["val/loss"] = val_loss
                metrics["val/best_loss"] = best_loss
            else:
                metrics["train/best_loss"] = best_loss
            if cond_diag is not None:
                metrics["val/cond_sep_rel"] = cond_diag["cond_sep_rel"]
                metrics["val/cond_cfg_rel"] = cond_diag["cond_cfg_rel"]
            monitor.log_metrics(metrics, step=epoch)

            if preview_codec is not None and monitor.should_sample(epoch):
                with ema.apply_to(model):
                    def _sample_preview(sp_t: torch.Tensor, ct_t: torch.Tensor) -> torch.Tensor:
                        sp_i = int(sp_t.item())
                        ct_i = int(ct_t.item())
                        dur_s = dataset.median_duration_for_pair(sp_i, ct_i)
                        n_frames = (
                            pad_to_max_seq_len
                            if pad_to_max_seq_len is not None
                            else dataset.median_frames_for_pair(sp_i, ct_i)
                        )
                        z = sample_tangoflux_ode(
                            model,
                            shape=(1, n_frames, d_lat),
                            duration=dur_s,
                            species=sp_t,
                            calltype=ct_t,
                            prompt_cache=prompt_cache,
                            steps=monitor.preview_steps,
                            solver=preview_solver,
                            cfg_scale=preview_cfg_scale,
                            cfg_species=(
                                monitor.preview_cfg_species if model.use_class_residuals else None
                            ),
                            cfg_call=(
                                monitor.preview_cfg_call if model.use_class_residuals else None
                            ),
                            seed=monitor.preview_seed,
                            device=dev,
                        )
                        valid_f = max(
                            1,
                            min(
                                z.shape[1],
                                math.ceil(dur_s * dataset.codec_sr / dataset.codec_stride),
                            ),
                        )
                        return z[:, :valid_f, :]

                    saved_previews = monitor.log_audio_previews(
                        sample_latent_fn=_sample_preview,
                        decode_fn=lambda z: decode_latent(preview_codec, z, mono=True),
                        mean=zero_mean,
                        std=unit_std,
                        device=dev,
                        step=epoch,
                    )
                    if saved_previews:
                        print(
                            f"  Saved {len(saved_previews)} preview clips -> {saved_previews[0].parent}"
                        )

    print(
        f"Training done. Best loss={best_loss:.5f}. "
        f"Best: {ckpt_path} | Last: {last_ckpt_path} | Snapshots: {snapshot_dir}"
    )
    return ckpt_path


_CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "configs" / "tangoflux")


@hydra.main(version_base=None, config_path=_CONFIG_DIR, config_name="tangoflux_base")
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint for TangoFlux LoRA fine-tuning."""
    train(cfg)


if __name__ == "__main__":
    main()
