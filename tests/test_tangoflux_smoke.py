"""Offline smoke tests for `src/tangoflux/` (no Hugging Face weight downloads required)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from dataset.split import SPLIT_TO_ID
from tangoflux import (
    PromptEmbeddingCache,
    TangoFluxBackbone,
    TangoFluxConfig,
    TangoFluxLoRAModel,
    TrainableEMA,
    load_adapter_checkpoint,
    make_primate_prompt,
    measure_conditioning_sensitivity,
    sample_tangoflux_ode,
    save_adapter_checkpoint,
    tangoflux_flow_loss,
    train,
)


def _tiny_config() -> TangoFluxConfig:
    return TangoFluxConfig(
        num_layers=1,
        num_single_layers=1,
        in_channels=8,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=32,
        text_embedding_dim=32,
        audio_seq_len=16,
        max_duration=10.0,
        max_text_seq_len=8,
        text_encoder_name="synthetic",
    )


def _tiny_backbone(seed: int = 0) -> TangoFluxBackbone:
    torch.manual_seed(seed)
    return TangoFluxBackbone(_tiny_config())


def _tiny_prompts() -> PromptEmbeddingCache:
    return PromptEmbeddingCache.make_synthetic(
        n_species=6,
        n_calls=5,
        max_text_seq_len=8,
        embedding_dim=32,
        seed=0,
    )


def test_prompt_templates_and_cache_roundtrip(tmp_path: Path):
    assert make_primate_prompt("Diana", "Alarm") == "Diana monkey alarm call, primate vocalization"
    assert (
        make_primate_prompt("Diana", "Watch Call")
        == "Diana monkey watch call, primate vocalization"
    )
    assert make_primate_prompt("none", "none") == ""
    assert make_primate_prompt("Badius", "none") == "western red colobus monkey vocalization, primate call"

    cache = _tiny_prompts()
    cache_file = tmp_path / "prompts.pt"
    cache.save(cache_file)
    reloaded = PromptEmbeddingCache.load(cache_file)

    sp = torch.tensor([0, 3, 5])
    ct = torch.tensor([0, 2, 4])
    drop = torch.tensor([False, True, False])
    h, m = reloaded.lookup(sp, ct, drop_mask=drop)
    assert h.shape == (3, 8, 32)
    assert m.shape == (3, 8) and m.dtype == torch.bool

    null_h, null_m = reloaded.lookup_unconditional(1)
    assert torch.allclose(h[1], null_h[0])
    assert torch.equal(m[1], null_m[0])


def test_option_a_and_option_b_step0_equivalence():
    base_a = _tiny_backbone(seed=123)
    base_b = copy.deepcopy(base_a)
    prompts = _tiny_prompts()

    # With lora_r=0 (pure base weights), Option B's zero-initialized pooled projections
    # must match Option A identically at step 0.
    model_a = TangoFluxLoRAModel(base_a, lora_r=0, use_class_residuals=False).eval()
    model_b = TangoFluxLoRAModel(base_b, lora_r=0, use_class_residuals=True).eval()

    torch.manual_seed(7)
    x_t = torch.randn(2, 10, 8)
    t = torch.tensor([0.2, 0.8])
    sp = torch.tensor([1, 4])
    ct = torch.tensor([0, 3])
    dur = torch.tensor([1.5, 4.2])
    h, m = prompts.lookup(sp, ct)

    with torch.no_grad():
        out_a = model_a(x_t, t, h, m, dur)
        out_b = model_b(x_t, t, h, m, dur, species=sp, calltype=ct)

    assert out_a.shape == (2, 10, 8)
    assert torch.allclose(out_a, out_b, atol=1e-6)

    # Also verify optional class-token mode runs cleanly with LoRA attached.
    model_b_tok = TangoFluxLoRAModel(
        _tiny_backbone(seed=123),
        lora_r=4,
        lora_alpha=4,
        use_class_residuals=True,
        use_class_tokens=True,
    ).eval()
    counts = model_b_tok.parameter_counts()
    assert counts["lora"] > 0 and counts["fc"] > 0 and counts["class_adapter"] > 0
    assert counts["trainable"] < counts["total"]
    with torch.no_grad():
        out_tok = model_b_tok(x_t, t, h, m, dur, species=sp, calltype=ct)
    assert out_tok.shape == (2, 10, 8) and torch.all(torch.isfinite(out_tok))


@pytest.mark.parametrize("t_sampling", ["logit_normal", "mixed", "uniform"])
@pytest.mark.parametrize("use_class_residuals", [False, True])
@pytest.mark.parametrize("pad_loss_weight", [0.0, 0.05])
def test_flow_loss_modes_and_frozen_base(
    t_sampling: str,
    use_class_residuals: bool,
    pad_loss_weight: float,
):
    model = TangoFluxLoRAModel(
        _tiny_backbone(seed=1),
        lora_r=4,
        lora_alpha=4,
        unfreeze_fc=True,
        use_class_residuals=use_class_residuals,
    ).train()
    prompts = _tiny_prompts()

    x0 = torch.randn(3, 10, 8)
    sp = torch.tensor([0, 2, 5])
    ct = torch.tensor([1, 3, 0])
    mask = torch.ones(3, 10, dtype=torch.bool)
    mask[:, -3:] = False
    durations = torch.tensor([1.2, 2.5, 0.8])

    gen = torch.Generator().manual_seed(42)
    loss = tangoflux_flow_loss(
        model,
        x0,
        sp,
        ct,
        mask,
        durations,
        prompts,
        cfg_drop=0.2,
        pad_loss_weight=pad_loss_weight,
        t_sampling=t_sampling,
        pad_to_max_seq_len=14,
        generator=gen,
    )
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()

    # LoRA & unfrozen heads receive gradients; frozen base weights remain untouched.
    lora_grads = [
        p.grad for name, p in model.named_parameters() if "lora_" in name and p.requires_grad
    ]
    assert lora_grads and any(g is not None and g.abs().sum() > 0 for g in lora_grads)
    frozen_with_grad = [
        name for name, p in model.named_parameters() if not p.requires_grad and p.grad is not None
    ]
    assert frozen_with_grad == []


@pytest.mark.parametrize("unfreeze_fc", [True, False])
def test_gradient_checkpointing_with_lora(unfreeze_fc: bool):
    model = TangoFluxLoRAModel(
        _tiny_backbone(seed=2),
        lora_r=4,
        lora_alpha=4,
        unfreeze_fc=unfreeze_fc,
        gradient_checkpointing=True,
    ).train()
    prompts = _tiny_prompts()

    x0 = torch.randn(2, 8, 8)
    sp = torch.tensor([0, 1])
    ct = torch.tensor([0, 2])
    mask = torch.ones(2, 8, dtype=torch.bool)
    dur = torch.tensor([1.0, 2.0])

    loss = tangoflux_flow_loss(model, x0, sp, ct, mask, dur, prompts, cfg_drop=0.0)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for name, p in model.named_parameters()
        if "lora_" in name
    )


def test_trainable_ema_and_adapter_checkpoint_roundtrip(tmp_path: Path):
    base = _tiny_backbone(seed=5)
    base_copy = copy.deepcopy(base)
    model = TangoFluxLoRAModel(
        base,
        lora_r=4,
        lora_alpha=8,
        unfreeze_fc=True,
        use_class_residuals=True,
    ).train()
    prompts = _tiny_prompts()
    ema = TrainableEMA(model, decay=0.5)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-2)

    x0 = torch.randn(2, 8, 8)
    sp = torch.tensor([0, 3])
    ct = torch.tensor([1, 2])
    mask = torch.ones(2, 8, dtype=torch.bool)
    dur = torch.tensor([1.5, 2.0])

    for _ in range(2):
        opt.zero_grad()
        loss = tangoflux_flow_loss(model, x0, sp, ct, mask, dur, prompts, cfg_drop=0.0)
        loss.backward()
        opt.step()
        ema.update(model)

    ckpt_path = tmp_path / "adapter.pt"
    save_adapter_checkpoint(ckpt_path, model, ema=ema, extra_meta={"epoch": 2})

    # Verify EMA swap context restores live weights afterwards.
    h, m = prompts.lookup(sp, ct)
    t = torch.tensor([0.5, 0.5])
    model.eval()
    with torch.no_grad():
        out_live_before = model(x0, t, h, m, dur, species=sp, calltype=ct)
        with ema.apply_to(model):
            out_ema = model(x0, t, h, m, dur, species=sp, calltype=ct)
        out_live_after = model(x0, t, h, m, dur, species=sp, calltype=ct)
    assert torch.allclose(out_live_before, out_live_after, atol=1e-6)
    assert not torch.allclose(out_live_before, out_ema)

    # Reload into a clean copy of the base backbone and verify bit-for-bit EMA match.
    reloaded_model, meta = load_adapter_checkpoint(base_copy, ckpt_path, use_ema=True)
    reloaded_model.eval()
    assert meta["epoch"] == 2
    with torch.no_grad():
        out_reloaded = reloaded_model(x0, t, h, m, dur, species=sp, calltype=ct)
    assert torch.allclose(out_ema, out_reloaded, atol=1e-6)


@pytest.mark.parametrize("solver", ["euler", "midpoint"])
@pytest.mark.parametrize("use_class_residuals", [False, True])
def test_ode_sampling_solvers_cfg_and_sdedit(solver: str, use_class_residuals: bool):
    model = TangoFluxLoRAModel(
        _tiny_backbone(seed=9),
        lora_r=4,
        lora_alpha=4,
        use_class_residuals=use_class_residuals,
    ).eval()
    prompts = _tiny_prompts()
    shape = (2, 10, 8)
    sp = torch.tensor([0, 3])
    ct = torch.tensor([1, 4])

    # Standard 2-pass CFG
    z = sample_tangoflux_ode(
        model,
        shape=shape,
        duration=2.0,
        species=sp,
        calltype=ct,
        prompt_cache=prompts,
        steps=3,
        solver=solver,
        cfg_scale=3.5,
        seed=7,
        device="cpu",
    )
    assert z.shape == shape and torch.all(torch.isfinite(z))

    # Decomposed 3-pass CFG (cfg_species != cfg_call)
    z_dec = sample_tangoflux_ode(
        model,
        shape=shape,
        duration=2.0,
        species=sp,
        calltype=ct,
        prompt_cache=prompts,
        steps=3,
        solver=solver,
        cfg_species=3.0,
        cfg_call=1.5,
        seed=7,
        device="cpu",
    )
    assert z_dec.shape == shape and torch.all(torch.isfinite(z_dec))

    # Explicit free-text embeddings + SDEdit
    cond_h, cond_m = prompts.lookup(sp[:1], ct[:1])
    uncond_h, uncond_m = prompts.lookup_unconditional(1)
    x_src = torch.randn(shape)
    z_edit = sample_tangoflux_ode(
        model,
        shape=shape,
        duration=2.0,
        encoder_hidden_states=cond_h,
        boolean_encoder_mask=cond_m,
        uncond_hidden_states=uncond_h,
        uncond_mask=uncond_m,
        steps=3,
        solver=solver,
        cfg_scale=2.5,
        x_source=x_src,
        strength=0.5,
        seed=7,
        device="cpu",
    )
    assert z_edit.shape == shape and torch.all(torch.isfinite(z_edit))


def test_end_to_end_trainer_and_resume_smoke(tmp_path: Path):
    # Create synthetic raw latent cache matching encode.py schema
    n_clips, max_frames, d_lat = 16, 10, 8
    gen = torch.Generator().manual_seed(0)
    latents = torch.randn(n_clips, max_frames, d_lat, generator=gen)
    masks = torch.ones(n_clips, max_frames, dtype=torch.bool)
    masks[:, -2:] = False
    species = torch.tensor([i % 6 for i in range(n_clips)], dtype=torch.long)
    calltypes = torch.tensor([i % 5 for i in range(n_clips)], dtype=torch.long)
    splits = torch.tensor(
        [SPLIT_TO_ID["train"]] * 12 + [SPLIT_TO_ID["val"]] * 4, dtype=torch.long
    )
    orig_samples = torch.full((n_clips,), 44100, dtype=torch.long)

    cache_path = tmp_path / "latents_tiny.pt"
    torch.save(
        {
            "codec": "oobleck",
            "codec_sr": 44100,
            "codec_stride": 2048,
            "codec_kwargs": {},
            "max_frames": max_frames,
            "orig_num_samples": orig_samples,
            "mean": latents.mean(dim=(0, 1)),
            "std": latents.std(dim=(0, 1)).clamp(min=1e-5),
            "latents": latents,
            "masks": masks,
            "species": species,
            "calltypes": calltypes,
            "splits": splits,
        },
        cache_path,
    )

    ckpt_path = tmp_path / "out" / "tangoflux_lora.pt"
    cfg = OmegaConf.create(
        {
            "device": "cpu",
            "data": {"cache": str(cache_path), "min_pair_count": 0, "pad_to_max_seq_len": None},
            "prompts": {"cache": str(tmp_path / "prompts.pt")},
            "model": {
                "repo_id": "synthetic",
                "lora_r": 4,
                "lora_alpha": 4,
                "lora_dropout": 0.0,
                "unfreeze_fc": True,
                "unfreeze_duration_embedder": False,
                "use_class_residuals": True,
                "class_cond_dim": 16,
                "use_class_tokens": False,
                "gradient_checkpointing": False,
            },
            "train": {
                "cache": str(cache_path),
                "ckpt": str(ckpt_path),
                "ckpt_dir": str(tmp_path / "out" / "checkpoints"),
                "resume": None,
                "epochs": 2,
                "batch_size": 4,
                "grad_accum_steps": 2,
                "mixed_precision": "no",
                "lr": 1e-3,
                "weight_decay": 1e-2,
                "warmup_ratio": 0.2,
                "eta_min": 1e-5,
                "grad_clip": 1.0,
                "cfg_drop": 0.15,
                "pad_loss_weight": 0.0,
                "t_sampling": "logit_normal",
                "ema_decay": 0.9,
                "sampler_alpha": 0.5,
                "sampler_min_count": 2,
                "num_workers": 0,
                "save_every": 1,
                "val_every": 1,
                "val_seed": 42,
            },
            "wandb": {"enabled": False, "sample_every": 0, "preview_dir": None},
        }
    )

    prompts = _tiny_prompts()
    out_ckpt = train(cfg, backbone=_tiny_backbone(seed=11), prompt_cache=prompts)
    assert out_ckpt == ckpt_path and ckpt_path.exists()
    assert (tmp_path / "out" / "tangoflux_lora_last.pt").exists()
    assert (tmp_path / "out" / "checkpoints" / "tangoflux_lora_ep0002.pt").exists()

    # Resume for 1 additional epoch
    cfg.train.resume = str(tmp_path / "out" / "tangoflux_lora_last.pt")
    cfg.train.epochs = 3
    train(cfg, backbone=_tiny_backbone(seed=11), prompt_cache=prompts)
    resumed_payload = torch.load(tmp_path / "out" / "tangoflux_lora_last.pt", map_location="cpu", weights_only=True)
    assert resumed_payload["epoch"] == 3


def test_default_hydra_config_loads_and_resolves():
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "tangoflux" / "tangoflux_base.yaml"
    cfg = OmegaConf.load(cfg_path)
    assert cfg.data.codec == "oobleck"
    assert cfg.train.cache == cfg.data.cache
    assert cfg.generation.ckpt == cfg.train.ckpt
    assert cfg.model.use_class_residuals is True
    assert cfg.model.use_class_tokens is True
    assert str(cfg.train.mixed_precision).lower() in {"no", "none", "fp32", "bf16", "fp16", "auto"}
    assert int(cfg.train.batch_size) >= 1 and int(cfg.train.grad_accum_steps) >= 1
    assert float(cfg.train.pad_loss_weight) > 0.0
    assert float(cfg.train.class_adapter_lr_mult) >= 1.0
    assert all(not m.startswith("add_") and m != "to_add_out" for m in cfg.model.lora_target_modules)

    text_only_cfg = OmegaConf.load(cfg_path.with_name("tangoflux_lora_text_only.yaml"))
    assert text_only_cfg.model.use_class_residuals is False
    assert text_only_cfg.model.use_class_tokens is False

    lora_large_cfg = OmegaConf.load(cfg_path.with_name("tangoflux_lora_large.yaml"))
    assert int(lora_large_cfg.model.lora_r) == 64
    assert int(lora_large_cfg.model.lora_alpha) == 64
    assert float(lora_large_cfg.train.lr) == pytest.approx(5e-5)
    assert all(
        not m.startswith("add_") and "ff_context" not in m and "norm1_context" not in m
        for m in lora_large_cfg.model.lora_target_modules
    )


def test_expanded_lora_targets_attach_cleanly_without_text_stream_leak():
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "tangoflux" / "tangoflux_lora_large.yaml"
    large_cfg = OmegaConf.load(cfg_path)
    targets = tuple(str(m) for m in large_cfg.model.lora_target_modules)

    model = TangoFluxLoRAModel(
        _tiny_backbone(seed=17),
        lora_r=8,
        lora_alpha=8,
        lora_target_modules=targets,
        use_class_residuals=True,
        use_class_tokens=True,
    )
    matched = [n for n, m in model.named_modules() if hasattr(m, "lora_A")]
    assert len(matched) > 0
    assert all(
        "ff_context" not in n and "add_" not in n and "norm1_context" not in n
        for n in matched
    )
    prompts = _tiny_prompts()
    x0 = torch.randn(2, 12, 8)
    mask = torch.ones(2, 12, dtype=torch.bool)
    sp = torch.tensor([0, 1])
    ct = torch.tensor([0, 1])
    dur = torch.tensor([2.0, 3.0])
    loss = tangoflux_flow_loss(model, x0, sp, ct, mask, dur, prompts, cfg_drop=0.0)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters() if p.requires_grad)


def test_per_clip_flow_loss_weights_short_and_long_clips_equally():
    """Short clips must receive equal loss weight to long clips regardless of valid frame count."""
    prompts = _tiny_prompts()

    class _ConstModel(torch.nn.Module):
        use_class_residuals = False
        n_species = 6
        n_calls = 5

        def forward(self, hidden_states, **kwargs):
            return torch.zeros_like(hidden_states)

    model = _ConstModel()
    # Clip 0: 2 valid frames with large target; Clip 1: 10 valid frames with zero target.
    # Make x0 = -eps -> wait: with generator, directly check that clip 0 and clip 1 contribute 50/50.
    x0 = torch.zeros(2, 10, 8)
    x0[0, :2] = 10.0  # high error on short clip's valid frames
    mask = torch.zeros(2, 10, dtype=torch.bool)
    mask[0, :2] = True
    mask[1, :10] = True
    sp = torch.tensor([0, 1])
    ct = torch.tensor([0, 1])
    dur = torch.tensor([0.5, 5.0])

    # Run loss on batch [clip0, clip1] vs mean of single-clip losses (using identical noise via eps=0 trick:
    # check exact formula via pad_loss_weight=0.0 and pad_loss_weight=0.15 on finite outputs)
    loss_0 = tangoflux_flow_loss(
        model, x0, sp, ct, mask, dur, prompts, cfg_drop=0.0, pad_loss_weight=0.0, generator=torch.Generator().manual_seed(0)
    )
    loss_15 = tangoflux_flow_loss(
        model, x0, sp, ct, mask, dur, prompts, cfg_drop=0.0, pad_loss_weight=0.15, generator=torch.Generator().manual_seed(0)
    )
    # With length-weighted global sum, clip 0 (2 frames) would contribute only 2/12 of ~100 (~17);
    # with per-clip normalization, clip 0 contributes 50% of ~100 (~50).
    assert float(loss_0) > 40.0
    assert torch.isfinite(loss_15) and float(loss_15) > 35.0


@pytest.mark.parametrize("use_class_residuals,use_class_tokens", [(False, False), (True, True)])
def test_measure_conditioning_sensitivity(use_class_residuals: bool, use_class_tokens: bool):
    model = TangoFluxLoRAModel(
        _tiny_backbone(seed=13),
        lora_r=4,
        lora_alpha=4,
        use_class_residuals=use_class_residuals,
        use_class_tokens=use_class_tokens,
    ).eval()
    prompts = _tiny_prompts()
    diag = measure_conditioning_sensitivity(
        model, prompts, seq_len=12, d_lat=8, device="cpu", seed=42
    )
    assert set(diag.keys()) == {"cond_sep_rel", "cond_cfg_rel"}
    assert diag["cond_sep_rel"] >= 0.0 and diag["cond_cfg_rel"] >= 0.0


def test_full_finetune_config_and_roundtrip(tmp_path: Path):
    cfg_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "tangoflux"
        / "tangoflux_full_finetune.yaml"
    )
    fullft_cfg = OmegaConf.load(cfg_path)
    assert fullft_cfg.model.full_finetune is True
    assert fullft_cfg.model.freeze_text_stream is True
    assert int(fullft_cfg.model.lora_r) == 0
    assert fullft_cfg.train.ema_offload_cpu is True
    assert str(fullft_cfg.train.ckpt_dtype).lower() == "bf16"
    assert fullft_cfg.train.save_optimizer_in_best is False

    # Build audio-stream full-FT model with Option B class conditioning
    model = TangoFluxLoRAModel(
        _tiny_backbone(seed=21),
        full_finetune=True,
        freeze_text_stream=True,
        use_class_residuals=True,
        use_class_tokens=True,
    )
    assert model.has_lora is False
    assert model.lora_r == 0
    counts = model.parameter_counts()
    assert counts["lora"] == 0
    assert counts["transformer"] > 0
    assert counts["class_adapter"] > 0
    # Text-stream parameters must stay frozen; audio-stream parameters must be trainable
    text_markers = ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out", "ff_context", "norm1_context", "context_embedder")
    for name, p in model.backbone.transformer.named_parameters():
        if any(m in name for m in text_markers):
            assert not p.requires_grad, f"Text-stream param {name} should be frozen"
    assert any(p.requires_grad for n, p in model.backbone.transformer.named_parameters() if "to_q" in n or "proj_mlp" in n)

    # Forward + backward + CPU-offloaded EMA
    ema = TrainableEMA(model, decay=0.9, offload_to_cpu=True)
    prompts = _tiny_prompts()
    x0 = torch.randn(2, 12, 8)
    mask = torch.ones(2, 12, dtype=torch.bool)
    sp = torch.tensor([0, 1])
    ct = torch.tensor([0, 1])
    dur = torch.tensor([2.0, 3.0])
    loss = tangoflux_flow_loss(model, x0, sp, ct, mask, dur, prompts, cfg_drop=0.0)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in model.backbone.transformer.parameters()
        if p.requires_grad
    )

    # Mutate weights, update EMA, check apply_to swaps and restores cleanly
    with torch.no_grad():
        for p in model.trainable_parameters():
            p.add_(0.25)
    ema.update(model)
    live_snap = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    with ema.apply_to(model):
        swapped = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        assert any(not torch.allclose(swapped[n], live_snap[n]) for n in live_snap)
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert torch.allclose(p, live_snap[n])

    # Compact bf16 save + reload roundtrip
    ckpt_file = tmp_path / "fullft_bf16.pt"
    save_adapter_checkpoint(ckpt_file, model, ema=ema, ckpt_dtype=torch.bfloat16)
    reloaded, payload = load_adapter_checkpoint(_tiny_backbone(seed=99), ckpt_file, use_ema=True)
    assert payload["adapter_config"]["full_finetune"] is True
    assert payload["adapter_config"]["freeze_text_stream"] is True
    assert next(iter(payload["ema"].values())).dtype == torch.bfloat16
    assert reloaded.full_finetune is True and reloaded.has_lora is False
    for n, p in reloaded.named_parameters():
        if p.requires_grad:
            assert torch.allclose(p, ema.shadow[n].to(torch.bfloat16).float(), atol=1e-5)
