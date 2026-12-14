"""Smoke tests for `SmallAudioDiT`, `flow_matching_loss`, and `sample_ode`."""

import pytest
import torch

from dataset import (
    CachedLatentDataset,
    LengthBucketBatchSampler,
    make_balanced_loader,
    make_trim_pad_collate,
)
from dit import (
    REPAProjector,
    SmallAudioDiT,
    augment_latent_batch,
    flow_matching_loss,
    repa_alignment_loss,
    sample_ode,
)
from dit.trainer import _scheduled_repa_lambda


def _tiny_dit():
    return SmallAudioDiT(
        d_lat=8,
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_species=6,
        n_calls=5,
        dropout=0.1,
    )


def test_dit_forward_hard_soft_and_hidden_layer():
    torch.manual_seed(0)
    model = _tiny_dit().eval()
    B, T, D_lat = 2, 10, 8

    x_t = torch.randn(B, T, D_lat)
    t = torch.tensor([0.25, 0.75])
    sp = torch.tensor([0, 6])  # 6 = null species token
    ct = torch.tensor([1, 5])  # 5 = null calltype token
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[:, -2:] = False

    v_hard = model(x_t, t, sp, ct, pad_mask=mask)
    assert v_hard.shape == (B, T, D_lat)

    # Matching soft one-hot / all-zero null row must produce identical output
    sp_soft = torch.zeros(B, 6)
    sp_soft[0, 0] = 1.0
    ct_soft = torch.zeros(B, 5)
    ct_soft[0, 1] = 1.0
    v_soft = model(x_t, t, sp_soft, ct_soft, pad_mask=mask)
    assert torch.allclose(v_hard, v_soft, atol=1e-5)

    # Intermediate hidden layer hook
    v_pred, h0 = model(x_t, t, sp, ct, pad_mask=mask, return_hidden_layer=0)
    assert v_pred.shape == (B, T, D_lat)
    assert h0.shape == (B, T, 16)

    # Parameter count summary
    counts = model.parameter_counts()
    assert counts["total"] == sum(p.numel() for p in model.parameters())
    assert counts["trainable"] == counts["total"]
    assert counts["blocks"] > 0 and counts["in_proj"] > 0 and counts["out_proj"] > 0


@pytest.mark.parametrize("t_sampling", ["mixed", "uniform", "logit_normal"])
def test_flow_matching_loss_and_backward(t_sampling: str):
    model = _tiny_dit().train()
    x1 = torch.randn(3, 8, 8)
    sp = torch.tensor([0, 1, 2])
    ct = torch.tensor([0, 1, 0])
    mask = torch.ones(3, 8, dtype=torch.bool)
    mask[:, -2:] = False

    gen = torch.Generator().manual_seed(42)
    loss = flow_matching_loss(
        model, x1, sp, ct, mask, cfg_drop=0.15, generator=gen, t_sampling=t_sampling
    )
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("solver", ["midpoint", "heun", "euler"])
def test_sample_ode_solvers_cfg_and_sdedit(solver: str):
    model = _tiny_dit().eval()
    shape = (2, 8, 8)
    sp = torch.tensor([0, 1])
    ct = torch.tensor([0, 2])

    # From-scratch with decomposed CFG (cfg_species != cfg_call)
    z = sample_ode(
        model,
        shape=shape,
        species=sp,
        calltype=ct,
        steps=3,
        cfg_species=2.0,
        cfg_call=1.5,
        seed=7,
        device="cpu",
        solver=solver,
    )
    assert z.shape == shape and torch.all(torch.isfinite(z))

    # SDEdit-style editing
    x_src = torch.randn(shape)
    z_edit = sample_ode(
        model,
        shape=shape,
        species=sp,
        calltype=ct,
        steps=3,
        cfg_species=2.0,
        cfg_call=2.0,
        x_source=x_src,
        strength=0.6,
        seed=7,
        device="cpu",
        solver=solver,
    )
    assert z_edit.shape == shape and torch.all(torch.isfinite(z_edit))


def test_duration_conditioning_and_backward_compat():
    # Default model must NOT have dur_emb (preserves legacy checkpoint state_dict)
    legacy = _tiny_dit().eval()
    assert not legacy.use_duration_cond
    assert not hasattr(legacy, "dur_emb")

    # Duration-conditioned model requires duration and works with sample_ode
    torch.manual_seed(0)
    model = SmallAudioDiT(
        d_lat=8,
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_species=6,
        n_calls=5,
        dropout=0.1,
        use_duration_cond=True,
    ).train()
    assert model.use_duration_cond and hasattr(model, "dur_emb")

    x1 = torch.randn(3, 8, 8)
    sp = torch.tensor([0, 1, 2])
    ct = torch.tensor([0, 1, 0])
    mask = torch.ones(3, 8, dtype=torch.bool)
    dur = torch.tensor([1.2, 2.5, 4.0])

    with pytest.raises(ValueError, match="duration"):
        model(x1, torch.tensor([0.5, 0.5, 0.5]), sp, ct, pad_mask=mask)

    loss = flow_matching_loss(model, x1, sp, ct, mask, duration=dur, cfg_drop=0.15)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.dur_emb.mlp[2].weight.grad is not None

    model.eval()
    z = sample_ode(
        model,
        shape=(2, 8, 8),
        species=torch.tensor([0, 1]),
        calltype=torch.tensor([0, 2]),
        steps=2,
        cfg_species=2.0,
        cfg_call=1.5,
        seed=42,
        device="cpu",
        duration=2.5,
    )
    assert z.shape == (2, 8, 8) and torch.all(torch.isfinite(z))


@pytest.mark.parametrize("repa_mode", ["frame", "clip"])
def test_repa_loss_frame_and_clip_modes(repa_mode: str):
    torch.manual_seed(0)
    model = _tiny_dit().train()
    proj = REPAProjector(in_dim=16, out_dim=32)

    B, T, D_lat = 4, 10, 8
    x1 = torch.randn(B, T, D_lat)
    sp = torch.tensor([0, 1, 2, 3])
    ct = torch.tensor([0, 1, 0, 2])
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[:, -3:] = False
    target = torch.randn(B, T, 32) if repa_mode == "frame" else torch.randn(B, 32)

    total, comps = flow_matching_loss(
        model,
        x1,
        sp,
        ct,
        mask,
        cfg_drop=0.15,
        repa_target=target,
        repa_projector=proj,
        repa_layer=0,
        repa_lambda=0.5,
        repa_t_min=0.2,
        repa_t_weighting="linear",
        return_components=True,
    )
    assert torch.isfinite(total)
    assert set(comps.keys()) == {"fm", "repa"}
    total.backward()
    assert any(p.grad is not None for p in model.parameters())
    assert any(p.grad is not None for p in proj.parameters())

    # Edge case: all timesteps below t_min -> finite zero REPA loss without NaN
    h = torch.randn(B, T, 16, requires_grad=True)
    zero_repa = repa_alignment_loss(
        h, target, mask, proj, t=torch.full((B,), 0.05), t_min=0.5, t_weighting="linear"
    )
    assert torch.isfinite(zero_repa) and zero_repa.item() == 0.0


def test_length_bucketed_loader_and_repa_dataset(tmp_path):
    N, T_max, D_lat, D_repa = 24, 32, 8, 12
    lengths = torch.tensor([4 + (i % 6) * 4 for i in range(N)])  # 4..24 frames
    masks = torch.arange(T_max)[None, :] < lengths[:, None]
    clip_ids = [f"clip_{i:03d}" for i in range(N)]

    lat_path = tmp_path / "latents.pt"
    torch.save(
        {
            "codec": "oobleck",
            "codec_sr": 44100,
            "codec_stride": 2048,
            "max_frames": T_max,
            "clip_ids": clip_ids,
            "latents": torch.randn(N, T_max, D_lat),
            "masks": masks,
            "species": torch.tensor([i % 3 for i in range(N)], dtype=torch.long),
            "calltypes": torch.tensor([i % 2 for i in range(N)], dtype=torch.long),
            "splits": torch.zeros(N, dtype=torch.long),  # all train
            "mean": torch.zeros(D_lat),
            "std": torch.ones(D_lat),
        },
        lat_path,
    )

    repa_path = tmp_path / "repa_frame.pt"
    torch.save(
        {
            "encoder": "test_enc",
            "mode": "frame",
            "embed_dim": D_repa,
            "clip_ids": clip_ids,
            "embeddings": torch.randn(N, T_max, D_repa).half(),
        },
        repa_path,
    )

    # Legacy mode (no duration, no repa, no bucketing) -> 4-tuple, full T_max
    ds_legacy = CachedLatentDataset(lat_path, split="train")
    loader_legacy = make_balanced_loader(ds_legacy, batch_size=6, num_workers=0, pin_memory=False)
    batch_legacy = next(iter(loader_legacy))
    assert len(batch_legacy) == 4
    assert batch_legacy[0].shape == (6, T_max, D_lat)

    # Upgraded mode (duration + frame REPA + length-bucketed batching with pad_multiple=4)
    ds_up = CachedLatentDataset(lat_path, split="train", return_duration=True, repa_cache=repa_path)
    loader_up = make_balanced_loader(
        ds_up,
        batch_size=6,
        num_workers=0,
        pin_memory=False,
        length_bucketed=True,
        bucket_pool_mult=4,
        pad_multiple=4,
    )
    batches = list(loader_up)
    assert sum(b[0].shape[0] for b in batches) == N
    # At least one batch should be trimmed strictly shorter than T_max=32
    assert any(b[0].shape[1] < T_max for b in batches)
    for lat_b, sp_b, ct_b, mask_b, dur_b, repa_b in batches:
        t_b = lat_b.shape[1]
        assert mask_b.shape[1] == t_b
        assert repa_b.shape == (lat_b.shape[0], t_b, D_repa)
        assert dur_b.shape == (lat_b.shape[0],)
        assert t_b % 4 == 0 or t_b == T_max


def test_interval_cfg_latent_aug_hierarchical_and_repa_anneal(tmp_path):
    torch.manual_seed(0)
    # 1. Interval CFG runs cleanly and validates bounds
    model = _tiny_dit().eval()
    sp = torch.tensor([0, 1])
    ct = torch.tensor([0, 2])
    z_int = sample_ode(
        model,
        shape=(2, 8, 8),
        species=sp,
        calltype=ct,
        steps=5,
        cfg_species=1.8,
        cfg_call=2.5,
        cfg_interval=(0.2, 0.8),
        seed=7,
        device="cpu",
    )
    assert z_int.shape == (2, 8, 8) and torch.all(torch.isfinite(z_int))
    with pytest.raises(ValueError, match="cfg_interval"):
        sample_ode(model, (2, 8, 8), sp, ct, steps=2, cfg_interval=(0.9, 0.2), device="cpu")

    # 2. On-the-fly latent augmentation keeps masks, durations, and 3D REPA synced
    B, T, D_lat, D_repa = 6, 32, 8, 12
    x1 = torch.randn(B, T, D_lat)
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, :24] = True
    x1[~mask] = 0.0
    sp_b = torch.tensor([0, 0, 1, 1, 2, 2])
    ct_b = torch.tensor([0, 0, 1, 1, 0, 0])
    dur_b = torch.full((B,), 24.0 * 2048 / 44100)
    repa_b = torch.randn(B, T, D_repa)
    repa_b[~mask] = 0.0

    x_a, m_a, d_a, r_a = augment_latent_batch(
        x1,
        sp_b,
        ct_b,
        mask,
        duration=dur_b,
        repa_target=repa_b,
        codec_sr=44100,
        codec_stride=2048,
        max_shift_frames=4,
        jitter_std=0.03,
        mixup_prob=0.5,
        mixup_min_w=0.85,
    )
    assert x_a.shape == x1.shape and m_a.shape == mask.shape
    assert d_a is not None and r_a is not None and r_a.shape == repa_b.shape
    # Padded regions must remain strictly zeroed
    assert torch.all(x_a[~m_a] == 0.0)
    assert torch.all(r_a[~m_a] == 0.0)
    # Duration must match new valid frame count
    expected_dur = m_a.sum(dim=1).float() * (2048.0 / 44100.0)
    assert torch.allclose(d_a, expected_dur, atol=1e-5)

    # 3. Hierarchical sampling prevents multi-species calltypes (ct=0 across 3 species) from dominating
    N = 40
    lat_path = tmp_path / "hier.pt"
    # 3 species with ct=0 (10 clips each = 30), 1 species with ct=1 (10 clips)
    sp_all = torch.tensor([0] * 10 + [1] * 10 + [2] * 10 + [3] * 10, dtype=torch.long)
    ct_all = torch.tensor([0] * 30 + [1] * 10, dtype=torch.long)
    torch.save(
        {
            "codec": "oobleck",
            "codec_sr": 44100,
            "codec_stride": 2048,
            "max_frames": 16,
            "latents": torch.randn(N, 16, 8),
            "masks": torch.ones(N, 16, dtype=torch.bool),
            "species": sp_all,
            "calltypes": ct_all,
            "splits": torch.zeros(N, dtype=torch.long),
            "mean": torch.zeros(8),
            "std": torch.ones(8),
        },
        lat_path,
    )
    ds_h = CachedLatentDataset(lat_path, split="train")
    loader_h = make_balanced_loader(
        ds_h,
        batch_size=8,
        num_workers=0,
        pin_memory=False,
        min_count=1,
        alpha=1.0,
        balance_mode="hierarchical",
    )
    # Verify total sampler weight mass is 50/50 between ct=0 and ct=1
    w_t = loader_h.sampler.weights
    ct0_mass = w_t[ct_all == 0].sum().item()
    ct1_mass = w_t[ct_all == 1].sum().item()
    assert abs(ct0_mass / (ct0_mass + ct1_mass) - 0.5) < 1e-6

    # 4. REPA annealing schedule (including v3 non-zero floor 0.30 -> 0.10)
    assert _scheduled_repa_lambda(1, 100, 0.25, 0.0, 1.0) == pytest.approx(0.25)
    assert _scheduled_repa_lambda(100, 100, 0.25, 0.0, 1.0) == pytest.approx(0.25)
    assert _scheduled_repa_lambda(50, 101, 0.25, 0.0, 0.6) == pytest.approx(0.25)
    assert _scheduled_repa_lambda(81, 101, 0.25, 0.0, 0.6) == pytest.approx(0.125)
    assert _scheduled_repa_lambda(101, 101, 0.25, 0.0, 0.6) == pytest.approx(0.0)
    assert _scheduled_repa_lambda(61, 101, 0.30, 0.10, 0.6) == pytest.approx(0.30)
    assert _scheduled_repa_lambda(81, 101, 0.30, 0.10, 0.6) == pytest.approx(0.20)
    assert _scheduled_repa_lambda(101, 101, 0.30, 0.10, 0.6) == pytest.approx(0.10)


def test_v3_joint_cond_mlp_and_backward_compat():
    # Legacy default must NOT create cond_mlp
    legacy = _tiny_dit().eval()
    assert not legacy.use_joint_cond_mlp
    assert not hasattr(legacy, "cond_mlp")

    # v3 model with both use_duration_cond and use_joint_cond_mlp
    torch.manual_seed(0)
    model = SmallAudioDiT(
        d_lat=8,
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_species=6,
        n_calls=5,
        dropout=0.1,
        use_duration_cond=True,
        use_joint_cond_mlp=True,
    ).eval()
    assert model.use_joint_cond_mlp and hasattr(model, "cond_mlp")

    B, T, D_lat = 2, 10, 8
    x_t = torch.randn(B, T, D_lat)
    t = torch.tensor([0.3, 0.7])
    sp = torch.tensor([0, 6])  # 6 = null species
    ct = torch.tensor([1, 5])  # 5 = null calltype
    mask = torch.ones(B, T, dtype=torch.bool)
    dur = torch.tensor([1.5, 2.5])

    # Hard IDs vs matching soft one-hot / all-zero null row must match identically
    v_hard = model(x_t, t, sp, ct, pad_mask=mask, duration=dur)
    sp_soft = torch.zeros(B, 6)
    sp_soft[0, 0] = 1.0
    ct_soft = torch.zeros(B, 5)
    ct_soft[0, 1] = 1.0
    v_soft = model(x_t, t, sp_soft, ct_soft, pad_mask=mask, duration=dur)
    assert torch.allclose(v_hard, v_soft, atol=1e-5)

    # Backward pass updates cond_mlp + dur_emb
    model.train()
    loss = flow_matching_loss(model, x_t, sp, ct, mask, duration=dur, cfg_drop=0.15)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.cond_mlp[0].weight.grad is not None
    assert model.cond_mlp[2].weight.grad is not None

    # Inference with Interval CFG
    model.eval()
    z = sample_ode(
        model,
        shape=(2, 8, 8),
        species=torch.tensor([0, 1]),
        calltype=torch.tensor([1, 2]),
        steps=4,
        cfg_species=1.8,
        cfg_call=2.5,
        cfg_interval=(0.15, 0.80),
        duration=2.0,
        seed=42,
        device="cpu",
    )
    assert z.shape == (2, 8, 8) and torch.all(torch.isfinite(z))
