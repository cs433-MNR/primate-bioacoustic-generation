"""Smoke tests for `SmallAudioDiT`, `flow_matching_loss`, and `sample_ode`."""

import pytest
import torch

from dit import SmallAudioDiT, flow_matching_loss, sample_ode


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
