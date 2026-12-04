"""Small helpers from VampNet's `vampnet/util.py` and `vampnet/mask.py` (MIT, see ../LICENSE-vampnet)."""

import torch
from einops import rearrange


def _gamma(r):
    """Cosine masking schedule: fraction of tokens masked at progress `r` in [0, 1]."""
    return (r * torch.pi / 2).cos().clamp(1e-10, 1.0)


def scalar_to_batch_tensor(x, batch_size):
    return torch.tensor(x).repeat(batch_size)


def codebook_flatten(tokens: torch.Tensor):
    """(batch, codebook, time) -> (batch, codebook * time), time-major interleaving."""
    return rearrange(tokens, "b c t -> b (t c)")


def codebook_unflatten(flat_tokens: torch.Tensor, n_c: int = None):
    """(batch, codebook * time) -> (batch, codebook, time)."""
    return rearrange(flat_tokens, "b (t c) -> b c t", c=n_c)
