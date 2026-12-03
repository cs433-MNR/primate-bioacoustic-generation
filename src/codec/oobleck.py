"""Autoencoder Oobleck (Stable Audio Open VAE) continuous latent wrapper.

    IMPORTANT: To download the model, you need to accept the terms of use at https://huggingface.co/stabilityai/stable-audio-open-1.0, and be logged in to HuggingFace.
"""

import torch
import torch.nn.functional as F

from utils.utils import resolve_device

from .base import AudioCodec


class OobleckCodec(AudioCodec):
    """Frozen Autoencoder Oobleck wrapper (`44.1 kHz` stereo, `d_lat=64`, `stride=2048`)."""

    def _encode_prepared(self, x: torch.Tensor) -> torch.Tensor:
        rem = x.shape[-1] % self.stride
        if rem != 0:
            x = F.pad(x, (0, self.stride - rem))
        return self.model.encode(x).latent_dist.mean

    def _decode_prepared(self, z_ct: torch.Tensor) -> torch.Tensor:
        return self.model.decode(z_ct).sample


def load_oobleck(
    device: str = "auto",
    model_id: str = "stabilityai/stable-audio-open-1.0",
    subfolder: str = "vae",
) -> OobleckCodec:
    """Load Stability AI's Autoencoder Oobleck (Stable Audio Open VAE) in frozen eval mode."""
    from diffusers import AutoencoderOobleck

    dev = resolve_device(device)
    model = AutoencoderOobleck.from_pretrained(model_id, subfolder=subfolder).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    d_lat = int(getattr(model.config, "decoder_input_channels", 64))
    stride = int(getattr(model.config, "hop_length", 2048))
    sr = int(getattr(model.config, "sampling_rate", 44100))

    return OobleckCodec(
        name="oobleck",
        model=model,
        sample_rate=sr,
        channels=2,
        d_lat=d_lat,
        stride=stride,
        device=dev,
    )
