"""Descript Audio Codec (DAC) continuous latent wrapper."""

import torch

from utils.utils import resolve_device

from .base import AudioCodec


class DacCodec(AudioCodec):
    """Frozen Descript Audio Codec wrapper (`d_lat=1024`, mono)."""

    def _encode_prepared(self, x: torch.Tensor) -> torch.Tensor:
        x_pad = self.model.preprocess(x, self.sample_rate)
        return self.model.encoder(x_pad)

    def _decode_prepared(self, z_ct: torch.Tensor) -> torch.Tensor:
        return self.model.decoder(z_ct)


def load_dac(device: str = "auto", model_type: str = "24khz") -> DacCodec:
    """Load the pretrained Descript Audio Codec (DAC) in frozen eval mode."""
    import dac

    dev = resolve_device(device)
    model_path = dac.utils.download(model_type=model_type)
    model = dac.DAC.load(model_path).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    sr = int(model.sample_rate)
    stride = int(model.hop_length)
    d_lat = int(model.latent_dim) if hasattr(model, "latent_dim") else 1024

    return DacCodec(
        name="dac",
        model=model,
        sample_rate=sr,
        channels=1,
        d_lat=d_lat,
        stride=stride,
        device=dev,
    )
