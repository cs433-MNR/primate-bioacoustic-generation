"""Meta EnCodec (24 kHz mono) continuous latent wrapper."""


import torch
from utils.utils import resolve_device
from codec.base import AudioCodec


class EncodecCodec(AudioCodec):
    """Frozen EnCodec 24 kHz mono wrapper (`d_lat=128`, `stride=320`, 75 Hz)."""

    def _encode_prepared(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.encoder(x)

    def _decode_prepared(self, z_ct: torch.Tensor) -> torch.Tensor:
        return self.model.decoder(z_ct)


def load_encodec(device: str = "auto", bandwidth: float = 6.0) -> EncodecCodec:
    """Load the pretrained 24 kHz mono EnCodec model in frozen eval mode."""
    from encodec import EncodecModel

    dev = resolve_device(device)
    model = EncodecModel.encodec_model_24khz()
    model.set_target_bandwidth(bandwidth)
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return EncodecCodec(
        name="encodec",
        model=model,
        sample_rate=24000,
        channels=1,
        d_lat=128,
        stride=320,
        device=dev,
    )
