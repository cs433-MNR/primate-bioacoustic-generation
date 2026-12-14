"""Log-Mel Spectrogram + Vocos neural vocoder continuous latent wrapper.

Uses `charactr/vocos-mel-24khz` by default:
- Encoder: deterministic 100-bin log-mel spectrogram at 24 kHz mono (`hop_length=256`, `93.75 Hz`).
- Decoder: frozen pretrained Vocos ConvNeXt + iSTFT neural vocoder (`~13.5M` params).

Because log-mel channels are smooth, physically ordered by frequency, and directly aligned
with 16 kHz / 24 kHz mel-based bioacoustic classifiers (such as AVEX BEATs), this serves as
a clean, low-dimensional (`d_lat=100`) alternative to neural VAE/RVQ codecs.
"""

import torch

from utils.utils import resolve_device

from .base import AudioCodec


class VocosMelCodec(AudioCodec):
    """Frozen Log-Mel + Vocos wrapper (`24 kHz` mono, `d_lat=100`, `stride=256`, `93.75 Hz`)."""

    def _encode_prepared(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, T) -> feature_extractor expects (B, T) -> returns (B, n_mels, T_lat)
        return self.model.feature_extractor(x.squeeze(1))

    def _decode_prepared(self, z_ct: torch.Tensor) -> torch.Tensor:
        # z_ct: (B, n_mels, T_lat) -> Vocos.decode returns (B, T_wav) -> (B, 1, T_wav)
        wav = self.model.decode(z_ct)
        if wav.ndim == 2:
            wav = wav.unsqueeze(1)
        return wav


def load_vocos(
    device: str = "auto",
    model_id: str = "charactr/vocos-mel-24khz",
) -> VocosMelCodec:
    """Load a pretrained Vocos mel-spectrogram vocoder in frozen eval mode.

    Args:
        device (str, optional): Torch device (`"auto"`, `"cuda"`, `"mps"`, or `"cpu"`).
            Defaults to `"auto"`.
        model_id (str, optional): HuggingFace model ID for `Vocos.from_pretrained`.
            Defaults to `"charactr/vocos-mel-24khz"`.

    Returns:
        VocosMelCodec: Frozen `AudioCodec` handle exposing log-mel encoding and Vocos decoding.
    """
    from vocos import Vocos

    dev = resolve_device(device)
    model = Vocos.from_pretrained(model_id).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    mel_spec = model.feature_extractor.mel_spec
    sr = int(mel_spec.sample_rate)
    stride = int(mel_spec.hop_length)
    d_lat = int(mel_spec.n_mels)

    return VocosMelCodec(
        name="vocos",
        model=model,
        sample_rate=sr,
        channels=1,
        d_lat=d_lat,
        stride=stride,
        device=dev,
    )
