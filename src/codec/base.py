"""Base interface and shared waveform/latent helpers for neural audio codecs."""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.audio import prepare_waveform


@dataclass
class AudioCodec:
    """Base handle wrapping a frozen pretrained neural audio codec.

    Subclasses override `_encode_prepared` and `_decode_prepared` to implement
    codec-specific continuous latent extraction and waveform decoding.
    """

    name: str
    model: nn.Module
    sample_rate: int
    channels: int
    d_lat: int
    stride: int
    device: str

    @property
    def frame_rate(self) -> float:
        """Latent frame rate in Hz (`sample_rate / stride`)."""
        return self.sample_rate / self.stride

    def _encode_prepared(self, x: torch.Tensor) -> torch.Tensor:
        """Encode `(B, C, T)` waveform at native `sample_rate` -> `(B, D_lat, T_lat)`."""
        raise NotImplementedError

    def _decode_prepared(self, z_ct: torch.Tensor) -> torch.Tensor:
        """Decode `(B, D_lat, T_lat)` latents -> `(B, C, T_wav)`."""
        raise NotImplementedError

    def encode(self, wav: torch.Tensor, sr: Optional[int] = None) -> torch.Tensor:
        """Encode waveform tensor into continuous latents `(B, T_lat, D_lat)`."""
        return encode_audio(self, wav, sr=sr)

    def decode(
        self,
        z: torch.Tensor,
        target_sr: Optional[int] = None,
        mono: bool = True,
    ) -> torch.Tensor:
        """Decode continuous latents `(B, T_lat, D_lat)` back into waveforms."""
        return decode_latent(self, z, target_sr=target_sr, mono=mono)

    def roundtrip(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        """Encode and decode a waveform, returning a reconstructed mono clip at `sr`."""
        return roundtrip_audio(self, wav, sr=sr)


@torch.no_grad()
def encode_audio(codec: AudioCodec, wav: torch.Tensor, sr: Optional[int] = None) -> torch.Tensor:
    """Encode raw audio into continuous codec latents of shape `(B, T_lat, D_lat)`."""
    x = prepare_waveform(
        wav,
        sr=sr,
        target_sr=codec.sample_rate,
        target_channels=codec.channels,
        ndim=3,
        device=codec.device,
    )
    z_ct = codec._encode_prepared(x)
    return z_ct.transpose(1, 2).contiguous()


@torch.no_grad()
def decode_latent(
    codec: AudioCodec,
    z: torch.Tensor,
    target_sr: Optional[int] = None,
    mono: bool = True,
) -> torch.Tensor:
    """Decode continuous codec latents `(B, T_lat, D_lat)` back into audio waveforms."""
    if z.ndim == 2:
        z = z.unsqueeze(0)
    z_ct = z.to(codec.device).transpose(1, 2).contiguous()
    wav = codec._decode_prepared(z_ct)
    return prepare_waveform(
        wav,
        sr=codec.sample_rate,
        target_sr=target_sr,
        target_channels=1 if mono else None,
        ndim=3,
    )


@torch.no_grad()
def roundtrip_audio(codec: AudioCodec, wav: torch.Tensor, sr: int) -> torch.Tensor:
    """Run a full `wav -> encode -> decode -> wav` round-trip at the original length and `sr`."""
    orig_len = wav.shape[-1]
    z = encode_audio(codec, wav, sr=sr)
    recon = decode_latent(codec, z, target_sr=sr, mono=True).squeeze(0).cpu()
    if recon.shape[-1] >= orig_len:
        recon = recon[:, :orig_len]
    else:
        recon = F.pad(recon, (0, orig_len - recon.shape[-1]))
    return recon
