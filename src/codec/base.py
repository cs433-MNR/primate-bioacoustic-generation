"""Base interface and shared waveform/latent helpers for neural audio codecs."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.audio import is_audio_tuple, load_audio, prepare_waveform
from utils.types import AudioInput


def _validate_audio_input(audio: AudioInput, fn_name: str) -> None:
    if not isinstance(audio, (str, Path)) and not is_audio_tuple(audio):
        raise TypeError(
            f"`{fn_name}` expects an `AudioInput` (`PathLike` or `(waveform, sr)` `AudioTuple`), "
            f"got {type(audio).__name__}."
        )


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

    def encode(self, audio: AudioInput) -> torch.Tensor:
        """Encode a file path or `(waveform, sr)` `AudioTuple` into latents `(B, T_lat, D_lat)`."""
        return encode_audio(self, audio)

    def decode(
        self,
        z: torch.Tensor,
        target_sr: Optional[int] = None,
        mono: bool = True,
    ) -> Tuple[torch.Tensor, int]:
        """Decode continuous latents `(B, T_lat, D_lat)` into an `AudioTuple` `(wav, sr)`."""
        return decode_latent(self, z, target_sr=target_sr, mono=mono)

    def roundtrip(self, audio: AudioInput) -> Tuple[torch.Tensor, int]:
        """Encode and decode audio, returning a reconstructed mono `AudioTuple` `(recon, sr)`."""
        return roundtrip_audio(self, audio)


@torch.no_grad()
def encode_audio(codec: AudioCodec, audio: AudioInput) -> torch.Tensor:
    """Encode a file path or `(waveform, sr)` `AudioTuple` into latents `(B, T_lat, D_lat)`."""
    _validate_audio_input(audio, "encode_audio")
    x, _ = load_audio(
        audio,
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
) -> Tuple[torch.Tensor, int]:
    """Decode continuous codec latents `(B, T_lat, D_lat)` into an `AudioTuple` `(wav, sr)`.

    Args:
        codec (AudioCodec): Loaded codec handle.
        z (torch.Tensor): Continuous latents of shape `(T_lat, D_lat)` or `(B, T_lat, D_lat)`.
        target_sr (int | None, optional): Optional output sample rate (`None` keeps
            `codec.sample_rate`).
        mono (bool, optional): Downmix decoded audio to mono. Defaults to `True`.

    Returns:
        tuple[torch.Tensor, int]: Decoded `(waveform, sample_rate)` `AudioTuple` where
            `waveform` has shape `(B, C, T_wav)`.
    """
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
def roundtrip_audio(
    codec: AudioCodec,
    audio: AudioInput,
) -> Tuple[torch.Tensor, int]:
    """Run a full `audio -> encode -> decode -> audio` round-trip at the original length and `sr`.

    Args:
        codec (AudioCodec): Loaded codec handle.
        audio (AudioInput): File path (`str | Path`) or `(waveform, sr)` `AudioTuple`.

    Returns:
        tuple[torch.Tensor, int]: Reconstructed `(recon, sr)` `AudioTuple` where `recon`
            has shape `(1, T)` on CPU.
    """
    _validate_audio_input(audio, "roundtrip_audio")
    raw_wav, resolved_sr = load_audio(audio, target_channels=1, ndim=2)
    orig_len = raw_wav.shape[-1]
    z = encode_audio(codec, (raw_wav, resolved_sr))
    recon_b, out_sr = decode_latent(codec, z, target_sr=resolved_sr, mono=True)
    recon = recon_b.squeeze(0).cpu()
    if recon.shape[-1] >= orig_len:
        recon = recon[:, :orig_len]
    else:
        recon = F.pad(recon, (0, orig_len - recon.shape[-1]))
    return recon, out_sr
