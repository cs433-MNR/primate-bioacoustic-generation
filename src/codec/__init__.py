"""Shared neural audio codec registry (`encodec`, `dac`, `oobleck`)."""

from typing import Callable, Dict

from .base import AudioCodec, decode_latent, encode_audio, roundtrip_audio
from .dac import DacCodec, load_dac
from .encodec import EncodecCodec, load_encodec
from .oobleck import OobleckCodec, load_oobleck

CODEC_REGISTRY: Dict[str, Callable[..., AudioCodec]] = {
    "encodec": load_encodec,
    "dac": load_dac,
    "oobleck": load_oobleck,
}
SUPPORTED_CODECS = tuple(CODEC_REGISTRY.keys())


def load_codec(name: str, device: str = "auto", **kwargs) -> AudioCodec:
    """Unified loader for any registered neural audio codec."""
    key = name.strip().lower()
    if key not in CODEC_REGISTRY:
        raise ValueError(f"Unsupported codec {name!r}. Choose from {SUPPORTED_CODECS}.")
    return CODEC_REGISTRY[key](device=device, **kwargs)


__all__ = [
    "CODEC_REGISTRY",
    "SUPPORTED_CODECS",
    "AudioCodec",
    "EncodecCodec",
    "DacCodec",
    "OobleckCodec",
    "load_codec",
    "load_encodec",
    "load_dac",
    "load_oobleck",
    "encode_audio",
    "decode_latent",
    "roundtrip_audio",
]
