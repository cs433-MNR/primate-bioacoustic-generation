"""Shared utility helpers (device selection, Hydra config loading, audio I/O)."""

from .audio import (
    AudioSource,
    WaveformLike,
    get_audio_info,
    load_audio,
    prepare_waveform,
    save_audio,
    apply_cosine_edge_fade, 
    peak_normalize
)
from .utils import load_config_section, load_dict_config, pick_config, resolve_device

__all__ = [
    "load_dict_config",
    "load_config_section",
    "pick_config",
    "resolve_device",
    "AudioSource",
    "WaveformLike",
    "get_audio_info",
    "prepare_waveform",
    "load_audio",
    "save_audio",
]
