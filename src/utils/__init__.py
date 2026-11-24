"""Shared utility helpers (types, device selection, Hydra config loading, audio I/O)."""

from .audio import (
    apply_cosine_edge_fade,
    get_audio_info,
    is_audio_tuple,
    load_audio,
    peak_normalize,
    prepare_waveform,
    save_audio,
)
from .types import (
    ArrayLike,
    AudioBatch,
    AudioInput,
    AudioSource,
    AudioTuple,
    ConfigMapping,
    ConfigSource,
    DeviceLike,
    LabelItem,
    PathLike,
    SampleRateArg,
    WaveformLike,
)
from .utils import load_config_section, load_dict_config, pick_config, resolve_device

__all__ = [
    "PathLike",
    "DeviceLike",
    "ConfigSource",
    "ConfigMapping",
    "ArrayLike",
    "WaveformLike",
    "AudioTuple",
    "AudioInput",
    "AudioSource",
    "AudioBatch",
    "SampleRateArg",
    "LabelItem",
    "load_dict_config",
    "load_config_section",
    "pick_config",
    "resolve_device",
    "is_audio_tuple",
    "get_audio_info",
    "prepare_waveform",
    "load_audio",
    "save_audio",
    "peak_normalize",
    "apply_cosine_edge_fade",
]
