"""Shared type aliases unified across the `primate-bioacoustic-generation` codebase.

Centralizes recurring path, config, device, array/waveform, and audio-input union types
so every package (`dataset`, `codec`, `dit`, `eval`, `monitoring`, `viewer`, `utils`)
shares one consistent set of type definitions with zero circular dependencies.
"""

from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple, Union

import numpy as np
import torch
from omegaconf import DictConfig

# Filesystem & device types
PathLike = Union[str, Path]
DeviceLike = Union[str, torch.device]

# Hydra / OmegaConf configuration types
ConfigSource = Union[DictConfig, PathLike]
ConfigMapping = Union[DictConfig, Mapping[str, Any]]

# Numeric tensor / array types
ArrayLike = Union[torch.Tensor, np.ndarray]
WaveformLike = ArrayLike

# Audio input & evaluation types
AudioTuple = Tuple[WaveformLike, int]
AudioInput = Union[PathLike, AudioTuple]
AudioSource = Union[PathLike, WaveformLike, AudioTuple]
AudioBatch = Union[AudioSource, Sequence[AudioSource]]
SampleRateArg = Union[int, Sequence[int]]
LabelItem = Union[int, str]
TaskArg = Union[str, Sequence[str]]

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
    "TaskArg",
]
