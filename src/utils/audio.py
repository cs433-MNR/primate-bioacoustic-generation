"""Shared audio loading, channel-matching, shape normalization, and resampling utilities."""

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torchaudio

WaveformLike = Union[torch.Tensor, np.ndarray]
AudioSource = Union[str, Path, WaveformLike, Tuple[WaveformLike, int]]


def prepare_waveform(
    wav: WaveformLike,
    sr: Optional[int] = None,
    target_sr: Optional[int] = None,
    target_channels: Optional[int] = 1,
    ndim: int = 3,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Standardize a waveform tensor/array in shape, channel count, sample rate, and device.

    Channel downmixing happens *before* resampling (saving compute), while upmixing
    (e.g., mono -> stereo for Oobleck) happens *after* resampling.

    Args:
        wav (torch.Tensor | np.ndarray): Input audio of shape `(T,)`, `(C, T)`, or `(B, C, T)`.
        sr (int | None, optional): Native sample rate of `wav` (required if resampling).
        target_sr (int | None, optional): Target sample rate in Hz (`None` skips resampling).
        target_channels (int | None, optional): Target channel count (`1` = mono, `2` = stereo,
            `None` = preserve input channels). Defaults to 1.
        ndim (int, optional): Output tensor rank: `3` for `(B, C, T)`, `2` for `(C, T)`,
            or `1` for `(T,)`. Defaults to 3.
        device (str | torch.device | None, optional): Target device (`None` keeps current device).

    Returns:
        torch.Tensor: Standardized `float32` waveform tensor.
    """
    if ndim not in (1, 2, 3):
        raise ValueError(f"`ndim` must be 1, 2, or 3, got {ndim}.")

    out = wav.float() if isinstance(wav, torch.Tensor) else torch.as_tensor(wav, dtype=torch.float32)

    if out.ndim == 1:
        out = out.unsqueeze(0).unsqueeze(0)          # (T,) -> (1, 1, T)
    elif out.ndim == 2:
        out = out.unsqueeze(0)                       # (C, T) -> (1, C, T)
    elif out.ndim != 3:
        raise ValueError(f"Expected 1D, 2D, or 3D waveform, got shape {tuple(out.shape)}")

    # Downmix before resampling when reducing channels
    if target_channels is not None and out.shape[1] > 1 and out.shape[1] != target_channels:
        out = out.mean(dim=1, keepdim=True)

    if target_sr is not None and sr is not None and int(sr) != int(target_sr):
        out = torchaudio.functional.resample(out, int(sr), int(target_sr))

    # Upmix after resampling when expanding mono -> multi-channel (e.g., stereo for Oobleck)
    if target_channels is not None and out.shape[1] != target_channels:
        out = out.repeat(1, target_channels, 1)

    if ndim == 2:
        out = out[0]                                 # (C, T)
    elif ndim == 1:
        out = out[0]                                 # (C, T)
        out = out[0] if out.shape[0] == 1 else out.mean(dim=0)

    if device is not None:
        out = out.to(device)
    return out


def load_audio(
    audio: AudioSource,
    sr: Optional[int] = None,
    target_sr: Optional[int] = None,
    target_channels: Optional[int] = 1,
    ndim: int = 2,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[torch.Tensor, int]:
    """Load or normalize audio from a file path, `(waveform, sr)` tuple, or tensor/array.

    Args:
        audio: File path (`str | Path`), `(waveform, sample_rate)` tuple, or in-memory
            `torch.Tensor` / `np.ndarray`.
        sr (int | None, optional): Sample rate of `audio` when passing a bare tensor/array.
        target_sr (int | None, optional): Target sample rate in Hz (`None` keeps native `sr`).
        target_channels (int | None, optional): Target channels (`1`, `2`, or `None`). Defaults to 1.
        ndim (int, optional): Output tensor rank (`1`, `2`, or `3`). Defaults to 2 `(C, T)`.
        device (str | torch.device | None, optional): Target torch device.

    Returns:
        tuple[torch.Tensor, int]: `(waveform, sample_rate)`.
    """
    if isinstance(audio, (str, Path)):
        raw, item_sr = torchaudio.load(str(audio), channels_first=True)
    elif isinstance(audio, tuple) and len(audio) == 2:
        raw, item_sr = audio[0], int(audio[1])
    else:
        if sr is None:
            raise ValueError("`sr` must be provided when passing an in-memory waveform.")
        raw, item_sr = audio, int(sr)

    wav = prepare_waveform(raw, sr=item_sr, target_sr=target_sr, target_channels=target_channels, ndim=ndim, device=device)
    out_sr = int(target_sr) if target_sr is not None else int(item_sr)
    return wav, out_sr
