"""Shared audio I/O (`soundfile`), channel-matching, shape normalization, and resampling utilities."""

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch
import torchaudio

WaveformLike = Union[torch.Tensor, np.ndarray]
AudioSource = Union[str, Path, WaveformLike, Tuple[WaveformLike, int]]


def get_audio_info(path: Union[str, Path]) -> Tuple[int, int]:
    """Read `(sample_rate, num_frames)` from an audio file header without decoding samples.

    Args:
        path (str | Path): Path to the audio file.

    Returns:
        tuple[int, int]: `(sample_rate, num_frames)`.
    """
    info = sf.info(str(path))
    return int(info.samplerate), int(info.frames)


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
    frame_offset: int = 0,
    num_frames: int = -1,
) -> Tuple[torch.Tensor, int]:
    """Load or normalize audio from a file path, `(waveform, sr)` tuple, or tensor/array.

    Uses `soundfile.read` for file I/O, supporting optional slice loading via `frame_offset`
    and `num_frames` without decoding the full file.

    Args:
        audio: File path (`str | Path`), `(waveform, sample_rate)` tuple, or in-memory
            `torch.Tensor` / `np.ndarray`.
        sr (int | None, optional): Sample rate of `audio` when passing a bare tensor/array.
        target_sr (int | None, optional): Target sample rate in Hz (`None` keeps native `sr`).
        target_channels (int | None, optional): Target channels (`1`, `2`, or `None`). Defaults to 1.
        ndim (int, optional): Output tensor rank (`1`, `2`, or `3`). Defaults to 2 `(C, T)`.
        device (str | torch.device | None, optional): Target torch device.
        frame_offset (int, optional): Starting frame index when loading from a file path.
            Defaults to 0.
        num_frames (int, optional): Number of frames to read from a file path (`-1` reads to
            end of file). Defaults to -1.

    Returns:
        tuple[torch.Tensor, int]: `(waveform, sample_rate)`.
    """
    if isinstance(audio, (str, Path)):
        data, item_sr = sf.read(
            str(audio),
            start=max(0, int(frame_offset)),
            frames=int(num_frames),
            dtype="float32",
            always_2d=True,
        )
        raw: WaveformLike = torch.from_numpy(data.T.copy())  # (C, T)
    elif isinstance(audio, tuple) and len(audio) == 2:
        raw, item_sr = audio[0], int(audio[1])
    else:
        if sr is None:
            raise ValueError("`sr` must be provided when passing an in-memory waveform.")
        raw, item_sr = audio, int(sr)

    wav = prepare_waveform(
        raw,
        sr=item_sr,
        target_sr=target_sr,
        target_channels=target_channels,
        ndim=ndim,
        device=device,
    )
    out_sr = int(target_sr) if target_sr is not None else int(item_sr)
    return wav, out_sr


def save_audio(path: Union[str, Path], wav: WaveformLike, sr: int) -> Path:
    """Save a `(T,)`, `(C, T)`, or `(1, C, T)` waveform tensor/array to disk via `soundfile`.

    Automatically creates parent directories if needed.

    Args:
        path (str | Path): Destination audio file path (e.g., `.wav`).
        wav (torch.Tensor | np.ndarray): Waveform of shape `(T,)`, `(C, T)`, or `(1, C, T)`.
        sr (int): Sample rate in Hz.

    Returns:
        Path: Path to the written audio file.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = wav.detach().cpu().numpy() if isinstance(wav, torch.Tensor) else np.asarray(wav)
    arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for 3D waveform, got shape {arr.shape}")
        arr = arr[0]
    if arr.ndim == 2:
        arr = arr.T  # (C, T) -> (T, C) for soundfile
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D, 2D, or 3D waveform, got shape {arr.shape}")

    sf.write(str(out_path), arr, int(sr))
    return out_path


def peak_normalize(
    wav: np.ndarray,
    peak: float = 0.9,
    min_amp: float = 1e-6,
) -> Optional[np.ndarray]:
    """Peak-normalize a 1D float32 waveform to `peak`; returns `None` if essentially silent."""
    arr = np.asarray(wav, dtype=np.float32)
    max_amp = float(np.abs(arr).max()) if arr.size > 0 else 0.0
    if max_amp < min_amp:
        return None
    if peak > 0.0:
        arr = (arr / max_amp) * float(peak)
    return arr.astype(np.float32, copy=False)


def apply_cosine_edge_fade(
    wav: np.ndarray,
    sr: int,
    call_start: int,
    call_end: int,
    *,
    fade_sec: float = 0.1,
    core_pad_sec: float = 0.1,
) -> np.ndarray:
    """Keep full gain inside `[call_start - core_pad, call_end + core_pad]`, then cosine-fade edges.

    Prevents step discontinuities when `encode.py` zero-pads shorter clips up to `max_sec`.
    Adapted from `external/bio-acoustics-main/sound_isolation/make_sep_clips2.py`.
    """
    if fade_sec <= 0.0 or wav.size == 0:
        return wav
    k = int(round(core_pad_sec * sr))
    f = max(1, int(round(fade_sec * sr)))
    idx = np.arange(len(wav))
    dist = np.maximum(np.maximum((call_start - k) - idx, idx - (call_end + k)), 0)
    gain = np.where(dist >= f, 0.0, 0.5 * (1.0 + np.cos(np.pi * dist / f)))
    return (wav * gain).astype(np.float32, copy=False)
