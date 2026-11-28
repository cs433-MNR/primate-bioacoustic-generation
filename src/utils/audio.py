"""Shared audio I/O (`soundfile`), channel-matching, shape normalization, and resampling utilities."""

from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch
import torchaudio

from .types import AudioSource, AudioTuple, DeviceLike, PathLike, WaveformLike


def is_audio_tuple(obj: Any) -> bool:
    """Return `True` if `obj` is an `AudioTuple` (`(WaveformLike, int)` pair)."""
    return (
        isinstance(obj, tuple)
        and len(obj) == 2
        and isinstance(obj[0], (torch.Tensor, np.ndarray))
        and isinstance(obj[1], (int, np.integer))
        and not isinstance(obj[1], bool)
    )


def get_audio_info(path: PathLike) -> Tuple[int, int]:
    """Read `(sample_rate, num_frames)` from an audio file header without decoding samples.

    Args:
        path (PathLike): Path to the audio file.

    Returns:
        tuple[int, int]: `(sample_rate, num_frames)`.
    """
    info = sf.info(str(path))
    return int(info.samplerate), int(info.frames)


def prepare_waveform(
    wav: Union[WaveformLike, AudioTuple],
    sr: Optional[int] = None,
    target_sr: Optional[int] = None,
    target_channels: Optional[int] = 1,
    ndim: int = 3,
    device: Optional[DeviceLike] = None,
) -> Tuple[torch.Tensor, int]:
    """Standardize a waveform tensor/array (or `AudioTuple`) in shape, channels, rate, and device.

    Channel downmixing happens *before* resampling (saving compute), while upmixing
    (e.g., mono -> stereo for Oobleck) happens *after* resampling. Always returns an
    `AudioTuple` `(waveform, out_sr)`.

    Args:
        wav (WaveformLike | AudioTuple): Input audio of shape `(T,)`, `(C, T)`, or `(B, C, T)`,
            or a `(waveform, sr)` `AudioTuple`.
        sr (int | None, optional): Native sample rate of `wav` (required for a bare waveform
            unless `target_sr` is set; inferred automatically when `wav` is an `AudioTuple`).
        target_sr (int | None, optional): Target sample rate in Hz (`None` skips resampling).
        target_channels (int | None, optional): Target channel count (`1` = mono, `2` = stereo,
            `None` = preserve input channels). Defaults to 1.
        ndim (int, optional): Output tensor rank: `3` for `(B, C, T)`, `2` for `(C, T)`,
            or `1` for `(T,)`. Defaults to 3.
        device (str | torch.device | None, optional): Target device (`None` keeps current device).

    Returns:
        tuple[torch.Tensor, int]: Standardized `(waveform, sample_rate)` `AudioTuple` with
            `float32` tensor.
    """
    if ndim not in (1, 2, 3):
        raise ValueError(f"`ndim` must be 1, 2, or 3, got {ndim}.")

    if is_audio_tuple(wav):
        raw_wav, tuple_sr = wav[0], int(wav[1])  # type: ignore[index]
        resolved_sr: Optional[int] = int(sr) if sr is not None else tuple_sr
    else:
        raw_wav = wav
        resolved_sr = int(sr) if sr is not None else None

    out_sr = int(target_sr) if target_sr is not None else resolved_sr
    if out_sr is None:
        raise ValueError(
            "`sr` (or an `AudioTuple`) must be provided so the output sample rate is known."
        )

    out = (
        raw_wav.float()
        if isinstance(raw_wav, torch.Tensor)
        else torch.as_tensor(raw_wav, dtype=torch.float32)
    )

    if out.ndim == 1:
        out = out.unsqueeze(0).unsqueeze(0)          # (T,) -> (1, 1, T)
    elif out.ndim == 2:
        out = out.unsqueeze(0)                       # (C, T) -> (1, C, T)
    elif out.ndim != 3:
        raise ValueError(f"Expected 1D, 2D, or 3D waveform, got shape {tuple(out.shape)}")

    # Downmix before resampling when reducing channels
    if target_channels is not None and out.shape[1] > 1 and out.shape[1] != target_channels:
        out = out.mean(dim=1, keepdim=True)

    if target_sr is not None and resolved_sr is not None and resolved_sr != int(target_sr):
        out = torchaudio.functional.resample(out, resolved_sr, int(target_sr))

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

    return out, out_sr


def load_audio(
    audio: AudioSource,
    sr: Optional[int] = None,
    target_sr: Optional[int] = None,
    target_channels: Optional[int] = 1,
    ndim: int = 2,
    device: Optional[DeviceLike] = None,
    frame_offset: int = 0,
    num_frames: int = -1,
) -> Tuple[torch.Tensor, int]:
    """Load or normalize audio from a file path, `AudioTuple`, or bare waveform.

    Uses `soundfile.read` for file I/O, supporting optional slice loading via `frame_offset`
    and `num_frames` without decoding the full file.

    Args:
        audio: File path (`str | Path`), `(waveform, sample_rate)` `AudioTuple`, or in-memory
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
        tuple[torch.Tensor, int]: `(waveform, sample_rate)` (`AudioTuple`).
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
    elif is_audio_tuple(audio):
        raw, item_sr = audio[0], int(audio[1])  # type: ignore[index]
    else:
        if sr is None:
            raise ValueError("`sr` must be provided when passing an in-memory waveform.")
        raw, item_sr = audio, int(sr)  # type: ignore[assignment]

    return prepare_waveform(
        raw,
        sr=item_sr,
        target_sr=target_sr,
        target_channels=target_channels,
        ndim=ndim,
        device=device,
    )


def save_audio(
    path: PathLike,
    wav: Union[WaveformLike, AudioTuple],
    sr: Optional[int] = None,
) -> Path:
    """Save a `(T,)`, `(C, T)`, or `(1, C, T)` waveform (or `AudioTuple`) to disk via `soundfile`.

    Automatically creates parent directories if needed. Accepts either a bare waveform plus
    `sr` or a `(waveform, sr)` `AudioTuple` without needing a separate `sr` argument.

    Args:
        path (str | Path): Destination audio file path (e.g., `.wav`).
        wav (WaveformLike | AudioTuple): Waveform of shape `(T,)`, `(C, T)`, or `(1, C, T)`,
            or a `(waveform, sr)` `AudioTuple`.
        sr (int | None, optional): Sample rate in Hz (required if `wav` is not an `AudioTuple`).

    Returns:
        Path: Path to the written audio file.
    """
    if is_audio_tuple(wav):
        raw_wav, tuple_sr = wav[0], int(wav[1])  # type: ignore[index]
        resolved_sr = int(sr) if sr is not None else tuple_sr
    else:
        if sr is None:
            raise ValueError("`sr` must be provided when passing a bare waveform instead of an `AudioTuple`.")
        raw_wav = wav
        resolved_sr = int(sr)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = raw_wav.detach().cpu().numpy() if isinstance(raw_wav, torch.Tensor) else np.asarray(raw_wav)
    arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for 3D waveform, got shape {arr.shape}")
        arr = arr[0]
    if arr.ndim == 2:
        arr = arr.T  # (C, T) -> (T, C) for soundfile
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D, 2D, or 3D waveform, got shape {arr.shape}")

    sf.write(str(out_path), arr, resolved_sr)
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
    fade_truncated_end: bool = True,
) -> np.ndarray:
    """Keep full gain inside `[call_start - core_pad, call_end + core_pad]`, then cosine-fade edges.

    If the clip was capped at `max_dur` inside the call (`call_end >= len(wav)`) and
    `fade_truncated_end=True`, applies a short trailing cosine fade-out so truncated clips
    do not end with a hard step click.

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
    if fade_truncated_end and call_end + k >= len(wav):
        tail_f = min(f, max(1, len(wav) // 4))
        tail_gain = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, tail_f, endpoint=True)))
        gain = gain.copy()
        gain[-tail_f:] *= tail_gain
    return (wav * gain).astype(np.float32, copy=False)
