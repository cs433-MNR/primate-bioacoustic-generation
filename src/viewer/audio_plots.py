"""Audio visualization tools for primate bioacoustics.

Provides reusable plotting functions for:
1. Log-magnitude STFT spectrograms and Mel-spectrograms
2. Short-time RMS intensity / energy envelopes (dB)
3. Time-domain waveforms, multi-panel summaries, and real-vs-generated comparisons

All functions accept either a file path (`str | Path`) or a `(waveform, sample_rate)`
tuple (`torch.Tensor | np.ndarray`), and optionally save the figure to disk.
"""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from utils.audio import load_audio
from utils.types import AudioInput, PathLike


def _load_mono_audio(audio: AudioInput) -> tuple[torch.Tensor, int]:
    """Load or normalize an `AudioInput` to a 1D float32 CPU tensor `(T,)` and `sr`."""
    wav, sr = load_audio(audio, target_channels=1, ndim=1, device="cpu")
    return wav.detach(), sr


def _finalize_fig(fig: Figure, save_path: Optional[PathLike] = None) -> Figure:
    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def plot_waveform(
    audio: AudioInput,
    ax: Optional[Axes] = None,
    title: str = "Waveform",
    color: str = "#2b6cb0",
    save_path: Optional[PathLike] = None,
) -> tuple[Figure, Axes]:
    """Plot time-domain amplitude waveform."""
    wav, sr = _load_mono_audio(audio)
    t = np.arange(wav.numel()) / sr

    created_fig = ax is None
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 2.5))
    else:
        fig = ax.get_figure()

    ax.plot(t, wav.numpy(), color=color, linewidth=0.7)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0.0, max(t[-1], 1e-6))
    ax.grid(alpha=0.25)

    if created_fig and fig is not None:
        _finalize_fig(fig, save_path)
    return fig, ax  # type: ignore[return-value]


def plot_spectrogram(
    audio: AudioInput,
    n_fft: int = 1024,
    hop_length: int = 256,
    top_db: float = 80.0,
    cmap: str = "magma",
    ax: Optional[Axes] = None,
    title: str = "Spectrogram (dB)",
    max_freq_khz: Optional[float] = None,
    save_path: Optional[PathLike] = None,
) -> tuple[Figure, Axes]:
    """Plot log-magnitude STFT spectrogram in decibels.
    
    See: https://en.wikipedia.org/wiki/Short-time_Fourier_transform
    """
    wav, sr = _load_mono_audio(audio)
    spec_tf = torchaudio.transforms.Spectrogram(n_fft=n_fft, hop_length=hop_length, power=2.0)
    db_tf = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=top_db)
    spec_db = db_tf(spec_tf(wav.unsqueeze(0))).squeeze(0).numpy()

    duration = wav.numel() / sr
    created_fig = ax is None
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 3.5))
    else:
        fig = ax.get_figure()

    im = ax.imshow(
        spec_db,
        origin="lower",
        aspect="auto",
        extent=[0.0, duration, 0.0, sr / 2.0 / 1000.0],
        cmap=cmap,
    )
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (kHz)")
    if max_freq_khz is not None:
        ax.set_ylim(0.0, float(max_freq_khz))
    if fig is not None:
        fig.colorbar(im, ax=ax, format="%+2.0f dB")

    if created_fig and fig is not None:
        _finalize_fig(fig, save_path)
    return fig, ax  # type: ignore[return-value]


def plot_mel_spectrogram(
    audio: AudioInput,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    top_db: float = 80.0,
    cmap: str = "magma",
    ax: Optional[Axes] = None,
    title: str = "Mel-Spectrogram (dB)",
    save_path: Optional[PathLike] = None,
) -> tuple[Figure, Axes]:
    """
    Plot log-Mel spectrogram in decibels.
    
    References: 
        https://medium.com/analytics-vidhya/understanding-the-mel-spectrogram-fca2afa2ce53
        https://haythamfayek.com/2016/04/21/speech-processing-for-machine-learning.html
    """
    wav, sr = _load_mono_audio(audio)
    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    db_tf = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=top_db)
    mel_db = db_tf(mel_tf(wav.unsqueeze(0))).squeeze(0).numpy()

    duration = wav.numel() / sr
    created_fig = ax is None
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 3.5))
    else:
        fig = ax.get_figure()

    im = ax.imshow(
        mel_db,
        origin="lower",
        aspect="auto",
        extent=[0.0, duration, 0.0, float(n_mels)],
        cmap=cmap,
    )
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mel Bin")
    if fig is not None:
        fig.colorbar(im, ax=ax, format="%+2.0f dB")

    if created_fig and fig is not None:
        _finalize_fig(fig, save_path)
    return fig, ax  # type: ignore[return-value]


def plot_intensity(
    audio: AudioInput,
    frame_length: int = 1024,
    hop_length: int = 256,
    ax: Optional[Axes] = None,
    title: str = "Intensity / RMS Energy (dB)",
    color: str = "#dd6b20",
    save_path: Optional[PathLike] = None,
) -> tuple[Figure, Axes]:
    """Plot short-time RMS intensity envelope in dB relative to full scale (dBFS)."""
    wav, sr = _load_mono_audio(audio)
    if wav.numel() < frame_length:
        wav_pad = torch.nn.functional.pad(wav, (0, frame_length - wav.numel()))
    else:
        wav_pad = wav

    frames = wav_pad.unfold(0, frame_length, hop_length)
    rms = frames.pow(2).mean(dim=-1).sqrt().clamp(min=1e-10)
    db = (20.0 * torch.log10(rms)).numpy()
    t = (np.arange(len(db)) * hop_length + frame_length / 2.0) / sr

    created_fig = ax is None
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 2.5))
    else:
        fig = ax.get_figure()

    ax.plot(t, db, color=color, linewidth=1.3)
    ax.fill_between(t, db, db.min(), color=color, alpha=0.15)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Intensity (dBFS)")
    ax.set_xlim(0.0, max(wav.numel() / sr, 1e-6))
    ax.grid(alpha=0.25)

    if created_fig and fig is not None:
        _finalize_fig(fig, save_path)
    return fig, ax  # type: ignore[return-value]


def plot_audio_summary(
    audio: AudioInput,
    title: str = "Audio Analysis",
    n_fft: int = 1024,
    hop_length: int = 256,
    save_path: Optional[PathLike] = None,
) -> Figure:
    """Create a 3-panel summary figure: Waveform, STFT Spectrogram, and Intensity (dB)."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    plot_waveform(audio, ax=axes[0], title=f"{title} — Waveform")
    plot_spectrogram(audio, n_fft=n_fft, hop_length=hop_length, ax=axes[1], title="Spectrogram (dB)")
    plot_intensity(audio, frame_length=n_fft, hop_length=hop_length, ax=axes[2], title="Intensity (dBFS)")
    return _finalize_fig(fig, save_path)


def compare_audio(
    ref_audio: AudioInput,
    gen_audio: AudioInput,
    ref_label: str = "Reference",
    gen_label: str = "Generated",
    n_fft: int = 1024,
    hop_length: int = 256,
    save_path: Optional[PathLike] = None,
) -> Figure:
    """Side-by-side comparison of Spectrograms and Intensity envelopes for two audio clips."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 6.5))
    plot_spectrogram(ref_audio, n_fft=n_fft, hop_length=hop_length, ax=axes[0, 0], title=f"{ref_label} — Spectrogram")
    plot_spectrogram(gen_audio, n_fft=n_fft, hop_length=hop_length, ax=axes[0, 1], title=f"{gen_label} — Spectrogram")
    plot_intensity(ref_audio, frame_length=n_fft, hop_length=hop_length, ax=axes[1, 0], title=f"{ref_label} — Intensity")
    plot_intensity(gen_audio, frame_length=n_fft, hop_length=hop_length, ax=axes[1, 1], title=f"{gen_label} — Intensity")
    return _finalize_fig(fig, save_path)
