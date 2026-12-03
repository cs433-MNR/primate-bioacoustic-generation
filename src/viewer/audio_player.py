"""Interactive notebook audio player with synchronized waveform, spectrogram, and playhead.

Renders a crisp matplotlib waveform + spectrogram (STFT or Mel, plus optional RMS intensity)
paired with an HTML5 `<audio>` player, 60fps synchronized playhead, click/drag-to-seek,
hover time tooltip, and playback-speed controls (0.5x–1.5x).

Works in VS Code Notebooks, JupyterLab, Jupyter Notebook, and Google Colab with zero extra
dependencies beyond `matplotlib`, `soundfile`, `torch`/`torchaudio`, and `IPython`.

Example usage in a notebook:
    from viewer import play_audio

    play_audio("../data/clips_denoised_075/Diana/example.wav")
    play_audio((wav_tensor, 24000), title="Generated Diana Alarm", spec_type="mel")
"""

import base64
import html
import io
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from utils.types import AudioInput
from .audio_plots import _load_mono_audio


def _encode_wav_base64(wav: torch.Tensor, sr: int) -> str:
    """Encode a 1D float32 mono waveform tensor into a base64 PCM16 WAV string."""
    samples = wav.detach().cpu().numpy().astype(np.float32, copy=False)
    samples = np.clip(samples, -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, samples, int(sr), format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _render_figure_base64(
    wav: torch.Tensor,
    sr: int,
    *,
    title: str,
    spec_type: str = "stft",
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    f_max: Optional[float] = None,
    cmap: str = "magma",
    show_intensity: bool = False,
    figsize: Tuple[float, float] = (10.0, 4.6),
    dpi: int = 130,
) -> Tuple[str, Dict[str, float]]:
    """Render waveform + spectrogram PNG and return `(png_b64, plot_box_pct)`.

    Uses an explicit GridSpec and fixed figure margins (without `bbox_inches='tight'`) so the
    measured axes bounding box maps 1-to-1 to CSS percentages over the rendered PNG image.
    """
    duration = max(wav.numel() / float(sr), 1e-6)
    t = np.linspace(0.0, duration, wav.numel(), endpoint=False)

    n_rows = 3 if show_intensity else 2
    height_ratios = [1.0, 2.0, 0.9] if show_intensity else [1.0, 2.1]
    fig_h = figsize[1] * (1.28 if show_intensity else 1.0)

    fig = Figure(figsize=(figsize[0], fig_h), dpi=dpi, facecolor="white")
    canvas = FigureCanvasAgg(fig)

    gs = fig.add_gridspec(
        nrows=n_rows,
        ncols=2,
        height_ratios=height_ratios,
        width_ratios=[1.0, 0.022],
        hspace=0.22,
        wspace=0.025,
    )
    fig.subplots_adjust(left=0.085, right=0.92, top=0.91, bottom=0.11)

    # 1. Waveform panel
    ax_wave = fig.add_subplot(gs[0, 0])
    ax_wave.plot(t, wav.numpy(), color="#2b6cb0", linewidth=0.8)
    ax_wave.set_xlim(0.0, duration)
    ax_wave.set_ylabel("Amp", fontsize=9)
    ax_wave.set_title(title, fontsize=10.5, fontweight="bold", pad=6)
    ax_wave.grid(alpha=0.25)
    ax_wave.tick_params(labelbottom=False, labelsize=8.5)

    # 2. Spectrogram panel (STFT or Mel)
    ax_spec = fig.add_subplot(gs[1, 0], sharex=ax_wave)
    ax_cbar = fig.add_subplot(gs[1, 1])

    eff_n_fft = min(n_fft, max(16, wav.numel()))
    eff_hop = min(hop_length, max(1, eff_n_fft // 4))

    if spec_type == "mel":
        mel_tf = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=eff_n_fft,
            hop_length=eff_hop,
            n_mels=n_mels,
            f_max=f_max if f_max is not None else sr / 2.0,
        )
        mel = mel_tf(wav.unsqueeze(0)).squeeze(0)
        spec_db = (10.0 * torch.log10(mel.clamp(min=1e-10))).numpy()
        extent = [0.0, duration, 0.0, float(n_mels)]
        ylabel = "Mel Bin"
    elif spec_type == "stft":
        window = torch.hann_window(eff_n_fft)
        stft = torch.stft(wav, n_fft=eff_n_fft, hop_length=eff_hop, window=window, return_complex=True)
        mag = stft.abs().clamp(min=1e-7)
        spec_db = (20.0 * torch.log10(mag)).numpy()
        nyquist_khz = (sr / 2.0) / 1000.0
        extent = [0.0, duration, 0.0, nyquist_khz]
        ylabel = "Freq (kHz)"
    else:
        raise ValueError(f"Unsupported spec_type {spec_type!r}. Choose 'stft' or 'mel'.")

    im = ax_spec.imshow(
        spec_db,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap=cmap,
    )
    ax_spec.set_xlim(0.0, duration)
    ax_spec.set_ylabel(ylabel, fontsize=9)
    ax_spec.tick_params(labelsize=8.5)
    if spec_type == "stft" and f_max is not None:
        ax_spec.set_ylim(0.0, min(f_max / 1000.0, sr / 2000.0))

    cbar = fig.colorbar(im, cax=ax_cbar, format="%+2.0f dB")
    cbar.ax.tick_params(labelsize=8)

    # 3. Optional RMS intensity panel
    if show_intensity:
        ax_spec.tick_params(labelbottom=False)
        ax_int = fig.add_subplot(gs[2, 0], sharex=ax_wave)
        frame_len = eff_n_fft
        wav_pad = (
            torch.nn.functional.pad(wav, (0, frame_len - wav.numel()))
            if wav.numel() < frame_len
            else wav
        )
        frames = wav_pad.unfold(0, frame_len, eff_hop)
        rms = frames.pow(2).mean(dim=-1).sqrt().clamp(min=1e-10)
        db = (20.0 * torch.log10(rms)).numpy()
        t_int = (np.arange(len(db)) * eff_hop + frame_len / 2.0) / float(sr)
        ax_int.plot(t_int, db, color="#dd6b20", linewidth=1.2)
        ax_int.fill_between(t_int, db, db.min(), color="#dd6b20", alpha=0.15)
        ax_int.set_xlim(0.0, duration)
        ax_int.set_ylabel("dBFS", fontsize=9)
        ax_int.set_xlabel("Time (s)", fontsize=9)
        ax_int.grid(alpha=0.25)
        ax_int.tick_params(labelsize=8.5)
        bottom_ax = ax_int
    else:
        ax_spec.set_xlabel("Time (s)", fontsize=9)
        bottom_ax = ax_spec

    canvas.draw()

    # Exact axes box in figure-normalized coordinates -> CSS % over the PNG
    pos_top = ax_wave.get_position()
    pos_bot = bottom_ax.get_position()
    box_pct = {
        "left": float(pos_top.x0 * 100.0),
        "width": float((pos_top.x1 - pos_top.x0) * 100.0),
        "top": float((1.0 - pos_top.y1) * 100.0),
        "height": float((pos_top.y1 - pos_bot.y0) * 100.0),
    }

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return png_b64, box_pct


def build_audio_player_html(
    audio: AudioInput,
    *,
    title: Optional[str] = None,
    spec_type: str = "stft",
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    f_max: Optional[float] = None,
    cmap: str = "magma",
    show_intensity: bool = False,
    figsize: Tuple[float, float] = (10.0, 4.6),
    dpi: int = 130,
) -> str:
    """Build self-contained HTML/JS for a synchronized waveform + spectrogram audio player.

    Args:
        audio: File path (`str | Path`) or `(waveform, sample_rate)` tuple.
        title: Optional title shown above the waveform (defaults to filename if path).
        spec_type: Spectrogram type: `"stft"` (log-magnitude Hz) or `"mel"`. Defaults to `"stft"`.
        n_fft: FFT window size. Defaults to 1024.
        hop_length: STFT/Mel hop size in samples. Defaults to 256.
        n_mels: Number of Mel bins (used when `spec_type="mel"`). Defaults to 80.
        f_max: Optional upper frequency limit in Hz. Defaults to Nyquist (`sr / 2`).
        cmap: Matplotlib colormap name. Defaults to `"magma"`.
        show_intensity: If `True`, adds a 3rd RMS intensity (dBFS) panel. Defaults to `False`.
        figsize: Figure `(width, height)` in inches. Defaults to `(10.0, 4.6)`.
        dpi: PNG render DPI. Defaults to 130.

    Returns:
        str: Self-contained HTML/CSS/JS string ready for `IPython.display.HTML`.
    """
    wav, sr = _load_mono_audio(audio)
    duration = max(wav.numel() / float(sr), 1e-6)

    if title is None:
        resolved_title = Path(audio).name if isinstance(audio, (str, Path)) else "Audio Clip"
    else:
        resolved_title = str(title)

    png_b64, box = _render_figure_base64(
        wav,
        sr,
        title=f"{resolved_title}  ({duration:.2f}s @ {sr} Hz)",
        spec_type=spec_type,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        f_max=f_max,
        cmap=cmap,
        show_intensity=show_intensity,
        figsize=figsize,
        dpi=dpi,
    )
    wav_b64 = _encode_wav_base64(wav, sr)
    uid = f"ap_{uuid.uuid4().hex[:10]}"
    safe_title = html.escape(resolved_title)

    return f"""
<div id="{uid}" style="max-width:960px; margin:8px 0 14px 0; padding:10px 12px; border:1px solid rgba(128,128,128,0.28); border-radius:10px; background:rgba(128,128,128,0.05); font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;">
  <div style="position:relative; width:100%; line-height:0; user-select:none; border-radius:6px; overflow:hidden; background:#ffffff;">
    <img src="data:image/png;base64,{png_b64}" alt="{safe_title}" style="width:100%; height:auto; display:block; pointer-events:none;" />
    <div id="{uid}_overlay" title="Click or drag to seek" style="position:absolute; left:{box['left']:.4f}%; top:{box['top']:.4f}%; width:{box['width']:.4f}%; height:{box['height']:.4f}%; cursor:crosshair;">
      <div id="{uid}_hover" style="position:absolute; top:0; bottom:0; left:0; width:1px; background:rgba(255,255,255,0.75); box-shadow:0 0 2px rgba(0,0,0,0.8); opacity:0; pointer-events:none;"></div>
      <div id="{uid}_tip" style="position:absolute; top:4px; left:0; transform:translateX(-50%); padding:2px 6px; border-radius:4px; background:rgba(17,24,39,0.85); color:#fff; font-size:11px; font-variant-numeric:tabular-nums; opacity:0; pointer-events:none; white-space:nowrap;">0.00s</div>
      <div id="{uid}_playhead" style="position:absolute; top:0; bottom:0; left:0%; width:2px; margin-left:-1px; background:#ef4444; box-shadow:0 0 6px rgba(239,68,68,0.85); pointer-events:none;"></div>
    </div>
  </div>
  <div style="display:flex; align-items:center; gap:10px; margin-top:8px; flex-wrap:wrap;">
    <audio id="{uid}_audio" controls preload="auto" style="flex:1 1 280px; height:34px;" src="data:audio/wav;base64,{wav_b64}"></audio>
    <span id="{uid}_time" style="font-size:12px; font-variant-numeric:tabular-nums; opacity:0.85; min-width:86px; text-align:right;">0.00s / {duration:.2f}s</span>
    <label style="font-size:12px; display:inline-flex; align-items:center; gap:4px; opacity:0.9;">
      Speed
      <select id="{uid}_rate" style="font-size:12px; padding:2px 4px; border-radius:4px; border:1px solid rgba(128,128,128,0.4); background:transparent; color:inherit;">
        <option value="0.5">0.5x</option>
        <option value="0.75">0.75x</option>
        <option value="1" selected>1.0x</option>
        <option value="1.25">1.25x</option>
        <option value="1.5">1.5x</option>
      </select>
    </label>
  </div>
</div>
<script>
(() => {{
  const audio = document.getElementById("{uid}_audio");
  const overlay = document.getElementById("{uid}_overlay");
  const playhead = document.getElementById("{uid}_playhead");
  const hoverLine = document.getElementById("{uid}_hover");
  const tip = document.getElementById("{uid}_tip");
  const timeEl = document.getElementById("{uid}_time");
  const rateSel = document.getElementById("{uid}_rate");
  if (!audio || !overlay || !playhead) return;

  const fallbackDur = {duration:.6f};
  let rafId = null;
  let dragging = false;

  const getDur = () => (Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : fallbackDur);

  const renderPos = () => {{
    const dur = getDur();
    const t = Math.min(Math.max(audio.currentTime || 0, 0), dur);
    const pct = (t / dur) * 100;
    playhead.style.left = pct.toFixed(3) + "%";
    if (timeEl) timeEl.textContent = t.toFixed(2) + "s / " + dur.toFixed(2) + "s";
  }};

  const tick = () => {{
    renderPos();
    if (!audio.paused && !audio.ended) {{
      rafId = requestAnimationFrame(tick);
    }} else {{
      rafId = null;
    }}
  }};

  const seekFromClientX = (clientX) => {{
    const rect = overlay.getBoundingClientRect();
    if (rect.width <= 0) return;
    const frac = Math.min(Math.max((clientX - rect.left) / rect.width, 0), 1);
    audio.currentTime = frac * getDur();
    renderPos();
  }};

  audio.addEventListener("play", () => {{
    if (rafId === null) rafId = requestAnimationFrame(tick);
  }});
  audio.addEventListener("pause", () => {{
    if (rafId !== null) {{ cancelAnimationFrame(rafId); rafId = null; }}
    renderPos();
  }});
  audio.addEventListener("ended", () => {{
    if (rafId !== null) {{ cancelAnimationFrame(rafId); rafId = null; }}
    renderPos();
  }});
  audio.addEventListener("timeupdate", renderPos);
  audio.addEventListener("seeked", renderPos);
  audio.addEventListener("loadedmetadata", renderPos);

  if (rateSel) {{
    rateSel.addEventListener("change", () => {{
      audio.playbackRate = parseFloat(rateSel.value) || 1.0;
    }});
  }}

  overlay.addEventListener("pointerdown", (e) => {{
    dragging = true;
    overlay.setPointerCapture(e.pointerId);
    seekFromClientX(e.clientX);
  }});
  overlay.addEventListener("pointermove", (e) => {{
    const rect = overlay.getBoundingClientRect();
    if (rect.width > 0) {{
      const frac = Math.min(Math.max((e.clientX - rect.left) / rect.width, 0), 1);
      const pct = (frac * 100).toFixed(3) + "%";
      hoverLine.style.left = pct;
      hoverLine.style.opacity = "1";
      tip.style.left = pct;
      tip.textContent = (frac * getDur()).toFixed(2) + "s";
      tip.style.opacity = "1";
    }}
    if (dragging) seekFromClientX(e.clientX);
  }});
  overlay.addEventListener("pointerup", () => {{ dragging = false; }});
  overlay.addEventListener("pointercancel", () => {{ dragging = false; }});
  overlay.addEventListener("pointerleave", () => {{
    hoverLine.style.opacity = "0";
    tip.style.opacity = "0";
  }});

  renderPos();
}})();
</script>
"""


def play_audio(
    audio: AudioInput,
    *,
    title: Optional[str] = None,
    spec_type: str = "stft",
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    f_max: Optional[float] = None,
    cmap: str = "magma",
    show_intensity: bool = False,
    figsize: Tuple[float, float] = (10.0, 4.6),
    dpi: int = 130,
    display: bool = True,
) -> Optional[Any]:
    """Display an interactive synchronized waveform + spectrogram audio player in a notebook.

    Click or drag anywhere on the waveform/spectrogram to seek, hover to see timestamps,
    and adjust playback speed (0.5x–1.5x).

    Args:
        audio: File path (`str | Path`) or `(waveform, sample_rate)` tuple.
        title: Optional header title (defaults to filename for file paths).
        spec_type: `"stft"` or `"mel"`. Defaults to `"stft"`.
        n_fft: FFT window size. Defaults to 1024.
        hop_length: STFT/Mel hop size in samples. Defaults to 256.
        n_mels: Number of Mel bins when `spec_type="mel"`. Defaults to 80.
        f_max: Optional upper frequency limit in Hz.
        cmap: Matplotlib colormap name. Defaults to `"magma"`.
        show_intensity: If `True`, includes a 3rd RMS intensity (dBFS) panel. Defaults to `False`.
        figsize: Figure `(width, height)` in inches. Defaults to `(10.0, 4.6)`.
        dpi: PNG render DPI. Defaults to 130.
        display: If `True`, displays the widget immediately via `IPython.display.display`
            and returns `None` (preventing double rendering on the last line of a cell while
            also working inside loops). If `False`, returns the `IPython.display.HTML` object.
    """
    from IPython.display import HTML, display as ipy_display

    markup = build_audio_player_html(
        audio,
        title=title,
        spec_type=spec_type,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        f_max=f_max,
        cmap=cmap,
        show_intensity=show_intensity,
        figsize=figsize,
        dpi=dpi,
    )
    widget = HTML(markup)
    if display:
        ipy_display(widget)
        return None
    return widget
