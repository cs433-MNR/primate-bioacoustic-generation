"""Offline bioacoustic teacher embedding precomputation for DiT REPA alignment.

Extracts frozen AVEX / AVES representations (frame-level or clip-level) aligned 1-to-1
with an existing codec latent cache (e.g., `data/latents/latents_oobleck_10s.pt`).

Usage examples:
    # Frame-level REPA cache aligned to Oobleck 10s latents (recommended)
    uv run python src/dataset/encode_repa.py \
        --latent_cache data/latents/latents_oobleck_10s.pt \
        --mode frame

    # Compact clip-level REPA cache (~8 MB)
    uv run python src/dataset/encode_repa.py \
        --latent_cache data/latents/latents_oobleck_10s.pt \
        --mode clip

    # Bioacoustic-pretrained BEATs variant
    uv run python src/dataset/encode_repa.py \
        --latent_cache data/latents/latents_oobleck_10s.pt \
        --encoder esp_aves2_sl_beats_bio --mode frame
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from utils.audio import load_audio
from utils.types import PathLike
from utils.utils import resolve_device

DEFAULT_ENCODER = "esp_aves2_sl_beats_all"
AVEX_SR = 16000
MIN_SAMPLES_16K = AVEX_SR // 2  # BEATs requires >= 0.5s audio for 16x16 mel patches


def _load_avex_backbone(encoder: str, device: str):
    """Load a frozen `avex` backbone with a hook on its last representation layer."""
    import avex

    model = avex.load_model(encoder, device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.register_hooks_for_layers(["last_layer"])
    return model


def _detect_beats_freq_patches(model) -> Optional[int]:
    """Return the number of frequency patches per time step for 2D-patch BEATs encoders, else None."""
    backbone = getattr(model, "backbone", None)
    if backbone is None:
        return None
    patch_emb = getattr(backbone, "patch_embedding", None)
    cfg = getattr(backbone, "cfg", None)
    if patch_emb is None:
        return None
    # Standard BEATs uses 128 mel bins and square patch_embedding (stride=16 -> 8 freq patches)
    stride = getattr(patch_emb, "stride", None)
    if isinstance(stride, tuple) and len(stride) == 2 and stride[1] > 0:
        f_stride = int(stride[1])
    elif cfg is not None and hasattr(cfg, "input_patch_size"):
        f_stride = int(cfg.input_patch_size)
    else:
        f_stride = 16
    if 128 % f_stride == 0:
        return 128 // f_stride
    return None


def _extract_temporal_sequence(model, wav_16k: torch.Tensor, beats_f_patches: Optional[int]) -> torch.Tensor:
    """Extract 1D temporal feature sequence `(T_enc, D)` from a single `(1, N)` 16 kHz waveform."""
    x = model.process_audio(wav_16k)
    out = model.extract_embeddings(x, aggregation="none")
    if isinstance(out, (list, tuple)):
        feat = out[-1]
    else:
        feat = out
    # Normalize shape to (T_tokens, D)
    if feat.ndim == 3:
        feat = feat.squeeze(0)
    elif feat.ndim == 2:
        pass
    else:
        raise ValueError(f"Unexpected embedding shape from encoder: {tuple(feat.shape)}")

    # BEATs flattens 2D (T_patches, F_patches) mel patches row-major -> pool across frequency patches
    if beats_f_patches is not None and beats_f_patches > 1 and feat.shape[0] % beats_f_patches == 0:
        t_patches = feat.shape[0] // beats_f_patches
        feat = feat.reshape(t_patches, beats_f_patches, feat.shape[-1]).mean(dim=1)
    return feat  # (T_enc, D)


def _extract_clip_embedding(model, wav_16k: torch.Tensor) -> torch.Tensor:
    """Extract clip-level pooled embedding `(D,)` from a single `(1, N)` 16 kHz waveform."""
    x = model.process_audio(wav_16k)
    out = model.extract_embeddings(x, aggregation="mean")
    if isinstance(out, (list, tuple)):
        out = out[-1]
    return out.squeeze(0)


@torch.no_grad()
def encode_repa_embeddings(
    latent_cache: PathLike,
    out_path: Optional[PathLike] = None,
    *,
    encoder: str = DEFAULT_ENCODER,
    mode: str = "frame",
    clips_dir: Optional[PathLike] = None,
    device: str = "auto",
    dtype: str = "float16",
) -> Path:
    """Precompute frozen AVEX/AVES embeddings aligned 1-to-1 with a codec latent cache.

    Args:
        latent_cache: Path to an existing `.pt` latent cache produced by `src/dataset/encode.py`.
        out_path: Destination `.pt` file. Defaults to
            `<latent_cache_dir>/repa_<latent_stem>_<mode>.pt`.
        encoder: Official `avex` encoder name (e.g., `"esp_aves2_sl_beats_all"`,
            `"esp_aves2_sl_beats_bio"`). Defaults to `"esp_aves2_sl_beats_all"`.
        mode: Alignment granularity: `"frame"` produces `(N, max_frames, D)` linearly aligned
            to each clip's valid codec frames; `"clip"` produces `(N, D)` clip-level vectors.
            Defaults to `"frame"`.
        clips_dir: Optional override for the audio clips root directory (defaults to the
            `clips_dir` recorded inside `latent_cache`).
        device: Torch device (`"auto"`, `"cuda"`, `"mps"`, or `"cpu"`).
        dtype: Storage dtype for `"frame"` caches (`"float16"` or `"float32"`). Clip caches
            always use `float32`. Defaults to `"float16"`.

    Returns:
        Path: Path to the written REPA embedding cache `.pt` file.
    """
    if mode not in ("frame", "clip"):
        raise ValueError(f"Unsupported mode={mode!r}. Expected 'frame' or 'clip'.")
    if dtype not in ("float16", "float32"):
        raise ValueError(f"Unsupported dtype={dtype!r}. Expected 'float16' or 'float32'.")

    latent_path = Path(latent_cache)
    cache = torch.load(latent_path, map_location="cpu", weights_only=True)
    if "paths" not in cache or "masks" not in cache:
        raise KeyError(
            f"Latent cache {latent_path} is missing 'paths' or 'masks'. "
            "Re-run `src/dataset/encode.py` first."
        )

    resolved_clips_dir = Path(clips_dir) if clips_dir is not None else Path(cache["clips_dir"])
    rel_paths: list[str] = list(cache["paths"])
    clip_ids: list[str] = list(cache.get("clip_ids", [Path(p).stem for p in rel_paths]))
    masks: torch.Tensor = cache["masks"]  # (N, max_frames)
    max_frames = int(cache["max_frames"])
    max_sec = float(cache.get("max_sec", max_frames * int(cache["codec_stride"]) / float(cache["codec_sr"])))
    max_samples_16k = int(round(max_sec * AVEX_SR))
    n_clips = len(rel_paths)

    if out_path is None:
        stem = latent_path.stem.replace("latents_", "")
        out_file = latent_path.parent / f"repa_{stem}_{mode}.pt"
    else:
        out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    dev = resolve_device(device)
    print(
        f"Building REPA cache | encoder={encoder} | mode={mode} | device={dev} | "
        f"clips={n_clips} | max_frames={max_frames}"
    )
    model = _load_avex_backbone(encoder, device=dev)
    beats_f_patches = _detect_beats_freq_patches(model) if mode == "frame" else None
    if mode == "frame" and beats_f_patches is not None:
        print(f"Detected 2D-patch BEATs encoder (F_patches={beats_f_patches}); pooling frequency patches -> 1D frames.")

    store_dtype = torch.float16 if (mode == "frame" and dtype == "float16") else torch.float32
    embeddings: Optional[torch.Tensor] = None

    for i, rel in enumerate(tqdm(rel_paths, desc=f"REPA ({encoder}, {mode})", unit="clip")):
        wav_path = Path(rel) if Path(rel).is_absolute() else (resolved_clips_dir / rel)
        wav, _ = load_audio(wav_path, target_sr=AVEX_SR, target_channels=1, ndim=1, device="cpu")
        if wav.numel() > max_samples_16k:
            wav = wav[:max_samples_16k]
        if wav.numel() < MIN_SAMPLES_16K:
            reps = int(math.ceil(MIN_SAMPLES_16K / max(1, wav.numel())))
            wav = wav.repeat(reps)[:MIN_SAMPLES_16K]
        wav_batch = wav.unsqueeze(0).to(dev)  # (1, N_16k)

        if mode == "frame":
            seq = _extract_temporal_sequence(model, wav_batch, beats_f_patches).float()  # (T_enc, D)
            d_emb = int(seq.shape[-1])
            if embeddings is None:
                embeddings = torch.zeros((n_clips, max_frames, d_emb), dtype=store_dtype)
            t_valid = max(1, min(max_frames, int(masks[i].sum().item())))
            if seq.shape[0] != t_valid:
                # Linearly interpolate along temporal axis to align 1-to-1 with codec latent frames
                seq_interp = F.interpolate(
                    seq.transpose(0, 1).unsqueeze(0),  # (1, D, T_enc)
                    size=t_valid,
                    mode="linear",
                    align_corners=False,
                ).squeeze(0).transpose(0, 1)  # (t_valid, D)
            else:
                seq_interp = seq
            embeddings[i, :t_valid] = seq_interp.to(device="cpu", dtype=store_dtype)
        else:
            vec = _extract_clip_embedding(model, wav_batch).float().cpu()  # (D,)
            d_emb = int(vec.shape[-1])
            if embeddings is None:
                embeddings = torch.zeros((n_clips, d_emb), dtype=torch.float32)
            embeddings[i] = vec

    assert embeddings is not None
    payload = {
        "encoder": encoder,
        "mode": mode,
        "embed_dim": int(embeddings.shape[-1]),
        "latent_cache": str(latent_path),
        "clips_dir": str(resolved_clips_dir),
        "max_frames": max_frames,
        "clip_ids": clip_ids,
        "embeddings": embeddings,
    }
    torch.save(payload, out_file)
    mb = out_file.stat().st_size / (1024 * 1024)
    print(f"Saved REPA cache -> {out_file} | shape={tuple(embeddings.shape)} ({embeddings.dtype}) | {mb:.1f} MB")
    return out_file


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute frozen AVEX/AVES REPA embeddings for a latent cache.")
    p.add_argument("--latent_cache", type=str, required=True, help="Path to latent cache .pt file.")
    p.add_argument("--out", type=str, default=None, help="Output .pt path (optional).")
    p.add_argument("--encoder", type=str, default=DEFAULT_ENCODER, help="AVEX encoder name.")
    p.add_argument("--mode", type=str, choices=("frame", "clip"), default="frame", help="Alignment mode.")
    p.add_argument("--clips_dir", type=str, default=None, help="Override clips_dir from latent cache.")
    p.add_argument("--device", type=str, default="auto", help="Torch device (auto/cuda/mps/cpu).")
    p.add_argument("--dtype", type=str, choices=("float16", "float32"), default="float16", help="Frame storage dtype.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    encode_repa_embeddings(
        latent_cache=args.latent_cache,
        out_path=args.out,
        encoder=args.encoder,
        mode=args.mode,
        clips_dir=args.clips_dir,
        device=args.device,
        dtype=args.dtype,
    )


if __name__ == "__main__":
    main()
