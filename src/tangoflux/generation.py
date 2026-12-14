"""Synthesis, zero-shot comparison, and AVEX/GMM evaluation helpers for TangoFlux.

Mirrors `src/dit/generation.py` (Hydra CLI, argparse CLI, and Python/Notebook API) so
`SmallAudioDiT`, zero-shot TangoFlux, and LoRA fine-tuned TangoFlux can be benchmarked
apples-to-apples on the exact same metrics.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from codec import AudioCodec, decode_latent, encode_audio, load_codec
from dit.generation import (
    _compute_latent_diversity,
    _compute_waveform_health,
    _normalized_entropy,
    _solver_nfe,
)
from utils.audio import load_audio, save_audio
from utils.labels import label_to_id
from utils.types import AudioInput, AudioTuple, ConfigSource, DeviceLike, PathLike
from utils.utils import load_config_section, pick_config, resolve_device

from .backbone import TangoFluxBackbone, load_pretrained_tangoflux
from .flow import sample_tangoflux_ode
from .model import TangoFluxLoRAModel, load_adapter_checkpoint
from .prompts import (
    DEFAULT_PROMPT_TEMPLATE,
    PromptEmbeddingCache,
    build_or_load_prompt_cache,
    encode_free_prompts,
    resolve_condition_ids,
)

_OOBLECK_SR = 44100
_OOBLECK_STRIDE = 2048
_OOBLECK_DLAT = 64
# Exact parameter count of default TangoFluxBackbone(TangoFluxConfig()):
# 516,695,616 (FluxTransformer2DModel) + 1,049,600 (fc) + 264,320 (duration_emebdder)
_DEFAULT_TANGOFLUX_BASE_PARAMS = 518_009_536

_CLI_FLAGS = {
    "--ckpt",
    "--zero_shot",
    "--repo_id",
    "--prompt_cache",
    "--prompt",
    "--out_dir",
    "--device",
    "--species",
    "--calltype",
    "--n_samples",
    "--duration",
    "--gen_frames",
    "--steps",
    "--solver",
    "--cfg_scale",
    "--cfg_species",
    "--cfg_call",
    "--source_wav",
    "--strength",
    "--seed",
    "--save_latents",
}


@dataclass
class LoadedTangoFlux:
    """Self-contained bundle holding a TangoFlux model (zero-shot or LoRA), prompt cache, and Oobleck codec."""

    name: str
    model: TangoFluxBackbone | TangoFluxLoRAModel
    prompt_cache: PromptEmbeddingCache
    codec: Optional[AudioCodec]
    ckpt_path: Optional[Path]
    repo_id: str
    zero_shot: bool
    codec_sr: int = _OOBLECK_SR
    codec_stride: int = _OOBLECK_STRIDE
    d_lat: int = _OOBLECK_DLAT
    max_frames: int = 216
    pad_to_max_seq_len: Optional[int] = None
    epoch: int = 0
    train_loss: float = float("nan")
    val_loss: float = float("nan")
    device: str = "cpu"

    @property
    def frame_rate(self) -> float:
        return float(self.codec_sr) / float(self.codec_stride)

    @property
    def max_duration_s(self) -> float:
        return float(self.max_frames) / self.frame_rate


def load_tangoflux_bundle(
    *,
    ckpt: Optional[PathLike] = None,
    zero_shot: bool = False,
    repo_id: str = "declare-lab/TangoFlux",
    local_dir: Optional[PathLike] = None,
    prompt_cache_path: PathLike = "data/latents/tangoflux_prompts_flan_t5.pt",
    use_ema: bool = True,
    load_oobleck_codec: bool = True,
    device: DeviceLike = "auto",
    name: Optional[str] = None,
) -> LoadedTangoFlux:
    """Load a reusable `LoadedTangoFlux` bundle for either zero-shot or LoRA evaluation."""
    dev = resolve_device(str(device))
    ckpt_meta: dict[str, Any] = {}
    ckpt_p: Optional[Path] = None

    if not zero_shot and ckpt is not None:
        ckpt_p = Path(ckpt)
        ckpt_meta = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        resolved_repo = str(ckpt_meta.get("repo_id", repo_id))
    else:
        resolved_repo = repo_id

    backbone = load_pretrained_tangoflux(
        repo_id=resolved_repo,
        device=dev,
        dtype=torch.float32,
        local_dir=local_dir,
        strict=True,
    )

    if not zero_shot and ckpt_p is not None:
        model: TangoFluxBackbone | TangoFluxLoRAModel
        model, ckpt_meta = load_adapter_checkpoint(backbone, ckpt_p, use_ema=use_ema)
        model = model.to(dev).eval()
        resolved_name = name or ckpt_p.stem
    else:
        model = backbone.eval()
        resolved_name = name or "tangoflux_zero_shot"

    p_cache_path = ckpt_meta.get("prompt_cache_path", prompt_cache_path)
    p_cache = build_or_load_prompt_cache(
        cache_path=p_cache_path,
        text_encoder_name=str(ckpt_meta.get("text_encoder_name", "google/flan-t5-large")),
        template=str(ckpt_meta.get("prompt_template", DEFAULT_PROMPT_TEMPLATE)),
        max_text_seq_len=int(ckpt_meta.get("max_text_seq_len", 64)),
        species_map=ckpt_meta.get("species_map", None),
        device=dev,
    ).to(dev, dtype=torch.float32)

    codec_obj = None
    if load_oobleck_codec:
        codec_kwargs = dict(ckpt_meta.get("codec_kwargs", {}))
        codec_obj = load_codec("oobleck", device=dev, **codec_kwargs)

    return LoadedTangoFlux(
        name=resolved_name,
        model=model,
        prompt_cache=p_cache,
        codec=codec_obj,
        ckpt_path=ckpt_p,
        repo_id=resolved_repo,
        zero_shot=zero_shot or ckpt_p is None,
        codec_sr=int(ckpt_meta.get("codec_sr", _OOBLECK_SR)),
        codec_stride=int(ckpt_meta.get("codec_stride", _OOBLECK_STRIDE)),
        d_lat=int(backbone.in_channels),
        max_frames=int(ckpt_meta.get("max_frames", 216)),
        pad_to_max_seq_len=ckpt_meta.get("pad_to_max_seq_len", None),
        epoch=int(ckpt_meta.get("epoch", 0)),
        train_loss=float(ckpt_meta.get("loss", float("nan"))),
        val_loss=float(ckpt_meta.get("val_loss", float("nan"))),
        device=dev,
    )


def discover_tangoflux_checkpoints(
    roots: Optional[PathLike | Sequence[PathLike]] = None,
    *,
    include_snapshots: bool = False,
) -> list[dict[str, Any]]:
    """Scan one or more output directories (e.g., `out/tangoflux*`) for TangoFlux `.pt` checkpoints.

    Supports both LoRA adapter checkpoints and full fine-tuning checkpoints (`full_finetune=True`).

    Args:
        roots: Directory path or sequence of directories to scan. When `None`, scans all
            `out/tangoflux*` directories under the current working directory.
        include_snapshots: Whether to also scan `<root>/checkpoints/*.pt`. Defaults to `False`.

    Returns:
        list[dict[str, Any]]: Metadata rows suitable for `pd.DataFrame(...)`.
    """
    if roots is None:
        root_list = sorted(p for p in Path("out").glob("tangoflux*") if p.is_dir())
    elif isinstance(roots, (str, Path)):
        root_list = [Path(roots)]
    else:
        root_list = [Path(r) for r in roots]

    seen: set[Path] = set()
    ckpt_files: list[tuple[Path, Path]] = []
    for root_path in root_list:
        if not root_path.exists():
            continue
        candidates = sorted(root_path.glob("*.pt"))
        if include_snapshots and (root_path / "checkpoints").is_dir():
            candidates += sorted((root_path / "checkpoints").glob("*.pt"))
        for p in candidates:
            resolved = p.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            ckpt_files.append((root_path, p))

    rows: list[dict[str, Any]] = []
    for root_path, p in ckpt_files:
        try:
            meta = torch.load(p, map_location="cpu", weights_only=True)
            if not isinstance(meta, dict) or "adapter_config" not in meta:
                continue
            acfg = dict(meta.get("adapter_config", {}))
            role = "last" if p.stem.endswith("_last") else ("snapshot" if "_ep" in p.stem else "best")
            trainable_sd = meta.get("trainable") or meta.get("ema") or {}
            lora_params = sum(int(t.numel()) for k, t in trainable_sd.items() if "lora_" in k)
            transformer_params = sum(
                int(t.numel())
                for k, t in trainable_sd.items()
                if k.startswith("backbone.transformer.") and "lora_" not in k
            )
            fc_params = sum(int(t.numel()) for k, t in trainable_sd.items() if k.startswith("backbone.fc."))
            class_adapter_params = sum(
                int(t.numel()) for k, t in trainable_sd.items() if k.startswith("class_adapter.")
            )
            trainable_params = sum(int(t.numel()) for t in trainable_sd.values())
            full_ft = bool(acfg.get("full_finetune", False))
            base_params = _DEFAULT_TANGOFLUX_BASE_PARAMS
            total_params = (
                base_params + class_adapter_params
                if full_ft
                else base_params + lora_params + class_adapter_params
            )
            trainable_pct = round(100.0 * trainable_params / max(1, total_params), 2)
            rows.append(
                {
                    "run_dir": str(root_path),
                    "run_name": root_path.name,
                    "path": str(p),
                    "role": role,
                    "epoch": int(meta.get("epoch", -1)),
                    "train_loss": round(float(meta.get("loss", float("nan"))), 4),
                    "val_loss": round(float(meta.get("val_loss", float("nan"))), 4),
                    "full_finetune": full_ft,
                    "lora_r": int(acfg.get("lora_r", 0) or 0),
                    "class_residuals": bool(acfg.get("use_class_residuals", False)),
                    "class_tokens": bool(acfg.get("use_class_tokens", False)),
                    "total_params": total_params,
                    "trainable_params": trainable_params,
                    "trainable_pct": trainable_pct,
                    "lora_params": lora_params,
                    "transformer_params": transformer_params,
                    "fc_params": fc_params,
                    "class_adapter_params": class_adapter_params,
                    "max_frames": int(meta.get("max_frames", -1)),
                    "size_MB": round(p.stat().st_size / (1024 ** 2), 1),
                    "has_ema": "ema" in meta,
                }
            )
        except Exception as exc:
            print(f"Skipped {p}: {exc}")

    return rows


@torch.no_grad()
def generate_latents(
    cfg: Optional[ConfigSource] = None,
    *,
    bundle: Optional[LoadedTangoFlux] = None,
    model: Optional[TangoFluxBackbone | TangoFluxLoRAModel] = None,
    prompt_cache: Optional[PromptEmbeddingCache] = None,
    codec: Optional[AudioCodec] = None,
    ckpt: Optional[PathLike] = None,
    zero_shot: Optional[bool] = None,
    repo_id: Optional[str] = None,
    prompt_cache_path: Optional[PathLike] = None,
    device: Optional[str] = None,
    species: Optional[str] = None,
    calltype: Optional[str] = None,
    prompt: Optional[str] = None,
    n_samples: Optional[int] = None,
    duration: Optional[float] = None,
    gen_frames: Optional[int] = None,
    steps: Optional[int] = None,
    solver: Optional[str] = None,
    cfg_scale: Optional[float] = None,
    cfg_species: Optional[float] = None,
    cfg_call: Optional[float] = None,
    source_wav: Optional[AudioInput] = None,
    strength: Optional[float] = None,
    seed: Optional[int] = None,
    out_latents: Optional[PathLike] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Generate raw Oobleck latents `(N, T_lat, 64)` with zero-shot or LoRA TangoFlux."""
    gen_cfg, loaded = load_config_section(cfg, section="generation")
    model_cfg_section, _ = load_config_section(cfg, section="model")
    prompts_cfg_section, _ = load_config_section(cfg, section="prompts")
    cfg_device = (
        loaded.get("device", gen_cfg.get("device", None)) if loaded is not None else None
    )

    resolved_device = resolve_device(
        device or (bundle.device if bundle is not None else None) or cfg_device or "auto"
    )
    resolved_zero_shot = bool(pick_config(zero_shot, gen_cfg, "zero_shot", False))
    resolved_ckpt = pick_config(ckpt, gen_cfg, "ckpt", None)
    resolved_repo_id = str(
        pick_config(
            repo_id,
            model_cfg_section,
            "repo_id",
            bundle.repo_id if bundle is not None else "declare-lab/TangoFlux",
        )
    )
    resolved_species = str(pick_config(species, gen_cfg, "species", "Diana"))
    resolved_calltype = str(pick_config(calltype, gen_cfg, "calltype", "Alarm"))
    resolved_n_samples = int(pick_config(n_samples, gen_cfg, "n_samples", 4))
    resolved_duration = float(pick_config(duration, gen_cfg, "duration", 3.0))
    resolved_gen_frames_raw = pick_config(gen_frames, gen_cfg, "gen_frames", None)
    resolved_steps = int(pick_config(steps, gen_cfg, "steps", 40))
    resolved_solver = str(pick_config(solver, gen_cfg, "solver", "euler"))
    resolved_cfg_scale = float(pick_config(cfg_scale, gen_cfg, "cfg_scale", 3.5))
    resolved_cfg_species_raw = pick_config(cfg_species, gen_cfg, "cfg_species", None)
    resolved_cfg_call_raw = pick_config(cfg_call, gen_cfg, "cfg_call", None)
    resolved_cfg_species = (
        float(resolved_cfg_species_raw) if resolved_cfg_species_raw is not None else None
    )
    resolved_cfg_call = (
        float(resolved_cfg_call_raw) if resolved_cfg_call_raw is not None else None
    )
    resolved_source_wav = pick_config(source_wav, gen_cfg, "source_wav", None)
    resolved_strength = float(pick_config(strength, gen_cfg, "strength", 0.6))
    resolved_seed_raw = pick_config(seed, gen_cfg, "seed", None)
    resolved_seed = int(resolved_seed_raw) if resolved_seed_raw is not None else None

    if bundle is not None:
        mdl = model if model is not None else bundle.model
        p_cache = prompt_cache if prompt_cache is not None else bundle.prompt_cache
        resolved_codec = codec if codec is not None else bundle.codec
        sr = bundle.codec_sr
        stride = bundle.codec_stride
        d_lat = bundle.d_lat
        pad_seq = bundle.pad_to_max_seq_len
    elif model is not None:
        mdl = model.to(resolved_device).eval()
        p_cache = prompt_cache
        resolved_codec = codec
        sr = codec.sample_rate if codec is not None else _OOBLECK_SR
        stride = codec.stride if codec is not None else _OOBLECK_STRIDE
        d_lat = int(
            mdl.backbone.in_channels if isinstance(mdl, TangoFluxLoRAModel) else mdl.in_channels
        )
        pad_seq = None
    else:
        resolved_prompt_cache_path = pick_config(
            prompt_cache_path,
            prompts_cfg_section,
            "cache",
            "data/latents/tangoflux_prompts_flan_t5.pt",
        )
        loaded_bundle = load_tangoflux_bundle(
            ckpt=None if resolved_zero_shot else resolved_ckpt,
            zero_shot=resolved_zero_shot or resolved_ckpt is None,
            repo_id=resolved_repo_id,
            prompt_cache_path=resolved_prompt_cache_path,
            load_oobleck_codec=resolved_source_wav is not None,
            device=resolved_device,
        )
        mdl = loaded_bundle.model
        p_cache = loaded_bundle.prompt_cache
        resolved_codec = codec if codec is not None else loaded_bundle.codec
        sr = loaded_bundle.codec_sr
        stride = loaded_bundle.codec_stride
        d_lat = loaded_bundle.d_lat
        pad_seq = loaded_bundle.pad_to_max_seq_len

    # Optional SDEdit source latent encoding
    x_source = None
    if resolved_source_wav is not None:
        if resolved_codec is None:
            resolved_codec = load_codec("oobleck", device=resolved_device)
        wav_src, _ = load_audio(
            resolved_source_wav, target_sr=resolved_codec.sample_rate, target_channels=1, ndim=2
        )
        z_src = encode_audio(resolved_codec, (wav_src, resolved_codec.sample_rate)).squeeze(0)
        x_source = z_src.unsqueeze(0).expand(resolved_n_samples, -1, -1).contiguous().to(resolved_device)
        n_frames = x_source.shape[1]
        resolved_duration = float(wav_src.shape[-1]) / float(resolved_codec.sample_rate)
    elif resolved_gen_frames_raw is not None:
        n_frames = int(resolved_gen_frames_raw)
    elif pad_seq is not None:
        n_frames = int(pad_seq)
    else:
        n_frames = max(1, math.ceil(resolved_duration * sr / stride))

    if prompt is not None:
        # Free-text prompt path (e.g., zero-shot custom prompt verification)
        text_enc_name = str(
            prompts_cfg_section.get("text_encoder_name", "google/flan-t5-large")
        )
        max_txt_len = int(prompts_cfg_section.get("max_text_seq_len", 64))
        cond_h, cond_m = encode_free_prompts(
            [prompt, ""],
            text_encoder_name=text_enc_name,
            max_text_seq_len=max_txt_len,
            device=resolved_device,
        )
        z = sample_tangoflux_ode(
            mdl,
            shape=(resolved_n_samples, n_frames, d_lat),
            duration=resolved_duration,
            encoder_hidden_states=cond_h[0:1],
            boolean_encoder_mask=cond_m[0:1],
            uncond_hidden_states=cond_h[1:2],
            uncond_mask=cond_m[1:2],
            steps=resolved_steps,
            solver=resolved_solver,
            cfg_scale=resolved_cfg_scale,
            x_source=x_source,
            strength=resolved_strength,
            seed=resolved_seed,
            device=resolved_device,
        )
    else:
        if p_cache is None:
            raise ValueError(
                "A `prompt_cache` is required when generating from `(species, calltype)` "
                "without an explicit free-text `prompt`."
            )
        p_cache.to(resolved_device, dtype=torch.float32)
        sp_id, ct_id = resolve_condition_ids(
            resolved_species,
            resolved_calltype,
            n_species=p_cache.n_species,
            n_calls=p_cache.n_calls,
        )
        sp_t = torch.full((resolved_n_samples,), sp_id, dtype=torch.long, device=resolved_device)
        ct_t = torch.full((resolved_n_samples,), ct_id, dtype=torch.long, device=resolved_device)
        z = sample_tangoflux_ode(
            mdl,
            shape=(resolved_n_samples, n_frames, d_lat),
            duration=resolved_duration,
            species=sp_t,
            calltype=ct_t,
            prompt_cache=p_cache,
            steps=resolved_steps,
            solver=resolved_solver,
            cfg_scale=resolved_cfg_scale,
            cfg_species=resolved_cfg_species,
            cfg_call=resolved_cfg_call,
            x_source=x_source,
            strength=resolved_strength,
            seed=resolved_seed,
            device=resolved_device,
        )

    z_cpu = z.detach().cpu()

    if out_latents is not None:
        out_lat_path = Path(out_latents)
        out_lat_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "codec": "oobleck",
                "codec_sr": sr,
                "codec_stride": stride,
                "latents": z_cpu,
                "species": resolved_species,
                "calltype": resolved_calltype,
                "prompt": prompt,
                "duration": resolved_duration,
                "gen_frames": n_frames,
            },
            out_lat_path,
        )

    meta: dict[str, Any] = {
        "codec": "oobleck",
        "codec_sr": sr,
        "codec_stride": stride,
        "species": resolved_species,
        "calltype": resolved_calltype,
        "prompt": prompt,
        "duration": resolved_duration,
        "gen_frames": n_frames,
        "source_wav": resolved_source_wav,
        "strength": resolved_strength,
        "n_samples": resolved_n_samples,
        "device": resolved_device,
        "_codec_obj": resolved_codec,
    }
    return z_cpu, meta


@torch.no_grad()
def synth(
    cfg: Optional[ConfigSource] = None,
    *,
    bundle: Optional[LoadedTangoFlux] = None,
    model: Optional[TangoFluxBackbone | TangoFluxLoRAModel] = None,
    prompt_cache: Optional[PromptEmbeddingCache] = None,
    codec: Optional[AudioCodec] = None,
    ckpt: Optional[PathLike] = None,
    zero_shot: Optional[bool] = None,
    repo_id: Optional[str] = None,
    prompt_cache_path: Optional[PathLike] = None,
    out_dir: Optional[PathLike] = "out/tangoflux/audio_out",
    device: Optional[str] = None,
    species: Optional[str] = None,
    calltype: Optional[str] = None,
    prompt: Optional[str] = None,
    n_samples: Optional[int] = None,
    duration: Optional[float] = None,
    gen_frames: Optional[int] = None,
    trim_to_duration: bool = True,
    steps: Optional[int] = None,
    solver: Optional[str] = None,
    cfg_scale: Optional[float] = None,
    cfg_species: Optional[float] = None,
    cfg_call: Optional[float] = None,
    source_wav: Optional[AudioInput] = None,
    strength: Optional[float] = None,
    seed: Optional[int] = None,
    save_latents: bool = False,
) -> tuple[AudioTuple, list[Path]]:
    """Generate and decode primate call `.wav` clips using TangoFlux + OobleckCodec."""
    gen_cfg, _ = load_config_section(cfg, section="generation")
    resolved_out_dir = (
        out_dir
        if cfg is None
        else (out_dir if out_dir != "out/tangoflux/audio_out" else gen_cfg.get("out_dir", out_dir))
    )

    z, meta = generate_latents(
        cfg=cfg,
        bundle=bundle,
        model=model,
        prompt_cache=prompt_cache,
        codec=codec,
        ckpt=ckpt,
        zero_shot=zero_shot,
        repo_id=repo_id,
        prompt_cache_path=prompt_cache_path,
        device=device,
        species=species,
        calltype=calltype,
        prompt=prompt,
        n_samples=n_samples,
        duration=duration,
        gen_frames=gen_frames,
        steps=steps,
        solver=solver,
        cfg_scale=cfg_scale,
        cfg_species=cfg_species,
        cfg_call=cfg_call,
        source_wav=source_wav,
        strength=strength,
        seed=seed,
    )

    resolved_codec = meta["_codec_obj"]
    if resolved_codec is None:
        resolved_codec = load_codec("oobleck", device=meta["device"])

    z_decode = z
    if trim_to_duration:
        valid_frames = max(
            1,
            min(z.shape[1], math.ceil(meta["duration"] * meta["codec_sr"] / meta["codec_stride"])),
        )
        z_decode = z[:, :valid_frames, :]

    wavs, sr = decode_latent(resolved_codec, z_decode.to(meta["device"]), mono=True)
    wavs = wavs.cpu()  # (N, 1, T_wav)
    if trim_to_duration:
        target_samples = max(1, int(round(meta["duration"] * sr)))
        wavs = wavs[..., :target_samples]

    saved_paths: list[Path] = []
    if resolved_out_dir is not None:
        out_path_dir = Path(resolved_out_dir)
        out_path_dir.mkdir(parents=True, exist_ok=True)
        safe_ct = str(meta["calltype"]).replace(" ", "_")
        tag = f"{meta['species']}_{safe_ct}"
        if meta["source_wav"] is not None:
            src_name = (
                Path(meta["source_wav"]).stem
                if isinstance(meta["source_wav"], (str, Path))
                else "audio"
            )
            tag = f"edit_{src_name}_to_{tag}_s{meta['strength']:.2f}"
        for i in range(meta["n_samples"]):
            out_path = out_path_dir / f"{tag}_{i:02d}.wav"
            save_audio(out_path, (wavs[i], sr))
            saved_paths.append(out_path)
        if save_latents:
            lat_path = out_path_dir / f"{tag}_latents.pt"
            torch.save(
                {
                    "codec": "oobleck",
                    "codec_sr": sr,
                    "codec_stride": resolved_codec.stride,
                    "latents": z,
                    "species": meta["species"],
                    "calltype": meta["calltype"],
                    "duration": meta["duration"],
                },
                lat_path,
            )
        print(
            f"Generated {meta['n_samples']} clips in {out_path_dir} "
            f"(TangoFlux + oobleck, sr={sr} Hz, duration={wavs.shape[-1] / sr:.2f}s)"
        )
    return (wavs, sr), saved_paths


@torch.no_grad()
def evaluate_generation(
    species: str,
    calltype: str,
    *,
    bundle: LoadedTangoFlux,
    classifiers: Optional[Mapping[str, Any]] = None,
    device: Optional[str] = None,
    n_samples: int = 4,
    duration: Optional[float] = None,
    pair_median_dur: Optional[Mapping[tuple[str, str], float]] = None,
    gen_frames: Optional[int] = None,
    steps: int = 40,
    solver: str = "euler",
    cfg_scale: float = 3.5,
    cfg_species: Optional[float] = None,
    cfg_call: Optional[float] = None,
    seed: Optional[int] = 42,
    source_wav: Optional[AudioInput] = None,
    strength: float = 0.6,
    model_name: Optional[str] = None,
) -> tuple[torch.Tensor, int, torch.Tensor, dict[str, Any]]:
    """Generate TangoFlux clips, score with AVEX, and return metrics matching `dit.generation`."""
    from eval.classification import load_avex_classifier_dict, paired_avex

    if bundle.codec is None:
        raise ValueError("`bundle.codec` (OobleckCodec) is required to decode waveforms for AVEX.")

    dev = resolve_device(device or bundle.device)
    if classifiers is None:
        classifiers = load_avex_classifier_dict(device=dev)

    if duration is not None:
        dur = float(duration)
    elif pair_median_dur is not None:
        dur = float(pair_median_dur.get((species, calltype), 2.5))
    else:
        dur = 2.5

    t0 = time.perf_counter()
    z, meta = generate_latents(
        bundle=bundle,
        device=dev,
        species=species,
        calltype=calltype,
        n_samples=n_samples,
        duration=dur,
        gen_frames=gen_frames,
        steps=steps,
        solver=solver,
        cfg_scale=cfg_scale,
        cfg_species=cfg_species,
        cfg_call=cfg_call,
        source_wav=source_wav,
        strength=strength,
        seed=seed,
    )
    valid_frames = max(
        1,
        min(z.shape[1], math.ceil(meta["duration"] * meta["codec_sr"] / meta["codec_stride"])),
    )
    z_valid = z[:, :valid_frames, :]
    wavs, sr = decode_latent(bundle.codec, z_valid.to(dev), mono=True)
    target_samples = max(1, int(round(meta["duration"] * sr)))
    wavs = wavs.cpu()[..., :target_samples]  # (N, 1, T)
    elapsed = time.perf_counter() - t0

    clips_list = [(wavs[i], sr) for i in range(n_samples)]
    avex = paired_avex(audio=clips_list, classifiers=classifiers, device=dev)
    sp_probs, sp_pred, _ = avex["species"]
    ct_probs, ct_pred, _ = avex["calltype"]

    sp_tgt = int(label_to_id(species, "species"))
    ct_tgt = int(label_to_id(calltype, "calltype"))
    sp_p = sp_probs[:, sp_tgt]
    ct_p = ct_probs[:, ct_tgt]
    joint_p = sp_p * ct_p

    wav_health = _compute_waveform_health(wavs)
    actual_dur = float(wavs.shape[-1]) / float(sr)

    metrics: dict[str, Any] = {
        "model_name": model_name or bundle.name,
        "codec": "oobleck",
        "weight_key": "zero_shot" if bundle.zero_shot else "ema",
        "species": species,
        "calltype": calltype,
        "n_samples": n_samples,
        "duration_s": round(actual_dur, 3),
        "steps": steps,
        "solver": solver,
        "nfe": _solver_nfe(steps, solver),
        "cfg_scale": cfg_scale,
        "cfg_species": cfg_species if cfg_species is not None else cfg_scale,
        "cfg_call": cfg_call if cfg_call is not None else cfg_scale,
        "species_acc": float(np.mean(sp_pred == sp_tgt)),
        "calltype_acc": float(np.mean(ct_pred == ct_tgt)),
        "joint_acc": float(np.mean((sp_pred == sp_tgt) & (ct_pred == ct_tgt))),
        "mean_species_p": float(np.mean(sp_p)),
        "mean_calltype_p": float(np.mean(ct_p)),
        "mean_joint_p": float(np.mean(joint_p)),
        "species_entropy": _normalized_entropy(sp_probs),
        "calltype_entropy": _normalized_entropy(ct_probs),
        "latent_diversity": _compute_latent_diversity(z_valid),
        **wav_health,
        "sec_per_clip": float(elapsed / max(1, n_samples)),
    }
    return wavs, sr, z_valid, metrics


def benchmark_model_pairs(
    bundles: Mapping[str, LoadedTangoFlux],
    pairs: Sequence[tuple[str, str]],
    *,
    classifiers: Mapping[str, Any],
    pair_median_dur: Optional[Mapping[tuple[str, str], float]] = None,
    n_samples: int = 4,
    steps: int = 40,
    solver: str = "euler",
    cfg_scale: float = 3.5,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str], tuple[torch.Tensor, int]]]:
    """Benchmark one or more `LoadedTangoFlux` bundles across `(species, calltype)` pairs."""
    rows: list[dict[str, Any]] = []
    audio_bank: dict[tuple[str, str, str], tuple[torch.Tensor, int]] = {}
    for m_name, bundle in bundles.items():
        for sp, ct in pairs:
            wavs, sr, _, metrics = evaluate_generation(
                sp,
                ct,
                bundle=bundle,
                classifiers=classifiers,
                n_samples=n_samples,
                pair_median_dur=pair_median_dur,
                steps=steps,
                solver=solver,
                cfg_scale=cfg_scale,
                seed=seed,
                model_name=m_name,
            )
            rows.append(metrics)
            audio_bank[(m_name, sp, ct)] = (wavs, sr)
    return rows, audio_bank


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Synthesize primate vocalizations with TangoFlux")
    p.add_argument("--ckpt", type=str, default=None, help="Path to saved LoRA adapter .pt checkpoint")
    p.add_argument("--zero_shot", action="store_true", help="Run pretrained base TangoFlux without LoRA")
    p.add_argument("--repo_id", type=str, default="declare-lab/TangoFlux")
    p.add_argument("--prompt_cache", type=str, default="data/latents/tangoflux_prompts_flan_t5.pt")
    p.add_argument("--prompt", type=str, default=None, help="Optional free-text prompt override")
    p.add_argument("--out_dir", type=str, default="out/tangoflux/audio_out")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--species", type=str, default="Diana")
    p.add_argument("--calltype", type=str, default="Alarm")
    p.add_argument("--n_samples", type=int, default=4)
    p.add_argument("--duration", type=float, default=3.0)
    p.add_argument("--gen_frames", type=int, default=None)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--solver", type=str, default="euler", choices=["euler", "midpoint"])
    p.add_argument("--cfg_scale", type=float, default=3.5)
    p.add_argument("--cfg_species", type=float, default=None)
    p.add_argument("--cfg_call", type=float, default=None)
    p.add_argument("--source_wav", type=str, default=None)
    p.add_argument("--strength", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--save_latents", action="store_true")
    return p


_CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "configs" / "tangoflux")


@hydra.main(version_base=None, config_path=_CONFIG_DIR, config_name="tangoflux_base")
def _hydra_main(cfg: DictConfig) -> None:
    synth(cfg)


def _uses_argparse_cli(argv: list[str]) -> bool:
    return any(arg.split("=")[0] in _CLI_FLAGS or arg in ("-h", "--help") for arg in argv)


if __name__ == "__main__":
    if _uses_argparse_cli(sys.argv[1:]):
        args = _build_arg_parser().parse_args()
        synth(
            ckpt=args.ckpt,
            zero_shot=args.zero_shot,
            repo_id=args.repo_id,
            prompt_cache_path=args.prompt_cache,
            out_dir=args.out_dir,
            device=args.device,
            species=args.species,
            calltype=args.calltype,
            prompt=args.prompt,
            n_samples=args.n_samples,
            duration=args.duration,
            gen_frames=args.gen_frames,
            steps=args.steps,
            solver=args.solver,
            cfg_scale=args.cfg_scale,
            cfg_species=args.cfg_species,
            cfg_call=args.cfg_call,
            source_wav=args.source_wav,
            strength=args.strength,
            seed=args.seed,
            save_latents=args.save_latents,
        )
    else:
        _hydra_main()
