"""Smoke tests for shared `utils.labels` and `utils.audio` helpers."""

from pathlib import Path

import numpy as np
import torch

from utils.audio import (
    apply_cosine_edge_fade,
    get_audio_info,
    load_audio,
    peak_normalize,
    prepare_waveform,
    save_audio,
)
from utils.labels import get_label_names, id_to_label, label_to_id, normalize_task


def test_label_roundtrip_all_tasks():
    assert normalize_task("species") == "species"
    assert normalize_task(("species", "calltype")) == "both"

    sp_names = get_label_names("species")
    ct_names = get_label_names("calltype")
    assert len(sp_names) >= 2 and len(ct_names) >= 2

    sp_id = label_to_id(sp_names[0], task="species")
    assert id_to_label(sp_id, task="species") == sp_names[0]

    ct_id = label_to_id(ct_names[0], task="calltype")
    assert id_to_label(ct_id, task="calltype") == ct_names[0]

    pair = (sp_names[0], ct_names[0])
    pair_ids = label_to_id(pair, task="both")
    assert pair_ids == (sp_id, ct_id)
    assert id_to_label(pair_ids, task="both") == pair


def test_audio_io_and_processing_roundtrip(tmp_path: Path):
    sr = 16000
    t = np.linspace(0.0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
    wav = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)

    faded = apply_cosine_edge_fade(
        wav.copy(),
        sr=sr,
        call_start=int(0.15 * sr),
        call_end=int(0.35 * sr),
        fade_sec=0.05,
        core_pad_sec=0.05,
    )
    assert abs(float(faded[0])) < 1e-5
    assert abs(float(faded[-1])) < 1e-5

    normed = peak_normalize(faded, peak=0.9)
    assert normed is not None
    assert np.isclose(np.max(np.abs(normed)), 0.9, atol=1e-4)

    wav_path = tmp_path / "tone.wav"
    save_audio(wav_path, normed, sr)
    info_sr, info_frames = get_audio_info(wav_path)
    assert info_sr == sr
    assert info_frames == len(normed)

    loaded, loaded_sr = load_audio(wav_path, target_sr=sr, target_channels=1, ndim=1)
    assert loaded_sr == sr
    assert isinstance(loaded, torch.Tensor)
    assert loaded.shape == (len(normed),)

    batched, out_sr = prepare_waveform(loaded, sr=sr, target_sr=sr, target_channels=1, ndim=3)
    assert out_sr == sr
    assert batched.shape == (1, 1, len(normed))
