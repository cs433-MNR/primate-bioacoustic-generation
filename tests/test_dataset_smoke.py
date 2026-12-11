"""Smoke tests for `dataset.split` and `dataset.latent_dataset`."""

import csv
from collections import defaultdict
from pathlib import Path

import torch

from dataset.latent_dataset import (
    CachedLatentDataset,
    make_balanced_loader,
    make_eval_loader,
)
from dataset.split import (
    EXCLUDED_SPLIT,
    SPLIT_TO_ID,
    VALID_SPLITS,
    apply_split_manifest,
    assign_splits,
    compute_manifest_sha256,
    export_split_manifest,
)


def _make_synthetic_rows():
    rows = []
    idx = 0
    for sp, ct, n_groups in [
        ("Diana", "Alarm", 10),
        ("Badius", "Copulation", 8),
        ("Polykomus", "Alarm", 6),
        ("Petaurista", "Contact", 2),
    ]:
        for g in range(n_groups):
            src = f"{sp}_{ct}_rec{g}.wav"
            for k in range(3):
                rows.append(
                    {
                        "clip_id": f"clip_{idx:04d}",
                        "path": f"clips/clip_{idx:04d}.wav",
                        "species": sp,
                        "calltype": ct,
                        "source_file": src,
                    }
                )
                idx += 1
    return rows


def test_assign_splits_no_leakage_and_exclusions():
    rows = _make_synthetic_rows()
    splits = assign_splits(
        rows,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
        group_by_source=True,
        group_col="source_file",
        exclude_pairs=[("Petaurista", "Contact")],
        n_restarts=4,
        local_search=True,
    )
    assert len(splits) == len(rows)

    # Excluded pair is marked excluded
    for row, sp in zip(rows, splits):
        if (row["species"], row["calltype"]) == ("Petaurista", "Contact"):
            assert sp == EXCLUDED_SPLIT
        else:
            assert sp in VALID_SPLITS

    # Zero source_file leakage across train/val/test
    group_splits = defaultdict(set)
    for row, sp in zip(rows, splits):
        if sp in VALID_SPLITS:
            group_splits[row["source_file"]].add(sp)
    assert all(len(s) == 1 for s in group_splits.values())

    # Deterministic given fixed seed
    splits_repeat = assign_splits(
        rows,
        seed=42,
        group_by_source=True,
        group_col="source_file",
        exclude_pairs=[("Petaurista", "Contact")],
        n_restarts=4,
        local_search=True,
    )
    assert splits == splits_repeat


def test_manifest_export_apply_and_checksum(tmp_path: Path):
    rows = _make_synthetic_rows()
    splits = assign_splits(
        rows,
        seed=42,
        group_by_source=True,
        group_col="source_file",
        exclude_pairs=[("Petaurista", "Contact")],
        n_restarts=2,
    )
    fieldnames = ["clip_id", "path", "species", "calltype", "source_file", "split"]
    src_csv = tmp_path / "src_index.csv"
    with open(src_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        w.writeheader()
        for r, s in zip(rows, splits):
            w.writerow({**r, "split": s})

    manifest = tmp_path / "canonical_splits.csv"
    _, digest = export_split_manifest(src_csv, manifest)
    assert len(digest) == 64
    assert compute_manifest_sha256(manifest) == digest

    # Apply manifest to a reversed target CSV without split column
    tgt_csv = tmp_path / "target_index.csv"
    with open(tgt_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames[:-1], delimiter=";")
        w.writeheader()
        for r in reversed(rows):
            w.writerow(r)

    apply_split_manifest(manifest, tgt_csv)
    with open(tgt_csv, newline="") as f:
        synced_splits = [row["split"] for row in csv.DictReader(f, delimiter=";")]
    assert synced_splits == list(reversed(splits))


def test_cached_latent_dataset_and_loaders(tmp_path: Path):
    n_clips, max_frames, d_lat = 24, 12, 8
    gen = torch.Generator().manual_seed(0)
    latents = torch.randn(n_clips, max_frames, d_lat, generator=gen)
    masks = torch.ones(n_clips, max_frames, dtype=torch.bool)
    masks[:, -2:] = False

    # 18 clips of pair (0, 0), 4 clips of pair (1, 1), 2 rare clips of pair (2, 2)
    species = torch.tensor([0] * 18 + [1] * 4 + [2] * 2, dtype=torch.long)
    calltypes = torch.tensor([0] * 18 + [1] * 4 + [2] * 2, dtype=torch.long)
    splits = torch.tensor(
        [SPLIT_TO_ID["train"]] * 14
        + [SPLIT_TO_ID["val"]] * 4
        + [SPLIT_TO_ID["train"]] * 3
        + [SPLIT_TO_ID["val"]] * 1
        + [SPLIT_TO_ID["train"]] * 2,
        dtype=torch.long,
    )

    cache_path = tmp_path / "latents_dummy.pt"
    torch.save(
        {
            "codec": "dummy",
            "codec_sr": 16000,
            "codec_stride": 320,
            "codec_kwargs": {},
            "max_frames": max_frames,
            "mean": latents.mean(dim=(0, 1)),
            "std": latents.std(dim=(0, 1)).clamp(min=1e-6),
            "latents": latents,
            "masks": masks,
            "species": species,
            "calltypes": calltypes,
            "splits": splits,
        },
        cache_path,
    )

    train_ds = CachedLatentDataset(cache_path, split="train", min_pair_count=3)
    val_ds = CachedLatentDataset(cache_path, split="val", min_pair_count=3)
    assert train_ds.excluded_pairs == [(2, 2)]
    assert len(train_ds) == 17
    assert len(val_ds) == 5
    assert train_ds.median_frames_for_pair(0, 0) == max_frames - 2

    bal_loader = make_balanced_loader(train_ds, batch_size=4, num_workers=0, pin_memory=False)
    eval_loader = make_eval_loader(val_ds, batch_size=4, num_workers=0, pin_memory=False)

    bx, bsp, bct, bmask = next(iter(bal_loader))
    assert bx.shape == (4, max_frames, d_lat)
    assert bsp.shape == (4,) and bct.shape == (4,)
    assert bmask.shape == (4, max_frames)

    total_val = sum(x.shape[0] for x, _, _, _ in eval_loader)
    assert total_val == len(val_ds)

    # Raw (unnormalized) latents + duration fallback (cache without orig_num_samples)
    raw_fallback_ds = CachedLatentDataset(
        cache_path, split="train", min_pair_count=3, normalize=False, return_duration=True
    )
    rx, rsp, rct, rmask, rdur = raw_fallback_ds[0]
    assert torch.allclose(rx, latents[0])
    expected_fallback_dur = (max_frames - 2) * 320 / 16000.0
    assert abs(float(rdur.item()) - expected_fallback_dur) < 1e-6
    assert abs(raw_fallback_ds.median_duration_for_pair(0, 0) - expected_fallback_dur) < 1e-6

    # Cache with explicit orig_num_samples (within max_frames * stride / sr = 0.24 s)
    cache_with_dur = tmp_path / "latents_with_dur.pt"
    orig_samples = torch.full((n_clips,), 3000, dtype=torch.long)  # 0.1875 s at 16 kHz
    torch.save(
        {
            **torch.load(cache_path, map_location="cpu", weights_only=True),
            "orig_num_samples": orig_samples,
        },
        cache_with_dur,
    )
    raw_dur_ds = CachedLatentDataset(
        cache_with_dur, split="train", min_pair_count=3, normalize=False, return_duration=True
    )
    _, _, _, _, exact_dur = raw_dur_ds[0]
    assert abs(float(exact_dur.item()) - 0.1875) < 1e-6
    assert abs(raw_dur_ds.median_duration_for_pair(0, 0) - 0.1875) < 1e-6
