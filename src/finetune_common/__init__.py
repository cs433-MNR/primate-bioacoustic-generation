"""Shared pieces for fine-tuning pretrained generators (F5-TTS, VampNet) on the Taï clips.

- `clips`: clip lists with the canonical splits, waveform datasets, class-balanced sampling.
- `training`: EMA, warmup-cosine LR, autocast and optimizer helpers.
- `outputs`: the shared generation output format and AVEX scoring.
- `config`: YAML + dotted CLI overrides.
"""

from .clips import (
    ClipItem,
    ClipWaveDataset,
    durations_by_pair,
    items_by_pair,
    label_ids,
    load_clip_items,
    make_balanced_sampler,
    pad_collate,
    pick_durations,
)
from .config import load_cfg
from .hub import resolve_path
from .outputs import GEN_FIELDS, clip_relpath, maybe_run_avex, run_avex_eval, write_generation_index
from .training import EMA, amp_dtype, autocast, make_optimizer, warmup_cosine

__all__ = [
    "ClipItem",
    "ClipWaveDataset",
    "durations_by_pair",
    "items_by_pair",
    "label_ids",
    "load_clip_items",
    "make_balanced_sampler",
    "pad_collate",
    "pick_durations",
    "load_cfg",
    "resolve_path",
    "GEN_FIELDS",
    "clip_relpath",
    "maybe_run_avex",
    "run_avex_eval",
    "write_generation_index",
    "EMA",
    "amp_dtype",
    "autocast",
    "make_optimizer",
    "warmup_cosine",
]
