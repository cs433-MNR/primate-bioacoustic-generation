"""Generate primate calls with VampNet: original (pretrained) or fine-tuned.

Pipeline: coarse model fills codebooks 0-3 -> c2f model fills 4-13 -> LAC decoder (44.1 kHz).

Prompt modes:
- `none`: start from an all-masked window. A fine-tuned model is conditioned on the label
  (species, calltype, call length) through its `label` control; the original model has no
  label input and generates unconditionally.
- `vamp`: VampNet's native use. Take a real *train* call of the same pair, keep its lowest
  codebook(s) every `vamp_period` frames, and regenerate everything else (a variation of it).

Writes the shared output format (see `finetune_common.outputs`) and, optionally, AVEX scores.

Usage:
    uv run python src/vampnet/generate.py generation.coarse_ckpt=null generation.c2f_ckpt=null generation.tag=original
    uv run python src/vampnet/generate.py generation.prompt_mode=vamp
    uv run python src/vampnet/generate.py                                  # fine-tuned coarse + c2f
"""

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from omegaconf import DictConfig

from finetune_common import (
    clip_relpath,
    items_by_pair,
    label_ids,
    load_cfg,
    load_clip_items,
    maybe_run_avex,
    write_generation_index,
)
from finetune_common.config import REPO_ROOT
from vampnet.model import (
    decode_tokens,
    has_label_ctrl,
    label_controls,
    load_codec,
    load_vampnet,
    periodic_prompt_mask,
    sample_tokens,
    seconds_window,
)
from vampnet.train import build_token_cache, token_cache_path

DEFAULT_CONFIG = REPO_ROOT / "configs" / "vampnet" / "vampnet.yaml"


def _load_stage(ckpt: Optional[str], original: str, device: str):
    spec = original if ckpt in (None, "", "null") else str(ckpt)
    model, info = load_vampnet(spec, add_label_ctrl=False)
    return model.to(device).eval(), spec, info


@torch.no_grad()
def generate(cfg: DictConfig, codec=None) -> Path:
    from utils.audio import save_audio
    from utils.utils import resolve_device

    g = cfg.generation
    device = resolve_device(str(cfg.device))
    mode = str(g.prompt_mode)
    if mode not in ("none", "vamp"):
        raise ValueError(f"generation.prompt_mode must be 'none' or 'vamp', got {mode!r}")
    if codec is None:
        codec = load_codec(str(cfg.model.codec), device)
    codec.to(device)
    coarse, coarse_spec, _ = _load_stage(g.coarse_ckpt, str(cfg.model.coarse), device)
    c2f, c2f_spec, _ = _load_stage(g.c2f_ckpt, str(cfg.model.c2f), device)
    sr, hop = codec.sample_rate, codec.hop_length
    window = float(cfg.data.window_sec)
    T = seconds_window(codec, window)

    train_items = load_clip_items(cfg.data.clips_dir, ["train"], int(cfg.data.min_pair_count))
    tokens = build_token_cache(train_items, codec, window, device, token_cache_path(cfg, "train"))
    by_pair = items_by_pair(train_items)
    pairs: List[Tuple[str, str]] = [tuple(p) for p in g.pairs] if g.pairs is not None else sorted(by_pair)
    real_secs = (tokens["valid"].float() * hop / sr).clamp(max=window)

    def tag(spec: str, orig: str) -> str:
        return "original" if spec == orig else spec

    model_name = f"vampnet[coarse={tag(coarse_spec, str(cfg.model.coarse))},c2f={tag(c2f_spec, str(cfg.model.c2f))}]"
    print(f"{model_name} | prompt_mode={mode} | label control: coarse={has_label_ctrl(coarse)} "
          f"c2f={has_label_ctrl(c2f)} | {len(pairs)} pairs x {int(g.n_per_pair)}")

    out_dir = Path(g.out_dir)
    rng = random.Random(int(g.seed))
    rows: List[Dict[str, Any]] = []
    for sp_name, ct_name in pairs:
        n = int(g.n_per_pair)
        pool = by_pair.get((sp_name, ct_name), [])
        if not pool:
            raise ValueError(f"No train clip of {(sp_name, ct_name)} (needed for durations / prompts).")
        prompt_idx = [rng.choice(pool) for _ in range(n)]
        if mode == "vamp" or str(g.duration) == "data":
            secs = [float(real_secs[i]) for i in prompt_idx]
        else:
            secs = [min(float(g.duration), window)] * n
        sp_id, ct_id = label_ids(sp_name, ct_name)

        for start in range(0, n, int(g.batch_size)):
            b_idx = prompt_idx[start : start + int(g.batch_size)]
            b_secs = secs[start : start + int(g.batch_size)]
            B = len(b_idx)
            seed = int(g.seed) + len(rows)
            torch.manual_seed(seed)
            active = torch.tensor([min(int(-(-s * sr // hop)), T) for s in b_secs], device=device)
            sp = torch.full((B,), sp_id, device=device)
            ct = torch.full((B,), ct_id, device=device)

            # ---- coarse ----
            nc = coarse.n_codebooks
            if mode == "vamp":
                z = tokens["codes"][b_idx, :nc].long().to(device)
                mask = periodic_prompt_mask(z, active, int(g.vamp_period), int(g.vamp_keep_codebooks))
            else:
                z = torch.full((B, nc, T), coarse.mask_token, device=device)
                mask = torch.ones_like(z)
            ctrls, cmasks = label_controls(coarse, sp, ct, active, T)
            z_coarse = sample_tokens(coarse, codec, z, mask, ctrls, cmasks, steps=int(g.coarse_steps),
                                     cfg_scale=float(g.cfg_scale), temperature=float(g.temperature))

            # ---- coarse -> fine ----
            nf, ncond = c2f.n_codebooks, c2f.n_conditioning_codebooks
            z_full = torch.full((B, nf, T), c2f.mask_token, device=device)
            z_full[:, :ncond] = z_coarse[:, :ncond]
            fmask = torch.zeros_like(z_full)
            fmask[:, ncond:] = 1
            ctrls, cmasks = label_controls(c2f, sp, ct, active, T)
            z_fine = sample_tokens(c2f, codec, z_full, fmask, ctrls, cmasks, steps=int(g.c2f_steps),
                                   cfg_scale=float(g.cfg_scale), temperature=float(g.temperature))

            wav = decode_tokens(c2f, codec, z_fine.long()).float().cpu()  # (B, samples)
            for i in range(B):
                w = wav[i, : int(round(b_secs[i] * sr))]
                peak = float(w.abs().max()) if w.numel() else 0.0
                if peak > 1.0:
                    w = w / peak * 0.99
                rel = clip_relpath(sp_name, ct_name, start + i)
                save_audio(out_dir / rel, w[None], sr)
                rows.append({
                    "path": rel, "species": sp_name, "calltype": ct_name, "model": model_name, "seed": seed,
                    "duration": round(b_secs[i], 3), "prompt_mode": mode,
                    "prompt_clip": train_items[b_idx[i]].clip_id if mode == "vamp" else "",
                })

    write_generation_index(out_dir, rows)
    print(f"wrote {len(rows)} clips + index.csv to {out_dir}")
    maybe_run_avex(bool(g.eval_avex), out_dir, rows, device)
    return out_dir


def main() -> None:
    generate(load_cfg(DEFAULT_CONFIG))


if __name__ == "__main__":
    main()
