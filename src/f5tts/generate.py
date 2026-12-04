"""Generate primate calls with F5-TTS: original (pretrained) or fine-tuned.

Two prompt modes:
- `none`: generate from the label text alone (no audio context). Fine-tuned models are
  trained for this via F5's audio-context dropout.
- `clip`: F5's native mode. A real *train* call of the same (species, calltype) is given as
  audio context and F5 continues it; only the new part is saved. This gives the original,
  speech-only model a fair chance too.

Writes the shared output format (see `finetune_common.outputs`) and, optionally, AVEX scores.

Usage:
    uv run python src/f5tts/generate.py generation.ckpt=null generation.tag=original
    uv run python src/f5tts/generate.py generation.ckpt=null generation.tag=original generation.prompt_mode=clip
    uv run python src/f5tts/generate.py                                    # out/f5tts_full/best.pt
"""

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from omegaconf import DictConfig, OmegaConf

from finetune_common import (
    ClipWaveDataset,
    amp_dtype,
    autocast,
    clip_relpath,
    durations_by_pair,
    items_by_pair,
    load_cfg,
    load_clip_items,
    maybe_run_avex,
    pick_durations,
    write_generation_index,
)
from finetune_common.config import REPO_ROOT
from f5tts.model import MEL, label_text, load_model, load_vocoder, wav_to_mel

DEFAULT_CONFIG = REPO_ROOT / "configs" / "f5tts" / "f5tts.yaml"


@torch.no_grad()
def generate(cfg: DictConfig, model: Optional[torch.nn.Module] = None, vocoder: Optional[torch.nn.Module] = None,
             meta: Optional[Dict[str, Any]] = None) -> Path:
    from utils.audio import save_audio
    from utils.utils import resolve_device

    g = cfg.generation
    device = resolve_device(str(cfg.device))
    amp = amp_dtype(device, str(g.precision))
    if model is None:
        arch = OmegaConf.to_container(cfg.model.arch) if cfg.model.get("arch") else None
        vocab = str(cfg.model.vocab_file) if cfg.model.get("vocab_file") else None
        model, meta = load_model(g.ckpt, str(cfg.model.pretrained), arch, vocab)
    meta = meta or {}
    model.to(device).float().eval()
    if vocoder is None:
        vocoder = load_vocoder(str(cfg.model.vocoder), device)
    vocoder.to(device)
    text_kw = meta.get("text") or dict(
        template=str(cfg.text.template),
        species_text=OmegaConf.to_container(cfg.text.species_text) or {},
        calltype_text=OmegaConf.to_container(cfg.text.calltype_text) or {},
    )
    mode = str(g.prompt_mode)
    if mode not in ("none", "clip"):
        raise ValueError(f"generation.prompt_mode must be 'none' or 'clip', got {mode!r}")

    sr, hop = MEL["target_sample_rate"], MEL["hop_length"]
    train_items = load_clip_items(cfg.data.clips_dir, ["train"], int(cfg.data.min_pair_count))
    train_ds = ClipWaveDataset(train_items, sr, max_sec=float(cfg.data.max_sec))
    durs = durations_by_pair(train_ds)
    by_pair = items_by_pair(train_items)
    pairs: List[Tuple[str, str]] = [tuple(p) for p in g.pairs] if g.pairs is not None else sorted(by_pair)

    out_dir = Path(g.out_dir)
    rng = random.Random(int(g.seed))
    model_name = "f5tts_original" if meta.get("source") == "original" else f"f5tts_finetuned:{g.ckpt}"
    rows: List[Dict[str, Any]] = []
    print(f"{model_name} | prompt_mode={mode} | {len(pairs)} pairs x {int(g.n_per_pair)} -> {out_dir}")

    for sp, ct in pairs:
        n = int(g.n_per_pair)
        if str(g.duration) == "data":
            secs = pick_durations(durs, (sp, ct), n, rng, fallback=0.5)
        else:
            secs = [float(g.duration)] * n
        prompt_idx = [rng.choice(by_pair[(sp, ct)]) if by_pair.get((sp, ct)) else None for _ in range(n)]
        if mode == "clip" and any(i is None for i in prompt_idx):
            raise ValueError(f"No train clip of {(sp, ct)} to use as prompt (prompt_mode=clip).")
        text = label_text(sp, ct, **text_kw)

        for start in range(0, n, int(g.batch_size)):
            b_secs = secs[start : start + int(g.batch_size)]
            b_prompts = prompt_idx[start : start + int(g.batch_size)]
            B = len(b_secs)
            gen_frames = torch.tensor([max(2, math.ceil(d * sr / hop)) for d in b_secs], device=device)
            if mode == "clip":
                wavs = [train_ds.load(i) for i in b_prompts]
                lengths = torch.tensor([w.shape[-1] for w in wavs])
                padded = torch.zeros(B, int(lengths.max()))
                for i, w in enumerate(wavs):
                    padded[i, : w.shape[-1]] = w
                cond, lens = wav_to_mel(model, padded.to(device), lengths)
            else:
                cond = torch.zeros(B, 1, MEL["n_mel_channels"], device=device)
                lens = torch.zeros(B, dtype=torch.long, device=device)
            duration = lens + gen_frames
            seed = int(g.seed) + len(rows)
            torch.manual_seed(seed)  # not `sample(seed=...)`: that gives every item the same noise
            with autocast(device, amp):
                mel, _ = model.sample(
                    cond=cond, text=[text] * B, duration=duration, lens=lens,
                    steps=int(g.steps), cfg_strength=float(g.cfg_strength),
                    sway_sampling_coef=float(g.sway_sampling_coef), no_ref_audio=(mode == "none"),
                )
            mel = mel.float()
            for i in range(B):
                a, b = int(lens[i]), int(duration[i])
                wav = vocoder.decode(mel[i : i + 1, a:b].permute(0, 2, 1))[0]  # only the generated part
                wav = wav[: int(round(b_secs[i] * sr))].cpu()
                peak = float(wav.abs().max())
                if peak > 1.0:
                    wav = wav / peak * 0.99
                idx = start + i
                rel = clip_relpath(sp, ct, idx)
                save_audio(out_dir / rel, wav[None], sr)
                rows.append({
                    "path": rel, "species": sp, "calltype": ct, "model": model_name, "seed": seed,
                    "duration": round(b_secs[i], 3), "prompt_mode": mode,
                    "prompt_clip": train_items[b_prompts[i]].clip_id if mode == "clip" else "",
                })

    write_generation_index(out_dir, rows)
    print(f"wrote {len(rows)} clips + index.csv to {out_dir}")
    maybe_run_avex(bool(g.eval_avex), out_dir, rows, device)
    return out_dir


def main() -> None:
    generate(load_cfg(DEFAULT_CONFIG))


if __name__ == "__main__":
    main()
