"""Full fine-tuning of F5-TTS (v1 Base) on the extracted Taï primate calls.

Every DiT weight is trained (fp32 master weights + bf16 autocast, EMA copy). The objective is
F5's own: conditional flow matching with span infilling (`CFM.forward`). The text condition is
the human label (`"atys alarm"`), and F5's built-in dropout of text/audio enables CFG.

Usage:
    uv run python src/f5tts/train.py                                  # configs/f5tts/f5tts.yaml
    uv run python src/f5tts/train.py train.max_steps=20 train.out_dir=out/f5tts_smoke
    uv run python src/f5tts/train.py data.clips_dir=data/clips_denoised_075 train.lr=5e-6

Outputs (in `train.out_dir`): `best.pt` (EMA weights with the lowest val loss), `last.pt`,
`epochXXX.pt`, `metrics.jsonl`, `config.yaml`, `previews/epoch_XXX/*.wav`.
"""

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from finetune_common import (
    EMA,
    ClipWaveDataset,
    amp_dtype,
    autocast,
    load_cfg,
    load_clip_items,
    make_balanced_sampler,
    make_optimizer,
    pad_collate,
    warmup_cosine,
)
from finetune_common.config import REPO_ROOT
from f5tts.model import (
    MEL,
    V1_BASE_ARCH,
    build_cfm,
    default_vocab_file,
    label_text,
    load_pretrained_weights,
    load_vocoder,
    save_finetuned,
    seconds_to_frames,
    wav_to_mel,
)

DEFAULT_CONFIG = REPO_ROOT / "configs" / "f5tts" / "f5tts.yaml"


def _texts(dataset: ClipWaveDataset, index: torch.Tensor, text_kw: Dict[str, Any]) -> List[str]:
    return [label_text(dataset.items[i].species, dataset.items[i].calltype, **text_kw) for i in index.tolist()]


@torch.no_grad()
def evaluate(model, loader, dataset, text_kw, device, amp, seed: int) -> float:
    """Validation loss with fixed RNG (F5 draws span masks, noise, t and CFG drops randomly)."""
    py_state, torch_state = random.getstate(), torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    random.seed(seed)
    torch.manual_seed(seed)
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        mel, lens = wav_to_mel(model, batch["wav"].to(device), batch["lengths"])
        with autocast(device, amp):
            loss, _, _ = model(mel, text=_texts(dataset, batch["index"], text_kw), lens=lens)
        total += loss.item() * mel.shape[0]
        n += mel.shape[0]
    model.train()
    random.setstate(py_state)
    torch.random.set_rng_state(torch_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    return total / max(n, 1)


@torch.no_grad()
def write_previews(model, vocoder, pairs, text_kw, seconds, out_dir: Path, device, amp, seed, steps=32) -> None:
    from utils.audio import save_audio

    model.eval()
    vocoder.to(device)
    texts = [label_text(s, c, **text_kw) for s, c in pairs]
    frames = seconds_to_frames(seconds)
    cond = torch.zeros(len(pairs), 1, MEL["n_mel_channels"], device=device)
    torch.manual_seed(seed)
    with autocast(device, amp):
        mel, _ = model.sample(cond=cond, text=texts, duration=frames, lens=torch.zeros(len(pairs), dtype=torch.long, device=device),
                              steps=steps, cfg_strength=2.0, sway_sampling_coef=-1.0, no_ref_audio=True)
    wav = vocoder.decode(mel.float().permute(0, 2, 1))  # (B, T)
    out_dir.mkdir(parents=True, exist_ok=True)
    for (s, c), w in zip(pairs, wav):
        save_audio(out_dir / f"{s}_{c}.wav", w[None].cpu(), MEL["target_sample_rate"])
    vocoder.to("cpu")
    model.train()


def train(cfg: DictConfig, model: Optional[torch.nn.Module] = None, vocoder: Optional[torch.nn.Module] = None) -> Path:
    from utils.utils import resolve_device

    tc = cfg.train
    device = resolve_device(str(cfg.device))
    amp = amp_dtype(device, str(tc.precision))
    torch.manual_seed(int(tc.seed))
    random.seed(int(tc.seed))
    out_dir = Path(tc.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "config.yaml")

    # ---- data ------------------------------------------------------------------------
    sr = MEL["target_sample_rate"]
    train_items = load_clip_items(cfg.data.clips_dir, ["train"], int(cfg.data.min_pair_count))
    val_items = load_clip_items(cfg.data.clips_dir, ["val"], int(cfg.data.min_pair_count))
    train_ds = ClipWaveDataset(train_items, sr, max_sec=float(cfg.data.max_sec))
    val_ds = ClipWaveDataset(val_items, sr, max_sec=float(cfg.data.max_sec))
    pin = str(device).startswith("cuda")
    train_loader = DataLoader(
        train_ds,
        batch_size=int(tc.batch_size),
        sampler=make_balanced_sampler(train_items, int(tc.balanced_min_count), float(tc.balanced_alpha)),
        collate_fn=pad_collate,
        num_workers=int(tc.num_workers),
        pin_memory=pin,
    )
    val_loader = DataLoader(val_ds, batch_size=int(tc.batch_size), shuffle=False, collate_fn=pad_collate,
                            num_workers=int(tc.num_workers), pin_memory=pin)
    text_kw = dict(
        template=str(cfg.text.template),
        species_text=OmegaConf.to_container(cfg.text.species_text) or {},
        calltype_text=OmegaConf.to_container(cfg.text.calltype_text) or {},
    )
    print(f"train={len(train_ds)} val={len(val_ds)} clips from {cfg.data.clips_dir} | "
          f"example text: {label_text(train_items[0].species, train_items[0].calltype, **text_kw)!r}")

    # ---- model -----------------------------------------------------------------------
    arch = OmegaConf.to_container(cfg.model.arch) if cfg.model.get("arch") else dict(V1_BASE_ARCH)
    vocab_file = str(cfg.model.vocab_file) if cfg.model.get("vocab_file") else default_vocab_file()
    if model is None:
        model = build_cfm(arch, vocab_file, float(tc.audio_drop_prob), float(tc.cond_drop_prob), list(tc.infill_frac))
        load_pretrained_weights(model, str(cfg.model.pretrained))
    if bool(tc.grad_checkpointing):
        model.transformer.checkpoint_activations = True
    model.to(device).float().train()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.1f}M (full fine-tune)")

    opt = make_optimizer(params, str(tc.optimizer), float(tc.lr), float(tc.weight_decay))
    total_steps = int(tc.epochs) * len(train_loader)
    if tc.max_steps is not None:
        total_steps = min(total_steps, int(tc.max_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(total_steps, int(tc.warmup_steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
    ema = EMA(model, float(tc.ema_decay)) if float(tc.ema_decay) > 0 else None
    if vocoder is None and int(tc.preview_every) > 0:
        vocoder = load_vocoder(str(cfg.model.vocoder), "cpu")
    preview_pairs = [tuple(p) for p in (tc.preview_pairs or [])]

    # None = f5-tts's bundled vocab, so the checkpoint doesn't depend on this machine's paths
    meta = {"arch": arch, "vocab_file": str(cfg.model.vocab_file) if cfg.model.get("vocab_file") else None, "mel": dict(MEL), "text": text_kw,
            "pretrained": str(cfg.model.pretrained), "clips_dir": str(cfg.data.clips_dir),
            "max_sec": float(cfg.data.max_sec), "ema_decay": float(tc.ema_decay)}

    def save(path: Path, extra: Dict[str, Any]) -> None:
        sd = ema.state_dict(model) if ema is not None else model.state_dict()
        save_finetuned(path, sd, {**meta, **extra})

    # ---- loop ------------------------------------------------------------------------
    metrics_f = open(out_dir / "metrics.jsonl", "a")
    best_val, step, epoch, t0 = float("inf"), 0, 0, time.time()
    for epoch in range(1, int(tc.epochs) + 1):
        running, seen = 0.0, 0
        for batch in train_loader:
            mel, lens = wav_to_mel(model, batch["wav"].to(device, non_blocking=True), batch["lengths"])
            texts = _texts(train_ds, batch["index"], text_kw)
            with autocast(device, amp):
                loss, _, _ = model(mel, text=texts, lens=lens)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(params, float(tc.grad_clip))
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update(model)
            step += 1
            running += loss.item() * mel.shape[0]
            seen += mel.shape[0]
            if step % int(tc.log_every) == 0:
                rec = {"step": step, "epoch": epoch, "loss": loss.item(), "grad_norm": float(gnorm),
                       "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1)}
                print(json.dumps(rec))
                metrics_f.write(json.dumps(rec) + "\n")
                metrics_f.flush()
            if step >= total_steps:
                break

        done = step >= total_steps
        rec: Dict[str, Any] = {"epoch": epoch, "step": step, "train_loss": running / max(seen, 1)}
        if int(tc.val_every) > 0 and (epoch % int(tc.val_every) == 0 or done):
            if ema is not None:
                ema.swap(model)  # validate (and pick best.pt) on the EMA weights
            val = evaluate(model, val_loader, val_ds, text_kw, device, amp, int(tc.seed))
            if ema is not None:
                ema.swap(model)
            rec["val_loss"] = val
            if val < best_val:
                best_val = val
                save(out_dir / "best.pt", {"epoch": epoch, "step": step, "val_loss": val})
                rec["saved_best"] = True
        print(json.dumps(rec))
        metrics_f.write(json.dumps(rec) + "\n")
        metrics_f.flush()
        if int(tc.save_every) > 0 and epoch % int(tc.save_every) == 0:
            save(out_dir / f"epoch{epoch:03d}.pt", {"epoch": epoch, "step": step})
        if preview_pairs and int(tc.preview_every) > 0 and (epoch % int(tc.preview_every) == 0 or done):
            if ema is not None:
                ema.swap(model)
            write_previews(model, vocoder, preview_pairs, text_kw, float(tc.preview_seconds),
                           out_dir / "previews" / f"epoch_{epoch:03d}", device, amp, int(tc.seed))
            if ema is not None:
                ema.swap(model)
        if done:
            break

    last = out_dir / "last.pt"
    save(last, {"epoch": epoch, "step": step})
    if not (out_dir / "best.pt").exists():
        save(out_dir / "best.pt", {"epoch": epoch, "step": step})
    metrics_f.close()
    print(f"done: {step} steps, best val loss {best_val:.4f} -> {out_dir / 'best.pt'}")
    return last


def main() -> None:
    train(load_cfg(DEFAULT_CONFIG))


if __name__ == "__main__":
    main()
