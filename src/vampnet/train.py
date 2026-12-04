"""Full fine-tuning of VampNet (coarse or coarse-to-fine stage) on the Taï primate calls.

Each clip is zero-padded to a fixed window (`data.window_sec`), encoded once into LAC tokens
(cached on disk), and the chosen VampNet stage is trained with its masked-token cross-entropy.
Every transformer weight is updated (fp32 master weights + bf16 autocast, EMA copy). A `label`
control (species, calltype, active-call frames) is added so generation can be conditioned on
the human labels; its classifier-free-guidance dropout comes from VampNet's control encoder.

Usage:
    uv run python src/vampnet/train.py                                    # coarse stage
    uv run python src/vampnet/train.py stage=c2f                          # coarse-to-fine stage
    uv run python src/vampnet/train.py train.max_steps=20 train.out_dir=out/vampnet_smoke

Outputs (in `train.out_dir`, default `out/vampnet_<stage>`): `best.pt`, `last.pt`, `epochXXX.pt`
(audiotools/VampNet format), `metrics.jsonl`, `config.yaml`, `previews/epoch_XXX/*.wav`.
"""

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from finetune_common import (
    EMA,
    ClipItem,
    ClipWaveDataset,
    amp_dtype,
    autocast,
    label_ids,
    load_cfg,
    load_clip_items,
    make_balanced_sampler,
    make_optimizer,
    warmup_cosine,
)
from finetune_common.config import REPO_ROOT
from vampnet.model import (
    decode_tokens,
    encode_waveforms,
    label_controls,
    load_codec,
    load_vampnet,
    masked_token_loss,
    sample_tokens,
    save_vampnet,
    seconds_window,
)

DEFAULT_CONFIG = REPO_ROOT / "configs" / "vampnet" / "vampnet.yaml"


# --------------------------------------------------------------------------------------
# Token cache
# --------------------------------------------------------------------------------------
@torch.no_grad()
def build_token_cache(
    items: List[ClipItem], codec, window_sec: float, device: str, cache_path: Optional[Path], batch_size: int = 16
) -> Dict[str, torch.Tensor]:
    """Encode every clip (zero-padded to `window_sec`) into all LAC codebooks, once.

    Returns `{"codes": (N, C, T) int16, "valid": (N,) frames, "species": (N,), "calltype": (N,)}`.
    """
    clip_ids = [it.clip_id for it in items]
    if cache_path is not None and cache_path.exists():
        blob = torch.load(cache_path, weights_only=False)
        if blob.get("clip_ids") == clip_ids and abs(blob.get("window_sec", -1) - window_sec) < 1e-9:
            return blob
        print(f"token cache {cache_path} is stale; re-encoding")
    sr, hop = codec.sample_rate, codec.hop_length
    n_samples = seconds_window(codec, window_sec) * hop
    ds = ClipWaveDataset(items, sr, max_sec=window_sec, cache=False)
    codes, valid = [], []
    for s in range(0, len(ds), batch_size):
        wavs = [ds.load(i) for i in range(s, min(s + batch_size, len(ds)))]
        batch = torch.zeros(len(wavs), n_samples)
        for j, w in enumerate(wavs):
            batch[j, : w.shape[-1]] = w
            valid.append((w.shape[-1] + hop - 1) // hop)
        codes.append(encode_waveforms(codec, batch.to(device)).to("cpu", torch.int16))
        print(f"  encoded {min(s + batch_size, len(ds))}/{len(ds)} clips", end="\r")
    print()
    ids = [label_ids(it.species, it.calltype) for it in items]
    blob = {
        "codes": torch.cat(codes),
        "valid": torch.tensor(valid, dtype=torch.long),
        "species": torch.tensor([a for a, _ in ids], dtype=torch.long),
        "calltype": torch.tensor([b for _, b in ids], dtype=torch.long),
        "clip_ids": clip_ids,
        "window_sec": float(window_sec),
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(blob, cache_path)
    return blob


def token_cache_path(cfg: DictConfig, split: str) -> Optional[Path]:
    if not cfg.data.get("token_cache_dir"):
        return None
    name = f"{Path(str(cfg.data.clips_dir)).name}_{split}_{float(cfg.data.window_sec):g}s.pt"
    return Path(str(cfg.data.token_cache_dir)) / name


def _ctrl(model, sp, ct, valid, T):
    return label_controls(model, sp, ct, valid, T)


# --------------------------------------------------------------------------------------
# Evaluation / previews
# --------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, codec, loader, n_codebooks, device, amp, seed, valid_only, smoothing) -> Tuple[float, float]:
    model.eval()
    gen = torch.Generator(device=device).manual_seed(int(seed))
    tot_l, tot_a, n = 0.0, 0.0, 0
    for codes, sp, ct, valid in loader:
        z = codes[:, :n_codebooks].long().to(device)
        sp, ct, valid = sp.to(device), ct.to(device), valid.to(device)
        ctrls, masks = _ctrl(model, sp, ct, valid, z.shape[-1])
        with autocast(device, amp):
            loss, acc = masked_token_loss(model, codec, z, ctrls, masks, valid if valid_only else None, smoothing, gen)
        tot_l += loss.item() * z.shape[0]
        tot_a += acc.item() * z.shape[0]
        n += z.shape[0]
    model.train()
    return tot_l / max(n, 1), tot_a / max(n, 1)


@torch.no_grad()
def write_previews(model, codec, stage, val_cache, pairs, out_dir: Path, device, amp, steps) -> None:
    """coarse: generate from labels (decoded from 4 codebooks). c2f: refill the fine codebooks
    of real val clips from their coarse codes."""
    from utils.audio import save_audio

    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = codec.sample_rate
    T = val_cache["codes"].shape[-1]
    if stage == "coarse":
        sp = torch.tensor([label_ids(s, c)[0] for s, c in pairs], device=device)
        ct = torch.tensor([label_ids(s, c)[1] for s, c in pairs], device=device)
        valid = torch.full((len(pairs),), max(T // 3, 1), device=device)
        z = torch.full((len(pairs), model.n_codebooks, T), model.mask_token, device=device)
        ctrls, masks = _ctrl(model, sp, ct, valid, T)
        with autocast(device, amp):
            out = sample_tokens(model, codec, z, torch.ones_like(z), ctrls, masks, steps=steps)
        names = [f"{s}_{c}" for s, c in pairs]
    else:
        k = min(len(pairs), val_cache["codes"].shape[0])
        z = val_cache["codes"][:k, : model.n_codebooks].long().to(device)
        valid = val_cache["valid"][:k].to(device)
        sp, ct = val_cache["species"][:k].to(device), val_cache["calltype"][:k].to(device)
        mask = torch.zeros_like(z)
        mask[:, model.n_conditioning_codebooks :] = 1
        ctrls, masks = _ctrl(model, sp, ct, valid, T)
        with autocast(device, amp):
            out = sample_tokens(model, codec, z, mask, ctrls, masks, steps=steps)
        names = [f"val_{i}" for i in range(k)]
    wav = decode_tokens(model, codec, out.long())
    for name, w in zip(names, wav):
        save_audio(out_dir / f"{name}.wav", w[None].float().cpu(), sr)
    model.train()


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def train(cfg: DictConfig, codec=None) -> Path:
    from utils.utils import resolve_device

    stage = str(cfg.stage)
    if stage not in ("coarse", "c2f"):
        raise ValueError(f"stage must be 'coarse' or 'c2f', got {stage!r}")
    tc = cfg.train
    device = resolve_device(str(cfg.device))
    amp = amp_dtype(device, str(tc.precision))
    torch.manual_seed(int(tc.seed))
    out_dir = Path(str(tc.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "config.yaml")

    # ---- codec + tokens ----------------------------------------------------------------
    if codec is None:
        codec = load_codec(str(cfg.model.codec), device)
    codec.to(device)
    train_items = load_clip_items(cfg.data.clips_dir, ["train"], int(cfg.data.min_pair_count))
    val_items = load_clip_items(cfg.data.clips_dir, ["val"], int(cfg.data.min_pair_count))
    window = float(cfg.data.window_sec)
    print(f"encoding clips with LAC ({codec.sample_rate} Hz, hop {codec.hop_length}, window {window}s)")
    tr = build_token_cache(train_items, codec, window, device, token_cache_path(cfg, "train"))
    va = build_token_cache(val_items, codec, window, device, token_cache_path(cfg, "val"))
    pin = str(device).startswith("cuda")
    train_loader = DataLoader(
        TensorDataset(tr["codes"], tr["species"], tr["calltype"], tr["valid"]),
        batch_size=int(tc.batch_size),
        sampler=make_balanced_sampler(train_items, int(tc.balanced_min_count), float(tc.balanced_alpha)),
        num_workers=int(tc.num_workers), pin_memory=pin,
    )
    val_loader = DataLoader(TensorDataset(va["codes"], va["species"], va["calltype"], va["valid"]),
                            batch_size=int(tc.batch_size), shuffle=False, num_workers=int(tc.num_workers), pin_memory=pin)
    print(f"train={len(train_items)} val={len(val_items)} clips | tokens {tuple(tr['codes'].shape[1:])} per clip")

    # ---- model -------------------------------------------------------------------------
    init = str(cfg.model.coarse if stage == "coarse" else cfg.model.c2f)
    model, info = load_vampnet(init, add_label_ctrl=bool(cfg.finetune.label_ctrl),
                               cfg_dropout_prob=float(cfg.finetune.cfg_dropout_prob))
    kwargs = info["kwargs"]
    model.to(device).float()
    for n, p in model.named_parameters():
        p.requires_grad_("lora_" not in n)  # LoRA branches were folded in + zeroed by flatten_lora
    model.train()
    nc = model.n_codebooks
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"{stage}: {nc} codebooks ({model.n_conditioning_codebooks} conditioning) | trainable "
          f"{sum(p.numel() for p in params) / 1e6:.1f}M | new: {len(info['new_keys'])} label-control tensors")

    opt = make_optimizer(params, str(tc.optimizer), float(tc.lr), float(tc.weight_decay))
    total_steps = int(tc.epochs) * len(train_loader)
    if tc.max_steps is not None:
        total_steps = min(total_steps, int(tc.max_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(total_steps, int(tc.warmup_steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
    ema = EMA(model, float(tc.ema_decay)) if float(tc.ema_decay) > 0 else None
    valid_only, smoothing = bool(tc.loss_on_valid_only), float(tc.label_smoothing)
    preview_pairs = [tuple(p) for p in (tc.preview_pairs or [])]
    meta = {"stage": stage, "init": init, "codec": str(cfg.model.codec), "clips_dir": str(cfg.data.clips_dir),
            "window_sec": window, "label_ctrl": bool(cfg.finetune.label_ctrl), "ema_decay": float(tc.ema_decay)}

    def save(path: Path, extra: Dict[str, Any]) -> None:
        sd = ema.state_dict(model) if ema is not None else model.state_dict()
        save_vampnet(path, sd, kwargs, {**meta, **extra})

    metrics_f = open(out_dir / "metrics.jsonl", "a")
    best_val, step, epoch, t0 = float("inf"), 0, 0, time.time()
    for epoch in range(1, int(tc.epochs) + 1):
        running, seen = 0.0, 0
        for codes, sp, ct, valid in train_loader:
            z = codes[:, :nc].long().to(device, non_blocking=True)
            sp, ct, valid = sp.to(device), ct.to(device), valid.to(device)
            ctrls, masks = _ctrl(model, sp, ct, valid, z.shape[-1])
            with autocast(device, amp):
                loss, acc = masked_token_loss(model, codec, z, ctrls, masks, valid if valid_only else None, smoothing)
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
            running += loss.item() * z.shape[0]
            seen += z.shape[0]
            if step % int(tc.log_every) == 0:
                rec = {"step": step, "epoch": epoch, "loss": loss.item(), "masked_acc": acc.item(),
                       "grad_norm": float(gnorm), "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1)}
                print(json.dumps(rec))
                metrics_f.write(json.dumps(rec) + "\n")
                metrics_f.flush()
            if step >= total_steps:
                break

        done = step >= total_steps
        rec: Dict[str, Any] = {"epoch": epoch, "step": step, "train_loss": running / max(seen, 1)}
        if int(tc.val_every) > 0 and (epoch % int(tc.val_every) == 0 or done):
            if ema is not None:
                ema.swap(model)
            val, vacc = evaluate(model, codec, val_loader, nc, device, amp, int(tc.seed), valid_only, smoothing)
            if ema is not None:
                ema.swap(model)
            rec.update({"val_loss": val, "val_masked_acc": vacc})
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
            write_previews(model, codec, stage, va, preview_pairs, out_dir / "previews" / f"epoch_{epoch:03d}",
                           device, amp, int(tc.preview_steps))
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
