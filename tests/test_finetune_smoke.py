"""Smoke tests for `finetune_common`, `f5tts` and `vampnet` (tiny random models, CPU, no downloads).

Each pipeline is run end to end on a synthetic clips folder: load "pretrained" weights saved in the
official checkpoint format -> full fine-tune a few steps -> save -> reload -> generate in every
prompt mode -> shared `index.csv`. The F5 / VampNet tests are skipped if their extra is not installed.
"""

import csv
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from finetune_common import ClipWaveDataset, load_cfg, load_clip_items, make_balanced_sampler, pad_collate

PAIRS = [("Atys", "Alarm"), ("Diana", "Alarm"), ("Diana", "Contact")]


def _make_clips(root: Path, n_per_pair: int = 10, sr: int = 22050) -> Path:
    rng = np.random.RandomState(0)
    rows = []
    for pi, (sp, ct) in enumerate(PAIRS):
        (root / sp).mkdir(parents=True, exist_ok=True)
        for k in range(n_per_pair):
            dur = rng.uniform(0.25, 0.8)
            t = np.arange(int(dur * sr)) / sr
            wav = 0.5 * np.sin(2 * np.pi * (700 + 400 * pi) * t) * np.hanning(len(t))
            rel = f"{sp}/{sp}_{ct}_{k:04d}.wav"
            sf.write(root / rel, wav.astype(np.float32), sr)
            split = "train" if k < 6 else ("val" if k < 8 else "test")
            rows.append({"path": rel, "species": sp, "calltype": ct, "source_file": f"s{pi}_{k // 2}.wav",
                         "raw_file": f"r{pi}.wav", "split": split})
    with open(root / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader()
        w.writerows(rows)
    return root


def _read_index(out_dir: Path):
    return list(csv.DictReader(open(out_dir / "index.csv"), delimiter=";"))


def test_clip_items_splits_and_loader(tmp_path):
    clips = _make_clips(tmp_path / "clips")
    train = load_clip_items(clips, ["train"])
    val = load_clip_items(clips, ["val"])
    assert len(train) == 18 and len(val) == 6
    assert {it.split for it in train} == {"train"}
    ds = ClipWaveDataset(train, 24000, max_sec=0.5)
    batch = pad_collate([ds[i] for i in range(4)])
    assert batch["wav"].shape[0] == 4 and batch["wav"].shape[1] <= 12000
    assert (batch["lengths"] <= batch["wav"].shape[1]).all()
    assert len(list(iter(make_balanced_sampler(train)))) == len(train)


def test_f5tts_finetune_end_to_end(tmp_path):
    pytest.importorskip("f5_tts")
    vocos = pytest.importorskip("vocos")
    from safetensors.torch import save_file
    from vocos.feature_extractors import MelSpectrogramFeatures
    from vocos.heads import ISTFTHead
    from vocos.models import VocosBackbone

    from f5tts.generate import generate
    from f5tts.model import build_cfm, load_model
    from f5tts.train import DEFAULT_CONFIG, train

    clips = _make_clips(tmp_path / "clips")
    tiny = dict(dim=32, depth=2, heads=2, ff_mult=2, text_dim=16, text_mask_padding=True, qk_norm=None, conv_layers=1,
                pe_attn_head=None, attn_backend="torch", attn_mask_enabled=False, checkpoint_activations=False)
    ref = build_cfm(tiny)
    sd = {"ema_model." + k: v for k, v in ref.state_dict().items() if not k.startswith("mel_spec.")}
    save_file({**sd, "step": torch.tensor(1)}, str(tmp_path / "pretrained.safetensors"))
    voc = vocos.Vocos(MelSpectrogramFeatures(sample_rate=24000, n_fft=1024, hop_length=256, n_mels=100),
                      VocosBackbone(input_channels=100, dim=16, intermediate_dim=32, num_layers=1),
                      ISTFTHead(dim=16, n_fft=1024, hop_length=256)).eval()

    cfg = load_cfg(DEFAULT_CONFIG, [
        f"data.clips_dir={clips}", f"model.pretrained={tmp_path / 'pretrained.safetensors'}", "device=cpu",
        f"train.out_dir={tmp_path / 'run'}", "train.epochs=2", "train.batch_size=6", "train.num_workers=0",
        "train.ema_decay=0.9", "train.preview_every=0", "train.save_every=0",
        "generation.n_per_pair=2", "generation.steps=2", "generation.eval_avex=false",
    ])
    cfg.model.arch = tiny
    train(cfg)
    model, meta = load_model(str(tmp_path / "run" / "best.pt"))
    assert meta["source"] == "finetuned" and meta["arch"]["dim"] == 32

    for ckpt, mode in [(str(tmp_path / "run" / "best.pt"), "none"), (None, "clip")]:
        cfg.generation.ckpt, cfg.generation.prompt_mode = ckpt, mode
        cfg.generation.out_dir = str(tmp_path / f"gen_{mode}")
        out = generate(cfg, vocoder=voc)
        rows = _read_index(out)
        assert len(rows) == len(PAIRS) * 2 and rows[0]["prompt_mode"] == mode
        wav, sr = sf.read(out / rows[0]["path"])
        assert sr == 24000 and abs(len(wav) / sr - float(rows[0]["duration"])) < 0.02


def test_vampnet_finetune_end_to_end(tmp_path):
    pytest.importorskip("audiotools")
    pytest.importorskip("loralib")
    from vampnet.generate import generate
    from vampnet.model import label_controls, load_codec, load_vampnet
    from vampnet.third_party.lac import LAC
    from vampnet.third_party.vampnet_core import VampNet
    from vampnet.train import DEFAULT_CONFIG, train

    clips = _make_clips(tmp_path / "clips")

    def save_at(model, kwargs, path):  # audiotools `BaseModel.save` layout, like the released .pth files
        torch.save({"state_dict": model.state_dict(), "metadata": {"kwargs": kwargs}}, path)

    ck = dict(encoder_dim=8, encoder_rates=[2, 4, 8, 8], decoder_dim=16, decoder_rates=[8, 8, 4, 2],
              n_codebooks=14, codebook_size=1024, codebook_dim=8, sample_rate=44100)
    save_at(LAC(**ck), ck, tmp_path / "codec.pth")
    small = dict(n_heads=2, n_layers=2, latent_dim=8, embedding_dim=32, vocab_size=1024, flash_attn=False)
    ckw, fkw = dict(small, n_codebooks=4, n_conditioning_codebooks=0), dict(small, n_codebooks=14, n_conditioning_codebooks=4)
    coarse = VampNet(**ckw)
    with torch.no_grad():
        for n, p in coarse.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    save_at(coarse, ckw, tmp_path / "coarse.pth")
    save_at(VampNet(**fkw), fkw, tmp_path / "c2f.pth")

    # folding the LoRA branches reproduces upstream inference (`.eval()` merges them)
    codec = load_codec(str(tmp_path / "codec.pth"))
    ours, _ = load_vampnet(str(tmp_path / "coarse.pth"))
    upstream = VampNet(**ckw)
    upstream.load_state_dict(torch.load(tmp_path / "coarse.pth")["state_dict"])
    lat = upstream.eval().embedding.from_codes(torch.randint(0, 1024, (1, 4, 20)), codec)
    assert torch.allclose(ours.eval()(lat), upstream(lat), atol=1e-5)

    base = [f"data.clips_dir={clips}", f"data.token_cache_dir={tmp_path / 'tok'}", "data.window_sec=1.0",
            "device=cpu", f"model.codec={tmp_path / 'codec.pth'}", f"model.coarse={tmp_path / 'coarse.pth'}",
            f"model.c2f={tmp_path / 'c2f.pth'}", "train.epochs=2", "train.batch_size=6", "train.num_workers=0",
            "train.ema_decay=0.9", "train.preview_every=0", "train.save_every=0",
            "generation.n_per_pair=2", "generation.coarse_steps=3", "generation.eval_avex=false"]
    for stage in ("coarse", "c2f"):
        train(load_cfg(DEFAULT_CONFIG, base + [f"stage={stage}", f"train.out_dir={tmp_path / stage}"]))

    ft, _ = load_vampnet(str(tmp_path / "coarse" / "best.pt"))
    assert ft.ctrl_dims and "label" in ft.ctrl_dims
    lat = ft.eval().embedding.from_codes(torch.full((1, 4, 20), ft.mask_token), codec)
    a = ft(lat, *label_controls(ft, torch.tensor([0]), torch.tensor([0]), torch.tensor([10]), 20))
    b = ft(lat, *label_controls(ft, torch.tensor([3]), torch.tensor([1]), torch.tensor([10]), 20))
    assert not torch.allclose(a, b)  # the label control reaches the logits

    for coarse_ckpt, c2f_ckpt, mode in [(tmp_path / "coarse" / "best.pt", tmp_path / "c2f" / "best.pt", "none"), (None, None, "vamp")]:
        cfg = load_cfg(DEFAULT_CONFIG, base + [f"generation.out_dir={tmp_path / ('gen_' + mode)}", f"generation.prompt_mode={mode}"])
        cfg.generation.coarse_ckpt = str(coarse_ckpt) if coarse_ckpt else None
        cfg.generation.c2f_ckpt = str(c2f_ckpt) if c2f_ckpt else None
        out = generate(cfg)
        rows = _read_index(out)
        assert len(rows) == len(PAIRS) * 2 and rows[0]["prompt_mode"] == mode
        wav, sr = sf.read(out / rows[0]["path"])
        assert sr == 44100 and abs(len(wav) / sr - float(rows[0]["duration"])) < 0.02
