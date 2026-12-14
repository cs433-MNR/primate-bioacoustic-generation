"""Building, loading and saving F5-TTS models for primate-call fine-tuning.

F5-TTS (Chen et al., 2024) is a flow-matching DiT on 24 kHz log-mel spectrograms (100 bands,
hop 256, ~93.75 frames/s) with a character-level text encoder and a Vocos vocoder. It is
trained by *infilling*: a random 70-100 % span of the mel is replaced by noise and predicted
from the rest of the clip plus the text. Here the "text" is the human-annotated label
(e.g. `"atys alarm"`), so generation can run from the label alone or continue a real call.
"""

from importlib.resources import files
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch

from finetune_common.hub import resolve_path

PRETRAINED_V1_BASE = "hf://SWivid/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors"
DEFAULT_VOCODER = "charactr/vocos-mel-24khz"

# F5TTS_v1_Base (f5_tts/configs/F5TTS_v1_Base.yaml), ~336M parameters
V1_BASE_ARCH: Dict[str, Any] = dict(
    dim=1024,
    depth=22,
    heads=16,
    ff_mult=2,
    text_dim=512,
    text_mask_padding=True,
    qk_norm=None,
    conv_layers=4,
    pe_attn_head=None,
    attn_backend="torch",
    attn_mask_enabled=False,
    checkpoint_activations=False,
)
MEL: Dict[str, Any] = dict(
    target_sample_rate=24000,
    n_mel_channels=100,
    hop_length=256,
    win_length=1024,
    n_fft=1024,
    mel_spec_type="vocos",
)


def default_vocab_file() -> str:
    """The pinyin/char vocabulary shipped with `f5-tts` (2545 symbols, includes a-z and space)."""
    return str(files("f5_tts").joinpath("infer/examples/vocab.txt"))


def label_text(
    species: str,
    calltype: str,
    template: str = "{species} {calltype}",
    species_text: Optional[Mapping[str, str]] = None,
    calltype_text: Optional[Mapping[str, str]] = None,
) -> str:
    """Text fed to F5's character encoder. Keep it short: F5 truncates the text to the number of
    mel frames, and a 0.3 s call is only ~28 frames."""
    sp = (species_text or {}).get(species, species)
    ct = (calltype_text or {}).get(calltype, calltype)
    return template.format(species=sp, calltype=ct).lower()


def build_cfm(
    arch: Optional[Mapping[str, Any]] = None,
    vocab_file: Optional[str] = None,
    audio_drop_prob: float = 0.3,
    cond_drop_prob: float = 0.2,
    frac_lengths_mask: Sequence[float] = (0.7, 1.0),
) -> torch.nn.Module:
    """F5's `CFM(DiT)` with the v1-Base architecture (or `arch`) and the given vocabulary."""
    from f5_tts.model import CFM, DiT
    from f5_tts.model.utils import get_tokenizer

    vocab_char_map, vocab_size = get_tokenizer(str(vocab_file or default_vocab_file()), "custom")
    transformer = DiT(**dict(arch or V1_BASE_ARCH), text_num_embeds=vocab_size, mel_dim=MEL["n_mel_channels"])
    return CFM(
        transformer=transformer,
        mel_spec_kwargs=dict(MEL),
        odeint_kwargs=dict(method="euler"),
        vocab_char_map=vocab_char_map,
        audio_drop_prob=float(audio_drop_prob),
        cond_drop_prob=float(cond_drop_prob),
        frac_lengths_mask=tuple(float(x) for x in frac_lengths_mask),
    )


def _strip_f5_checkpoint(sd: Mapping[str, torch.Tensor], use_ema: bool) -> Dict[str, torch.Tensor]:
    """Mirror `f5_tts.infer.utils_infer.load_checkpoint`: take EMA weights, drop bookkeeping keys."""
    out = {}
    for k, v in sd.items():
        if k in ("initted", "step") or k.startswith("mel_spec."):
            continue
        if use_ema and k.startswith("ema_model."):  # released .safetensors may already be stripped
            k = k[len("ema_model.") :]
        if k.startswith("mel_spec."):
            continue
        out[k] = v
    return out


def load_pretrained_weights(model: torch.nn.Module, spec: str = PRETRAINED_V1_BASE, use_ema: bool = True) -> None:
    """Load an official F5-TTS checkpoint (`.safetensors` or `.pt`) into `model` (in place)."""
    path = resolve_path(spec)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        raw = load_file(str(path), device="cpu")
        sd = _strip_f5_checkpoint(raw, use_ema=use_ema)
    else:
        raw = torch.load(path, map_location="cpu", weights_only=True)
        key = "ema_model_state_dict" if use_ema else "model_state_dict"
        sd = _strip_f5_checkpoint(raw[key], use_ema=use_ema)
    model.load_state_dict(sd, strict=True)


def save_finetuned(path: Path, state_dict: Mapping[str, torch.Tensor], meta: Dict[str, Any]) -> Path:
    """Save fine-tuned weights (bf16) + everything needed to rebuild the model in `meta`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {
        k: v.detach().to("cpu", torch.bfloat16 if v.is_floating_point() else v.dtype)
        for k, v in state_dict.items()
        if not k.startswith("mel_spec.")
    }
    torch.save({"format": "f5tts-finetune-v1", "state_dict": sd, "meta": meta}, path)
    return path


def load_model(
    ckpt: Optional[str],
    pretrained: str = PRETRAINED_V1_BASE,
    arch: Optional[Mapping[str, Any]] = None,
    vocab_file: Optional[str] = None,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Original F5-TTS (`ckpt=None`: `pretrained` weights, `arch`/`vocab_file` default to v1 Base)
    or a checkpoint written by `src/f5tts/train.py` (architecture read from its metadata)."""
    if ckpt in (None, "", "null"):
        model = build_cfm(arch, vocab_file)
        load_pretrained_weights(model, pretrained)
        return model, {"source": "original", "pretrained": str(pretrained)}
    blob = torch.load(Path(ckpt), map_location="cpu", weights_only=False)
    meta = dict(blob["meta"])
    # Older checkpoints store the default vocab as an absolute path from the training machine;
    # fall back to the identical vocab.txt shipped with this machine's f5-tts install.
    vocab = vocab_file or meta.get("vocab_file")
    if vocab and not Path(vocab).exists():
        vocab = None
    model = build_cfm(meta.get("arch"), vocab)
    model.load_state_dict(blob["state_dict"], strict=True)  # casts bf16 -> model dtype
    meta["source"] = "finetuned"
    return model, meta


def load_vocoder(spec: str = DEFAULT_VOCODER, device: str = "cpu") -> torch.nn.Module:
    """Vocos mel vocoder (HF id, or a local folder with `config.yaml` + `pytorch_model.bin`)."""
    from vocos import Vocos

    p = Path(spec)
    if p.is_dir():
        voc = Vocos.from_hparams(str(p / "config.yaml"))
        voc.load_state_dict(torch.load(p / "pytorch_model.bin", map_location="cpu", weights_only=True))
    else:
        voc = Vocos.from_pretrained(spec)
    return voc.eval().to(device)


@torch.no_grad()
def wav_to_mel(model: torch.nn.Module, wav: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """`wav (B, T)` at 24 kHz -> `mel (B, N, 100)` (fp32) and valid frame counts `(B,)`."""
    mel = model.mel_spec(wav.float()).permute(0, 2, 1).contiguous()  # (B, N, 100)
    hop = MEL["hop_length"]
    lens = (lengths.to(mel.device) // hop + 1).clamp(max=mel.shape[1])
    return mel, lens


def seconds_to_frames(seconds: float) -> int:
    return int(round(float(seconds) * MEL["target_sample_rate"] / MEL["hop_length"])) + 1
