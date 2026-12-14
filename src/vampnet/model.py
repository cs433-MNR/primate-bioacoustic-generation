"""VampNet (masked acoustic token model) for primate-call fine-tuning.

VampNet (Flores García et al., 2023) generates discrete tokens of the LAC codec (44.1 kHz,
14 residual codebooks) with two bidirectional transformers:
- **coarse** (codebooks 0-3, ~330M params): the content.
- **coarse-to-fine / c2f** (predicts codebooks 4-13 given 0-3): the detail.

Generation is MaskGIT-style iterative unmasking. Training: mask a random fraction
`cos(r * pi / 2)` of the tokens and predict them with cross-entropy (label smoothing 0.1).

Label conditioning: VampNet's control encoder (per-frame vectors projected and added to the
token embeddings, with classifier-free-guidance dropout) gets a `label` control of size
`n_species + n_calltypes + 1`: one-hot species, one-hot calltype, and an `active` channel that is
1 inside the call (frames < call length). The original checkpoints have no such control, so its
projection starts from zero-ish random init and is learned during fine-tuning.

Two upstream pitfalls are handled here:
1. The upstream `generate()` builds CFG batches for controls but calls `self.forward(latents)`
   without them, so controls have no effect. `sample_tokens` below passes them.
2. Every attention/FFN projection is a `loralib.Linear` (r=8) that *adds* its LoRA branch into
   the base weight on `.eval()`. `flatten_lora` applies that merge once, then zeroes and freezes
   the LoRA branch, so the layers act like plain linears and checkpoints reload identically.
"""

import inspect
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F

from finetune_common.hub import resolve_path
from utils.labels import get_label_names
from vampnet.third_party.lac import LAC
from vampnet.third_party.vampnet_core import VampNet
from vampnet.third_party.vampnet_core.transformer import mask_by_random_topk, sample_from_logits
from vampnet.third_party.vampnet_core.util import _gamma, codebook_flatten, codebook_unflatten

DEFAULT_CODEC = "hf://hugggof/vampnet/codec.pth"
DEFAULT_COARSE = "hf://hugggof/vampnet/coarse.pth"
DEFAULT_C2F = "hf://hugggof/vampnet/c2f.pth"
LABEL_CTRL = "label"
IGNORE_INDEX = -100


# --------------------------------------------------------------------------------------
# Loading / saving
# --------------------------------------------------------------------------------------
def _read_audiotools_ckpt(spec: str) -> Dict[str, Any]:
    """audiotools `BaseModel.save` format: `{"state_dict": ..., "metadata": {"kwargs": {...}}}`."""
    blob = torch.load(resolve_path(spec), map_location="cpu", weights_only=False)
    if "state_dict" not in blob or "metadata" not in blob:
        raise ValueError(f"{spec} is not an audiotools/VampNet checkpoint (keys: {list(blob)[:5]})")
    return blob


def _filter_kwargs(cls, kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    allowed = set(inspect.signature(cls.__init__).parameters) - {"self"}
    return {k: v for k, v in kwargs.items() if k in allowed}


def load_codec(spec: str = DEFAULT_CODEC, device: str = "cpu") -> LAC:
    blob = _read_audiotools_ckpt(spec)
    codec = LAC(**_filter_kwargs(LAC, blob["metadata"].get("kwargs", {})))
    codec.load_state_dict(blob["state_dict"], strict=True)
    codec.requires_grad_(False)
    return codec.eval().to(device)


def n_label_dims() -> int:
    species, calltypes = get_label_names("both")
    return len(species) + len(calltypes) + 1


def flatten_lora(model: torch.nn.Module) -> int:
    """Fold each `loralib.Linear` branch into its weight exactly as upstream `.eval()` does, then
    zero + freeze the branch. Returns the number of layers processed."""
    import loralib

    model.eval()  # upstream semantics: W += B @ A * scaling (only if not merged yet)
    n = 0
    for m in model.modules():
        if isinstance(m, loralib.Linear) and getattr(m, "r", 0) > 0:
            with torch.no_grad():
                m.lora_B.zero_()
            m.merged = False
            m.lora_A.requires_grad_(False)
            m.lora_B.requires_grad_(False)
            m.weight.requires_grad_(True)
            n += 1
    return n


def load_vampnet(
    spec: str,
    add_label_ctrl: bool = False,
    cfg_dropout_prob: Optional[float] = None,
) -> Tuple[VampNet, Dict[str, Any]]:
    """Load a VampNet checkpoint (original HF/WhAM `.pth`, or one saved by `train.py`).

    With `add_label_ctrl=True` a `label` control encoder is added if the checkpoint has none.
    Returns `(model, kwargs)`; `kwargs` are the constructor arguments (saved with fine-tunes).
    """
    blob = _read_audiotools_ckpt(spec)
    kwargs = _filter_kwargs(VampNet, dict(blob["metadata"].get("kwargs", {})))
    kwargs["flash_attn"] = False
    ctrl_dims = dict(kwargs.get("ctrl_dims") or {})
    if add_label_ctrl and LABEL_CTRL not in ctrl_dims:
        ctrl_dims[LABEL_CTRL] = n_label_dims()
    kwargs["ctrl_dims"] = ctrl_dims or None
    if cfg_dropout_prob is not None:
        kwargs["cfg_dropout_prob"] = float(cfg_dropout_prob)
    model = VampNet(**kwargs)
    missing, unexpected = model.load_state_dict(blob["state_dict"], strict=False)
    new_ok = [k for k in missing if k.startswith("ctrl_encoder.")]
    if unexpected or len(new_ok) != len(missing):
        raise RuntimeError(f"Checkpoint {spec} does not match VampNet: missing={missing[:5]} unexpected={unexpected[:5]}")
    flatten_lora(model)
    model.requires_grad_(False)
    meta = dict(blob["metadata"].get("finetune", {}))
    return model, {"kwargs": kwargs, "finetune": meta, "new_keys": new_ok}


def save_vampnet(path: Path, state_dict: Mapping[str, torch.Tensor], kwargs: Mapping[str, Any], finetune_meta: Dict[str, Any]) -> Path:
    """Save in the audiotools format, so upstream `VampNet.load` can read it too."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().to("cpu", torch.bfloat16 if v.is_floating_point() else v.dtype) for k, v in state_dict.items()}
    torch.save({"state_dict": sd, "metadata": {"kwargs": dict(kwargs), "finetune": finetune_meta}}, path)
    return path


def has_label_ctrl(model: VampNet) -> bool:
    return bool(model.ctrl_dims) and LABEL_CTRL in model.ctrl_dims


# --------------------------------------------------------------------------------------
# Tokens and controls
# --------------------------------------------------------------------------------------
@torch.no_grad()
def encode_waveforms(codec: LAC, wav: torch.Tensor, n_codebooks: Optional[int] = None) -> torch.Tensor:
    """`wav (B, T)` at `codec.sample_rate` -> codes `(B, n_codebooks, frames)` (long)."""
    codes = codec.encode(wav[:, None, :].float(), codec.sample_rate)["codes"]
    return codes[:, :n_codebooks] if n_codebooks else codes


def label_controls(
    model: VampNet,
    species_id: torch.Tensor,
    calltype_id: torch.Tensor,
    active_frames: torch.Tensor,
    n_frames: int,
) -> Tuple[Optional[Dict[str, torch.Tensor]], Optional[Dict[str, torch.Tensor]]]:
    """Controls for every encoder the model has: `label` gets one-hots + active channel, any other
    (pre-existing) control gets zeros with mask 0. `(None, None)` if the model has no controls."""
    if not model.ctrl_dims:
        return None, None
    species, calltypes = get_label_names("both")
    B, dev = species_id.shape[0], species_id.device
    ctrls, masks = {}, {}
    for key, dim in model.ctrl_dims.items():
        if key == LABEL_CTRL:
            x = torch.zeros(B, dim, n_frames, device=dev)
            x[torch.arange(B), species_id] = 1.0
            x[torch.arange(B), len(species) + calltype_id] = 1.0
            x[:, -1] = (torch.arange(n_frames, device=dev)[None] < active_frames[:, None]).float()
            ctrls[key], masks[key] = x, torch.ones(B, n_frames, device=dev)
        else:
            ctrls[key], masks[key] = torch.zeros(B, dim, n_frames, device=dev), torch.zeros(B, n_frames, device=dev)
    return ctrls, masks


def frames_for(codec: LAC, seconds: torch.Tensor) -> torch.Tensor:
    return torch.ceil(seconds * codec.sample_rate / codec.hop_length).long()


# --------------------------------------------------------------------------------------
# Training objective
# --------------------------------------------------------------------------------------
def masked_token_loss(
    model: VampNet,
    codec: LAC,
    z: torch.Tensor,
    ctrls: Optional[Dict[str, torch.Tensor]],
    ctrl_masks: Optional[Dict[str, torch.Tensor]],
    valid_frames: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.1,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """VampNet's training loss (upstream `scripts/exp/train.py`), with controls actually passed.

    Args:
        z: Target codes `(B, n_codebooks, T)` for this model (coarse: 4, c2f: 14).
        valid_frames: If given, tokens at frames >= valid_frames are excluded from the loss.

    Returns:
        `(loss, masked_accuracy)`.
    """
    B, C, T = z.shape
    ncond = model.n_conditioning_codebooks
    r = torch.rand(B, device=z.device, generator=generator)
    probs = _gamma(r)[:, None, None].expand(B, C, T)
    mask = torch.bernoulli(probs, generator=generator).long()
    mask[:, :ncond] = 0  # conditioning codebooks are always given
    z_masked = torch.where(mask.bool(), torch.full_like(z, model.mask_token), z)

    latents = model.embedding.from_codes(z_masked, codec)
    logits = model(latents, ctrls, ctrl_masks) if ctrls is not None else model(latents)  # (B, vocab, T * Cp)

    target = codebook_flatten(z[:, ncond:])
    flat_mask = codebook_flatten(mask[:, ncond:]).bool()
    if valid_frames is not None:
        frame_ok = (torch.arange(T, device=z.device)[None] < valid_frames[:, None])[:, None].expand(B, C - ncond, T)
        flat_mask = flat_mask & codebook_flatten(frame_ok.long()).bool()
    target = target.masked_fill(~flat_mask, IGNORE_INDEX)
    loss = F.cross_entropy(logits.float(), target, ignore_index=IGNORE_INDEX, label_smoothing=label_smoothing)
    with torch.no_grad():
        sel = target != IGNORE_INDEX
        acc = (logits.argmax(1)[sel] == target[sel]).float().mean() if sel.any() else torch.tensor(0.0)
    return loss, acc


# --------------------------------------------------------------------------------------
# Sampling (MaskGIT loop from upstream `VampNet.generate`, with controls passed + CFG)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def sample_tokens(
    model: VampNet,
    codec: LAC,
    z: torch.Tensor,
    mask: torch.Tensor,
    ctrls: Optional[Dict[str, torch.Tensor]] = None,
    ctrl_masks: Optional[Dict[str, torch.Tensor]] = None,
    steps: int = 24,
    cfg_scale: float = 3.0,
    temperature: float = 1.0,
    mask_temperature: float = 10.5,
    typical_filtering: bool = True,
    typical_mass: float = 0.15,
    typical_min_tokens: int = 64,
    top_p: Optional[float] = None,
) -> torch.Tensor:
    """Fill the masked positions (`mask == 1`) of `z (B, n_codebooks, T)` and return the codes.

    Conditioning codebooks (first `model.n_conditioning_codebooks`) are never resampled. If
    `ctrls` are given and `cfg_scale != 1`, classifier-free guidance uses an unconditional pass
    with all control masks zeroed.
    """
    model.eval()
    nb, C, T = z.shape
    ncond = model.n_conditioning_codebooks
    n_infer = C - ncond
    use_cfg = ctrls is not None and cfg_scale != 1.0
    if use_cfg:
        ctrls_in = {k: torch.cat([v, v]) for k, v in ctrls.items()}
        masks_in = {k: torch.cat([v, torch.zeros_like(v)]) for k, v in ctrl_masks.items()}
    else:
        ctrls_in, masks_in = ctrls, ctrl_masks

    mask = mask.clone().long()
    mask[:, :ncond] = 0
    z_masked = torch.where(mask.bool(), torch.full_like(z, model.mask_token), z)
    n_masked_start = (z_masked[:, ncond:] == model.mask_token).flatten(1).sum(-1)  # per item
    if int(n_masked_start.sum()) == 0:
        return z

    for i in range(steps):
        r = torch.full((nb,), (i + 1) / steps, device=z.device)
        latents = model.embedding.from_codes(z_masked, codec)
        if use_cfg:
            logits = model(torch.cat([latents, latents]), ctrls_in, masks_in)
            cond, uncond = logits.chunk(2)
            logits = uncond + cfg_scale * (cond - uncond)
        elif ctrls_in is not None:
            logits = model(latents, ctrls_in, masks_in)
        else:
            logits = model(latents)
        logits = logits.float().permute(0, 2, 1)  # (b, T * n_infer, vocab)

        sampled, probs = sample_from_logits(
            logits, sample=True, temperature=temperature, typical_filtering=typical_filtering,
            typical_mass=typical_mass, typical_min_tokens=typical_min_tokens, top_k=None, top_p=top_p,
            return_probs=True,
        )
        flat = codebook_flatten(z_masked[:, ncond:])
        flat_mask = (flat == model.mask_token).long()
        sampled = torch.where(flat_mask.bool(), sampled, flat)
        probs = torch.where(flat_mask.bool(), probs, torch.inf)

        num_to_mask = torch.floor(_gamma(r) * n_masked_start).unsqueeze(1).long()
        if i != steps - 1:
            num_to_mask = torch.maximum(torch.tensor(1, device=z.device),
                                        torch.minimum(flat_mask.sum(-1, keepdim=True) - 1, num_to_mask))
        new_mask = mask_by_random_topk(num_to_mask, probs, mask_temperature * (1 - r))
        flat_next = torch.where(new_mask.bool(), torch.full_like(sampled, model.mask_token), sampled)
        z_masked = torch.cat([z[:, :ncond], codebook_unflatten(flat_next, n_infer)], dim=1)

    out = torch.cat([z[:, :ncond], codebook_unflatten(sampled, n_infer)], dim=1)
    return out.masked_fill(out == model.mask_token, 0)


@torch.no_grad()
def decode_tokens(model: VampNet, codec: LAC, z: torch.Tensor) -> torch.Tensor:
    """Codes `(B, n_codebooks, T)` -> mono waveform `(B, samples)` at `codec.sample_rate`."""
    latents = model.embedding.from_codes(z, codec)
    z_q = codec.quantizer.from_latents(latents)[0]
    return codec.decode(z_q)["audio"][:, 0]


def periodic_prompt_mask(z: torch.Tensor, valid_frames: torch.Tensor, period: int, keep_codebooks: int) -> torch.Tensor:
    """VampNet's "vamp" prompt: keep the lowest `keep_codebooks` codebooks every `period` frames
    inside the call, mask everything else (1 = generate)."""
    B, C, T = z.shape
    mask = torch.ones_like(z, dtype=torch.long)
    t = torch.arange(T, device=z.device)
    keep_t = (t[None] % max(int(period), 1) == 0) & (t[None] < valid_frames[:, None])  # (B, T)
    mask[:, : int(keep_codebooks)] = torch.where(keep_t[:, None], 0, 1).expand(B, int(keep_codebooks), T)
    return mask


def seconds_window(codec: LAC, seconds: float) -> int:
    return int(math.ceil(float(seconds) * codec.sample_rate / codec.hop_length))


__all__: List[str] = [
    "DEFAULT_CODEC", "DEFAULT_COARSE", "DEFAULT_C2F", "LABEL_CTRL", "load_codec", "load_vampnet",
    "save_vampnet", "flatten_lora", "has_label_ctrl", "encode_waveforms", "label_controls", "frames_for",
    "masked_token_loss", "sample_tokens", "decode_tokens", "periodic_prompt_mask", "seconds_window",
]
