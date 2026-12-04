"""Training helpers shared by the pretrained-model fine-tuning modules (EMA, LR schedule, AMP)."""

import contextlib
import math
from typing import Callable, Dict, Optional

import torch


class EMA:
    """Exponential moving average of trainable parameters (fp32 shadow on the same device)."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {
            n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].lerp_(p.detach().float(), 1.0 - self.decay)

    @torch.no_grad()
    def swap(self, model: torch.nn.Module) -> None:
        """Swap EMA and live weights in place (call twice to restore). No extra memory."""
        for n, p in model.named_parameters():
            if n in self.shadow:
                live = p.data
                p.data = self.shadow[n].to(live.dtype)
                self.shadow[n] = live.float()

    def state_dict(self, model: torch.nn.Module) -> Dict[str, torch.Tensor]:
        """Full `model.state_dict()` with EMA values substituted for the trainable params."""
        sd = model.state_dict()
        return {k: self.shadow.get(k, v) for k, v in sd.items()}


def warmup_cosine(total_steps: int, warmup_steps: int, floor: float = 0.05) -> Callable[[int], float]:
    """LR multiplier: linear warmup, then cosine decay to `floor`."""
    total = max(int(total_steps), 1)
    warmup = min(int(warmup_steps), max(total // 10, 1))

    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = min((step - warmup) / max(total - warmup, 1), 1.0)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))

    return fn


def amp_dtype(device: str, precision: str) -> Optional[torch.dtype]:
    """Autocast dtype for `precision` (`bf16` | `fp16` | `fp32`); `None` on CPU or fp32."""
    if not str(device).startswith("cuda") or precision == "fp32":
        return None
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast(device: str, dtype: Optional[torch.dtype]):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=dtype)


def make_optimizer(params, name: str, lr: float, weight_decay: float, betas=(0.9, 0.99)) -> torch.optim.Optimizer:
    if name == "adamw8bit":
        import bitsandbytes as bnb  # `uv add bitsandbytes`

        return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay, betas=betas)
    if name != "adamw":
        raise ValueError(f"Unknown optimizer {name!r} (adamw | adamw8bit)")
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas)
