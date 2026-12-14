"""Full fine-tuning of VampNet (masked acoustic token model on LAC codec tokens) on Taï primate calls.

The VampNet model and LAC codec code are vendored in `third_party/` (MIT licence)."""

from .model import (
    DEFAULT_C2F,
    DEFAULT_CODEC,
    DEFAULT_COARSE,
    decode_tokens,
    label_controls,
    load_codec,
    load_vampnet,
    masked_token_loss,
    sample_tokens,
    save_vampnet,
)

__all__ = [
    "DEFAULT_C2F",
    "DEFAULT_CODEC",
    "DEFAULT_COARSE",
    "decode_tokens",
    "label_controls",
    "load_codec",
    "load_vampnet",
    "masked_token_loss",
    "sample_tokens",
    "save_vampnet",
]
