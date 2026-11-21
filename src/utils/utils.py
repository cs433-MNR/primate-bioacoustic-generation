"""Shared utility helpers for the `generation/dit` package."""

from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf


def load_dict_config(cfg: DictConfig | str | Path) -> DictConfig:
    """Resolve a Hydra `DictConfig` or load and validate a YAML config file path."""
    if isinstance(cfg, (str, Path)):
        loaded = OmegaConf.load(Path(cfg))
        assert isinstance(loaded, DictConfig), "Expected a mapping YAML config (DictConfig)"
        return loaded
    return cfg


def resolve_device(device: str = "auto") -> str:
    """Resolve `"auto"` to the best available torch device (`cuda`, `mps`, or `cpu`).

    Args:
        device (str, optional): Requested device string (`"auto"`, `"cuda"`, `"mps"`,
            or `"cpu"`). Defaults to `"auto"`.

    Returns:
        str: Concrete PyTorch device string.
    """
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"