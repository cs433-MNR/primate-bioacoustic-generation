"""Shared utility helpers for config loading, precedence resolution, and device selection."""

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
from omegaconf import DictConfig, OmegaConf

from .types import ConfigSource


def load_dict_config(cfg: ConfigSource) -> DictConfig:
    """Resolve a Hydra `DictConfig` or load and validate a YAML config file path."""
    if isinstance(cfg, (str, Path)):
        loaded = OmegaConf.load(Path(cfg))
        assert isinstance(loaded, DictConfig), "Expected a mapping YAML config (DictConfig)"
        return loaded
    return cfg


def load_config_section(
    cfg: Optional[ConfigSource],
    section: Optional[str] = None,
) -> Tuple[Dict[str, Any], Optional[DictConfig]]:
    """Load an optional Hydra/YAML config and extract a resolved plain dict for `section`.

    Args:
        cfg: Optional Hydra `DictConfig` or path to a `.yaml` file.
        section: Optional top-level section name (e.g., `"data"`, `"generation"`,
            `"extract_denoise"`). If present in `cfg`, that sub-mapping is extracted;
            otherwise the full config mapping is used.

    Returns:
        tuple[dict[str, Any], DictConfig | None]: `(section_dict, full_loaded_cfg)`.
            Returns `({}, None)` when `cfg` is `None`.
    """
    if cfg is None:
        return {}, None
    loaded = load_dict_config(cfg)
    raw = loaded[section] if (section is not None and section in loaded) else loaded
    section_dict = OmegaConf.to_container(raw, resolve=True)
    if not isinstance(section_dict, dict):
        raise ValueError(f"Expected mapping config for section {section!r}, got {type(section_dict).__name__}")
    return {str(k): v for k, v in section_dict.items()}, loaded


def pick_config(
    val: Any,
    cfg: Mapping[str, Any],
    key: str,
    default: Any = None,
) -> Any:
    """Resolve a parameter with precedence: explicit `val` > `cfg[key]` > `default`.

    Treats only `None` as unset, preserving falsy values such as `False`, `0`, or `""`.
    """
    if val is not None:
        return val
    if key in cfg and cfg[key] is not None:
        return cfg[key]
    return default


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