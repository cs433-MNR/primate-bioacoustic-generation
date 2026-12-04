"""YAML config + dotted CLI overrides (`a.b=c`), with an optional `--config <yaml>` switch."""

import sys
from pathlib import Path
from typing import List, Optional

from omegaconf import DictConfig, OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_cfg(default_config: Path, argv: Optional[List[str]] = None) -> DictConfig:
    argv = list(sys.argv[1:] if argv is None else argv)
    cfg_path = Path(default_config)
    if "--config" in argv:
        i = argv.index("--config")
        cfg_path = Path(argv[i + 1])
        del argv[i : i + 2]
    cfg = OmegaConf.load(cfg_path)
    if argv:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(argv))
    return cfg
