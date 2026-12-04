"""Checkpoint path resolution shared by the fine-tuning modules."""

from pathlib import Path


def resolve_path(spec: str) -> Path:
    """`hf://<org>/<repo>/<file path>` -> downloaded local path (HF cache); else a local path."""
    spec = str(spec)
    if spec.startswith("hf://"):
        from huggingface_hub import hf_hub_download

        parts = spec[len("hf://") :].split("/")
        if len(parts) < 3:
            raise ValueError(f"Expected hf://<org>/<repo>/<file>, got {spec!r}")
        return Path(hf_hub_download(repo_id="/".join(parts[:2]), filename="/".join(parts[2:])))
    path = Path(spec)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path
