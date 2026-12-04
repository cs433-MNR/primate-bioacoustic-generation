"""Shared generation output format + AVEX scoring for original-vs-fine-tuned comparisons.

Every fine-tuning module writes:

    <out_dir>/<Species>/<Species>_<CallType>_<i>.wav
    <out_dir>/index.csv      (`;`-delimited, paths relative to <out_dir>, like data/clips_*/index.csv)
    <out_dir>/avex_eval.json (optional)

so original and fine-tuned runs of any model can be scored and compared the same way.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

GEN_FIELDS = ["path", "species", "calltype", "model", "seed", "duration", "prompt_mode", "prompt_clip"]


def clip_relpath(species: str, calltype: str, idx: int) -> str:
    return (Path(species) / f"{species}_{calltype}_{idx:03d}.wav").as_posix()


def write_generation_index(out_dir: Path, rows: Sequence[Dict[str, Any]]) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "index.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=GEN_FIELDS, delimiter=";", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


def run_avex_eval(out_dir: Path, rows: Sequence[Dict[str, Any]], device: str = "auto") -> Dict[str, Any]:
    """Score generated clips with the AVEX species / calltype classifiers vs. their target labels."""
    from eval import evaluate_classification, load_avex_classifier_dict

    out_dir = Path(out_dir)
    clfs = load_avex_classifier_dict(device=device)
    paths: List[str] = [str(out_dir / r["path"]) for r in rows]
    summary: Dict[str, Any] = {}
    for task in ("species", "calltype"):
        res = evaluate_classification(paths, [r[task] for r in rows], task=task, classifier=clfs[task])
        summary[task] = {
            "n_clips": res["n_clips"],
            "accuracy": res["accuracy"],
            "macro_f1": res["macro_f1"],
            "mean_true_prob": res["mean_true_prob"],
            "per_class": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in res["per_class"].items()},
        }
        print(f"AVEX {task:9s}: acc={res['accuracy']:.3f}  macro-F1={res['macro_f1']:.3f}  "
              f"mean p(true)={res['mean_true_prob']:.3f}")
    (out_dir / "avex_eval.json").write_text(json.dumps(summary, indent=2))
    return summary


def maybe_run_avex(enabled: bool, out_dir: Path, rows: Sequence[Dict[str, Any]], device: str) -> None:
    if not enabled:
        return
    try:
        run_avex_eval(out_dir, rows, device)
    except ImportError as e:  # avex extra not installed
        print(f"skipping AVEX eval ({e}); install with `uv sync --extra eval`")
