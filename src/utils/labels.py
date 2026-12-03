"""Centralized label <-> index conversion and task normalization for species and call types.

Supported `task` values:
- `"species"`: primate species (`CLASSES`)
- `"calltype"`: vocalization calltype (`CALL_TYPES`)
- `"both"` (or `("species", "calltype")`): aligned `(species, calltype)` pairs
"""

from typing import Any, List, Sequence, Tuple, Union

import numpy as np
import torch

from common.constants import CALL_TYPES, CLASSES

from .types import LabelItem, TaskArg

_SPECIES_TO_ID = {name: i for i, name in enumerate(CLASSES)}
_CALLTYPE_TO_ID = {name: i for i, name in enumerate(CALL_TYPES)}

IntLike = Union[int, np.integer]
IdInput = Union[IntLike, Sequence[IntLike], np.ndarray, torch.Tensor, Sequence[Tuple[IntLike, IntLike]]]
LabelInput = Union[LabelItem, Sequence[LabelItem], Tuple[LabelItem, LabelItem], Sequence[Tuple[LabelItem, LabelItem]]]


def normalize_task(task: TaskArg) -> str:
    """Normalize a task specifier into `"species"`, `"calltype"`, or `"both"`.

    Args:
        task: Task name (`"species"`, `"calltype"`, `"both"`) or sequence of task names
            such as `("species", "calltype")`.

    Returns:
        str: Canonical task string (`"species"`, `"calltype"`, or `"both"`).
    """
    if isinstance(task, str):
        norm = task.strip().lower()
        if norm in ("species", "calltype", "both"):
            return norm
        raise ValueError(f"Unsupported task {task!r}. Expected 'species', 'calltype', or 'both'.")

    items = {t.strip().lower() for t in task}
    if items == {"species"}:
        return "species"
    if items == {"calltype"}:
        return "calltype"
    if items == {"species", "calltype"}:
        return "both"
    raise ValueError(f"Unsupported task sequence {list(task)!r}.")


def get_label_names(task: TaskArg = "species") -> Union[List[str], Tuple[List[str], List[str]]]:
    """Return canonical class names for `task`.

    Args:
        task: `"species"`, `"calltype"`, `"both"`, or `("species", "calltype")`.
            Defaults to `"species"`.

    Returns:
        list[str] | tuple[list[str], list[str]]: Class names for single tasks, or
            `(species_names, calltype_names)` when `task="both"`.
    """
    resolved = normalize_task(task)
    if resolved == "species":
        return list(CLASSES)
    if resolved == "calltype":
        return list(CALL_TYPES)
    return list(CLASSES), list(CALL_TYPES) # case of both


def _is_int_like(x: Any) -> bool:
    return isinstance(x, (int, np.integer)) or (isinstance(x, (torch.Tensor, np.ndarray)) and x.ndim == 0)


def _to_id(label: LabelItem, lookup: dict[str, int]) -> int:
    return int(label) if _is_int_like(label) else lookup[str(label)]


def label_to_id(
    labels: LabelInput,
    task: TaskArg = "species",
) -> Union[int, List[int], Tuple[int, int], List[Tuple[int, int]]]:
    """Convert species/calltype label(s) into canonical integer ID(s).

    Args:
        labels: Single label (`str` or `int`), sequence of labels, `(species, calltype)`
            tuple, or sequence of `(species, calltype)` pairs (when `task="both"`).
        task: `"species"`, `"calltype"`, `"both"`, or `("species", "calltype")`.
            Defaults to `"species"`.

    Returns:
        int | list[int] | tuple[int, int] | list[tuple[int, int]]: Canonical integer ID(s)
            matching the input shape (`int`/`list[int]` for single tasks, `(sp_id, ct_id)`
            or `list[tuple[int, int]]` for `"both"`).
    """
    resolved = normalize_task(task)
    if resolved == "both":
        if isinstance(labels, tuple) and len(labels) == 2 and isinstance(labels[0], (str, int, np.integer)): # tuple case
            return _to_id(labels[0], _SPECIES_TO_ID), _to_id(labels[1], _CALLTYPE_TO_ID)
        return [(_to_id(sp, _SPECIES_TO_ID), _to_id(ct, _CALLTYPE_TO_ID)) for sp, ct in labels]  # type: ignore[misc]

    lookup = _SPECIES_TO_ID if resolved == "species" else _CALLTYPE_TO_ID
    if isinstance(labels, str) or _is_int_like(labels):
        return _to_id(labels, lookup)  # type: ignore[arg-type]
    return [_to_id(lbl, lookup) for lbl in labels]  # type: ignore[union-attr]


def id_to_label(
    ids: IdInput,
    task: TaskArg = "species",
) -> Union[str, List[str], Tuple[str, str], List[Tuple[str, str]]]:
    """Convert canonical integer ID(s) back into species/calltype label name(s).

    Args:
        ids: Single integer ID (or 0D array/tensor), sequence / 1D array / 1D tensor of IDs,
            `(sp_id, ct_id)` pair, or sequence / 2D `(N, 2)` array of pairs (`task="both"`).
        task: `"species"`, `"calltype"`, `"both"`, or `("species", "calltype")`.
            Defaults to `"species"`.

    Returns:
        str | list[str] | tuple[str, str] | list[tuple[str, str]]: Label name(s) matching
            the input shape.
    """
    resolved = normalize_task(task)
    if resolved == "both":
        if isinstance(ids, (tuple, list, np.ndarray, torch.Tensor)) and len(ids) == 2 and _is_int_like(ids[0]):
            return CLASSES[int(ids[0])], CALL_TYPES[int(ids[1])]
        return [(CLASSES[int(sp)], CALL_TYPES[int(ct)]) for sp, ct in ids]  # type: ignore[misc]

    names = CLASSES if resolved == "species" else CALL_TYPES
    if _is_int_like(ids):
        return names[int(ids)]  # type: ignore[arg-type]
    return [names[int(i)] for i in ids]  # type: ignore[union-attr]


def is_valid_label(label: Any, task: TaskArg = "species") -> bool:
    """Check whether `label` is a known canonical class name (or `(species, calltype)` pair).

    Args:
        label: Candidate string class name, or `(species, calltype)` 2-tuple when `task="both"`.
        task: `"species"`, `"calltype"`, `"both"`, or `("species", "calltype")`.
            Defaults to `"species"`.

    Returns:
        bool: `True` if `label` belongs to the canonical vocabulary for `task`.
    """
    resolved = normalize_task(task)
    if resolved == "both":
        return (
            isinstance(label, tuple)
            and len(label) == 2
            and label[0] in _SPECIES_TO_ID
            and label[1] in _CALLTYPE_TO_ID
        )
    lookup = _SPECIES_TO_ID if resolved == "species" else _CALLTYPE_TO_ID
    return label in lookup


__all__ = [
    "normalize_task",
    "get_label_names",
    "label_to_id",
    "id_to_label",
    "is_valid_label",
]
