"""General AVEX-based classification evaluation for primate bioacoustics.

Reusable across:
- **Generative models** (e.g., `SmallAudioDiT` outputs from `dit.generation.synth`,
  evaluating whether generated calls are classified as their conditioned species/call type)
- **Neural audio codecs** (paired round-trip evaluation in `codec.codec_eval`)
- **Saved `.wav` directories or in-memory PyTorch/NumPy waveform batches**
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from common.classification import per_class_metrics
from common.constants import CALL_TYPES, CLASSES
from utils.audio import is_audio_tuple, load_audio
from utils.types import AudioBatch, AudioSource, LabelItem, SampleRateArg
from utils.utils import resolve_device

AVEX_SR = 16000  # Native sample rate expected by AVEX / LinearClassifier


def get_label_names(task: str = "species") -> List[str]:
    """Return canonical class names for `task` (`"species"` or `"calltype"`)."""
    if task == "species":
        return list(CLASSES)
    if task == "calltype":
        return list(CALL_TYPES)
    raise ValueError(f"Unsupported task {task!r}. Expected 'species' or 'calltype'.")


def load_avex_classifier(task: str = "species", device: str = "auto") -> Any:
    """Load the pretrained `taiprimates.classification.LinearClassifier` for `task`."""
    from taiprimates.classification import LinearClassifier

    dev = resolve_device(device)
    return LinearClassifier.from_pretrained(task, device=dev)


def _to_mono_16k_np(item: AudioSource, sr: Optional[int] = None) -> np.ndarray:
    """Convert a `.wav` path, `AudioTuple`, `torch.Tensor`, or `np.ndarray` to 1D 16 kHz array."""
    wav, _ = load_audio(item, sr=sr, target_sr=AVEX_SR, target_channels=1, ndim=1, device="cpu")
    return wav.detach().numpy()  # (T,)


def prepare_audio_for_avex(
    audio: AudioBatch,
    sr: Optional[SampleRateArg] = None,
) -> List[np.ndarray]:
    """Normalize a batch of waveforms, `AudioTuple`s, or file paths into 1D 16 kHz arrays for AVEX.

    Args:
        audio: A batched tensor `(N, T)` / `(N, C, T)`, an `AudioTuple` `(waveform_or_batch, sr)`,
            or a sequence of `.wav` paths, `AudioTuple`s, `torch.Tensor`s, or `np.ndarray`s.
        sr: Sample rate in Hz (single int for all items, sequence of ints per item, or
            `None` when items are file paths or `AudioTuple`s).

    Returns:
        list[np.ndarray]: Mono 16 kHz float32 waveforms ready for `LinearClassifier`.
    """
    resolved_sr: Optional[SampleRateArg] = sr
    if is_audio_tuple(audio):
        batch_wav, tuple_sr = audio[0], int(audio[1])  # type: ignore[index]
        if resolved_sr is None:
            resolved_sr = tuple_sr
        if batch_wav.ndim == 1:
            items: Sequence[AudioSource] = [batch_wav]
        elif batch_wav.ndim in (2, 3):
            items = [batch_wav[i] for i in range(batch_wav.shape[0])]
        else:
            raise ValueError(f"Unsupported batch waveform shape {tuple(batch_wav.shape)}")
    elif isinstance(audio, (torch.Tensor, np.ndarray)):
        if audio.ndim == 1:
            items = [audio]
        elif audio.ndim in (2, 3):
            items = [audio[i] for i in range(audio.shape[0])]
        else:
            raise ValueError(f"Unsupported batch tensor shape {tuple(audio.shape)}")
    elif isinstance(audio, (str, Path)):
        items = [audio]
    else:
        items = list(audio)

    wavs_16k: List[np.ndarray] = []
    for idx, item in enumerate(items):
        if is_audio_tuple(item):
            item_sr: Optional[int] = None
        else:
            item_sr = resolved_sr[idx] if isinstance(resolved_sr, Sequence) else resolved_sr
        wavs_16k.append(_to_mono_16k_np(item, sr=item_sr))
    return wavs_16k


def _encode_labels(labels: Sequence[LabelItem], label_names: Sequence[str]) -> np.ndarray:
    """Convert a sequence of integer indices or string class names into an integer array."""
    encoded = [
        int(lbl) if isinstance(lbl, (int, np.integer)) else label_names.index(str(lbl))
        for lbl in labels
    ]
    return np.array(encoded, dtype=int)


def classify_avex(
    audio: AudioBatch,
    sr: Optional[SampleRateArg] = None,
    task: str = "species",
    classifier: Optional[Any] = None,
    device: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Classify audio clips with the pretrained AVEX `LinearClassifier`.

    Args:
        audio: Batched tensor `(N, C, T)` / `(N, T)`, `AudioTuple`, or sequence of
            `.wav` paths / `AudioTuple`s / waveforms.
        sr: Sample rate(s) of bare waveforms (`None` if `audio` uses file paths or `AudioTuple`s).
        task: `"species"` or `"calltype"`.
        classifier: Optional preloaded `LinearClassifier` (loaded automatically if `None`).
        device: Torch device used if `classifier` must be loaded.

    Returns:
        tuple[np.ndarray, np.ndarray, list[str]]: `(probs, y_pred, pred_names)` where `probs`
            has shape `(N, n_classes)` aligned to `get_label_names(task)`.
    """
    label_names = get_label_names(task)
    if classifier is None:
        classifier = load_avex_classifier(task=task, device=device)

    wavs_16k = prepare_audio_for_avex(audio, sr=sr) # mono cahnnel (N, T)
    probs = classifier.predict_proba(wavs_16k, sr=AVEX_SR) # table of probaiblities (N, N_classes)

    clf_classes = list(classifier.classes_)
    col_order = [clf_classes.index(c) for c in label_names]
    probs = probs[:, col_order] # reorder according to label_names (N, N_classes)

    y_pred = probs.argmax(axis=1) # predicted class (N, )
    pred_names = [label_names[int(i)] for i in y_pred] # predicted label (N, )
    return probs, y_pred, pred_names


def evaluate_classification(
    audio: AudioBatch,
    labels: Sequence[LabelItem],
    sr: Optional[SampleRateArg] = None,
    task: str = "species",
    classifier: Optional[Any] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Evaluate classification accuracy, confidence, macro-F1, and per-class metrics.

    Ideal for evaluating generated audio (e.g., `dit.generation.synth` outputs) against
    the target `(species / call_type)` conditioning labels.

    Args:
        audio: Generated or real clips (batched tensor, `AudioTuple`, or sequence of
            paths / `AudioTuple`s / waveforms).
        labels: Ground-truth or target class labels (indices or string names).
        sr: Sample rate(s) for bare waveforms (`None` for file paths or `AudioTuple`s).
        task: `"species"` or `"calltype"`.
        classifier: Optional preloaded `LinearClassifier`.
        device: Torch device used if `classifier` must be loaded.

    Returns:
        dict: Contains `task`, `n_clips`, `accuracy`, `macro_f1`, `mean_true_prob`,
            `per_class`, `y_true`, `y_pred`, and `probs`.
    """
    label_names = get_label_names(task)
    n_classes = len(label_names)
    y_true = _encode_labels(labels, label_names)

    probs, y_pred, _ = classify_avex(
        audio=audio, sr=sr, task=task, classifier=classifier, device=device
    )

    metrics = per_class_metrics(y_true, y_pred, n_classes)
    accuracy = float((y_pred == y_true).mean())
    true_probs = probs[np.arange(len(y_true)), y_true]
    mean_true_prob = float(np.mean(true_probs))
    macro_f1 = float(np.mean([m["f1"] for m in metrics.values() if m["support"] > 0]))

    return {
        "task": task,
        "n_clips": len(y_true),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "mean_true_prob": mean_true_prob,
        "per_class": {label_names[i]: metrics[i] for i in range(n_classes)},
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs,
    }


def evaluate_paired_classification(
    ref_audio: AudioBatch,
    est_audio: AudioBatch,
    labels: Sequence[LabelItem],
    ref_sr: Optional[SampleRateArg] = None,
    est_sr: Optional[SampleRateArg] = None,
    task: str = "species",
    classifier: Optional[Any] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Compare AVEX classification between reference and reconstructed/edited audio pairs.

    Used by `codec.codec_eval` (raw vs. codec-reconstructed) and suitable for editing /
    attribute-transfer evaluation.

    Returns:
        dict: Contains `n_clips`, `raw_acc`, `recon_acc`, `acc_drop`, `agreement`,
            `mean_prob_drop`, `raw_macro_f1`, `recon_macro_f1`, and `per_class`.
    """
    if classifier is None:
        classifier = load_avex_classifier(task=task, device=device)

    ref_res = evaluate_classification(
        audio=ref_audio, labels=labels, sr=ref_sr, task=task, classifier=classifier
    )
    est_res = evaluate_classification(
        audio=est_audio, labels=labels, sr=est_sr, task=task, classifier=classifier
    )

    y_true = ref_res["y_true"]
    agreement = float((ref_res["y_pred"] == est_res["y_pred"]).mean())
    ref_true_probs = ref_res["probs"][np.arange(len(y_true)), y_true]
    est_true_probs = est_res["probs"][np.arange(len(y_true)), y_true]
    mean_prob_drop = float(np.mean(ref_true_probs - est_true_probs))

    return {
        "n_clips": ref_res["n_clips"],
        "raw_acc": ref_res["accuracy"],
        "recon_acc": est_res["accuracy"],
        "acc_drop": ref_res["accuracy"] - est_res["accuracy"],
        "agreement": agreement,
        "mean_prob_drop": mean_prob_drop,
        "raw_macro_f1": ref_res["macro_f1"],
        "recon_macro_f1": est_res["macro_f1"],
        "per_class": est_res["per_class"],
    }


def print_per_class_report(per_class: Dict[str, Dict[str, Any]], indent: str = "    ") -> None:
    """Pretty-print per-class precision, recall, and F1 scores."""
    for cls_name, m in per_class.items():
        if m["support"] > 0:
            print(
                f"{indent}{cls_name:12s} (n={m['support']:3d}): "
                f"P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}"
            )
