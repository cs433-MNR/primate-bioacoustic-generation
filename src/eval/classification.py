"""General AVEX-based classification evaluation for primate bioacoustics.

Reusable across:
- **Generative models** (e.g., `SmallAudioDiT` outputs from `dit.generation.synth`,
  evaluating whether generated calls are classified as their conditioned species/call type)
- **Neural audio codecs** (paired round-trip evaluation in `codec.codec_eval`)
- **Saved `.wav` directories or in-memory PyTorch/NumPy waveform batches**
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from common.classification import per_class_metrics
from utils.audio import is_audio_tuple, load_audio
from utils.labels import get_label_names, id_to_label, label_to_id, normalize_task
from utils.types import AudioBatch, AudioSource, LabelItem, SampleRateArg, WaveformLike
from utils.utils import resolve_device

AVEX_SR = 16000  # Native sample rate expected by AVEX / LinearClassifier


def load_avex_classifier(task: str = "species", device: str = "auto") -> Any:
    """Load the pretrained `taiprimates.classification.LinearClassifier` for `task`."""
    from taiprimates.classification import LinearClassifier

    resolved_task = normalize_task(task)
    if resolved_task == "both":
        raise ValueError("Use `load_avex_classifier_dict` to load both classifiers.")
    dev = resolve_device(device)
    return LinearClassifier.from_pretrained(resolved_task, device=dev)

def load_avex_classifier_dict(device : str = "auto") -> Dict[str, Any]:
    """Load the pretrained `taiprimates.classification.LinearClassifier` for both task, returning a dictionary {"species", "calltype"}."""
    dev = resolve_device(device)
    return {
        "species" : load_avex_classifier("species", device = dev),
        "calltype": load_avex_classifier("calltype", device = dev),
    }


def _split_waveform_batch(wav: WaveformLike) -> List[WaveformLike]:
    """Split a 1D `(T,)`, 2D `(N, T)`, or 3D `(N, C, T)` waveform into per-clip items."""
    if wav.ndim == 1:
        return [wav]
    if wav.ndim in (2, 3):
        return [wav[i] for i in range(wav.shape[0])] # list of (T, ) or (C, T)
    raise ValueError(f"Unsupported waveform shape {tuple(wav.shape)}; expected 1D, 2D, or 3D.")


def _resolve_audio_items(
    audio: AudioBatch,
    sr: Optional[SampleRateArg] = None,
) -> List[Tuple[AudioSource, Optional[int]]]:
    """Unpack any `AudioBatch` variant into per-clip `(AudioSource, item_sr)` pairs."""
    resolved_sr: Optional[SampleRateArg] = sr
    if is_audio_tuple(audio):  # (wav_or_batch, sr)
        batch_wav, tuple_sr = audio[0], int(audio[1])  # type: ignore[index]
        if resolved_sr is None:
            resolved_sr = tuple_sr
        items: Sequence[AudioSource] = _split_waveform_batch(batch_wav)
    elif isinstance(audio, (torch.Tensor, np.ndarray)):  # bare WaveformLike
        items = _split_waveform_batch(audio)
    elif isinstance(audio, (str, Path)):  # single PathLike
        items = [audio]
    else:  # Sequence[AudioSource]
        items = list(audio)

    if not items:
        raise ValueError("`audio` batch must not be empty.")

    sr_is_seq = isinstance(resolved_sr, Sequence) and not isinstance(resolved_sr, (str, bytes))
    if sr_is_seq and len(resolved_sr) != len(items):  # type: ignore[arg-type]
        raise ValueError(
            f"Length of `sr` ({len(resolved_sr)}) must match number of audio clips ({len(items)})."  # type: ignore[arg-type]
        )

    resolved: List[Tuple[AudioSource, Optional[int]]] = []
    for idx, item in enumerate(items):
        if isinstance(item, (str, Path)) or is_audio_tuple(item):
            item_sr: Optional[int] = None
        else:
            item_sr = (
                int(resolved_sr[idx])  # type: ignore[index]
                if sr_is_seq
                else (int(resolved_sr) if resolved_sr is not None else None)  # type: ignore[arg-type]
            )
        resolved.append((item, item_sr))
    return resolved


def _normalize_audio_batch(
    audio: AudioBatch,
    sr: Optional[SampleRateArg] = None,
) -> List[Tuple[torch.Tensor, int]]:
    """Convert any `AudioBatch` into a list of mono CPU `(wav, sr)` `AudioTuple`s at native `sr`."""
    clips: List[Tuple[torch.Tensor, int]] = []
    for item, item_sr in _resolve_audio_items(audio, sr=sr):
        raw = item[0] if is_audio_tuple(item) else item  # type: ignore[index]
        if isinstance(raw, (torch.Tensor, np.ndarray)) and raw.ndim == 3 and raw.shape[0] != 1:
            raise ValueError(
                f"Expected a single clip inside sequence, got batched 3D waveform of shape {tuple(raw.shape)}."
            )
        wav, clip_sr = load_audio(item, sr=item_sr, target_channels=1, ndim=2, device="cpu")
        clips.append((wav.detach(), clip_sr))
    return clips


def _to_mono_16k_np(item: AudioSource, sr: Optional[int] = None) -> np.ndarray:
    """Convert a `.wav` path, `AudioTuple`, `torch.Tensor`, or `np.ndarray` to 1D 16 kHz array."""
    raw = item[0] if is_audio_tuple(item) else item  # type: ignore[index]
    if isinstance(raw, (torch.Tensor, np.ndarray)) and raw.ndim == 3 and raw.shape[0] != 1:
        raise ValueError(
            f"Expected a single clip inside sequence, got batched 3D waveform of shape {tuple(raw.shape)}."
        )
    wav, _ = load_audio(item, sr=sr, target_sr=AVEX_SR, target_channels=1, ndim=1, device="cpu")
    return wav.detach().numpy()  # (T,)


def prepare_audio_for_avex(
    audio: AudioBatch,
    sr: Optional[SampleRateArg] = None,
) -> List[np.ndarray]:
    """Normalize audio input(s) into 1D 16 kHz float32 NumPy arrays for AVEX.

    Handles every variant of `AudioBatch`:
    - Single `PathLike` (`str | Path`) or `Sequence[PathLike]`
    - Single or batched `WaveformLike` (`(T,)`, `(N, T)`, or `(N, C, T)`) or `Sequence[WaveformLike]`
    - Single or batched `AudioTuple` `(waveform_or_batch, sr)` or `Sequence[AudioTuple]`
    - Any mixed `Sequence[AudioSource]`

    Args:
        audio: Single audio source or batch/sequence of audio sources (`AudioBatch`).
        sr: Sample rate in Hz (single int for all bare waveforms, sequence of ints matching
            `len(audio)`, or `None` when all items are file paths or `AudioTuple`s).

    Returns:
        list[np.ndarray]: Mono 16 kHz float32 waveforms ready for `LinearClassifier`.
    """
    return [
        _to_mono_16k_np(item, sr=item_sr)
        for item, item_sr in _resolve_audio_items(audio, sr=sr)
    ]


def _encode_labels(
    labels: Union[LabelItem, Sequence[LabelItem]],
    task: str,
) -> np.ndarray:
    """Convert a label or sequence of integer indices / string class names into an integer array."""
    seq: Sequence[LabelItem] = [labels] if isinstance(labels, (int, np.integer, str)) else labels
    return np.array(label_to_id(seq, task=task), dtype=int)


def _predict_from_inputs(
    inputs: Any,
    task: str,
    classifier: Any,
    *,
    sr: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Run `classifier.predict_proba` on prepared 16 kHz waveforms or AVEX embeddings."""
    resolved_task = normalize_task(task)
    label_names = get_label_names(resolved_task)
    probs = classifier.predict_proba(inputs, sr=sr)  # probabilities (N, n_classes)

    clf_classes = list(classifier.classes_)
    col_order = [clf_classes.index(c) for c in label_names]
    probs = probs[:, col_order]  # reorder according to label_names (N, n_classes)

    y_pred = probs.argmax(axis=1)  # predicted class indices (N,)
    pred_names: List[str] = id_to_label(y_pred, task=resolved_task)  # type: ignore[assignment]
    return probs, y_pred, pred_names


def classify_avex(
    audio: AudioBatch,
    sr: Optional[SampleRateArg] = None,
    task: str = "species",
    classifier: Optional[Any] = None,
    device: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Classify audio clip(s) with the pretrained AVEX `LinearClassifier`.

    Args:
        audio: Single `.wav` path, `WaveformLike`, `AudioTuple`, or a sequence of any
            `AudioSource` (`AudioBatch`).
        sr: Sample rate(s) of bare waveforms (`None` if `audio` uses file paths or `AudioTuple`s).
        task: `"species"` or `"calltype"`.
        classifier: Optional preloaded `LinearClassifier` (loaded automatically if `None`).
        device: Torch device used if `classifier` must be loaded.

    Returns:
        tuple[np.ndarray, np.ndarray, list[str]]: `(probs, y_pred, pred_names)` where `probs`
            has shape `(N, n_classes)` aligned to `get_label_names(task)`.
    """
    resolved_task = normalize_task(task)
    if resolved_task == "both":
        raise ValueError("Use `paired_avex` for task='both'.")
    if classifier is None:
        classifier = load_avex_classifier(task=resolved_task, device=device)

    wavs_16k = prepare_audio_for_avex(audio, sr=sr)  # list of N mono 16 kHz arrays (T_i,)
    return _predict_from_inputs(wavs_16k, task=resolved_task, classifier=classifier, sr=AVEX_SR)


def paired_avex(
    audio: AudioBatch,
    sr: Optional[SampleRateArg] = None,
    classifiers: Optional[Dict[str, Any]] = None,
    device: str = "auto",
) -> Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]]:
    """Run both `"species"` and `"calltype"` AVEX classifiers on the same audio batch.

    Computes the AVEX BEATs embeddings once and shares them across both linear heads to
    avoid running the audio encoder twice.

    Args:
        audio: Single `.wav` path, `WaveformLike`, `AudioTuple`, or a sequence of any
            `AudioSource` (`AudioBatch`).
        sr: Sample rate(s) of bare waveforms (`None` if `audio` uses file paths or `AudioTuple`s).
        classifiers: Optional mapping `{"species": clf_sp, "calltype": clf_ct}` of preloaded
            `LinearClassifier` instances (any missing head is loaded automatically).
        device: Torch device used if any classifier must be loaded.

    Returns:
        dict[str, tuple[np.ndarray, np.ndarray, list[str]]]: Mapping with keys `"species"` and
            `"calltype"`, each holding `(probs, y_pred, pred_names)` aligned to
            `get_label_names(task)`.
    """
    wavs_16k = prepare_audio_for_avex(audio, sr=sr)

    tasks = ("species", "calltype")
    loaded: Dict[str, Any] = {
        task: (
            classifiers[task]
            if classifiers is not None and classifiers.get(task) is not None
            else load_avex_classifier(task=task, device=device)
        )
        for task in tasks
    }

    first_clf = loaded[tasks[0]]
    # Speed up by computing the AVEX embedding only once using embed and path them boht in the class heads
    if hasattr(first_clf, "embed"):
        inputs: Any = first_clf.embed(wavs_16k, sr=AVEX_SR)  # (N, 768) computed once
        pred_sr: Optional[int] = None
    else:
        inputs = wavs_16k
        pred_sr = AVEX_SR

    return {
        task: _predict_from_inputs(inputs, task=task, classifier=loaded[task], sr=pred_sr)
        for task in tasks
    }

def paired_avex_dict(
    audio: AudioBatch,
    sr: Optional[SampleRateArg] = None,
    classifiers: Optional[Dict[str, Any]] = None,
    device: str = "auto",
    with_audio: bool = True,
) -> List[Dict[str, Any]]:
    """Run joint `"species"` + `"calltype"` AVEX classification and return per-clip records.

    When `with_audio=True`, normalizes every `AudioBatch` variant (single/list of paths, bare
    waveforms, or single/batched `AudioTuple`s) once so each returned dict stores a `(wav, sr)`
    `AudioTuple` at native sample rate under `"audio"`. When `with_audio=False`, skips retaining
    native waveforms in memory and omits the `"audio"` key.

    Args:
        audio: Single audio source or batch/sequence of audio sources (`AudioBatch`).
        sr: Sample rate(s) of bare waveforms (`None` for file paths or `AudioTuple`s).
        classifiers: Optional mapping `{"species": clf_sp, "calltype": clf_ct}`.
        device: Torch device used if any classifier must be loaded.
        with_audio: If `True` (default), includes each clip's `(wav, sr)` `AudioTuple` under
            `"audio"`. Set to `False` to omit `"audio"` and avoid holding waveforms in memory.

    Returns:
        list[dict[str, Any]]: One dict per clip containing `"class"` (`(species_name, call_name)`),
            `"species"`, `"call"`, and (when `with_audio=True`) `"audio"` (`(wav, sr)` `AudioTuple`).
    """
    if with_audio:
        audio_clips: Optional[List[Tuple[torch.Tensor, int]]] = _normalize_audio_batch(audio, sr=sr)
        pair_res = paired_avex(audio=audio_clips, classifiers=classifiers, device=device)
    else:
        audio_clips = None
        pair_res = paired_avex(audio=audio, sr=sr, classifiers=classifiers, device=device)

    return [
        {
            **({"audio": audio_clips[idx]} if audio_clips is not None else {}),
            "class": (species[2], call[2]),
            "species": {
                "probabilities": species[0],
                "y_pred": int(species[1]),
                "pred_names": species[2],
            },
            "call": {
                "probabilities": call[0],
                "y_pred": int(call[1]),
                "pred_names": call[2],
            },
        }
        for idx, (species, call) in enumerate(
            zip(zip(*pair_res["species"]), zip(*pair_res["calltype"]))
        )
    ]




def evaluate_classification(
    audio: AudioBatch,
    labels: Union[LabelItem, Sequence[LabelItem]],
    sr: Optional[SampleRateArg] = None,
    task: str = "species",
    classifier: Optional[Any] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Evaluate classification accuracy, confidence, macro-F1, and per-class metrics.

    Ideal for evaluating generated audio (e.g., `dit.generation.synth` outputs) against
    the target `(species, calltype)` conditioning labels.

    Args:
        audio: Generated or real clip(s) (`AudioBatch`: path, waveform, `AudioTuple`, or sequence).
        labels: Ground-truth or target class label(s) (indices or string names).
        sr: Sample rate(s) for bare waveforms (`None` for file paths or `AudioTuple`s).
        task: `"species"` or `"calltype"`.
        classifier: Optional preloaded `LinearClassifier`.
        device: Torch device used if `classifier` must be loaded.

    Returns:
        dict: Contains `task`, `n_clips`, `accuracy`, `macro_f1`, `mean_true_prob`,
            `per_class`, `y_true`, `y_pred`, and `probs`.
    """
    resolved_task = normalize_task(task)
    label_names = get_label_names(resolved_task)
    n_classes = len(label_names)
    y_true = _encode_labels(labels, resolved_task)

    probs, y_pred, _ = classify_avex(
        audio=audio, sr=sr, task=resolved_task, classifier=classifier, device=device
    )
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Number of labels ({len(y_true)}) must match number of audio clips ({len(y_pred)})."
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


def _summarize_paired_from_preds(
    ref_probs: np.ndarray,
    ref_pred: np.ndarray,
    est_probs: np.ndarray,
    est_pred: np.ndarray,
    y_true: np.ndarray,
    label_names: Sequence[str],
    *,
    drop_zero_support: bool = False,
) -> Dict[str, Any]:
    """Compute paired classification summary metrics from aligned predictions and probabilities."""
    n_classes = len(label_names)
    ref_metrics = per_class_metrics(y_true, ref_pred, n_classes)
    est_metrics = per_class_metrics(y_true, est_pred, n_classes)

    raw_acc = float((ref_pred == y_true).mean())
    recon_acc = float((est_pred == y_true).mean())
    raw_macro_f1 = float(np.mean([m["f1"] for m in ref_metrics.values() if m["support"] > 0]))
    recon_macro_f1 = float(np.mean([m["f1"] for m in est_metrics.values() if m["support"] > 0]))
    agreement = float((ref_pred == est_pred).mean())

    idx = np.arange(len(y_true))
    mean_prob_drop = float(np.mean(ref_probs[idx, y_true] - est_probs[idx, y_true]))
    per_class = {
        label_names[i]: est_metrics[i]
        for i in range(n_classes)
        if not drop_zero_support or est_metrics[i]["support"] > 0
    }

    return {
        "n_clips": len(y_true),
        "raw_acc": raw_acc,
        "recon_acc": recon_acc,
        "acc_drop": raw_acc - recon_acc,
        "agreement": agreement,
        "mean_prob_drop": mean_prob_drop,
        "raw_macro_f1": raw_macro_f1,
        "recon_macro_f1": recon_macro_f1,
        "per_class": per_class,
    }


def evaluate_paired_classification(
    ref_audio: Optional[AudioBatch],
    est_audio: AudioBatch,
    labels: Union[LabelItem, Sequence[LabelItem]],
    ref_sr: Optional[SampleRateArg] = None,
    est_sr: Optional[SampleRateArg] = None,
    task: str = "species",
    classifier: Optional[Any] = None,
    device: str = "auto",
    ref_preds: Optional[Tuple[np.ndarray, np.ndarray, List[str]]] = None,
) -> Dict[str, Any]:
    """Compare AVEX classification between reference and reconstructed/edited audio pairs.

    Used by `codec.codec_eval` (raw vs. codec-reconstructed) and suitable for editing /
    attribute-transfer evaluation. Pass precomputed `ref_preds` (from `classify_avex`) to
    avoid re-running AVEX on the same reference clips when benchmarking multiple codecs.

    Args:
        ref_audio: Reference audio batch (`None` allowed when `ref_preds` is provided).
        est_audio: Reconstructed or edited audio batch.
        labels: Ground-truth class label(s) (indices or string names).
        ref_sr: Sample rate(s) for bare reference waveforms.
        est_sr: Sample rate(s) for bare reconstructed waveforms.
        task: `"species"` or `"calltype"`.
        classifier: Optional preloaded `LinearClassifier`.
        device: Torch device used if `classifier` must be loaded.
        ref_preds: Optional cached `(probs, y_pred, pred_names)` tuple from `classify_avex`
            on the reference clips.

    Returns:
        dict: Contains `n_clips`, `raw_acc`, `recon_acc`, `acc_drop`, `agreement`,
            `mean_prob_drop`, `raw_macro_f1`, `recon_macro_f1`, and `per_class`.
    """
    resolved_task = normalize_task(task)
    label_names = get_label_names(resolved_task)
    y_true = _encode_labels(labels, resolved_task)

    if classifier is None:
        classifier = load_avex_classifier(task=resolved_task, device=device)

    if ref_preds is not None:
        ref_probs, ref_pred, _ = ref_preds
    else:
        if ref_audio is None:
            raise ValueError("Either `ref_audio` or `ref_preds` must be provided.")
        ref_probs, ref_pred, _ = classify_avex(
            audio=ref_audio, sr=ref_sr, task=resolved_task, classifier=classifier, device=device
        )

    est_probs, est_pred, _ = classify_avex(
        audio=est_audio, sr=est_sr, task=resolved_task, classifier=classifier, device=device
    )

    if len(y_true) != len(ref_pred) or len(y_true) != len(est_pred):
        raise ValueError(
            f"Label count ({len(y_true)}) must match ref ({len(ref_pred)}) "
            f"and est ({len(est_pred)}) audio clip counts."
        )

    return _summarize_paired_from_preds(
        ref_probs=ref_probs,
        ref_pred=ref_pred,
        est_probs=est_probs,
        est_pred=est_pred,
        y_true=y_true,
        label_names=label_names,
    )


def evaluate_joint_paired_classification(
    ref_audio: Optional[AudioBatch],
    est_audio: AudioBatch,
    species_labels: Union[LabelItem, Sequence[LabelItem]],
    calltype_labels: Union[LabelItem, Sequence[LabelItem]],
    ref_sr: Optional[SampleRateArg] = None,
    est_sr: Optional[SampleRateArg] = None,
    classifiers: Optional[Dict[str, Any]] = None,
    device: str = "auto",
    ref_preds: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]]] = None,
) -> Dict[str, Any]:
    """Compare both singular (`species`, `calltype`) and joint `(species, calltype)` AVEX metrics.

    Uses `paired_avex` so the AVEX BEATs backbone runs only once for `ref_audio` and once for
    `est_audio` (or skips `ref_audio` entirely when cached `ref_preds` from `paired_avex` is
    supplied), then reports three separate paired evaluation summaries:
    - `"species"`: singular species preservation metrics
    - `"calltype"`: singular call-type preservation metrics
    - `"joint"`: joint `(species, calltype)` preservation metrics (correct iff both heads match;
      joint probability `P(species) * P(calltype)`)

    Returns:
        dict: Contains `n_clips`, `species`, `calltype`, and `joint` metric dictionaries.
    """
    sp_names = get_label_names("species")
    ct_names = get_label_names("calltype")
    y_true_sp = _encode_labels(species_labels, "species")
    y_true_ct = _encode_labels(calltype_labels, "calltype")
    if len(y_true_sp) != len(y_true_ct):
        raise ValueError(
            f"Length of `species_labels` ({len(y_true_sp)}) must match "
            f"`calltype_labels` ({len(y_true_ct)})."
        )

    loaded: Dict[str, Any] = {
        t: (
            classifiers[t]
            if classifiers is not None and classifiers.get(t) is not None
            else load_avex_classifier(task=t, device=device)
        )
        for t in ("species", "calltype")
    }

    if ref_preds is not None:
        ref_pair = ref_preds
    else:
        if ref_audio is None:
            raise ValueError("Either `ref_audio` or `ref_preds` must be provided.")
        ref_pair = paired_avex(audio=ref_audio, sr=ref_sr, classifiers=loaded, device=device)
    est_pair = paired_avex(audio=est_audio, sr=est_sr, classifiers=loaded, device=device)

    ref_sp_probs, ref_sp_pred, _ = ref_pair["species"]
    est_sp_probs, est_sp_pred, _ = est_pair["species"]
    ref_ct_probs, ref_ct_pred, _ = ref_pair["calltype"]
    est_ct_probs, est_ct_pred, _ = est_pair["calltype"]

    if len(y_true_sp) != len(ref_sp_pred) or len(y_true_sp) != len(est_sp_pred):
        raise ValueError(
            f"Label count ({len(y_true_sp)}) must match ref ({len(ref_sp_pred)}) "
            f"and est ({len(est_sp_pred)}) audio clip counts."
        )

    species_res = _summarize_paired_from_preds(
        ref_sp_probs, ref_sp_pred, est_sp_probs, est_sp_pred, y_true_sp, sp_names
    )
    calltype_res = _summarize_paired_from_preds(
        ref_ct_probs, ref_ct_pred, est_ct_probs, est_ct_pred, y_true_ct, ct_names
    )

    n_ct = len(ct_names)
    joint_names = [f"{sp} / {ct}" for sp in sp_names for ct in ct_names]
    y_true_joint = y_true_sp * n_ct + y_true_ct
    ref_joint_pred = ref_sp_pred * n_ct + ref_ct_pred
    est_joint_pred = est_sp_pred * n_ct + est_ct_pred
    ref_joint_probs = (ref_sp_probs[:, :, None] * ref_ct_probs[:, None, :]).reshape(len(y_true_sp), -1)
    est_joint_probs = (est_sp_probs[:, :, None] * est_ct_probs[:, None, :]).reshape(len(y_true_sp), -1)

    joint_res = _summarize_paired_from_preds(
        ref_joint_probs,
        ref_joint_pred,
        est_joint_probs,
        est_joint_pred,
        y_true_joint,
        joint_names,
        drop_zero_support=True,
    )

    return {
        "n_clips": len(y_true_sp),
        "species": species_res,
        "calltype": calltype_res,
        "joint": joint_res,
    }


def print_per_class_report(per_class: Dict[str, Dict[str, Any]], indent: str = "    ") -> None:
    """Pretty-print per-class precision, recall, and F1 scores."""
    active = [(name, m) for name, m in per_class.items() if m["support"] > 0]
    col_w = max(12, max((len(name) for name, _ in active), default=12))
    for cls_name, m in active:
        print(
            f"{indent}{cls_name:{col_w}s} (n={m['support']:3d}): "
            f"P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}"
        )
