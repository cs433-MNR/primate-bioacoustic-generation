"""Google Perch 2.0 bioacoustic embedding extraction and linear-probe evaluation.

Provides an independent, 32 kHz (60 Hz - 16 kHz) multi-taxa bioacoustic embedding space
(EfficientNet-B3, 1536-d) to complement AVEX (16 kHz BEATs Transformer, 768-d) in
cross-model evaluation:

- **Full-bandwidth coverage**: Captures primate harmonics up to 16 kHz (well above AVEX's
  8 kHz Nyquist and covering the full 11.025 kHz Nyquist of 22.05 kHz MixIT recordings).
- **Zero TensorFlow dependency**: Runs the ONNX export of Perch 2.0 (`justinchuby/Perch-onnx`)
  via `onnxruntime` and `huggingface_hub`.
- **Encoder-agnostic compatibility**: Returns `(N, 1536)` float32 arrays ready for all
  distribution, diversity, and memorization metrics in `eval.metrics`, plus lightweight
  scikit-learn linear probes (`fit_perch_probes` / `predict_perch_probes`) for an
  independent RQ1 semantic controllability judge.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from tqdm.auto import tqdm

from utils.audio import load_audio
from utils.labels import get_label_names, id_to_label, label_to_id, normalize_task
from utils.types import ArrayLike, AudioBatch, AudioSource, LabelItem, PathLike, SampleRateArg

from .classification import _resolve_audio_items

PERCH_SR = 32000  # Native Perch 2.0 sample rate (Hz) -> 16 kHz Nyquist
PERCH_WINDOW_SECONDS = 5.0
PERCH_WINDOW_SAMPLES = int(PERCH_SR * PERCH_WINDOW_SECONDS)  # 160,000 samples
PERCH_EMBED_DIM = 1536

DEFAULT_PERCH_REPO_ID = "justinchuby/Perch-onnx"
DEFAULT_PERCH_FILENAME = "perch_v2.onnx"


@dataclass
class PerchEmbedder:
    """Thin wrapper around an ONNX Runtime session for Perch 2.0 embedding extraction."""

    session: Any
    input_name: str
    embedding_output_name: str
    model_path: str

    def embed_windows(self, windows: np.ndarray) -> np.ndarray:
        """Run Perch 2.0 on a batch of 5 s 32 kHz float32 windows `(B, 160000)` -> `(B, 1536)`."""
        arr = np.asarray(windows, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != PERCH_WINDOW_SAMPLES:
            raise ValueError(
                f"Expected windows of shape (B, {PERCH_WINDOW_SAMPLES}), got {tuple(arr.shape)}."
            )
        out = self.session.run([self.embedding_output_name], {self.input_name: arr})[0]
        return np.asarray(out, dtype=np.float32)


def _resolve_ort_providers(providers: Optional[Sequence[str]] = None) -> List[str]:
    if providers is not None:
        return list(providers)
    import onnxruntime as ort

    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def load_perch_embedder(
    model_path: Optional[PathLike] = None,
    *,
    repo_id: str = DEFAULT_PERCH_REPO_ID,
    filename: str = DEFAULT_PERCH_FILENAME,
    providers: Optional[Sequence[str]] = None,
) -> PerchEmbedder:
    """Load the Perch 2.0 ONNX model into a reusable `PerchEmbedder`.

    When `model_path` is `None`, downloads (or reuses the Hugging Face cache for)
    `filename` from `repo_id` via `huggingface_hub.hf_hub_download`.

    Args:
        model_path: Optional local path to a Perch 2.0 `.onnx` file.
        repo_id: Hugging Face repository ID containing the Perch ONNX model.
        filename: ONNX filename inside `repo_id` (e.g., `"perch_v2.onnx"` or
            `"perch_v2_no_dft.onnx"`).
        providers: Optional ONNX Runtime execution providers. Defaults to CUDA when
            available, otherwise CPU (recommended on macOS for DFT op stability).

    Returns:
        PerchEmbedder: Ready-to-use embedder exposing `.embed_windows(batch)`.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "Perch 2.0 embedding extraction requires `onnxruntime`. "
            "Install it with `uv add onnxruntime`."
        ) from exc

    if model_path is not None:
        resolved_path = Path(model_path)
        if not resolved_path.exists():
            raise FileNotFoundError(f"Perch ONNX model not found: {resolved_path}")
        resolved_str = str(resolved_path)
    else:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(
                "Downloading Perch 2.0 from Hugging Face requires `huggingface_hub`."
            ) from exc
        resolved_str = hf_hub_download(repo_id=repo_id, filename=filename)

    ort_providers = _resolve_ort_providers(providers)
    session = ort.InferenceSession(resolved_str, providers=ort_providers)

    input_name = session.get_inputs()[0].name
    output_names = [o.name for o in session.get_outputs()]
    if "embedding" in output_names:
        emb_name = "embedding"
    else:
        emb_name = next(
            (name for name in output_names if "embed" in name.lower() and "spatial" not in name.lower()),
            output_names[0],
        )

    return PerchEmbedder(
        session=session,
        input_name=input_name,
        embedding_output_name=emb_name,
        model_path=resolved_str,
    )


def _pad_or_slice_window(wav: np.ndarray, pad_mode: str = "zero") -> np.ndarray:
    """Pad a 1D waveform shorter than `PERCH_WINDOW_SAMPLES` to exact 5 s length."""
    n = wav.shape[0]
    if n == PERCH_WINDOW_SAMPLES:
        return wav.astype(np.float32, copy=False)
    if n > PERCH_WINDOW_SAMPLES:
        return wav[:PERCH_WINDOW_SAMPLES].astype(np.float32, copy=False)

    pad_total = PERCH_WINDOW_SAMPLES - n
    if pad_mode == "zero":
        return np.pad(wav, (0, pad_total), mode="constant").astype(np.float32, copy=False)
    if pad_mode == "center":
        left = pad_total // 2
        right = pad_total - left
        return np.pad(wav, (left, right), mode="constant").astype(np.float32, copy=False)
    if pad_mode == "repeat":
        if n == 0:
            return np.zeros(PERCH_WINDOW_SAMPLES, dtype=np.float32)
        reps = int(np.ceil(PERCH_WINDOW_SAMPLES / float(n)))
        return np.tile(wav, reps)[:PERCH_WINDOW_SAMPLES].astype(np.float32, copy=False)
    raise ValueError(f"Unsupported pad_mode={pad_mode!r}; expected 'zero', 'center', or 'repeat'.")


def _waveform_to_windows(
    wav: np.ndarray,
    *,
    pad_mode: str = "zero",
    hop_samples: Optional[int] = None,
) -> List[np.ndarray]:
    """Convert one mono 32 kHz waveform into one or more 5 s Perch windows."""
    n = wav.shape[0]
    if n <= PERCH_WINDOW_SAMPLES:
        return [_pad_or_slice_window(wav, pad_mode=pad_mode)]

    hop = PERCH_WINDOW_SAMPLES if hop_samples is None else max(1, int(hop_samples))
    windows: List[np.ndarray] = []
    start = 0
    while start < n:
        chunk = wav[start : start + PERCH_WINDOW_SAMPLES]
        if chunk.shape[0] < PERCH_WINDOW_SAMPLES:
            # Avoid adding a nearly empty trailing window (<0.25 s) when we already have windows
            if windows and chunk.shape[0] < int(0.25 * PERCH_SR):
                break
            chunk = _pad_or_slice_window(chunk, pad_mode=pad_mode)
        windows.append(chunk.astype(np.float32, copy=False))
        if start + PERCH_WINDOW_SAMPLES >= n:
            break
        start += hop
    return windows


def _to_mono_32k_np(item: AudioSource, sr: Optional[int] = None) -> np.ndarray:
    """Convert any single `AudioSource` to a 1D 32 kHz float32 NumPy waveform."""
    from utils.audio import is_audio_tuple

    raw = item[0] if is_audio_tuple(item) else item  # type: ignore[index]
    if hasattr(raw, "ndim") and raw.ndim == 3 and raw.shape[0] != 1:
        raise ValueError(
            f"Expected a single clip inside sequence, got batched 3D waveform of shape {tuple(raw.shape)}."
        )
    wav, _ = load_audio(item, sr=sr, target_sr=PERCH_SR, target_channels=1, ndim=1, device="cpu")
    return wav.detach().numpy().astype(np.float32, copy=False)


def prepare_audio_for_perch(
    audio: AudioBatch,
    *,
    sr: Optional[SampleRateArg] = None,
    pad_mode: str = "zero",
    hop_seconds: Optional[float] = None,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Normalize an `AudioBatch` into stacked 32 kHz 5 s windows for Perch 2.0.

    Returns:
        tuple[np.ndarray, list[tuple[int, int]]]:
            - `windows`: Float32 array of shape `(W, 160000)` ready for `PerchEmbedder`.
            - `clip_spans`: List of `(start_idx, end_idx)` slices into `windows` for each
              input clip (enables mean-pooling embeddings across multi-window clips > 5 s).
    """
    hop_samples = None if hop_seconds is None else int(round(float(hop_seconds) * PERCH_SR))
    all_windows: List[np.ndarray] = []
    clip_spans: List[Tuple[int, int]] = []

    for item, item_sr in _resolve_audio_items(audio, sr=sr):
        wav = _to_mono_32k_np(item, sr=item_sr)
        w_list = _waveform_to_windows(wav, pad_mode=pad_mode, hop_samples=hop_samples)
        start = len(all_windows)
        all_windows.extend(w_list)
        clip_spans.append((start, len(all_windows)))

    return np.stack(all_windows, axis=0), clip_spans


def extract_perch_embeddings(
    audio: AudioBatch,
    *,
    sr: Optional[SampleRateArg] = None,
    embedder: Optional[PerchEmbedder] = None,
    batch_size: int = 16,
    pad_mode: str = "zero",
    hop_seconds: Optional[float] = None,
    show_progress: bool = False,
    model_path: Optional[PathLike] = None,
    repo_id: str = DEFAULT_PERCH_REPO_ID,
    filename: str = DEFAULT_PERCH_FILENAME,
    providers: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Extract 1536-d Perch 2.0 embeddings for any `AudioBatch` (paths, waveforms, or tuples).

    Clips shorter than 5 s are padded according to `pad_mode` (`"zero"`, `"center"`, or
    `"repeat"`). Clips longer than 5 s are split into 5 s windows and mean-pooled back into
    one 1536-d vector per clip.

    Args:
        audio: Audio clips in any `AudioBatch` format accepted by `prepare_audio_for_avex`.
        sr: Sample rate(s) when `audio` contains bare waveforms without embedded `sr`.
        embedder: Optional preloaded `PerchEmbedder` from `load_perch_embedder`.
        batch_size: Number of 5 s windows per ONNX inference batch. Defaults to `16`.
        pad_mode: Padding strategy for clips shorter than 5 s (`"zero"`, `"center"`, `"repeat"`).
        hop_seconds: Optional stride in seconds for clips longer than 5 s (default: non-overlapping 5 s).
        show_progress: If `True`, displays a `tqdm` progress bar over inference batches.
        model_path: Optional local `.onnx` path when `embedder` is `None`.
        repo_id: Hugging Face repo ID when `embedder` and `model_path` are `None`.
        filename: ONNX filename inside `repo_id`.
        providers: Optional ONNX Runtime execution providers.

    Returns:
        np.ndarray: Float32 embedding matrix of shape `(N, 1536)`.
    """
    emb_model = embedder or load_perch_embedder(
        model_path=model_path,
        repo_id=repo_id,
        filename=filename,
        providers=providers,
    )
    windows, clip_spans = prepare_audio_for_perch(
        audio,
        sr=sr,
        pad_mode=pad_mode,
        hop_seconds=hop_seconds,
    )

    bs = max(1, int(batch_size))
    starts = range(0, len(windows), bs)
    if show_progress:
        starts = tqdm(starts, desc="Perch 2.0 embed", total=(len(windows) + bs - 1) // bs)

    win_embs: List[np.ndarray] = []
    for i in starts:
        batch = windows[i : i + bs]
        win_embs.append(emb_model.embed_windows(batch))
    stacked = np.concatenate(win_embs, axis=0)  # (W, D)

    clip_embs = [
        stacked[s:e].mean(axis=0) if (e - s) > 1 else stacked[s]
        for s, e in clip_spans
    ]
    return np.asarray(np.stack(clip_embs, axis=0), dtype=np.float32)


# ---------------------------------------------------------------------------
# Independent linear probes on Perch 2.0 embeddings (RQ1 cross-encoder check)
# ---------------------------------------------------------------------------


def _encode_probe_labels(labels: Sequence[LabelItem], task: str) -> np.ndarray:
    return np.asarray(label_to_id(labels, task=normalize_task(task)), dtype=int)


def fit_perch_probes(
    train_embs: ArrayLike,
    species_labels: Sequence[LabelItem],
    calltype_labels: Sequence[LabelItem],
    *,
    c_reg: float = 10.0,
    max_iter: int = 1000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Fit L2-normalized logistic regression probes for `species` and `calltype` on Perch embeddings.

    Intended to be fitted strictly on `Real (train)` Perch embeddings so that `Real (test)`
    and all generative models can be scored by an independent, non-AVEX semantic judge.

    Args:
        train_embs: Training-split Perch embeddings of shape `(N_train, D)`.
        species_labels: Species names or IDs for each training clip.
        calltype_labels: Call-type names or IDs for each training clip.
        c_reg: Inverse L2 regularization strength `C` for `LogisticRegression`. Defaults to `10.0`.
        max_iter: Maximum LBFGS iterations. Defaults to `1000`.
        random_state: Random seed for reproducibility.

    Returns:
        dict[str, Any]: Mapping `{"species": pipeline, "calltype": pipeline}` ready for
            `predict_perch_probes`.
    """
    x_tr = np.asarray(train_embs, dtype=np.float64)
    if x_tr.ndim != 2 or x_tr.shape[0] == 0:
        raise ValueError(f"`train_embs` must be a non-empty 2D array, got shape {x_tr.shape}.")

    y_sp = _encode_probe_labels(species_labels, "species")
    y_ct = _encode_probe_labels(calltype_labels, "calltype")
    if len(y_sp) != x_tr.shape[0] or len(y_ct) != x_tr.shape[0]:
        raise ValueError(
            f"Label lengths (species={len(y_sp)}, calltype={len(y_ct)}) must match "
            f"train_embs rows ({x_tr.shape[0]})."
        )

    probes: Dict[str, Any] = {}
    for task, y in (("species", y_sp), ("calltype", y_ct)):
        clf = make_pipeline(
            Normalizer(norm="l2"),
            LogisticRegression(
                C=float(c_reg),
                max_iter=int(max_iter),
                class_weight="balanced",
                random_state=int(random_state),
            ),
        )
        clf.fit(x_tr, y)
        probes[task] = clf
    return probes


def predict_perch_probes(
    embs: ArrayLike,
    probes: Mapping[str, Any],
) -> Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]]:
    """Score Perch embeddings with fitted linear probes, matching `paired_avex` return format.

    Returns:
        dict[str, tuple[np.ndarray, np.ndarray, list[str]]]: Mapping with keys `"species"` and
            `"calltype"`, each holding `(probs, y_pred, pred_names)` aligned to
            `get_label_names(task)` (with zero probability columns for any unseen class).
    """
    x = np.asarray(embs, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"`embs` must be a non-empty 2D array, got shape {x.shape}.")

    results: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}
    for task in ("species", "calltype"):
        clf = probes[task]
        label_names = get_label_names(task)
        raw_probs = clf.predict_proba(x)
        classes = list(clf.classes_)

        probs = np.zeros((x.shape[0], len(label_names)), dtype=np.float64)
        for col_idx, cls_id in enumerate(classes):
            probs[:, int(cls_id)] = raw_probs[:, col_idx]

        y_pred = probs.argmax(axis=1)
        pred_names: List[str] = id_to_label(y_pred, task=task)  # type: ignore[assignment]
        results[task] = (probs, y_pred, pred_names)

    return results
