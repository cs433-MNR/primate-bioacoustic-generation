"""Distribution, memorization, and full-band acoustic evaluation metrics for bioacoustic generation.

Complements `eval.classification` (AVEX accuracy) and `eval.gmm` (codec-latent GMM density) with
three codec-agnostic metric families:

1. **Embedding distribution & mode-collapse metrics** (typically in 768-d AVEX space):
   - `frechet_distance`: Bioacoustic Fréchet Distance (`FD_avex`), analogous to FAD.
   - `mmd_rbf`: Unbiased multi-scale RBF Maximum Mean Discrepancy (reliable on small `N`).
   - `density_and_coverage`: k-NN Precision, Recall, Density, and Coverage (Naeem et al., 2020)
     separating sample fidelity from diversity / mode collapse.
2. **Memorization / overfitting detection**:
   - `memorization_metrics`: Nearest-neighbor cosine distance from generated clips to `train`
     vs. held-out `test` clips (`gen_gap`, `dist_ratio`, `copy_rate`).
3. **Full-band bioacoustic signal metrics** (native sample rate, e.g., 44.1 kHz vs. 16 kHz):
   - `extract_acoustic_features` & `acoustic_feature_distances`: Wasserstein-1 distances on
     spectral centroid, bandwidth, flatness, high-frequency energy ratio (>8 kHz), RMS dB,
     and active vocalization duration (+ optional duration adherence MAE).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import torch
from scipy import linalg
from scipy.spatial.distance import cdist, jensenshannon
from scipy.stats import norm, wasserstein_distance
from sklearn.cluster import KMeans

from utils.types import ArrayLike, AudioBatch, DeviceLike, SampleRateArg
from utils.utils import resolve_device

from .classification import AVEX_SR, _normalize_audio_batch, prepare_audio_for_avex


def _to_2d_float64(x: ArrayLike, name: str = "embeddings") -> np.ndarray:
    """Convert a 2D tensor/array `(N, D)` into contiguous float64 NumPy array."""
    arr = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"`{name}` must be a non-empty 2D array (N, D), got shape {arr.shape}.")
    return arr


# ---------------------------------------------------------------------------
# 1. AVEX embedding extraction helper
# ---------------------------------------------------------------------------


def extract_avex_embeddings(
    audio: AudioBatch,
    *,
    sr: Optional[SampleRateArg] = None,
    classifier: Optional[Any] = None,
    classifiers: Optional[Mapping[str, Any]] = None,
    embedder: Optional[Any] = None,
    device: DeviceLike = "auto",
) -> np.ndarray:
    """Extract 768-d AVEX embeddings for any `AudioBatch` (paths, waveforms, or tuples).

    Reuses an already-loaded `LinearClassifier` (single instance or a `{"species", "calltype"}`
    dict from `load_avex_classifier_dict`) or `AVEXEmbedder` when provided to avoid reloading
    the AVEX backbone.

    Args:
        audio: Audio clips in any `AudioBatch` format accepted by `prepare_audio_for_avex`.
        sr: Sample rate(s) when `audio` contains bare waveforms without embedded `sr`.
        classifier: Optional preloaded `LinearClassifier` (or a dict of classifiers).
        classifiers: Optional mapping `{"species": clf_sp, "calltype": clf_ct}` from
            `load_avex_classifier_dict` (both heads share the same 768-d AVEX embedder).
        embedder: Optional preloaded `taiprimates.classification.embedder.AVEXEmbedder`.
        device: Torch device (`"auto"`, `"cuda"`, `"mps"`, or `"cpu"`).

    Returns:
        np.ndarray: Float32 embedding matrix of shape `(N, 768)`.
    """
    wavs_16k = prepare_audio_for_avex(audio, sr=sr)

    clf_source = classifier if classifier is not None else classifiers
    if isinstance(clf_source, Mapping):
        clf_obj = (
            clf_source.get("species")
            or clf_source.get("calltype")
            or next((v for v in clf_source.values() if v is not None), None)
        )
    else:
        clf_obj = clf_source

    if clf_obj is not None:
        return np.asarray(clf_obj.embed(wavs_16k, sr=AVEX_SR), dtype=np.float32)
    if embedder is not None:
        return np.asarray(embedder.transform(wavs_16k, sr=AVEX_SR), dtype=np.float32)

    from taiprimates.classification.embedder import AVEXEmbedder

    dev = resolve_device(str(device))
    emb = AVEXEmbedder(device=dev)
    return np.asarray(emb.transform(wavs_16k, sr=AVEX_SR), dtype=np.float32)


# ---------------------------------------------------------------------------
# 2. Distribution & mode-collapse metrics (FD, MMD, Precision/Recall/Density/Coverage)
# ---------------------------------------------------------------------------


def frechet_distance(
    real_embs: ArrayLike,
    gen_embs: ArrayLike,
    *,
    eps: float = 1e-6,
    normalize: bool = False,
) -> float:
    """Compute Fréchet Distance between two 2D embedding sets (lower is better; 0 = identical).

    When applied to AVEX embeddings, this yields Bioacoustic Fréchet Distance (`FD_avex`),
    the bioacoustic analogue of Fréchet Audio Distance (FAD). Set `normalize=True` to
    L2-normalize embeddings first for scale-invariant (angular) comparison.

    If `normalize = False` measure norm (direciton + magnitued)`, penalizing both semantic mismatch and global norm shifts, with value depending on the encoder raw scale. Otherwise, keep only the direction, comparinon only semantic direction, and values bounded.

    See:
    * https://www.emergentmind.com/topics/frechet-audio-distance-fad
    * https://arxiv.org/abs/1812.08466
    """
    r = _to_2d_float64(real_embs, "real_embs")
    g = _to_2d_float64(gen_embs, "gen_embs")
    if r.shape[1] != g.shape[1]:
        raise ValueError(f"Embedding dims must match: real={r.shape[1]} vs gen={g.shape[1]}.")
    if r.shape[0] < 2 or g.shape[0] < 2:
        raise ValueError("`frechet_distance` requires at least 2 samples in both real and gen.")

    if normalize: # normalize to have cosine-space FD -> direction only
        r = _l2_normalize_rows(r)
        g = _l2_normalize_rows(g)

    mu_r = np.mean(r, axis=0)
    mu_g = np.mean(g, axis=0)
    sigma_r = np.cov(r, rowvar=False)
    sigma_g = np.cov(g, rowvar=False)

    # Ensure 2D even if D == 1
    sigma_r = np.atleast_2d(sigma_r)
    sigma_g = np.atleast_2d(sigma_g)

    diff = mu_r - mu_g
    covmean = linalg.sqrtm(sigma_r @ sigma_g) # matrix square root

    # Numerical stability guard in case of rank-deficient covariance matrices
    if not np.isfinite(covmean).all(): # NaN or Inf fallback
        offset = np.eye(sigma_r.shape[0]) * eps
        covmean = linalg.sqrtm((sigma_r + offset) @ (sigma_g + offset)) # add tiny diagonal eps to make them invertibles.

    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0.0, atol=1e-2): # non trivial imaginry part -> retries with small jitter
            offset = np.eye(sigma_r.shape[0]) * eps
            covmean = linalg.sqrtm((sigma_r + offset) @ (sigma_g + offset))
        covmean = covmean.real # take only real part
    # fd = || mu_r - mu_g||^2 + tr(Cov(r) + Cov(g) + 2Cov(r)Cov(c)^{1/2})
    fd = float(diff.dot(diff) + np.trace(sigma_r) + np.trace(sigma_g) - 2.0 * np.trace(covmean))
    return max(0.0, fd) # fd cannot  be less than 0.0


def mmd_rbf(
    real_embs: ArrayLike,
    gen_embs: ArrayLike,
    *,
    sigmas: Optional[Sequence[float]] = None,
    normalize: bool = False,
) -> float:
    """Compute unbiased multi-scale RBF Maximum Mean Discrepancy (`MMD^2`, lower is better).

    More reliable than Fréchet Distance on small per-class sample sizes (`N = 15..50`) where
    high-dimensional covariance estimation is noisy. When `sigmas` is `None`, uses the median
    pairwise distance heuristic scaled by `(0.25, 0.5, 1.0, 2.0, 4.0)`.

    When `normalize=True`, rows are L2-normalized so squared Euclidean distance equals
    `2 * cosine_distance`, turning this into an exact cosine-kernel MMD.
    """
    r = _to_2d_float64(real_embs, "real_embs")
    g = _to_2d_float64(gen_embs, "gen_embs")
    if r.shape[1] != g.shape[1]:
        raise ValueError(f"Embedding dims must match: real={r.shape[1]} vs gen={g.shape[1]}.")
    if r.shape[0] < 2 or g.shape[0] < 2:
        raise ValueError("`mmd_rbf` requires at least 2 samples in both real and gen.")

    if normalize:
        r = _l2_normalize_rows(r)
        g = _l2_normalize_rows(g)

    d_rr = cdist(r, r, metric="sqeuclidean") # sum |r - r|^2 on all pair, (N_r, N_r)
    d_gg = cdist(g, g, metric="sqeuclidean")
    d_rg = cdist(r, g, metric="sqeuclidean")

    if sigmas is None: # autoscale sigmas to emebdding
        all_pos = np.concatenate([d_rr[d_rr > 0], d_gg[d_gg > 0], d_rg[d_rg > 0]])
        med_sq = float(np.median(all_pos)) if all_pos.size > 0 else 1.0
        base = max(med_sq, 1e-8) 
        bw_sq = [base * (m ** 2) for m in (0.25, 0.5, 1.0, 2.0, 4.0)] # standard kernels
    else:
        bw_sq = [max(float(s) ** 2, 1e-12) for s in sigmas]

    n_r = r.shape[0]
    n_g = g.shape[0]
    total = 0.0
    for s2 in bw_sq:
        k_rr = np.exp(-d_rr / (2.0 * s2))
        k_gg = np.exp(-d_gg / (2.0 * s2))
        k_rg = np.exp(-d_rg / (2.0 * s2))
        # Unbiased estimator excludes diagonal self-similarities
        term_rr = (k_rr.sum() - np.trace(k_rr)) / (n_r * (n_r - 1))
        term_gg = (k_gg.sum() - np.trace(k_gg)) / (n_g * (n_g - 1))
        term_rg = k_rg.mean()
        total += float(term_rr + term_gg - 2.0 * term_rg)

    return max(0.0, total / len(bw_sq))


def density_and_coverage(
    real_embs: ArrayLike,
    gen_embs: ArrayLike,
    *,
    k: int = 5,
    metric: str = "euclidean",
) -> Dict[str, float]:
    """Compute k-NN Precision, Recall, Density, and Coverage (Naeem et al., 2020).

    - **Precision** (`[0, 1]`): fraction of generated clips inside at least one real k-NN sphere.
    - **Recall** (`[0, 1]`): fraction of real clips inside at least one generated k-NN sphere.
    - **Density** (`>= 0`, `~1.0` ideal): average number of real k-NN spheres containing each
      generated clip divided by `k` (more outlier-resistant than Precision).
    - **Coverage** (`[0, 1]`): fraction of real clips whose k-NN sphere contains at least one
      generated clip (directly detects mode collapse).

    References:
        - M. F. Naeem et al., "Reliable Fidelity and Diversity Metrics for Generative Models,"
          ICML 2020. https://arxiv.org/abs/2002.09797
    """
    r = _to_2d_float64(real_embs, "real_embs")
    g = _to_2d_float64(gen_embs, "gen_embs")
    if r.shape[1] != g.shape[1]:
        raise ValueError(f"Embedding dims must match: real={r.shape[1]} vs gen={g.shape[1]}.")
    if r.shape[0] < 2 or g.shape[0] < 2:
        raise ValueError("`density_and_coverage` requires at least 2 samples in both real and gen.")

    k_eff = max(1, min(int(k), r.shape[0] - 1, g.shape[0] - 1)) # clamps the number of nearest nightbors k to the largedst value for the given sample size

    d_rr = cdist(r, r, metric=metric)
    d_gg = cdist(g, g, metric=metric)
    d_rg = cdist(r, g, metric=metric)  # (N_r, N_g)

    # Distance to the k-th nearest *other* neighbor (index k after sorting since self-dist = 0)
    radii_r = np.partition(d_rr, k_eff, axis=1)[:, k_eff]  # (N_r,)
    radii_g = np.partition(d_gg, k_eff, axis=1)[:, k_eff]  # (N_g,)

    in_real_sphere = d_rg <= radii_r[:, None]  # (N_r, N_g)
    in_gen_sphere = d_rg <= radii_g[None, :]   # (N_r, N_g)

    precision = float(in_real_sphere.any(axis=0).mean())
    recall = float(in_gen_sphere.any(axis=1).mean())
    density = float(in_real_sphere.sum(axis=0).mean() / float(k_eff))
    coverage = float((d_rg.min(axis=1) < radii_r).mean())

    return {
        "precision": precision,
        "recall": recall,
        "density": density,
        "coverage": coverage,
        "k_used": float(k_eff),
    }


def cosine_similarity_metrics(
    real_embs: ArrayLike,
    gen_embs: ArrayLike,
) -> Dict[str, float]:
    """Compute cosine-space alignment, fidelity, and diversity metrics (works even for small `N`).


    Cosine similarity: cos_sim(A, B) = A * B / (|A||B|)

    Returns:
        dict[str, float]:
            - `centroid_cos_sim`: Cosine similarity between the real and generated class centroids
              (`[-1, 1]`, higher is better; `1.0` = identical mean direction).
            - `mean_to_real_centroid_sim`: Mean cosine similarity of each generated clip to the
              real class centroid (higher = tighter semantic alignment).
            - `mean_nn_real_cos_dist`: Mean cosine distance (`1 - max cos_sim`) from each generated
              clip to its nearest real clip (lower = closer to real calls).
            - `gen_pairwise_cos_dist`: Mean off-diagonal cosine distance among generated clips
              (diversity; `0.0` = mode collapse, compare against `real_pairwise_cos_dist`).
            - `real_pairwise_cos_dist`: Mean off-diagonal cosine distance among real clips
              (reference natural diversity).
    """
    r = _l2_normalize_rows(_to_2d_float64(real_embs, "real_embs"))
    g = _l2_normalize_rows(_to_2d_float64(gen_embs, "gen_embs"))
    if r.shape[1] != g.shape[1]:
        raise ValueError(f"Embedding dims must match: real={r.shape[1]} vs gen={g.shape[1]}.")

    c_r = _l2_normalize_rows(r.mean(axis=0, keepdims=True))[0] # centroids
    c_g = _l2_normalize_rows(g.mean(axis=0, keepdims=True))[0]
    centroid_cos_sim = float(np.clip(np.dot(c_r, c_g), -1.0, 1.0))
    mean_to_real_centroid_sim = float(np.mean(np.clip(g @ c_r, -1.0, 1.0))) 

    sim_gr = np.clip(g @ r.T, -1.0, 1.0) # cosine similitude g to T
    mean_nn_real_cos_dist = float(np.mean(1.0 - np.max(sim_gr, axis=1))) # 1 - max(cosine similitude)

    def _mean_offdiag_cos_dist(mat: np.ndarray) -> float:
        """
        Calculate the mean average cosine distance between every pair of distinct clips
        """
        n = mat.shape[0]
        if n < 2:
            return 0.0
        sim = np.clip(mat @ mat.T, -1.0, 1.0) # cosine similary matrix
        dist = 1.0 - sim # cost_dist = 1 - cos_sim, n * n entries
        return float((dist.sum() - np.trace(dist)) / (n * (n - 1))) # subtract diagonale, then avg with n * (n-1) = offpair pairs

    return {
        "centroid_cos_sim": centroid_cos_sim,
        "mean_to_real_centroid_sim": mean_to_real_centroid_sim,
        "mean_nn_real_cos_dist": mean_nn_real_cos_dist,
        "gen_pairwise_cos_dist": _mean_offdiag_cos_dist(g),
        "real_pairwise_cos_dist": _mean_offdiag_cos_dist(r),
    }


def distribution_metrics(
    real_embs: ArrayLike,
    gen_embs: ArrayLike,
    *,
    k: int = 5,
    metric: str = "euclidean",
    normalize: bool = False,
) -> Dict[str, float]:
    """Compute all distribution & mode-collapse metrics (`FD`, `MMD`, Precision/Recall/Density/Coverage).

    Combines `frechet_distance`, `mmd_rbf`, and `density_and_coverage` into a single summary
    dictionary comparing real (e.g., held-out `test`) embeddings against generated embeddings.
    Set `metric="cosine"` and `normalize=True` to evaluate in L2-normalized cosine space
    (recommended for 768-d AVEX embeddings when comparing across loudness/duration differences).

    Args:
        real_embs (ArrayLike): Reference real embeddings of shape `(N_real, D)` (`N_real >= 2`).
        gen_embs (ArrayLike): Generated clip embeddings of shape `(N_gen, D)` (`N_gen >= 2`).
        k (int, optional): Number of nearest neighbors used by `density_and_coverage`
            (clamped automatically to `min(k, N_real - 1, N_gen - 1)`). Defaults to `5`.
        metric (str, optional): Pairwise distance metric passed to `density_and_coverage`
            (e.g., `"euclidean"` or `"cosine"`). Defaults to `"euclidean"`.
        normalize (bool, optional): If `True`, L2-normalizes each embedding row before computing
            `frechet_distance` and `mmd_rbf` for scale-invariant (cosine-space) evaluation.
            Defaults to `False`.

    Returns:
        dict[str, float]: Dictionary containing:
            - `fd`: Fréchet Distance (`FD_avex` on AVEX embeddings; lower is better, `0` = identical).
            - `mmd`: Unbiased multi-scale RBF Maximum Mean Discrepancy (lower is better).
            - `precision`: Fraction of generated clips inside a real k-NN sphere (`[0, 1]`, fidelity).
            - `recall`: Fraction of real clips inside a generated k-NN sphere (`[0, 1]`, diversity).
            - `density`: Mean real-sphere containment count per generated clip divided by `k`
              (`~1.0` ideal, outlier-resistant fidelity).
            - `coverage`: Fraction of real k-NN spheres containing a generated clip (`[0, 1]`,
              mode-collapse detector).
            - `k_used`: Effective `k` after clamping to sample size.
            - `n_real`: Number of real embeddings evaluated.
            - `n_gen`: Number of generated embeddings evaluated.

    Raises:
        ValueError: If inputs are not non-empty 2D arrays with matching feature dimensions or
            have fewer than 2 samples.
    """
    r = _to_2d_float64(real_embs, "real_embs")
    g = _to_2d_float64(gen_embs, "gen_embs")
    dc = density_and_coverage(r, g, k=k, metric=metric)
    return {
        "fd": frechet_distance(r, g, normalize=normalize),
        "mmd": mmd_rbf(r, g, normalize=normalize),
        **dc,
        "n_real": float(r.shape[0]),
        "n_gen": float(g.shape[0]),
    }


def ndb_and_jsd(
    real_embs: ArrayLike,
    gen_embs: ArrayLike,
    *,
    n_bins: int = 20,
    alpha: float = 0.05,
    normalize: bool = False,
    random_state: int = 42,
) -> Dict[str, float]:
    """Compute Number of Statistically-Different Bins (NDB) and Jensen-Shannon Divergence (JSD).

    Clusters `real_embs` once into `K` Voronoi bins via k-means, assigns `gen_embs` to the
    same clusters, and compares the resulting real vs. generated bin histograms using:
    - **NDB / K**: Two-sample proportion z-test per bin at significance level `alpha`
      (lower is better; `0.0` = no statistically different bins, `1.0` = all bins differ).
    - **JSD (base 2)**: Symmetrized, bounded `[0, 1]` Jensen-Shannon Divergence between the
      two bin distributions (`0.0` = identical, `1.0` = disjoint support).

    Best used at the **dataset level** (e.g., all ~400 held-out `test` clips vs. generated
    clips with `n_bins=20..30`, targeting ~10+ real samples per bin).

    Args:
        real_embs (ArrayLike): Reference real embeddings of shape `(N_real, D)` (`N_real >= 4`).
        gen_embs (ArrayLike): Generated clip embeddings of shape `(N_gen, D)` (`N_gen >= 2`).
        n_bins (int, optional): Target number of k-means Voronoi bins `K` (automatically
            clamped to `min(n_bins, N_real // 2)`). Defaults to `20`.
        alpha (float, optional): Two-sided p-value threshold for the per-bin proportion
            z-test. Defaults to `0.05`.
        normalize (bool, optional): If `True`, L2-normalizes embeddings before k-means
            clustering (spherical / cosine-space bins). Defaults to `False`.
        random_state (int, optional): Seed for deterministic k-means clustering. Defaults to `42`.

    Returns:
        dict[str, float]: Dictionary containing:
            - `ndb`: Count of statistically different bins (`0 .. k_bins`).
            - `ndb_over_k`: Fraction of statistically different bins `NDB / K` in `[0, 1]`.
            - `jsd`: Base-2 Jensen-Shannon Divergence in `[0, 1]` (lower is better).
            - `k_bins`: Effective number of k-means bins used.

    References:
        - NDB: E. Richardson and Y. Weiss, "On GANs and GMMs," NeurIPS 2018.
          https://arxiv.org/abs/1805.12462
        - JSD: J. Lin, "Divergence Measures Based on the Shannon Entropy,"
          IEEE Transactions on Information Theory, vol. 37, no. 1, pp. 145-151, 1991.
          https://doi.org/10.1109/18.61115
    """
    r = _to_2d_float64(real_embs, "real_embs")
    g = _to_2d_float64(gen_embs, "gen_embs")
    if r.shape[1] != g.shape[1]:
        raise ValueError(f"Embedding dims must match: real={r.shape[1]} vs gen={g.shape[1]}.")
    if r.shape[0] < 4 or g.shape[0] < 2:
        raise ValueError("`ndb_and_jsd` requires at least 4 real samples and 2 generated samples.")

    if normalize:
        r = _l2_normalize_rows(r)
        g = _l2_normalize_rows(g)

    k_bins = max(2, min(int(n_bins), r.shape[0] // 2))
    kmeans = KMeans(n_clusters=k_bins, n_init=10, random_state=int(random_state))
    real_labels = kmeans.fit_predict(r)
    gen_labels = kmeans.predict(g)

    n_r = float(r.shape[0])
    n_g = float(g.shape[0])
    c_r = np.bincount(real_labels, minlength=k_bins).astype(np.float64)
    c_g = np.bincount(gen_labels, minlength=k_bins).astype(np.float64)
    p_r = c_r / n_r
    p_g = c_g / n_g

    # Two-sample z-test of proportions per bin (Richardson & Weiss, 2018)
    p_pool = (c_r + c_g) / (n_r + n_g)
    se = np.sqrt(np.maximum(p_pool * (1.0 - p_pool) * (1.0 / n_r + 1.0 / n_g), 0.0))
    valid = se > 1e-12
    z_scores = np.zeros(k_bins, dtype=np.float64)
    z_scores[valid] = np.abs(p_r[valid] - p_g[valid]) / se[valid]
    p_vals = np.ones(k_bins, dtype=np.float64)
    p_vals[valid] = 2.0 * norm.sf(z_scores[valid])

    ndb = int(np.sum(p_vals < float(alpha)))
    # scipy.spatial.distance.jensenshannon returns sqrt(JSD); square it for true JSD in [0, 1]
    js_dist = float(jensenshannon(p_r, p_g, base=2.0))
    jsd = float(js_dist ** 2) if np.isfinite(js_dist) else 1.0

    return {
        "ndb": float(ndb),
        "ndb_over_k": float(ndb) / float(k_bins),
        "jsd": max(0.0, min(1.0, jsd)),
        "k_bins": float(k_bins),
    }


# ---------------------------------------------------------------------------
# 3. Memorization / overfitting metrics
# ---------------------------------------------------------------------------


def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


def memorization_metrics(
    train_embs: ArrayLike,
    test_embs: ArrayLike,
    gen_embs: ArrayLike,
    *,
    copy_threshold: float = 0.95,
    return_per_sample: bool = False,
) -> Dict[str, Any]:
    """Measure whether generated clips memorize training examples vs. generalizing to held-out `test`.

    Computes nearest-neighbor cosine distance (`1 - cos_sim`) from each generated embedding to
    `train_embs` (`d_train`) and `test_embs` (`d_test`).

    Interpretation:
    - `gen_gap = mean(d_test - d_train)` near `0.0` (and `dist_ratio = mean(d_train) / mean(d_test)`
      near `1.0`) indicates healthy generalization.
    - Large positive `gen_gap` / low `dist_ratio` (`<< 1.0`) or high `copy_rate` indicates
      memorization of training clips.

    Args:
        train_embs: Training-split embeddings `(N_train, D)`.
        test_embs: Held-out test-split embeddings `(N_test, D)`.
        gen_embs: Generated clip embeddings `(N_gen, D)`.
        copy_threshold: Cosine similarity threshold above which a generated clip is flagged as a
            near-duplicate of a training clip. Defaults to `0.95`.
        return_per_sample: If `True`, includes per-clip arrays (`d_train`, `d_test`, `nn_train_idx`,
            `max_train_sim`) so you can inspect or listen to suspected near-duplicates.

    Returns:
        dict[str, Any]: Summary memorization/generalization metrics.
    """
    tr = _l2_normalize_rows(_to_2d_float64(train_embs, "train_embs"))
    te = _l2_normalize_rows(_to_2d_float64(test_embs, "test_embs"))
    ge = _l2_normalize_rows(_to_2d_float64(gen_embs, "gen_embs"))
    if not (tr.shape[1] == te.shape[1] == ge.shape[1]):
        raise ValueError(
            f"Embedding dims must match: train={tr.shape[1]}, test={te.shape[1]}, gen={ge.shape[1]}."
        )

    sim_train = ge @ tr.T  # (N_gen, N_train)
    sim_test = ge @ te.T   # (N_gen, N_test)

    nn_train_idx = np.argmax(sim_train, axis=1)
    max_sim_train = np.clip(sim_train[np.arange(len(ge)), nn_train_idx], -1.0, 1.0)
    max_sim_test = np.clip(np.max(sim_test, axis=1), -1.0, 1.0)

    d_train = 1.0 - max_sim_train
    d_test = 1.0 - max_sim_test

    mean_d_train = float(np.mean(d_train))
    mean_d_test = float(np.mean(d_test))

    out: Dict[str, Any] = {
        "mean_d_train": mean_d_train,
        "median_d_train": float(np.median(d_train)),
        "mean_d_test": mean_d_test,
        "median_d_test": float(np.median(d_test)),
        "gen_gap": float(mean_d_test - mean_d_train),
        "dist_ratio": float(mean_d_train / max(mean_d_test, 1e-12)),
        "train_closer_frac": float(np.mean(d_train < d_test)),
        "copy_rate": float(np.mean(max_sim_train >= float(copy_threshold))),
        "p95_train_sim": float(np.percentile(max_sim_train, 95)),
        "max_train_sim": float(np.max(max_sim_train)),
    }
    if return_per_sample:
        out["d_train"] = d_train
        out["d_test"] = d_test
        out["nn_train_idx"] = nn_train_idx
        out["max_train_sim_per_sample"] = max_sim_train
    return out


# ---------------------------------------------------------------------------
# 4. Full-band bioacoustic signal metrics (native sample rate)
# ---------------------------------------------------------------------------


def _single_clip_acoustic_features(
    wav_1d: np.ndarray,
    sr: int,
    *,
    n_fft: int = 1024,
    hop_length: int = 256,
    hf_cutoff_hz: float = 8000.0,
    active_db_threshold: float = -30.0,
) -> Dict[str, float]:
    """Compute full-band spectral & temporal features for one mono 1D waveform."""
    wav = np.asarray(wav_1d, dtype=np.float64).reshape(-1)
    n_samples = wav.size
    if n_samples == 0:
        return {
            "spectral_centroid_hz": 0.0,
            "spectral_bandwidth_hz": 0.0,
            "spectral_flatness": 1.0,
            "hf_energy_ratio": 0.0,
            "active_duration_s": 0.0,
            "rms_db": -120.0,
        }

    rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    rms_db = float(20.0 * np.log10(max(rms, 1e-6)))

    eff_n_fft = min(int(n_fft), n_samples)
    if eff_n_fft < 16:
        eff_n_fft = n_samples
    eff_hop = max(1, min(int(hop_length), eff_n_fft // 2))

    # Frame signal with Hann window using NumPy
    # https://en.wikipedia.org/wiki/Hann_function
    if n_samples <= eff_n_fft:
        frames = wav[None, :eff_n_fft]
    else:
        n_frames = 1 + (n_samples - eff_n_fft) // eff_hop
        strides = (wav.strides[0] * eff_hop, wav.strides[0])
        frames = np.lib.stride_tricks.as_strided(
            wav, shape=(n_frames, eff_n_fft), strides=strides
        )

    window = np.hanning(eff_n_fft)
    spec = np.fft.rfft(frames * window[None, :], axis=1)
    power = (spec.real ** 2 + spec.imag ** 2) + 1e-12  # (F, n_bins)
    freqs = np.fft.rfftfreq(eff_n_fft, d=1.0 / float(sr))  # (n_bins,)

    # Frame-level RMS for active vocalization duration, relative to peak frame
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    peak_rms = float(np.max(frame_rms))
    if peak_rms <= 1e-6:
        active_mask = np.zeros(len(frame_rms), dtype=bool)
        active_duration_s = 0.0
    else:
        frame_rel_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-12) / peak_rms)
        active_mask = frame_rel_db >= float(active_db_threshold)
        active_duration_s = float(int(np.sum(active_mask)) * eff_hop) / float(sr)

    # Compute spectral statistics over active frames -> avoids silent-padding distortion
    active_power = power[active_mask] if active_mask.any() else power
    total_energy = float(active_power.sum())

    avg_power = active_power.mean(axis=0)  # (n_bins,)
    avg_power_sum = float(avg_power.sum())

    centroid_hz = float(np.sum(freqs * avg_power) / max(avg_power_sum, 1e-12))
    bandwidth_hz = float(
        np.sqrt(np.sum(((freqs - centroid_hz) ** 2) * avg_power) / max(avg_power_sum, 1e-12))
    )

    # Spectral flatness: geometric mean & arithmetic mean of power spectrum over on frames
    log_mean = np.mean(np.log(active_power), axis=1)
    arith_mean = np.mean(active_power, axis=1)
    flatness = float(np.mean(np.exp(log_mean) / np.maximum(arith_mean, 1e-12)))

    # High-frequency energy ratio (> hf_cutoff_hz, e.g., >8 kHz above 16 kHz Nyquist)
    hf_mask = freqs > float(hf_cutoff_hz)
    if hf_mask.any() and total_energy > 0.0:
        hf_ratio = float(active_power[:, hf_mask].sum() / total_energy)
    else:
        hf_ratio = 0.0

    return {
        "spectral_centroid_hz": centroid_hz,
        "spectral_bandwidth_hz": bandwidth_hz,
        "spectral_flatness": flatness,
        "hf_energy_ratio": hf_ratio,
        "active_duration_s": active_duration_s,
        "rms_db": rms_db,
    }


ACOUSTIC_FEATURE_KEYS: tuple[str, ...] = (
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_flatness",
    "hf_energy_ratio",
    "active_duration_s",
    "rms_db",
)


def extract_acoustic_features(
    audio: AudioBatch,
    *,
    sr: Optional[SampleRateArg] = None,
    n_fft: int = 1024,
    hop_length: int = 256,
    hf_cutoff_hz: float = 8000.0,
    active_db_threshold: float = -30.0,
) -> Dict[str, np.ndarray]:
    """Extract full-band spectral & temporal features at native sample rate for an `AudioBatch`."""
    clips = _normalize_audio_batch(audio, sr=sr)
    per_key: Dict[str, list[float]] = {k: [] for k in ACOUSTIC_FEATURE_KEYS}
    for wav_t, clip_sr in clips:
        feats = _single_clip_acoustic_features(
            wav_t.squeeze(0).numpy(),
            clip_sr,
            n_fft=n_fft,
            hop_length=hop_length,
            hf_cutoff_hz=hf_cutoff_hz,
            active_db_threshold=active_db_threshold,
        )
        for k in ACOUSTIC_FEATURE_KEYS:
            per_key[k].append(feats[k])
    return {k: np.asarray(v, dtype=np.float64) for k, v in per_key.items()}


def acoustic_feature_distances(
    real_audio: AudioBatch,
    gen_audio: AudioBatch,
    *,
    real_sr: Optional[SampleRateArg] = None,
    gen_sr: Optional[SampleRateArg] = None,
    n_fft: int = 1024,
    hop_length: int = 256,
    hf_cutoff_hz: float = 8000.0,
    active_db_threshold: float = -30.0,
    requested_duration: Optional[float | Sequence[float] | np.ndarray] = None,
) -> Dict[str, float]:
    """Compare real vs. generated full-band acoustic feature distributions via Wasserstein-1.

    Lower `w1_*` distances mean generated clips match real acoustic statistics more closely.
    If `requested_duration` is provided, also computes `duration_mae_s` measuring how closely
    each generated clip's active vocalization length matches the conditioned duration.
    """
    real_f = extract_acoustic_features(
        real_audio,
        sr=real_sr,
        n_fft=n_fft,
        hop_length=hop_length,
        hf_cutoff_hz=hf_cutoff_hz,
        active_db_threshold=active_db_threshold,
    )
    gen_f = extract_acoustic_features(
        gen_audio,
        sr=gen_sr,
        n_fft=n_fft,
        hop_length=hop_length,
        hf_cutoff_hz=hf_cutoff_hz,
        active_db_threshold=active_db_threshold,
    )

    out: Dict[str, float] = {}
    for k in ACOUSTIC_FEATURE_KEYS:
        out[f"w1_{k}"] = float(wasserstein_distance(real_f[k], gen_f[k]))
        out[f"real_mean_{k}"] = float(np.mean(real_f[k]))
        out[f"gen_mean_{k}"] = float(np.mean(gen_f[k]))

    if requested_duration is not None:
        req = np.asarray(requested_duration, dtype=np.float64)
        if req.ndim == 0:
            req = np.full_like(gen_f["active_duration_s"], float(req))
        out["duration_mae_s"] = float(np.mean(np.abs(gen_f["active_duration_s"] - req)))

    return out
