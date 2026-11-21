"""Class-conditional Gaussian Mixture Model (GMM) density estimator and classifier for latents.

Fits one Gaussian Mixture distribution `p(x | y = c)` per known class `c` in latent space
(a generative Bayes / Mixture Discriminant Analysis model). Given a new or generated latent
vector `x`, it computes:
- Class-conditional log-likelihoods `log p(x | y = c)`
- Posterior class probabilities `P(y = c | x)` via Bayes' rule
- Marginal log-likelihood `log p(x)` as an in-distribution / realism score

Supports both 2D embeddings `(N, D)` (e.g., AVEX embeddings) and 3D codec latent sequences
`(N, T_lat, D_lat)` with optional boolean `pad_mask` via temporal pooling.
"""

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ArrayLike = Union[np.ndarray, torch.Tensor]


def pool_latents(
    latents: ArrayLike,
    masks: Optional[ArrayLike] = None,
    mode: str = "mean",
) -> np.ndarray:
    """Convert 2D `(N, D)` or 3D `(N, T, D)` latents into a 2D NumPy feature matrix.

    Args:
        latents (np.ndarray | torch.Tensor): Latent array of shape `(N, D)` or `(N, T, D)`.
        masks (np.ndarray | torch.Tensor | None): Optional boolean validity mask of shape
            `(N, T)` when `latents` is 3D (`True` = valid frame, `False` = padding).
        mode (str, optional): Temporal pooling mode for 3D inputs: `"mean"` or `"mean_std"`.
            Defaults to `"mean"`.

    Returns:
        np.ndarray: 2D float64 array of shape `(N, D)` (or `(N, 2 * D)` for `"mean_std"`).
    """
    arr = latents.detach().cpu().numpy() if isinstance(latents, torch.Tensor) else np.asarray(latents)
    arr = arr.astype(np.float64, copy=False)

    if arr.ndim == 2:
        return arr
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D (N, D) or 3D (N, T, D) latents, got shape {arr.shape}")

    # If ther e is no mask, then just need to normal mean along axis 1
    if masks is None:
        mean = arr.mean(axis=1) # (N, D)
        if mode == "mean":
            return mean
        if mode == "mean_std":
            return np.concatenate([mean, arr.std(axis=1)], axis=-1)
        raise ValueError(f"Unsupported pooling mode {mode!r}. Use 'mean' or 'mean_std'.")

    # In case there is a mask, then not consider masked values
    m = masks.detach().cpu().numpy() if isinstance(masks, torch.Tensor) else np.asarray(masks)
    m = m.astype(np.float64)[..., None]  # (N, T, 1)
    denom = np.clip(m.sum(axis=1), 1.0, None)  # minimum 1, (N, 1)
    mean = (arr * m).sum(axis=1) / denom # (N, D)
    if mode == "mean":
        return mean
    if mode == "mean_std":
        var = (((arr - mean[:, None, :]) ** 2) * m).sum(axis=1) / denom
        return np.concatenate([mean, np.sqrt(np.clip(var, 0.0, None))], axis=-1)
    raise ValueError(f"Unsupported pooling mode {mode!r}. Use 'mean' or 'mean_std'.")


class LatentGaussianMixture:
    """Class-conditional Gaussian Mixture Model in latent space.

    Fits a separate `GaussianMixture` to each class `c` in the training set and uses
    Bayes' rule to assign new/generated latents to classes and score their log-likelihood.

    Args:
        n_components (int, optional): Number of Gaussian components per class (`1` = single
            multivariate Gaussian per class, i.e., QDA/Gaussian discriminant; `>1` = multimodal
            GMM per class). Automatically capped per class if a class has few samples.
            Defaults to 1.
        covariance_type (str, optional): Covariance structure passed to `GaussianMixture`
            (`"diag"`, `"full"`, `"tied"`, or `"spherical"`). `"diag"` is recommended for
            high-dimensional latents with small sample counts. Defaults to `"diag"`.
        reg_covar (float, optional): Non-negative diagonal regularization for numerical
            stability. Defaults to 1e-4.
        pca_dim (int | None, optional): Optional PCA dimensionality reduction fitted on
            training latents before GMM fitting (helpful when `D >> N_c`). Defaults to None.
        standardize (bool, optional): Whether to z-score features before PCA/GMM.
            Defaults to True.
        prior (str, optional): Class prior `P(y = c)` used in Bayes' rule: `"uniform"`
            (recommended for imbalanced species/call datasets) or `"empirical"`.
            Defaults to `"uniform"`.
        pool_mode (str, optional): Pooling mode (`"mean"` or `"mean_std"`) if 3D `(N, T, D)`
            latents are passed. Defaults to `"mean"`.
        random_state (int, optional): Random seed for reproducibility. Defaults to 42.

    References:
        - C. M. Bishop, "Pattern Recognition and Machine Learning," Ch. 9, 2006.
    """

    def __init__(
        self,
        n_components: int = 1,
        covariance_type: str = "diag",
        reg_covar: float = 1e-4,
        pca_dim: Optional[int] = None,
        standardize: bool = True,
        prior: str = "uniform",
        pool_mode: str = "mean",
        random_state: int = 42,
    ) -> None:
        if prior not in ("uniform", "empirical"):
            raise ValueError(f"Unsupported prior {prior!r}. Choose 'uniform' or 'empirical'.")
        self.n_components = int(n_components)
        self.covariance_type = covariance_type
        self.reg_covar = float(reg_covar)
        self.pca_dim = pca_dim
        self.standardize = standardize
        self.prior = prior
        self.pool_mode = pool_mode
        self.random_state = int(random_state)

        self.scaler_: Optional[StandardScaler] = None
        self.pca_: Optional[PCA] = None
        self.classes_: List[Any] = []
        self.gmms_: Dict[Any, GaussianMixture] = {}
        self.log_priors_: np.ndarray = np.array([], dtype=np.float64)

    def _transform(self, X: ArrayLike, masks: Optional[ArrayLike] = None) -> np.ndarray:
        feats = pool_latents(X, masks=masks, mode=self.pool_mode)
        if self.scaler_ is not None:
            feats = self.scaler_.transform(feats)
        if self.pca_ is not None:
            feats = self.pca_.transform(feats)
        return feats

    def fit(
        self,
        X: ArrayLike,
        y: Sequence[Any] | ArrayLike,
        masks: Optional[ArrayLike] = None,
    ) -> "LatentGaussianMixture":
        """Fit one Gaussian Mixture distribution per class in `y`.

        Args:
            X: Training latents of shape `(N, D)` or `(N, T, D)`.
            y: Class labels of length `N` (integers or strings).
            masks: Optional boolean validity masks `(N, T)` for 3D latents.

        Returns:
            LatentGaussianMixture: Fitted estimator (`self`).
        """
        feats = pool_latents(X, masks=masks, mode=self.pool_mode) # assure that it is (N, D)
        y_arr = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
        if len(feats) != len(y_arr):
            raise ValueError(f"X has {len(feats)} samples but y has {len(y_arr)} labels.")

        if self.standardize:
            self.scaler_ = StandardScaler()
            feats = self.scaler_.fit_transform(feats)

        if self.pca_dim is not None:
            n_comp = min(int(self.pca_dim), feats.shape[0], feats.shape[1]) # assure a minimum value valid
            self.pca_ = PCA(n_components=n_comp, random_state=self.random_state)
            feats = self.pca_.fit_transform(feats)

        # Number of classes, to know how many GMMs to fit
        self.classes_ = list(np.unique(y_arr))
        self.gmms_ = {}
        counts = np.zeros(len(self.classes_), dtype=np.float64) # zero-initialize the count of components in each class

        for idx, cls in enumerate(self.classes_):
            cls_feats = feats[y_arr == cls] 
            counts[idx] = len(cls_feats)
            k = min(self.n_components, max(1, len(cls_feats)))

            # Fit a Gaussian Mixture for the class
            gmm = GaussianMixture(
                n_components=k,
                covariance_type=self.covariance_type,
                reg_covar=self.reg_covar,
                random_state=self.random_state,
            )
            gmm.fit(cls_feats)
            self.gmms_[cls] = gmm

        if self.prior == "uniform":
            self.log_priors_ = np.full(
                len(self.classes_), -np.log(len(self.classes_)), dtype=np.float64
            )
        else:
            self.log_priors_ = np.log(counts / counts.sum())

        return self

    def log_likelihoods(
        self, X: ArrayLike, masks: Optional[ArrayLike] = None
    ) -> np.ndarray:
        """
        Compute per-class log-likelihood `log p(x | y = c)` of each sample for each class. Shape `(N, n_classes)`.
        """
        if not self.gmms_:
            raise RuntimeError("Call `fit(X, y)` before scoring or predicting.")
        feats = self._transform(X, masks=masks)
        lls = np.column_stack([self.gmms_[cls].score_samples(feats) for cls in self.classes_])
        return lls

    def predict_log_proba(
        self, X: ArrayLike, masks: Optional[ArrayLike] = None
    ) -> np.ndarray:
        """
        Compute posterior log-probabilities `log P(y = c | x)` of shape `(N, n_classes)`.
        
        Bayes theorem: P(y = c | x) = (P(x | y = c) * P (y = c) / Sum_k (P(x | y = k) P(y = k))
        """
        joint = self.log_likelihoods(X, masks=masks) + self.log_priors_[None, :]
        log_norm = logsumexp(joint, axis=1, keepdims=True)
        return joint - log_norm

    def predict_proba(
        self, X: ArrayLike, masks: Optional[ArrayLike] = None
    ) -> np.ndarray:
        """Compute posterior class probabilities `P(y = c | x)` of shape `(N, n_classes)`."""
        return np.exp(self.predict_log_proba(X, masks=masks))

    def predict(
        self, X: ArrayLike, masks: Optional[ArrayLike] = None
    ) -> np.ndarray:
        """Assign each datapoint to the highest-posterior class. Shape (N, )"""
        probs = self.predict_log_proba(X, masks=masks)
        indices = probs.argmax(axis=1)
        return np.array([self.classes_[int(i)] for i in indices])

    def score_samples(
        self, X: ArrayLike, masks: Optional[ArrayLike] = None
    ) -> np.ndarray:
        """Compute marginal log-likelihood `log p(x)` (higher = closer to real distribution)."""
        joint = self.log_likelihoods(X, masks=masks) + self.log_priors_[None, :]
        return logsumexp(joint, axis=1) # (N, )

    def evaluate(
        self,
        X: ArrayLike,
        y_true: Sequence[Any] | ArrayLike,
        masks: Optional[ArrayLike] = None,
    ) -> Dict[str, Any]:
        """Evaluate new/generated latents against expected class labels `y_true`.

        Returns:
            dict: Contains `accuracy`, `mean_log_likelihood`, `mean_true_log_likelihood`,
                `mean_true_prob`, `y_pred`, `probs`, and `log_likelihoods`.
        """
        y_arr = y_true.detach().cpu().numpy() if isinstance(y_true, torch.Tensor) else np.asarray(y_true)
        lls = self.log_likelihoods(X, masks=masks)
        joint = lls + self.log_priors_[None, :]
        marginal_ll = logsumexp(joint, axis=1)
        probs = np.exp(joint - marginal_ll[:, None])

        pred_idx = probs.argmax(axis=1)
        y_pred = np.array([self.classes_[int(i)] for i in pred_idx])

        cls_to_idx = {c: i for i, c in enumerate(self.classes_)}
        true_idx = np.array([cls_to_idx[c] for c in y_arr], dtype=int) 
        true_ll = lls[np.arange(len(y_arr)), true_idx] # (N, 1)
        true_prob = probs[np.arange(len(y_arr)), true_idx] # (N, 1)

        return {
            "accuracy": float((y_pred == y_arr).mean()),
            "mean_log_likelihood": float(np.mean(marginal_ll)),
            "mean_true_log_likelihood": float(np.mean(true_ll)),
            "mean_true_prob": float(np.mean(true_prob)),
            "y_pred": y_pred,
            "probs": probs,
            "log_likelihoods": lls,
        }
