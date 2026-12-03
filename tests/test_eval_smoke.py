"""Smoke tests for `eval.gmm` latent pooling and density/classification evaluation."""

import numpy as np
import torch

from eval.gmm import LatentGaussianMixture, pool_latents


def test_pool_latents_respects_padding_mask():
    # Valid frames have value 2.0; padded frames have huge garbage 1e6
    latents = torch.full((3, 6, 4), 2.0)
    latents[:, 4:, :] = 1e6
    masks = torch.tensor(
        [
            [True, True, True, True, False, False],
            [True, True, True, True, False, False],
            [True, True, True, True, False, False],
        ]
    )

    pooled_mean = pool_latents(latents, masks=masks, mode="mean")
    assert pooled_mean.shape == (3, 4)
    assert np.allclose(pooled_mean, 2.0)

    pooled_ms = pool_latents(latents, masks=masks, mode="mean_std")
    assert pooled_ms.shape == (3, 8)
    assert np.allclose(pooled_ms[:, :4], 2.0)
    assert np.allclose(pooled_ms[:, 4:], 0.0)


def test_latent_gmm_fit_predict_and_evaluate():
    rng = np.random.default_rng(42)
    n_per_class, t_len, d_lat = 20, 8, 6

    c0 = rng.normal(loc=-3.0, scale=0.4, size=(n_per_class, t_len, d_lat))
    c1 = rng.normal(loc=+3.0, scale=0.4, size=(n_per_class, t_len, d_lat))
    X = np.concatenate([c0, c1], axis=0)
    y = np.array(["Diana"] * n_per_class + ["Badius"] * n_per_class)
    masks = np.ones((len(X), t_len), dtype=bool)
    masks[:, -2:] = False

    gmm = LatentGaussianMixture(
        n_components=1,
        covariance_type="diag",
        pca_dim=4,
        standardize=True,
        prior="uniform",
        pool_mode="mean",
        random_state=42,
    ).fit(X, y, masks=masks)

    probs = gmm.predict_proba(X, masks=masks)
    assert probs.shape == (len(X), 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    scores = gmm.score_samples(X, masks=masks)
    assert scores.shape == (len(X),)
    assert np.all(np.isfinite(scores))

    res = gmm.evaluate(X, y, masks=masks)
    assert res["accuracy"] == 1.0
    assert res["mean_true_prob"] > 0.95
