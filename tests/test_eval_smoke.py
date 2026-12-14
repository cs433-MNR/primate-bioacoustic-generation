"""Smoke tests for `eval.gmm` and `eval.metrics`."""

import numpy as np
import torch

from eval.gmm import LatentGaussianMixture, pool_latents
from eval.metrics import (
    ACOUSTIC_FEATURE_KEYS,
    acoustic_feature_distances,
    cosine_similarity_metrics,
    density_and_coverage,
    distribution_metrics,
    extract_acoustic_features,
    extract_avex_embeddings,
    frechet_distance,
    memorization_metrics,
    mmd_rbf,
    ndb_and_jsd,
)
from eval.perch import (
    PERCH_SR,
    PERCH_WINDOW_SAMPLES,
    extract_perch_embeddings,
    fit_perch_probes,
    predict_perch_probes,
    prepare_audio_for_perch,
)
from eval.plots import (
    build_master_scorecard,
    build_model_palette,
    evaluate_model_suite,
    evaluate_perch_suite,
    plot_acoustic_drift,
    plot_cfg_sweep,
    plot_class_separation_heatmaps,
    plot_confusion_matrices,
    plot_cross_encoder_agreement,
    plot_distribution_and_fidelity,
    plot_memorization_histograms,
    plot_pca_projection,
    plot_per_pair_joint_accuracy,
    plot_solver_steps_sweep,
    summarize_avex_leaderboard,
)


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


def test_distribution_metrics_identical_vs_shifted_and_mode_collapse():
    rng = np.random.default_rng(0)
    real = rng.normal(loc=0.0, scale=1.0, size=(60, 16))
    gen_good = rng.normal(loc=0.0, scale=1.0, size=(60, 16))
    gen_shifted = rng.normal(loc=5.0, scale=1.0, size=(60, 16))
    # Mode-collapsed generator: all points clustered tightly around a single real point
    gen_collapsed = real[0:1] + rng.normal(loc=0.0, scale=0.01, size=(60, 16))

    m_same = distribution_metrics(real, real, k=5)
    assert m_same["fd"] < 1e-4
    assert m_same["mmd"] < 1e-4

    m_good = distribution_metrics(real, gen_good, k=5)
    m_shift = distribution_metrics(real, gen_shifted, k=5)
    assert m_good["fd"] < m_shift["fd"]
    assert m_good["mmd"] < m_shift["mmd"]
    assert m_good["precision"] > m_shift["precision"]
    assert m_good["density"] > m_shift["density"]
    assert m_good["coverage"] > m_shift["coverage"]

    # Mode collapse should have high density/precision but low coverage/recall
    dc_col = density_and_coverage(real, gen_collapsed, k=5)
    assert dc_col["precision"] > 0.9
    assert dc_col["coverage"] < 0.35
    assert dc_col["recall"] < 0.35

    # Direct function sanity with torch tensors + cosine-space normalize=True
    assert frechet_distance(torch.from_numpy(real), torch.from_numpy(gen_good)) >= 0.0
    assert mmd_rbf(torch.from_numpy(real), torch.from_numpy(gen_good)) >= 0.0

    m_cos_same = distribution_metrics(real, real * 3.0, k=5, metric="cosine", normalize=True)
    assert m_cos_same["fd"] < 1e-4
    assert m_cos_same["mmd"] < 1e-4

    # Cosine similarity metrics (small-batch friendly + mode collapse check)
    cs_good = cosine_similarity_metrics(real, gen_good)
    cs_col = cosine_similarity_metrics(real, gen_collapsed)
    assert cs_good["gen_pairwise_cos_dist"] > 0.5
    assert cs_col["gen_pairwise_cos_dist"] < 0.01  # collapsed -> near-zero pairwise distance
    assert cs_col["mean_nn_real_cos_dist"] < 0.01  # sits right on real[0]

    # NDB & JSD: identical == 0, i.i.d. low, mode-collapsed high
    nj_same = ndb_and_jsd(real, real, n_bins=10, random_state=0)
    nj_good = ndb_and_jsd(real, gen_good, n_bins=10, random_state=0)
    nj_col = ndb_and_jsd(real, gen_collapsed, n_bins=10, random_state=0)
    assert nj_same["ndb"] == 0.0 and nj_same["jsd"] < 1e-8
    assert nj_good["jsd"] < nj_col["jsd"]
    assert nj_good["ndb_over_k"] < nj_col["ndb_over_k"]
    assert nj_col["ndb_over_k"] > 0.5


def test_memorization_metrics_copy_vs_generalization():
    rng = np.random.default_rng(1)
    train = rng.normal(size=(50, 32))
    test = rng.normal(size=(50, 32))

    # Case 1: Memorized copies of training clips (+ tiny jitter)
    gen_copy = train[:20] + rng.normal(scale=0.005, size=(20, 32))
    mem_copy = memorization_metrics(train, test, gen_copy, copy_threshold=0.95, return_per_sample=True)
    assert mem_copy["copy_rate"] == 1.0
    assert mem_copy["gen_gap"] > 0.3
    assert mem_copy["dist_ratio"] < 0.2
    assert np.array_equal(mem_copy["nn_train_idx"], np.arange(20))

    # Case 2: Independent i.i.d. samples from the same distribution (generalizing)
    gen_iid = rng.normal(size=(40, 32))
    mem_iid = memorization_metrics(train, test, gen_iid, copy_threshold=0.95)
    assert mem_iid["copy_rate"] == 0.0
    assert abs(mem_iid["gen_gap"]) < 0.15
    assert 0.7 < mem_iid["dist_ratio"] < 1.3


def test_acoustic_features_hf_band_and_duration():
    sr_44k = 44100
    sr_16k = 16000
    t_44k = np.arange(int(2.0 * sr_44k)) / sr_44k
    t_16k = np.arange(int(2.0 * sr_16k)) / sr_16k

    # 1.0s active tone at 12 kHz (above 8 kHz cutoff) followed by 1.0s silence
    hf_clip = np.zeros_like(t_44k, dtype=np.float32)
    hf_clip[:sr_44k] = 0.5 * np.sin(2.0 * np.pi * 12000.0 * t_44k[:sr_44k])

    # 1.0s active tone at 2 kHz (below 8 kHz cutoff) at 16 kHz
    lf_clip = np.zeros_like(t_16k, dtype=np.float32)
    lf_clip[:sr_16k] = 0.5 * np.sin(2.0 * np.pi * 2000.0 * t_16k[:sr_16k])

    f_hf = extract_acoustic_features([(hf_clip, sr_44k)], hf_cutoff_hz=8000.0)
    f_lf = extract_acoustic_features([(lf_clip, sr_16k)], hf_cutoff_hz=8000.0)

    assert set(f_hf.keys()) == set(ACOUSTIC_FEATURE_KEYS)
    assert f_hf["hf_energy_ratio"][0] > 0.9
    assert f_lf["hf_energy_ratio"][0] == 0.0
    assert abs(f_hf["spectral_centroid_hz"][0] - 12000.0) < 300.0
    assert abs(f_lf["spectral_centroid_hz"][0] - 2000.0) < 200.0
    assert abs(f_hf["active_duration_s"][0] - 1.0) < 0.08
    assert f_hf["spectral_flatness"][0] < 0.1  # pure sinusoid -> very tonal

    # Self-distance must be 0; cross-distance must be large; duration MAE should be near 0
    d_same = acoustic_feature_distances(
        [(hf_clip, sr_44k), (hf_clip, sr_44k)],
        [(hf_clip, sr_44k), (hf_clip, sr_44k)],
        requested_duration=1.0,
    )
    assert d_same["w1_spectral_centroid_hz"] == 0.0
    assert d_same["w1_hf_energy_ratio"] == 0.0
    assert d_same["duration_mae_s"] < 0.08

    d_diff = acoustic_feature_distances(
        [(hf_clip, sr_44k), (hf_clip, sr_44k)],
        [(lf_clip, sr_16k), (lf_clip, sr_16k)],
    )
    assert d_diff["w1_spectral_centroid_hz"] > 9000.0
    assert d_diff["w1_hf_energy_ratio"] > 0.9


def test_extract_avex_embeddings_accepts_single_or_dict():
    class _StubClassifier:
        def embed(self, wavs, sr=None):
            return np.stack([np.full(8, float(i + 1), dtype=np.float32) for i in range(len(wavs))])

    stub = _StubClassifier()
    clips = [(np.zeros(1600, dtype=np.float32), 16000), (np.ones(1600, dtype=np.float32), 16000)]

    e_single = extract_avex_embeddings(clips, classifier=stub)
    e_dict = extract_avex_embeddings(clips, classifiers={"species": stub, "calltype": stub})
    e_dict_pos = extract_avex_embeddings(clips, classifier={"calltype": stub})
    assert e_single.shape == (2, 8)
    assert np.array_equal(e_single, e_dict)
    assert np.array_equal(e_single, e_dict_pos)


def test_perch_prepare_extract_and_probes():
    class _StubPerchEmbedder:
        def embed_windows(self, windows: np.ndarray) -> np.ndarray:
            assert windows.ndim == 2 and windows.shape[1] == PERCH_WINDOW_SAMPLES
            # Deterministic 16-d embedding derived from window mean & energy
            means = windows.mean(axis=1, keepdims=True)
            stds = windows.std(axis=1, keepdims=True)
            return np.concatenate(
                [np.repeat(means, 8, axis=1), np.repeat(stds, 8, axis=1)], axis=1
            ).astype(np.float32)

    # Clip 0: 1 s at 16 kHz (needs resampling to 32 kHz + padding to 5 s)
    clip_short = (np.full(16000, 0.25, dtype=np.float32), 16000)
    # Clip 1: 7 s at 32 kHz (splits into 2 windows -> mean-pooled)
    clip_long = (np.full(int(7.0 * PERCH_SR), -0.25, dtype=np.float32), PERCH_SR)

    for pad_mode in ("zero", "center", "repeat"):
        wins, spans = prepare_audio_for_perch([clip_short, clip_long], pad_mode=pad_mode)
        assert wins.shape == (3, PERCH_WINDOW_SAMPLES)
        assert spans == [(0, 1), (1, 3)]

    embs = extract_perch_embeddings(
        [clip_short, clip_long],
        embedder=_StubPerchEmbedder(),
        batch_size=2,
        pad_mode="zero",
    )
    assert embs.shape == (2, 16)
    assert embs.dtype == np.float32
    assert embs[0, 0] > 0.0 and embs[1, 0] < 0.0

    # Linear probes on synthetic separable 16-d embeddings
    rng = np.random.default_rng(7)
    n_per = 12
    x_tr = np.vstack([
        rng.normal(loc=+3.0, scale=0.3, size=(n_per, 16)),
        rng.normal(loc=-3.0, scale=0.3, size=(n_per, 16)),
    ])
    sp_tr = ["Diana"] * n_per + ["Badius"] * n_per
    ct_tr = ["Alarm"] * n_per + ["Contact"] * n_per

    probes = fit_perch_probes(x_tr, sp_tr, ct_tr, random_state=7)
    preds = predict_perch_probes(x_tr, probes)
    assert set(preds.keys()) == {"species", "calltype"}
    sp_probs, sp_pred, sp_names = preds["species"]
    ct_probs, ct_pred, ct_names = preds["calltype"]
    assert sp_probs.shape[0] == len(x_tr) and ct_probs.shape[0] == len(x_tr)
    assert sp_names[:n_per] == ["Diana"] * n_per
    assert sp_names[n_per:] == ["Badius"] * n_per
    assert ct_names[:n_per] == ["Alarm"] * n_per
    assert ct_names[n_per:] == ["Contact"] * n_per


def test_unified_eval_suite_and_plots_smoke():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    rng = np.random.default_rng(123)
    pairs = [("Diana", "Alarm"), ("Badius", "Contact")]
    pair_names = [f"{sp} / {ct}" for sp, ct in pairs]
    model_names = [f"Model_{i}" for i in range(6)]  # >4 models to exercise multi-row grid wrapping

    real_eval_embs = rng.normal(size=(20, 32))
    real_train_embs = rng.normal(size=(30, 32))
    real_eval_pair_labels = [pair_names[i % 2] for i in range(20)]
    real_eval_df = pd.DataFrame([{"species": pairs[i % 2][0], "calltype": pairs[i % 2][1]} for i in range(20)])
    real_train_df = pd.DataFrame([{"species": pairs[i % 2][0], "calltype": pairs[i % 2][1]} for i in range(30)])

    gen_embs = {m: rng.normal(size=(16, 32)) for m in model_names}
    gen_pair_labels = {m: [pair_names[i % 2] for i in range(16)] for m in model_names}
    model_meta_dfs = {
        m: pd.DataFrame([{"species": pairs[i % 2][0], "calltype": pairs[i % 2][1]} for i in range(16)])
        for m in model_names
    }

    sr = 16000
    t = np.arange(sr // 2) / sr
    wav_a = (0.3 * np.sin(2.0 * np.pi * 2000.0 * t).astype(np.float32), sr)
    real_audio = [wav_a for _ in range(4)]
    gen_audio = {m: [wav_a for _ in range(4)] for m in model_names}
    req_durs = {m: np.full(4, 0.5) for m in model_names}

    suite = evaluate_model_suite(
        model_names,
        real_eval_embs=real_eval_embs,
        real_train_embs=real_train_embs,
        real_eval_pair_labels=real_eval_pair_labels,
        gen_embs_by_model=gen_embs,
        gen_pair_labels_by_model=gen_pair_labels,
        pair_names=pair_names,
        real_label="Real (val)",
        real_eval_paths=real_audio,
        gen_audio_by_model=gen_audio,
        requested_durations_by_model=req_durs,
        n_bins=4,
        seed=42,
    )
    # Identical metrics dictionary schema per model
    expected_sections = {"distribution", "separation", "memorization", "acoustics"}
    for m in model_names:
        assert set(suite["per_model"][m].keys()) == expected_sections

    perch_suite = evaluate_perch_suite(
        model_names,
        real_eval_perch=real_eval_embs,
        real_train_perch=real_train_embs,
        real_eval_df=real_eval_df,
        real_train_df=real_train_df,
        model_meta_dfs=model_meta_dfs,
        gen_perch_by_model=gen_embs,
        real_eval_pair_labels=real_eval_pair_labels,
        gen_pair_labels_by_model=gen_pair_labels,
        active_pairs=pairs,
        pair_names=pair_names,
        real_label="Real (val)",
        n_bins=4,
        pca_dim=8,
        seed=42,
    )
    assert len(perch_suite["lb_df"]) == len(model_names) + 1

    # Synthetic AVEX bench_df
    bench_rows = []
    for name in ["Real (val)"] + model_names:
        for sp_i, (sp, ct) in enumerate(pairs):
            bench_rows.append({
                "model_name": name,
                "codec": "real" if name.startswith("Real") else "oobleck",
                "species": sp,
                "calltype": ct,
                "sp_acc": 0.75,
                "ct_acc": 0.80,
                "joint_acc": 0.65,
                "mean_sp_prob": 0.7,
                "mean_ct_prob": 0.75,
                "mean_joint_prob": 0.55,
                "sp_entropy": 0.2,
                "ct_entropy": 0.15,
                "sp_preds": [sp_i, sp_i, sp_i, sp_i],
                "ct_preds": [sp_i, sp_i, sp_i, sp_i],
                "sp_tgt": sp_i,
                "ct_tgt": sp_i,
            })
    bench_df = pd.DataFrame(bench_rows)
    lb_df = summarize_avex_leaderboard(bench_df)
    assert "macro_joint_f1" in lb_df.columns

    master = build_master_scorecard(lb_df, suite["dist_df"], suite["mem_df"], suite["ac_w1_df"], perch_res=perch_suite)
    assert len(master) == len(model_names)
    assert "perch_joint_acc" in master.columns and "perch_mmd_cos" in master.columns

    palette = build_model_palette(["Real (val)"] + model_names)
    assert palette["Real (val)"] == "#4a5568"

    # Exercise every unified plot function without display
    plot_per_pair_joint_accuracy(bench_df, palette=palette, show=False)
    cm_figs = plot_confusion_matrices(bench_df, max_cols=4, show=False)
    assert len(cm_figs) == 2  # 6 models wrapped into 4 + 2
    plot_distribution_and_fidelity(suite["dist_df"], palette=palette, show=False)
    plot_class_separation_heatmaps(suite["sep_results"], pair_names, max_cols=4, show=False)
    sep_entries = [("Real (val)", real_eval_embs, real_eval_pair_labels)] + [
        (m, gen_embs[m], gen_pair_labels[m]) for m in model_names
    ]
    plot_pca_projection(sep_entries, real_eval_embs, suite["sep_results"]["Real (val)"]["centroids"], pair_names, max_cols=4, show=False)
    plot_memorization_histograms(suite["mem_details"], eval_split="val", max_cols=4, show=False)
    plot_acoustic_drift(suite["ac_raw"], real_label="Real (val)", palette=palette, show=False)
    plot_cross_encoder_agreement(lb_df, perch_suite["lb_df"], suite["dist_df"], perch_suite["dist_df"], real_label="Real (val)", show=False)

    cfg_df = pd.DataFrame([
        {"model_name": "Model_0", "cfg_species": c, "cfg_call": c, "joint_acc": 0.5, "mean_joint_prob": 0.4, "z_norm_std": 1.0, "latent_diversity": 0.3}
        for c in (1.0, 2.0, 3.0)
    ])
    plot_cfg_sweep(cfg_df, palette=palette, show=False)
    steps_df = pd.DataFrame([
        {"model_name": "Model_0", "weights": "ema", "solver": "midpoint", "nfe": n, "joint_acc": 0.5, "mean_joint_prob": 0.4, "sec_per_clip": 0.2 * n}
        for n in (10, 20, 40)
    ])
    plot_solver_steps_sweep(steps_df, palette=palette, show=False)
    plt.close("all")
