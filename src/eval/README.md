# Evaluation Suite (`src/eval/`)

Model-agnostic evaluation and plotting suite for comparing primate vocalization generators (`SmallAudioDiT`, `TangoFlux`, `F5-TTS`, `VampNet`) and frozen audio codecs (`Oobleck`, `EnCodec`, `DAC`, `Vocos`) on identical held-out splits.

```text
src/eval/
├── __init__.py        # Unified public exports
├── classification.py  # 16 kHz AVEX species/calltype linear probes & paired codec round-trip eval
├── perch.py           # 32 kHz Google Perch 2.0 (ONNX) 1,536-d embeddings & train-fit linear probes
├── metrics.py         # Distribution (FD/MMD/PRDC/NDB/JSD), memorization, & native-SR acoustic metrics
├── gmm.py             # Class-conditional LatentGaussianMixture density & Bayes classifier in latent space
├── plots.py           # Shared notebook evaluation runners, master scorecard, and diagnostic plots
└── README.md
```

---

## Evaluation Axes

| Axis | Module | Encoder / Input | Core Metrics | Purpose |
|---|---|---|---|---|
| **1. Dual-Bandwidth Controllability** | `classification.py`, `perch.py` | 16 kHz **AVEX** (768-d BEATs) & 32 kHz **Perch 2.0** (1,536-d EfficientNet-B3 ONNX) | `species_acc`, `calltype_acc`, `joint_acc`, `macro_f1`, target probability, `agreement` | Verifies conditioned class fidelity; Perch 2.0 removes circularity with AVEX-REPA and captures 8–16 kHz harmonics. |
| **2. Distribution & Mode Collapse** | `metrics.py` | L2-normalized AVEX or Perch 2.0 embeddings | `fd` (cosine Fréchet Distance), `mmd` (multi-scale RBF), `precision` / `recall` / `density` / `coverage` (k-NN), `ndb_over_k`, `jsd`, class separation | Measures realism (fidelity) vs. diversity and detects prototype or conditioning collapse across architectures/codecs. |
| **3. Generalization vs. Memorization** | `metrics.py` | Nearest-neighbor cosine distance to `train` vs. `test` | `gen_gap` (`d_test - d_train`), `dist_ratio` (`d_train / d_test`), `copy_rate` (`cos >= 0.95`), `max_train_sim` | Detects training-clip copying (`gen_gap ~ 0`, `dist_ratio ~ 1`, low `copy_rate` = healthy generalization). |
| **4. Full-Band Signal Acoustics** | `metrics.py` | Native-SR waveforms (24 / 44.1 kHz) | Wasserstein-1 (`w1_*`) on `spectral_centroid_hz`, `spectral_bandwidth_hz`, `spectral_flatness`, `hf_energy_ratio` (>8 kHz), `active_duration_s`, `rms_db`, `duration_mae_s` | Quantifies tonal/spectral drift, high-frequency fidelity (>8 kHz), and duration adherence. |
| **5. Codec-Latent Density** | `gmm.py` | Pooled codec latents (`mean` / `mean_std`) | `score_samples(z)` (`log p(z)`), Bayes `predict_proba` | Fast waveform-free ablations between models sharing the same codec latent space. |
| **6. Scorecards & Plots** | `plots.py` | Per-model metric dicts & DataFrames | `evaluate_model_suite`, `evaluate_perch_suite`, `build_master_scorecard`, `plot_*` | Standardized cross-model tables and figures shared across `04_dit`, `05_tangoflux`, and `08_eval` notebooks. |

> **Perch 2.0 Setup:** `perch.py` runs `justinchuby/Perch-onnx` (`perch_v2.onnx`) via `onnxruntime` (no TensorFlow dependency) and fits L2-normalized logistic regression probes strictly on `Real (train)` via `fit_perch_probes`.

---

## Quick Usage

```python
from eval import (
    load_avex_classifier_dict,
    extract_avex_embeddings,
    load_perch_embedder,
    extract_perch_embeddings,
    fit_perch_probes,
    predict_perch_probes,
    distribution_metrics,
    memorization_metrics,
    acoustic_feature_distances,
)

# 1. AVEX embeddings (16 kHz, 768-d; reuses loaded classifier backbone)
classifiers = load_avex_classifier_dict(device="auto")
train_embs = extract_avex_embeddings(real_train_wavs, classifiers=classifiers)
test_embs  = extract_avex_embeddings(real_test_wavs,  classifiers=classifiers)
gen_embs   = extract_avex_embeddings((gen_wavs, 44100), classifiers=classifiers)

# 2. Independent Perch 2.0 embeddings & train-fit probes (32 kHz, 1,536-d ONNX)
perch = load_perch_embedder()
p_train = extract_perch_embeddings(real_train_wavs, embedder=perch)
p_gen   = extract_perch_embeddings((gen_wavs, 44100), embedder=perch)
probes  = fit_perch_probes(p_train, train_species, train_calltypes)
p_preds = predict_perch_probes(p_gen, probes)

# 3. Distribution, memorization, and full-band acoustic metrics
dist = distribution_metrics(test_embs, gen_embs, k=5, metric="cosine", normalize=True)
mem  = memorization_metrics(train_embs, test_embs, gen_embs, copy_threshold=0.95)
ac   = acoustic_feature_distances(real_test_wavs, (gen_wavs, 44100), hf_cutoff_hz=8000.0)
```
