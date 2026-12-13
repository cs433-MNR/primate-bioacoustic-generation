# Evaluation Suite (`src/eval/`)

Model-agnostic evaluation tools for primate bioacoustic generative models (`SmallAudioDiT`, `TangoFlux`, `AudioLDM2`) and neural audio codecs (`Oobleck`, `EnCodec`, `DAC`).

```text
src/eval/
├── __init__.py        # Unified exports
├── classification.py  # AVEX species & call-type classification accuracy, confidence, and paired codec metrics
├── gmm.py             # Class-conditional LatentGaussianMixture density & Bayes posterior in latent space
├── metrics.py         # Codec-agnostic distribution (FD/MMD/PRDC), memorization, and full-band acoustic metrics
└── README.md          # This guide
```

---

## Metric Families & How to Interpret Them

### 1. Semantic / Conditioning Fidelity (`classification.py`)
Uses the pretrained **AVEX** linear probes (`taiprimates.classification.LinearClassifier`, 16 kHz) for `species` (6 classes) and `calltype` (5 classes).

| Metric | Direction | What it measures |
|---|---|---|
| `species_acc`, `calltype_acc`, `joint_acc` | Higher is better (`0 -> 1`) | Whether generated calls are recognized as the conditioned species, call type, and both simultaneously. |
| `mean_species_p`, `mean_calltype_p`, `mean_joint_p` | Higher is better (`0 -> 1`) | Softmax probability assigned to the target class (more sensitive than hard accuracy). |
| `species_entropy`, `calltype_entropy` | Context-dependent (`0 -> 1`) | Prediction uncertainty (`0` = maximally confident, `1` = uniform confusion). |
| `agreement` (paired codec eval) | Higher is better (`0 -> 1`) | Fraction of clips whose AVEX prediction is preserved after codec encode -> decode round-trip. |

> **Limitation:** AVEX resamples audio to **16 kHz** (8 kHz Nyquist) and cannot detect mode collapse, training-clip memorization, or high-frequency quality above 8 kHz. Pair it with the metrics below.

---

### 2. Codec-Latent Density (`gmm.py`)
Fits one class-conditional `LatentGaussianMixture` `p(x | y = c)` per class on temporally pooled codec latents (`mean` or `mean_std`, respecting padding masks).

| Metric | Direction | What it measures |
|---|---|---|
| `score_samples(z)` (`log p(z)`) | Higher is better | Marginal log-likelihood of generated latents under the real training latent distribution (detects out-of-distribution artifacts). |
| `predict_proba(z)` / `evaluate(...)` | Higher accuracy / `mean_true_prob` | Generative Bayes classification in codec latent space (useful for fast, codec-only ablations without decoding waveforms). |

> **Scope:** Compares models that share the **same** codec latent space (e.g., `SmallAudioDiT-Oobleck` vs. `TangoFlux`).

---

### 3. Codec-Agnostic Distribution & Mode-Collapse Metrics (`metrics.py`)
Computed on decoded waveforms via **768-d AVEX embeddings** (`extract_avex_embeddings`), enabling direct apples-to-apples comparison across **different codecs and architectures** (`SmallAudioDiT`, `TangoFlux`, `AudioLDM2`).

| Metric | Function | Direction | What it measures |
|---|---|---|---|
| **Bioacoustic Fréchet Distance (`fd`)** | `frechet_distance` | Lower is better (`0` = identical) | Bioacoustic analogue of FAD (`FD_avex`): Gaussian distance between real `test` and generated AVEX embeddings. |
| **Multi-Scale RBF MMD (`mmd`)** | `mmd_rbf` | Lower is better (`0` = identical) | Unbiased Maximum Mean Discrepancy; much more reliable than `fd` on small per-class counts (`N = 15..50`). |
| **Precision / Density** | `density_and_coverage` | Higher is better (`precision` in `[0, 1]`, `density ~ 1.0`) | **Fidelity**: do generated clips land inside the real data manifold? (`density` is more outlier-resistant than `precision`.) |
| **Recall / Coverage** | `density_and_coverage` | Higher is better (`[0, 1]`) | **Diversity**: do generated clips cover the full variety of real calls, or did the model collapse to 1–2 prototypes? |
| **Cosine Alignment & Diversity** | `cosine_similarity_metrics` | Higher `*_sim`, lower `mean_nn_real_cos_dist`, `gen_pairwise_cos_dist ~ real_pairwise_cos_dist` | Lightweight cosine-space check that works even on small per-class batches (`N = 4..16`): centroid similarity, nearest-real cosine distance, and generated vs. real pairwise diversity. |
| **NDB / K & JSD** | `ndb_and_jsd` | Lower is better (`[0, 1]`, `0` = identical) | Clusters real embeddings once into `K` k-means bins and checks mode collapse via two-sample proportion z-tests (`ndb_over_k`, Richardson & Weiss 2018) and base-2 Jensen-Shannon Divergence (`jsd`, Lin 1991). Best at dataset level (~400 clips, `n_bins=20..30`). |

> **Tip (Cosine Space for AVEX):** Pass `metric="cosine", normalize=True` to `distribution_metrics(...)` (or `normalize=True` to `mmd_rbf` / `frechet_distance`) to evaluate in L2-normalized cosine space, which removes loudness/norm drift in 768-d AVEX embeddings.

---

### 4. Memorization & Overfitting Detection (`metrics.py`)
Essential when fine-tuning large pretrained models (e.g., 515M TangoFlux + LoRA) on ~1.9k training clips. Computes nearest-neighbor cosine distance (`1 - cos_sim`) from each generated clip to `train` (`d_train`) vs. held-out `test` (`d_test`).

| Metric | Healthy Generalization | Memorization / Overfitting |
|---|---|---|
| `gen_gap` (`mean(d_test - d_train)`) | Near `0.0` | Large positive (`d_train << d_test`) |
| `dist_ratio` (`mean(d_train) / mean(d_test)`) | Near `1.0` | `<< 1.0` (e.g., `< 0.7`) |
| `copy_rate` (`cos_sim >= 0.95` to train) | Near `0.0` | Elevated (generated clips copy training examples) |
| `p95_train_sim`, `max_train_sim` | Moderate | Close to `1.0` |

Pass `return_per_sample=True` to `memorization_metrics(...)` to retrieve `nn_train_idx` and listen to the closest training clip for any suspicious generated sample.

---

### 5. Full-Band Bioacoustic Signal Metrics (`metrics.py`)
Evaluates waveforms at their **native sample rate** (e.g., 44.1 kHz for TangoFlux/Oobleck vs. 16 kHz for AudioLDM2) and compares real `test` vs. generated distributions via **Wasserstein-1 (Earth Mover's) distance** (`w1_*`, lower is better).

| Feature | What it captures |
|---|---|
| `spectral_centroid_hz` | Center of mass of the spectrum (overall pitch / brightness). |
| `spectral_bandwidth_hz` | Spread of frequencies around the centroid (richness of harmonics). |
| `spectral_flatness` | Tonality vs. noisiness (`0` = pure harmonic/tonal call, `1` = white noise; detects metallic/noisy artifacts). |
| `hf_energy_ratio` | Fraction of energy above `hf_cutoff_hz` (default `8,000 Hz`). Directly quantifies full-band 44.1 kHz fidelity that 16 kHz AVEX cannot see. |
| `active_duration_s` | Duration of frames within `-30 dB` of peak frame RMS (actual call length vs. silent padding). |
| `rms_db` | Overall loudness / energy level in dB. |
| `duration_mae_s` *(optional)* | Mean absolute error between `active_duration_s` and `requested_duration` (checks duration-conditioning adherence). |

---

## Quick Usage Example

```python
from eval import (
    load_avex_classifier_dict,
    extract_avex_embeddings,
    distribution_metrics,
    memorization_metrics,
    acoustic_feature_distances,
)

# 1. Reuse your loaded AVEX classifier dict to extract 768-d embeddings (no duplicate backbone load)
classifiers = load_avex_classifier_dict(device="auto")

train_embs = extract_avex_embeddings(real_train_wavs, classifiers=classifiers)
test_embs  = extract_avex_embeddings(real_test_wavs,  classifiers=classifiers)
gen_embs   = extract_avex_embeddings((gen_wavs, 44100), classifiers=classifiers)

# 2. Distribution & mode-collapse metrics (real test vs. generated)
dist = distribution_metrics(test_embs, gen_embs, k=5)
# -> {"fd": ..., "mmd": ..., "precision": ..., "recall": ..., "density": ..., "coverage": ...}

# 3. Memorization check (train vs. test nearest-neighbor cosine distances)
mem = memorization_metrics(train_embs, test_embs, gen_embs, copy_threshold=0.95)
# -> {"gen_gap": ..., "dist_ratio": ..., "copy_rate": ..., "max_train_sim": ...}

# 4. Full-band 44.1 kHz acoustic feature distances (Wasserstein-1 + duration adherence)
ac = acoustic_feature_distances(
    real_test_wavs,
    (gen_wavs, 44100),
    hf_cutoff_hz=8000.0,
    requested_duration=3.0,
)
# -> {"w1_spectral_centroid_hz": ..., "w1_hf_energy_ratio": ..., "duration_mae_s": ...}
```
