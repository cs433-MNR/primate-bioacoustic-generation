# Analysis & Evaluation Notebooks (`notebooks/`)

Notebooks reproducing the dataset audit, preprocessing comparison, codec round-trip benchmark, model ablations, and final held-out `test` evaluation. All notebooks include saved cell outputs and figures so results can be inspected directly without access to the non-public UNINE dataset.

## Execution & Reading Order

| Notebook | Purpose |
|---|---|
| `01_dataset.ipynb` | Corpus EDA, duration profiles, 48 kHz spectral audit, and bout-grouped `70/15/15` split checks |
| `02_preprocessing.ipynb` | Raw vs. spectral gating (`noisereduce`) vs. MixIT comparison (spectrograms & validation AVEX) |
| `03_codecs.ipynb` | Frozen codec round-trip audit (`EnCodec`, `DAC`, `Oobleck`, `Vocos`) & latency/footprint analysis |
| `04_dit.ipynb` | `SmallAudioDiT` validation ablations (`v0`–`v3`, `Vocos`), CFG/solver sweeps, and diagnostics |
| `05_tangoflux.ipynb` | TangoFlux fine-tuning trajectory (zero-shot, `v1`–`v4` LoRA / Full FT) and diagnostics |
| `08_eval.ipynb` | **Final held-out `test` cross-model benchmark** (AVEX, Perch 2.0, FD/MMD/PRDC, memorization, acoustics, spectrograms) |

## Subfolders
- **`eval/`**: Exported CSV scorecards (`master_scorecard.csv`, `avex_leaderboard.csv`, `perch_leaderboard.csv`, distribution/memorization/acoustic tables) produced by `08_eval.ipynb`.

## Checkpoints & Re-running Locally

- **Final benchmark (`08_eval.ipynb`):** Download the 6 final trained checkpoints into [`models/`](../models/README.md) from [EPFL OneDrive](https://epflch-my.sharepoint.com/:f:/g/personal/nicola_rauseo_epfl_ch/IgBk9PPBSDtYS7ZBIClyjb4aARvNcyNb_e-BRJ2-G2MIht8?e=v0xyHK) (`@epfl.ch` access). `08_eval.ipynb` automatically loads `models/*.pt` and falls back to `out/` if you trained locally.
- **Ablation notebooks (`04_dit.ipynb`, `05_tangoflux.ipynb`):** Older intermediate checkpoints (DiT v0–v2, TangoFlux v1–v2) are not uploaded to save storage space since they are superseded by the final models; they are available upon request or can be retrained using [`docs/reproducibility.md`](../docs/reproducibility.md) (all figures and tables remain visible in the saved outputs).
- **Environment:** Install the Jupyter extra (`uv sync --extra notebooks --extra eval`).
