# Trained Model Checkpoints (`models/`)

Pretrained checkpoints for the **6 final benchmarked models** (7 `.pt` files, ~4.1 GB total; `.pt` files are gitignored).

**Download link (restricted to `@epfl.ch` accounts):**
- [Generative Audio Synthesis for Primate Vocalizations — EPFL OneDrive](https://epflch-my.sharepoint.com/:f:/g/personal/nicola_rauseo_epfl_ch/IgBk9PPBSDtYS7ZBIClyjb4aARvNcyNb_e-BRJ2-G2MIht8?e=v0xyHK)

## Checkpoint Inventory

Place the downloaded `.pt` files directly inside `models/`:

| File (`models/`) | Size | Model | Config | Training Fallback (`out/`) |
|---|---:|---|---|---|
| `dit_oobleck_v3.pt` | 126 MB | `SmallAudioDiT v3 (Oobleck)` | [`configs/dit/dit_oobleck_v3.yaml`](../configs/dit/dit_oobleck_v3.yaml) | `out/dit_oobleck_v3/dit_oobleck.pt` |
| `dit_vocos_v3.pt` | 123 MB | `SmallAudioDiT (Vocos)` | [`configs/dit/dit_vocos.yaml`](../configs/dit/dit_vocos.yaml) | `out/dit_vocos/dit_vocos.pt` |
| `tangoflux_hybrid_large.pt` | 554 MB | `TangoFlux LoRA v2 Large (r=64)` | [`configs/tangoflux/tangoflux_lora_large.yaml`](../configs/tangoflux/tangoflux_lora_large.yaml) | `out/tangoflux_hybrid_large/tangoflux_hybrid_large.pt` |
| `tangoflux_hybrid_fullft.pt` | 1.5 GB | `TangoFlux Full FT` | [`configs/tangoflux/tangoflux_full_finetune.yaml`](../configs/tangoflux/tangoflux_full_finetune.yaml) | `out/tangoflux_hybrid_fullft/tangoflux_hybrid_fullft.pt` |
| `f5tts_model_best.pt` | 643 MB | `F5-TTS (Full FT)` | [`configs/f5tts/f5tts.yaml`](../configs/f5tts/f5tts.yaml) | `out/f5tts_model/best.pt` |
| `vampnet_coarse_best.pt` | 641 MB | `VampNet (Coarse)` | [`configs/vampnet/vampnet.yaml`](../configs/vampnet/vampnet.yaml) | `out/vampnet_coarse/best.pt` |
| `vampnet_c2f_best.pt` | 530 MB | `VampNet (Coarse-to-Fine)` | [`configs/vampnet/vampnet.yaml`](../configs/vampnet/vampnet.yaml) | `out/vampnet_c2f/best.pt` |

## Usage

- **Evaluation notebook:** [`notebooks/08_eval.ipynb`](../notebooks/08_eval.ipynb) automatically checks `models/` first via `resolve_ckpt(...)` and falls back to `out/` if you trained locally from scratch.
- **CLI synthesis:** Pass any downloaded file directly, e.g.:
  ```bash
  uv run python src/dit/generation.py --ckpt models/dit_vocos_v3.pt --species Diana --calltype Contact
  uv run python src/tangoflux/generation.py --config-name tangoflux_lora_large generation.ckpt=models/tangoflux_hybrid_large.pt
  uv run python src/f5tts/generate.py generation.ckpt=models/f5tts_model_best.pt generation.prompt_mode=none
  uv run python src/vampnet/generate.py generation.coarse_ckpt=models/vampnet_coarse_best.pt generation.c2f_ckpt=models/vampnet_c2f_best.pt
  ```

> **Note on intermediate ablation checkpoints:** Earlier developmental checkpoints (e.g., `SmallAudioDiT` v0–v2 in [`notebooks/04_dit.ipynb`](../notebooks/04_dit.ipynb) and `TangoFlux` v1–v2 in [`notebooks/05_tangoflux.ipynb`](../notebooks/05_tangoflux.ipynb)) are not uploaded to save storage space since they are superseded by the 6 final models above. Their results remain visible in the saved notebook outputs, and the checkpoints can be reproduced via [`docs/reproducibility.md`](../docs/reproducibility.md) or provided upon request.
