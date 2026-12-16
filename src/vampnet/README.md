# VampNet Fine-Tuning

Full fine-tuning of [VampNet](https://github.com/hugofloresgarcia/vampnet) on the Taï primate calls,
with a direct comparison between the **original** model and the **fine-tuned** one.

VampNet is the *discrete-token* representative among the pretrained backbones (the AudioLM family,
but non-autoregressive):
* **Different architecture:** a masked acoustic token model on a neural codec, unlike the continuous
  flow / diffusion models (`src/dit/`, TangoFlux, F5-TTS).
* **Animal-sound variant:** the same architecture was adapted to animal sounds by
  [WhAM](https://github.com/Project-CETI/wham) (Freesound/AudioSet animals + marine mammals).
  Its checkpoints load with the same code, see below.

## Architecture Overview

1. **LAC codec** (frozen): 44.1 kHz audio → 14 residual codebooks of 1024 tokens (hop 768,
   ~57 frames/s) and back.
2. **Coarse transformer** (~330M params, bidirectional, 20 layers): models codebooks 0–3.
3. **Coarse-to-fine (c2f) transformer** (16 layers): predicts codebooks 4–13 given 0–3.
4. **Generation** is MaskGIT-style. Start from masked tokens, predict all of them, keep the most
   confident ones, re-mask the rest, and repeat for a few steps. Coarse first, then c2f.

**Training objective (VampNet's own):** each step masks a random fraction `cos(r·π/2)` of the tokens
and predicts them with cross-entropy (label smoothing 0.1). All transformer weights are trained
(fp32 master weights, bf16 autocast) with an EMA copy. The EMA weights are used for validation,
previews and `best.pt`.

**Label conditioning:** a `label` control is added through VampNet's own control encoder. It is a
per-frame vector of one-hot species, one-hot call type and an *active* flag (1 inside the call),
projected and added to the token embeddings, with VampNet's classifier-free-guidance dropout.
The original checkpoints have no such input, so its projection is learned during fine-tuning.

### Implementation notes

* **Vendored code:** the upstream `vampnet` package pins `torch==2.4.1` / `numpy==1.23` and pulls
  `wavebeat` / `gradio`, which can't be installed with Python 3.12. The model and codec code
  (MIT) are vendored in `third_party/` with their licences.
* **Control bug fixed:** upstream `generate()` sets up CFG for controls but never passes them to the
  model. `model.sample_tokens` passes them.
* **LoRA layers:** every upstream projection is a `loralib.Linear` that adds its LoRA branch into
  the weight on `.eval()`. `flatten_lora` applies that merge once, then zeroes and freezes the
  branch. The tests check that the loaded model gives exactly upstream's inference output.

## Data

The clips come from `data.clips_dir` (`data/clips_mixit` by default), selected and split exactly
like the latent caches (`dataset.encode._collect_valid_clips`), so the `train` / `val` clips are
identical to the DiT, TangoFlux and F5-TTS. Each clip is zero-padded to `data.window_sec` (3 s),
encoded once with LAC and cached in `data/vampnet_tokens/`. Sampling is tempered class-balanced
(`alpha=0.5`).

## Setup

```bash
uv sync --extra vampnet --extra eval
```

The first run downloads `codec.pth`, `coarse.pth` and `c2f.pth` (~3 GB, `hugggof/vampnet`,
CC-BY-SA-4.0) from Hugging Face. To start from **WhAM** instead, download its weights from
[Zenodo](https://doi.org/10.5281/zenodo.17633708) and point `model.coarse` / `model.c2f` to them.
Note that WhAM's weights are CC BY-NC-ND: fine-tuned versions can't be shared.

## Usage

```bash
# 1. Original model: unconditional (no label input) and "vamp" (variations of real calls)
uv run python src/vampnet/generate.py generation.coarse_ckpt=null generation.c2f_ckpt=null generation.tag=original
uv run python src/vampnet/generate.py generation.coarse_ckpt=null generation.c2f_ckpt=null generation.tag=original generation.prompt_mode=vamp

# 2. Smoke test (also builds the token cache)
uv run python src/vampnet/train.py train.max_steps=20 train.out_dir=out/vampnet_smoke

# 3. Full fine-tune: coarse first, then c2f (c2f matters less; skip it if short on time)
uv run python src/vampnet/train.py
uv run python src/vampnet/train.py stage=c2f

# 4. Fine-tuned model (uses out/vampnet_coarse/best.pt + out/vampnet_c2f/best.pt)
uv run python src/vampnet/generate.py
uv run python src/vampnet/generate.py generation.prompt_mode=vamp
# only coarse fine-tuned: add generation.c2f_ckpt=null
```

**Prompt modes:**
* `none`: generation from labels only. This is the fair comparison with the other models; the
  original model is unconditional here.
* `vamp`: VampNet's native use. A real *train* call of the same pair is reduced to its lowest
  codebook every 7 frames, and everything else is regenerated.

Each run writes `out/vampnet_samples/<tag>_<mode>/` in the shared layout:
`<Species>/<Species>_<CallType>_<i>.wav`, a `;`-delimited `index.csv` and `avex_eval.json`.

## Notes

* **GPU memory (coarse):** fp32 weights + gradients + AdamW + EMA come to ~7 GB, plus activations
  for 172 frames × batch 16, which fits on 24 GB. Use `train.batch_size` or
  `train.optimizer=adamw8bit` if needed.
* **Overfitting:** with ~2k clips, keep `train.lr` low (5e-6 … 2e-5), watch `val_loss` /
  `val_masked_acc`, and use `best.pt`.
* **Padding:** most of each 3 s window is silence padding. The *active* control channel tells the
  model where the call is. Use `train.loss_on_valid_only=true` to ignore the padding in the loss.

## Reported Run & Ablation Notes

* **Training runs:** Fine-tuned sequentially on an RTX 5090 (32 GB) for 50 epochs each (`lr=1e-5`, `adamw`, `ema_decay=0.999`, `seed=42`): `coarse` (`batch_size=16`, 20.5 min, best ep 50 `val_loss=3.420`) and `c2f` (`batch_size=20`, 16.2 min, best ep 50 `val_loss=3.790`).
* **Prompt-mode & zero-shot ablation:** Preliminary 80-clip checks showed fine-tuning with the learned label control roughly doubled label-only (`none`) species accuracy over the unconditional original model (with a tendency toward `Campbelli`), while `vamp` audio-prompting mainly benefited the original model.
* **Final benchmark:** See [`notebooks/08_eval.ipynb`](../../notebooks/08_eval.ipynb) and [`docs/reproducibility.md`](../../docs/reproducibility.md) for the standardized 200-clip held-out `test` evaluation.
