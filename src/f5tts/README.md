# F5-TTS Fine-Tuning

Full fine-tuning of [F5-TTS](https://github.com/SWivid/F5-TTS) **v1 Base** on the Taï primate calls,
with a direct comparison between the **original** (speech-only) model and the **fine-tuned** one.

F5-TTS was chosen as the *speech* representative among the pretrained backbones:
* **Same family as `src/dit/`:** a flow-matching diffusion transformer, so it shows what large-scale
  speech pretraining adds to the architecture we build from scratch.
* **Right size:** ~336M parameters, so a full fine-tune fits on one 24 GB GPU.
* **Native infilling:** it can generate from the label alone or continue a real call.

## Architecture Overview

1. **Mel front-end:** 24 kHz audio → 100-band log-mel spectrogram (hop 256, ~93.75 frames/s).
   No VAE or codec: F5 generates the mel directly.
2. **Text encoder:** a character embedding followed by ConvNeXt blocks. Here the "text" is the
   human-annotated label, e.g. `"atys alarm"` (`text.template`).
3. **DiT backbone:** 22 layers, dim 1024, 16 heads. It receives the noisy mel, the masked "audio context"
   mel and the text features, and predicts the flow-matching velocity.
4. **Vocos vocoder** (`charactr/vocos-mel-24khz`, frozen): mel → waveform.

**Training objective (F5's own `CFM.forward`):** 70–100 % of each clip's mel is masked and
predicted from the rest plus the label text. The audio context is dropped with p = 0.3, so the
model also learns to generate from the label alone, and text + audio are dropped with p = 0.2
for classifier-free guidance. All DiT weights are trained (fp32 master weights, bf16 autocast)
with an EMA copy. The EMA weights are used for validation, previews and `best.pt`.

## Data

The clips come from `data.clips_dir` (`data/clips_mixit` by default), selected and split with
`dataset.encode._collect_valid_clips`, the same function that builds the latent caches. So
F5-TTS trains and validates on exactly the same `train` / `val` clips as the DiT and TangoFlux.
Sampling is tempered class-balanced (`alpha=0.5`, like `make_balanced_loader`).

## Setup

```bash
uv sync --extra f5tts --extra eval
```

The first run downloads the F5-TTS checkpoint (~1.3 GB, `SWivid/F5-TTS`) and the Vocos vocoder
from Hugging Face. To use local copies, set `model.pretrained=/path/model_1250000.safetensors` and
`model.vocoder=/path/to/vocos_folder`.

## Usage

```bash
# 1. Original model (speech-only F5-TTS), in both prompt modes
uv run python src/f5tts/generate.py generation.ckpt=null generation.tag=original generation.prompt_mode=none
uv run python src/f5tts/generate.py generation.ckpt=null generation.tag=original generation.prompt_mode=clip

# 2. Smoke test: a few steps; checks memory and that files get written
uv run python src/f5tts/train.py train.max_steps=20 train.out_dir=out/f5tts_smoke

# 3. Full fine-tune (watch val_loss in out/f5tts_full/metrics.jsonl and listen to previews/)
uv run python src/f5tts/train.py

# 4. Fine-tuned model, same two prompt modes
uv run python src/f5tts/generate.py generation.prompt_mode=none
uv run python src/f5tts/generate.py generation.prompt_mode=clip
```

**Prompt modes:**
* `none`: the label text only. This is the fair comparison with the DiT / TangoFlux.
* `clip`: F5's native "voice-cloning" use. A real *train* call of the same pair is given as audio
  context, F5 continues it, and only the new part is saved.

Each run writes `out/f5tts_samples/<tag>_<mode>/` with the shared layout:
`<Species>/<Species>_<CallType>_<i>.wav`, a `;`-delimited `index.csv`
(`path;species;calltype;model;seed;duration;prompt_mode;prompt_clip`) and `avex_eval.json`.
Durations are drawn from real train calls of the same pair.

## Notes

* **GPU memory:** fp32 weights + gradients + AdamW + EMA come to ~7 GB, plus activations, so
  batch 32 of ≤1 s clips fits on 24 GB. Use `train.batch_size`, `train.grad_checkpointing=true` or
  `train.optimizer=adamw8bit` if needed.
* **Overfitting:** with ~2k clips, keep `train.lr` low (5e-6 … 2e-5) and use `best.pt` (lowest
  val loss) rather than `last.pt`.
* **Text length:** F5 truncates the text to the number of mel frames, so keep `text.template` short.

## Reported Run & Ablation Notes

* **Training run:** 50 epochs (`lr=1e-5`, `batch_size=16`, `optimizer=adamw8bit`, `ema_decay=0`, `grad_checkpointing=true`, `seed=42`) on an RTX 4060 Laptop (8 GB) in 1 h 12 min; best checkpoint selected at epoch 36 (`val_loss=0.742`).
* **Prompt-mode & zero-shot ablation:** Preliminary 80-clip checks showed fine-tuning improved species control over the speech-only original model, while adding a real-call audio prompt (`clip` mode) did not beat label-only (`none`) mode and produced occasional near-silent outputs.
* **Final benchmark:** See [`notebooks/08_eval.ipynb`](../../notebooks/08_eval.ipynb) and [`docs/reproducibility.md`](../../docs/reproducibility.md) for the standardized 200-clip held-out `test` evaluation.
