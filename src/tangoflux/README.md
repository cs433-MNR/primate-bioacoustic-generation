# TangoFlux Fine-Tuning

This module provides a set of tools for fine-tuning [Declare Labs' TangoFlux](https://huggingface.co/declare-lab/TangoFlux) on taiprimates. 

TangoFlux is an open-source 44.1 kHz text-to-audio gen model capable of up to 30 seconds of general audio with native duration control. It is chosen because:
* Right size for a small dataset at around 515M parameters, making LoRA fine-tuning faster, lighter on VRAM, and less prone to overfitting on 2k training clips.
* *Pretrained broadly on environmental and sound-effect audio, giving a closer starting point for wildlife vocalizations.
- Uses the same flow-matching formulation as `src/dit/`, allowing swift training ODE sampling.
- Uses Stability AI's `AutoencoderOobleck`, directly reusing the precomputed Oobleck cache.

## Architecture Overview

TangoFlux operates in continuous latent space with three main components:

1. **Audio VAE (`AutoencoderOobleck`)**: Frozen 44.1 kHz stereo waveform VAE compressing audio into 64-channel continuous latents (`stride = 2048`, ~21.53 frames/s).
2. **Conditioning (`Flan-T5-large` + Duration Embedder)**:
   - A frozen `Flan-T5-large` encoder converts the text prompt into token embeddings (`encoder_hidden_states`).
   - A `duration_embedder` encodes the target duration in seconds into a token concatenated onto `encoder_hidden_states`.
   - Valid text tokens are mean-pooled and projected via a linear layer (`fc`) into `pooled_projections` for global AdaLN modulation.
3. **Transformer Backbone (`FluxTransformer2DModel`)**: A ~515M-parameter Flux MMDiT trained with Rectified Flow Matching to predict the latent velocity field from noise to clean Oobleck latents.


## Module Layout

```text
src/tangoflux/
├── backbone.py    # Vendored TangoFlux backbone + strict safetensors loader (no upstream pin conflicts)
├── prompts.py     # Canonical primate prompts + cached frozen Flan-T5-large embeddings
├── model.py       # PEFT LoRA wrapper (Option A text + Option B zero-init class residuals) & TrainableEMA
├── flow.py        # Rectified flow loss (t=0 data -> t=1 noise) & Euler/Midpoint ODE sampler (+ SDEdit)
├── trainer.py     # Hydra training loop with grad accumulation, mixed precision, W&B previews & resume
└── generation.py  # Zero-shot & LoRA synthesis, CLI, and AVEX/GMM evaluation helpers
```

## Trained Model Generations & Evolution

We iterated through four TangoFlux fine-tuning configurations on the TaiPrimates dataset (~2k MixIT-separated training clips, 44.1 kHz Oobleck latents padded to `T = 645` frames). Hybrid conditioning (`use_class_residuals=true`, `use_class_tokens=true`) is the default in [`tangoflux_base.yaml`](../../configs/tangoflux/tangoflux_base.yaml) and all primary presets; the text-only variant lives in [`tangoflux_lora_text_only.yaml`](../../configs/tangoflux/tangoflux_lora_text_only.yaml).

| Generation | Config | Adaptation Scope & Rank | Trainable Params (% of Total) | Conditioning & Loss Setup | Key Outcome / Design Rationale |
|---|---|---|---|---|---|
| **v1 (Old Baseline)** | Legacy baseline config (Dec 8) | 8 LoRA modules (`to_*` + `add_*` text projections), `r=16, alpha=16` | ~4.39–4.66M (0.84–0.89%) | Global length-weighted MSE, `pad_loss_weight=0.0`, `sampler_alpha=0.5`, `use_class_tokens=false` | **Conditioning collapse**: LoRA on `add_*` suppressed text conditioning (`cond_sep=0.053–0.062`, ~0.91 cross-class waveform correlation; outputs collapsed toward Diana Alarm). |
| **v2 (Stabilized Audio-Only LoRA)** | [`tangoflux_lora.yaml`](../../configs/tangoflux/tangoflux_lora.yaml), [`tangoflux_lora_text_only.yaml`](../../configs/tangoflux/tangoflux_lora_text_only.yaml) (Dec 11) | 4 audio-attention LoRA modules (`to_q/k/v`, `to_out.0`), `r=16, alpha=16` (text stream frozen) | 4.13M (0.79%) in `tangoflux_lora.yaml` (2.56M LoRA + 1.58M `fc`/class) | Per-clip normalized MSE + `pad_loss_weight=0.15`, `sampler_alpha=0.75`, hybrid class residuals + tokens (`use_class_tokens=true`), `class_adapter_lr_mult=5.0`, live `cond_sep`/`cfg_rel` tracking | **Stable & non-overfitting** (`val_loss: 1.453 -> 1.0885`, `cfg_rel` +27%), but 0.79% attention-only capacity left FFN/MLP timbre synthesis and AdaLN modulation frozen (`sep_ratio=0.24`, test `joint_acc=0.188`). |
| **v3 (Expanded-Capacity LoRA)** | [`tangoflux_lora_large.yaml`](../../configs/tangoflux/tangoflux_lora_large.yaml) | 10 audio-stream LoRA targets (**Attention + FFN/MLP + AdaLN**; 151 modules), `r=64, alpha=64` (text stream frozen) | **36.25M (6.55%)** (34.67M LoRA + 1.58M `fc`/class) | All v2 stability fixes + hybrid class conditioning, `lr=5e-5`, `class_adapter_lr_mult=6.0` (3e-4 effective LR on class adapter) | **9x higher audio capacity** unlocking FFN timbre synthesis (`ff.net.*`, `proj_mlp`, `proj_out`) and per-block AdaLN conditioning (`norm1.linear`, `norm.linear`) while staying regularized (~290 MB ckpt). |
| **v4 (Audio-Stream Full Fine-Tuning)** | [`tangoflux_full_finetune.yaml`](../../configs/tangoflux/tangoflux_full_finetune.yaml) | Full FT (`full_finetune=true`, `lora_r=0`) of all audio-stream weights in `FluxTransformer2DModel`; text stream (`114.4M`) kept frozen (`freeze_text_stream=true`) | **403.88M (77.89%)** (402.31M audio transformer + 1.58M `fc`/class) | All v2 stability fixes + hybrid class conditioning, `epochs=50`, `lr=1e-5`, `class_adapter_lr_mult=25.0` (2.5e-4), `weight_decay=0.05`, `batch_size=4 x grad_accum=8`, `ema_offload_cpu=true`, `ckpt_dtype=bf16` | **Maximum acoustic expressivity** upper-bound experiment against v3; CPU-offloaded EMA keeps VRAM within 24 GB (~12–14 GB), `bf16` checkpoints (~1.6 GB each) with optimizer saved only in `*_last.pt`. Monitor `val_loss` and copy-rate closely for memorization. |

### Key Design Choices (v3 Expanded LoRA vs. v4 Audio-Stream Full FT)
- **Audio FFN/MLP (`ff.net.0.proj`, `ff.net.2`, `proj_mlp`, `proj_out`) & AdaLN (`norm1.linear`, `norm.linear`)**: In Flux MMDiT, attention routes temporal context while FFN layers synthesize local spectral/timbral features and AdaLN injects global conditioning into every block. Expanding LoRA to these layers (v3) or unfreezing the entire audio stream (v4) directly removes the v2 capacity bottleneck.
- **Frozen Text Stream (`freeze_text_stream=true`)**: Keeping `add_q/k/v_proj`, `to_add_out`, `norm_added_*`, `ff_context`, `norm1_context`, and `context_embedder` (114.4M params) frozen in both v3 and v4 prevents the v1 conditioning-collapse failure mode and cuts full-FT VRAM and checkpoint footprint by ~22%.
- **Default Hybrid Conditioning**: [`tangoflux_base.yaml`](../../configs/tangoflux/tangoflux_base.yaml), [`tangoflux_lora.yaml`](../../configs/tangoflux/tangoflux_lora.yaml), [`tangoflux_lora_large.yaml`](../../configs/tangoflux/tangoflux_lora_large.yaml), and [`tangoflux_full_finetune.yaml`](../../configs/tangoflux/tangoflux_full_finetune.yaml) all enable zero-initialized `(species, calltype)` residuals and tokens (`use_class_residuals=true`, `use_class_tokens=true`) on top of Flan-T5 prompts for explicit class separation and decomposed CFG. Use [`tangoflux_lora_text_only.yaml`](../../configs/tangoflux/tangoflux_lora_text_only.yaml) to ablate text-only conditioning.
- **24 GB VRAM & Disk Safeguards for Full FT (v4)**: `ema_offload_cpu=true` stores fp32 EMA shadow tensors and temporary swap backups in host RAM (0 extra GPU VRAM), `ckpt_dtype=bf16` halves checkpoint size to ~1.6 GB, and `save_optimizer_in_best=false` writes the large AdamW state only to `*_last.pt` while keeping best and periodic snapshots lightweight.

## Training

Configured via [`configs/tangoflux/tangoflux_base.yaml`](../../configs/tangoflux/tangoflux_base.yaml) with ready-to-run CUDA presets: [`tangoflux_lora.yaml`](../../configs/tangoflux/tangoflux_lora.yaml), [`tangoflux_lora_text_only.yaml`](../../configs/tangoflux/tangoflux_lora_text_only.yaml), [`tangoflux_lora_large.yaml`](../../configs/tangoflux/tangoflux_lora_large.yaml), and [`tangoflux_full_finetune.yaml`](../../configs/tangoflux/tangoflux_full_finetune.yaml).

```bash
# 1. Run offline smoke tests
uv run pytest tests/test_tangoflux_smoke.py

# 2. Live verification & diagnostics
#    -> Open and run notebooks/05_tangoflux.ipynb

# 3. Local / auto-device training (uses configs/tangoflux/tangoflux_base.yaml)
uv run python src/tangoflux/trainer.py

# 4. Train on CUDA — v2 Standard LoRA (hybrid default) or text-only ablation
uv run python src/tangoflux/trainer.py --config-name tangoflux_lora
uv run python src/tangoflux/trainer.py --config-name tangoflux_lora_text_only

# 5. Train on CUDA — v3 Expanded-Capacity LoRA (r=64, 36.25M / 6.55%)
uv run python src/tangoflux/trainer.py --config-name tangoflux_lora_large

# 6. Train on CUDA — v4 Audio-Stream Full Fine-Tuning (403.9M / 77.9%)
uv run python src/tangoflux/trainer.py --config-name tangoflux_full_finetune

# 7. Run v3 (Expanded LoRA) followed by v4 (Full FT) sequentially with 2-min GPU cooldown
bash run.sh

# 8. Synthesize (zero-shot, v3 Expanded LoRA, or v4 Full FT)
uv run python src/tangoflux/generation.py generation.zero_shot=true generation.species=Diana generation.calltype=Alarm
uv run python src/tangoflux/generation.py --config-name tangoflux_lora_large generation.species=Diana generation.calltype=Alarm
uv run python src/tangoflux/generation.py --config-name tangoflux_full_finetune generation.species=Diana generation.calltype=Alarm
```
