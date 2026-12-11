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

## Training

Configured via [`configs/tangoflux/tangoflux.yaml`](../../configs/tangoflux/tangoflux.yaml) (defaults tuned for Apple Silicon MPS, with inline CUDA overrides).

```bash
# 1. Run offline smoke tests
uv run pytest tests/test_tangoflux_smoke.py

# 2. Live verification (strict weight load, Flan-T5 cache, RoPE 216 vs 645 check, 1-epoch smoke)
#    -> Open and run notebooks/tangoflux_verification.ipynb

# 3. Train on Apple Silicon MPS (default)
uv run python src/tangoflux/trainer.py

# 4. Train on NVIDIA CUDA (24 GB example; see configs/tangoflux/tangoflux.yaml for 40 GB+)
uv run python src/tangoflux/trainer.py \
    train.batch_size=8 train.grad_accum_steps=4 train.mixed_precision=bf16 train.num_workers=2

# 5. Option B: hybrid text + zero-initialized (species, calltype) residual embeddings
uv run python src/tangoflux/trainer.py model.use_class_residuals=true

# 6. Synthesize (zero-shot or fine-tuned)
uv run python src/tangoflux/generation.py generation.zero_shot=true generation.species=Diana generation.calltype=Alarm
uv run python src/tangoflux/generation.py generation.species=Diana generation.calltype=Alarm
```
