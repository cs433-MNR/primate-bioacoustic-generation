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


## Training

[TODO]
