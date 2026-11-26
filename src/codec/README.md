# Neural Audio Codecs (`src/codec/`)

Frozen pretrained neural audio codecs wrapped behind a single continuous-latent interface for [`dataset.encode`](../dataset/encode.py), [`dit`](../dit), and round-trip benchmarking.

All codecs bypass discrete quantization (or extract the VAE posterior mean) and expose continuous latent sequences of shape `(B, T_lat, D_lat)` with standardized [`AudioInput` / `AudioTuple`](../utils/types.py) input / output.

```text
src/codec/
├── __init__.py     # Unified registry
├── base.py         # AudioCodec dataclass + encode_audio, decode_latent, roundtrip_audio
├── encodec.py      # Meta EnCodec (24 kHz mono) wrapper
├── dac.py          # Descript Audio Codec (DAC) wrapper
├── oobleck.py      # Stability AI Autoencoder Oobleck (Stable Audio Open VAE) wrapper
├── codec_eval.py   # Round-trip SI-SDR + AVEX classification benchmark CLI
└── README.md
```

## Supported Codecs

| Name | Model | Sample Rate | Channels | `D_lat` | Stride | Frame Rate | Latent Space | Notes | Link |
|---|---|---:|---:|---:|---:|---:|---|---| --- |
| `encodec` | Meta EnCodec 24 kHz | 24,000 Hz | 1 (mono) | 128 | 320 | 75.0 Hz | Pre-quantizer encoder output | Installed in base dependencies (`bandwidth=6.0` default) | https://github.com/facebookresearch/encodec|
| `dac` | Descript Audio Codec | 24,000 Hz* | 1 (mono) | 1024 | 320* | 75.0 Hz* | Pre-quantizer encoder output | Requires `uv sync --extra dac`; supports `model_type="16khz"`, `"24khz"` (default), `"44khz"` | https://github.com/descriptinc/descript-audio-codec|
| `oobleck` | Stable Audio Open VAE | 44,100 Hz | 2 (stereo) | 64 | 2048 | 21.5 Hz | VAE posterior mean (`latent_dist.mean`) | Gated Hugging Face repo (`stabilityai/stable-audio-open-1.0`); accept terms and run `uv run hf auth login` | https://huggingface.co/stabilityai/stable-audio-open-1.0|

\* For DAC `model_type="44khz"`, sample rate is 44,100 Hz and stride is 512 (~86.1 Hz).*

To use oobleck, it is required to accept terms on its [repo](https://huggingface.co/stabilityai/stable-audio-open-1.0) and run `uv run hf auth login` to authenticate on Huggin Face. 

## Unified Interface

All high-level helpers live in [`base.py`](./base.py) and follow:
- **Input (`AudioInput`):** either a file path (`str | Path`) or an `AudioTuple` `(waveform, sr)`. Resampling and channel matching to the codec's native format happen automatically.
- **Output (`AudioTuple`):** `decode_latent` and `roundtrip_audio` always return `(waveform, sr)` so results can be passed directly to `viewer.play_audio`, `utils.save_audio`, or `eval.classify_avex`.

## Encoding / Decoding

```python
from codec import load_codec, encode_audio, decode_latent, roundtrip_audio

codec = load_codec("encodec", device="auto")  # "dac", "oobleck"

# 1. Encode to continuous latents (1, T_lat, D_lat)
z = encode_audio(codec, "data/example.wav")

# 2. Decode to AudioTuple (wav (1, 1, T_wav), sr)
wav, sr = decode_latent(codec, z, mono=True)

# 3. Full round-trip at original length & sample rate to AudioTuple (reconstructed (1, T), sr)
recon_clip = roundtrip_audio(codec, "data/example.wav")
```

Equivalent method shortcuts are available on the encode object itself: `codec.encode(audio)`, `codec.decode(z)`, and `codec.roundtrip(audio)`.

## Benchmarking (`codec_eval.py`)

`codec_eval.py` evaluates round-trip fidelity (`audio -> encode -> decode`) on a class-balanced subset of clips from `<clips_dir>/index.csv` using two complementary criteria:
- **Waveform fidelity:** Mean Scale-Invariant SDR (**SI-SDR**, in dB).
- **Bioacoustic classification:** Paired AVEX classification via [`eval.classification.evaluate_paired_classification`](../eval/classification.py) — reporting `raw_acc`, `recon_acc`, `acc_drop`, prediction `agreement`, `mean_prob_drop`, and `macro_f1`.

```bash
uv run python src/codec/codec_eval.py \
    --codecs encodec dac oobleck \
    --clips_dir data/clips_folder \
    --split val \
    --task both \
    --max_per_class 20 \
    --save_dir out/codec_eval
```

- `--task species` / `--task calltype`: single-task evaluation (balanced per class).
- `--task both` (or `task=("species", "calltype")` in Python): evaluates both heads in a single AVEX encoder pass and reports singular `species`, singular `calltype`, and joint `(species, call_type)` metrics separately.
- `--max_per_class 0`: evaluate every clip in the split; `--save_dir` exports up to `--max_save_per_class` (default `3`) reconstructed clips per class/pair for listening.

## Adding a New Codec

1. Create `src/codec/<name>.py` subclassing `AudioCodec` and implement `_encode_prepared(x)` (`(B, C, T) -> (B, D_lat, T_lat)`) and `_decode_prepared(z_ct)` (`(B, D_lat, T_lat) -> (B, C, T_wav)`), plus a `load_<name>(device="auto", ...)` loader in frozen `.eval()` mode.
2. Register `"<name>": load_<name>` in `CODEC_REGISTRY` in [`__init__.py`](./__init__.py).
