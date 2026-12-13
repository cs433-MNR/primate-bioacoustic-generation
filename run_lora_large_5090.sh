#!/usr/bin/env bash
# Sequential TangoFlux training script for NVIDIA RTX 5090 (32 GB eGPU).
# All hyperparameters live in:
#   - configs/tangoflux/tangoflux_5090_lora_large.yaml    (-> tangoflux_lora_large.yaml, v3: Expanded-Capacity LoRA, r=64, 36.25M / 6.55%)
#   - configs/tangoflux/tangoflux_5090_full_finetune.yaml (-> tangoflux_full_finetune.yaml, v4: Audio-Stream Full Fine-Tuning, 403.9M / 77.9%)

set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"  # less fragmentation, smaller VRAM footprint

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_ROOT}"

# ==============================================================================
# Weights & Biases (W&B) & Hugging Face Setup
# ==============================================================================
# 1. Paste your W&B API key from https://wandb.ai/authorize (or leave empty if
#    you already ran `uv run wandb login` on this machine).
export WANDB_API_KEY="${WANDB_API_KEY:-}"

# 2. Optional: set your W&B username/team via env var (leave empty for default).
# export WANDB_ENTITY="your-username-or-team"

# 3. Optional: Hugging Face token for gated Oobleck VAE (if not already logged in).
# export HF_TOKEN="hf_your_token_here"
# ==============================================================================

# COOLDOWN_SEC=120  # 2-minute rest between runs

if [[ ! -f "data/latents/latents_oobleck.pt" ]]; then
    echo "[ERROR] Missing data/latents/latents_oobleck.pt" >&2
    echo "        Run \`uv run primate-encode --config-name oobleck\` first." >&2
    exit 1
fi

mkdir -p out/tangoflux_hybrid_large out/tangoflux_hybrid_fullft

print_gpu_status() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name,temperature.gpu,memory.used,memory.total,utilization.gpu --format=csv,noheader
    fi
}

# --- Run 1: Expanded-Capacity LoRA (v3) ---------------------------------------
START_1=$(date +%s)
echo "========================================================================"
echo "[1/2] TangoFlux Expanded LoRA (configs/tangoflux/tangoflux_5090_lora_large.yaml)"
echo "      Start : $(date '+%Y-%m-%d %H:%M:%S')"
print_gpu_status
echo "========================================================================"

uv run python -m tangoflux.trainer --config-name tangoflux_5090_lora_large

END_1=$(date +%s)
echo "========================================================================"
echo "[1/2] Expanded LoRA finished at $(date '+%Y-%m-%d %H:%M:%S') (elapsed: $(( (END_1 - START_1) / 60 ))m $(( (END_1 - START_1) % 60 ))s)"
print_gpu_status
echo "========================================================================"

# echo "Cooling down for ${COOLDOWN_SEC}s before starting Full Fine-Tuning..."
# sleep "${COOLDOWN_SEC}"

# --- Run 2: Audio-Stream Full Fine-Tuning (v4) --------------------------------
START_2=$(date +%s)
echo "========================================================================"
echo "[2/2] TangoFlux Full Fine-Tuning (configs/tangoflux/tangoflux_5090_full_finetune.yaml)"
echo "      Start : $(date '+%Y-%m-%d %H:%M:%S')"
print_gpu_status
echo "========================================================================"

uv run python -m tangoflux.trainer --config-name tangoflux_5090_full_finetune

END_2=$(date +%s)
echo "========================================================================"
echo "[2/2] Full Fine-Tuning finished at $(date '+%Y-%m-%d %H:%M:%S') (elapsed: $(( (END_2 - START_2) / 60 ))m $(( (END_2 - START_2) % 60 ))s)"
echo "      Total elapsed: $(( (END_2 - START_1) / 60 ))m $(( (END_2 - START_1) % 60 ))s"
echo "      Expanded LoRA best: out/tangoflux_hybrid_large/tangoflux_hybrid_large.pt"
echo "      Full-FT best      : out/tangoflux_hybrid_fullft/tangoflux_hybrid_fullft.pt"
print_gpu_status
echo "========================================================================"
