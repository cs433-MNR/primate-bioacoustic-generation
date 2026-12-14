#!/usr/bin/env bash
# Sequential TangoFlux LoRA training script for NVIDIA RTX 5090 (32 GB eGPU).
# All hyperparameters live in:
#   - configs/tangoflux/tangoflux_5090_optA.yaml (Option A: text + duration + fc)
#   - configs/tangoflux/tangoflux_5090_optB.yaml (Option B: hybrid + class residuals)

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

COOLDOWN_SEC=120  # 2-minute rest between runs

if [[ ! -f "data/latents/latents_oobleck.pt" ]]; then
    echo "[ERROR] Missing data/latents/latents_oobleck.pt" >&2
    echo "        Run \`uv run primate-encode --config-name oobleck\` first." >&2
    exit 1
fi

mkdir -p out/tangoflux out/tangoflux_hybrid

print_gpu_status() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name,temperature.gpu,memory.used,memory.total,utilization.gpu --format=csv,noheader
    fi
}

# --- Run 1: Option A ----------------------------------------------------------
START_A=$(date +%s)
echo "========================================================================"
echo "[1/2] TangoFlux LoRA — Option A (configs/tangoflux/tangoflux_5090_optA.yaml)"
echo "      Start : $(date '+%Y-%m-%d %H:%M:%S')"
print_gpu_status
echo "========================================================================"

uv run python -m tangoflux.trainer --config-name tangoflux_5090_optA

END_A=$(date +%s)
echo "========================================================================"
echo "[1/2] Option A finished at $(date '+%Y-%m-%d %H:%M:%S') (elapsed: $(( (END_A - START_A) / 60 ))m $(( (END_A - START_A) % 60 ))s)"
print_gpu_status
echo "========================================================================"

echo "Cooling down for ${COOLDOWN_SEC}s before starting Option B..."
sleep "${COOLDOWN_SEC}"

# --- Run 2: Option B ----------------------------------------------------------
START_B=$(date +%s)
echo "========================================================================"
echo "[2/2] TangoFlux LoRA — Option B (configs/tangoflux/tangoflux_5090_optB.yaml)"
echo "      Start : $(date '+%Y-%m-%d %H:%M:%S')"
print_gpu_status
echo "========================================================================"

uv run python -m tangoflux.trainer --config-name tangoflux_5090_optB

END_B=$(date +%s)
echo "========================================================================"
echo "[2/2] Option B finished at $(date '+%Y-%m-%d %H:%M:%S') (elapsed: $(( (END_B - START_B) / 60 ))m $(( (END_B - START_B) % 60 ))s)"
echo "      Total elapsed: $(( (END_B - START_A) / 60 ))m $(( (END_B - START_A) % 60 ))s"
echo "      Option A best: out/tangoflux/tangoflux_lora.pt"
echo "      Option B best: out/tangoflux_hybrid/tangoflux_hybrid.pt"
print_gpu_status
echo "========================================================================"
