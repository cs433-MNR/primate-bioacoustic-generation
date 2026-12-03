#!/usr/bin/env bash
# Sequential training launcher for SmallAudioDiT on Oobleck and EnCodec latents.
#
# Runs Oobleck first (`configs/dit/dit.yaml` -> `out/dit_oobleck/`), then EnCodec
# (`configs/dit/dit_encodec.yaml` -> `out/dit_encodec/`) back-to-back so you don't
# have to manually launch the second training run.
#
# Usage:
#   bash src/dit/train_all.sh
#   OOBLECK_BATCH_SIZE=32 ENCODEC_BATCH_SIZE=24 COOLDOWN_SEC=120 bash src/dit/train_all.sh
#   bash src/dit/train_all.sh wandb.enabled=false train.epochs=200

set -euo pipefail
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

# --- Configurable hyperparameters (override via env vars or trailing Hydra args) ---
# Oobleck latents: T=216 frames (10s @ 21.53 Hz), d_lat=64  -> batch_size=32 (~59 steps/epoch)
# EnCodec latents: T=225 frames (3s  @ 75.00 Hz), d_lat=128 -> batch_size=32 (~59 steps/epoch, matched EMA half-life)
#   (attention cost is only ~1.08x Oobleck; lower ENCODEC_BATCH_SIZE to 16 or 24 if VRAM-constrained)
OOBLECK_BATCH_SIZE="${OOBLECK_BATCH_SIZE:-32}"
ENCODEC_BATCH_SIZE="${ENCODEC_BATCH_SIZE:-32}"

OOBLECK_EPOCHS="${OOBLECK_EPOCHS:-400}"
ENCODEC_EPOCHS="${ENCODEC_EPOCHS:-400}"

OOBLECK_OUT_DIR="${OOBLECK_OUT_DIR:-out/dit_oobleck}"
ENCODEC_OUT_DIR="${ENCODEC_OUT_DIR:-out/dit_encodec}"

DEVICE="${DEVICE:-auto}"
COOLDOWN_SEC="${COOLDOWN_SEC:-60}"   # pause (seconds) between runs to let GPU/CPU cool down (0 to disable)
EXTRA_ARGS=("$@")

# --- Resolve Python runner ---
if [[ -n "${PYTHON_CMD:-}" ]]; then
    read -r -a PY_RUNNER <<< "${PYTHON_CMD}"
elif [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
    PY_RUNNER=("${PROJECT_ROOT}/.venv/bin/python")
elif command -v uv >/dev/null 2>&1; then
    PY_RUNNER=(uv run python)
else
    PY_RUNNER=(python3)
fi

# --- Preflight checks ---
OOBLECK_CACHE="data/latents/latents_oobleck.pt"
ENCODEC_CACHE="data/latents/latents_encodec.pt"

for cache_file in "${OOBLECK_CACHE}" "${ENCODEC_CACHE}"; do
    if [[ ! -f "${cache_file}" ]]; then
        echo "[ERROR] Missing latent cache: ${cache_file}" >&2
        echo "        Run src/dataset/encode.py first before launching training." >&2
        exit 1
    fi
done

mkdir -p "${OOBLECK_OUT_DIR}" "${ENCODEC_OUT_DIR}"

run_training() {
    local label="$1"
    local config_name="$2"
    local codec="$3"
    local out_dir="$4"
    local batch_size="$5"
    local epochs="$6"

    local log_file="${out_dir}/train.log"
    local start_ts
    start_ts="$(date +%s)"

    echo ""
    echo "========================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting ${label} training"
    echo "  Config     : configs/dit/${config_name}.yaml"
    echo "  Output dir : ${out_dir}"
    echo "  Batch size : ${batch_size} | Epochs: ${epochs} | Device: ${DEVICE}"
    echo "  Log file   : ${log_file}"
    echo "========================================================================"

    "${PY_RUNNER[@]}" -u src/dit/trainer.py \
        --config-name "${config_name}" \
        "device=${DEVICE}" \
        "train.batch_size=${batch_size}" \
        "train.epochs=${epochs}" \
        "train.ckpt=${out_dir}/dit_${codec}.pt" \
        "train.ckpt_dir=${out_dir}/checkpoints" \
        "wandb.preview_dir=${out_dir}/previews/\${wandb.run_name}" \
        "generation.out_dir=${out_dir}/audio_out" \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
        2>&1 | tee "${log_file}"

    local end_ts elapsed
    end_ts="$(date +%s)"
    elapsed=$((end_ts - start_ts))
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Finished ${label} in $((elapsed / 60))m $((elapsed % 60))s -> ${out_dir}/dit_${codec}.pt"
}

TOTAL_START="$(date +%s)"

run_training "Oobleck DiT" "dit"         "oobleck" "${OOBLECK_OUT_DIR}" "${OOBLECK_BATCH_SIZE}" "${OOBLECK_EPOCHS}"

if (( COOLDOWN_SEC > 0 )); then
    echo ""
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Cooling down for ${COOLDOWN_SEC}s before starting EnCodec DiT..."
    sleep "${COOLDOWN_SEC}"
fi

run_training "EnCodec DiT" "dit_encodec" "encodec" "${ENCODEC_OUT_DIR}" "${ENCODEC_BATCH_SIZE}" "${ENCODEC_EPOCHS}"

TOTAL_END="$(date +%s)"
TOTAL_ELAPSED=$((TOTAL_END - TOTAL_START))

echo ""
echo "========================================================================"
echo "All sequential DiT trainings completed in $((TOTAL_ELAPSED / 60))m $((TOTAL_ELAPSED % 60))s"
echo "  Oobleck checkpoints : ${OOBLECK_OUT_DIR}/"
echo "  EnCodec checkpoints : ${ENCODEC_OUT_DIR}/"
echo "========================================================================"
