#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-covid-parana:dev}"
DEVICE="${DEVICE:-cuda}"
TOTAL_TRIALS="${TOTAL_TRIALS:-50}"
MAX_EPOCHS="${MAX_EPOCHS:-50}"
SAMPLER="${SAMPLER:-tpe}"
SEARCH_SEED="${SEARCH_SEED:-2024}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-0}"
BUILD="${BUILD:-0}"

if [[ "$BUILD" == "1" ]]; then
    docker build -f "$ROOT/.devcontainer/Dockerfile" -t "$IMAGE" "$ROOT"
fi

GPU_ARGS=()
if [[ "$DEVICE" == cuda* ]]; then
    GPU_ARGS=(--gpus all)
fi

read -r -a SEED_VALUES <<< "${SEEDS:-2024 2025}"
ARGS=(
    --device "$DEVICE"
    --output /workspace/output/hpo
    --total-trials "$TOTAL_TRIALS"
    --max-epochs "$MAX_EPOCHS"
    --seeds "${SEED_VALUES[@]}"
    --sampler "$SAMPLER"
    --search-seed "$SEARCH_SEED"
)
if [[ -n "${MODELS:-}" ]]; then
    read -r -a MODEL_VALUES <<< "$MODELS"
    ARGS+=(--models "${MODEL_VALUES[@]}")
fi
if [[ "$LOCAL_FILES_ONLY" == "1" ]]; then
    ARGS+=(--local-files-only)
fi

docker run --rm --init "${GPU_ARGS[@]}" \
    -v "$ROOT:/workspace" \
    -w /workspace \
    -e HF_HOME=/workspace/.cache/huggingface \
    -e HF_HUB_CACHE=/workspace/.cache/huggingface/hub \
    -e HF_XET_CACHE=/workspace/.cache/huggingface/xet \
    -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    "$IMAGE" python -m scripts.tune_models "${ARGS[@]}" "$@"
