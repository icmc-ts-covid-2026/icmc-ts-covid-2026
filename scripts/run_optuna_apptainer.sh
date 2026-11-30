#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SIF="${SIF:-$HOME/containers/covid-parana.sif}"
DEVICE="${DEVICE:-cuda}"
TOTAL_TRIALS="${TOTAL_TRIALS:-50}"
MAX_EPOCHS="${MAX_EPOCHS:-50}"
SAMPLER="${SAMPLER:-tpe}"
SEARCH_SEED="${SEARCH_SEED:-2024}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-0}"
BUILD="${BUILD:-0}"

if [[ "$BUILD" == "1" ]]; then
    mkdir -p "$(dirname "$SIF")"
    cd "$ROOT"
    apptainer build --fakeroot "$SIF" "$ROOT/.devcontainer/apptainer.def"
fi

CONTAINER_ARGS=(--bind "$ROOT:/workspace" --pwd /workspace)
if [[ "$DEVICE" == cuda* ]]; then
    CONTAINER_ARGS=(--nv "${CONTAINER_ARGS[@]}")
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

apptainer exec "${CONTAINER_ARGS[@]}" "$SIF" \
    python -m scripts.tune_models "${ARGS[@]}" "$@"
