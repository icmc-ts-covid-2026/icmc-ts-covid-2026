#!/bin/bash
#SBATCH --job-name=covid-hpo
#SBATCH --array=0-6%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=output/hpo/logs/%x_%A_%a.out

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
export HF_HOME="$ROOT/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Load site-specific CUDA modules here if required, for example:
# module load cuda

MODELS=(sird chronos2 cyclenet sparsetsf tirex2 timesfm3 mantis2)
MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
DEVICE="${DEVICE:-cuda}"
TOTAL_TRIALS="${TOTAL_TRIALS:-50}"
MAX_EPOCHS="${MAX_EPOCHS:-50}"
SAMPLER="${SAMPLER:-tpe}"
SEARCH_SEED="${SEARCH_SEED:-2024}"
OUTPUT_ROOT="${OUTPUT:-$ROOT/output/hpo_${SLURM_ARRAY_JOB_ID:-manual}}/$MODEL"
read -r -a SEED_VALUES <<< "${SEEDS:-2024 2025}"

ARGS=(
    --models "$MODEL"
    --device "$DEVICE"
    --output "$OUTPUT_ROOT"
    --total-trials "$TOTAL_TRIALS"
    --max-epochs "$MAX_EPOCHS"
    --seeds "${SEED_VALUES[@]}"
    --sampler "$SAMPLER"
    --search-seed "$SEARCH_SEED"
)
if [[ "${LOCAL_FILES_ONLY:-1}" == "1" ]]; then
    ARGS+=(--local-files-only)
fi

# Pre-provision with 'uv sync --locked' before submitting the array.
uv run --locked python -m scripts.tune_models "${ARGS[@]}" "$@"
