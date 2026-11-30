#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SIF="${SIF:-$HOME/containers/covid-parana.sif}"
INSTANCE_NAME="${INSTANCE_NAME:-covid-parana-jupyter}"

if [[ ! -f "$SIF" ]]; then
    echo "Missing $SIF. Build it with BUILD=1 scripts/run_optuna_apptainer.sh --help." >&2
    exit 1
fi
export APPTAINER_ENV_JUPYTER_TOKEN="${JUPYTER_TOKEN:-covid-parana}"
CONTAINER_ARGS=(--bind "$ROOT:/workspace")
if [[ "${ENABLE_NV:-1}" == "1" ]]; then
    CONTAINER_ARGS=(--nv "${CONTAINER_ARGS[@]}")
fi
apptainer instance start "${CONTAINER_ARGS[@]}" "$SIF" "$INSTANCE_NAME"
apptainer instance list
