#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
PYTHON_BIN=${PYTHON_BIN:-/home/mjp/miniconda3/envs/unifyimmun/bin/python}
if [[ ! -x "$PYTHON_BIN" ]]; then PYTHON_BIN=$(command -v python3); fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
exec "$PYTHON_BIN" -u "$ROOT/source/run_plm_stage_MOE_Gate_v1.py" "$@"
