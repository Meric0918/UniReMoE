#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [[ -z ${PYTHON_BIN:-} ]]; then
  PYTHON_BIN=/home/mjp/miniconda3/envs/unifyimmun/bin/python
  if [[ ! -x "$PYTHON_BIN" ]]; then PYTHON_BIN=$(command -v python3); fi
fi
exec "$PYTHON_BIN" "$PROJECT_ROOT/source/run_plm_stage_final_FGM_Hybrid_v1.py" "$@"
