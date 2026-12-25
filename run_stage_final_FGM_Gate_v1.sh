#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [[ -z ${PYTHON_BIN:-} ]]; then
  if [[ -x /home/mjp/miniconda3/envs/unifyimmun/bin/python ]]; then
    PYTHON_BIN=/home/mjp/miniconda3/envs/unifyimmun/bin/python
  else
    PYTHON_BIN=$(command -v python3)
  fi
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
CONFIG=${STAGE_FINAL_FGM_GATE_V1_CONFIG:-"$PROJECT_ROOT/configs/plm_stage_final_FGM_Gate_v1.yaml"}
exec "$PYTHON_BIN" -u "$PROJECT_ROOT/source/run_plm_stage_final_FGM_Gate_v1.py" \
    --config "$CONFIG" "$@"
