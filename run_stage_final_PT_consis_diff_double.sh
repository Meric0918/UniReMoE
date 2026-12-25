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
CONFIG=${STAGE_FINAL_PT_CONSIS_DIFF_DOUBLE_CONFIG:-"$PROJECT_ROOT/configs/plm_stage_final_PT_consis_diff_double.yaml"}
ACTION=${1:-audit}
if [[ $# -gt 0 ]]; then shift; fi
case "$ACTION" in
  audit|cache|train|train-sequential|train-two-stage|evaluate|benchmark) command=$ACTION ;;
  resume) command=train ;;
  resume-two-stage) command=train-two-stage ;;
  resume-sequential) command=train-sequential ;;
  *) echo "Usage: $0 {audit|cache|train|train-sequential|train-two-stage|resume-two-stage|resume|resume-sequential|evaluate|benchmark} [options]" >&2; exit 2 ;;
esac
if [[ "$ACTION" == resume || "$ACTION" == resume-sequential || "$ACTION" == resume-two-stage ]]; then
  HAS_RESUME=false
  for ARG in "$@"; do
    if [[ "$ARG" == --resume || "$ARG" == --resume=* ]]; then HAS_RESUME=true; fi
  done
  if [[ "$HAS_RESUME" != true ]]; then echo 'resume requires --resume PATH' >&2; exit 2; fi
fi
exec "$PYTHON_BIN" "$PROJECT_ROOT/source/run_plm_stage_final_PT_consis_diff_double.py" "$command" --config "$CONFIG" "$@"
