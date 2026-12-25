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
CONFIG=${STAGE_FINAL_FGM_CONFIG:-"$PROJECT_ROOT/configs/plm_stage_final_FGM.yaml"}
ACTION=${1:-audit}
if [[ $# -gt 0 ]]; then shift; fi
RESUME_ACTION=false
case "$ACTION" in
  resume) ACTION=train; RESUME_ACTION=true ;;
  resume-sequential) ACTION=train-sequential; RESUME_ACTION=true ;;
  resume-two-stage) ACTION=train-two-stage; RESUME_ACTION=true ;;
  audit|cache|train|train-sequential|train-two-stage|evaluate|benchmark) ;;
  *) echo "Usage: $0 {audit|cache|train|train-sequential|train-two-stage|resume|resume-sequential|resume-two-stage|evaluate|benchmark} [options]" >&2; exit 2 ;;
esac
if [[ "$RESUME_ACTION" == true ]]; then
  HAS_RESUME=false
  for ARG in "$@"; do
    if [[ "$ARG" == --resume || "$ARG" == --resume=* ]]; then HAS_RESUME=true; fi
  done
  if [[ "$HAS_RESUME" != true ]]; then echo 'resume requires --resume PATH' >&2; exit 2; fi
fi
exec "$PYTHON_BIN" "$PROJECT_ROOT/source/run_plm_stage_final_FGM.py" "$ACTION" --config "$CONFIG" "$@"
