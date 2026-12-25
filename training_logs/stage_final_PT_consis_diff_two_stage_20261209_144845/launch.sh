#!/usr/bin/env bash
set -uo pipefail
mode=$1
out_dir=$2
log_file=$3
exit_file=$4
cd /home/mjp/Project/PLM/UnifyImmun
export PYTHON_BIN=/home/mjp/miniconda3/envs/unifyimmun/bin/python
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0
./run_stage_final_PT_consis_diff.sh train-two-stage \
  --config configs/plm_stage_final_PT_consis_diff.yaml \
  --second-stage-mode "$mode" \
  --device cuda \
  --swanlab-mode online \
  --output-dir "$out_dir" 2>&1 | tee "$log_file"
status=${PIPESTATUS[0]}
printf '%s\n' "$status" > "$exit_file"
exit "$status"
