#!/usr/bin/env bash
set -uo pipefail
cd /home/mjp/Project/PLM/UnifyImmun
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
./run_stage_final_PT_consis_diff_double.sh train-sequential --device cuda --swanlab-mode online --output-dir /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_PT_consis_diff_double/seed_42/sequential_20261207_210741 2>&1 | tee /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_PT_consis_diff_double_20261207_210741/sequential.log
status=${PIPESTATUS[0]}
printf "%s\n" "$status" > /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_PT_consis_diff_double_20261207_210741/sequential.exit_code
exit "$status"
