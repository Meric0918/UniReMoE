#!/usr/bin/env bash
set -uo pipefail
cd /home/mjp/Project/PLM/UnifyImmun || exit 1
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHON_BIN=/home/mjp/miniconda3/envs/unifyimmun/bin/python
./run_stage_final_PT_consis_diff_double.sh train-two-stage --config /home/mjp/Project/PLM/UnifyImmun/configs/plm_stage_final_PT_consis_diff_double.yaml --second-stage-mode sequential --device cuda --swanlab-mode online --output-dir /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_PT_consis_diff_double/seed_42/two_stage_sequential_FGM_20261213_024609 2>&1 | tee /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_PT_consis_diff_double_FGM_two_stage_20261213_024609/sequential.log
status=${PIPESTATUS[0]}
printf "%s\n" "$status" > /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_PT_consis_diff_double_FGM_two_stage_20261213_024609/sequential.exit_code
exit "$status"
