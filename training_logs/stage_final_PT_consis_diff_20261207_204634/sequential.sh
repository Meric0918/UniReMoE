#!/usr/bin/env bash
set -uo pipefail
cd /home/mjp/Project/PLM/UnifyImmun
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTHON_BIN=/home/mjp/miniconda3/envs/unifyimmun/bin/python
./run_stage_final_PT_consis_diff.sh train-sequential --device cuda --swanlab-mode online --output-dir /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_PT_consis_diff/seed_42/sequential_20261207_204634 2>&1 | tee /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_PT_consis_diff_20261207_204634/sequential.log
status=${PIPESTATUS[0]}
echo "$status" > /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_PT_consis_diff_20261207_204634/sequential.exit_code
exit "$status"
