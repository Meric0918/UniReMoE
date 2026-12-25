#!/usr/bin/env bash
set -uo pipefail
cd /home/mjp/Project/PLM/UnifyImmun
export PYTHON_BIN=/home/mjp/miniconda3/envs/unifyimmun/bin/python
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
/home/mjp/Project/PLM/UnifyImmun/run_stage_standard_moe.sh train-sequential --config /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_standard_moe_20261110_220010/config.yaml --output-dir /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_standard_moe/seed_42/sequential_20261110_220010 --device cuda --seed 42 --swanlab-mode online 2>&1 | tee /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_standard_moe_20261110_220010/sequential.log
training_status=${PIPESTATUS[0]}
printf "%s\n" "$training_status" > /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_standard_moe_20261110_220010/sequential.exit_code
exit "$training_status"
