#!/usr/bin/env bash
set -uo pipefail
cd /home/mjp/Project/PLM/UnifyImmun
export PYTHON_BIN=/home/mjp/miniconda3/envs/unifyimmun/bin/python
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0
/home/mjp/Project/PLM/UnifyImmun/run_stage_final.sh train-two-stage --config /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_two_stage_20261201_211901/config.yaml --second-stage-mode sequential --output-dir /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final/seed_42/two_stage_sequential_20261201_211901 --device cuda --swanlab-mode online 2>&1 | tee /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_two_stage_20261201_211901/sequential.log
status=${PIPESTATUS[0]}
printf '%s\n' "$status" > /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_two_stage_20261201_211901/sequential.exit_code
exit "$status"
