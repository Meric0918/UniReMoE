#!/usr/bin/env bash
set -uo pipefail
export PYTHON_BIN=/home/mjp/miniconda3/envs/unifyimmun/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
/home/mjp/Project/PLM/UnifyImmun/run_stage_final_new.sh train-sequential --config /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_new_20261119_164227/config.yaml --output-dir /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_new/seed_42/sequential_20261119_164227 --swanlab-mode online 2>&1 | tee /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_new_20261119_164227/sequential.log
status=${PIPESTATUS[0]}
printf '%s\n' "$status" > /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_new_20261119_164227/sequential.exit_code
exit "$status"
