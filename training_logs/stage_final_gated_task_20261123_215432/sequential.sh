#!/usr/bin/env bash
set -uo pipefail
export PYTHON_BIN=/home/mjp/miniconda3/envs/unifyimmun/bin/python
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/mjp/Project/PLM/UnifyImmun/run_stage_final_gated_task.sh train-sequential --config /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_gated_task_20261123_215432/config.yaml --output-dir /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_gated_task/seed_42/sequential_20261123_215432 --device cuda --swanlab-mode online 2>&1 | tee /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_gated_task_20261123_215432/sequential.log
status=${PIPESTATUS[0]}
echo "$status" > /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_gated_task_20261123_215432/sequential.exit_code
exit "$status"
