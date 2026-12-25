#!/usr/bin/env bash
set -uo pipefail
cd /home/mjp/Project/PLM/UnifyImmun
export PYTHON_BIN=/home/mjp/miniconda3/envs/unifyimmun/bin/python
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
bash /home/mjp/Project/PLM/UnifyImmun/run_stage_final_gated.sh train-sequential --config /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_gated_20261117_175043/config.yaml --device cuda:0 --swanlab-mode online --output-dir /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_gated/full/seed_42/sequential_20261117_175043 >> /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_gated_20261117_175043/sequential.log 2>&1
run_status=$?
printf '%s\n' "$run_status" > /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_gated_20261117_175043/sequential.exit_code
exit "$run_status"
