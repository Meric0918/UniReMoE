#!/usr/bin/env bash
set -uo pipefail
export PYTHON_BIN=/home/mjp/miniconda3/envs/unifyimmun/bin/python
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
./run_stage_final_FGM_Gate_v1.sh train --tasks ph pt --run-dir /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_FGM_Gate_v1/seed_42/train_20261215_231553 --device cuda:0 --swanlab-mode online 2>&1 | tee -a /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_FGM_Gate_v1/launch_logs/stage_final_FGM_Gate_v1_s42_20261215_231553.log
result=$?
printf "%s
" "$result" > /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_FGM_Gate_v1/launch_logs/stage_final_FGM_Gate_v1_s42_20261215_231553.exit
exit "$result"
