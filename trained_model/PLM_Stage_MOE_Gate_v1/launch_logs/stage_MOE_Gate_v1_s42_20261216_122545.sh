#!/usr/bin/env bash
set -uo pipefail
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=4
./run_stage_MOE_Gate_v1.sh train --run-dir /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_MOE_Gate_v1/seed_42/train_20261216_122545 --tasks ph pt pht --device cuda:0 --swanlab-mode online --benchmark-after 2>&1 | tee -a /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_MOE_Gate_v1/launch_logs/stage_MOE_Gate_v1_s42_20261216_122545.log
result=$?
printf "%s\n" "$result" > /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_MOE_Gate_v1/launch_logs/stage_MOE_Gate_v1_s42_20261216_122545.exit
exit "$result"
