#!/usr/bin/env bash
set -uo pipefail
cd /home/mjp/Project/PLM/UnifyImmun
RUN_DIR="trained_model/PLM_Stage_final_FGM_Hybrid_v1/seed_42/hybrid_8_1_20261216_152532"
./run_stage_final_FGM_Hybrid_v1.sh train --config configs/plm_stage_final_FGM_Hybrid_v1.yaml --seed 42 --device cuda --swanlab-mode online --output-dir "trained_model/PLM_Stage_final_FGM_Hybrid_v1/seed_42/hybrid_8_1_20261216_152532" 2>&1 | tee "training_logs/stage_final_FGM_Hybrid_v1_20261216_152532.log"
run_status=${PIPESTATUS[0]}
printf "%s\n" "$run_status" > "$RUN_DIR/exit_code"
exit "$run_status"
