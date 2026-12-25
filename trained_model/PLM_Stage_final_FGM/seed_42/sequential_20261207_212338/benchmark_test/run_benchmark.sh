#!/usr/bin/env bash
set -uo pipefail
cd /home/mjp/Project/PLM/UnifyImmun || exit 1
run="$PWD/trained_model/PLM_Stage_final_FGM/seed_42/sequential_20261207_212338"
dest="$run/benchmark_test"
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
./run_stage_final_FGM.sh benchmark --config configs/plm_stage_final_FGM.yaml --checkpoint "$run/best.pt" --device cuda --tasks ph pt pht --output-dir "$dest" > "$dest/benchmark.log" 2>&1
printf '%s\n' "$?" > "$dest/exit_code"
