#!/usr/bin/env bash
set -euo pipefail
cd /home/mjp/Project/PLM/UnifyImmun
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
./run_stage_final_PT_consis_diff_double.sh benchmark --device cuda --checkpoint /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_PT_consis_diff_double/seed_42/two_stage_joint_20261209_144914/phase2/best.pt --output-dir /home/mjp/Project/PLM/UnifyImmun/reports/stage_final_PT_consis_diff_double/two_stage_benchmark_test_20261213/joint 2>&1 | tee /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_PT_consis_diff_double_two_stage_benchmark_test_20261213/joint.log
./run_stage_final_PT_consis_diff_double.sh benchmark --device cuda --checkpoint /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_PT_consis_diff_double/seed_42/two_stage_sequential_20261209_144914/phase2/best.pt --output-dir /home/mjp/Project/PLM/UnifyImmun/reports/stage_final_PT_consis_diff_double/two_stage_benchmark_test_20261213/sequential 2>&1 | tee /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_PT_consis_diff_double_two_stage_benchmark_test_20261213/sequential.log
printf "complete\n" > /home/mjp/Project/PLM/UnifyImmun/training_logs/stage_final_PT_consis_diff_double_two_stage_benchmark_test_20261213/status
