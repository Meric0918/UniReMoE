# Stage Final PT Consis Diff Double Benchmark Test Results

Evaluation date: 2026-12-09. Each best checkpoint was evaluated independently on all 10 PH, PT, and PHT benchmark test CSVs. Metrics are reported per test split. Thresholds come from each checkpoint validation data and were not retuned on test data.

The benchmark CSVs in the configured training snapshot were verified by SHA-256 against the corresponding 10 test files under dataset/{PH,PT,PHT}/benchmarks.

## Checkpoints

| Training mode | Best epoch | Checkpoint | Learned PH weight / margin | Learned PT weight / margin |
|---|---:|---|---:|---:|
| Joint | 6 | /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_PT_consis_diff_double/seed_42/joint_20261207_210741/best.pt | 0.062506 / 0.030007 | 0.037494 / 0.070010 |
| Sequential | 42 | /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_PT_consis_diff_double/seed_42/sequential_20261207_210741/best.pt | 0.062568 / 0.030073 | 0.037432 / 0.070116 |

## Test metrics by benchmark

| Task | Test split | N | Joint AUROC | Joint AUPR | Joint MCC | Joint F1 | Sequential AUROC | Sequential AUPR | Sequential MCC | Sequential F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PH | test_unseen_hla | 47,748 | 0.885604 | 0.877602 | 0.617818 | 0.798905 | 0.867307 | 0.856046 | 0.559186 | 0.751611 |
| PH | test_unseen_pair | 64 | 0.698730 | 0.639034 | 0.102598 | 0.431373 | 0.703125 | 0.673005 | 0.258199 | 0.468085 |
| PH | test_unseen_peptide | 62,764 | 0.966864 | 0.964007 | 0.817931 | 0.911086 | 0.944374 | 0.942251 | 0.761952 | 0.882486 |
| PT | test_unseen_pair | 10,274 | 0.744433 | 0.815253 | 0.518890 | 0.706924 | 0.758232 | 0.811353 | 0.498089 | 0.673552 |
| PT | test_unseen_peptide | 144,800 | 0.740065 | 0.777090 | 0.362800 | 0.558790 | 0.725809 | 0.788453 | 0.449082 | 0.642992 |
| PT | test_unseen_tcr | 142,960 | 0.913979 | 0.911135 | 0.672218 | 0.837545 | 0.820889 | 0.838512 | 0.529103 | 0.712335 |
| PHT | test_unseen_hla | 19,670 | 0.975032 | 0.983387 | 0.882488 | 0.941462 | 0.994881 | 0.995410 | 0.894178 | 0.947655 |
| PHT | test_unseen_peptide | 14,118 | 0.981760 | 0.982113 | 0.817647 | 0.898658 | 0.994750 | 0.994685 | 0.926774 | 0.963481 |
| PHT | test_unseen_tcr | 7,698 | 0.999203 | 0.999222 | 0.970384 | 0.985206 | 0.999330 | 0.999452 | 0.974506 | 0.987277 |
| PHT | test_unseen_triple | 660 | 0.741345 | 0.804939 | 0.436450 | 0.642202 | 0.804844 | 0.847079 | 0.456405 | 0.658182 |

## Per-task macro averages

Each test split is equally weighted within its task. Macro averages are descriptive and differ from pooled metrics.

| Task | Splits | Samples | Joint AUROC | Joint AUPR | Joint MCC | Joint F1 | Sequential AUROC | Sequential AUPR | Sequential MCC | Sequential F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PH | 3 | 110,576 | 0.850400 | 0.826881 | 0.512782 | 0.713788 | 0.838269 | 0.823767 | 0.526446 | 0.700727 |
| PT | 3 | 298,034 | 0.799492 | 0.834493 | 0.517969 | 0.701086 | 0.768310 | 0.812773 | 0.492092 | 0.676293 |
| PHT | 4 | 42,146 | 0.924335 | 0.942415 | 0.776742 | 0.866882 | 0.948451 | 0.959156 | 0.812966 | 0.889149 |

## Detailed reports

- Joint per-split metrics: joint/metrics.md
- Sequential per-split metrics: sequential/metrics.md
