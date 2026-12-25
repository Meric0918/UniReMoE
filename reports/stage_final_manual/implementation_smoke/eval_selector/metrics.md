# stage_final_manual_v1 evaluation

Checkpoint: `reports/stage_final_manual/implementation_smoke/joint/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/val | 32 | 0.683594 | 0.694134 | 0.404520 | 0.736842 | 0.753871 | Mixed / combination split |
| pt/val | 32 | 0.462745 | 0.432699 | 0.168710 | 0.652174 | 0.453175 | Mixed / combination split |
| pht/val | 32 | 0.737255 | 0.802373 | 0.497050 | 0.583333 | 0.552101 | Mixed / combination split |

## pht/val: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 14 | 0.0 |
| 010 | 1 | 0.0 |
| 100 | 0 | N/A |
| 111 | 17 | 0.4117647058823529 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 32 | 0.0 | 0.0 |
| hierarchy | applicable | 32 | 0.0 | 0.0 |
| hierarchy | positive | 17 | 0.0 | 0.0 |
| hierarchy | negative | 15 | 0.0 | 0.0 |
| pt_implication | all | 32 | 0.59375 | 0.01818905174732208 |
| pt_implication | applicable | 31 | 0.6129032258064516 | 0.018775795352074406 |
| pt_implication | positive | 17 | 0.7647058823529411 | 0.02927479358280407 |
| pt_implication | negative | 14 | 0.42857142857142855 | 0.006027011786188397 |
