# stage_final_FGM_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_FGM_Hybrid_v1/smoke_20261216_151619/train/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/val | 128 | 0.587623 | 0.537821 | 0.226045 | 0.615385 | 0.469642 | Mixed / combination split |
| pt/val | 128 | 0.753554 | 0.808739 | 0.435338 | 0.531915 | 0.557845 | Mixed / combination split |
| pht/val | 128 | 0.870361 | 0.886168 | 0.694061 | 0.787234 | 0.268941 | Mixed / combination split |

## pht/val: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 71 | 0.028169014084507043 |
| 010 | 2 | 0.0 |
| 100 | 0 | N/A |
| 111 | 55 | 0.6727272727272727 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 128 | 0.0 | 0.0 |
| hierarchy | applicable | 128 | 0.0 | 0.0 |
| hierarchy | positive | 55 | 0.0 | 0.0 |
| hierarchy | negative | 73 | 0.0 | 0.0 |
| pt_implication | all | 128 | 0.0 | 0.0 |
| pt_implication | applicable | 126 | 0.0 | 0.0 |
| pt_implication | positive | 55 | 0.0 | 0.0 |
| pt_implication | negative | 71 | 0.0 | 0.0 |
