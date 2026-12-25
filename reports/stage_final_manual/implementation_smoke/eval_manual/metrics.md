# stage_final_manual_v1 evaluation

Checkpoint: `reports/stage_final_manual/implementation_smoke/joint/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/val | 32 | 0.683594 | 0.694134 | 0.404520 | 0.736842 | 0.753871 | Mixed / combination split |
| pt/val | 32 | 0.462745 | 0.432699 | 0.168710 | 0.652174 | 0.453175 | Mixed / combination split |
| pht/val | 32 | 0.686275 | 0.772742 | 0.451243 | 0.521739 | 0.552101 | Mixed / combination split |

## pht/val: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 14 | 0.0 |
| 010 | 1 | 0.0 |
| 100 | 0 | N/A |
| 111 | 17 | 0.35294117647058826 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 32 | 0.0 | 0.0 |
| hierarchy | applicable | 32 | 0.0 | 0.0 |
| hierarchy | positive | 17 | 0.0 | 0.0 |
| hierarchy | negative | 15 | 0.0 | 0.0 |
| pt_implication | all | 32 | 0.53125 | 0.013370914198458199 |
| pt_implication | applicable | 31 | 0.5483870967741935 | 0.01380223401131169 |
| pt_implication | positive | 17 | 0.7058823529411765 | 0.0224921068724464 |
| pt_implication | negative | 14 | 0.35714285714285715 | 0.0032502455370766767 |
