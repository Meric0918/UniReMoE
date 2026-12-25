# stage_final_new_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_new/seed_42/sequential_20261119_164227/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.886210 | 0.879354 | 0.609138 | 0.784249 | 0.365683 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.721680 | 0.652680 | 0.216506 | 0.458333 | 0.365683 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.944708 | 0.942879 | 0.760569 | 0.881326 | 0.365683 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.759963 | 0.830388 | 0.562400 | 0.725328 | 0.663669 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.779268 | 0.819986 | 0.475257 | 0.657673 | 0.663669 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.856778 | 0.873636 | 0.615210 | 0.787931 | 0.663669 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.975594 | 0.950734 | 0.883089 | 0.942477 | 0.000231 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.994740 | 0.994556 | 0.937249 | 0.968566 | 0.000231 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999278 | 0.999345 | 0.978259 | 0.989158 | 0.000231 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.940257 | 0.935429 | 0.519456 | 0.676692 | 0.000231 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.08979965422556697 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9712252160650737 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 19669 | 0.0025929127052722557 | 0.0006993134454669371 |
| hierarchy | positive | 9835 | 0.0013218098627351296 | 0.00010547552755870488 |
| hierarchy | negative | 9834 | 0.003864144803742119 | 0.001293211749577926 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.029474280855887772 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9668508287292817 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 14117 | 0.004321031380604945 | 0.0017067928926502432 |
| hierarchy | positive | 7059 | 0.0016999575010624734 | 0.0006311808415796892 |
| hierarchy | negative | 7058 | 0.006942476622272598 | 0.0027825573398742504 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.01715622563036132 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9955832683813978 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 7697 | 0.00285825646355723 | 0.0005045414291834298 |
| hierarchy | positive | 3849 | 0.004936347103143674 | 0.0009932791602730786 |
| hierarchy | negative | 3848 | 0.0007796257796257797 | 1.56766872489031e-05 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.06402439024390244 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.5454545454545454 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 659 | 0.010622154779969651 | 0.0030886231907480853 |
| hierarchy | positive | 330 | 0.0 | 0.0 |
| hierarchy | negative | 329 | 0.02127659574468085 | 0.0061866342939300555 |
