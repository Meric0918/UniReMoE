# stage_final_new_gated_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_new_gated/seed_42/joint_20261123_004754/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.877783 | 0.846905 | 0.601654 | 0.786869 | 0.337204 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.704102 | 0.645354 | 0.144338 | 0.416667 | 0.337204 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.968546 | 0.966161 | 0.830318 | 0.916608 | 0.337204 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.740645 | 0.813071 | 0.503941 | 0.696396 | 0.417272 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.735097 | 0.775595 | 0.393710 | 0.618163 | 0.417272 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.915561 | 0.913460 | 0.667527 | 0.841094 | 0.417272 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.983308 | 0.984528 | 0.846312 | 0.924706 | 0.000000 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.983532 | 0.978060 | 0.857818 | 0.927740 | 0.000000 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999496 | 0.999499 | 0.966664 | 0.983363 | 0.000000 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.841915 | 0.860561 | 0.485316 | 0.664193 | 0.000000 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.11013932675683921 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9546517539400101 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 19669 | 0.4748080736183843 | 0.41894413289252885 |
| hierarchy | positive | 9835 | 0.9401118454499238 | 0.8350494665791665 |
| hierarchy | negative | 9834 | 0.009456985967053081 | 0.0027964862779113133 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.05724812243162817 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9148604618217878 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 14117 | 0.005383580080753701 | 0.001813627721759787 |
| hierarchy | positive | 7059 | 0.004958209378098881 | 0.0012592573513365661 |
| hierarchy | negative | 7058 | 0.005809011051289317 | 0.002368076637149066 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.03171302313491032 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.998181345804105 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 7697 | 0.009094452384045732 | 0.0020092738775753715 |
| hierarchy | positive | 3849 | 0.0158482722785139 | 0.0028229910503829955 |
| hierarchy | negative | 3848 | 0.002338877338877339 | 0.0011953452398060008 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.08841463414634146 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.5424242424242425 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 659 | 0.26858877086494687 | 0.07727435728730632 |
| hierarchy | positive | 330 | 0.5272727272727272 | 0.15097634138483026 |
| hierarchy | negative | 329 | 0.00911854103343465 | 0.003348355001036083 |
