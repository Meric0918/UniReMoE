# stage_final_FGM_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_FGM/seed_2026/joint_20261215_180426/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.887854 | 0.860412 | 0.637581 | 0.809688 | 0.236516 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.604980 | 0.593300 | 0.208514 | 0.480000 | 0.236516 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.965528 | 0.962026 | 0.813610 | 0.909169 | 0.236516 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.769326 | 0.828592 | 0.532788 | 0.709529 | 0.585575 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.757976 | 0.784217 | 0.354544 | 0.510225 | 0.585575 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.913079 | 0.910709 | 0.661197 | 0.825426 | 0.585575 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.973367 | 0.935784 | 0.860958 | 0.931675 | 0.000002 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.993044 | 0.993380 | 0.931680 | 0.966041 | 0.000002 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999121 | 0.999204 | 0.966434 | 0.983286 | 0.000002 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.769904 | 0.827177 | 0.443361 | 0.657092 | 0.000002 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.09620665107291773 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9559735638027453 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.4652770716827656 | 0.2530090741213612 |
| hierarchy | applicable | 19669 | 0.465300727032386 | 0.25302193746337764 |
| hierarchy | positive | 9835 | 0.9284189120488053 | 0.5053284934148397 |
| hierarchy | negative | 9834 | 0.0021354484441732766 | 0.0006897249575177782 |
| pt_implication | all | 19670 | 0.0128622267412303 | 0.006995078557821728 |
| pt_implication | applicable | 19669 | 0.012862880675174132 | 0.0069954341975877465 |
| pt_implication | positive | 9835 | 0.0012201321809862736 | 0.0004566417990539301 |
| pt_implication | negative | 9834 | 0.024506813097417125 | 0.013534891512981302 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.04151905909026499 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.973225669358266 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.0025499362515937103 | 0.0009013765209173309 |
| hierarchy | applicable | 14117 | 0.0025501168803570163 | 0.000901440371347374 |
| hierarchy | positive | 7059 | 0.003399915002124947 | 0.0010075090153274483 |
| hierarchy | negative | 7058 | 0.001700198356474922 | 0.000795356699222787 |
| pt_implication | all | 14118 | 0.07338149879586343 | 0.02778744939081336 |
| pt_implication | applicable | 14117 | 0.07338669689027413 | 0.027789417758695402 |
| pt_implication | positive | 7059 | 0.14010483071256552 | 0.05244617207431688 |
| pt_implication | negative | 7058 | 0.006659110229526778 | 0.003129169995310381 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.02703405250844814 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.993504806443232 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.006105481943361912 | 0.0022407143190454706 |
| hierarchy | applicable | 7697 | 0.006106275172144991 | 0.002241005434326625 |
| hierarchy | positive | 3849 | 0.011951156144453105 | 0.004335662440988929 |
| hierarchy | negative | 3848 | 0.0002598752598752599 | 0.00014580407813036516 |
| pt_implication | all | 7698 | 0.06897895557287607 | 0.02636802128925524 |
| pt_implication | applicable | 7697 | 0.06898791737040405 | 0.026371447042313475 |
| pt_implication | positive | 3849 | 0.1361392569498571 | 0.051892905319111636 |
| pt_implication | negative | 3848 | 0.0018191268191268192 | 0.0008433563699132595 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.13109756097560976 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.5545454545454546 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.27575757575757576 | 0.06582688160579339 |
| hierarchy | applicable | 659 | 0.27617602427921095 | 0.06592677065223616 |
| hierarchy | positive | 330 | 0.5363636363636364 | 0.13056073074088 |
| hierarchy | negative | 329 | 0.015197568389057751 | 0.0010963547578517426 |
| pt_implication | all | 660 | 0.00909090909090909 | 0.004395214836254264 |
| pt_implication | applicable | 332 | 0.009036144578313253 | 0.004119755785508328 |
| pt_implication | positive | 330 | 0.006060606060606061 | 0.0032737067070874298 |
| pt_implication | negative | 2 | 0.5 | 0.14371785372495652 |
