# stage_final_FGM_v1 evaluation

Checkpoint: `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_FGM_Hybrid_v1/seed_42/hybrid_8_1_20261216_152532/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.884184 | 0.877915 | 0.610392 | 0.793098 | 0.338952 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.597168 | 0.598648 | 0.102598 | 0.431373 | 0.338952 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.966398 | 0.963846 | 0.820030 | 0.911952 | 0.338952 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.718226 | 0.806021 | 0.491151 | 0.704145 | 0.445771 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.748377 | 0.794949 | 0.456098 | 0.680078 | 0.445771 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.911748 | 0.909559 | 0.664615 | 0.837309 | 0.445771 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.995890 | 0.996257 | 0.892450 | 0.946745 | 0.000026 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.989670 | 0.989211 | 0.874028 | 0.934480 | 0.000026 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999560 | 0.999563 | 0.980288 | 0.990168 | 0.000026 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.901726 | 0.900384 | 0.516887 | 0.674200 | 0.000026 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.10302044137089393 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9914590747330961 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.0038129130655821047 | 0.0009664751524713473 |
| hierarchy | applicable | 19669 | 0.0038131069195180235 | 0.0009665242894458997 |
| hierarchy | positive | 9835 | 0.0013218098627351296 | 0.0002627208591088459 |
| hierarchy | negative | 9834 | 0.006304657311368721 | 0.0016703992881610648 |
| pt_implication | all | 19670 | 0.01891204880528724 | 0.009011423121349423 |
| pt_implication | applicable | 19669 | 0.018913010320809394 | 0.00901188127494754 |
| pt_implication | positive | 9835 | 0.005897305541433655 | 0.000982452271687057 |
| pt_implication | negative | 9834 | 0.031930038641448034 | 0.01704212677495436 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.03542581833640357 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9082022949426264 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.006091514378807197 | 0.0014000610636426066 |
| hierarchy | applicable | 14117 | 0.006091945880852872 | 0.0014001602391801602 |
| hierarchy | positive | 7059 | 0.009066440005666525 | 0.0016530050339214437 |
| hierarchy | negative | 7058 | 0.0031170303202040237 | 0.0011472796205801749 |
| pt_implication | all | 14118 | 0.07529395098455872 | 0.0370123694973716 |
| pt_implication | applicable | 14117 | 0.0752992845505419 | 0.037014991327044854 |
| pt_implication | positive | 7059 | 0.14010483071256552 | 0.06880701950895014 |
| pt_implication | negative | 7058 | 0.010484556531595354 | 0.005218458748967528 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.013776969066805303 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9942842296700442 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.006755001299038711 | 0.001637147274727296 |
| hierarchy | applicable | 7697 | 0.006755878913862544 | 0.0016373599741263773 |
| hierarchy | positive | 3849 | 0.012730579371265264 | 0.0028126048984208796 |
| hierarchy | negative | 3848 | 0.0007796257796257797 | 0.0004618096327517576 |
| pt_implication | all | 7698 | 0.09327097947518836 | 0.029657074895720916 |
| pt_implication | applicable | 7697 | 0.09328309731064051 | 0.029660927965085047 |
| pt_implication | positive | 3849 | 0.18446349701221096 | 0.05860891495404028 |
| pt_implication | negative | 3848 | 0.002079002079002079 | 0.000705418110488219 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.06707317073170732 |
| 100 | 1 | 0.0 |
| 111 | 330 | 0.5424242424242425 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.08636363636363636 | 0.0088245732746454 |
| hierarchy | applicable | 659 | 0.08649468892261002 | 0.008837964129386896 |
| hierarchy | positive | 330 | 0.15151515151515152 | 0.0002936749747305201 |
| hierarchy | negative | 329 | 0.02127659574468085 | 0.017408223767796004 |
| pt_implication | all | 660 | 0.013636363636363636 | 0.0028880894455042745 |
| pt_implication | applicable | 332 | 0.012048192771084338 | 0.002720698229519717 |
| pt_implication | positive | 330 | 0.012121212121212121 | 0.0027371873096986247 |
| pt_implication | negative | 2 | 0.0 | 0.0 |
