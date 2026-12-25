# stage_final_PT_consis_diff_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_PT_consis_diff/seed_42/two_stage_joint_20261209_144845/phase2/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.863294 | 0.847454 | 0.576448 | 0.773887 | 0.092688 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.625488 | 0.663658 | 0.239395 | 0.509804 | 0.092688 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.964209 | 0.959879 | 0.813355 | 0.909085 | 0.092688 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.713957 | 0.799712 | 0.520840 | 0.680749 | 0.685949 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.749858 | 0.800825 | 0.440128 | 0.617552 | 0.685949 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.863050 | 0.870204 | 0.582464 | 0.760606 | 0.685949 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.241466 | 0.379578 | -0.012069 | 0.086989 | 0.000004 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.992858 | 0.992524 | 0.899587 | 0.948970 | 0.000004 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999390 | 0.999403 | 0.972752 | 0.986305 | 0.000004 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.834513 | 0.855076 | 0.530558 | 0.676806 | 0.000004 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.05318824366927692 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.047890188103711234 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.002999491611591256 | 0.00043343807340010253 |
| hierarchy | applicable | 19669 | 0.002999644110020845 | 0.0004334601100096607 |
| hierarchy | positive | 9835 | 0.004372140315200813 | 0.00023156044867418113 |
| hierarchy | negative | 9834 | 0.0016270083384177345 | 0.0006353803021221725 |
| pt_implication | all | 19670 | 0.010726995424504322 | 0.005079377961626654 |
| pt_implication | applicable | 19669 | 0.010727540800244038 | 0.005079636204443351 |
| pt_implication | positive | 9835 | 0.005795627859684799 | 0.0009351006760718486 |
| pt_implication | negative | 9834 | 0.015659955257270694 | 0.009224593182431311 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.037126257616550945 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9365349199603343 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.003329083439580677 | 0.0011638725453919168 |
| hierarchy | applicable | 14117 | 0.0033293192604661047 | 0.0011639549901425997 |
| hierarchy | positive | 7059 | 0.004391556877744723 | 0.0015946451338154615 |
| hierarchy | negative | 7058 | 0.002266931141966563 | 0.0007332038249135375 |
| pt_implication | all | 14118 | 0.0800396656750248 | 0.03412799308489808 |
| pt_implication | applicable | 14117 | 0.08004533541120634 | 0.03413041059521081 |
| pt_implication | positive | 7059 | 0.15002124946876327 | 0.06247243510685023 |
| pt_implication | negative | 7058 | 0.010059506942476622 | 0.005784370494947042 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.009357941252924357 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9823330735255911 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.0036373083917900753 | 0.000979125179787495 |
| hierarchy | applicable | 7697 | 0.003637780953618293 | 0.000979252388463575 |
| hierarchy | positive | 3849 | 0.006495193556767992 | 0.0017034766594122138 |
| hierarchy | negative | 3848 | 0.0007796257796257797 | 0.0002548399095443152 |
| pt_implication | all | 7698 | 0.06975837879968823 | 0.02698195582679771 |
| pt_implication | applicable | 7697 | 0.06976744186046512 | 0.026985461342690496 |
| pt_implication | positive | 3849 | 0.13821771888802287 | 0.0532900887682673 |
| pt_implication | negative | 3848 | 0.0012993762993762994 | 0.0006739979952255752 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.054878048780487805 |
| 100 | 1 | 0.0 |
| 111 | 330 | 0.5393939393939394 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.06666666666666667 | 0.0044433022707446755 |
| hierarchy | applicable | 659 | 0.06676783004552352 | 0.004450044762809539 |
| hierarchy | positive | 330 | 0.1303030303030303 | 0.008243444941260602 |
| hierarchy | negative | 329 | 0.00303951367781155 | 0.0006451144926306597 |
| pt_implication | all | 660 | 0.006060606060606061 | 0.0027533620598754194 |
| pt_implication | applicable | 332 | 0.006024096385542169 | 0.002043528082859085 |
| pt_implication | positive | 330 | 0.006060606060606061 | 0.0020559131015430794 |
| pt_implication | negative | 2 | 0.0 | 0.0 |

## Consistency weights

Margin: 0.05

| Constraint | Learned weight | After warmup/ramp |
|---|---:|---:|
| hierarchy | 0.05000437 | 0.03000262 |
| pt_implication | 0.02999563 | 0.01799738 |
