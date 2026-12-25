# stage_final_v1 evaluation

Checkpoint: `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final/seed_42/two_stage_joint_20261201_211901/phase2/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.887257 | 0.880554 | 0.606960 | 0.788444 | 0.069542 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.677734 | 0.661406 | 0.170996 | 0.470588 | 0.069542 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.963406 | 0.959742 | 0.812557 | 0.908654 | 0.069542 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.720461 | 0.807291 | 0.523261 | 0.697777 | 0.655777 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.718926 | 0.789267 | 0.457391 | 0.635097 | 0.655777 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.864906 | 0.872371 | 0.583777 | 0.762556 | 0.655777 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.437582 | 0.457152 | -0.030684 | 0.100550 | 0.000002 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.981438 | 0.983227 | 0.844669 | 0.916524 | 0.000002 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999557 | 0.999559 | 0.980778 | 0.990400 | 0.000002 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.934059 | 0.929223 | 0.527504 | 0.679245 | 0.000002 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.07179904403539103 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.05673614641586172 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.0022369089984748346 | 0.0008097131339403429 |
| hierarchy | applicable | 19669 | 0.0022370227261172405 | 0.0008097543009103942 |
| hierarchy | positive | 9835 | 0.0003050330452465684 | 0.00017458138850114644 |
| hierarchy | negative | 9834 | 0.0041692088671954446 | 0.001444991802796194 |
| pt_implication | all | 19670 | 0.00971021860701576 | 0.004798520940496861 |
| pt_implication | applicable | 19669 | 0.009710712288372565 | 0.0047987649041422165 |
| pt_implication | positive | 9835 | 0.003863751906456533 | 0.0007635814881489163 |
| pt_implication | negative | 9834 | 0.015558267236119585 | 0.008834358649952061 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.03230834632280006 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.8733531661708457 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.0029749256268593286 | 0.0011009219273561415 |
| hierarchy | applicable | 14117 | 0.0029751363604165193 | 0.0011009999129003333 |
| hierarchy | positive | 7059 | 0.003116588751947868 | 0.001419527144974982 |
| hierarchy | negative | 7058 | 0.0028336639274582033 | 0.0007824275508693143 |
| pt_implication | all | 14118 | 0.04341974783963734 | 0.019957829505925204 |
| pt_implication | applicable | 14117 | 0.043422823546079195 | 0.019959243250311825 |
| pt_implication | positive | 7059 | 0.07706474004816546 | 0.034179418155499866 |
| pt_implication | negative | 7058 | 0.009776140549730802 | 0.0057370535852903585 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.010657655315830517 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9916861522473369 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.002468173551571837 | 0.0007630002311267305 |
| hierarchy | applicable | 7697 | 0.002468494218526699 | 0.0007630993606877448 |
| hierarchy | positive | 3849 | 0.004156923876331515 | 0.0009804099454914933 |
| hierarchy | negative | 3848 | 0.0007796257796257797 | 0.0005457323022392964 |
| pt_implication | all | 7698 | 0.05845674201091192 | 0.025192610761287065 |
| pt_implication | applicable | 7697 | 0.0584643367545797 | 0.0251958838041299 |
| pt_implication | positive | 3849 | 0.11535463756819954 | 0.04949692753105307 |
| pt_implication | negative | 3848 | 0.0015592515592515593 | 0.0008885248371529667 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.057926829268292686 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.5454545454545454 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.006060606060606061 | 0.0030325544284741305 |
| hierarchy | applicable | 659 | 0.006069802731411229 | 0.003037156180262407 |
| hierarchy | positive | 330 | 0.0 | 0.0 |
| hierarchy | negative | 329 | 0.0121580547112462 | 0.006083543838276371 |
| pt_implication | all | 660 | 0.0030303030303030303 | 0.0021926664628765797 |
| pt_implication | applicable | 332 | 0.0030120481927710845 | 0.0020947624581405914 |
| pt_implication | positive | 330 | 0.0 | 0.0 |
| pt_implication | negative | 2 | 0.5 | 0.3477305680513382 |
