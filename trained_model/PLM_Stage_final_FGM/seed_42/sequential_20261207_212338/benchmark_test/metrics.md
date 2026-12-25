# stage_final_FGM_v1 evaluation

Checkpoint: `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_FGM/seed_42/sequential_20261207_212338/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.872145 | 0.845088 | 0.576363 | 0.769832 | 0.165593 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.708008 | 0.668694 | 0.226779 | 0.434783 | 0.165593 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.949900 | 0.946029 | 0.772246 | 0.887555 | 0.165593 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.678905 | 0.771713 | 0.438545 | 0.625229 | 0.598782 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.738457 | 0.786010 | 0.400539 | 0.617203 | 0.598782 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.788191 | 0.816635 | 0.505535 | 0.695220 | 0.598782 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.979528 | 0.986042 | 0.881306 | 0.941377 | 0.000080 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.987057 | 0.988942 | 0.879957 | 0.938466 | 0.000080 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.998951 | 0.999071 | 0.973267 | 0.986670 | 0.000080 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.964931 | 0.965359 | 0.808126 | 0.895666 | 0.000080 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.07596867690430184 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9567869852567361 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.0033045246568378242 | 0.0012950616940269836 |
| hierarchy | applicable | 19669 | 0.003304692663582287 | 0.0012951275368097395 |
| hierarchy | positive | 9835 | 0.000813421453990849 | 0.0004900209984969846 |
| hierarchy | negative | 9834 | 0.005796217205613179 | 0.0021003159448131923 |
| pt_implication | all | 19670 | 0.013319776309100152 | 0.007324696987874711 |
| pt_implication | applicable | 19669 | 0.013320453505516295 | 0.007325069385911616 |
| pt_implication | positive | 9835 | 0.0011184544992374173 | 0.00013134942284440045 |
| pt_implication | negative | 9834 | 0.02552369330892821 | 0.01451952086412659 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.040952245996882526 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9203853237002408 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.0024791046890494405 | 0.0007930442669816767 |
| hierarchy | applicable | 14117 | 0.002479280300347099 | 0.0007931004435253461 |
| hierarchy | positive | 7059 | 0.003116588751947868 | 0.0007626186646251949 |
| hierarchy | negative | 7058 | 0.0018418815528478323 | 0.0008235865411813647 |
| pt_implication | all | 14118 | 0.04129480096330925 | 0.018377400211027434 |
| pt_implication | applicable | 14117 | 0.04129772614578168 | 0.018378702003207858 |
| pt_implication | positive | 7059 | 0.075364782547103 | 0.03359642471212717 |
| pt_implication | negative | 7058 | 0.007225843015018419 | 0.003158823198693705 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.01689628281778009 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9903871135359834 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.002468173551571837 | 0.000973014368405696 |
| hierarchy | applicable | 7697 | 0.002468494218526699 | 0.0009731407831605883 |
| hierarchy | positive | 3849 | 0.003117692907248636 | 0.0007022257407444365 |
| hierarchy | negative | 3848 | 0.0018191268191268192 | 0.001244126229693792 |
| pt_implication | all | 7698 | 0.05962587685113016 | 0.019551150274128248 |
| pt_implication | applicable | 7697 | 0.0596336234896713 | 0.01955369037420284 |
| pt_implication | positive | 3849 | 0.11613406079501169 | 0.037557709367687195 |
| pt_implication | negative | 3848 | 0.0031185031185031187 | 0.0015449925816038012 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.039634146341463415 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.8454545454545455 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.016666666666666666 | 0.0037807471119572934 |
| hierarchy | applicable | 659 | 0.01669195751138088 | 0.0037864842092440267 |
| hierarchy | positive | 330 | 0.024242424242424242 | 0.003015305616638877 |
| hierarchy | negative | 329 | 0.00911854103343465 | 0.004560006809729437 |
| pt_implication | all | 660 | 0.007575757575757576 | 0.000723241138775572 |
| pt_implication | applicable | 332 | 0.006024096385542169 | 0.0009831474488040052 |
| pt_implication | positive | 330 | 0.006060606060606061 | 0.000989105918190696 |
| pt_implication | negative | 2 | 0.0 | 0.0 |
