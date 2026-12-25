# stage_MOE_consis_PT_v2 evaluation

Checkpoint: `trained_model/PLM_Stage_MOE_consis_PT/v2/seed_42/sequential_20261119_154006/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.828008 | 0.784002 | 0.523021 | 0.740023 | 0.1943678 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.585449 | 0.510064 | 0.033278 | 0.415094 | 0.1943678 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.947298 | 0.941907 | 0.764563 | 0.884875 | 0.1943678 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.638461 | 0.704409 | 0.256912 | 0.445325 | 0.4392662 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.676332 | 0.707090 | 0.243559 | 0.450122 | 0.4392662 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.823350 | 0.845136 | 0.551231 | 0.744702 | 0.4392662 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.936513 | 0.853751 | 0.841420 | 0.922295 | 0.00012339458 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.983263 | 0.984773 | 0.859913 | 0.926285 | 0.00012339458 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999698 | 0.999693 | 0.980630 | 0.990331 | 0.00012339458 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.884412 | 0.892304 | 0.475246 | 0.664220 | 0.00012339458 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.11054612020746465 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9503812913065582 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.044280630401626844 | 0.001903620314771099 |
| hierarchy | applicable | 19669 | 0.044282881692002646 | 0.0019037170975416907 |
| hierarchy | positive | 9835 | 0.08551093035078801 | 0.0024029276273665116 |
| hierarchy | negative | 9834 | 0.003050640634533252 | 0.001404455803985899 |
| pt_implication | all | 19670 | 0.019064565327910524 | 0.006191442030386286 |
| pt_implication | applicable | 19669 | 0.019065534597590115 | 0.00619175681212559 |
| pt_implication | positive | 9835 | 0.0007117437722419929 | 0.0003133000664500095 |
| pt_implication | negative | 9834 | 0.03742119178360789 | 0.01207081132643506 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.035709224883094796 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.8936109930585069 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.0016291259385182036 | 0.00044591987511426233 |
| hierarchy | applicable | 14117 | 0.0016292413402280938 | 0.0004459514625531739 |
| hierarchy | positive | 7059 | 0.001558294375973934 | 0.00044754526296474556 |
| hierarchy | negative | 7058 | 0.001700198356474922 | 0.00044435743632686525 |
| pt_implication | all | 14118 | 0.05694857628559286 | 0.015425521035421259 |
| pt_implication | applicable | 14117 | 0.056952610327973364 | 0.015426613726576279 |
| pt_implication | positive | 7059 | 0.10695565944184729 | 0.02899803401709855 |
| pt_implication | negative | 7058 | 0.006942476622272598 | 0.001853270593847995 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.01715622563036132 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9979215380618343 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.0028578851649779164 | 0.0005972759164221324 |
| hierarchy | applicable | 7697 | 0.00285825646355723 | 0.0005973535149561615 |
| hierarchy | positive | 3849 | 0.004936347103143674 | 0.0009544741984182875 |
| hierarchy | negative | 3848 | 0.0007796257796257797 | 0.00024014002466361326 |
| pt_implication | all | 7698 | 0.08729540140296181 | 0.017881617187157705 |
| pt_implication | applicable | 7697 | 0.08730674288683903 | 0.017883940380244254 |
| pt_implication | positive | 3849 | 0.17147310989867498 | 0.03492823378336017 |
| pt_implication | negative | 3848 | 0.0031185031185031187 | 0.0008352175869508463 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.10365853658536585 |
| 100 | 1 | 0.0 |
| 111 | 330 | 0.5484848484848485 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.0893939393939394 | 0.07748657421283006 |
| hierarchy | applicable | 659 | 0.08952959028831563 | 0.07760415626778125 |
| hierarchy | positive | 330 | 0.15454545454545454 | 0.14051020302097178 |
| hierarchy | negative | 329 | 0.0243161094224924 | 0.014506905725067284 |
| pt_implication | all | 660 | 0.010606060606060607 | 0.0028037987714351125 |
| pt_implication | applicable | 332 | 0.009036144578313253 | 0.003278187123766865 |
| pt_implication | positive | 330 | 0.00909090909090909 | 0.0032980549245169672 |
| pt_implication | negative | 2 | 0.0 | 0.0 |
