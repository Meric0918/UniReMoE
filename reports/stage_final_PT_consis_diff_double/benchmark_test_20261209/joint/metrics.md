# stage_final_PT_consis_diff_double_v1 evaluation

Checkpoint: `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_PT_consis_diff_double/seed_42/joint_20261207_210741/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.885604 | 0.877602 | 0.617818 | 0.798905 | 0.322526 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.698730 | 0.639034 | 0.102598 | 0.431373 | 0.322526 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.966864 | 0.964007 | 0.817931 | 0.911086 | 0.322526 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.744433 | 0.815253 | 0.518890 | 0.706924 | 0.520618 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.740065 | 0.777090 | 0.362800 | 0.558790 | 0.520618 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.913979 | 0.911135 | 0.672218 | 0.837545 | 0.520618 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.975032 | 0.983387 | 0.882488 | 0.941462 | 0.000038 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.981760 | 0.982113 | 0.817647 | 0.898658 | 0.000038 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999203 | 0.999222 | 0.970384 | 0.985206 | 0.000038 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.741345 | 0.804939 | 0.436450 | 0.642202 | 0.000038 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.06274788975897488 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9451957295373665 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 19670 | 0.013167259786476869 | 0.001056504700520849 | 0.003355363497712252 |
| hierarchy | applicable | 19669 | 0.013167929228735574 | 0.00105655841472597 | 0.0033555340891758606 |
| hierarchy | positive | 9835 | 0.016675139806812404 | 0.00017154534637594683 | 0.0003050330452465684 |
| hierarchy | negative | 9834 | 0.009660362009355298 | 0.0019416614783036063 | 0.006406345332519829 |
| pt_implication | all | 19670 | 0.010269445856634469 | 0.005255701369617795 | 0.010421962379257754 |
| pt_implication | applicable | 19669 | 0.010269967969901875 | 0.005255968576967921 | 0.010422492246682596 |
| pt_implication | positive | 9835 | 0.0010167768174885613 | 0.00028465561205109305 | 0.0010167768174885613 |
| pt_implication | negative | 9834 | 0.019524100061012812 | 0.010227787064862675 | 0.01982916412446614 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.02904917103585093 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.8397790055248618 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 14118 | 0.004391556877744723 | 0.000737201451082619 | 0.0029749256268593286 |
| hierarchy | applicable | 14117 | 0.004391867960614862 | 0.0007372536719121921 | 0.0029751363604165193 |
| hierarchy | positive | 7059 | 0.008074798130046749 | 0.001035673703978801 | 0.00524153562827596 |
| hierarchy | negative | 7058 | 0.0007084159818645508 | 0.0004387913587415782 | 0.0007084159818645508 |
| pt_implication | all | 14118 | 0.07819804504887377 | 0.029347052402870687 | 0.0849270434905794 |
| pt_implication | applicable | 14117 | 0.0782035843309485 | 0.029349131247696277 | 0.08493305943189063 |
| pt_implication | positive | 7059 | 0.15101289134438306 | 0.05579266559549575 | 0.16404589885252868 |
| pt_implication | negative | 7058 | 0.005383961462170587 | 0.002901850295427012 | 0.005809011051289317 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.015596568754873927 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9862301896596518 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 7698 | 0.01766692647440894 | 0.0020433480679073264 | 0.010652117433099507 |
| hierarchy | applicable | 7697 | 0.01766922177471742 | 0.0020436135412174356 | 0.010653501364167858 |
| hierarchy | positive | 3849 | 0.034034814237464274 | 0.00347803894209727 | 0.020005196154845414 |
| hierarchy | negative | 3848 | 0.0012993762993762994 | 0.0006088153686637753 | 0.0012993762993762994 |
| pt_implication | all | 7698 | 0.08950376721226293 | 0.024540798939550603 | 0.10756040530007795 |
| pt_implication | applicable | 7697 | 0.0895153956086787 | 0.024543987298513776 | 0.10757437962842666 |
| pt_implication | positive | 3849 | 0.1771888802286308 | 0.04831044108791494 | 0.21304234866199012 |
| pt_implication | negative | 3848 | 0.0018191268191268192 | 0.0007713571957577787 | 0.002079002079002079 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.11890243902439024 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.5303030303030303 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 660 | 0.0803030303030303 | 0.009765837716898231 | 0.0803030303030303 |
| hierarchy | applicable | 659 | 0.08042488619119878 | 0.009780656894010368 | 0.08042488619119878 |
| hierarchy | positive | 330 | 0.13636363636363635 | 0.008331728280719482 | 0.13636363636363635 |
| hierarchy | negative | 329 | 0.0243161094224924 | 0.011233989545639525 | 0.0243161094224924 |
| pt_implication | all | 660 | 0.016666666666666666 | 0.003409400209784508 | 0.01818181818181818 |
| pt_implication | applicable | 332 | 0.024096385542168676 | 0.004089264625526336 | 0.02710843373493976 |
| pt_implication | positive | 330 | 0.024242424242424242 | 0.004114048047499223 | 0.02727272727272727 |
| pt_implication | negative | 2 | 0.0 | 0.0 | 0.0 |

## Consistency weights

| Constraint | Learned weight | After warmup/ramp | Learned margin |
|---|---:|---:|---:|
| hierarchy | 0.06250567 | 0.03750340 | 0.03000657 |
| pt_implication | 0.03749433 | 0.02249660 | 0.07001018 |
