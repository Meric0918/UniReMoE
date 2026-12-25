# stage_final_PT_consis_diff_double_v1 evaluation

Checkpoint: `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_PT_consis_diff_double/seed_42/two_stage_joint_20261209_144914/phase2/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.885648 | 0.874314 | 0.626130 | 0.803068 | 0.128525 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.583984 | 0.594588 | 0.034199 | 0.392157 | 0.128525 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.962529 | 0.957184 | 0.818342 | 0.911266 | 0.128525 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.725182 | 0.806442 | 0.537470 | 0.689348 | 0.628863 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.756740 | 0.810220 | 0.472997 | 0.638211 | 0.628863 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.853612 | 0.866908 | 0.582356 | 0.754875 | 0.628863 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.574469 | 0.513381 | -0.087584 | 0.093822 | 0.000010 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.991877 | 0.991122 | 0.927297 | 0.963977 | 0.000010 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999269 | 0.999273 | 0.970857 | 0.985474 | 0.000010 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.932025 | 0.924656 | 0.506370 | 0.683729 | 0.000010 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.10108817248042307 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.054194204372140314 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 19670 | 0.009506863243518049 | 0.0017738781342501613 | 0.009405185561769192 |
| hierarchy | applicable | 19669 | 0.00950734658599827 | 0.0017739683207433359 | 0.009405663734811123 |
| hierarchy | positive | 9835 | 0.016471784443314694 | 0.0026323098539700043 | 0.016471784443314694 |
| hierarchy | negative | 9834 | 0.00254220052877771 | 0.0009155395044646818 | 0.0023388244864754933 |
| pt_implication | all | 19670 | 0.010066090493136757 | 0.004464164107768893 | 0.011082867310625319 |
| pt_implication | applicable | 19669 | 0.01006660226752758 | 0.004464391072236216 | 0.011083430779399054 |
| pt_implication | positive | 9835 | 0.0056939501779359435 | 0.001511332114593407 | 0.007015760040671073 |
| pt_implication | negative | 9834 | 0.014439699003457393 | 0.007417750320600771 | 0.015151515151515152 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.05101317840442114 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9780422156112764 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 14118 | 0.0024082731265051708 | 0.0009162320572881607 | 0.0019832837512395525 |
| hierarchy | applicable | 14117 | 0.002408443720337182 | 0.0009162969600335944 | 0.0019834242402776794 |
| hierarchy | positive | 7059 | 0.0035415781272134864 | 0.0016541648401991842 | 0.0029749256268593286 |
| hierarchy | negative | 7058 | 0.0012751487673561916 | 0.00017832453638824195 | 0.0009917823746103712 |
| pt_implication | all | 14118 | 0.05439864003399915 | 0.02171559942867043 | 0.05971100722481938 |
| pt_implication | applicable | 14117 | 0.05440249344761635 | 0.021717137687466824 | 0.05971523694836013 |
| pt_implication | positive | 7059 | 0.10157246068848279 | 0.03977932113672471 | 0.11163054256976909 |
| pt_implication | negative | 7058 | 0.007225843015018419 | 0.003652395130324372 | 0.00779257580051006 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.02469456719521705 |
| 010 | 1 | 1.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9958430761236685 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 7698 | 0.004936347103143674 | 0.0010861081071696095 | 0.003897116134060795 |
| hierarchy | applicable | 7697 | 0.004936988437053398 | 0.001086249215147675 | 0.0038976224503053138 |
| hierarchy | positive | 3849 | 0.00779423226812159 | 0.001532357387832313 | 0.0059755780722265525 |
| hierarchy | negative | 3848 | 0.002079002079002079 | 0.0006400251099857278 | 0.0018191268191268192 |
| pt_implication | all | 7698 | 0.06599116653676279 | 0.026983721404183675 | 0.0759937646141855 |
| pt_implication | applicable | 7697 | 0.06599974015850331 | 0.026987227149461602 | 0.07600363778095362 |
| pt_implication | positive | 3849 | 0.13042348661990127 | 0.053014779113906646 | 0.1504286827747467 |
| pt_implication | negative | 3848 | 0.0015592515592515593 | 0.0009529112681858784 | 0.0015592515592515593 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.08841463414634146 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.5666666666666667 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 660 | 0.0015151515151515152 | 1.679858321563877e-06 | 0.0 |
| hierarchy | applicable | 659 | 0.0015174506828528073 | 1.68240742372103e-06 | 0.0 |
| hierarchy | positive | 330 | 0.0 | 0.0 | 0.0 |
| hierarchy | negative | 329 | 0.00303951367781155 | 3.369928547818112e-06 | 0.0 |
| pt_implication | all | 660 | 0.004545454545454545 | 0.0009427370672876184 | 0.004545454545454545 |
| pt_implication | applicable | 332 | 0.006024096385542169 | 0.0014673134828188333 | 0.006024096385542169 |
| pt_implication | positive | 330 | 0.006060606060606061 | 0.001476206291805614 | 0.006060606060606061 |
| pt_implication | negative | 2 | 0.0 | 0.0 | 0.0 |

## Consistency weights

| Constraint | Learned weight | After warmup/ramp | Learned margin |
|---|---:|---:|---:|
| hierarchy | 0.06250166 | 0.01250033 | 0.03000191 |
| pt_implication | 0.03749834 | 0.00749967 | 0.07000299 |
