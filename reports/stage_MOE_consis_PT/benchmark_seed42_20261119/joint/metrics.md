# stage_MOE_consis_PT_v1 evaluation

Checkpoint: `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_MOE_consis_PT/seed_42/joint_20261118_163907/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.819694 | 0.825480 | 0.555370 | 0.749584 | 0.242206 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.709961 | 0.638016 | 0.106132 | 0.408163 | 0.242206 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.964868 | 0.961953 | 0.819212 | 0.911670 | 0.242206 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.738178 | 0.817851 | 0.535950 | 0.707489 | 0.515071 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.723159 | 0.769021 | 0.355164 | 0.548513 | 0.515071 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.912706 | 0.910881 | 0.671510 | 0.836582 | 0.515071 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.984708 | 0.967102 | 0.874760 | 0.938067 | 0.000001 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.988114 | 0.982015 | 0.867623 | 0.929918 | 0.000001 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999655 | 0.999654 | 0.978491 | 0.989275 | 0.000001 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.833792 | 0.851326 | 0.527089 | 0.670498 | 0.000001 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.07657886708024 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9509913573970513 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.011997966446365024 | 0.0024846167119405124 |
| hierarchy | applicable | 19669 | 0.01199857644008338 | 0.002484743033396201 |
| hierarchy | positive | 9835 | 0.01759023894255211 | 0.002387790040855905 |
| hierarchy | negative | 9834 | 0.006406345332519829 | 0.002581705884894424 |
| pt_implication | all | 19670 | 0.012099644128113879 | 0.007095437297560097 |
| pt_implication | applicable | 19669 | 0.012100259291270527 | 0.007095798039707515 |
| pt_implication | positive | 9835 | 0.0006100660904931368 | 0.0001898798359397952 |
| pt_implication | negative | 9834 | 0.02359162090705715 | 0.014002418492631606 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.029474280855887772 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.8947442980592152 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.00524153562827596 | 0.0013400303561073258 |
| hierarchy | applicable | 14117 | 0.005241906920733867 | 0.0013401252792748619 |
| hierarchy | positive | 7059 | 0.008499787505312367 | 0.0017365725931779688 |
| hierarchy | negative | 7058 | 0.0019835647492207425 | 0.0009436217954491296 |
| pt_implication | all | 14118 | 0.05737356566085848 | 0.01991665469213358 |
| pt_implication | applicable | 14117 | 0.05737762980803287 | 0.01991806551983721 |
| pt_implication | positive | 7059 | 0.10780563819237853 | 0.03590304817154122 |
| pt_implication | negative | 7058 | 0.006942476622272598 | 0.0039308180646972415 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.01585651156745516 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9945440374123149 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.009223174850610548 | 0.0024655667334460077 |
| hierarchy | applicable | 7697 | 0.009224373132389243 | 0.0024658870617211078 |
| hierarchy | positive | 3849 | 0.0171473109898675 | 0.004234822516765842 |
| hierarchy | negative | 3848 | 0.0012993762993762994 | 0.0006964919041152928 |
| pt_implication | all | 7698 | 0.10418290465055859 | 0.025838676459839865 |
| pt_implication | applicable | 7697 | 0.10419644017149539 | 0.025842033440021735 |
| pt_implication | positive | 3849 | 0.20654715510522215 | 0.05067461494182203 |
| pt_implication | negative | 3848 | 0.0018191268191268192 | 0.00100299856465033 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.051829268292682924 |
| 100 | 1 | 0.0 |
| 111 | 330 | 0.5303030303030303 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.07272727272727272 | 0.05813272197850783 |
| hierarchy | applicable | 659 | 0.07283763277693475 | 0.058220935517170204 |
| hierarchy | positive | 330 | 0.13636363636363635 | 0.11601698326342033 |
| hierarchy | negative | 329 | 0.00911854103343465 | 0.0002492158932718915 |
| pt_implication | all | 660 | 0.004545454545454545 | 0.000813190560562141 |
| pt_implication | applicable | 332 | 0.0030120481927710845 | 1.2407137686947733e-05 |
| pt_implication | positive | 330 | 0.0030303030303030303 | 1.2482332460808022e-05 |
| pt_implication | negative | 2 | 0.0 | 0.0 |
