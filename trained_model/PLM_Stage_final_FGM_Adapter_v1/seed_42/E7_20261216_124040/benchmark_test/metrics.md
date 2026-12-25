# stage_final_FGM_Adapter_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_FGM_Adapter_v1/seed_42/E7_20261216_124040/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.867824 | 0.859726 | 0.586179 | 0.792254 | 0.091382 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.672363 | 0.615265 | 0.139010 | 0.440000 | 0.091382 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.967163 | 0.965197 | 0.772303 | 0.889816 | 0.091382 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.760704 | 0.831702 | 0.579366 | 0.711685 | 0.608594 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.723033 | 0.766037 | 0.375196 | 0.486798 | 0.608594 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.913060 | 0.911472 | 0.657053 | 0.818683 | 0.608594 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.994067 | 0.994682 | 0.887216 | 0.944401 | 0.000018 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.988234 | 0.988706 | 0.869397 | 0.932773 | 0.000018 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999587 | 0.999594 | 0.980565 | 0.990306 | 0.000018 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.961575 | 0.957787 | 0.774611 | 0.882261 | 0.000018 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.09844401505135768 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9827147941026945 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.0020843924758515505 | 0.0006100711522479009 |
| hierarchy | applicable | 19669 | 0.0020844984493365195 | 0.0006101021691349948 |
| hierarchy | positive | 9835 | 0.0004067107269954245 | 8.812284986258885e-05 |
| hierarchy | negative | 9834 | 0.0037624567825910106 | 0.0011321345674514597 |
| pt_implication | all | 19670 | 0.014336553126588714 | 0.0069377194143866 |
| pt_implication | applicable | 19669 | 0.014337282017387768 | 0.006938072137931996 |
| pt_implication | positive | 9835 | 0.0019318759532282665 | 0.0005392611188881279 |
| pt_implication | negative | 9834 | 0.02674394956274151 | 0.01333753383940612 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.04336120164375797 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.912027199320017 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.005099872503187421 | 0.001556693974954662 |
| hierarchy | applicable | 14117 | 0.005100233760714033 | 0.0015568042458319698 |
| hierarchy | positive | 7059 | 0.004958209378098881 | 0.0014726046838509082 |
| hierarchy | negative | 7058 | 0.005242278265797677 | 0.0016410157374761095 |
| pt_implication | all | 14118 | 0.03796571752372857 | 0.018195534232990467 |
| pt_implication | applicable | 14117 | 0.037968406885315574 | 0.018196823142406986 |
| pt_implication | positive | 7059 | 0.06516503754072815 | 0.03102023419113159 |
| pt_implication | negative | 7058 | 0.010767922924341174 | 0.0053715952318167 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.014556797504549 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.995323460639127 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.006365289685632632 | 0.0015737345192226196 |
| hierarchy | applicable | 7697 | 0.006366116668832012 | 0.001573938979989051 |
| hierarchy | positive | 3849 | 0.011691348402182385 | 0.002543739300868702 |
| hierarchy | negative | 3848 | 0.0010395010395010396 | 0.0006038866319989867 |
| pt_implication | all | 7698 | 0.08547674720706677 | 0.025646560953213122 |
| pt_implication | applicable | 7697 | 0.08548785241002989 | 0.0256498929736046 |
| pt_implication | positive | 3849 | 0.16835541699142634 | 0.050251687715586045 |
| pt_implication | negative | 3848 | 0.002598752598752599 | 0.001041704833821206 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.07926829268292683 |
| 100 | 1 | 0.0 |
| 111 | 330 | 0.8515151515151516 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.024242424242424242 | 0.008917856516711642 |
| hierarchy | applicable | 659 | 0.024279210925644917 | 0.00893138892417251 |
| hierarchy | positive | 330 | 0.021212121212121213 | 0.004982759379076235 |
| hierarchy | negative | 329 | 0.02735562310030395 | 0.012892020382779711 |
| pt_implication | all | 660 | 0.022727272727272728 | 0.006127211776082264 |
| pt_implication | applicable | 332 | 0.02710843373493976 | 0.008290833090039263 |
| pt_implication | positive | 330 | 0.02727272727272727 | 0.00834108056331223 |
| pt_implication | negative | 2 | 0.0 | 0.0 |
