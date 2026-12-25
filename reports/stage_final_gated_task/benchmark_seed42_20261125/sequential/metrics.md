# stage_final_gated_task_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_gated_task/seed_42/sequential_20261123_215432/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.866017 | 0.859923 | 0.585078 | 0.782390 | 0.358465 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.613281 | 0.602280 | -0.065795 | 0.370370 | 0.358465 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.950385 | 0.946264 | 0.776153 | 0.890238 | 0.358465 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.760589 | 0.817923 | 0.540170 | 0.709101 | 0.603932 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.725911 | 0.771876 | 0.399191 | 0.576557 | 0.603932 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.853597 | 0.863414 | 0.589701 | 0.764046 | 0.603932 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.986079 | 0.988622 | 0.824669 | 0.914201 | 0.000070 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.970028 | 0.975113 | 0.833079 | 0.909607 | 0.000070 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999131 | 0.999199 | 0.974279 | 0.987141 | 0.000070 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.916410 | 0.901920 | 0.538837 | 0.736486 | 0.000070 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.11949557612122445 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9425521098118963 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.008337569903406202 | 0.0033455513936878588 |
| hierarchy | applicable | 19669 | 0.008337993797346078 | 0.0033457214862901105 |
| hierarchy | positive | 9835 | 0.001626842907981698 | 0.0008043600037117391 |
| hierarchy | negative | 9834 | 0.015049827130364042 | 0.005887341394888672 |
| pt_implication | all | 19670 | 0.023131672597864767 | 0.014643052268503117 |
| pt_implication | applicable | 19669 | 0.023132848645076007 | 0.014643796742155489 |
| pt_implication | positive | 9835 | 0.0012201321809862736 | 0.0004107526044328625 |
| pt_implication | negative | 9834 | 0.04504779336994102 | 0.028878288209971452 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.0337253790562562 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.8624451055390282 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.0048165462530103415 | 0.001965379878893174 |
| hierarchy | applicable | 14117 | 0.004746050860664447 | 0.0019541971169744258 |
| hierarchy | positive | 7059 | 0.003683241252302026 | 0.0012244340247127758 |
| hierarchy | negative | 7058 | 0.005809011051289317 | 0.0026840636044035845 |
| pt_implication | all | 14118 | 0.04101147471313217 | 0.021817046434198722 |
| pt_implication | applicable | 14117 | 0.04101437982574201 | 0.02181859187915404 |
| pt_implication | positive | 7059 | 0.07267318317042074 | 0.038207504209284406 |
| pt_implication | negative | 7058 | 0.009351090960612072 | 0.005427357515539767 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.012737197816480375 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9872694206287347 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.014029618082618862 | 0.002739804548084782 |
| hierarchy | applicable | 7697 | 0.014031440821099129 | 0.0027401605055419843 |
| hierarchy | positive | 3849 | 0.026500389711613406 | 0.004764015674223269 |
| hierarchy | negative | 3848 | 0.0015592515592515593 | 0.0007157793869727907 |
| pt_implication | all | 7698 | 0.09327097947518836 | 0.028912059441450026 |
| pt_implication | applicable | 7697 | 0.09328309731064051 | 0.02891581571784881 |
| pt_implication | positive | 3849 | 0.1834242660431281 | 0.05578490154586718 |
| pt_implication | negative | 3848 | 0.0031185031185031187 | 0.0020397472791683527 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.13414634146341464 |
| 100 | 1 | 0.0 |
| 111 | 330 | 0.6606060606060606 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.016666666666666666 | 0.008633203042925083 |
| hierarchy | applicable | 659 | 0.01669195751138088 | 0.008646303502777777 |
| hierarchy | positive | 330 | 0.0030303030303030303 | 0.002478542643966097 |
| hierarchy | negative | 329 | 0.030395136778115502 | 0.014832811355081285 |
| pt_implication | all | 660 | 0.015151515151515152 | 0.008517876879848315 |
| pt_implication | applicable | 332 | 0.0 | 0.0 |
| pt_implication | positive | 330 | 0.0 | 0.0 |
| pt_implication | negative | 2 | 0.0 | 0.0 |

## Task gates

| Head | Expert residual | Supervision |
|---|---:|---:|
| ph | 0.742275 | 0.050000 |
| pt | 0.571958 | 0.050000 |
| pht | 0.855074 | 2.900000 |

## Residue fusion gate

| Dataset | Residues | Mean β | SD β |
|---|---:|---:|---:|
| pht/test_unseen_hla | 179272 | 0.443564 | 0.383196 |
| pht/test_unseen_peptide | 130893 | 0.365693 | 0.379967 |
| pht/test_unseen_tcr | 71112 | 0.355792 | 0.355557 |
| pht/test_unseen_triple | 6030 | 0.204529 | 0.247232 |
