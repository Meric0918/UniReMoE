# stage_final_PT_consis_diff_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_PT_consis_diff/seed_42/joint_20261207_204634/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.885988 | 0.869262 | 0.643446 | 0.815493 | 0.180107 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.683594 | 0.602302 | 0.069505 | 0.400000 | 0.180107 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.965418 | 0.962205 | 0.818273 | 0.911375 | 0.180107 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.767023 | 0.827230 | 0.538182 | 0.710911 | 0.542136 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.737807 | 0.776904 | 0.363098 | 0.539276 | 0.542136 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.910976 | 0.909163 | 0.660118 | 0.826929 | 0.542136 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.970720 | 0.981726 | 0.881375 | 0.940926 | 0.000002 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.933356 | 0.954838 | 0.815254 | 0.902898 | 0.000002 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.998651 | 0.998885 | 0.973763 | 0.986898 | 0.000002 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.753696 | 0.814116 | 0.443549 | 0.650909 | 0.000002 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.06366317502288213 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9449923741738688 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.4730554143365531 | 0.020585918808650856 |
| hierarchy | applicable | 19669 | 0.47307946514820276 | 0.020586965426110243 |
| hierarchy | positive | 9835 | 0.9397051347229283 | 0.0381090283677975 |
| hierarchy | negative | 9834 | 0.006406345332519829 | 0.003063120700516302 |
| pt_implication | all | 19670 | 0.011896288764616167 | 0.0074779024915274965 |
| pt_implication | applicable | 19669 | 0.011896893588896233 | 0.007478282678750616 |
| pt_implication | positive | 9835 | 0.0011184544992374173 | 0.0004224482002177092 |
| pt_implication | negative | 9834 | 0.022676428716697172 | 0.014534834651129218 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.05625619951820887 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.8693865986683667 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.004533220002833262 | 0.0009973538119104062 |
| hierarchy | applicable | 14117 | 0.004533541120634696 | 0.0009974244610435018 |
| hierarchy | positive | 7059 | 0.0065165037540728145 | 0.0013465685836938084 |
| hierarchy | negative | 7058 | 0.0025502975347123833 | 0.0006482308705379044 |
| pt_implication | all | 14118 | 0.06211928035132455 | 0.028104585012735942 |
| pt_implication | applicable | 14117 | 0.06212368066869731 | 0.028106575845420843 |
| pt_implication | positive | 7059 | 0.11644708882277943 | 0.051509397569239904 |
| pt_implication | negative | 7058 | 0.00779257580051006 | 0.0047004383350159025 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.014296854691967767 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9883086515978177 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.009872694206287348 | 0.002597333011274273 |
| hierarchy | applicable | 7697 | 0.009873976874106795 | 0.002597670458722795 |
| hierarchy | positive | 3849 | 0.018186541958950378 | 0.004624367005364257 |
| hierarchy | negative | 3848 | 0.0015592515592515593 | 0.0005704472237895872 |
| pt_implication | all | 7698 | 0.1170433878929592 | 0.028039876272123506 |
| pt_implication | applicable | 7697 | 0.11705859425750292 | 0.02804351923383224 |
| pt_implication | positive | 3849 | 0.23226812159002339 | 0.05499311134513357 |
| pt_implication | negative | 3848 | 0.0018191268191268192 | 0.0010869235902774901 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.12195121951219512 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.5424242424242425 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.08484848484848485 | 0.019676040441475116 |
| hierarchy | applicable | 659 | 0.08497723823975721 | 0.019705897862478873 |
| hierarchy | positive | 330 | 0.15151515151515152 | 0.03133086309288486 |
| hierarchy | negative | 329 | 0.0182370820668693 | 0.008045598391251 |
| pt_implication | all | 660 | 0.0030303030303030303 | 0.002407784457459594 |
| pt_implication | applicable | 332 | 0.0030120481927710845 | 0.0022595175059444933 |
| pt_implication | positive | 330 | 0.0030303030303030303 | 0.002273211551435066 |
| pt_implication | negative | 2 | 0.0 | 0.0 |

## Consistency weights

Margin: 0.05

| Constraint | Learned weight | After warmup/ramp |
|---|---:|---:|
| hierarchy | 0.05000745 | 0.05000745 |
| pt_implication | 0.02999255 | 0.02999255 |
