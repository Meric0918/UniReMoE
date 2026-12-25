# stage_final_PT_consis_diff_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_PT_consis_diff/seed_42/two_stage_sequential_20261209_144845/phase2/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.835040 | 0.847168 | 0.535930 | 0.735512 | 0.136608 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.684570 | 0.695240 | 0.139010 | 0.440000 | 0.136608 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.949957 | 0.947632 | 0.769767 | 0.887082 | 0.136608 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.719914 | 0.793042 | 0.476556 | 0.641565 | 0.637934 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.723695 | 0.787129 | 0.432683 | 0.632344 | 0.637934 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.842039 | 0.855780 | 0.551459 | 0.725660 | 0.637934 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.605458 | 0.539208 | -0.022577 | 0.126371 | 0.000026 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.996276 | 0.995964 | 0.961359 | 0.980768 | 0.000026 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999635 | 0.999641 | 0.979805 | 0.989928 | 0.000026 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.772819 | 0.822957 | 0.524953 | 0.676749 | 0.000026 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.08542662463134343 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.07320793085917641 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.00157600406710727 | 0.0004332244657176531 |
| hierarchy | applicable | 19669 | 0.001576084193400783 | 0.00043324649146709215 |
| hierarchy | positive | 9835 | 0.0005083884087442806 | 0.0003333078886121398 |
| hierarchy | negative | 9834 | 0.0026438885499288182 | 0.0005331952568808055 |
| pt_implication | all | 19670 | 0.015556685307574987 | 0.006681280692154949 |
| pt_implication | applicable | 19669 | 0.015557476231633534 | 0.006681620377990129 |
| pt_implication | positive | 9835 | 0.011997966446365024 | 0.003007105724799882 |
| pt_implication | negative | 9834 | 0.019117347976408378 | 0.010356508685304123 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.03216664304945444 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9933418331208387 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.001558294375973934 | 0.00045295481141675116 |
| hierarchy | applicable | 14117 | 0.0015584047602181766 | 0.00045298689718649096 |
| hierarchy | positive | 7059 | 0.0025499362515937103 | 0.0006937119289166632 |
| hierarchy | negative | 7058 | 0.0005667327854916407 | 0.00021222775876437614 |
| pt_implication | all | 14118 | 0.10610568069131605 | 0.04637486901610075 |
| pt_implication | applicable | 14117 | 0.10611319685485585 | 0.046378154053220266 |
| pt_implication | positive | 7059 | 0.2075364782547103 | 0.09102016531921578 |
| pt_implication | negative | 7058 | 0.004675545480306036 | 0.0017298177643758905 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.01585651156745516 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9958430761236685 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.0022083658093011173 | 0.0003503740894242593 |
| hierarchy | applicable | 7697 | 0.0022086527218396776 | 0.00035041961028815745 |
| hierarchy | positive | 3849 | 0.004156923876331515 | 0.0006913835102211708 |
| hierarchy | negative | 3848 | 0.0002598752598752599 | 9.367102273040897e-06 |
| pt_implication | all | 7698 | 0.06313328137178488 | 0.0154113495039888 |
| pt_implication | applicable | 7697 | 0.06314148369494609 | 0.01541335175804934 |
| pt_implication | positive | 3849 | 0.1254871395167576 | 0.030293036356848935 |
| pt_implication | negative | 3848 | 0.0007796257796257797 | 0.0005298002973477705 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.057926829268292686 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.5424242424242425 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.0 | 0.0 |
| hierarchy | applicable | 659 | 0.0 | 0.0 |
| hierarchy | positive | 330 | 0.0 | 0.0 |
| hierarchy | negative | 329 | 0.0 | 0.0 |
| pt_implication | all | 660 | 0.016666666666666666 | 0.005690865243756863 |
| pt_implication | applicable | 332 | 0.009036144578313253 | 0.0025927458272640967 |
| pt_implication | positive | 330 | 0.006060606060606061 | 0.0018260102199785639 |
| pt_implication | negative | 2 | 0.5 | 0.129104121029377 |

## Consistency weights

Margin: 0.05

| Constraint | Learned weight | After warmup/ramp |
|---|---:|---:|
| hierarchy | 0.05001350 | 0.05001350 |
| pt_implication | 0.02998650 | 0.02998650 |
