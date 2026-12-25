# Stage Final Gated evaluation

Checkpoint: `trained_model/PLM_Stage_final_gated/full/seed_42/sequential_20261117_175043/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.814853 | 0.805699 | 0.483596 | 0.722215 | 0.335460 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.579102 | 0.568416 | 0.065795 | 0.444444 | 0.335460 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.944251 | 0.939307 | 0.752011 | 0.879744 | 0.335460 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.736682 | 0.819683 | 0.562400 | 0.722454 | 0.538741 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.685244 | 0.753814 | 0.380012 | 0.576611 | 0.538741 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.854394 | 0.876249 | 0.611545 | 0.785084 | 0.538741 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.848830 | 0.718235 | 0.756797 | 0.882870 | 0.000035 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.987921 | 0.988502 | 0.872303 | 0.934784 | 0.000035 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999513 | 0.999513 | 0.969898 | 0.984987 | 0.000035 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.788926 | 0.829703 | 0.313400 | 0.611205 | 0.000035 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.19526085630021356 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9445856634468734 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.013777325876970005 | 0.001677953156006499 |
| hierarchy | applicable | 19669 | 0.013778026335858458 | 0.0016780384655370297 |
| hierarchy | positive | 9835 | 0.018301982714794104 | 0.0009374213129480615 |
| hierarchy | negative | 9834 | 0.009253609924750864 | 0.002418730930018681 |
| pt_implication | all | 19670 | 0.040620233858668024 | 0.015265280628286448 |
| pt_implication | applicable | 19669 | 0.04062229904926534 | 0.015266056736915676 |
| pt_implication | positive | 9835 | 0.0009150991357397051 | 0.00023780581877052212 |
| pt_implication | negative | 9834 | 0.08033353670937564 | 0.03029583584815807 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.04690378347739833 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9188270293242669 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.003399915002124947 | 0.001000668404312237 |
| hierarchy | applicable | 14117 | 0.003400155840476022 | 0.0010007392882397225 |
| hierarchy | positive | 7059 | 0.0021249468763280916 | 0.00044812012650098963 |
| hierarchy | negative | 7058 | 0.004675545480306036 | 0.0015534367468276686 |
| pt_implication | all | 14118 | 0.05149454596968409 | 0.017822847417499604 |
| pt_implication | applicable | 14117 | 0.05149819366720975 | 0.017824109927056696 |
| pt_implication | positive | 7059 | 0.09179770505737357 | 0.030852560516266947 |
| pt_implication | negative | 7058 | 0.011192972513459904 | 0.004793813425323337 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.027293995321029375 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9971421148350221 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.005455962587685113 | 0.0010512083256665585 |
| hierarchy | applicable | 7697 | 0.005456671430427439 | 0.0010513448994388939 |
| hierarchy | positive | 3849 | 0.009353078721745909 | 0.0018501863078228512 |
| hierarchy | negative | 3848 | 0.0015592515592515593 | 0.00025229589193633396 |
| pt_implication | all | 7698 | 0.06521174330995064 | 0.02916177842476211 |
| pt_implication | applicable | 7697 | 0.06522021566844224 | 0.029165567144838082 |
| pt_implication | positive | 3849 | 0.12574694725902832 | 0.056378026450144156 |
| pt_implication | negative | 3848 | 0.004677754677754678 | 0.001946035994598236 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.23780487804878048 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.5454545454545454 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.021212121212121213 | 0.007308442542033103 |
| hierarchy | applicable | 659 | 0.021244309559939303 | 0.007319532743159102 |
| hierarchy | positive | 330 | 0.0030303030303030303 | 0.0017856728308128587 |
| hierarchy | negative | 329 | 0.03951367781155015 | 0.012870212898400013 |
| pt_implication | all | 660 | 0.02727272727272727 | 0.007204998592055885 |
| pt_implication | applicable | 332 | 0.009036144578313253 | 0.005724674849266029 |
| pt_implication | positive | 330 | 0.006060606060606061 | 0.0036174894553242304 |
| pt_implication | negative | 2 | 0.5 | 0.35341026484966276 |

## pht/test_unseen_hla: sample gates

| Gate / class | N | Mean | Q05 | Q50 | Q95 | <0.05 | >0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| sample_fusion_gate/all | 19670 | 0.884401 | 0.806641 | 0.888672 | 0.943359 | 0.000000 | 0.023742 |
| sample_fusion_gate/000 | 9833 | 0.855858 | 0.787109 | 0.861328 | 0.908203 | 0.000000 | 0.003051 |
| sample_fusion_gate/010 | 1 | 0.805632 | 0.806641 | 0.806641 | 0.806641 | 0.000000 | 0.000000 |
| sample_fusion_gate/100 | 1 | 0.876634 | 0.876953 | 0.876953 | 0.876953 | 0.000000 | 0.000000 |
| sample_fusion_gate/111 | 9835 | 0.912947 | 0.861328 | 0.916016 | 0.947266 | 0.000000 | 0.044433 |
| sample_constraint_gate/all | 19670 | 0.497856 | 0.048828 | 0.048828 | 0.998047 | 0.000000 | 0.470513 |
| sample_constraint_gate/000 | 9833 | 0.052797 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.001627 |
| sample_constraint_gate/010 | 1 | 0.869344 | 0.869141 | 0.869141 | 0.869141 | 0.000000 | 0.000000 |
| sample_constraint_gate/100 | 1 | 0.050000 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000000 |
| sample_constraint_gate/111 | 9835 | 0.942832 | 0.048828 | 0.998047 | 0.998047 | 0.000000 | 0.939400 |

Quantiles use fixed bins of width 1/256. Constraint gates are relative weights, not activation probabilities.

| Supervision group | N | Raw loss | Weighted loss | Weight dispersion |
|---|---:|---:|---:|---:|
| aux_ph_bce | 19670 | 4.044541887274598 | 7.085801382409054 | 0.9113976009072661 |
| aux_pt_bce | 19670 | 0.15756474398815154 | 0.032031114301897576 | 0.9113976009072661 |
| hierarchy_positive | 9835 | 0.00037573096223972107 | 0.00018053450428463729 | 0.05768695169776663 |
| hierarchy_negative | 9834 | 0.0011053940327017718 | 0.0010623503092938628 | 0.6601905230523589 |
| pt_positive | 9835 | 0.00011421662320780137 | 6.086212308711712e-06 | 0.05768695169776663 |
| pt_negative | 9834 | 0.017833966688999826 | 0.017051929583092 | 0.6388211993000574 |

Loss weights are normalized per evaluation batch and valid group; these diagnostics do not affect model selection.

## pht/test_unseen_peptide: sample gates

| Gate / class | N | Mean | Q05 | Q50 | Q95 | <0.05 | >0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| sample_fusion_gate/all | 14118 | 0.888179 | 0.767578 | 0.888672 | 0.982422 | 0.000000 | 0.233602 |
| sample_fusion_gate/000 | 7057 | 0.840988 | 0.740234 | 0.853516 | 0.908203 | 0.000000 | 0.002692 |
| sample_fusion_gate/010 | 1 | 0.853913 | 0.853516 | 0.853516 | 0.853516 | 0.000000 | 0.000000 |
| sample_fusion_gate/100 | 1 | 0.870597 | 0.869141 | 0.869141 | 0.869141 | 0.000000 | 0.000000 |
| sample_fusion_gate/111 | 7059 | 0.935364 | 0.853516 | 0.947266 | 0.982422 | 0.000000 | 0.464513 |
| sample_constraint_gate/all | 14118 | 0.393544 | 0.048828 | 0.048828 | 0.998047 | 0.000000 | 0.350900 |
| sample_constraint_gate/000 | 7057 | 0.050275 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000283 |
| sample_constraint_gate/010 | 1 | 0.050000 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000000 |
| sample_constraint_gate/100 | 1 | 0.050000 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000000 |
| sample_constraint_gate/111 | 7059 | 0.736814 | 0.048828 | 0.998047 | 0.998047 | 0.000000 | 0.701516 |

Quantiles use fixed bins of width 1/256. Constraint gates are relative weights, not activation probabilities.

| Supervision group | N | Raw loss | Weighted loss | Weight dispersion |
|---|---:|---:|---:|---:|
| aux_ph_bce | 14118 | 0.11941489049134942 | 0.01593696852935654 | 1.3329857865108075 |
| aux_pt_bce | 14118 | 0.43018609533179564 | 0.05870222450273708 | 1.3329857865108075 |
| hierarchy_positive | 7059 | 0.00019137145850112318 | 0.00012079181409163272 | 0.3244960823525516 |
| hierarchy_negative | 7058 | 0.0010395376199822486 | 0.0010394771555461157 | 0.07405428937436073 |
| pt_positive | 7059 | 0.017781134694946615 | 0.0012950291206853346 | 0.3244960823525516 |
| pt_negative | 7058 | 0.003002061443334532 | 0.0030021133023537417 | 0.07405428937436541 |

Loss weights are normalized per evaluation batch and valid group; these diagnostics do not affect model selection.

## pht/test_unseen_tcr: sample gates

| Gate / class | N | Mean | Q05 | Q50 | Q95 | <0.05 | >0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| sample_fusion_gate/all | 7698 | 0.893364 | 0.763672 | 0.892578 | 0.986328 | 0.000000 | 0.317225 |
| sample_fusion_gate/000 | 3847 | 0.841645 | 0.740234 | 0.853516 | 0.912109 | 0.000000 | 0.004159 |
| sample_fusion_gate/010 | 1 | 0.863392 | 0.865234 | 0.865234 | 0.865234 | 0.000000 | 0.000000 |
| sample_fusion_gate/100 | 1 | 0.908618 | 0.908203 | 0.908203 | 0.908203 | 0.000000 | 0.000000 |
| sample_fusion_gate/111 | 3849 | 0.945061 | 0.853516 | 0.970703 | 0.990234 | 0.000000 | 0.630294 |
| sample_constraint_gate/all | 7698 | 0.447542 | 0.048828 | 0.048828 | 0.998047 | 0.000000 | 0.412315 |
| sample_constraint_gate/000 | 3847 | 0.051829 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.001040 |
| sample_constraint_gate/010 | 1 | 0.050000 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000000 |
| sample_constraint_gate/100 | 1 | 0.050000 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000000 |
| sample_constraint_gate/111 | 3849 | 0.843255 | 0.048828 | 0.998047 | 0.998047 | 0.000000 | 0.823591 |

Quantiles use fixed bins of width 1/256. Constraint gates are relative weights, not activation probabilities.

| Supervision group | N | Raw loss | Weighted loss | Weight dispersion |
|---|---:|---:|---:|---:|
| aux_ph_bce | 7698 | 0.07072738636160213 | 0.009752561730864027 | 1.0940490017992766 |
| aux_pt_bce | 7698 | 0.2772011981285464 | 0.04581181780200681 | 1.0940490017992766 |
| hierarchy_positive | 3849 | 0.0013621144139280702 | 0.00047548368983511396 | 0.17214870821441666 |
| hierarchy_negative | 3848 | 9.158947591423401e-05 | 9.069188085607298e-05 | 0.4026150865333501 |
| pt_positive | 3849 | 0.034771221412195026 | 0.0021295878675959227 | 0.17214870821441666 |
| pt_negative | 3848 | 0.0012793556098487917 | 0.0012291817906754485 | 0.40291618519057604 |

Loss weights are normalized per evaluation batch and valid group; these diagnostics do not affect model selection.

## pht/test_unseen_triple: sample gates

| Gate / class | N | Mean | Q05 | Q50 | Q95 | <0.05 | >0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| sample_fusion_gate/all | 660 | 0.910760 | 0.822266 | 0.896484 | 0.990234 | 0.000000 | 0.336364 |
| sample_fusion_gate/000 | 1 | 0.874935 | 0.873047 | 0.873047 | 0.873047 | 0.000000 | 0.000000 |
| sample_fusion_gate/010 | 328 | 0.887740 | 0.806641 | 0.884766 | 0.966797 | 0.000000 | 0.149390 |
| sample_fusion_gate/100 | 1 | 0.888759 | 0.888672 | 0.888672 | 0.888672 | 0.000000 | 0.000000 |
| sample_fusion_gate/111 | 330 | 0.933815 | 0.841797 | 0.962891 | 0.990234 | 0.000000 | 0.524242 |
| sample_constraint_gate/all | 660 | 0.334468 | 0.048828 | 0.048828 | 0.998047 | 0.000000 | 0.272727 |
| sample_constraint_gate/000 | 1 | 0.050000 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000000 |
| sample_constraint_gate/010 | 328 | 0.120917 | 0.048828 | 0.048828 | 0.818359 | 0.000000 | 0.042683 |
| sample_constraint_gate/100 | 1 | 0.050000 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000000 |
| sample_constraint_gate/111 | 330 | 0.548448 | 0.048828 | 0.955078 | 0.998047 | 0.000000 | 0.503030 |

Quantiles use fixed bins of width 1/256. Constraint gates are relative weights, not activation probabilities.

| Supervision group | N | Raw loss | Weighted loss | Weight dispersion |
|---|---:|---:|---:|---:|
| aux_ph_bce | 660 | 1.5432494705373592 | 0.5847465262268529 | 1.6253845308766222 |
| aux_pt_bce | 660 | 1.7022863648154518 | 0.25915360179814423 | 1.6253845308766222 |
| hierarchy_positive | 330 | 0.0010522470329747055 | 0.0010597243453517105 | 0.7535245591943914 |
| hierarchy_negative | 329 | 0.00875504360616343 | 0.04536634593307519 | 3.3818278682268135 |
| pt_positive | 330 | 0.002289229171407042 | 0.00024422063266463353 | 0.7535245591943914 |
| pt_negative | 2 | 0.24979764223098755 | 0.24979764223098755 | 0.0 |

Loss weights are normalized per evaluation batch and valid group; these diagnostics do not affect model selection.
