# Stage Final Gated evaluation

Checkpoint: `trained_model/PLM_Stage_final_gated/full/seed_42/joint_20261117_175043/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.889867 | 0.870155 | 0.632908 | 0.811782 | 0.229535 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.724609 | 0.704274 | 0.144338 | 0.416667 | 0.229535 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.967759 | 0.965075 | 0.817370 | 0.910961 | 0.229535 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.712076 | 0.811291 | 0.543903 | 0.720854 | 0.485356 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.707949 | 0.755941 | 0.339006 | 0.536250 | 0.485356 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.915637 | 0.913219 | 0.674226 | 0.841749 | 0.485356 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.641770 | 0.523856 | -0.136898 | 0.050720 | 0.000000 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.993958 | 0.993573 | 0.932369 | 0.966452 | 0.000000 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999444 | 0.999457 | 0.967857 | 0.983972 | 0.000000 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.845051 | 0.863128 | 0.538792 | 0.679389 | 0.000000 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.0941726838197905 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.028469750889679714 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.001677681748856126 | 0.0006246075857464783 |
| hierarchy | applicable | 19669 | 0.0016777670445879303 | 0.0006246393416865743 |
| hierarchy | positive | 9835 | 0.00010167768174885612 | 1.5278268599788975e-05 |
| hierarchy | negative | 9834 | 0.003254016676835469 | 0.0012340623794950484 |
| pt_implication | all | 19670 | 0.011133706151499745 | 0.006378244754246254 |
| pt_implication | applicable | 19669 | 0.011134272204992628 | 0.006378569033302344 |
| pt_implication | positive | 9835 | 0.0004067107269954245 | 0.00030865056113537395 |
| pt_implication | negative | 9834 | 0.021862924547488307 | 0.012449104743467297 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.058240045345047474 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9896585918685367 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.0037540728148462957 | 0.0013575758959426206 |
| hierarchy | applicable | 14117 | 0.0037543387405256073 | 0.0013576720619761931 |
| hierarchy | positive | 7059 | 0.005099872503187421 | 0.0017899727564131436 |
| hierarchy | negative | 7058 | 0.002408614338339473 | 0.000925310117795063 |
| pt_implication | all | 14118 | 0.08478538036549087 | 0.03962890135730372 |
| pt_implication | applicable | 14117 | 0.0847913862718708 | 0.039631708533145425 |
| pt_implication | positive | 7059 | 0.1619209519762006 | 0.07495052165977936 |
| pt_implication | negative | 7058 | 0.0076508926041371494 | 0.004307891324175147 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.029113595009098 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9968823070927514 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.009093270979475189 | 0.003591584807412322 |
| hierarchy | applicable | 7697 | 0.009094452384045732 | 0.00359205142879824 |
| hierarchy | positive | 3849 | 0.016887503247596778 | 0.006596555519838407 |
| hierarchy | negative | 3848 | 0.0012993762993762994 | 0.0005867665414766189 |
| pt_implication | all | 7698 | 0.0818394388152767 | 0.034060034408066354 |
| pt_implication | applicable | 7697 | 0.08185007145641159 | 0.03406445951322526 |
| pt_implication | positive | 3849 | 0.16134060795011693 | 0.06708673254786182 |
| pt_implication | negative | 3848 | 0.002338877338877339 | 0.0010336048068021757 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.04878048780487805 |
| 100 | 1 | 0.0 |
| 111 | 330 | 0.5393939393939394 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.19393939393939394 | 0.0037575308662472343 |
| hierarchy | applicable | 659 | 0.19423368740515934 | 0.0037632327340260618 |
| hierarchy | positive | 330 | 0.38484848484848483 | 0.005716124520157311 |
| hierarchy | negative | 329 | 0.00303951367781155 | 0.00180440510659957 |
| pt_implication | all | 660 | 0.0030303030303030303 | 0.001738018285144459 |
| pt_implication | applicable | 332 | 0.0030120481927710845 | 0.0019496976790657962 |
| pt_implication | positive | 330 | 0.0030303030303030303 | 0.001961514028635892 |
| pt_implication | negative | 2 | 0.0 | 0.0 |

## pht/test_unseen_hla: sample gates

| Gate / class | N | Mean | Q05 | Q50 | Q95 | <0.05 | >0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| sample_fusion_gate/all | 19670 | 0.757901 | 0.505859 | 0.787109 | 0.904297 | 0.000000 | 0.009354 |
| sample_fusion_gate/000 | 9833 | 0.716425 | 0.431641 | 0.740234 | 0.912109 | 0.000000 | 0.009153 |
| sample_fusion_gate/010 | 1 | 0.821044 | 0.822266 | 0.822266 | 0.822266 | 0.000000 | 0.000000 |
| sample_fusion_gate/100 | 1 | 0.378000 | 0.376953 | 0.376953 | 0.376953 | 0.000000 | 0.000000 |
| sample_fusion_gate/111 | 9835 | 0.799402 | 0.724609 | 0.798828 | 0.888672 | 0.000000 | 0.009558 |
| sample_constraint_gate/all | 19670 | 0.497068 | 0.048828 | 0.048828 | 0.998047 | 0.000000 | 0.470107 |
| sample_constraint_gate/000 | 9833 | 0.051963 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.001424 |
| sample_constraint_gate/010 | 1 | 0.506223 | 0.505859 | 0.505859 | 0.505859 | 0.000000 | 0.000000 |
| sample_constraint_gate/100 | 1 | 0.050000 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000000 |
| sample_constraint_gate/111 | 9835 | 0.942127 | 0.048828 | 0.998047 | 0.998047 | 0.000000 | 0.938790 |

Quantiles use fixed bins of width 1/256. Constraint gates are relative weights, not activation probabilities.

| Supervision group | N | Raw loss | Weighted loss | Weight dispersion |
|---|---:|---:|---:|---:|
| aux_ph_bce | 19670 | 2.719471599101778 | 4.92967138523127 | 0.9135170006727772 |
| aux_pt_bce | 19670 | 0.16264030602630408 | 0.027053110807543183 | 0.9135170006727772 |
| hierarchy_positive | 9835 | 2.2957398420996134e-06 | 1.3882084171113477e-07 | 0.05786119757317685 |
| hierarchy_negative | 9834 | 0.0008141963956287705 | 0.000793078899190053 | 0.4821934370204915 |
| pt_positive | 9835 | 0.00023831067922613648 | 1.2761593460324105e-05 | 0.05786119757317685 |
| pt_negative | 9834 | 0.008787156288794727 | 0.008529723275849306 | 0.47485826226522243 |

Loss weights are normalized per evaluation batch and valid group; these diagnostics do not affect model selection.

## pht/test_unseen_peptide: sample gates

| Gate / class | N | Mean | Q05 | Q50 | Q95 | <0.05 | >0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| sample_fusion_gate/all | 14118 | 0.734779 | 0.482422 | 0.748047 | 0.939453 | 0.000000 | 0.035345 |
| sample_fusion_gate/000 | 7057 | 0.734903 | 0.486328 | 0.755859 | 0.904297 | 0.000000 | 0.012895 |
| sample_fusion_gate/010 | 1 | 0.576065 | 0.576172 | 0.576172 | 0.576172 | 0.000000 | 0.000000 |
| sample_fusion_gate/100 | 1 | 0.876634 | 0.876953 | 0.876953 | 0.876953 | 0.000000 | 0.000000 |
| sample_fusion_gate/111 | 7059 | 0.734657 | 0.470703 | 0.740234 | 0.951172 | 0.000000 | 0.057799 |
| sample_constraint_gate/all | 14118 | 0.356449 | 0.048828 | 0.048828 | 0.998047 | 0.000000 | 0.313288 |
| sample_constraint_gate/000 | 7057 | 0.050000 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000000 |
| sample_constraint_gate/010 | 1 | 0.050000 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000000 |
| sample_constraint_gate/100 | 1 | 0.050000 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000000 |
| sample_constraint_gate/111 | 7059 | 0.662899 | 0.048828 | 0.998047 | 0.998047 | 0.000000 | 0.626576 |

Quantiles use fixed bins of width 1/256. Constraint gates are relative weights, not activation probabilities.

| Supervision group | N | Raw loss | Weighted loss | Weight dispersion |
|---|---:|---:|---:|---:|
| aux_ph_bce | 14118 | 0.14065652917044108 | 0.02154410868222935 | 1.5380809391873942 |
| aux_pt_bce | 14118 | 0.7453816676464072 | 0.10896097196714367 | 1.5380809391873942 |
| hierarchy_positive | 7059 | 0.0012119678042364131 | 9.114328472062679e-05 | 0.46118574230102494 |
| hierarchy_negative | 7058 | 0.0005886461809642952 | 0.0005886461564826801 | 2.3887100219646157e-11 |
| pt_positive | 7059 | 0.049531804159429295 | 0.003953582000329469 | 0.46118574230102494 |
| pt_negative | 7058 | 0.0030113801802597808 | 0.0030113798296799842 | 2.388685055317057e-11 |

Loss weights are normalized per evaluation batch and valid group; these diagnostics do not affect model selection.

## pht/test_unseen_tcr: sample gates

| Gate / class | N | Mean | Q05 | Q50 | Q95 | <0.05 | >0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| sample_fusion_gate/all | 7698 | 0.788256 | 0.478516 | 0.818359 | 0.986328 | 0.000000 | 0.153806 |
| sample_fusion_gate/000 | 3847 | 0.713128 | 0.431641 | 0.740234 | 0.900391 | 0.000000 | 0.011178 |
| sample_fusion_gate/010 | 1 | 0.799442 | 0.798828 | 0.798828 | 0.798828 | 0.000000 | 0.000000 |
| sample_fusion_gate/100 | 1 | 0.907312 | 0.908203 | 0.908203 | 0.908203 | 0.000000 | 0.000000 |
| sample_fusion_gate/111 | 3849 | 0.863311 | 0.572266 | 0.884766 | 0.990234 | 0.000000 | 0.296441 |
| sample_constraint_gate/all | 7698 | 0.435726 | 0.048828 | 0.048828 | 0.998047 | 0.000000 | 0.398285 |
| sample_constraint_gate/000 | 3847 | 0.051809 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000780 |
| sample_constraint_gate/010 | 1 | 0.050000 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000000 |
| sample_constraint_gate/100 | 1 | 0.050000 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000000 |
| sample_constraint_gate/111 | 3849 | 0.819645 | 0.048828 | 0.998047 | 0.998047 | 0.000000 | 0.795791 |

Quantiles use fixed bins of width 1/256. Constraint gates are relative weights, not activation probabilities.

| Supervision group | N | Raw loss | Weighted loss | Weight dispersion |
|---|---:|---:|---:|---:|
| aux_ph_bce | 7698 | 0.06797714452565327 | 0.00872459795608065 | 1.1415769104122588 |
| aux_pt_bce | 7698 | 0.3160148185161715 | 0.05475493428358074 | 1.1415769104122588 |
| hierarchy_positive | 3849 | 0.004112152567565206 | 0.0002760139335882399 | 0.20256973310403 |
| hierarchy_negative | 3848 | 0.00033916206726628234 | 0.00031815187080615215 | 0.3785066434285262 |
| pt_positive | 3849 | 0.044018389217247746 | 0.002737816640643597 | 0.20256973310403 |
| pt_negative | 3848 | 0.0005919726247682741 | 0.0005773868334659547 | 0.3790812510056769 |

Loss weights are normalized per evaluation batch and valid group; these diagnostics do not affect model selection.

## pht/test_unseen_triple: sample gates

| Gate / class | N | Mean | Q05 | Q50 | Q95 | <0.05 | >0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| sample_fusion_gate/all | 660 | 0.762098 | 0.439453 | 0.791016 | 0.927734 | 0.000000 | 0.022727 |
| sample_fusion_gate/000 | 1 | 0.782663 | 0.783203 | 0.783203 | 0.783203 | 0.000000 | 0.000000 |
| sample_fusion_gate/010 | 328 | 0.711198 | 0.353516 | 0.748047 | 0.939453 | 0.000000 | 0.036585 |
| sample_fusion_gate/100 | 1 | 0.750553 | 0.751953 | 0.751953 | 0.751953 | 0.000000 | 0.000000 |
| sample_fusion_gate/111 | 330 | 0.812662 | 0.658203 | 0.806641 | 0.923828 | 0.000000 | 0.009091 |
| sample_constraint_gate/all | 660 | 0.310050 | 0.048828 | 0.048828 | 0.998047 | 0.000000 | 0.172727 |
| sample_constraint_gate/000 | 1 | 0.050000 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000000 |
| sample_constraint_gate/010 | 328 | 0.275829 | 0.048828 | 0.048828 | 0.998047 | 0.000000 | 0.222561 |
| sample_constraint_gate/100 | 1 | 0.050000 | 0.048828 | 0.048828 | 0.048828 | 0.000000 | 0.000000 |
| sample_constraint_gate/111 | 330 | 0.345640 | 0.048828 | 0.275391 | 0.978516 | 0.000000 | 0.124242 |

Quantiles use fixed bins of width 1/256. Constraint gates are relative weights, not activation probabilities.

| Supervision group | N | Raw loss | Weighted loss | Weight dispersion |
|---|---:|---:|---:|---:|
| aux_ph_bce | 660 | 0.6336613832098065 | 0.5713228977087772 | 1.4177690043593898 |
| aux_pt_bce | 660 | 2.333087189992269 | 0.3886636596737486 | 1.4177690043593898 |
| hierarchy_positive | 330 | 8.496092292868222e-05 | 0.00011775898517843223 | 0.9083048314759226 |
| hierarchy_negative | 329 | 0.0010711838290276498 | 0.00022624133686934198 | 2.148942024149793 |
| pt_positive | 330 | 0.0012696870574445435 | 0.00025688188968960084 | 0.9083048314759226 |
| pt_negative | 2 | 0.0 | 0.0 | 0.0 |

Loss weights are normalized per evaluation batch and valid group; these diagnostics do not affect model selection.
