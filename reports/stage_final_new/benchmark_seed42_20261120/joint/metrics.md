# stage_final_new_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_new/seed_42/joint_20261119_164227/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.832105 | 0.792800 | 0.411309 | 0.617481 | 0.446736 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.666992 | 0.614892 | 0.038837 | 0.311111 | 0.446736 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.964454 | 0.962605 | 0.812537 | 0.907979 | 0.446736 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.717257 | 0.809580 | 0.538058 | 0.720361 | 0.499638 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.743304 | 0.782507 | 0.379889 | 0.605860 | 0.499638 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.912625 | 0.910461 | 0.663968 | 0.838083 | 0.499638 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.796224 | 0.644993 | -0.135672 | 0.035224 | 0.000732 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.985409 | 0.984283 | 0.845535 | 0.919247 | 0.000732 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999171 | 0.999180 | 0.967993 | 0.984058 | 0.000732 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.917815 | 0.912259 | 0.556262 | 0.688337 | 0.000732 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.07759585070680362 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.019318759532282664 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 19669 | 0.00711779958310031 | 0.0017542456989281436 |
| hierarchy | positive | 9835 | 0.0013218098627351296 | 0.0004382863783206077 |
| hierarchy | negative | 9834 | 0.012914378686190766 | 0.003070338836834904 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.045486750743942185 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.8893610993058507 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 14117 | 0.008571226181199971 | 0.0021941186567487245 |
| hierarchy | positive | 7059 | 0.012324691882702932 | 0.0024789449868332925 |
| hierarchy | negative | 7058 | 0.004817228676678946 | 0.0019092519715593018 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.026254224070704445 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9942842296700442 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 7697 | 0.020007795244900612 | 0.004077951475151227 |
| hierarchy | positive | 3849 | 0.03689269940244219 | 0.00657947212264083 |
| hierarchy | negative | 3848 | 0.0031185031185031187 | 0.0015757807443332775 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.039634146341463415 |
| 100 | 1 | 0.0 |
| 111 | 330 | 0.5454545454545454 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 659 | 0.22003034901365706 | 0.15206558287867325 |
| hierarchy | positive | 330 | 0.43636363636363634 | 0.3020114106752664 |
| hierarchy | negative | 329 | 0.00303951367781155 | 0.0016639926875615916 |
