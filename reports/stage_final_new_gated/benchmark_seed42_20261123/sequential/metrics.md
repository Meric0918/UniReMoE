# stage_final_new_gated_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_new_gated/seed_42/sequential_20261123_004754/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.854836 | 0.853615 | 0.575980 | 0.780260 | 0.087564 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.717285 | 0.649320 | 0.099834 | 0.452830 | 0.087564 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.946266 | 0.941259 | 0.754087 | 0.880824 | 0.087564 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.772455 | 0.833562 | 0.563555 | 0.723212 | 0.664540 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.797046 | 0.837952 | 0.515057 | 0.692962 | 0.664540 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.867417 | 0.879314 | 0.619878 | 0.792926 | 0.664540 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.895882 | 0.776528 | 0.250119 | 0.434256 | 0.000062 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.985263 | 0.986415 | 0.858871 | 0.927444 | 0.000062 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999578 | 0.999597 | 0.972670 | 0.986372 | 0.000062 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.882291 | 0.888585 | 0.524953 | 0.676749 | 0.000062 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.10424082172277026 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.30625317742755465 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 19669 | 0.002389547002897961 | 0.0010038102748254763 |
| hierarchy | positive | 9835 | 0.0005083884087442806 | 0.00018434917254077037 |
| hierarchy | negative | 9834 | 0.004270896888346553 | 0.0018233547064880845 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.04902933257758254 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9072106530670067 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 14117 | 0.0029751363604165193 | 0.0010156845203276568 |
| hierarchy | positive | 7059 | 0.0029749256268593286 | 0.0006282017240782338 |
| hierarchy | negative | 7058 | 0.0029753471238311135 | 0.0014032222163781933 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.023914738757473356 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9966224993504806 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 7697 | 0.0029881772119007407 | 0.0006491154293118661 |
| hierarchy | positive | 3849 | 0.005715770329955833 | 0.0012666371828293549 |
| hierarchy | negative | 3848 | 0.0002598752598752599 | 3.14331971682035e-05 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.057926829268292686 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.5424242424242425 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | applicable | 659 | 0.006069802731411229 | 0.0017575039736055999 |
| hierarchy | positive | 330 | 0.0030303030303030303 | 0.00045173713655182813 |
| hierarchy | negative | 329 | 0.00911854103343465 | 0.0030672397068206296 |
