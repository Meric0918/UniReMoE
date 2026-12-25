# stage_MOE_consis_PT_v1 evaluation

Checkpoint: `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_MOE_consis_PT/seed_42/sequential_20261118_163907/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.839711 | 0.823823 | 0.521393 | 0.746174 | 0.103749 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.683105 | 0.608721 | 0.202260 | 0.500000 | 0.103749 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.933857 | 0.931602 | 0.727569 | 0.865184 | 0.103749 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.712755 | 0.767188 | 0.358413 | 0.508755 | 0.563618 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.692025 | 0.723922 | 0.276669 | 0.479062 | 0.563618 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.835986 | 0.853047 | 0.559923 | 0.744050 | 0.563618 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.829363 | 0.692217 | 0.714834 | 0.862368 | 0.000008 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.988234 | 0.988675 | 0.870055 | 0.932615 | 0.000008 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999301 | 0.999384 | 0.973986 | 0.987020 | 0.000008 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.873411 | 0.827443 | 0.431433 | 0.683333 | 0.000008 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.19220990542052274 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9037112353838332 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.005185561769191663 | 0.0020850234165627674 |
| hierarchy | applicable | 19669 | 0.005185825410544511 | 0.0020851294221256615 |
| hierarchy | positive | 9835 | 0.000813421453990849 | 0.00022541353114453072 |
| hierarchy | negative | 9834 | 0.009558673988204189 | 0.003945034423935646 |
| pt_implication | all | 19670 | 0.035790543975597354 | 0.013170394192834096 |
| pt_implication | applicable | 19669 | 0.03579236361787585 | 0.013171063794450488 |
| pt_implication | positive | 9835 | 0.0014234875444839859 | 0.0006530749600856028 |
| pt_implication | negative | 9834 | 0.0701647345942648 | 0.025690325558328748 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.038826696896698314 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9077773055673608 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.00517070406573169 | 0.0013316456273212026 |
| hierarchy | applicable | 14117 | 0.00517107034072395 | 0.0013317399565432272 |
| hierarchy | positive | 7059 | 0.008074798130046749 | 0.0015046760746965761 |
| hierarchy | negative | 7058 | 0.002266931141966563 | 0.0011587793362478932 |
| pt_implication | all | 14118 | 0.06197761722623601 | 0.02022223610777936 |
| pt_implication | applicable | 14117 | 0.06198200750867748 | 0.020223668581825387 |
| pt_implication | positive | 7059 | 0.11503045757189403 | 0.03687300857341566 |
| pt_implication | negative | 7058 | 0.00892604137149334 | 0.0035719696585277028 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.023654795944892122 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9976617303195635 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.0045466354897375945 | 0.0009809671587028062 |
| hierarchy | applicable | 7697 | 0.004547226192022866 | 0.0009810946066901652 |
| hierarchy | positive | 3849 | 0.006755001299038711 | 0.0012365775187198583 |
| hierarchy | negative | 3848 | 0.002338877338877339 | 0.0007255453009723144 |
| pt_implication | all | 7698 | 0.07677318784099767 | 0.019088373732833102 |
| pt_implication | applicable | 7697 | 0.07678316227101468 | 0.019090853708633133 |
| pt_implication | positive | 3849 | 0.14990906729020526 | 0.03683469604314229 |
| pt_implication | negative | 3848 | 0.0036382536382536385 | 0.0013424001884861636 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.1951219512195122 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.6212121212121212 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.00909090909090909 | 0.006723869135885528 |
| hierarchy | applicable | 659 | 0.009104704097116844 | 0.006734072275697191 |
| hierarchy | positive | 330 | 0.0 | 0.0 |
| hierarchy | negative | 329 | 0.0182370820668693 | 0.013488612856183734 |
| pt_implication | all | 660 | 0.03333333333333333 | 0.01369544422959514 |
| pt_implication | applicable | 332 | 0.012048192771084338 | 0.005624128009630254 |
| pt_implication | positive | 330 | 0.00909090909090909 | 0.004012113297075936 |
| pt_implication | negative | 2 | 0.5 | 0.2716065555810928 |
