# stage_final_PT_consis_diff_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_PT_consis_diff/seed_42/sequential_20261207_204634/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.858558 | 0.825757 | 0.517456 | 0.724035 | 0.085099 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.645020 | 0.589900 | 0.110657 | 0.382979 | 0.085099 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.948351 | 0.943970 | 0.771062 | 0.888292 | 0.085099 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.729133 | 0.780102 | 0.421596 | 0.616900 | 0.511473 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.741899 | 0.784523 | 0.421406 | 0.631292 | 0.511473 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.782975 | 0.816100 | 0.503560 | 0.693405 | 0.511473 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.720850 | 0.582492 | -0.075258 | 0.099463 | 0.000001 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.991081 | 0.990860 | 0.883327 | 0.940669 | 0.000001 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999357 | 0.999390 | 0.976713 | 0.988390 | 0.000001 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.807498 | 0.832265 | 0.507723 | 0.667925 | 0.000001 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.09773212651276314 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.057447890188103715 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.0033045246568378242 | 0.0013203606593897707 |
| hierarchy | applicable | 19669 | 0.003304692663582287 | 0.0013204277884079918 |
| hierarchy | positive | 9835 | 0.003863751906456533 | 0.001450103420440351 |
| hierarchy | negative | 9834 | 0.002745576571079927 | 0.0011907389699172212 |
| pt_implication | all | 19670 | 0.012658871377732587 | 0.008174909167630081 |
| pt_implication | applicable | 19669 | 0.012659514972799837 | 0.008175324791666261 |
| pt_implication | positive | 9835 | 0.0005083884087442806 | 0.0002817149355015175 |
| pt_implication | negative | 9834 | 0.02481187716087045 | 0.01606973733339702 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.04449482783052289 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9276101430797563 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.0035415781272134864 | 0.0011657090941019693 |
| hierarchy | applicable | 14117 | 0.003541829000495856 | 0.001165791668947482 |
| hierarchy | positive | 7059 | 0.004674883127921802 | 0.0014293149870428892 |
| hierarchy | negative | 7058 | 0.002408614338339473 | 0.0009022310140260508 |
| pt_implication | all | 14118 | 0.037469896585918684 | 0.017157549049207972 |
| pt_implication | applicable | 14117 | 0.037472550825246156 | 0.017158764431303968 |
| pt_implication | positive | 7059 | 0.0657316900410823 | 0.029315124534055485 |
| pt_implication | negative | 7058 | 0.00920940776423916 | 0.005000681976596941 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.018455939693267483 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.995323460639127 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.0019485580670303975 | 0.00034937478658068373 |
| hierarchy | applicable | 7697 | 0.0019488112251526569 | 0.00034942017761440867 |
| hierarchy | positive | 3849 | 0.0033775006495193557 | 0.000594273878943304 |
| hierarchy | negative | 3848 | 0.0005197505197505198 | 0.00010450284486624903 |
| pt_implication | all | 7698 | 0.05689789555728761 | 0.019324058344394043 |
| pt_implication | applicable | 7697 | 0.05690528777445758 | 0.01932656894051518 |
| pt_implication | positive | 3849 | 0.11067809820732658 | 0.036629149567513605 |
| pt_implication | negative | 3848 | 0.0031185031185031187 | 0.002019491800879857 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.06707317073170732 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.5363636363636364 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.21666666666666667 | 0.037464859872645334 |
| hierarchy | applicable | 659 | 0.21699544764795145 | 0.037521710949842066 |
| hierarchy | positive | 330 | 0.41818181818181815 | 0.06466827932425942 |
| hierarchy | negative | 329 | 0.015197568389057751 | 0.010292630209545054 |
| pt_implication | all | 660 | 0.0030303030303030303 | 0.0013285110519923777 |
| pt_implication | applicable | 332 | 0.0 | 0.0 |
| pt_implication | positive | 330 | 0.0 | 0.0 |
| pt_implication | negative | 2 | 0.0 | 0.0 |

## Consistency weights

Margin: 0.05

| Constraint | Learned weight | After warmup/ramp |
|---|---:|---:|
| hierarchy | 0.05004916 | 0.05004916 |
| pt_implication | 0.02995084 | 0.02995084 |
