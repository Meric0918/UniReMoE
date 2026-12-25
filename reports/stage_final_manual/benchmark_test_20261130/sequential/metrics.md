# stage_final_manual_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_manual/seed_42/sequential_20261128_202606/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.826388 | 0.831246 | 0.528594 | 0.740741 | 0.126785 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.593750 | 0.535019 | 0.033278 | 0.415094 | 0.126785 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.941789 | 0.936667 | 0.754657 | 0.878661 | 0.126785 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.715828 | 0.788796 | 0.475438 | 0.640994 | 0.522324 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.753316 | 0.799075 | 0.447431 | 0.641315 | 0.522324 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.819463 | 0.838962 | 0.519198 | 0.696746 | 0.522324 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.992246 | 0.993268 | 0.879997 | 0.940986 | 0.000001 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.980885 | 0.982265 | 0.830975 | 0.911281 | 0.000001 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999115 | 0.999195 | 0.966767 | 0.983442 | 0.000001 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.823269 | 0.856310 | 0.487450 | 0.677536 | 0.000001 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.09569815925963591 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9735638027452974 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.0013726487036095577 | 0.00047235060390693484 |
| hierarchy | applicable | 19669 | 0.0013727184910264883 | 0.00047237461888501747 |
| hierarchy | positive | 9835 | 0.0007117437722419929 | 0.00036175303691434694 |
| hierarchy | negative | 9834 | 0.002033760423022168 | 0.0005830074497454554 |
| pt_implication | all | 19670 | 0.010574478901881037 | 0.005627664760729785 |
| pt_implication | applicable | 19669 | 0.010575016523463317 | 0.005627950879228983 |
| pt_implication | positive | 9835 | 0.0028469750889679717 | 0.0013567755507929299 |
| pt_implication | negative | 9834 | 0.018303843807199512 | 0.009899560535032168 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.04987955221765623 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.8788780280492988 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.0016999575010624734 | 0.0005112134872403513 |
| hierarchy | applicable | 14117 | 0.0016292413402280938 | 0.0004865885780661663 |
| hierarchy | positive | 7059 | 0.002266610001416631 | 0.0006047097342026811 |
| hierarchy | negative | 7058 | 0.0009917823746103712 | 0.00036845068614669056 |
| pt_implication | all | 14118 | 0.040515653775322284 | 0.018146791861492467 |
| pt_implication | applicable | 14117 | 0.040518523765672596 | 0.01814807731816609 |
| pt_implication | positive | 7059 | 0.07734806629834254 | 0.03479308940060482 |
| pt_implication | negative | 7058 | 0.0036837631056956645 | 0.001500706917211887 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.028593709383935535 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.995323460639127 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.0012990387113535984 | 0.00031757683221712445 |
| hierarchy | applicable | 7697 | 0.0012992074834351046 | 0.0003176180920368227 |
| hierarchy | positive | 3849 | 0.0020784619381657575 | 0.0005341785488793931 |
| hierarchy | negative | 3848 | 0.0005197505197505198 | 0.0001010013564892516 |
| pt_implication | all | 7698 | 0.05858664588204728 | 0.01964359318244249 |
| pt_implication | applicable | 7697 | 0.058594257502923214 | 0.019646145292768907 |
| pt_implication | positive | 3849 | 0.11587425305274097 | 0.038736777287630364 |
| pt_implication | negative | 3848 | 0.0012993762993762994 | 0.000550552114956623 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.10670731707317073 |
| 100 | 1 | 0.0 |
| 111 | 330 | 0.5666666666666667 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.0015151515151515152 | 0.0009066079331166816 |
| hierarchy | applicable | 659 | 0.0015174506828528073 | 0.0009079836659438693 |
| hierarchy | positive | 330 | 0.0 | 0.0 |
| hierarchy | negative | 329 | 0.00303951367781155 | 0.0018187271606596043 |
| pt_implication | all | 660 | 0.016666666666666666 | 0.006783651390754985 |
| pt_implication | applicable | 332 | 0.02108433734939759 | 0.009656387419406191 |
| pt_implication | positive | 330 | 0.021212121212121213 | 0.009714910979523804 |
| pt_implication | negative | 2 | 0.0 | 0.0 |
