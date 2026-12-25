# stage_final_manual_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_manual/seed_42/joint_20261128_201915/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.872614 | 0.855831 | 0.609153 | 0.796560 | 0.322526 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.586426 | 0.578829 | 0.099834 | 0.452830 | 0.322526 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.964005 | 0.960425 | 0.820687 | 0.912230 | 0.322526 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.770467 | 0.832550 | 0.544530 | 0.730363 | 0.495545 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.771976 | 0.806459 | 0.430513 | 0.635008 | 0.495545 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.910059 | 0.907689 | 0.665569 | 0.833280 | 0.495545 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.928024 | 0.826734 | 0.830679 | 0.917283 | 0.000002 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.986584 | 0.985496 | 0.848959 | 0.921936 | 0.000002 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999139 | 0.999153 | 0.966001 | 0.983055 | 0.000002 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.698756 | 0.763337 | 0.354382 | 0.622609 | 0.000002 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.12397030407810435 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9522114895780376 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.010523640061006609 | 0.0032195311161401607 |
| hierarchy | applicable | 19669 | 0.010524175097869744 | 0.0032196948016918483 |
| hierarchy | positive | 9835 | 0.0022369089984748346 | 0.0005413649851860159 |
| hierarchy | negative | 9834 | 0.018812283912955054 | 0.0058982969722567065 |
| pt_implication | all | 19670 | 0.023945094051855617 | 0.014315748126250942 |
| pt_implication | applicable | 19669 | 0.023946311454573186 | 0.014316475959294118 |
| pt_implication | positive | 9835 | 0.003863751906456533 | 0.002192271031651419 |
| pt_implication | negative | 9834 | 0.044030913158429934 | 0.026441913773343984 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.05044636531103869 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.8984275393115172 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.005595693440997309 | 0.0017046959678081086 |
| hierarchy | applicable | 14117 | 0.005596089820783453 | 0.0017048167226404248 |
| hierarchy | positive | 7059 | 0.006941493129338433 | 0.0014764024416004003 |
| hierarchy | negative | 7058 | 0.004250495891187305 | 0.0019332633661458866 |
| pt_implication | all | 14118 | 0.05468196628417623 | 0.026866594585690295 |
| pt_implication | applicable | 14117 | 0.054685839767656015 | 0.02686849772336726 |
| pt_implication | positive | 7059 | 0.09774755631109222 | 0.04625611883857684 |
| pt_implication | negative | 7058 | 0.011618022102578634 | 0.00747812970802817 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.021055367819079802 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9872694206287347 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.00779423226812159 | 0.002426937953698443 |
| hierarchy | applicable | 7697 | 0.0077952449006106275 | 0.002427253263293571 |
| hierarchy | positive | 3849 | 0.013250194855806703 | 0.0041218403250629365 |
| hierarchy | negative | 3848 | 0.002338877338877339 | 0.0007322258202711473 |
| pt_implication | all | 7698 | 0.10924915562483763 | 0.0275647081748582 |
| pt_implication | applicable | 7697 | 0.10926334935689229 | 0.027568289402372152 |
| pt_implication | positive | 3849 | 0.2153806183424266 | 0.0535605946076456 |
| pt_implication | negative | 3848 | 0.0031185031185031187 | 0.001569229440028797 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.19817073170731708 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.5424242424242425 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.28939393939393937 | 0.0593356763341493 |
| hierarchy | applicable | 659 | 0.2898330804248862 | 0.05942571529672009 |
| hierarchy | positive | 330 | 0.5424242424242425 | 0.09893385764324282 |
| hierarchy | negative | 329 | 0.0364741641337386 | 0.019797487411149825 |
| pt_implication | all | 660 | 0.016666666666666666 | 0.00870904040946202 |
| pt_implication | applicable | 332 | 0.006024096385542169 | 0.0034173879458243585 |
| pt_implication | positive | 330 | 0.0030303030303030303 | 0.0013383903647914079 |
| pt_implication | negative | 2 | 0.5 | 0.34645198881626127 |
