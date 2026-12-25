# stage_final_gated_task_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_gated_task/seed_42/joint_20261123_215432/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.793703 | 0.792635 | 0.455745 | 0.672533 | 0.394201 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.632812 | 0.587319 | 0.075593 | 0.347826 | 0.394201 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.968171 | 0.965568 | 0.822021 | 0.912836 | 0.394201 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.754805 | 0.820840 | 0.539575 | 0.704851 | 0.518912 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.719947 | 0.751607 | 0.328949 | 0.487606 | 0.518912 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.907845 | 0.905706 | 0.652532 | 0.827367 | 0.518912 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.959914 | 0.888103 | 0.849761 | 0.926419 | 0.000001 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.993292 | 0.992312 | 0.919652 | 0.960255 | 0.000001 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999111 | 0.999155 | 0.955842 | 0.978022 | 0.000001 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.890680 | 0.898846 | 0.489263 | 0.703259 | 0.000001 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.1282416353096715 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9735638027452974 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.1411286222674123 | 0.01730731950622597 |
| hierarchy | applicable | 19669 | 0.14113579744776045 | 0.01730819943502287 |
| hierarchy | positive | 9835 | 0.26842907981698017 | 0.03189489830566691 |
| hierarchy | negative | 9834 | 0.013829570876550743 | 0.002720017271835744 |
| pt_implication | all | 19670 | 0.015149974580579562 | 0.009376275250858613 |
| pt_implication | applicable | 19669 | 0.015150744826884947 | 0.009376751954059124 |
| pt_implication | positive | 9835 | 0.0012201321809862736 | 0.000543913032194807 |
| pt_implication | negative | 9834 | 0.029082774049217 | 0.01821048906983456 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.06164092390534221 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9805921518628701 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.012324691882702932 | 0.0018388758936612156 |
| hierarchy | applicable | 14117 | 0.012325564921725578 | 0.0018390061533405853 |
| hierarchy | positive | 7059 | 0.021532795013457996 | 0.002390064396421158 |
| hierarchy | negative | 7058 | 0.0031170303202040237 | 0.0012878698345667478 |
| pt_implication | all | 14118 | 0.15710440572319026 | 0.04945176805339547 |
| pt_implication | applicable | 14117 | 0.15711553446199616 | 0.049455271047519817 |
| pt_implication | positive | 7059 | 0.3058506870661567 | 0.09346233893872762 |
| pt_implication | negative | 7058 | 0.0083593085860017 | 0.00544196809426934 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.038471536262022356 |
| 010 | 1 | 1.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9942842296700442 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.019875292283710055 | 0.0026626891255471553 |
| hierarchy | applicable | 7697 | 0.0198778744965571 | 0.0026630350641109525 |
| hierarchy | positive | 3849 | 0.03819173811379579 | 0.004560321515629758 |
| hierarchy | negative | 3848 | 0.0015592515592515593 | 0.0007652555547825017 |
| pt_implication | all | 7698 | 0.13548973759418032 | 0.03118316145755524 |
| pt_implication | applicable | 7697 | 0.13550734052228142 | 0.031187212797227522 |
| pt_implication | positive | 3849 | 0.2683813977656534 | 0.06054240158979388 |
| pt_implication | negative | 3848 | 0.002598752598752599 | 0.0018243953173451531 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.14329268292682926 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.6212121212121212 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.2833333333333333 | 0.25662471224677313 |
| hierarchy | applicable | 659 | 0.283763277693475 | 0.2570141275916089 |
| hierarchy | positive | 330 | 0.5424242424242425 | 0.49416070715122046 |
| hierarchy | negative | 329 | 0.0243161094224924 | 0.019146737759780017 |
| pt_implication | all | 660 | 0.025757575757575757 | 0.007757638543844225 |
| pt_implication | applicable | 332 | 0.0391566265060241 | 0.009978527804634657 |
| pt_implication | positive | 330 | 0.03939393939393939 | 0.010039003730723351 |
| pt_implication | negative | 2 | 0.0 | 0.0 |

## Task gates

| Head | Expert residual | Supervision |
|---|---:|---:|
| ph | 0.880713 | 0.050000 |
| pt | 0.822683 | 0.050000 |
| pht | 0.841772 | 2.900000 |

## Residue fusion gate

| Dataset | Residues | Mean β | SD β |
|---|---:|---:|---:|
| pht/test_unseen_hla | 179272 | 0.495978 | 0.302702 |
| pht/test_unseen_peptide | 130893 | 0.643558 | 0.402994 |
| pht/test_unseen_tcr | 71112 | 0.628024 | 0.391401 |
| pht/test_unseen_triple | 6030 | 0.522612 | 0.389778 |
