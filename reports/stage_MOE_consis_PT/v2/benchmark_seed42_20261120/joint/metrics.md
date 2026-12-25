# stage_MOE_consis_PT_v2 evaluation

Checkpoint: `trained_model/PLM_Stage_MOE_consis_PT/v2/seed_42/joint_20261119_154006/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.862877 | 0.836881 | 0.558961 | 0.755417 | 0.2814056 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.632812 | 0.580302 | 0.110657 | 0.382979 | 0.2814056 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.966765 | 0.964968 | 0.819326 | 0.911622 | 0.2814056 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.695931 | 0.795482 | 0.517246 | 0.696338 | 0.53728414 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.690395 | 0.739805 | 0.332591 | 0.522020 | 0.53728414 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.912637 | 0.910801 | 0.669742 | 0.835088 | 0.53728414 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.750804 | 0.617315 | -0.069602 | 0.228180 | 3.2241864e-08 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.993874 | 0.993415 | 0.938830 | 0.969613 | 3.2241864e-08 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999473 | 0.999487 | 0.961577 | 0.980838 | 3.2241864e-08 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.847599 | 0.841259 | 0.369154 | 0.633218 | 3.2241864e-08 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.2096003254347605 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.15577020843924758 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.015912557193695984 | 0.006481948422280079 |
| hierarchy | applicable | 19669 | 0.01591336621078855 | 0.006482277973778493 |
| hierarchy | positive | 9835 | 0.01891204880528724 | 0.008035114023935818 |
| hierarchy | negative | 9834 | 0.012914378686190766 | 0.004929284018796024 |
| pt_implication | all | 19670 | 0.019318759532282664 | 0.010293495921585077 |
| pt_implication | applicable | 19669 | 0.019319741725557983 | 0.010294019257592072 |
| pt_implication | positive | 9835 | 0.0020335536349771225 | 0.0009794465985374517 |
| pt_implication | negative | 9834 | 0.036607687614399025 | 0.01960953909710828 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.05427235369137027 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9922085281201304 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.007366482504604052 | 0.0015456983049921158 |
| hierarchy | applicable | 14117 | 0.00736700432103138 | 0.0015458077969737686 |
| hierarchy | positive | 7059 | 0.011049723756906077 | 0.0016553932768433215 |
| hierarchy | negative | 7058 | 0.0036837631056956645 | 0.001436206790683156 |
| pt_implication | all | 14118 | 0.12678849695424282 | 0.06980067081585639 |
| pt_implication | applicable | 14117 | 0.12679747821775164 | 0.06980561525665939 |
| pt_implication | positive | 7059 | 0.2445105539028191 | 0.13466075753393017 |
| pt_implication | negative | 7058 | 0.009067724567866252 | 0.00494128409552915 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.03613205094879127 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9974019225772928 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.007274616783580151 | 0.0020174149223490764 |
| hierarchy | applicable | 7697 | 0.007275561907236586 | 0.0020176770264055074 |
| hierarchy | positive | 3849 | 0.013250194855806703 | 0.0033733784916277604 |
| hierarchy | negative | 3848 | 0.0012993762993762994 | 0.0006616232479126687 |
| pt_implication | all | 7698 | 0.09301117173291765 | 0.02854539341221469 |
| pt_implication | applicable | 7697 | 0.09302325581395349 | 0.028549102051088567 |
| pt_implication | positive | 3849 | 0.1836840737853988 | 0.0559460853447844 |
| pt_implication | negative | 3848 | 0.002338877338877339 | 0.0011449989592395105 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.1951219512195122 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.5545454545454546 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.2106060606060606 | 0.12299417466038136 |
| hierarchy | applicable | 659 | 0.2109256449165402 | 0.12318081225470667 |
| hierarchy | positive | 330 | 0.38181818181818183 | 0.2382247847499275 |
| hierarchy | negative | 329 | 0.03951367781155015 | 0.007787162031536768 |
| pt_implication | all | 660 | 0.021212121212121213 | 0.010705200723869811 |
| pt_implication | applicable | 332 | 0.015060240963855422 | 0.004608172160315226 |
| pt_implication | positive | 330 | 0.012121212121212121 | 0.002461305134224169 |
| pt_implication | negative | 2 | 0.5 | 0.35884123146533964 |
