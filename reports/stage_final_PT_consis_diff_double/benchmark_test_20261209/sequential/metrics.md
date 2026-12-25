# stage_final_PT_consis_diff_double_v1 evaluation

Checkpoint: `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_PT_consis_diff_double/seed_42/sequential_20261207_210741/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.867307 | 0.856046 | 0.559186 | 0.751611 | 0.090093 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.703125 | 0.673005 | 0.258199 | 0.468085 | 0.090093 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.944374 | 0.942251 | 0.761952 | 0.882486 | 0.090093 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.758232 | 0.811353 | 0.498089 | 0.673552 | 0.585101 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.725809 | 0.788453 | 0.449082 | 0.642992 | 0.585101 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.820889 | 0.838512 | 0.529103 | 0.712335 | 0.585101 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.994881 | 0.995410 | 0.894178 | 0.947655 | 0.000000 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.994750 | 0.994685 | 0.926774 | 0.963481 | 0.000000 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999330 | 0.999452 | 0.974506 | 0.987277 | 0.000000 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.804844 | 0.847079 | 0.456405 | 0.658182 | 0.000000 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.09874911013932676 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.989425521098119 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 19670 | 0.4695475343162176 | 0.017440825999358235 | 0.469242501270971 |
| hierarchy | applicable | 19669 | 0.4695714067822462 | 0.01744171271581557 | 0.46926635822868473 |
| hierarchy | positive | 9835 | 0.9374682257244534 | 0.03448408810550047 | 0.9371631926792069 |
| hierarchy | negative | 9834 | 0.0016270083384177345 | 0.0003976043207015801 | 0.0013219442749644091 |
| pt_implication | all | 19670 | 0.009506863243518049 | 0.005673973865050324 | 0.009913573970513472 |
| pt_implication | applicable | 19669 | 0.00950734658599827 | 0.005674262337970404 | 0.00991407799074686 |
| pt_implication | positive | 9835 | 0.0007117437722419929 | 0.00022224721787132825 | 0.0009150991357397051 |
| pt_implication | negative | 9834 | 0.018303843807199512 | 0.011126831862698328 | 0.018913971934106162 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.03925180671673516 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.966142513103839 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 14118 | 0.003329083439580677 | 0.002686038087776535 | 0.0032582518770364072 |
| hierarchy | applicable | 14117 | 0.0033293192604661047 | 0.0026862283575284497 | 0.0032584826804561875 |
| hierarchy | positive | 7059 | 0.005949851253718657 | 0.004860480181047729 | 0.0058081881286301176 |
| hierarchy | negative | 7058 | 0.0007084159818645508 | 0.0005116684790610946 | 0.0007084159818645508 |
| pt_implication | all | 14118 | 0.027836804079898 | 0.01266486851986585 | 0.029465930018416207 |
| pt_implication | applicable | 14117 | 0.02783877594389743 | 0.012665765655838072 | 0.02946801728412552 |
| pt_implication | positive | 7059 | 0.051423714407139824 | 0.023302350138522863 | 0.05439864003399915 |
| pt_implication | negative | 7058 | 0.004250495891187305 | 0.0020276741478652857 | 0.004533862283933126 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.02339485313231089 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9979215380618343 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 7698 | 0.003247596778383996 | 0.0005457843045921109 | 0.002338269680436477 |
| hierarchy | applicable | 7697 | 0.0032480187085877615 | 0.0005458552132973977 | 0.0023385734701831884 |
| hierarchy | positive | 3849 | 0.0059755780722265525 | 0.0009430971667586704 | 0.004416731618602235 |
| hierarchy | negative | 3848 | 0.0005197505197505198 | 0.00014851002648023584 | 0.0002598752598752599 |
| pt_implication | all | 7698 | 0.04416731618602234 | 0.015154993515917287 | 0.050272798129384254 |
| pt_implication | applicable | 7697 | 0.044173054436793556 | 0.015156962464016014 | 0.05027932960893855 |
| pt_implication | positive | 3849 | 0.08677578591842038 | 0.029284608709832113 | 0.0989867498051442 |
| pt_implication | negative | 3848 | 0.0015592515592515593 | 0.0010256447924603587 | 0.0015592515592515593 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.11890243902439024 |
| 100 | 1 | 0.0 |
| 111 | 330 | 0.5484848484848485 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 660 | 0.0803030303030303 | 0.037079390210855975 | 0.07878787878787878 |
| hierarchy | applicable | 659 | 0.08042488619119878 | 0.037135656356851204 | 0.07890743550834597 |
| hierarchy | positive | 330 | 0.14242424242424243 | 0.06328574314036152 | 0.14242424242424243 |
| hierarchy | negative | 329 | 0.0182370820668693 | 0.010906086026886447 | 0.015197568389057751 |
| pt_implication | all | 660 | 0.0 | 0.0 | 0.0 |
| pt_implication | applicable | 332 | 0.0 | 0.0 | 0.0 |
| pt_implication | positive | 330 | 0.0 | 0.0 | 0.0 |
| pt_implication | negative | 2 | 0.0 | 0.0 | 0.0 |

## Consistency weights

| Constraint | Learned weight | After warmup/ramp | Learned margin |
|---|---:|---:|---:|
| hierarchy | 0.06256802 | 0.06256802 | 0.03007264 |
| pt_implication | 0.03743199 | 0.03743199 | 0.07011624 |
