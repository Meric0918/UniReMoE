# stage_final_PT_consis_diff_double_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_PT_consis_diff_double/seed_42/two_stage_sequential_FGM_20261213_024609/phase2/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.857721 | 0.845480 | 0.576622 | 0.784937 | 0.156105 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.572754 | 0.583083 | -0.032026 | 0.421053 | 0.156105 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.957741 | 0.956973 | 0.781352 | 0.893937 | 0.156105 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.691103 | 0.781982 | 0.476759 | 0.650182 | 0.525734 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.711559 | 0.772590 | 0.421947 | 0.605373 | 0.525734 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.792494 | 0.827135 | 0.550240 | 0.730426 | 0.525734 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.894056 | 0.797132 | 0.727577 | 0.866172 | 0.009708 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.992529 | 0.992038 | 0.890584 | 0.943887 | 0.009708 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999448 | 0.999456 | 0.977428 | 0.988744 | 0.009708 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.565950 | 0.692962 | 0.394297 | 0.632143 | 0.009708 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.15651378012813993 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.8834773767158108 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 19670 | 0.004117946110828673 | 0.0005045869687335859 | 0.0029486527707168276 |
| hierarchy | applicable | 19669 | 0.0041181554730794654 | 0.0005046126226544122 | 0.0029488026844272713 |
| hierarchy | positive | 9835 | 0.0009150991357397051 | 0.0001082692479020639 | 0.0006100660904931368 |
| hierarchy | negative | 9834 | 0.007321537522879805 | 0.0009009963007802354 | 0.0052877770998576365 |
| pt_implication | all | 19670 | 0.029486527707168277 | 0.005915072733673636 | 0.03309608540925267 |
| pt_implication | applicable | 19669 | 0.029488026844272715 | 0.005915373464403906 | 0.03309776806141644 |
| pt_implication | positive | 9835 | 0.0006100660904931368 | 9.101317351732268e-05 | 0.0007117437722419929 |
| pt_implication | negative | 9834 | 0.058368924140736224 | 0.011740326022962941 | 0.0654870856213138 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.035709224883094796 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9257685224536053 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 14118 | 0.0029749256268593286 | 0.0006035735537540123 | 0.0024791046890494405 |
| hierarchy | applicable | 14117 | 0.0029751363604165193 | 0.0006036163088403446 | 0.002479280300347099 |
| hierarchy | positive | 7059 | 0.002833262501770789 | 0.0007339413427550017 | 0.0024082731265051708 |
| hierarchy | negative | 7058 | 0.0031170303202040237 | 0.00047327281005831514 | 0.0025502975347123833 |
| pt_implication | all | 14118 | 0.07975633942484771 | 0.019577968799904335 | 0.08931860036832412 |
| pt_implication | applicable | 14117 | 0.07976198909116668 | 0.01957935563625766 | 0.08932492739250548 |
| pt_implication | positive | 7059 | 0.1497379232185862 | 0.036705287426191 | 0.16772914010483073 |
| pt_implication | negative | 7058 | 0.009776140549730802 | 0.002450997389567455 | 0.010909606120714083 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.015076683129711464 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9927253832164199 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 7698 | 0.006495193556767992 | 0.0005868909976457962 | 0.0033775006495193557 |
| hierarchy | applicable | 7697 | 0.006496037417175523 | 0.0005869672469634065 | 0.003377939456931272 |
| hierarchy | positive | 3849 | 0.011431540659911666 | 0.0009506335542492509 | 0.005455962587685113 |
| hierarchy | negative | 3848 | 0.0015592515592515593 | 0.00022320643180144832 | 0.0012993762993762994 |
| pt_implication | all | 7698 | 0.09158222915042868 | 0.01992575783523619 | 0.11483502208365809 |
| pt_implication | applicable | 7697 | 0.09159412758217488 | 0.01992834660460546 | 0.11484994153566325 |
| pt_implication | positive | 3849 | 0.18056638087815016 | 0.03923193890333991 | 0.22655235126006756 |
| pt_implication | negative | 3848 | 0.002598752598752599 | 0.0006197377798058434 | 0.0031185031185031187 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.16158536585365854 |
| 100 | 1 | 0.0 |
| 111 | 330 | 0.5363636363636364 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 660 | 0.08787878787878788 | 0.017742259569014564 | 0.08636363636363636 |
| hierarchy | applicable | 659 | 0.08801213960546282 | 0.017769182572912916 | 0.08649468892261002 |
| hierarchy | positive | 330 | 0.1393939393939394 | 0.018604520776055077 | 0.1393939393939394 |
| hierarchy | negative | 329 | 0.0364741641337386 | 0.016931305347876707 | 0.03343465045592705 |
| pt_implication | all | 660 | 0.01818181818181818 | 0.002731465743007985 | 0.02878787878787879 |
| pt_implication | applicable | 332 | 0.0 | 0.0 | 0.0030120481927710845 |
| pt_implication | positive | 330 | 0.0 | 0.0 | 0.0030303030303030303 |
| pt_implication | negative | 2 | 0.0 | 0.0 | 0.0 |

## Consistency weights

| Constraint | Learned weight | After warmup/ramp | Learned margin |
|---|---:|---:|---:|
| hierarchy | 0.06250000 | 0.00000000 | 0.03000000 |
| pt_implication | 0.03750000 | 0.00000000 | 0.07000000 |
