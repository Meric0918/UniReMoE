# stage_final_PT_consis_diff_double_v1 evaluation

Checkpoint: `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_PT_consis_diff_double/seed_42/two_stage_sequential_20261209_144914/phase2/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.871156 | 0.864783 | 0.597286 | 0.792640 | 0.071591 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.592285 | 0.623736 | 0.106132 | 0.408163 | 0.071591 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.954346 | 0.948210 | 0.786143 | 0.895938 | 0.071591 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.723117 | 0.797241 | 0.509265 | 0.659852 | 0.700075 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.765415 | 0.814457 | 0.484109 | 0.658454 | 0.700075 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.810385 | 0.836761 | 0.543075 | 0.710856 | 0.700075 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.866872 | 0.742267 | -0.053644 | 0.075949 | 0.021287 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.995203 | 0.994829 | 0.948173 | 0.974163 | 0.021287 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999307 | 0.999329 | 0.977150 | 0.988598 | 0.021287 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.874054 | 0.876557 | 0.534665 | 0.678095 | 0.021287 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.06640903081460388 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.042094560244026434 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 19670 | 0.005185561769191663 | 0.0005781258471545799 | 0.003863751906456533 |
| hierarchy | applicable | 19669 | 0.005185825410544511 | 0.0005781552398968217 | 0.0038639483451115967 |
| hierarchy | positive | 9835 | 0.00020335536349771224 | 7.64025790956824e-05 | 0.00020335536349771224 |
| hierarchy | negative | 9834 | 0.01016880211511084 | 0.0010799589229331453 | 0.007524913565182021 |
| pt_implication | all | 19670 | 0.014539908490086425 | 0.004082545006650133 | 0.017234367056431114 |
| pt_implication | applicable | 19669 | 0.014540647719762063 | 0.004082752569058321 | 0.017235243276221467 |
| pt_implication | positive | 9835 | 0.0007117437722419929 | 0.00013039125783329174 | 0.000813421453990849 |
| pt_implication | negative | 9834 | 0.028370957901159243 | 0.008035515788083963 | 0.03365873500101688 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.029190874309196542 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9774755631109222 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 14118 | 0.006658166879161354 | 0.001057360034422218 | 0.003612409689757756 |
| hierarchy | applicable | 14117 | 0.006587801940922292 | 0.0010495557486139644 | 0.003541829000495856 |
| hierarchy | positive | 7059 | 0.009066440005666525 | 0.0013940177500928208 | 0.004674883127921802 |
| hierarchy | negative | 7058 | 0.004108812694814395 | 0.0007050449426577096 | 0.002408614338339473 |
| pt_implication | all | 14118 | 0.08669783255418614 | 0.02271343746136859 | 0.09817254568635785 |
| pt_implication | applicable | 14117 | 0.08670397393213855 | 0.02271504640359862 | 0.09817949989374514 |
| pt_implication | positive | 7059 | 0.15738773197336733 | 0.040053018208448 | 0.1787788638617368 |
| pt_implication | negative | 7058 | 0.01601020119013885 | 0.00537461809948531 | 0.017568716350240862 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.013776969066805303 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9911665367627955 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 7698 | 0.006235385814497272 | 0.0006468551676984341 | 0.0035074045206547155 |
| hierarchy | applicable | 7697 | 0.006236195920488502 | 0.0006469392076058915 | 0.003507860205274782 |
| hierarchy | positive | 3849 | 0.006495193556767992 | 0.0008700861736011295 | 0.003897116134060795 |
| hierarchy | negative | 3848 | 0.0059771309771309775 | 0.00042373425123487496 | 0.0031185031185031187 |
| pt_implication | all | 7698 | 0.07105741751104183 | 0.024616016124890658 | 0.08300857365549494 |
| pt_implication | applicable | 7697 | 0.07106664934390022 | 0.02461921425612684 | 0.08301935819150319 |
| pt_implication | positive | 3849 | 0.13847752663029358 | 0.04771578616749189 | 0.16108080020784618 |
| pt_implication | negative | 3848 | 0.0036382536382536385 | 0.0015166401171340918 | 0.004937629937629938 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.04878048780487805 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.5393939393939394 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 660 | 0.006060606060606061 | 0.0010141909454846013 | 0.006060606060606061 |
| hierarchy | applicable | 659 | 0.006069802731411229 | 0.0010157299302273701 | 0.006069802731411229 |
| hierarchy | positive | 330 | 0.0 | 0.0 | 0.0 |
| hierarchy | negative | 329 | 0.0121580547112462 | 0.0020345471854706287 | 0.0121580547112462 |
| pt_implication | all | 660 | 0.013636363636363636 | 0.0020036672486943036 | 0.013636363636363636 |
| pt_implication | applicable | 332 | 0.006024096385542169 | 0.0013941177896347392 | 0.006024096385542169 |
| pt_implication | positive | 330 | 0.0030303030303030303 | 0.0002917547117580067 | 0.0030303030303030303 |
| pt_implication | negative | 2 | 0.5 | 0.18328402563929558 | 0.5 |

## Consistency weights

| Constraint | Learned weight | After warmup/ramp | Learned margin |
|---|---:|---:|---:|
| hierarchy | 0.06250000 | 0.00000000 | 0.03000000 |
| pt_implication | 0.03750000 | 0.00000000 | 0.07000000 |
