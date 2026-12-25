# stage_final_PT_consis_diff_double_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_PT_consis_diff_double/seed_42/two_stage_joint_FGM_20261213_024609/phase2/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.862813 | 0.853464 | 0.593787 | 0.784134 | 0.256832 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.633301 | 0.631087 | 0.131590 | 0.481481 | 0.256832 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.965663 | 0.960269 | 0.823538 | 0.913752 | 0.256832 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.738974 | 0.806193 | 0.493209 | 0.686155 | 0.600657 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.738797 | 0.787019 | 0.419145 | 0.616044 | 0.600657 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.836568 | 0.854908 | 0.573088 | 0.760158 | 0.600657 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.942742 | 0.871771 | 0.814540 | 0.906118 | 0.000009 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.993827 | 0.993718 | 0.928799 | 0.964565 | 0.000009 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999255 | 0.999301 | 0.975077 | 0.987568 | 0.000009 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.824582 | 0.841329 | 0.515788 | 0.670455 | 0.000009 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.08166378521305807 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.8959837315709201 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 19670 | 0.0019827147941026946 | 0.0005645727653512812 | 0.0017793594306049821 |
| hierarchy | applicable | 19669 | 0.0019828155981493722 | 0.000564601469035523 | 0.0017794498957750776 |
| hierarchy | positive | 9835 | 0.0005083884087442806 | 0.00031182388045901296 | 0.0005083884087442806 |
| hierarchy | negative | 9834 | 0.0034573927191376857 | 0.0008174047620648066 | 0.003050640634533252 |
| pt_implication | all | 19670 | 0.008540925266903915 | 0.004756059980970271 | 0.008845958312150484 |
| pt_implication | applicable | 19669 | 0.008541359499720373 | 0.004756301785839912 | 0.008846408053281815 |
| pt_implication | positive | 9835 | 0.001525165226232842 | 0.0005550642947163991 | 0.0017285205897305542 |
| pt_implication | negative | 9834 | 0.015558267236119585 | 0.008957966492490284 | 0.015965019320724017 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.040952245996882526 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.969825754356141 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 14118 | 0.005737356566085848 | 0.0018121994663912958 | 0.005454030315908769 |
| hierarchy | applicable | 14117 | 0.005737762980803287 | 0.0018123278364037907 | 0.005454416660763618 |
| hierarchy | positive | 7059 | 0.006941493129338433 | 0.001619125111404564 | 0.0065165037540728145 |
| hierarchy | negative | 7058 | 0.004533862283933126 | 0.0020055579349826432 | 0.0043921790875602156 |
| pt_implication | all | 14118 | 0.09406431505879019 | 0.05342299231454369 | 0.09930585068706616 |
| pt_implication | applicable | 14117 | 0.09407097825316994 | 0.05342677661661315 | 0.0993128851739038 |
| pt_implication | positive | 7059 | 0.1784955376115597 | 0.10254325193073902 | 0.18827029324266895 |
| pt_implication | negative | 7058 | 0.009634457353357892 | 0.0043033423232702135 | 0.010342873335222443 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.015336625942292695 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.990646921278254 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 7698 | 0.005066250974279034 | 0.001210164651069011 | 0.0036373083917900753 |
| hierarchy | applicable | 7697 | 0.0050669091853969075 | 0.0012103218765660967 | 0.003637780953618293 |
| hierarchy | positive | 3849 | 0.009353078721745909 | 0.002165035345870106 | 0.006755001299038711 |
| hierarchy | negative | 3848 | 0.0007796257796257797 | 0.0002553603008511455 | 0.0005197505197505198 |
| pt_implication | all | 7698 | 0.061834242660431284 | 0.02329780536155203 | 0.07170693686671863 |
| pt_implication | applicable | 7697 | 0.06184227621151098 | 0.02330083222985936 | 0.07171625308561777 |
| pt_implication | positive | 3849 | 0.12184983112496753 | 0.04551252024072156 | 0.14159521953754223 |
| pt_implication | negative | 3848 | 0.0018191268191268192 | 0.001083371950803071 | 0.0018191268191268192 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.06402439024390244 |
| 100 | 1 | 0.0 |
| 111 | 330 | 0.5363636363636364 |

| Constraint | Scope | Samples | Violation rate | Mean excess | Reference violation rate (margin 0.05) |
|---|---|---:|---:|---:|---:|
| hierarchy | all | 660 | 0.07424242424242425 | 0.01332658211503065 | 0.07424242424242425 |
| hierarchy | applicable | 659 | 0.07435508345978756 | 0.013346804546161196 | 0.07435508345978756 |
| hierarchy | positive | 330 | 0.12424242424242424 | 0.011953278597105634 | 0.12424242424242424 |
| hierarchy | negative | 329 | 0.0243161094224924 | 0.0147445661363993 | 0.0243161094224924 |
| pt_implication | all | 660 | 0.006060606060606061 | 0.000606422329490835 | 0.007575757575757576 |
| pt_implication | applicable | 332 | 0.0030120481927710845 | 0.00042312675301569056 | 0.006024096385542169 |
| pt_implication | positive | 330 | 0.0030303030303030303 | 0.000425691157579422 | 0.006060606060606061 |
| pt_implication | negative | 2 | 0.0 | 0.0 | 0.0 |

## Consistency weights

| Constraint | Learned weight | After warmup/ramp | Learned margin |
|---|---:|---:|---:|
| hierarchy | 0.06250568 | 0.03750341 | 0.03000655 |
| pt_implication | 0.03749432 | 0.02249659 | 0.07001018 |
