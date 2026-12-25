# stage_final_v1 evaluation

Checkpoint: `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final/seed_42/two_stage_sequential_20261201_211901/phase2/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.846821 | 0.848873 | 0.527456 | 0.732285 | 0.151028 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.706543 | 0.645226 | 0.176887 | 0.448980 | 0.151028 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.951106 | 0.948974 | 0.770740 | 0.887086 | 0.151028 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.716296 | 0.793979 | 0.472197 | 0.659874 | 0.599251 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.741598 | 0.798006 | 0.439313 | 0.654140 | 0.599251 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.838478 | 0.852143 | 0.561125 | 0.741847 | 0.599251 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.851949 | 0.746600 | 0.083804 | 0.244224 | 0.001410 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.996584 | 0.996554 | 0.953629 | 0.976935 | 0.001410 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999516 | 0.999550 | 0.977272 | 0.988663 | 0.001410 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.880776 | 0.892029 | 0.518036 | 0.677903 | 0.001410 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.09722363469948134 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.15261820030503304 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.0020335536349771225 | 0.0008506881495943971 |
| hierarchy | applicable | 19669 | 0.002033657023742946 | 0.000850731399792658 |
| hierarchy | positive | 9835 | 0.0004067107269954245 | 0.00033776986484257686 |
| hierarchy | negative | 9834 | 0.0036607687614399025 | 0.0013637450967861559 |
| pt_implication | all | 19670 | 0.021708185053380784 | 0.008209810720219753 |
| pt_implication | applicable | 19669 | 0.021709288728455945 | 0.008210228118700624 |
| pt_implication | positive | 9835 | 0.011184544992374174 | 0.0037205784112389288 |
| pt_implication | negative | 9834 | 0.03223510270490136 | 0.012700334369756825 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.03981861981011761 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.9930585068706616 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.004958209378098881 | 0.0015585095244285137 |
| hierarchy | applicable | 14117 | 0.004958560600694198 | 0.0015586199239131372 |
| hierarchy | positive | 7059 | 0.004674883127921802 | 0.0013334822007297267 |
| hierarchy | negative | 7058 | 0.005242278265797677 | 0.0017837895453287956 |
| pt_implication | all | 14118 | 0.10936393256835246 | 0.05779510738000516 |
| pt_implication | applicable | 14117 | 0.10937167953531203 | 0.05779920138775326 |
| pt_implication | positive | 7059 | 0.20456155262785097 | 0.1108837028521358 |
| pt_implication | negative | 7058 | 0.014168319637291017 | 0.004707178741524981 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.01949571094359241 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9968823070927514 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.0036373083917900753 | 0.0010783740891232322 |
| hierarchy | applicable | 7697 | 0.003637780953618293 | 0.0010785141922918854 |
| hierarchy | positive | 3849 | 0.0059755780722265525 | 0.0019469262138260722 |
| hierarchy | negative | 3848 | 0.0012993762993762994 | 0.0002098764919579242 |
| pt_implication | all | 7698 | 0.06157443491816056 | 0.018735521664641687 |
| pt_implication | applicable | 7697 | 0.061582434714823955 | 0.018737955797636964 |
| pt_implication | positive | 3849 | 0.12003117692907249 | 0.036187017237628405 |
| pt_implication | negative | 3848 | 0.0031185031185031187 | 0.0012843597782692868 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.06707317073170732 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.5484848484848485 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.004545454545454545 | 0.0003469441938355114 |
| hierarchy | applicable | 659 | 0.004552352048558422 | 0.00034747066453935893 |
| hierarchy | positive | 330 | 0.0030303030303030303 | 3.996612221905671e-06 |
| hierarchy | negative | 329 | 0.0060790273556231 | 0.0006919887109368044 |
| pt_implication | all | 660 | 0.00909090909090909 | 0.005791998841997349 |
| pt_implication | applicable | 332 | 0.0030120481927710845 | 0.0025917119369000554 |
| pt_implication | positive | 330 | 0.0030303030303030303 | 0.002607419281972177 |
| pt_implication | negative | 2 | 0.0 | 0.0 |
