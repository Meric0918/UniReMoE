# stage_final_FGM_v1 evaluation

Checkpoint: `trained_model/PLM_Stage_final_FGM/seed_2026/sequential_20261215_180426/best.pt`

| Dataset | N | AUROC | AUPRC | MCC | F1 | Threshold | Cold audit |
|---|---:|---:|---:|---:|---:|---:|---|
| ph/test_unseen_hla | 47748 | 0.805157 | 0.820664 | 0.495025 | 0.720691 | 0.369315 | hla: 0 seen in training |
| ph/test_unseen_pair | 64 | 0.612305 | 0.651346 | 0.278019 | 0.520000 | 0.369315 | Mixed / combination split |
| ph/test_unseen_peptide | 62764 | 0.919188 | 0.918457 | 0.704557 | 0.850537 | 0.369315 | peptide: 0 seen in training |
| pt/test_unseen_pair | 10274 | 0.702696 | 0.786678 | 0.479834 | 0.659333 | 0.526099 | Mixed / combination split |
| pt/test_unseen_peptide | 144800 | 0.619098 | 0.687042 | 0.292276 | 0.492906 | 0.526099 | peptide: 0 seen in training |
| pt/test_unseen_tcr | 142960 | 0.818185 | 0.842270 | 0.531603 | 0.723198 | 0.526099 | tcr: 0 seen in training |
| pht/test_unseen_hla | 19670 | 0.993097 | 0.993876 | 0.861016 | 0.931825 | 0.000335 | hla: 0 seen in training |
| pht/test_unseen_peptide | 14118 | 0.991811 | 0.991586 | 0.905472 | 0.953270 | 0.000335 | peptide: 0 seen in training |
| pht/test_unseen_tcr | 7698 | 0.999541 | 0.999540 | 0.964680 | 0.982366 | 0.000335 | tcr: 3 seen in training |
| pht/test_unseen_triple | 660 | 0.955110 | 0.953956 | 0.733547 | 0.858506 | 0.000335 | Mixed / combination split |

## pht/test_unseen_hla: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 9833 | 0.10403742499745754 |
| 010 | 1 | 0.0 |
| 100 | 1 | 0.0 |
| 111 | 9835 | 0.9630910015251652 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 19670 | 0.0014234875444839859 | 0.00023470150633517667 |
| hierarchy | applicable | 19669 | 0.001423559916620062 | 0.0002347134388943477 |
| hierarchy | positive | 9835 | 0.0004067107269954245 | 0.00010415528532085407 |
| hierarchy | negative | 9834 | 0.0024405125076266015 | 0.0003652848686681233 |
| pt_implication | all | 19670 | 0.02023385866802237 | 0.0053130884714667394 |
| pt_implication | applicable | 19669 | 0.02023488738624231 | 0.005313358596458933 |
| pt_implication | positive | 9835 | 0.004880528723945094 | 0.0008738006620341653 |
| pt_implication | negative | 9834 | 0.03559080740288794 | 0.009753367980744826 |

## pht/test_unseen_peptide: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 7057 | 0.0644749893722545 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 7059 | 0.969542428105964 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 14118 | 0.00524153562827596 | 0.0027780373614829912 |
| hierarchy | applicable | 14117 | 0.005241906920733867 | 0.0027782341481488184 |
| hierarchy | positive | 7059 | 0.007508145629692591 | 0.0038146457024143413 |
| hierarchy | negative | 7058 | 0.0029753471238311135 | 0.0017416757517815231 |
| pt_implication | all | 14118 | 0.053123671908202295 | 0.013440353225289624 |
| pt_implication | applicable | 14117 | 0.05312743500743784 | 0.013441305293946229 |
| pt_implication | positive | 7059 | 0.09406431505879019 | 0.022837757844889974 |
| pt_implication | negative | 7058 | 0.012184754888070274 | 0.004043521423570677 |

## pht/test_unseen_tcr: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 3847 | 0.03431245126072264 |
| 010 | 1 | 0.0 |
| 100 | 1 | 1.0 |
| 111 | 3849 | 0.9987009612886464 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 7698 | 0.005196154845414394 | 0.0010301243120569245 |
| hierarchy | applicable | 7697 | 0.005196829933740418 | 0.0010302581465784337 |
| hierarchy | positive | 3849 | 0.009353078721745909 | 0.001950742386689928 |
| hierarchy | negative | 3848 | 0.0010395010395010396 | 0.00010953469538582943 |
| pt_implication | all | 7698 | 0.09820732657833203 | 0.01586814336376046 |
| pt_implication | applicable | 7697 | 0.0982200857476939 | 0.0158702049648211 |
| pt_implication | positive | 3849 | 0.1914783060535204 | 0.03074081206537792 |
| pt_implication | negative | 3848 | 0.004937629937629938 | 0.0009957333613795053 |

## pht/test_unseen_triple: triplet consistency

| Class | Samples | Recall (111) / FPR (negatives) |
|---|---:|---:|
| 000 | 1 | 0.0 |
| 010 | 328 | 0.08536585365853659 |
| 100 | 1 | 1.0 |
| 111 | 330 | 0.8181818181818182 |

| Constraint | Scope | Samples | Violation rate | Mean excess |
|---|---|---:|---:|---:|
| hierarchy | all | 660 | 0.0030303030303030303 | 0.00046379998777851917 |
| hierarchy | applicable | 659 | 0.0030349013657056147 | 0.0004645037813866808 |
| hierarchy | positive | 330 | 0.0030303030303030303 | 0.00026123437014493076 |
| hierarchy | negative | 329 | 0.00303951367781155 | 0.0006683910327841808 |
| pt_implication | all | 660 | 0.00909090909090909 | 0.0022334202458009576 |
| pt_implication | applicable | 332 | 0.015060240963855422 | 0.003252737684152931 |
| pt_implication | positive | 330 | 0.012121212121212121 | 0.0029829731809370447 |
| pt_implication | negative | 2 | 0.5 | 0.04776388071477413 |
