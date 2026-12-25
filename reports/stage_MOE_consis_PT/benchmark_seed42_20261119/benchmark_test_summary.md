# PLM Stage MOE Consis PT seed 42：PH / PT / PHT Benchmark Test 总结

> 评测日期：2026-11-19。对 sequential 与 joint 两个 `best.pt` 分别评测 PH、PT、PHT 的全部 `benchmarks/test_*.csv`，共 10 个数据文件、每模型 450,756 条有效样本。

## 检查点与评测设置

| 模式 | 检查点 | 最佳轮次 | 验证集选择分数（mean task PR-AUC） | PH / PT / PHT 阈值 |
|---|---|---:|---:|---|
| sequential | [`best.pt`](/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_MOE_consis_PT/seed_42/sequential_20261118_163907/best.pt) | 20 | 0.880660 | 0.103749 / 0.563618 / 7.88926e-06 |
| joint | [`best.pt`](/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_MOE_consis_PT/seed_42/joint_20261118_163907/best.pt) | 8 | 0.903303 | 0.242206 / 0.515071 / 1.45938e-06 |

- 测试预测固定使用各 checkpoint 验证集选出的阈值；没有在 benchmark test 上重新调阈值。
- 评测配置、输出 JSON、逐样本预测和单模型明细：[`eval_config.yaml`](eval_config.yaml)、[`sequential/metrics.md`](sequential/metrics.md)、[`joint/metrics.md`](joint/metrics.md)。
- 评测使用训练运行记录的快照 `training_logs/stage_MOE_consis_20261106_152222/data`；10 个 benchmark CSV 与 `dataset/` 中对应文件逐一 SHA256 一致。审计中 PH/PT heldout 配对重叠为 0；10 个文件均无因序列非法而丢弃的行。

## 按任务的 benchmark 宏平均

每个 benchmark 文件等权计算宏平均。`样本数` 是该任务各 benchmark 的样本总数；阈值型指标使用各模型自己的验证集阈值。

| 任务 | 文件数 | 样本数 | AUROC（seq / joint） | AUPR（seq / joint） | Accuracy（seq / joint） | MCC（seq / joint） | F1（seq / joint） |
|---|---:|---:|---:|---:|---:|---:|---:|
| PH | 3 | 110,576 | 0.818891 / 0.831508 | 0.788049 / 0.808483 | 0.738915 / 0.742789 | 0.483741 / 0.493571 | 0.703786 / 0.689806 |
| PT | 3 | 298,034 | 0.746922 / 0.791348 | 0.781385 / 0.832584 | 0.679271 / 0.748629 | 0.398335 / 0.520875 | 0.577289 / 0.697528 |
| PHT | 4 | 42,146 | 0.922577 / 0.951568 | 0.876930 / 0.950024 | 0.872295 / 0.899599 | 0.747577 / 0.811991 | 0.866334 / 0.881940 |

AUPR 的 joint−sequential 差值：PH **+0.0204**，PT **+0.0512**，PHT **+0.0731**。

## 各 benchmark 明细

### PH

| Benchmark | N | 模式 | AUROC | AUPR | Accuracy | MCC | F1 | Precision | Recall |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `test_unseen_hla` | 47,748 | sequential | 0.839711 | 0.823823 | 0.759299 | 0.521393 | 0.746174 | 0.789208 | 0.707590 |
| `test_unseen_hla` | 47,748 | joint | 0.819694 | 0.825480 | 0.772849 | 0.555370 | 0.749584 | 0.835117 | 0.679945 |
| `test_unseen_pair` | 64 | sequential | 0.683105 | 0.608721 | 0.593750 | 0.202260 | 0.500000 | 0.650000 | 0.406250 |
| `test_unseen_pair` | 64 | joint | 0.709961 | 0.638016 | 0.546875 | 0.106132 | 0.408163 | 0.588235 | 0.312500 |
| `test_unseen_peptide` | 62,764 | sequential | 0.933857 | 0.931602 | 0.863696 | 0.727569 | 0.865184 | 0.855838 | 0.874737 |
| `test_unseen_peptide` | 62,764 | joint | 0.964868 | 0.961953 | 0.908642 | 0.819212 | 0.911670 | 0.882418 | 0.942929 |

### PT

| Benchmark | N | 模式 | AUROC | AUPR | Accuracy | MCC | F1 | Precision | Recall |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `test_unseen_pair` | 10,274 | sequential | 0.712755 | 0.767188 | 0.647752 | 0.358413 | 0.508755 | 0.840359 | 0.364804 |
| `test_unseen_pair` | 10,274 | joint | 0.738178 | 0.817851 | 0.754039 | 0.535950 | 0.707489 | 0.872644 | 0.594900 |
| `test_unseen_peptide` | 144,800 | sequential | 0.692025 | 0.723922 | 0.617258 | 0.276669 | 0.479062 | 0.749787 | 0.351975 |
| `test_unseen_peptide` | 144,800 | joint | 0.723159 | 0.769021 | 0.656112 | 0.355164 | 0.548513 | 0.798290 | 0.417790 |
| `test_unseen_tcr` | 142,960 | sequential | 0.835986 | 0.853047 | 0.772804 | 0.559923 | 0.744050 | 0.851859 | 0.660464 |
| `test_unseen_tcr` | 142,960 | joint | 0.912706 | 0.910881 | 0.835737 | 0.671510 | 0.836582 | 0.832302 | 0.840907 |

### PHT

| Benchmark | N | 模式 | AUROC | AUPR | Accuracy | MCC | F1 | Precision | Recall |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `test_unseen_hla` | 19,670 | sequential | 0.829363 | 0.692217 | 0.855770 | 0.714834 | 0.862368 | 0.824643 | 0.903711 |
| `test_unseen_hla` | 19,670 | joint | 0.984708 | 0.967102 | 0.937214 | 0.874760 | 0.938067 | 0.925490 | 0.950991 |
| `test_unseen_peptide` | 14,118 | sequential | 0.988234 | 0.988675 | 0.934410 | 0.870055 | 0.932615 | 0.958851 | 0.907777 |
| `test_unseen_peptide` | 14,118 | joint | 0.988114 | 0.982015 | 0.932568 | 0.867623 | 0.929918 | 0.967969 | 0.894744 |
| `test_unseen_tcr` | 7,698 | sequential | 0.999301 | 0.999384 | 0.986880 | 0.973986 | 0.987020 | 0.976602 | 0.997662 |
| `test_unseen_tcr` | 7,698 | joint | 0.999655 | 0.999654 | 0.989218 | 0.978491 | 0.989275 | 0.984062 | 0.994544 |
| `test_unseen_triple` | 660 | sequential | 0.873411 | 0.827443 | 0.712121 | 0.431433 | 0.683333 | 0.759259 | 0.621212 |
| `test_unseen_triple` | 660 | joint | 0.833792 | 0.851326 | 0.739394 | 0.527089 | 0.670498 | 0.911458 | 0.530303 |

## PHT benchmark 一致性诊断

违反率按概率不等式 `PHT ≤ PH + 0.05`（hierarchy）和 `PHT ≤ PT + 0.05`（PT implication）统计。

| Benchmark | Hierarchy 违反率（seq / joint） | PT implication 违反率（seq / joint） | PHT 111 召回率（seq / joint） |
|---|---:|---:|---:|
| `test_unseen_hla` | 0.52% / 1.20% | 3.58% / 1.21% | 90.37% / 95.10% |
| `test_unseen_peptide` | 0.52% / 0.52% | 6.20% / 5.74% | 90.78% / 89.47% |
| `test_unseen_tcr` | 0.45% / 0.92% | 7.68% / 10.42% | 99.77% / 99.45% |
| `test_unseen_triple` | 0.91% / 7.27% | 3.33% / 0.45% | 62.12% / 53.03% |

## Unseen 实体审计

审计以该阶段全部训练任务的实体池为参照；下表为声明的 unseen 实体数及其中训练时已见数量。

| Benchmark | 声明实体 | 测试唯一实体数 | 训练中已见 |
|---|---|---:|---:|
| `ph/test_unseen_hla` | hla | 21 | 0 |
| `ph/test_unseen_pair` | pair components | — | peptide 0/55, hla 0/16 |
| `ph/test_unseen_peptide` | peptide | 41,668 | 0 |
| `pt/test_unseen_pair` | pair components | — | peptide 0/193, tcr 0/9382 |
| `pt/test_unseen_peptide` | peptide | 302 | 0 |
| `pt/test_unseen_tcr` | tcr | 33,061 | 0 |
| `pht/test_unseen_hla` | hla | 22 | 0 |
| `pht/test_unseen_peptide` | peptide | 268 | 0 |
| `pht/test_unseen_tcr` | tcr | 6,808 | 3 |
| `pht/test_unseen_triple` | triple components | — | peptide 0/28, hla 0/14, tcr 0/644 |

PHT `test_unseen_tcr` 中 6,808 个 TCR 有 3 个在任一训练任务中出现，因此该文件不是严格的跨任务 TCR cold split；其余声明的 unseen 实体均为 0 seen。PH `test_unseen_pair` 仅 64 条，PHT `test_unseen_triple` 仅 660 条，相关指标不确定性较高。

## 结论

- Joint 在 PH、PT、PHT 三个任务的文件等权宏平均 AUPR 和 MCC 都高于 sequential；PHT 的 benchmark 宏平均优势较大（AUPR 0.9500 vs 0.8769），与验证集上 sequential 的 PHT 优势不同。
- 主要增益来自 PH unseen peptide、PT unseen TCR，以及 PHT unseen HLA；joint 在 PHT unseen HLA 的 AUPR 为 0.9671，sequential 为 0.6922。
- PH unseen pair 上 sequential MCC 较高（0.2023 vs 0.1061），但该集仅 64 条。PHT unseen triple 上 sequential 召回率较高；joint 的 AUPR/MCC 较高，但 joint hierarchy 违反率为 7.27%（sequential 0.91%），该集仅 660 条且类别分布不均衡，需谨慎解读。
- 这次 benchmark 结果支持 joint 作为整体测试表现更强的 checkpoint；若对 PHT hierarchy 有硬性要求，应结合逐样本概率和一致性违反情况作选择，不能只看汇总 AUPR。

## 文件

- [sequential 指标与逐样本预测](sequential/metrics.md)
- [joint 指标与逐样本预测](joint/metrics.md)
- [完整配置](eval_config.yaml)
