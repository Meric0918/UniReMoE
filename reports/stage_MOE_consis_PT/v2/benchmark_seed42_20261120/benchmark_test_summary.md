# PLM Stage MOE Consis PT v2：PH / PT / PHT Benchmark 测试对比

评测日期：2026-11-20　｜　随机种子：42　｜　架构：`stage_MOE_consis_PT_v2`（sample-gate）

## 评测范围和口径

使用两个 run 各自的 `best.pt`，对 `dataset/{PH,PT,PHT}/benchmarks/test_*.csv` 的 10 个文件逐一评测。评测配置使用该训练 run 的数据快照 `training_logs/stage_MOE_consis_20261106_152222/data`；10 个测试 CSV 均与 `dataset/` 下对应文件 SHA256 一致。每个模型均评测 450,756 行（按 10 个文件行数相加），各 benchmark 分开报告。

所有测试文件均通过 evaluator 的 train/val 记录级重叠检查。测试集预测固定使用各自 checkpoint 内保存的验证集阈值，没有在 test 上重新调阈值。AUROC/AUPRC 是排序指标，MCC/F1/accuracy 还受这个固定阈值影响。

## Checkpoint

| 模式 | Checkpoint | 最佳 epoch | 验证选模分数（mean task PR-AUC） | PH / PT / PHT 阈值 |
|---|---|---:|---:|---|
| sequential | [`best.pt`](../../../../trained_model/PLM_Stage_MOE_consis_PT/v2/seed_42/sequential_20261119_154006/best.pt) | 19 | 0.879752 | 0.1943678 / 0.4392662 / 0.0001233946 |
| joint | [`best.pt`](../../../../trained_model/PLM_Stage_MOE_consis_PT/v2/seed_42/joint_20261119_154006/best.pt) | 7 | 0.907528 | 0.2814056 / 0.5372841 / 3.224186e-08 |

Checkpoint 与 `history.json` 中的最佳轮次一致。两个模型来自同一 seed、同一训练数据指纹和同一配置；它们的训练模式不同。

## 按任务宏平均

宏平均对每个任务内的 benchmark 文件等权，不按样本数加权。样本总数是任务内文件行数相加。

| 任务 | 文件数 | 行数 | AUROC（seq / joint） | AUPRC（seq / joint） | Accuracy（seq / joint） | MCC（seq / joint） | F1（seq / joint） |
|---|---:|---:|---:|---:|---:|---:|---:|
| PH | 3 | 110,576 | 0.786918 / 0.820818 | 0.745324 / 0.794051 | 0.718700 / 0.743792 | 0.440287 / 0.496315 | 0.679998 / 0.683339 |
| PT | 3 | 298,034 | 0.712715 / 0.766321 | 0.752212 / 0.815363 | 0.658916 / 0.741050 | 0.350568 / 0.506526 | 0.546716 / 0.684482 |
| PHT | 4 | 42,146 | 0.950972 / 0.897938 | 0.932630 / 0.862869 | 0.890450 / 0.775328 | 0.789302 / 0.549990 | 0.875783 / 0.702962 |

若先对每个任务内文件等权平均、再对 PH/PT/PHT 三个任务等权平均，test AUPRC 为 sequential 0.8101、joint 0.8241（joint − sequential +0.0140）。逐文件比较中 joint 的 AUPRC 较高 7/10 个文件。

## 各 benchmark 明细

每个模型列按 `AUROC / AUPRC / MCC / F1` 排列；`Δ AUPRC` 为 joint − sequential。

### PH

| Benchmark | N | Sequential（AUROC / AUPRC / MCC / F1） | Joint（AUROC / AUPRC / MCC / F1） | Δ AUPRC |
|---|---:|---:|---:|---:|
| `test_unseen_hla` | 47,748 | 0.8280 / 0.7840 / 0.5230 / 0.7400 | 0.8629 / 0.8369 / 0.5590 / 0.7554 | +0.0529 |
| `test_unseen_pair` | 64 | 0.5854 / 0.5101 / 0.0333 / 0.4151 | 0.6328 / 0.5803 / 0.1107 / 0.3830 | +0.0702 |
| `test_unseen_peptide` | 62,764 | 0.9473 / 0.9419 / 0.7646 / 0.8849 | 0.9668 / 0.9650 / 0.8193 / 0.9116 | +0.0231 |

### PT

| Benchmark | N | Sequential（AUROC / AUPRC / MCC / F1） | Joint（AUROC / AUPRC / MCC / F1） | Δ AUPRC |
|---|---:|---:|---:|---:|
| `test_unseen_pair` | 10,274 | 0.6385 / 0.7044 / 0.2569 / 0.4453 | 0.6959 / 0.7955 / 0.5172 / 0.6963 | +0.0911 |
| `test_unseen_peptide` | 144,800 | 0.6763 / 0.7071 / 0.2436 / 0.4501 | 0.6904 / 0.7398 / 0.3326 / 0.5220 | +0.0327 |
| `test_unseen_tcr` | 142,960 | 0.8234 / 0.8451 / 0.5512 / 0.7447 | 0.9126 / 0.9108 / 0.6697 / 0.8351 | +0.0657 |

### PHT

| Benchmark | N | Sequential（AUROC / AUPRC / MCC / F1） | Joint（AUROC / AUPRC / MCC / F1） | Δ AUPRC |
|---|---:|---:|---:|---:|
| `test_unseen_hla` | 19,670 | 0.9365 / 0.8538 / 0.8414 / 0.9223 | 0.7508 / 0.6173 / -0.0696 / 0.2282 | -0.2364 |
| `test_unseen_peptide` | 14,118 | 0.9833 / 0.9848 / 0.8599 / 0.9263 | 0.9939 / 0.9934 / 0.9388 / 0.9696 | +0.0086 |
| `test_unseen_tcr` | 7,698 | 0.9997 / 0.9997 / 0.9806 / 0.9903 | 0.9995 / 0.9995 / 0.9616 / 0.9808 | -0.0002 |
| `test_unseen_triple` | 660 | 0.8844 / 0.8923 / 0.4752 / 0.6642 | 0.8476 / 0.8413 / 0.3692 / 0.6332 | -0.0510 |

## PHT 一致性诊断

下面列出 PHT `111` 召回率，以及约束 `PHT ≤ PH + 0.05`（hierarchy）和 `PHT ≤ PT + 0.05`（PT implication）在全测试集上的违反率。更多 class 级指标和 mean excess 见各模型详细报告。

| Benchmark | 111 召回（seq / joint） | Hierarchy 违反率（seq / joint） | PT implication 违反率（seq / joint） |
|---|---:|---:|---:|
| `test_unseen_hla` | 95.04% / 15.58% | 4.43% / 1.59% | 1.91% / 1.93% |
| `test_unseen_peptide` | 89.36% / 99.22% | 0.16% / 0.74% | 5.69% / 12.68% |
| `test_unseen_tcr` | 99.79% / 99.74% | 0.29% / 0.73% | 8.73% / 9.30% |
| `test_unseen_triple` | 54.85% / 55.45% | 8.94% / 21.06% | 1.06% / 2.12% |

## 分析与结论

- Joint 的验证选模分数高于 sequential（0.907528 vs 0.879752）；测试宏平均也略占优，但优势集中在 PH 和 PT。joint 在 PH、PT 的 AUPRC 宏平均分别领先 0.0487、0.0632，且这 6 个 PH/PT benchmark 文件的 AUPRC 都更高。
- PHT 的表现相反：sequential AUPRC 宏平均 0.9326，joint 为 0.8629；sequential 在 4 个 PHT 文件中的 3 个 AUPRC 更高。最大差距出现在 `test_unseen_hla`：sequential AUROC/AUPRC/MCC/F1 为 0.9365/0.8538/0.8414/0.9223，joint 为 0.7508/0.6173/−0.0696/0.2282。joint 的 PHT `111` 召回仅 15.58%，说明该模型在此分布上的 PHT 泛化明显退化。
- Joint 在 PHT `test_unseen_peptide` 排序与固定阈值指标更好（AUPRC 0.9934 vs 0.9848；MCC 0.9388 vs 0.8599），但 PT implication 违反率更高（12.68% vs 5.70%）。`test_unseen_triple` 上 sequential 的 AUPRC、MCC、F1 均更高，joint hierarchy 违反率为 21.06%，sequential 为 8.94%。
- 若主要看 PH/PT 或三个任务等权的平均 test AUPRC，当前结果倾向 Joint；若 PHT 是核心任务或需要更稳定的一致性行为，Sequential 更稳妥。两模型的优劣依赖目标任务，建议不要只用单一整体分数选部署模型。

## 数据集注意事项

- `PH/test_unseen_pair` 仅 64 条，`PHT/test_unseen_triple` 仅 660 条；其中 PHT triple 的 class `000` 和 `100` 各只有 1 条，相关类别 FPR 不稳定。
- `PHT/test_unseen_tcr` 的 6,808 个唯一 TCR 中有 3 个曾在某训练任务中出现，因此不是严格的跨任务 TCR cold split；各模型的 `metrics.md` 包含完整实体审计。

## 报告与产物

- [Sequential 详细指标、PHT 一致性诊断](sequential/metrics.md)；[JSON](sequential/metrics.json)。
- [Joint 详细指标、PHT 一致性诊断](joint/metrics.md)；[JSON](joint/metrics.json)。
- [本次评测配置](eval_config.yaml)。两个模型目录各保留 10 个 benchmark 的逐样本预测 CSV。
