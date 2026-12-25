# Stage Final New：PH / PT / PHT Benchmark 测试对比

测试日期：2026-11-20　｜　随机种子：42　｜　架构：`stage_final_new_v1`

## 评测范围与口径

分别加载两个训练 run 的 `best.pt`，对 `training_logs/stage_final_20261110_160519/data/{PH,PT,PHT}/benchmarks/test_*.csv` 全量评测，共 10 个测试文件（PH 3 个、PT 3 个、PHT 4 个）。测试行数按文件求和为 450,756；各文件单独报告，不把异质 benchmark 合并成一个 pooled 分数。

| 模式 | Checkpoint | 最佳轮次 | 验证选模分数（mean task PR-AUC） |
|---|---|---:|---:|
| sequential | [`best.pt`](../../../trained_model/PLM_Stage_final_new/seed_42/sequential_20261119_164227/best.pt) | 23 | 0.900593 |
| joint | [`best.pt`](../../../trained_model/PLM_Stage_final_new/seed_42/joint_20261119_164227/best.pt) | 3 | 0.900861 |

两个 checkpoint 使用相同 seed、模型配置、数据划分和 embedding cache；分别对应不同训练策略与各自的最佳验证轮次。验证选模分数 joint 略高（差 0.000269），但它是三个原生验证任务 PR-AUC 的等权平均。

评测沿用 checkpoint 保存的验证集阈值，未在 benchmark test 上重新选阈值。AUROC/AUPRC 反映排序；MCC/F1/accuracy 还受固定阈值影响。

## 分测试集结果

每个模型列按 `AUROC / AUPRC / MCC / F1` 排列；`Δ AUPRC` 为 joint − sequential。

### PH

| Benchmark | N | Sequential (AUROC / AUPRC / MCC / F1) | Joint (AUROC / AUPRC / MCC / F1) | Δ AUPRC |
|---|---:|---:|---:|---:|
| `test_unseen_hla` | 47,748 | 0.8862 / 0.8794 / 0.6091 / 0.7842 | 0.8321 / 0.7928 / 0.4113 / 0.6175 | -0.0866 |
| `test_unseen_pair` | 64 | 0.7217 / 0.6527 / 0.2165 / 0.4583 | 0.6670 / 0.6149 / 0.0388 / 0.3111 | -0.0378 |
| `test_unseen_peptide` | 62,764 | 0.9447 / 0.9429 / 0.7606 / 0.8813 | 0.9645 / 0.9626 / 0.8125 / 0.9080 | +0.0197 |

该任务按 benchmark 文件等权的宏平均 AUPRC：sequential 0.8250，joint 0.7901（joint − sequential -0.0349）；sequential 在 2/3 个文件上 AUPRC 更高。

### PT

| Benchmark | N | Sequential (AUROC / AUPRC / MCC / F1) | Joint (AUROC / AUPRC / MCC / F1) | Δ AUPRC |
|---|---:|---:|---:|---:|
| `test_unseen_pair` | 10,274 | 0.7600 / 0.8304 / 0.5624 / 0.7253 | 0.7173 / 0.8096 / 0.5381 / 0.7204 | -0.0208 |
| `test_unseen_peptide` | 144,800 | 0.7793 / 0.8200 / 0.4753 / 0.6577 | 0.7433 / 0.7825 / 0.3799 / 0.6059 | -0.0375 |
| `test_unseen_tcr` | 142,960 | 0.8568 / 0.8736 / 0.6152 / 0.7879 | 0.9126 / 0.9105 / 0.6640 / 0.8381 | +0.0368 |

该任务按 benchmark 文件等权的宏平均 AUPRC：sequential 0.8413，joint 0.8342（joint − sequential -0.0072）；sequential 在 2/3 个文件上 AUPRC 更高。

### PHT

| Benchmark | N | Sequential (AUROC / AUPRC / MCC / F1) | Joint (AUROC / AUPRC / MCC / F1) | Δ AUPRC |
|---|---:|---:|---:|---:|
| `test_unseen_hla` | 19,670 | 0.9756 / 0.9507 / 0.8831 / 0.9425 | 0.7962 / 0.6450 / -0.1357 / 0.0352 | -0.3057 |
| `test_unseen_peptide` | 14,118 | 0.9947 / 0.9946 / 0.9372 / 0.9686 | 0.9854 / 0.9843 / 0.8455 / 0.9192 | -0.0103 |
| `test_unseen_tcr` | 7,698 | 0.9993 / 0.9993 / 0.9783 / 0.9892 | 0.9992 / 0.9992 / 0.9680 / 0.9841 | -0.0002 |
| `test_unseen_triple` | 660 | 0.9403 / 0.9354 / 0.5195 / 0.6767 | 0.9178 / 0.9123 / 0.5563 / 0.6883 | -0.0232 |

该任务按 benchmark 文件等权的宏平均 AUPRC：sequential 0.9700，joint 0.8852（joint − sequential -0.0848）；sequential 在 4/4 个文件上 AUPRC 更高。

## 观察与解释

- 按各任务内部 benchmark 文件等权宏平均，sequential 的 AUPRC 在 PH、PT、PHT 均较高；它在 10 个文件中的 8 个 AUPRC 更高。joint 在 `PH/test_unseen_peptide` 和 `PT/test_unseen_tcr` 更好。
- PHT 的差距主要来自 `test_unseen_hla`：sequential AUROC/AUPRC/MCC/F1 为 0.9756/0.9507/0.8831/0.9425；joint 为 0.7962/0.6450/−0.1357/0.0352。joint 在该测试集的 `111` 召回只有 1.93%。该点同时提示 joint 的验证阈值在此分布上迁移较差；阈值依赖指标不应与排序指标混为一谈。
- `PHT/test_unseen_triple` 的 AUPRC sequential 较高（0.9354 vs 0.9123），但固定阈值下 joint 的 MCC/F1 略高（0.5563/0.6883 vs 0.5195/0.6767），体现排序能力与选定工作点并非同一指标。
- 若目标是跨 benchmark 的整体排序表现，当前这组测试更支持 sequential checkpoint。若目标集中在 PH unseen peptide 或 PT unseen TCR，joint 在对应集合领先。该结论只适用于这两个已测 checkpoint，不能替代多 seed 稳定性比较。

## 数据与小样本说明

- `PH/test_unseen_pair` 只有 64 条，单项指标波动会很大；`PHT/test_unseen_triple` 有 660 条，其中 class `010` 为 328 条、`111` 为 330 条，class `000` 与 `100` 各仅 1 条，因此这两个稀有类别的 FPR 估计不稳定。
- 评测器对所有测试文件执行了与 train/val 的记录级重叠检查，均通过。实体级 cold audit 发现 `PHT/test_unseen_tcr` 有 3 个 TCR 序列在训练集中出现（共 6,808 个不同 TCR），因此该集合并非严格的 TCR 序列冷启动；其余 claimed unseen entity 集合的已见数为 0。具体见各模型 `metrics.md`。
- PHT 的各 benchmark 测试集除主任务指标外，也保存了 class recall/FPR 和 PH→PHT、PT→PHT 一致性诊断。

## 阈值与产物

| 任务 | Sequential 阈值 | Joint 阈值 |
|---|---:|---:|
| PH | 0.36568317 | 0.44673607 |
| PT | 0.66366893 | 0.49963763 |
| PHT | 0.0002305067 | 0.00073218119 |

- [Sequential 详细指标与 PHT 一致性诊断](sequential/metrics.md)；[JSON 指标](sequential/metrics.json)。
- [Joint 详细指标与 PHT 一致性诊断](joint/metrics.md)；[JSON 指标](joint/metrics.json)。
- 两个模型目录均保留了每个测试样本的预测 CSV，可用于后续误差分析。
