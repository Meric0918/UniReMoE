# Stage Final sequential 模型：PH/PT/PHT benchmark test 评测

评测日期：2026-11-14。评测对象为该训练运行按验证集 `mean_task_pr_auc` 选出的 `best.pt`。

## 运行与数据

| 项目 | 值 |
|---|---|
| 训练方式 | `sequential` |
| 随机种子 | 42 |
| Checkpoint | `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final/seed_42/sequential_20261110_160519/best.pt` |
| Checkpoint epoch | 39 |
| 该 checkpoint 的验证集 mean-task PR-AUC | 0.886085 |
| 阈值来源 | checkpoint 验证集；未使用 test 调阈值 |
| PH / PT / PHT 阈值 | `0.253861` / `0.349533` / `3.2563e-07` |
| Benchmark 文件数 / 保留样本 | 10 / 450,756（正类 225,378，负类 225,378） |
| 无效序列 / 重复行 | 0 / 0 |
| Benchmark 路径 | `dataset/{PH,PT,PHT}/benchmarks/test_*.csv` |

运行配置中的 benchmark 副本位于 `training_logs/stage_final_20261110_160519/data`；已逐文件与上述 `dataset` 源文件核对 SHA-256，内容一致。评测前复核了训练/验证泄漏，benchmark 序列缓存覆盖无缺失。

## 各 benchmark 结果

| 任务 / benchmark | 样本数 | AUROC | AUPR | Accuracy | MCC | F1 | 阈值 | 冷实体审计 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| PH / `test_unseen_hla` | 47,748 | 0.817401 | 0.795123 | 0.699652 | 0.431566 | 0.629345 | 0.253861 | hla: 0/21 已见 |
| PH / `test_unseen_pair` | 64 | 0.715820 | 0.620766 | 0.515625 | 0.041416 | 0.279070 | 0.253861 | 混合/组合划分 |
| PH / `test_unseen_peptide` | 62,764 | 0.944688 | 0.941781 | 0.883851 | 0.767718 | 0.883468 | 0.253861 | peptide: 0/41668 已见 |
| PT / `test_unseen_pair` | 10,274 | 0.739543 | 0.798927 | 0.721238 | 0.468491 | 0.666434 | 0.349533 | 混合/组合划分 |
| PT / `test_unseen_peptide` | 144,800 | 0.716867 | 0.774391 | 0.689233 | 0.399640 | 0.629781 | 0.349533 | peptide: 0/302 已见 |
| PT / `test_unseen_tcr` | 142,960 | 0.832628 | 0.848073 | 0.767872 | 0.548881 | 0.739552 | 0.349533 | tcr: 0/33061 已见 |
| PHT / `test_unseen_hla` | 19,670 | 0.167195 | 0.362175 | 0.479715 | -0.075489 | 0.100387 | 3.2563e-07 | hla: 0/22 已见 |
| PHT / `test_unseen_peptide` | 14,118 | 0.989680 | 0.989903 | 0.943264 | 0.886909 | 0.942420 | 3.2563e-07 | peptide: 0/268 已见 |
| PHT / `test_unseen_tcr` | 7,698 | 0.999430 | 0.999456 | 0.989478 | 0.979063 | 0.989555 | 3.2563e-07 | tcr: 3/6808 已见 |
| PHT / `test_unseen_triple` | 660 | 0.910854 | 0.913945 | 0.781818 | 0.569193 | 0.765472 | 3.2563e-07 | 混合/组合划分 |

## 按任务宏平均

各 benchmark split 等权算术平均，不按样本量加权；因此它与把各 split 合并后计算的 pooled 指标不同。

| 任务 | Benchmark 数 | 样本总数 | AUROC | AUPR | Accuracy | MCC | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PH | 3 | 110,576 | 0.825970 | 0.785890 | 0.699709 | 0.413566 | 0.597294 |
| PT | 3 | 298,034 | 0.763013 | 0.807130 | 0.726115 | 0.472337 | 0.678589 |
| PHT | 4 | 42,146 | 0.766790 | 0.816370 | 0.798569 | 0.589919 | 0.699458 |

三任务宏平均 AUPR（先对每个任务的 benchmark 等权平均，再对三任务等权平均）：**0.803130**。此数值仅为 benchmark 描述性汇总，不是训练时的验证集选模分数。

## PHT benchmark 一致性诊断

以下为 PHT 任务 test 样本上的诊断；`111 recall`、`000 FPR` 使用 checkpoint 的 PHT 阈值。违反率按 PHT、PH、PT 概率间的约束计算。

| PHT benchmark | 样本数 | 111 recall | 000 FPR | PH 层级约束违反率 | PT implication 违反率 |
|---|---:|---:|---:|---:|---:|
| `test_unseen_hla` | 19,670 | 5.81% | 9.86% | 1.07% | 1.08% |
| `test_unseen_peptide` | 14,118 | 92.86% | 4.19% | 0.29% | 4.53% |
| `test_unseen_tcr` | 7,698 | 99.69% | 1.77% | 0.17% | 6.27% |
| `test_unseen_triple` | 660 | 71.21% | 0.00% | 27.42% | 0.61% |

## 数据文件校验

| 源文件 | 输入行 | 保留行 | 正类 | 重复行 | 无效序列 | SHA-256 前 12 位 |
|---|---:|---:|---:|---:|---:|---|
| `dataset/PH/benchmarks/test_unseen_hla.csv` | 47,748 | 47,748 | 23,874 | 0 | 0 | `78cae3b40ad7` |
| `dataset/PH/benchmarks/test_unseen_pair.csv` | 64 | 64 | 32 | 0 | 0 | `f6a7ad1845c6` |
| `dataset/PH/benchmarks/test_unseen_peptide.csv` | 62,764 | 62,764 | 31,382 | 0 | 0 | `344100c2711f` |
| `dataset/PT/benchmarks/test_unseen_pair.csv` | 10,274 | 10,274 | 5,137 | 0 | 0 | `f35e1de64b42` |
| `dataset/PT/benchmarks/test_unseen_peptide.csv` | 144,800 | 144,800 | 72,400 | 0 | 0 | `3df5284519d7` |
| `dataset/PT/benchmarks/test_unseen_tcr.csv` | 142,960 | 142,960 | 71,480 | 0 | 0 | `bfca9a02552e` |
| `dataset/PHT/benchmarks/test_unseen_hla.csv` | 19,670 | 19,670 | 9,835 | 0 | 0 | `f92fb20eac4f` |
| `dataset/PHT/benchmarks/test_unseen_peptide.csv` | 14,118 | 14,118 | 7,059 | 0 | 0 | `c3f031b5966d` |
| `dataset/PHT/benchmarks/test_unseen_tcr.csv` | 7,698 | 7,698 | 3,849 | 0 | 0 | `a9278c9907dd` |
| `dataset/PHT/benchmarks/test_unseen_triple.csv` | 660 | 660 | 330 | 0 | 0 | `e298bdf1dcc4` |

## 文件

各 benchmark 的逐样本预测 CSV 与本报告、`metrics.json` 位于同一目录：

- [`ph_test_unseen_hla_predictions.csv`](ph_test_unseen_hla_predictions.csv) — PH / `test_unseen_hla`
- [`ph_test_unseen_pair_predictions.csv`](ph_test_unseen_pair_predictions.csv) — PH / `test_unseen_pair`
- [`ph_test_unseen_peptide_predictions.csv`](ph_test_unseen_peptide_predictions.csv) — PH / `test_unseen_peptide`
- [`pt_test_unseen_pair_predictions.csv`](pt_test_unseen_pair_predictions.csv) — PT / `test_unseen_pair`
- [`pt_test_unseen_peptide_predictions.csv`](pt_test_unseen_peptide_predictions.csv) — PT / `test_unseen_peptide`
- [`pt_test_unseen_tcr_predictions.csv`](pt_test_unseen_tcr_predictions.csv) — PT / `test_unseen_tcr`
- [`pht_test_unseen_hla_predictions.csv`](pht_test_unseen_hla_predictions.csv) — PHT / `test_unseen_hla`
- [`pht_test_unseen_peptide_predictions.csv`](pht_test_unseen_peptide_predictions.csv) — PHT / `test_unseen_peptide`
- [`pht_test_unseen_tcr_predictions.csv`](pht_test_unseen_tcr_predictions.csv) — PHT / `test_unseen_tcr`
- [`pht_test_unseen_triple_predictions.csv`](pht_test_unseen_triple_predictions.csv) — PHT / `test_unseen_triple`

- [完整机器可读指标与 PHT 诊断](metrics.json)

## 解读提示

- PH `test_unseen_pair` 仅 64 行，单次指标方差较大；PHT `test_unseen_triple` 为 660 行。
- “冷实体审计”统计 benchmark 中声明的 unseen 实体在任一训练任务中出现的数量。若非 0，报告照实列出，不将该 split 称为严格冷启动。
- PHT 一致性违反率描述输出概率是否满足层级/蕴含关系，不等同于分类错误率。完整 class_code 分项及各 scope 见 `metrics.json`。

**需要关注：PHT `test_unseen_hla` 的 AUROC=0.167195、AUPR=0.362175，排序表现低于随机水平附近。** AUROC/AUPR 不由二分类阈值决定，因此此现象不能仅靠调阈值解释；建议结合逐样本预测和该子集数据进一步排查。
