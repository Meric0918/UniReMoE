# Stage Final joint 模型：PH/PT/PHT benchmark test 评测

评测日期：2026-11-14。评测对象为该训练运行按验证集 `mean_task_pr_auc` 选出的 `best.pt`。

## 运行与数据

| 项目 | 值 |
|---|---|
| 训练方式 | `joint` |
| 随机种子 | 42 |
| Checkpoint | `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final/seed_42/joint_20261110_160519/best.pt` |
| Checkpoint epoch | 7 |
| 该 checkpoint 的验证集 mean-task PR-AUC | 0.910381 |
| 阈值来源 | checkpoint 验证集；未使用 test 调阈值 |
| PH / PT / PHT 阈值 | `0.358465` / `0.569374` / `2.1445e-05` |
| Benchmark 文件数 / 保留样本 | 10 / 450,756（正类 225,378，负类 225,378） |
| 无效序列 / 重复行 | 0 / 0 |
| Benchmark 路径 | `dataset/{PH,PT,PHT}/benchmarks/test_*.csv` |

运行配置中的 benchmark 副本位于 `training_logs/stage_final_20261110_160519/data`；已逐文件与上述 `dataset` 源文件核对 SHA-256，内容一致。评测前复核了训练/验证泄漏，benchmark 序列缓存覆盖无缺失。

## 各 benchmark 结果

| 任务 / benchmark | 样本数 | AUROC | AUPR | Accuracy | MCC | F1 | 阈值 | 冷实体审计 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| PH / `test_unseen_hla` | 47,748 | 0.880611 | 0.850049 | 0.788180 | 0.583866 | 0.769781 | 0.358465 | hla: 0/21 已见 |
| PH / `test_unseen_pair` | 64 | 0.714844 | 0.636582 | 0.578125 | 0.184428 | 0.425532 | 0.358465 | 混合/组合划分 |
| PH / `test_unseen_peptide` | 62,764 | 0.966981 | 0.965377 | 0.911621 | 0.823854 | 0.913292 | 0.358465 | peptide: 0/41668 已见 |
| PT / `test_unseen_pair` | 10,274 | 0.743071 | 0.821518 | 0.766985 | 0.552700 | 0.732454 | 0.569374 | 混合/组合划分 |
| PT / `test_unseen_peptide` | 144,800 | 0.745228 | 0.783985 | 0.666906 | 0.378578 | 0.564095 | 0.569374 | peptide: 0/302 已见 |
| PT / `test_unseen_tcr` | 142,960 | 0.910939 | 0.908901 | 0.829673 | 0.659465 | 0.828034 | 0.569374 | tcr: 0/33061 已见 |
| PHT / `test_unseen_hla` | 19,670 | 0.983035 | 0.978085 | 0.931215 | 0.863355 | 0.932770 | 2.1445e-05 | hla: 0/22 已见 |
| PHT / `test_unseen_peptide` | 14,118 | 0.992297 | 0.992364 | 0.953393 | 0.906786 | 0.953393 | 2.1445e-05 | peptide: 0/268 已见 |
| PHT / `test_unseen_tcr` | 7,698 | 0.999422 | 0.999429 | 0.984282 | 0.968701 | 0.984413 | 2.1445e-05 | tcr: 3/6808 已见 |
| PHT / `test_unseen_triple` | 660 | 0.915716 | 0.911961 | 0.745455 | 0.537190 | 0.680608 | 2.1445e-05 | 混合/组合划分 |

## 按任务宏平均

各 benchmark split 等权算术平均，不按样本量加权；因此它与把各 split 合并后计算的 pooled 指标不同。

| 任务 | Benchmark 数 | 样本总数 | AUROC | AUPR | Accuracy | MCC | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PH | 3 | 110,576 | 0.854145 | 0.817336 | 0.759309 | 0.530716 | 0.702868 |
| PT | 3 | 298,034 | 0.799746 | 0.838135 | 0.754521 | 0.530248 | 0.708195 |
| PHT | 4 | 42,146 | 0.972618 | 0.970460 | 0.903586 | 0.819008 | 0.887796 |

三任务宏平均 AUPR（先对每个任务的 benchmark 等权平均，再对三任务等权平均）：**0.875310**。此数值仅为 benchmark 描述性汇总，不是训练时的验证集选模分数。

## PHT benchmark 一致性诊断

以下为 PHT 任务 test 样本上的诊断；`111 recall`、`000 FPR` 使用 checkpoint 的 PHT 阈值。违反率按 PHT、PH、PT 概率间的约束计算。

| PHT benchmark | 样本数 | 111 recall | 000 FPR | PH 层级约束违反率 | PT implication 违反率 |
|---|---:|---:|---:|---:|---:|
| `test_unseen_hla` | 19,670 | 95.43% | 9.19% | 46.74% | 1.62% |
| `test_unseen_peptide` | 14,118 | 95.34% | 4.65% | 0.37% | 4.48% |
| `test_unseen_tcr` | 7,698 | 99.27% | 2.39% | 0.94% | 8.34% |
| `test_unseen_triple` | 660 | 54.24% | 0.00% | 27.42% | 0.45% |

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
