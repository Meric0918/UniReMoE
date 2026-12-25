# PLM Stage Final Gated：PH / PT / PHT Benchmark Test 评测总结

- 评测对象：`seed_42` 下的 joint 与 sequential 两个 `best.pt`，分别独立推理。
- 评测集：`dataset/{PH,PT,PHT}/benchmarks/test_*.csv`，共 10 个测试集；所有样本均完整评测。
- 指标：AUROC、AUPR、MCC、F1；分类阈值取各 checkpoint 保存的验证集阈值。
- 详情：[`joint/metrics.json`](joint/metrics.json) / [`joint/metrics.md`](joint/metrics.md)，[`sequential/metrics.json`](sequential/metrics.json) / [`sequential/metrics.md`](sequential/metrics.md)。逐样本预测 CSV 与对应 metrics 文件保存在同一目录。

## 检查点

| 模型 | 检查点 | 训练模式 | best epoch |
|---|---|---|---:|
| Joint | `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_gated/full/seed_42/joint_20261117_175043/best.pt` | `joint` | 7 |
| Sequential | `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_gated/full/seed_42/sequential_20261117_175043/best.pt` | `sequential` | 20 |

## PH

| Benchmark test | N | 正 / 负 | Joint AUROC / AUPR / MCC / F1 | Sequential AUROC / AUPR / MCC / F1 |
|---|---:|---:|---|---|
| `test_unseen_hla` | 47,748 | 23,874 / 23,874 | 0.8899 / 0.8702 / 0.6329 / 0.8118 | 0.8149 / 0.8057 / 0.4836 / 0.7222 |
| `test_unseen_pair` | 64 | 32 / 32 | 0.7246 / 0.7043 / 0.1443 / 0.4167 | 0.5791 / 0.5684 / 0.0658 / 0.4444 |
| `test_unseen_peptide` | 62,764 | 31,382 / 31,382 | 0.9678 / 0.9651 / 0.8174 / 0.9110 | 0.9443 / 0.9393 / 0.7520 / 0.8797 |

## PT

| Benchmark test | N | 正 / 负 | Joint AUROC / AUPR / MCC / F1 | Sequential AUROC / AUPR / MCC / F1 |
|---|---:|---:|---|---|
| `test_unseen_pair` | 10,274 | 5,137 / 5,137 | 0.7121 / 0.8113 / 0.5439 / 0.7209 | 0.7367 / 0.8197 / 0.5624 / 0.7225 |
| `test_unseen_peptide` | 144,800 | 72,400 / 72,400 | 0.7079 / 0.7559 / 0.3390 / 0.5363 | 0.6852 / 0.7538 / 0.3800 / 0.5766 |
| `test_unseen_tcr` | 142,960 | 71,480 / 71,480 | 0.9156 / 0.9132 / 0.6742 / 0.8417 | 0.8544 / 0.8762 / 0.6115 / 0.7851 |

## PHT

| Benchmark test | N | 正 / 负 | Joint AUROC / AUPR / MCC / F1 | Sequential AUROC / AUPR / MCC / F1 |
|---|---:|---:|---|---|
| `test_unseen_hla` | 19,670 | 9,835 / 9,835 | 0.6418 / 0.5239 / -0.1369 / 0.0507 | 0.8488 / 0.7182 / 0.7568 / 0.8829 |
| `test_unseen_peptide` | 14,118 | 7,059 / 7,059 | 0.9940 / 0.9936 / 0.9324 / 0.9665 | 0.9879 / 0.9885 / 0.8723 / 0.9348 |
| `test_unseen_tcr` | 7,698 | 3,849 / 3,849 | 0.9994 / 0.9995 / 0.9679 / 0.9840 | 0.9995 / 0.9995 / 0.9699 / 0.9850 |
| `test_unseen_triple` | 660 | 330 / 330 | 0.8451 / 0.8631 / 0.5388 / 0.6794 | 0.7889 / 0.8297 / 0.3134 / 0.6112 |

## 数据来源与审计说明

benchmark test 文件由评测数据根目录直接链接到仓库 `dataset/` 下对应文件，并逐文件与本次训练快照中的 benchmark 文件进行了字节级比较，内容一致。为通过与模型训练时一致的跨任务泄漏审计，train/val 检查使用该模型的训练快照；直接对当前 `dataset/` 全部 train/val 执行审计时，发现 `PHT/train.csv` 与 `PT/test.csv` 有 10 条跨任务监督重合，因此不能将当前 `dataset/` 的 train/val 作为模型训练数据审计依据。所有 benchmark test 均无重复/无效序列被过滤，样本正负数见上表；文件 SHA-256 记录在各自 `metrics.json` 中。

## 结果文件

- 联合训练模型：[`joint/`](joint/)（10 个预测 CSV、metrics JSON 与 metrics Markdown）
- 顺序训练模型：[`sequential/`](sequential/)（10 个预测 CSV、metrics JSON 与 metrics Markdown）
