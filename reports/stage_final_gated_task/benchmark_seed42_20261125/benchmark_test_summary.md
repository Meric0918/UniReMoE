# PLM Stage Final Gated Task：PH/PT/PHT Benchmark 测试总结

评测日期：2026-11-25。共评测 PH、PT、PHT 下 10 个 `benchmarks/test_*.csv` 文件，
合计 **450,756** 条保留样本；所有测试集正负样本数相等：**是**。

## 检查点与评测设置

| 模型 | 训练模式 | 检查点 epoch | 检查点 | 验证集阈值（PH / PT / PHT） |
|---|---|---:|---|---|
| joint | joint | 8 | [best.pt](../../../trained_model/PLM_Stage_final_gated_task/seed_42/joint_20261123_215432/best.pt) | 0.394201 / 0.518912 / 0.000001 |
| sequential | sequential | 40 | [best.pt](../../../trained_model/PLM_Stage_final_gated_task/seed_42/sequential_20261123_215432/best.pt) | 0.358465 / 0.603932 / 0.000070 |

阈值来自各自 `best.pt` 中保存的验证集阈值；MCC、F1 等阈值指标按对应任务阈值计算。AUROC 与 AUPRC 不依赖阈值。

| 模型 | 详细指标 | 逐样本预测目录 |
|---|---|---|
| joint | [metrics.md](joint/metrics.md) · [metrics.json](joint/metrics.json) | [joint](joint/) |
| sequential | [metrics.md](sequential/metrics.md) · [metrics.json](sequential/metrics.json) | [sequential](sequential/) |

## PH

| Benchmark | N | Joint AUROC | Joint AUPRC | Joint MCC | Joint F1 | Sequential AUROC | Sequential AUPRC | Sequential MCC | Sequential F1 | 冷实体训练重叠* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `test_unseen_hla` | 47,748 | 0.7937 | 0.7926 | 0.4557 | 0.6725 | 0.8660 | 0.8599 | 0.5851 | 0.7824 | hla: 0/21 (0.000%) |
| `test_unseen_pair` | 64 | 0.6328 | 0.5873 | 0.0756 | 0.3478 | 0.6133 | 0.6023 | -0.0658 | 0.3704 | 组合测试 |
| `test_unseen_peptide` | 62,764 | 0.9682 | 0.9656 | 0.8220 | 0.9128 | 0.9504 | 0.9463 | 0.7762 | 0.8902 | peptide: 0/41668 (0.000%) |

## PT

| Benchmark | N | Joint AUROC | Joint AUPRC | Joint MCC | Joint F1 | Sequential AUROC | Sequential AUPRC | Sequential MCC | Sequential F1 | 冷实体训练重叠* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `test_unseen_pair` | 10,274 | 0.7548 | 0.8208 | 0.5396 | 0.7049 | 0.7606 | 0.8179 | 0.5402 | 0.7091 | 组合测试 |
| `test_unseen_peptide` | 144,800 | 0.7199 | 0.7516 | 0.3289 | 0.4876 | 0.7259 | 0.7719 | 0.3992 | 0.5766 | peptide: 0/302 (0.000%) |
| `test_unseen_tcr` | 142,960 | 0.9078 | 0.9057 | 0.6525 | 0.8274 | 0.8536 | 0.8634 | 0.5897 | 0.7640 | tcr: 0/33061 (0.000%) |

## PHT

| Benchmark | N | Joint AUROC | Joint AUPRC | Joint MCC | Joint F1 | Sequential AUROC | Sequential AUPRC | Sequential MCC | Sequential F1 | 冷实体训练重叠* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `test_unseen_hla` | 19,670 | 0.9599 | 0.8881 | 0.8498 | 0.9264 | 0.9861 | 0.9886 | 0.8247 | 0.9142 | hla: 0/22 (0.000%) |
| `test_unseen_peptide` | 14,118 | 0.9933 | 0.9923 | 0.9197 | 0.9603 | 0.9700 | 0.9751 | 0.8331 | 0.9096 | peptide: 0/268 (0.000%) |
| `test_unseen_tcr` | 7,698 | 0.9991 | 0.9992 | 0.9558 | 0.9780 | 0.9991 | 0.9992 | 0.9743 | 0.9871 | tcr: 3/6808 (0.044%) |
| `test_unseen_triple` | 660 | 0.8907 | 0.8988 | 0.4893 | 0.7033 | 0.9164 | 0.9019 | 0.5388 | 0.7365 | 组合测试 |

*冷实体训练重叠按 benchmark 名称声明的实体统计，统计唯一序列中在训练任务池出现的数量；组合类 benchmark 标为“组合测试”。

## Benchmark 宏平均

每个 benchmark 文件等权平均（不是按样本数加权）。按 AUPRC 逐文件比较，sequential 在 10 项中有 6 项更高。

| 任务 | 模型 | AUROC | AUPRC | MCC | F1 |
|---|---|---:|---:|---:|---:|
| PH | joint | 0.7982 | 0.7818 | 0.4511 | 0.6444 |
| PH | sequential | 0.8099 | 0.8028 | 0.4318 | 0.6810 |
| PT | joint | 0.7942 | 0.8261 | 0.5070 | 0.6733 |
| PT | sequential | 0.7800 | 0.8177 | 0.5097 | 0.6832 |
| PHT | joint | 0.9607 | 0.9446 | 0.8036 | 0.8920 |
| PHT | sequential | 0.9679 | 0.9662 | 0.7927 | 0.8869 |

## 数据与审计说明

- 评测配置见 [`eval_config.yaml`](eval_config.yaml)，其 `data_root` 指向模型训练快照 `training_logs/stage_final_20261110_160519/data`；10 个 benchmark 文件与 `dataset/{PH,PT,PHT}/benchmarks/` 对应文件的 SHA-256 一致，清单见 [`dataset_test_sha256.txt`](dataset_test_sha256.txt)。训练/验证重叠审计使用模型训练快照；当前 `dataset/PHT/train.csv` 与该快照中的 PHT 训练集不一致。
- 所有测试文件均被完整解析，未因序列非法或重复而丢弃记录；两模型对每个文件的样本数和标签数一致。
- `PHT/test_unseen_tcr` 中 6,808 个唯一 TCR 有 3 个在任一训练任务池出现过（3/6,808，0.044%）；因此该集合并非完全严格冷启动。其他有声明冷实体的 benchmark 在训练任务池的对应实体重叠为 0。
- `PH/test_unseen_pair` 只有 64 条，`PHT/test_unseen_triple` 有 660 条；解读这两项指标时应考虑样本量较小。
