# Stage Final 两阶段 Sequential 最佳模型 Benchmark 测试总结

## 评估设置

- 模型：`/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final/seed_42/two_stage_sequential_20261201_211901/phase2/best.pt`
- 训练阶段：Phase 2；checkpoint epoch：14；训练模式：Sequential
- 任务：PH、PT、PHT；标签策略：`triplet_full_supervision`。
- 测试数据：`dataset/PH/benchmarks`、`dataset/PT/benchmarks`、`dataset/PHT/benchmarks` 下的 10 个 `test_*.csv`，共 450,756 条记录（PH 110,576、PT 298,034、PHT 42,146）。
- 使用 checkpoint 保存的验证集阈值计算 MCC、F1；未在测试集上重新选阈值。各 benchmark 分开列示，不合并为 pooled 指标。
- 运行配置读取了与训练时一致的数据快照；该快照中的 10 个 benchmark 测试 CSV 与上述 `dataset/` 文件逐个 SHA-256 一致。

## 各测试集指标

| 任务/测试集 | 样本数 | AUROC | AUPR | MCC | F1 | 阈值 |
|---|---:|---:|---:|---:|---:|---:|
| PH / `test_unseen_hla` | 47,748 | 0.846821 | 0.848873 | 0.527456 | 0.732285 | 0.1510278 |
| PH / `test_unseen_pair` | 64 | 0.706543 | 0.645226 | 0.176887 | 0.448980 | 0.1510278 |
| PH / `test_unseen_peptide` | 62,764 | 0.951106 | 0.948974 | 0.770740 | 0.887086 | 0.1510278 |
| PT / `test_unseen_pair` | 10,274 | 0.716296 | 0.793979 | 0.472197 | 0.659874 | 0.59925067 |
| PT / `test_unseen_peptide` | 144,800 | 0.741598 | 0.798006 | 0.439313 | 0.654140 | 0.59925067 |
| PT / `test_unseen_tcr` | 142,960 | 0.838478 | 0.852143 | 0.561125 | 0.741847 | 0.59925067 |
| PHT / `test_unseen_hla` | 19,670 | 0.851949 | 0.746600 | 0.083804 | 0.244224 | 0.0014103585 |
| PHT / `test_unseen_peptide` | 14,118 | 0.996584 | 0.996554 | 0.953629 | 0.976935 | 0.0014103585 |
| PHT / `test_unseen_tcr` | 7,698 | 0.999516 | 0.999550 | 0.977272 | 0.988663 | 0.0014103585 |
| PHT / `test_unseen_triple` | 660 | 0.880776 | 0.892029 | 0.518036 | 0.677903 | 0.0014103585 |

## 结果与注意事项

- PHT 未见 HLA 集：AUROC 0.8519、AUPR 0.7466、MCC 0.0838、F1 0.2442。固定验证阈值下的分类指标与排序指标应一并解读。
- PH 未见配对集仅 64 条；PHT 未见三元组集仅 660 条。三元组类别数：000 1 条、010 328 条、100 1 条、111 330 条，稀有类别指标波动较大。
- PHT 未见 TCR 集含 6,808 个不同 TCR，其中 3 个在训练数据中出现，因此该集不满足严格 TCR 冷启动条件。
- 详细一致性约束诊断见同目录 `metrics.md`；完整指标、审计信息和逐样本预测见 `metrics.json` 与 `*_predictions.csv`。
