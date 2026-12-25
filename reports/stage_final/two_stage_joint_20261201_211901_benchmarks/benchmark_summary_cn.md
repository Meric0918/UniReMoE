# Stage Final 两阶段 Joint 最佳模型 Benchmark 测试总结

## 评估设置

- 模型：`/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final/seed_42/two_stage_joint_20261201_211901/phase2/best.pt`
- 训练阶段：Phase 2；checkpoint epoch：7；训练模式：Joint
- 任务：PH、PT、PHT；标签策略：`triplet_full_supervision`。
- 测试数据：`dataset/PH/benchmarks`、`dataset/PT/benchmarks`、`dataset/PHT/benchmarks` 下的 10 个 `test_*.csv`，共 450,756 条记录（PH 110,576、PT 298,034、PHT 42,146）。
- 使用 checkpoint 保存的验证集阈值计算 MCC、F1；未在测试集上重新选阈值。各 benchmark 分开列示，不合并为 pooled 指标。
- 运行配置读取了与训练时一致的数据快照；该快照中的 10 个 benchmark 测试 CSV 与上述 `dataset/` 文件逐个 SHA-256 一致。

## 各测试集指标

| 任务/测试集 | 样本数 | AUROC | AUPR | MCC | F1 | 阈值 |
|---|---:|---:|---:|---:|---:|---:|
| PH / `test_unseen_hla` | 47,748 | 0.887257 | 0.880554 | 0.606960 | 0.788444 | 0.069541745 |
| PH / `test_unseen_pair` | 64 | 0.677734 | 0.661406 | 0.170996 | 0.470588 | 0.069541745 |
| PH / `test_unseen_peptide` | 62,764 | 0.963406 | 0.959742 | 0.812557 | 0.908654 | 0.069541745 |
| PT / `test_unseen_pair` | 10,274 | 0.720461 | 0.807291 | 0.523261 | 0.697777 | 0.65577704 |
| PT / `test_unseen_peptide` | 144,800 | 0.718926 | 0.789267 | 0.457391 | 0.635097 | 0.65577704 |
| PT / `test_unseen_tcr` | 142,960 | 0.864906 | 0.872371 | 0.583777 | 0.762556 | 0.65577704 |
| PHT / `test_unseen_hla` | 19,670 | 0.437582 | 0.457152 | -0.030684 | 0.100550 | 1.9947297e-06 |
| PHT / `test_unseen_peptide` | 14,118 | 0.981438 | 0.983227 | 0.844669 | 0.916524 | 1.9947297e-06 |
| PHT / `test_unseen_tcr` | 7,698 | 0.999557 | 0.999559 | 0.980778 | 0.990400 | 1.9947297e-06 |
| PHT / `test_unseen_triple` | 660 | 0.934059 | 0.929223 | 0.527504 | 0.679245 | 1.9947297e-06 |

## 结果与注意事项

- PHT 未见 HLA 集：AUROC 0.4376、AUPR 0.4572、MCC -0.0307、F1 0.1005。固定验证阈值下的分类指标与排序指标应一并解读。
- PH 未见配对集仅 64 条；PHT 未见三元组集仅 660 条。三元组类别数：000 1 条、010 328 条、100 1 条、111 330 条，稀有类别指标波动较大。
- PHT 未见 TCR 集含 6,808 个不同 TCR，其中 3 个在训练数据中出现，因此该集不满足严格 TCR 冷启动条件。
- 详细一致性约束诊断见同目录 `metrics.md`；完整指标、审计信息和逐样本预测见 `metrics.json` 与 `*_predictions.csv`。
