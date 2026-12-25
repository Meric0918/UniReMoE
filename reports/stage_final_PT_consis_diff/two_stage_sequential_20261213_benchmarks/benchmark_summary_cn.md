# Stage Final PT Consistency Diff 两阶段 Sequential Benchmark 测试总结

## 评估设置

- Checkpoint：trained_model/PLM_Stage_final_PT_consis_diff/seed_42/two_stage_sequential_20261209_144845/phase2/best.pt
- 两阶段模式：第一阶段 PH/PT 交替训练，第二阶段 sequential。最佳 epoch 为 12。
- 验证集选模分数为 0.893244，按三任务 AUROC/AUPR 综合分数选择。
- 测试数据为 dataset/{PH,PT,PHT}/benchmarks/test_*.csv 的 10 个 benchmark test 集，共 450,756 条记录。
- MCC、F1 使用 checkpoint 保存的验证集阈值，测试集未参与阈值选择。
- 10 个测试 CSV 与训练审计快照中的对应文件 SHA-256 一致。
- 学得的一致性权重：PHT–PH 0.05001350，PHT–PT 0.02998650，容忍值固定为 0.05。

## 各 benchmark 测试指标

| 任务 / 测试集 | 样本数 | AUROC | AUPR | MCC | F1 | 验证阈值 |
|---|---:|---:|---:|---:|---:|---:|
| ph/test_unseen_hla | 47,748 | 0.835040 | 0.847168 | 0.535930 | 0.735512 | 0.13660839 |
| ph/test_unseen_pair | 64 | 0.684570 | 0.695240 | 0.139010 | 0.440000 | 0.13660839 |
| ph/test_unseen_peptide | 62,764 | 0.949957 | 0.947632 | 0.769767 | 0.887082 | 0.13660839 |
| pt/test_unseen_pair | 10,274 | 0.719914 | 0.793042 | 0.476556 | 0.641565 | 0.63793355 |
| pt/test_unseen_peptide | 144,800 | 0.723695 | 0.787129 | 0.432683 | 0.632344 | 0.63793355 |
| pt/test_unseen_tcr | 142,960 | 0.842039 | 0.855780 | 0.551459 | 0.725660 | 0.63793355 |
| pht/test_unseen_hla | 19,670 | 0.605458 | 0.539208 | -0.022577 | 0.126371 | 2.586743e-05 |
| pht/test_unseen_peptide | 14,118 | 0.996276 | 0.995964 | 0.961359 | 0.980768 | 2.586743e-05 |
| pht/test_unseen_tcr | 7,698 | 0.999635 | 0.999641 | 0.979805 | 0.989928 | 2.586743e-05 |
| pht/test_unseen_triple | 660 | 0.772819 | 0.822957 | 0.524953 | 0.676749 | 2.586743e-05 |

## 按任务 benchmark 宏平均

同一任务内各 benchmark 等权平均，不按样本数加权。

| 任务 | 测试集数 | 样本总数 | AUROC | AUPR | MCC | F1 |
|---|---:|---:|---:|---:|---:|---:|
| PH | 3 | 110,576 | 0.823189 | 0.830013 | 0.481569 | 0.687532 |
| PT | 3 | 298,034 | 0.761883 | 0.811984 | 0.486899 | 0.666523 |
| PHT | 4 | 42,146 | 0.843547 | 0.839442 | 0.610885 | 0.693454 |

一致性违反率和冷启动审计详情见同目录 metrics.md。完整指标在 metrics.json，逐样本预测文件为 *_predictions.csv。
