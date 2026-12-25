# Stage Final PT Consistency Diff 两阶段 Benchmark 对比

Joint 与 Sequential 的第二阶段最佳 checkpoint 使用相同的 10 个测试集，每种模式共评估 450,756 条记录。MCC、F1 使用各自 checkpoint 保存的验证集阈值。

| 任务 | 指标 | Joint 宏平均 | Sequential 宏平均 |
|---|---|---:|---:|
| PH | AUROC | 0.817664 | 0.823189 |
| PH | AUPR | 0.823664 | 0.830013 |
| PH | MCC | 0.543066 | 0.481569 |
| PH | F1 | 0.730926 | 0.687532 |
| PT | AUROC | 0.775622 | 0.761883 |
| PT | AUPR | 0.823580 | 0.811984 |
| PT | MCC | 0.514478 | 0.486899 |
| PT | F1 | 0.686302 | 0.666523 |
| PHT | AUROC | 0.767057 | 0.843547 |
| PHT | AUPR | 0.806645 | 0.839442 |
| PHT | MCC | 0.597707 | 0.610885 |
| PHT | F1 | 0.674767 | 0.693454 |

| 第二阶段模式 | Best epoch | 验证选模分数 | PHT–PH 权重 | PHT–PT 权重 |
|---|---:|---:|---:|---:|
| joint | 6 | 0.903281 | 0.05000437 | 0.02999563 |
| sequential | 12 | 0.893244 | 0.05001350 | 0.02998650 |

逐测试集结果、一致性诊断、冷启动审计和逐样本预测分别见 two_stage_joint_20261213_benchmarks 和 two_stage_sequential_20261213_benchmarks。
