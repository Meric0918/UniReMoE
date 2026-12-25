# Stage Final PT Consis Diff Double 两阶段 Benchmark 测试总结

评估日期：2026-12-13。分别使用两阶段训练中第二阶段 Joint 与 Sequential 的最佳 checkpoint，对 PH、PT、PHT 的 10 个 benchmark test split 进行评估。每个模型共评估 450,756 条记录。

测试阈值来自各自 checkpoint 保存的验证集阈值，未在 test 集重新调阈值。训练数据快照中的 10 个 benchmark CSV 与 dataset/PH、PT、PHT/benchmarks 中对应文件已通过 SHA-256 核对一致。

## Checkpoint 与一致性参数

| 第二阶段模式 | 最佳 epoch | 验证集综合分 | Checkpoint |
|---|---:|---:|---|
| Joint | 4 | 0.901363 | /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_PT_consis_diff_double/seed_42/two_stage_joint_20261209_144914/phase2/best.pt |
| Sequential | 2 | 0.891933 | /home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_PT_consis_diff_double/seed_42/two_stage_sequential_20261209_144914/phase2/best.pt |

两项一致性权重之和固定为 0.10。

| 第二阶段模式 | PHT–PH 权重 | PHT–PH 容忍值 | PHT–PT 权重 | PHT–PT 容忍值 |
|---|---:|---:|---:|---:|
| Joint | 0.062502 | 0.030002 | 0.037498 | 0.070003 |
| Sequential | 0.062500 | 0.030000 | 0.037500 | 0.070000 |

## 各 benchmark 测试集指标

| 任务 | 测试集 | 样本数 | Joint AUROC | Joint AUPR | Joint MCC | Joint F1 | Sequential AUROC | Sequential AUPR | Sequential MCC | Sequential F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PH | unseen_hla | 47,748 | 0.885648 | 0.874314 | 0.626130 | 0.803068 | 0.871156 | 0.864783 | 0.597286 | 0.792640 |
| PH | unseen_pair | 64 | 0.583984 | 0.594588 | 0.034199 | 0.392157 | 0.592285 | 0.623736 | 0.106132 | 0.408163 |
| PH | unseen_peptide | 62,764 | 0.962529 | 0.957184 | 0.818342 | 0.911266 | 0.954346 | 0.948210 | 0.786143 | 0.895938 |
| PT | unseen_pair | 10,274 | 0.725182 | 0.806442 | 0.537470 | 0.689348 | 0.723117 | 0.797241 | 0.509265 | 0.659852 |
| PT | unseen_peptide | 144,800 | 0.756740 | 0.810220 | 0.472997 | 0.638211 | 0.765415 | 0.814457 | 0.484109 | 0.658454 |
| PT | unseen_tcr | 142,960 | 0.853612 | 0.866908 | 0.582356 | 0.754875 | 0.810385 | 0.836761 | 0.543075 | 0.710856 |
| PHT | unseen_hla | 19,670 | 0.574469 | 0.513381 | -0.087584 | 0.093822 | 0.866872 | 0.742267 | -0.053644 | 0.075949 |
| PHT | unseen_peptide | 14,118 | 0.991877 | 0.991122 | 0.927297 | 0.963977 | 0.995203 | 0.994829 | 0.948173 | 0.974163 |
| PHT | unseen_tcr | 7,698 | 0.999269 | 0.999273 | 0.970857 | 0.985474 | 0.999307 | 0.999329 | 0.977150 | 0.988598 |
| PHT | unseen_triple | 660 | 0.932025 | 0.924656 | 0.506370 | 0.683729 | 0.874054 | 0.876557 | 0.534665 | 0.678095 |

## 任务 benchmark 宏平均

每个任务内各 benchmark split 等权平均。宏平均不是合并所有 test 样本后的 pooled 指标。

| 任务 | Split 数 | 样本数 | Joint AUROC | Joint AUPR | Joint MCC | Joint F1 | Sequential AUROC | Sequential AUPR | Sequential MCC | Sequential F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PH | 3 | 110,576 | 0.810720 | 0.808695 | 0.492890 | 0.702164 | 0.805929 | 0.812243 | 0.496520 | 0.698914 |
| PT | 3 | 298,034 | 0.778511 | 0.827857 | 0.530941 | 0.694145 | 0.766305 | 0.816153 | 0.512150 | 0.676388 |
| PHT | 4 | 42,146 | 0.874410 | 0.857108 | 0.579235 | 0.681750 | 0.933859 | 0.903246 | 0.601586 | 0.679202 |

## 逐模型详细报告

- Joint 逐测试集指标、预测文件及一致性诊断：joint/metrics.md
- Sequential 逐测试集指标、预测文件及一致性诊断：sequential/metrics.md
