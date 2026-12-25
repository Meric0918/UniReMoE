# Stage Standard MoE 最佳模型：PH、PT、PHT Benchmark 测试报告

生成时间：2026-11-11T20:03:41.762621+08:00。本报告使用 SwanLab run `o2ohcvou` 的第 **23 轮最佳模型**，直接读取 `dataset/PH/benchmarks`、`dataset/PT/benchmarks`、`dataset/PHT/benchmarks` 下全部 `test_*.csv`。

共评估 **10 个测试文件**，原始 450,756 行；按训练时相同的序列规则过滤 0 行无效序列、去重 0 行，保留 **450,756 个文件内样本**。这里的总数是各文件样本数之和，不表示跨文件去重后的独立样本数。

## 1. 测试结果

主表使用检查点中固定的验证集 MCC 最优阈值，未在任何测试集上重新搜索阈值、校准或选模。PR-AUC 为 precision–recall 曲线的梯形积分，与训练选模口径相同；不是 average precision。正例比例用于辅助解读类别不平衡，单类别数据的 AUROC 和 PR-AUC 记为“—”。

| 任务 / 测试集 | N | 正例比例 | AUROC | PR-AUC | Accuracy | F1 | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ph/test_unseen_hla | 47,748 | 50.00% | 0.770978 | 0.747646 | 0.665850 | 0.587822 | 0.358379 |
| ph/test_unseen_pair | 64 | 50.00% | 0.653320 | 0.653985 | 0.515625 | 0.367347 | 0.035377 |
| ph/test_unseen_peptide | 62,764 | 50.00% | 0.943052 | 0.941672 | 0.874307 | 0.876806 | 0.749231 |
| pt/test_unseen_pair | 10,274 | 50.00% | 0.719493 | 0.771726 | 0.664298 | 0.556285 | 0.376192 |
| pt/test_unseen_peptide | 144,800 | 50.00% | 0.700276 | 0.730336 | 0.637113 | 0.531717 | 0.307099 |
| pt/test_unseen_tcr | 142,960 | 50.00% | 0.825356 | 0.840246 | 0.759744 | 0.728797 | 0.533569 |
| pht/test_unseen_hla | 19,670 | 50.00% | 0.552703 | 0.472422 | 0.458414 | 0.041910 | -0.168355 |
| pht/test_unseen_peptide | 14,118 | 50.00% | 0.994277 | 0.992790 | 0.965363 | 0.965687 | 0.930892 |
| pht/test_unseen_tcr | 7,698 | 50.00% | 0.999557 | 0.999549 | 0.987529 | 0.987661 | 0.975280 |
| pht/test_unseen_triple | 660 | 50.00% | 0.931869 | 0.913121 | 0.769697 | 0.719557 | 0.577581 |

![Benchmark 测试指标](benchmark_metrics.png)

### 按任务的 benchmark 宏平均

以下对同一任务的各 benchmark 指标做等权算术平均；缺失指标不计入该指标的平均。这不是合并预测后重算的指标，也不是训练选模使用的验证集分数。

| 任务 | 文件数 | N 合计 | AUROC | PR-AUC | Accuracy | F1 | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PH | 3 | 110,576 | 0.789117 | 0.781101 | 0.685261 | 0.610658 | 0.380996 |
| PT | 3 | 298,034 | 0.748375 | 0.780769 | 0.687052 | 0.605600 | 0.405620 |
| PHT | 4 | 42,146 | 0.869601 | 0.844471 | 0.795251 | 0.678704 | 0.578849 |

### 结果解读

- PH：最高 PR-AUC 为 `ph/test_unseen_peptide` 的 **0.941672**；最低为 `ph/test_unseen_pair` 的 **0.653985**。
- PT：最高 PR-AUC 为 `pt/test_unseen_tcr` 的 **0.840246**；最低为 `pt/test_unseen_peptide` 的 **0.730336**。
- PHT：最高 PR-AUC 为 `pht/test_unseen_tcr` 的 **0.999549**；最低为 `pht/test_unseen_hla` 的 **0.472422**。
- **主要短板是 PHT unseen HLA**：AUROC 0.552703、PR-AUC 0.472422、MCC -0.168355，在保存阈值下正例召回率仅 2.37%。AUROC 和 PR-AUC 不依赖分类阈值，因此该集的排序能力不足不能仅靠更换阈值解决。
- PHT unseen triple 的 AUROC 为 0.931869、PR-AUC 为 0.913121，但固定阈值下 Recall 为 59.09%，说明排序指标与实际召回应同时报告。
- PHT unseen TCR 的高分需结合冷启动审计解读：其中 3 个唯一 TCR 在其他任务训练池中已见；本报告没有删去这些样本，也没有将整个文件标为严格跨任务 TCR 冷启动。

本次各测试文件的正负样本比例均为 1:1；不同划分的序列、实体和来源构成不同，不能仅按 PR-AUC 大小把某种实体泛化能力直接排序。PH unseen pair 仅有 64 条样本，相关结果和等权宏平均应结合样本量解读。文件名中的 unseen 声明是否对整个多任务训练池成立，见第 4 节。

## 2. 模型、阈值与运行设置

| 项目 | 值 |
| --- | --- |
| Checkpoint | `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_standard_moe/seed_42/sequential_20261110_220010/best.pt` |
| Checkpoint SHA-256 | `7d45de4b28447aa6cd80ec8c4a28c0efb6fcc8e1f60b210915d359e119b3db44` |
| 架构 | `stage_standard_moe_v1` |
| 最佳轮次 / global step | 23 / 739036 |
| 验证选模指标 | 三任务 PR-AUC 等权均值：0.883051326 |
| 下游参数 / 专家参数 | 12,115,475 / 3,154,944 |
| 路由温度 / 一致性 margin | 1.0 / 0.05 |
| 训练与验证数据指纹 | `5b06282d94a7000e9fdf9c1e0d05168e1c71cb107b9f0674194eb1d9ec0d9fd5` |
| GPU / Torch / CUDA runtime | NVIDIA GeForce RTX 4090 / 2.6.0+cu124 / 12.4 |
| 精度 / batch size / workers / seed | bf16 / 256 / 2 / 42 |
| 总耗时（包括审计、推理和 CSV 校验） | 278.0 秒 |

| 任务 | 固定验证阈值 |
| --- | --- |
| PH | 0.172171846032 |
| PT | 0.426321595907 |
| PHT | 0.000102299862192 |

所有序列使用训练时的冻结 PLM 残基缓存；逐项检查编码器指纹、缓存维度和序列覆盖，严格加载下游模型权重。评估时关闭 dropout，并沿用训练验证时的 bf16 推理设置。

## 3. 数据处理与标签分布

序列合法性、长度上限、归一化及文件内去重规则复用训练阶段的数据读取器。所有被剔除的原始行号和原因记录在 [benchmark_audit.json](benchmark_audit.json)。

| 任务 / 测试集 | 原始行 | 无效序列 | 重复行 | 保留行 | 正例 | 负例 |
| --- | --- | --- | --- | --- | --- | --- |
| ph/test_unseen_hla | 47748 | 0 | 0 | 47748 | 23874 | 23874 |
| ph/test_unseen_pair | 64 | 0 | 0 | 64 | 32 | 32 |
| ph/test_unseen_peptide | 62764 | 0 | 0 | 62764 | 31382 | 31382 |
| pt/test_unseen_pair | 10274 | 0 | 0 | 10274 | 5137 | 5137 |
| pt/test_unseen_peptide | 144800 | 0 | 0 | 144800 | 72400 | 72400 |
| pt/test_unseen_tcr | 142960 | 0 | 0 | 142960 | 71480 | 71480 |
| pht/test_unseen_hla | 19670 | 0 | 0 | 19670 | 9835 | 9835 |
| pht/test_unseen_peptide | 14118 | 0 | 0 | 14118 | 7059 | 7059 |
| pht/test_unseen_tcr | 7698 | 0 | 0 | 7698 | 3849 | 3849 |
| pht/test_unseen_triple | 660 | 0 | 0 | 660 | 330 | 330 |

## 4. 样本重叠与冷启动审计

审计读取 checkpoint 实际使用的 `training_logs/stage_final_20261110_160519/data` 下 PH、PT、PHT 的训练和验证文件。所有 benchmark 均检查本任务的完整输入组合是否与实际训练或验证集重叠；PH、PT 还检查 PHT 辅助监督投影到对应二元配对后是否造成训练泄漏。

| 任务 / 测试集 | 完整组合重叠：训练 | 完整组合重叠：验证 | 含 PHT 投影的训练配对重叠 |
| --- | --- | --- | --- |
| ph/test_unseen_hla | 0 | 0 | 0 |
| ph/test_unseen_pair | 0 | 0 | 0 |
| ph/test_unseen_peptide | 0 | 0 | 0 |
| pt/test_unseen_pair | 0 | 0 | 0 |
| pt/test_unseen_peptide | 0 | 0 | 0 |
| pt/test_unseen_tcr | 0 | 0 | 0 |
| pht/test_unseen_hla | 0 | 0 | 不适用 |
| pht/test_unseen_peptide | 0 | 0 | 不适用 |
| pht/test_unseen_tcr | 0 | 0 | 不适用 |
| pht/test_unseen_triple | 0 | 0 | 不适用 |

| 任务 / 测试集 | 文件名声称未见的实体 | 唯一实体数 | 在任一任务训练池中已见 | 严格跨任务实体冷启动 |
| --- | --- | --- | --- | --- |
| ph/test_unseen_hla | hla | 21 | 0 | 是 |
| ph/test_unseen_pair | pair / triple 组合 | — | — | 所有组成实体也均未见 |
| ph/test_unseen_peptide | peptide | 41668 | 0 | 是 |
| pt/test_unseen_pair | pair / triple 组合 | — | — | 所有组成实体也均未见 |
| pt/test_unseen_peptide | peptide | 302 | 0 | 是 |
| pt/test_unseen_tcr | tcr | 33061 | 0 | 是 |
| pht/test_unseen_hla | hla | 22 | 0 | 是 |
| pht/test_unseen_peptide | peptide | 268 | 0 | 是 |
| pht/test_unseen_tcr | tcr | 6808 | 3 | 否 |
| pht/test_unseen_triple | pair / triple 组合 | — | — | 所有组成实体也均未见 |

| 任务 / 测试集 | peptide：唯一 / 已见 | HLA：唯一 / 已见 | TCR：唯一 / 已见 |
| --- | --- | --- | --- |
| ph/test_unseen_hla | 43116 / 23758 | 21 / 0 | 不适用 |
| ph/test_unseen_pair | 55 / 0 | 16 / 0 | 不适用 |
| ph/test_unseen_peptide | 41668 / 0 | 99 / 99 | 不适用 |
| pt/test_unseen_pair | 193 / 0 | 不适用 | 9382 / 0 |
| pt/test_unseen_peptide | 302 / 0 | 不适用 | 91003 / 77122 |
| pt/test_unseen_tcr | 1410 / 1407 | 不适用 | 33061 / 0 |
| pht/test_unseen_hla | 877 / 856 | 22 / 0 | 18932 / 18562 |
| pht/test_unseen_peptide | 268 / 0 | 74 / 74 | 12902 / 5864 |
| pht/test_unseen_tcr | 860 / 828 | 93 / 93 | 6808 / 3 |
| pht/test_unseen_triple | 28 / 0 | 14 / 0 | 644 / 0 |

**以下划分不能解释为严格的跨任务实体冷启动：** `pht/test_unseen_tcr`。其测试组合虽未见，部分目标实体已通过其他任务进入训练。

进一步核对发现，这 3 个 TCR 来自 PT 训练池，涉及 3 / 7,698 条测试记录（0.0390%）。该重叠比例很小，本报告不将高分归因于这几条记录；具体序列和任务来源见 [重叠详情](pht_unseen_tcr_overlap_details.json)。

所有实体的完整审计结果（peptide、HLA、TCR）见 [benchmark_audit.json](benchmark_audit.json)。

## 5. 固定阈值下的错误构成与概率校准

| 任务 / 测试集 | Precision | Recall | Specificity | TP | FP | TN | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ph/test_unseen_hla | 0.766903 | 0.476544 | 0.855156 | 11377 | 3458 | 20416 | 12497 |
| ph/test_unseen_pair | 0.529412 | 0.281250 | 0.750000 | 9 | 8 | 24 | 23 |
| ph/test_unseen_peptide | 0.859715 | 0.894589 | 0.854025 | 28074 | 4581 | 26801 | 3308 |
| pt/test_unseen_pair | 0.820182 | 0.420868 | 0.907728 | 2162 | 474 | 4663 | 2975 |
| pt/test_unseen_peptide | 0.749359 | 0.412044 | 0.862182 | 29832 | 9978 | 62422 | 42568 |
| pt/test_unseen_tcr | 0.836551 | 0.645635 | 0.873853 | 46150 | 9017 | 62463 | 25330 |
| pht/test_unseen_hla | 0.181464 | 0.023691 | 0.893137 | 233 | 1051 | 8784 | 9602 |
| pht/test_unseen_peptide | 0.956758 | 0.974784 | 0.955943 | 6881 | 311 | 6748 | 178 |
| pht/test_unseen_tcr | 0.977359 | 0.998181 | 0.976877 | 3842 | 89 | 3760 | 7 |
| pht/test_unseen_triple | 0.919811 | 0.590909 | 0.948485 | 195 | 17 | 313 | 135 |

| 任务 / 测试集 | BCE（logits） | NLL（概率） | Brier | ECE |
| --- | --- | --- | --- | --- |
| ph/test_unseen_hla | 1.737522 | 1.735767 | 0.320781 | 0.298611 |
| ph/test_unseen_pair | 3.052469 | 3.052469 | 0.406399 | 0.414534 |
| ph/test_unseen_peptide | 0.469293 | 0.468909 | 0.101889 | 0.080833 |
| pt/test_unseen_pair | 1.130368 | 1.130344 | 0.268933 | 0.231160 |
| pt/test_unseen_peptide | 1.021317 | 1.021317 | 0.283053 | 0.231166 |
| pt/test_unseen_tcr | 0.766439 | 0.766436 | 0.198199 | 0.146974 |
| pht/test_unseen_hla | 9.353563 | 7.905423 | 0.508468 | 0.507134 |
| pht/test_unseen_peptide | 0.506314 | 0.505903 | 0.081667 | 0.079607 |
| pht/test_unseen_tcr | 0.085889 | 0.085889 | 0.018402 | 0.016286 |
| pht/test_unseen_triple | 3.185735 | 3.155465 | 0.325873 | 0.322279 |

BCE 直接从 logits 计算；NLL 从截断到 `[1e-7, 1-1e-7]` 的概率计算，极端预测下两者可能不同。ECE 使用 15 个等样本数分箱，以概率 0.5 定义类别和置信度，沿用项目实现；它不使用任务的 MCC 最优阈值。

### 预先固定阈值 0.5 的辅助对照

本表仅展示统一阈值 0.5 的结果，帮助判断从验证到测试的阈值迁移问题；主结果仍使用 checkpoint 阈值，不根据测试表现选择阈值。

| 任务 / 测试集 | 保存阈值 Accuracy | 0.5 Accuracy | 保存阈值 F1 | 0.5 F1 | 保存阈值 MCC | 0.5 MCC |
| --- | --- | --- | --- | --- | --- | --- |
| ph/test_unseen_hla | 0.665850 | 0.631293 | 0.587822 | 0.491728 | 0.358379 | 0.314209 |
| ph/test_unseen_pair | 0.515625 | 0.593750 | 0.367347 | 0.409091 | 0.035377 | 0.240192 |
| ph/test_unseen_peptide | 0.874307 | 0.877159 | 0.876806 | 0.874369 | 0.749231 | 0.755063 |
| pt/test_unseen_pair | 0.664298 | 0.654273 | 0.556285 | 0.524880 | 0.376192 | 0.367909 |
| pt/test_unseen_peptide | 0.637113 | 0.628557 | 0.531717 | 0.498859 | 0.307099 | 0.300501 |
| pt/test_unseen_tcr | 0.759744 | 0.754806 | 0.728797 | 0.716622 | 0.533569 | 0.529189 |
| pht/test_unseen_hla | 0.458414 | 0.489171 | 0.041910 | 0.003768 | -0.168355 | -0.096478 |
| pht/test_unseen_peptide | 0.965363 | 0.910115 | 0.965687 | 0.902046 | 0.930892 | 0.831594 |
| pht/test_unseen_tcr | 0.987529 | 0.978176 | 0.987661 | 0.977731 | 0.975280 | 0.957119 |
| pht/test_unseen_triple | 0.769697 | 0.666667 | 0.719557 | 0.506726 | 0.577581 | 0.437889 |

## 6. PHT 类别表现与一致性

`class_code` 按 `(PH, PT, PHT)` 排列。`111` 报告召回率，其他类别报告 PHT 假阳性率；样本数为 0 的类别记为“—”。

| PHT 测试集 | 类别 | N | 指标 | 值 |
| --- | --- | --- | --- | --- |
| pht/test_unseen_hla | 000 | 9833 | FPR | 10.69% |
| pht/test_unseen_hla | 010 | 1 | FPR | 0.00% |
| pht/test_unseen_hla | 100 | 1 | FPR | 0.00% |
| pht/test_unseen_hla | 111 | 9835 | Recall | 2.37% |
| pht/test_unseen_peptide | 000 | 7057 | FPR | 4.39% |
| pht/test_unseen_peptide | 010 | 1 | FPR | 0.00% |
| pht/test_unseen_peptide | 100 | 1 | FPR | 100.00% |
| pht/test_unseen_peptide | 111 | 7059 | Recall | 97.48% |
| pht/test_unseen_tcr | 000 | 3847 | FPR | 2.29% |
| pht/test_unseen_tcr | 010 | 1 | FPR | 0.00% |
| pht/test_unseen_tcr | 100 | 1 | FPR | 100.00% |
| pht/test_unseen_tcr | 111 | 3849 | Recall | 99.82% |
| pht/test_unseen_triple | 000 | 1 | FPR | 0.00% |
| pht/test_unseen_triple | 010 | 328 | FPR | 4.88% |
| pht/test_unseen_triple | 100 | 1 | FPR | 100.00% |
| pht/test_unseen_triple | 111 | 330 | Recall | 59.09% |

`hierarchy` 检查 `pPHT > pPH + 0.05`；`pt_implication` 检查 `pPHT > pPT + 0.05`。`all` 表示所有样本；`applicable` 是具有完整标签且符合该定向约束的样本，`positive` 和 `negative` 是其中的正、负类别子集。违反率基于连续概率，与分类阈值无关。

| PHT 测试集 | 约束 | 范围 | N | 违反率 | 平均超出量 |
| --- | --- | --- | --- | --- | --- |
| pht/test_unseen_hla | hierarchy | all | 19670 | 0.56% | 0.001514 |
| pht/test_unseen_hla | hierarchy | applicable | 19669 | 0.56% | 0.001514 |
| pht/test_unseen_hla | hierarchy | positive | 9835 | 0.20% | 0.000935 |
| pht/test_unseen_hla | hierarchy | negative | 9834 | 0.92% | 0.002093 |
| pht/test_unseen_hla | pt_implication | all | 19670 | 1.77% | 0.006942 |
| pht/test_unseen_hla | pt_implication | applicable | 19669 | 1.77% | 0.006943 |
| pht/test_unseen_hla | pt_implication | positive | 9835 | 0.06% | 0.000171 |
| pht/test_unseen_hla | pt_implication | negative | 9834 | 3.48% | 0.013715 |
| pht/test_unseen_peptide | hierarchy | all | 14118 | 0.48% | 0.001765 |
| pht/test_unseen_peptide | hierarchy | applicable | 14117 | 0.48% | 0.001765 |
| pht/test_unseen_peptide | hierarchy | positive | 7059 | 0.41% | 0.000991 |
| pht/test_unseen_peptide | hierarchy | negative | 7058 | 0.55% | 0.002540 |
| pht/test_unseen_peptide | pt_implication | all | 14118 | 5.23% | 0.018482 |
| pht/test_unseen_peptide | pt_implication | applicable | 14117 | 5.23% | 0.018483 |
| pht/test_unseen_peptide | pt_implication | positive | 7059 | 9.24% | 0.032667 |
| pht/test_unseen_peptide | pt_implication | negative | 7058 | 1.23% | 0.004297 |
| pht/test_unseen_tcr | hierarchy | all | 7698 | 0.56% | 0.001153 |
| pht/test_unseen_tcr | hierarchy | applicable | 7697 | 0.56% | 0.001153 |
| pht/test_unseen_tcr | hierarchy | positive | 3849 | 0.83% | 0.001666 |
| pht/test_unseen_tcr | hierarchy | negative | 3848 | 0.29% | 0.000639 |
| pht/test_unseen_tcr | pt_implication | all | 7698 | 8.27% | 0.017842 |
| pht/test_unseen_tcr | pt_implication | applicable | 7697 | 8.28% | 0.017844 |
| pht/test_unseen_tcr | pt_implication | positive | 3849 | 16.26% | 0.034861 |
| pht/test_unseen_tcr | pt_implication | negative | 3848 | 0.29% | 0.000823 |
| pht/test_unseen_triple | hierarchy | all | 660 | 19.70% | 0.161027 |
| pht/test_unseen_triple | hierarchy | applicable | 659 | 19.73% | 0.161271 |
| pht/test_unseen_triple | hierarchy | positive | 330 | 38.18% | 0.318813 |
| pht/test_unseen_triple | hierarchy | negative | 329 | 1.22% | 0.003250 |
| pht/test_unseen_triple | pt_implication | all | 660 | 0.76% | 0.001480 |
| pht/test_unseen_triple | pt_implication | applicable | 332 | 0.00% | 0.000000 |
| pht/test_unseen_triple | pt_implication | positive | 330 | 0.00% | 0.000000 |
| pht/test_unseen_triple | pt_implication | negative | 2 | 0.00% | 0.000000 |

## 7. 当前任务分支的专家平均权重

这里只列出与测试任务同名分支的路由结果；PHT 输入下 PH、PT 分支的路由和融合统计也保存在 metrics.json。每个样本选择两个专家，平均权重包含未选择时的零权重，各行约等于 100%。

| 任务 / 测试集 | E0 | E1 | E2 | E3 | 平均路由熵 |
| --- | --- | --- | --- | --- | --- |
| ph/test_unseen_hla | 38.85% | 24.19% | 30.49% | 6.46% | 0.507785 |
| ph/test_unseen_pair | 20.83% | 55.62% | 22.12% | 1.43% | 0.382816 |
| ph/test_unseen_peptide | 31.72% | 16.42% | 28.06% | 23.79% | 0.294564 |
| pt/test_unseen_pair | 37.52% | 9.12% | 0.00% | 53.36% | 0.364791 |
| pt/test_unseen_peptide | 40.89% | 3.86% | 0.00% | 55.25% | 0.427968 |
| pt/test_unseen_tcr | 53.90% | 3.59% | 0.01% | 42.50% | 0.347178 |
| pht/test_unseen_hla | 0.70% | 20.00% | 78.40% | 0.90% | 0.208982 |
| pht/test_unseen_peptide | 0.06% | 24.28% | 35.75% | 39.91% | 0.189656 |
| pht/test_unseen_tcr | 0.10% | 18.22% | 37.40% | 44.28% | 0.185060 |
| pht/test_unseen_triple | 0.00% | 16.56% | 66.64% | 16.80% | 0.401545 |

## 8. 复现与产物

从项目根目录执行：

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
  /home/mjp/miniconda3/envs/unifyimmun/bin/python \
  reports/stage_standard_moe/run_o2ohcvou_benchmarks_20261111/run_benchmarks.py \
  --checkpoint trained_model/PLM_Stage_standard_moe/seed_42/sequential_20261110_220010/best.pt \
  --config training_logs/stage_standard_moe_20261110_220010/config.yaml \
  --benchmark-root dataset --device cuda --num-workers 2 \
  --output-dir reports/stage_standard_moe/run_o2ohcvou_benchmarks_reproduce
```

本次原始运行参数和环境保存在 [metrics.json](metrics.json)；有效配置见 [effective_config.json](effective_config.json)，完整运行日志见 [evaluation.log](evaluation.log)。

- [metrics.json](metrics.json)：所有指标、混淆矩阵、模型哈希、环境、耗时、路由、融合和一致性统计。
- [summary.csv](summary.csv)：按任务等权 benchmark 宏平均。
- [training_audit.json](training_audit.json)：实际训练与验证数据审计。
- [benchmark_audit.json](benchmark_audit.json)：原始测试文件 SHA-256、过滤记录、重叠与冷启动审计。
- [benchmark_metrics.png](benchmark_metrics.png) / [SVG](benchmark_metrics.svg)：测试指标图。

- `ph/test_unseen_hla` 逐样本预测：[ph_test_unseen_hla_predictions.csv](ph_test_unseen_hla_predictions.csv)。
- `ph/test_unseen_pair` 逐样本预测：[ph_test_unseen_pair_predictions.csv](ph_test_unseen_pair_predictions.csv)。
- `ph/test_unseen_peptide` 逐样本预测：[ph_test_unseen_peptide_predictions.csv](ph_test_unseen_peptide_predictions.csv)。
- `pt/test_unseen_pair` 逐样本预测：[pt_test_unseen_pair_predictions.csv](pt_test_unseen_pair_predictions.csv)。
- `pt/test_unseen_peptide` 逐样本预测：[pt_test_unseen_peptide_predictions.csv](pt_test_unseen_peptide_predictions.csv)。
- `pt/test_unseen_tcr` 逐样本预测：[pt_test_unseen_tcr_predictions.csv](pt_test_unseen_tcr_predictions.csv)。
- `pht/test_unseen_hla` 逐样本预测：[pht_test_unseen_hla_predictions.csv](pht_test_unseen_hla_predictions.csv)。
- `pht/test_unseen_peptide` 逐样本预测：[pht_test_unseen_peptide_predictions.csv](pht_test_unseen_peptide_predictions.csv)。
- `pht/test_unseen_tcr` 逐样本预测：[pht_test_unseen_tcr_predictions.csv](pht_test_unseen_tcr_predictions.csv)。
- `pht/test_unseen_triple` 逐样本预测：[pht_test_unseen_triple_predictions.csv](pht_test_unseen_triple_predictions.csv)。

## 9. 验证与解释边界

- 全部测试文件均完整推理，无抽样限制；样本数与过滤后数据逐文件一致。
- 从保存的预测 CSV 重新计算 AUROC、PR-AUC、Accuracy、MCC、F1、Precision、Recall、Specificity、NLL、Brier 和 ECE，均与推理结果一致。
- 逐行检查保存预测等于 `probability >= checkpoint_threshold`，并确认所有文件使用该任务相同的保存阈值。
- 评估前后 checkpoint SHA-256 一致，未修改权重、训练数据或源 benchmark。
- 本报告是单个 seed、单个已选 checkpoint 的测试结果，没有多种子显著性检验。
- 实体冷启动按标准化序列的完全一致性检查；没有额外按序列相似度或同源性聚类排除训练近邻。
- 本次范围仅为三个任务 `benchmarks/test_*.csv`，不包含各任务顶层 `test.csv`、`new` 或 PHT `balanced_test`。
