# stage_MOE_Gate_v1

本阶段在两个冻结的 Sequential 模型之上，为 PH、PT、PHT 各训练一个独立 Gate。专家固定为 seed 42 的 stage_MOE_consis 第 29 轮和 stage_MOE_PT 第 12 轮。两个模型在同一批缓存特征上独立推理。PHT 使用各自的三元组分类头。

## 运行

在 4090 的 `/home/mjp/Project/PLM/UnifyImmun` 中运行。默认路径相对于 `configs/plm_stage_MOE_Gate_v1.yaml` 解析。专家目录需保留 config.json、audit.json 和 best.pt。默认使用 unifyimmun 环境。

```bash
RUN=trained_model/PLM_Stage_MOE_Gate_v1/seed_42/experiment_01
./run_stage_MOE_Gate_v1.sh train --run-dir "$RUN" --device cuda:0 --swanlab-mode online --benchmark-after
```

- `prepare` 单独生成验证数据的双专家概率缓存。train 也会自动生成缺失缓存。
- `train` 默认依次执行 ph、pt、pht，可用 `--tasks ph pt` 选取子集。新实验使用空目录。省略 run-dir 时自动按时间生成。
- `resume --run-dir "$RUN" --benchmark-after` 恢复各任务的优化器、最佳参数、历史和随机状态，沿用 SwanLab ID。运行参数来自原 config.json。对已结束的任务回读最优轮次。
- `evaluate --run-dir "$RUN"` 评估各 Gate 留出集。`benchmark --run-dir "$RUN"` 评估 dataset 中各任务的 test_*.csv。单独的评估命令只在本地写报告。
- `--smoke` 在分组完成后抽取小样本，关闭在线记录与 benchmark，最多两轮，缓存和正式运行隔离。可先用 `train --smoke --stop-after-epoch 1 --run-dir "$TMP_RUN"`，再用 `resume --run-dir "$TMP_RUN"` 检查第二轮。

## 数据与路由

两个专家的 PH、PT 训练文件和三项验证文件一致。Consis 训练使用过滤后的 PHT 快照，其辅助二元标签属于训练监督范围。MOE_PT 使用原生任务标签，三元组训练多出 5 条，相关实体计入已见集合。开发和测试按实际监督键检查重叠。严格未见 TCR 结果额外排除任一专家已见过的 TCR。

按 PH 的 P/H、PT 的 P/T、PHT 的 P/H/T 顺序记录已见标记。1 代表任一专家在任一训练任务中见过该实体。二元任务有 4 种状态，三元任务有 8 种。seen_mask 与三元组的类别标签无关。split_type 只用于审计。冷实体分组优先级依次为 PH 的 H→P、PT 的 P→T、PHT 的 H→P→T。选定约 20% 的组作为留出集，再从训练侧剔除共享其他冷实体的样本。全已见行独立标记。训练侧无样本或仅有一类的状态使用固定任务权重。

```text
features = [seen flags, p_consis, p_moe_pt, abs(p_consis-p_moe_pt),
            abs(2*p_consis-1), abs(2*p_moe_pt-1)]
MLP = Linear(7 or 8, 32) → GELU → Dropout(0.1) → Linear(32,16) → GELU → Linear(16,1)
alpha = sigmoid(task_bias + scenario_bias + MLP(features))
probability = alpha * p_consis + (1-alpha) * p_moe_pt
loss = BCE(probability, native_label) + 0.01 * mean((alpha - prior)^2)
```

任务 prior 在 Gate 训练集上用一维二分法最小化固定混合 BCE。按含两类的留出场景等权平均 (AUROC + AUPR)/2 选模。五种方法分别在同一 Gate 留出集上选 MCC 阈值，测试沿用阈值。单类场景无法计算的排序指标写为 null。两个专家的原始验证集曾用于选模，历史测试结果也已用于方案探索。

## 输出

每个任务保存 split.csv、split.json、history.json、last.pt、best.pt、validation/ 和 benchmark_test/。last.pt 在每轮保存，包含历史最佳参数。训练完成后 best.pt 固定阈值。目录中的 predictions.csv 记录源行、实体、权重、回退标记、五种方法的概率与 Gate 分类结果。metrics.json 中按已见场景统计权重分布和各项指标。

运行根目录下 benchmark.md 给出 AUROC、AUPR、平均权重，benchmark.csv 和 benchmark.json 包含完整指标及 Gate 相对各方法的差值。严格未见 TCR 的两行是原测试集的子集。在线运行使用 unifyimmun 项目和 stage_MOE_Gate_v1 实验组，swanlab.json 包含链接。训练阶段记录损失、验证指标、学习率和分场景权重，自动 benchmark 记录每个测试集的 Gate 指标。
