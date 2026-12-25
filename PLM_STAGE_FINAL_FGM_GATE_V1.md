# stage_final_FGM_Gate_v1

给 PH 和 PT 各训练一个独立的概率融合 Gate。两个 Stage Final FGM 专家均冻结，模型参数、早停、分类阈值和输出目录按任务隔离。PHT 训练记录仅用于还原专家见过的实体和检查二元监督重叠。

## 在 4090 上运行

从仓库根目录执行。默认配置位于 `configs/plm_stage_final_FGM_Gate_v1.yaml`，路径相对于该 YAML。默认专家是 seed 42 的 Joint 第 7 轮和 Sequential 第 31 轮 `best.pt`。切换专家时要同时保留对应训练目录下的 `audit.json`。

```bash
cd /home/mjp/Project/PLM/UnifyImmun
RUN=trained_model/PLM_Stage_final_FGM_Gate_v1/seed_42/run_01
./run_stage_final_FGM_Gate_v1.sh train --run-dir "$RUN"
```

默认依次训练 ph 和 pt。可用 `--tasks ph` 或 `--tasks pt` 只训练其中之一。省略 `--run-dir` 会自动创建带时间戳的新目录。训练结束自动恢复各任务最优权重，写出 Gate 验证集预测和指标。已有输出请用新目录或 resume。

| 操作 | 命令 |
|---|---|
| 只准备验证集专家预测，供多次训练复用 | `./run_stage_final_FGM_Gate_v1.sh prepare` |
| 从上个完整 epoch 恢复 | `./run_stage_final_FGM_Gate_v1.sh resume --run-dir "$RUN"` |
| 重新评估 Gate 留出集 | `./run_stage_final_FGM_Gate_v1.sh evaluate --run-dir "$RUN"` |
| 用已选好的模型与阈值评估各 benchmark | `./run_stage_final_FGM_Gate_v1.sh benchmark --run-dir "$RUN"` |
| 改 Gate 随机种子并使用相同划分 | `./run_stage_final_FGM_Gate_v1.sh train --seed 2026` |

`train` 自动完成缺失的 prepare 步骤。首次运行需要原模型的 PLM 缓存。可传 `--device cuda:0`、`--num-workers 2` 或 `--config 路径`。恢复时使用保存的训练设置。专家配置和文件路径来自本次 YAML，专家内容、数据指纹和推理精度须与原运行一致。训练时追加 `--swanlab-mode online` 可在专家配置指定的 SwanLab 项目中记录准备进度、分任务逐轮损失、验证指标、权重统计和最佳模型对照。链接与实验 ID 写在运行目录的 `swanlab.json`，恢复训练时默认沿用原实验。未指定在线记录时，新训练默认关闭 SwanLab。benchmark 需单独执行。

## 数据与划分

- 两个专家对同一个 batch 做 eval 和 inference_mode 前向。缓存文件位于输出根目录的 `prepared/<指纹>/<任务>/`，包含对齐后的概率、已见标记、标签、原始行号、实体和 split_type。指纹包含专家 SHA-256、train/val 文件摘要和推理精度。测试集单独按文件摘要缓存。
- 只使用原 PH/PT 的 `val.csv` 开发 Gate。用三个任务经过原读入规则过滤的 train 记录建立已见集合。若开发或测试样本与原生或三元组投影的训练监督重叠则中止。测试集还需与整个 Gate 开发集无配对重叠。
- 对每个任务，单端未见时按该端分组。双端未见时 PH 优先按 HLA、PT 优先按 peptide 分组。按组留出约 20%，用固定 split_seed 在候选划分中选取各场景行数占比接近目标的划分。再从训练侧剔除与留出侧共享另一未见实体的行，标记为 purged。最终比例以 split.json 为准。双已见样本使用固定任务权重，不参与拟合与选模。
- 原 val 已用于选择两个专家的最佳轮次，Gate 留出分数适用于方案开发。原测试集也已有探索性分析记录。独立确认泛化性能需要新增留出数据。

## Gate 和训练目标

按 `[peptide_seen, receptor_seen, p_joint, p_sequential]` 输入，内部追加概率绝对差及两个 `abs(2p-1)`，构成七维向量。receptor 在 PH 为 HLA，在 PT 为 TCR。split_type 仅分组报告，标签只用于监督和评估。

```text
MLP = Linear(7,32) → GELU → Dropout(0.1) → Linear(32,16) → GELU → Linear(16,1)
scenario = 2 * peptide_seen + receptor_seen
alpha = sigmoid(task_bias + scenario_bias[scenario] + MLP(features))
p = alpha * p_joint + (1 - alpha) * p_sequential
loss = BCE(p, y) + 0.01 * mean((alpha - prior)^2)
```

prior 在 Gate 训练子集上用一维凸优化拟合，使任务固定加权的 BCE 最小。训练中固定该值。支持的场景初始 alpha 为 0.5，未覆盖场景回退到 prior。每个任务只优化一个 Gate，使用 AdamW，默认 batch 1024、学习率 0.001、最多 100 轮、耐心 10 轮。

按实际已见状态分组，对含正负两类的场景等权平均 (AUROC + AUPR) / 2 选模。可观察的双未见场景包含部分 unseen_pair 和其他划分的双未见样本。文件名和 split_type 不决定权重。Gate、Joint、Sequential、等权平均、任务固定权重五种方法各自在同一 Gate 留出集按 MCC 选一个任务阈值。benchmark 固定复用这些阈值，因此分类指标可能与原专家报告不同。

## 产物

每个运行目录下的 `config.json` 记录参数和专家指纹。每个 `ph/`、`pt/` 子目录分别包含以下文件。

- `split.csv`、`split.json` 记录每个验证集源行的去向、各场景样本数和未见实体数。
- `best.pt` 包含 Gate 参数、固定先验、支持场景、最佳轮次、阈值及数据契约。使用时仍需对应的两个专家输出。`last.pt` 包含完整恢复状态。
- `history.json` 记录每轮 BCE、正则项、各场景分数和平均 Joint 权重。
- `validation/` 以及显式运行 benchmark 后的 `benchmark_test/<划分>/` 中，`predictions.csv` 给出两个概率、两个权重和最终预测，`metrics.json` 报告五种方法的整体及分组指标、权重分布与预测分歧。
