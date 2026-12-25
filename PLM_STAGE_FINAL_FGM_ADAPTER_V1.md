# stage_final_FGM_Adapter_v1

在冻结的 Joint FGM 上增加独立的 PH、PT 残差分支。Sequential 只在提取蒸馏目标、做双模型对照时使用。最终推理只需要导出的学生模型和原有 PLM 输入。

## 运行入口

在 4090 的 `/home/mjp/Project/PLM/UnifyImmun` 中执行。默认配置为 `configs/plm_stage_final_FGM_Adapter_v1.yaml`，相对路径以配置所在目录为基准。无子命令时不会启动训练。可用 `--help` 查看参数。

```bash
cd /home/mjp/Project/PLM/UnifyImmun
RUN=trained_model/PLM_Stage_final_FGM_Adapter_v1/seed_42/E7_run01
./run_stage_final_FGM_Adapter_v1.sh prepare
```

`prepare` 只生成开发数据的冻结特征缓存，需要原模型的 PLM 缓存和 GPU。`train` 在缺少特征时会自动准备。以下命令分别用于启动、恢复和管理实验。已有运行目录使用 `resume`。

```bash
./run_stage_final_FGM_Adapter_v1.sh train --run-dir "$RUN" --variant E7
./run_stage_final_FGM_Adapter_v1.sh resume --run-dir "$RUN"
./run_stage_final_FGM_Adapter_v1.sh evaluate --run-dir "$RUN"
./run_stage_final_FGM_Adapter_v1.sh benchmark --run-dir "$RUN"
./run_stage_final_FGM_Adapter_v1.sh export --run-dir "$RUN"
./run_stage_final_FGM_Adapter_v1.sh benchmark --checkpoint "$RUN/best.pt"
```

- 默认训练 PH、PT。新训练可用 `--tasks pt` 或 `--tasks ph`。省略 `--run-dir` 自动创建时间戳目录。`--seed` 改变分支训练随机种子，教师、Joint 和划分由配置固定。
- 默认不连接 SwanLab。用 `train --swanlab-mode online` 启用，恢复时沿用已保存的运行 ID。训练阶段和任务均使用独立的指标前缀。
- `resume` 按原配置和任务列表，从各阶段最后完整的 epoch 恢复。训练阶段按 Adapter PH、Adapter PT、Gate PH、Gate PT 执行。仅训练一个任务时跳过另一任务。
- `evaluate` 使用分组留出集。`benchmark --run-dir` 对 PH/PT 做配对比较。`benchmark --checkpoint` 仅加载导出模型，走原 Stage Final 评估流程，默认覆盖 PH、PT、PHT，也可用 `--tasks pht` 单独评估三元组。后者仍需原始数据和 PLM 缓存。

## 数据和缓存

默认采用 seed 42 的 Joint 第 7 轮和 Sequential 第 31 轮。依据 Gate v1 的 `train_20261215_231553` 核对专家摘要、数据文件、精度、原始行号、标签、实体、场景和全部划分。保留原 Gate v1 的 `config.json`、各任务的 `split.csv`、`best.pt` 和对应 prepared 参考缓存。使用与参考缓存一致的推理精度，默认 CUDA bf16。

| 任务 | 分支训练 | 留出验证 | 排除 |
|---|---:|---:|---:|
| PH | 131,755 | 35,685 | 1,240 |
| PT | 237,014 | 63,221 | 7,435 |

开发集来自原专家的 val.csv，已参与专家选模。该留出集用于方案开发，独立泛化结论还需要新数据。测试文件只在 benchmark 时读取。已见标记仅用于数据分组和 Gate v1 对照，不进入学生分支。

`prepared/` 按专家、数据、配置、特征版本、精度和任务划分摘要隔离。缓存包含 Joint 池化特征、四维路由、两套原始 logits、配对元数据和样本归属。同一冻结模型和划分下，不同消融实验可以复用。

## 模型与消融

PH、PT 的二元预测在各自 Attention Pooling 后执行 `h + g * Adapter(h)`，沿用冻结的 Joint 分类器。Adapter 为 LayerNorm、256→64、GELU、Dropout、64→256，末层零初始化。Gate 使用归一化的池化表示、四维 Joint 路由和 Joint 概率，261→64→1，末层初始权重为零、偏置为 -2。PHT 的 forward_all 和 forward_triplet 均沿用原 Joint 路径，包含原辅助输出。

| 选项 | Adapter 目标 | 修正权重 |
|---|---|---|
| E4 | 真实标签 BCE | 1 |
| E5 | Sequential 软目标 | 1 |
| E6 | Sequential 软目标 | 每任务一个可学习标量，经 sigmoid |
| E7 默认 | Sequential 软目标 | 样本级 Gate |
| E8 | Sequential 软目标 | 样本级 Gate，去掉路由特征 |

每个变体使用独立运行目录。先固定修正权重为 1，以 `T² BCEWithLogits(z_student/T, sigmoid(z_seq/T))` 蒸馏，默认 T=2，按留出损失选模。E4 改用真实标签。E6–E8 冻结最佳 Adapter，以 `BCEWithLogits(z, y) + 0.001 mean(g²)` 训练 Gate。两个阶段均保持 Joint 分类器为 eval，梯度经分类器输入传回活动分支。每个阶段使用 AdamW，默认学习率 0.001、权重衰减 0.0001、batch size 1024，最多 100 轮。连续 10 轮无足够改善即早停。`min_delta=0.0001` 只影响耐心计数，最佳权重按实际最优值保存。

按 peptide_unseen、receptor_unseen、both_unseen 三个场景等权平均各自的 (AUROC + AUPR)/2。三个场景都必须同时含正负样本。启用分支须提高宏平均分，且任一场景相对 Joint 的降幅不超过 0.005。否则最终选择 Joint，仍报告候选分支的原始结果。各方法的阈值均在同一任务留出集按 MCC 选择，测试期间固定。

## 产物与加载

- `ph/`、`pt/` 下各阶段分别保存 `last.pt`、`best.pt` 和 `history.json`。任务目录的 `best.pt` 记录最终分支、阈值和启用决定。
- `validation/` 和 `benchmark_test/` 给出逐样本 CSV 与指标 JSON。joint、sequential、mean、gate_v1 分别对应 E0–E3，candidate 表示应用分支，selected 表示经过回退判断的结果。测试集宏分数先按实际已见状态跨文件归组，再对含正负样本的冷启动场景等权平均。原文件指标单独保留。
- `export` 在运行根目录生成 `best.pt` 和 `export.json`。只训练一项时，另一项沿用 Joint 参数和原始阈值。已训练但回退的任务复用同一分组留出集上的 Joint 阈值，PHT 保留原阈值。

在 `source` 位于 Python 模块路径时可直接加载。输入为 Stage Final 数据加载器经过 move_batch 处理的一个 batch。复现默认实验精度时需使用 CUDA bf16 上下文。

```python
import torch
from plm_unified.stage_final_FGM_Adapter_v1 import load_export
from plm_unified.stage_final_model import forward_batch

model, thresholds = load_export(checkpoint_path, device="cuda")
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    output = forward_batch(model, task, batch)
probability = output.logits[task].float().sigmoid()
prediction = probability >= thresholds[task]
```
