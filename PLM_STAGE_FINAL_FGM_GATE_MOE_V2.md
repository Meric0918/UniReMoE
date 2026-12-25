# stage_final_FGM_Gate_MOE_v2

PH、PT 各自训练一个 934 参数的融合 Gate。以已完成的 `stage_final_FGM_Gate_v1` 为对照，在原七维特征上增加两个冻结 FGM 模型的共享专家占比及归一化路由熵。v2 从头初始化，原始专家及 v1 权重均只读。PHT 用于还原训练时的实体集合和监督重叠检查。

## 在 4090 上做小规模验证

在 `/home/mjp/Project/PLM/UnifyImmun` 下执行。脚本默认使用 `unifyimmun` 环境。以下命令分两次完成两个任务的两轮流程验证。

```bash
cd /home/mjp/Project/PLM/UnifyImmun
RUN=$(mktemp -d /tmp/fgm_moe_v2_smoke.XXXXXXXX)
./run_stage_final_FGM_Gate_MOE_v2.sh train --smoke --run-dir "$RUN" --stop-after-epoch 1
./run_stage_final_FGM_Gate_MOE_v2.sh resume --smoke --run-dir "$RUN"
./run_stage_final_FGM_Gate_MOE_v2.sh evaluate --smoke --run-dir "$RUN"
```

省略 `--stop-after-epoch 1` 可一次运行两轮。小规模模式按 v1 的场景和标签在训练侧、留出侧分别分层抽样，每个任务最多 2,048 / 512 行。抽样先于专家前向，Gate batch 为 128，每次报告做 3 次置换。此模式关闭在线记录和 benchmark，缓存与完整实验隔离。完整训练的 v1 和抽样训练的 v2 在训练规模上不同，不能用这些分数判断路由特征是否提高泛化能力。

## 正式运行命令

以下命令用于后续正式实验。仅 `train` 会启动新训练，`resume` 继续已有训练，`benchmark` 需独立调用。

```bash
cd /home/mjp/Project/PLM/UnifyImmun
RUN=trained_model/PLM_Stage_final_FGM_Gate_MOE_v2/seed_42/run_01
./run_stage_final_FGM_Gate_MOE_v2.sh prepare
./run_stage_final_FGM_Gate_MOE_v2.sh train --run-dir "$RUN"
./run_stage_final_FGM_Gate_MOE_v2.sh resume --run-dir "$RUN"
./run_stage_final_FGM_Gate_MOE_v2.sh evaluate --run-dir "$RUN"
./run_stage_final_FGM_Gate_MOE_v2.sh benchmark --run-dir "$RUN"
```

- `prepare` 可选。训练自动准备缺失缓存，完成后恢复最佳权重并输出留出集报告。已有结果目录不能用于新训练。
- `--tasks ph` 或 `--tasks pt` 可指定单任务。新训练支持 `--seed`，只改变 Gate 随机种子。其他选项有 `--config`、`--v1-run-dir`、`--device`、`--num-workers`。恢复时读取运行目录保存的配置与路径。
- 默认关闭 SwanLab。正式训练可加 `--swanlab-mode online`，记录准备进度、逐轮损失、路由统计、场景权重和最优结果。续训时复用对应的实验 ID。
- CPU 合成数据回归检查可用 `/home/mjp/miniconda3/envs/unifyimmun/bin/python -m unittest discover -s tests/stage_final_FGM_Gate_MOE_v2 -v`。

## 对照与数据契约

默认配置为 `configs/plm_stage_final_FGM_Gate_MOE_v2.yaml`。其中路径相对 YAML 解析。默认 v1 是 `trained_model/PLM_Stage_final_FGM_Gate_v1/seed_42/train_20261215_231553`，使用 Joint 第 7 轮和 Sequential 第 31 轮。保留专家目录的 audit.json、v1 的 config.json、各任务 best.pt、split.csv 和对应输出根下的 prepared 缓存。评估 benchmark 需要 v1 对应的测试缓存。

复用 v1 的冷实体分组规则，逐行校验保留、剔除和双已见分区。训练、评估或恢复前核对专家、数据、推理精度、v1 最佳模型及划分文件摘要。默认 v1 使用 CUDA bf16，因此比较时也应使用 CUDA。两个专家对同一 batch 做冻结推理，提取每个任务的概率及四维路由。v2 缓存保存原始路由、统计特征和对齐信息，检查实体、标签、源行号、已见标记以及两个专家的预测概率，允许的最大概率绝对误差为 1e-6。

| 任务 | v1 训练 | v1 留出 | 剔除 |
|---|---:|---:|---:|
| PH | 131,755 | 35,685 | 1,240 |
| PT | 237,014 | 63,221 | 7,435 |

## 模型和选模

Gate 输入顺序为两个已见标记、Joint 和 Sequential 概率、概率绝对差、两个绝对置信度 `abs(2p-1)`、Joint 共享占比与熵、Sequential 共享占比与熵。共享占比取四维路由前两项之和。熵取 `-sum(r * log(max(r, 1e-12))) / log(4)`，范围为 0 到 1。两套模型分别统计，不假设同编号专家学到相同的功能。

```text
MLP = Linear(11,32) → GELU → Dropout(0.1) → Linear(32,16) → GELU → Linear(16,1)
scenario = 2 * peptide_seen + receptor_seen
alpha = sigmoid(task_bias + scenario_bias[scenario] + MLP(features))
p = alpha * p_joint + (1 - alpha) * p_sequential
loss = BCE(p, label) + 0.01 * mean((alpha - prior)^2)
```

初始支持场景等权融合。prior 仅在 Gate 训练侧拟合，未覆盖场景直接回退到该值。正式设置沿用 v1 的 AdamW、学习率 0.001、batch 1024、最多 100 轮、耐心 10 轮。每个有双类标签的场景先计算 (AUROC + AUPR) / 2，再对场景等权平均选模。AUPR 使用 PR 曲线梯形积分。v2 在 Gate 留出集上按 MCC 选任务阈值，其他方法沿用 v1 保存的阈值。小规模模式会额外为抽样拟合的任务先验选择阈值。benchmark 固定读取已保存的阈值及训练侧分箱边界。

## 如何阅读报告

每个任务保留 split.csv、split.json、best.pt、last.pt 和 history.json。`validation/` 和显式运行后生成的 `benchmark_test/<划分>/` 各包含以下内容。

- `comparison.md` 和 `figures/` 展示六种方法的整体表现、场景差值、相关性、权重分布和分箱收益。
- `metrics.json` 包含整体、按实际冷启动场景、按 split_type 的指标。scenario_macro_score 是与选模对应的场景宏平均分，区别于合并所有样本后计算的 AUROC、AUPR。
- `predictions.csv` 保存原始八个路由概率、四维统计、两版 Gate 的权重与预测、相对误差和融合收益。alpha_joint 是 v2 给 Joint 的权重，alpha_change 是 v2 减 v1。
- `routing_analysis.json` 分别在整体和场景内计算 Spearman 相关性及五分位分箱。正的 joint_nll_advantage 表示 Joint 误差较低，正的 v2_nll_gain 表示 v2 优于 v1。并列分位点可能产生空箱，常量输入或样本不足会记录空值及原因。
- `permutation_importance.json` 在每个场景内整体置换四个路由特征，保留原始预测和标签，默认做 20 次。报告原始 AUROC/AUPR 减去打乱后的数值、打乱后的 NLL 增量及权重平均绝对变化。正向下降反映模型依赖该信息，相关性和置换均不能单独说明因果。

原专家选模用过原始验证集，现有测试集也已有探索记录。对照结果用于研究开发，严格独立的泛化结论需要额外留出数据。
