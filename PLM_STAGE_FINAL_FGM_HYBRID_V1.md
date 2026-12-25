# Stage Final FGM Hybrid_v1 混合训练

在 4090 的 `/home/mjp/Project/PLM/UnifyImmun` 中运行。使用冻结的 PLM 缓存，随机初始化下游模型。每完成 8 步 Joint，就追加 1 步只更新 PH 分支的训练。推理仍使用单个 `stage_final_FGM_v1` 模型。

## 2026-12-16 小规模验证结果

CPU 共通过 15 项测试，包括 8 项 Hybrid 测试和 7 项原 FGM 回归测试。已覆盖 7、8、9、16 步边界、独立采样、跳过的 Joint 更新、多步 PH 循环、参数及 AdamW 状态隔离、FGM 恢复、禁用独立步与原 Joint 的等价性、连续训练与断点恢复的一致性，以及 CLI 训练、恢复、评估和小样本 benchmark。CPU 测试使用临时样例，断点对照的模型和优化器张量逐项一致。

在 4090 上用真实数据快照和原有 PLM 缓存完成 1 轮 BF16 验证。训练过程关闭 SwanLab，模型从头初始化。只用验证集检查结果，未运行全量训练。

| 检查项 | 结果 |
|---|---|
| 每任务 Joint 训练样本 / 验证样本 | 512 / 128 |
| Joint 实际更新 / PH 独立更新 | 16 / 2 |
| PH 独立步额外样本 | 64 |
| 已保存的 global_step / scheduler.last_epoch | 18 / 18 |
| PH 独立步平均干净损失 / 对抗损失 | 0.710769 / 1.130836 |
| PH 独立步平均梯度范数 | 1.139126 |
| 最后一次 PH 独立步发生扰动的参数张量数 | 84 |
| PyTorch 峰值已分配显存 | 433.8 MiB |
| 重新加载 best.pt 在原 128 条/任务验证子集复评 | 三个任务的阈值、AUROC、AUPR、MCC 均与训练结束时一致 |

本次产物在 `trained_model/PLM_Stage_final_FGM_Hybrid_v1/smoke_20261216_151619/`。训练记录见 `train/history.json`，重新加载后的指标见 `eval_val/metrics.json`。当前主机 NVML 版本不匹配，显存记录来自 PyTorch 的 `max_memory_allocated`，只统计本次进程中的张量分配。以上验证用于检查实现，不足以判断相对 Joint 或 Sequential 的泛化收益。

## 入口

- 运行 `./run_stage_final_FGM_Hybrid_v1.sh` 或添加 `--help` 查看帮助。子命令包括 `audit`、`cache`、`train`、`resume`、`evaluate` 和 `benchmark`。
- 默认读取 `configs/plm_stage_final_FGM_Hybrid_v1.yaml`。可以用 `STAGE_FINAL_FGM_HYBRID_V1_CONFIG` 指定配置，命令行 `--config` 优先。配置内相对路径按配置文件所在目录解析。
- 复用原 FGM 的数据快照和缓存。已有完整缓存时可直接训练。默认正式配置启用 SwanLab，分组为 `plm-stage_final_FGM_Hybrid_v1`，可用 `--swanlab-mode disabled` 关闭。
- 每个新实验使用空目录。默认产物在 `trained_model/PLM_Stage_final_FGM_Hybrid_v1/seed_42/train_<时间戳>/`。保留 `config.json`、`audit.json`、`history.json`、`best.pt` 和 `last.pt`。

### 小规模验证

CPU 测试使用临时数据和 HDF5 缓存，在项目根目录执行。

```bash
CUDA_VISIBLE_DEVICES='' /home/mjp/miniconda3/envs/unifyimmun/bin/python -m unittest discover -s tests/stage_final_FGM_Hybrid_v1 -v
CUDA_VISIBLE_DEVICES='' /home/mjp/miniconda3/envs/unifyimmun/bin/python -m unittest discover -s tests/stage_final_FGM -v
```

在 4090 上复现有上限的小规模训练时，使用本轮保存的 `smoke.yaml`。其中 `max_epochs=1`，每个任务最多取 512 条训练记录和 128 条验证记录。单设 `--max-steps-per-epoch` 只限制每轮 Joint 步数，无法限制总轮数。

```bash
SMOKE=trained_model/PLM_Stage_final_FGM_Hybrid_v1/smoke_20261216_151619
./run_stage_final_FGM_Hybrid_v1.sh train --config "$SMOKE/smoke.yaml" --swanlab-mode disabled
```

### 正式实验命令

以下命令供之后启动正式实验时使用。恢复时需传入同一轮实验的 `last.pt`，以及原训练使用的配置与影响训练的参数。恢复点为最后一个已保存的完整 epoch。

```bash
RUN=trained_model/PLM_Stage_final_FGM_Hybrid_v1/seed_42/hybrid_8_1_run01
./run_stage_final_FGM_Hybrid_v1.sh train --seed 42 --output-dir "$RUN"
./run_stage_final_FGM_Hybrid_v1.sh resume --seed 42 --resume "$RUN/last.pt"
./run_stage_final_FGM_Hybrid_v1.sh evaluate --checkpoint "$RUN/best.pt" --split val --output-dir "$RUN/eval_val"
./run_stage_final_FGM_Hybrid_v1.sh benchmark --checkpoint "$RUN/best.pt" --output-dir "$RUN/benchmark_test"
```

## 调度与参数隔离

配置段 `stage_final_FGM_Hybrid_v1` 的 `joint_steps_per_cycle` 是正整数 K，默认 8。`ph_steps_per_cycle` 是非负整数 M，默认 1，设为 0 可复现原 Joint。训练模式写入 `hybrid_ph_v1`。调度参数、数据及缓存指纹纳入断点校验。变更比例需要新建实验。

1. Joint 步沿用原始 PH、PT、PHT 三个微批的单任务 FGM、梯度累加和一次 AdamW 更新。每轮原有的 Joint 批次数 J 保持不变。较短的数据流耗尽后重新迭代。
2. 每累计 K 次成功的 Joint 更新就执行 M 个 PH 独立批次。额外 PH 流复用该轮的 PH 样本子集，独立打乱并循环取样。轮末不足 K 的部分不补步，计数在下一轮重置。AMP 溢出跳过的 Joint 更新不触发独立步。
3. PH 步对肽段和 HLA 编码器执行原有 FGM，在恢复扰动后只保留 `cross_attention.ph`、`moe.ph`（含私有专家、归一化层和路由器）、`pooling.ph` 和 `classifiers.ph` 的梯度。其余参数在裁剪前置为 `grad=None`，AdamW 跳过这些参数及其动量和权重衰减。PHT 复用 PH 的中间表示，其预测仍可能间接受影响。
4. 两类步骤共用 AdamW 和学习率调度器。每轮计划更新数为 `J + floor(J/K) × M`。默认完整数据每轮 20,780 个 Joint 批次，最多追加 2,597 次 PH 更新，总计 23,377 次。调度器及 `global_step` 只在更新成功后推进。

## 记录与选模

`history.json` 的 `training.sampled_rows`、`loss`、`fgm` 和 `routing` 只统计 Joint。独立步统计放在 `training.hybrid`，SwanLab 对应 `hybrid/*`。其中 `joint_steps` 和 `ph_steps` 是成功更新数，`ph_attempts` 是独立步尝试数，`ph_samples` 是独立步处理的有效标签数。`ph_clean_loss` 与 `ph_adversarial_loss` 按样本加权，`ph_gradient_norm` 是成功独立步的未缩放、裁剪前梯度 L2 范数均值。`training.optimizer_steps` 与吞吐量覆盖两类更新。

每轮结束后使用 PH、PT、PHT 验证集的 AUROC 和 AUPR 六项等权平均选模。按各任务验证集 MCC 选定阈值。评估与 benchmark 通过 Hybrid 入口读取 checkpoint 中的阈值，不重新拟合。小样本验证仅用于检查训练流程，正式比较时还要分别看 PH、PT 和 PHT 的各项指标。
