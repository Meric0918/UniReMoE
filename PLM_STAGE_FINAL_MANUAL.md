# stage_final_manual

在 `stage_final` 上使用冻结的模型选择 MLP，为每个 PHT 样本选择 PT→PHT 迁移和一致性约束两个二值开关。

| 类别 | PT→PHT 迁移 | 一致性约束 |
|---|---|---|
| 1（stage_MOE_PT） | 开 | 关 |
| 2（stage_MOE_consis） | 关 | 开 |
| 3（stage_final） | 开 | 开 |

训练始终调用分类器，PH/PT 二元批次始终绕过分类器。关闭一致性约束只屏蔽四项有向一致性损失，保留 PHT 主任务及 PH/PT 辅助 BCE。每项约束在开关开启且满足原始标签条件的样本中取均值，无有效样本时为零。迁移开关乘在原有可学习的残基门控上；关闭时该样本的 PT 残差贡献为零。

## 分类器

默认读取 `reports/model_selection_mlp_triplet_2688_res1024_ep500_pat50_20261127/best_model.pt`。输入为原始 PLM 残基特征按有效 mask 均值池化，再按 HLA(960)、peptide(960)、TCR(768) 拼接。复现原训练特征的 float16 存储舍入，转 float32 后使用 checkpoint 的 mean/scale 标准化，不添加 presence flags。分类器始终为 eval、无梯度、float32 推理，以 argmax+1 路由；不读取目标标签。

新训练使用 `selector_checkpoint` 或 `--selector-checkpoint PATH` 指定分类器。训练 checkpoint 内保存分类器权重、标准化参数和源文件 SHA256；恢复和评估使用内嵌参数，无需原始分类器文件，也不允许替换分类器。

## 运行

配置：`configs/plm_stage_final_manual.yaml`。输出独立写入 `trained_model/PLM_Stage_final_manual`。数据和缓存格式与 stage_final 相同；启动前按实际数据位置配置 `paths.data_root`、`paths.cache_root`，已有兼容缓存可直接复用。未准备缓存时运行 cache。

```bash
./run_stage_final_manual.sh audit
./run_stage_final_manual.sh cache
./run_stage_final_manual.sh train
./run_stage_final_manual.sh train-sequential
./run_stage_final_manual.sh resume --resume /absolute/path/last.pt
./run_stage_final_manual.sh resume-sequential --resume /absolute/path/last.pt
```

所有命令支持 `--config /absolute/path/config.yaml`，也可通过 `STAGE_FINAL_MANUAL_CONFIG` 环境变量指定默认配置。

`eval_use_selector` 默认 false，控制训练内验证、独立评估、benchmark 和模型 eval 模式下的 PHT 前向。关闭时使用手动 `pt_fusion_enabled`、`consistency_enabled`（均默认 true）；训练时两个手动值不覆盖分类器结果。评估指标中的一致性违例诊断始终计算；一致性开关控制的是损失，不会关闭诊断。

```bash
# 默认：评估不调用分类器，使用手动开关
./run_stage_final_manual.sh evaluate --checkpoint /absolute/path/best.pt
# 评估自动路由
./run_stage_final_manual.sh evaluate --checkpoint /absolute/path/best.pt --eval-use-selector
# 手动关闭迁移
./run_stage_final_manual.sh evaluate --checkpoint /absolute/path/best.pt --no-eval-use-selector --no-pt-fusion-enabled
# benchmark 使用同样的开关
./run_stage_final_manual.sh benchmark --checkpoint /absolute/path/best.pt --eval-use-selector
# 训练中的验证启用分类器；训练始终自动路由
./run_stage_final_manual.sh train --eval-use-selector
```

还支持 `--[no-]consistency-enabled`、`--pt-fusion-enabled`、`--no-eval-use-selector`。评估 CLI 参数覆盖配置文件，但不改变 checkpoint。恢复训练仍要求原训练配置契约一致。切换评估路由时沿用 checkpoint 保存的验证阈值，并在 metrics.json 中记录实际开关与分类器指纹。

日志 history.json 中包含三类计数、两个 sample_gates 的统计（mean 即开启比例）和各一致性项的有效样本数；评估预测 CSV 包含逐样本开关，自动路由时额外包含 selector_classes。模型架构标识为 `stage_final_manual_v1`，不直接加载原 stage_final 训练 checkpoint。

## 验证

```bash
MKL_THREADING_LAYER=GNU PYTHONPATH=. /home/mjp/miniconda3/envs/unifyimmun/bin/python -m pytest -q tests/stage_final_manual tests/stage_final/test_stage_final.py
```

覆盖混合类别、PH/PT 绕过、原始特征标准化、冻结参数、辅助 BCE 保留、一致性掩码与梯度、默认评估策略、两种训练模式和精确恢复。真实数据受限运行的配置、日志及产物位于 `reports/stage_final_manual/implementation_smoke/`；该目录仅用于实现验证。
