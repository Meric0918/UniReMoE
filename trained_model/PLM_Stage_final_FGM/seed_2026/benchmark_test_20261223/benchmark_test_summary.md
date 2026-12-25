# PLM_Stage_final_FGM seed 2026 Benchmarks Test 总结

## 评估设置

- 评估日期：2026-12-23；模型架构：`stage_final_FGM_v1`；测试任务：PH、PT、PHT。
- 测试输入：`dataset/PH/benchmarks`、`dataset/PT/benchmarks`、`dataset/PHT/benchmarks` 下 10 个 `test_*.csv`，每个模型评估 450,756 条记录。
- 评估配置读取 `training_logs/stage_final_20261110_160519/data` 快照；对应 `dataset/` 的 10 个文件逐一 SHA-256 一致。两个模型均无无效序列被丢弃。
- 每个模型单独计算 10 个 benchmark 指标，不合并为 pooled 指标。分类阈值取各自 checkpoint 中保存的验证集阈值，未在 test 上调阈值。
- 指标和逐样本预测分别保存在 `joint/`、`sequential/` 子目录的 `metrics.json`、`metrics.md` 和 `*_predictions.csv`。

## 使用的最佳 checkpoint

| 模式 | checkpoint | 最佳 epoch | 验证选模指标 | 验证 mean AUROC | 验证 mean AUPR |
|---|---|---:|---:|---:|---:|
| Joint 联合训练 | `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_FGM/seed_2026/joint_20261215_180426/best.pt` | 6 | 0.897420 | 0.891815 | 0.903025 |
| Sequential 顺序训练 | `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_FGM/seed_2026/sequential_20261215_180426/best.pt` | 15 | 0.871617 | 0.865977 | 0.877258 |

## Joint 联合训练 测试结果

| 任务 / 测试集 | 样本数 | AUROC | AUPR | Accuracy | MCC | F1 | 阈值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PH / `test_unseen_hla.csv` | 47,748 | 0.887854 | 0.860412 | 0.817668 | 0.637581 | 0.809688 | 0.236516 |
| PH / `test_unseen_pair.csv` | 64 | 0.604980 | 0.593300 | 0.593750 | 0.208514 | 0.480000 | 0.236516 |
| PH / `test_unseen_peptide.csv` | 62,764 | 0.965528 | 0.962026 | 0.905408 | 0.813610 | 0.909169 | 0.236516 |
| PT / `test_unseen_pair.csv` | 10,274 | 0.769326 | 0.828592 | 0.753747 | 0.532788 | 0.709529 | 0.585575 |
| PT / `test_unseen_peptide.csv` | 144,800 | 0.757976 | 0.784217 | 0.647030 | 0.354544 | 0.510225 | 0.585575 |
| PT / `test_unseen_tcr.csv` | 142,960 | 0.913079 | 0.910709 | 0.830120 | 0.661197 | 0.825426 | 0.585575 |
| PHT / `test_unseen_hla.csv` | 19,670 | 0.973367 | 0.935784 | 0.929893 | 0.860958 | 0.931675 | 2.4061e-06 |
| PHT / `test_unseen_peptide.csv` | 14,118 | 0.993044 | 0.993380 | 0.965788 | 0.931680 | 0.966041 | 2.4061e-06 |
| PHT / `test_unseen_tcr.csv` | 7,698 | 0.999121 | 0.999204 | 0.983112 | 0.966434 | 0.983286 | 2.4061e-06 |
| PHT / `test_unseen_triple.csv` | 660 | 0.769904 | 0.827177 | 0.710606 | 0.443361 | 0.657092 | 2.4061e-06 |

## Sequential 顺序训练 测试结果

| 任务 / 测试集 | 样本数 | AUROC | AUPR | Accuracy | MCC | F1 | 阈值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PH / `test_unseen_hla.csv` | 47,748 | 0.805157 | 0.820664 | 0.744031 | 0.495025 | 0.720691 | 0.369315 |
| PH / `test_unseen_pair.csv` | 64 | 0.612305 | 0.651346 | 0.625000 | 0.278019 | 0.520000 | 0.369315 |
| PH / `test_unseen_peptide.csv` | 62,764 | 0.919188 | 0.918457 | 0.852192 | 0.704557 | 0.850537 | 0.369315 |
| PT / `test_unseen_pair.csv` | 10,274 | 0.702696 | 0.786678 | 0.722698 | 0.479834 | 0.659333 | 0.526099 |
| PT / `test_unseen_peptide.csv` | 144,800 | 0.619098 | 0.687042 | 0.624807 | 0.292276 | 0.492906 | 0.526099 |
| PT / `test_unseen_tcr.csv` | 142,960 | 0.818185 | 0.842270 | 0.757506 | 0.531603 | 0.723198 | 0.526099 |
| PHT / `test_unseen_hla.csv` | 19,670 | 0.993097 | 0.993876 | 0.929537 | 0.861016 | 0.931825 | 0.00033535 |
| PHT / `test_unseen_peptide.csv` | 14,118 | 0.991811 | 0.991586 | 0.952472 | 0.905472 | 0.953270 | 0.00033535 |
| PHT / `test_unseen_tcr.csv` | 7,698 | 0.999541 | 0.999540 | 0.982073 | 0.964680 | 0.982366 | 0.00033535 |
| PHT / `test_unseen_triple.csv` | 660 | 0.955110 | 0.953956 | 0.865152 | 0.733547 | 0.858506 | 0.00033535 |

## 对比与注意事项

- 按逐 benchmark 的 AUROC 和 AUPR 比较，Joint 分别在 10 项中的 6 项更高；这不是跨测试集 pooled 总分。
- Joint 在 PT 的未见 peptide 集 AUROC/AUPR 为 0.757976/0.784217，Sequential 为 0.619098/0.687042。
- Sequential 在 PHT 未见三元组集高于 Joint（AUROC 0.955110/0.769904）；该集仅 660 条，class_code 分布为 000=1, 010=328, 100=1, 111=330，稀有类别指标波动较大。
- PH 未见 pair 仅 64 条。PHT 未见 TCR 集中有 3/6808 个 TCR 在训练数据中出现，因此它不满足严格 TCR 冷启动。
- 两个训练 run 均已结束。SwanLab 上 Joint 的最高 `val/score` 与本地一致；Sequential 的云端指标只到第 10 轮，本地 checkpoint/history 显示第 15 轮最佳，训练日志记录 SSL 上传失败。因此本报告的模型轮次和验证分数采用本地 checkpoint/history。

## 复现命令

```bash
cd /home/mjp/Project/PLM/UnifyImmun
python source/run_plm_stage_final_FGM.py benchmark \
  --config configs/plm_stage_final_FGM.yaml \
  --checkpoint trained_model/PLM_Stage_final_FGM/seed_2026/joint_20261215_180426/best.pt \
  --split test --tasks ph pt pht --device cuda \
  --output-dir trained_model/PLM_Stage_final_FGM/seed_2026/benchmark_test_20261223/joint

python source/run_plm_stage_final_FGM.py benchmark \
  --config configs/plm_stage_final_FGM.yaml \
  --checkpoint trained_model/PLM_Stage_final_FGM/seed_2026/sequential_20261215_180426/best.pt \
  --split test --tasks ph pt pht --device cuda \
  --output-dir trained_model/PLM_Stage_final_FGM/seed_2026/benchmark_test_20261223/sequential
```
