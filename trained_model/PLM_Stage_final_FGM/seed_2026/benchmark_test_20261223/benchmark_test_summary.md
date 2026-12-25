# PLM_Stage_final_FGM seed 2026 Sequential Benchmark Test 总结

## 评估设置

- 评估日期：2026-12-23；模型架构：`stage_final_FGM_v1`；训练模式：Sequential；seed 2026。
- 测试输入：PH、PT、PHT 下 10 个 `test_*.csv` benchmark，共 450,756 条记录。
- 评估配置读取 `training_logs/stage_final_20261110_160519/data` 快照；测试文件与 `dataset/` 中对应文件逐一 SHA-256 一致。
- 指标和逐样本预测沿用 checkpoint 中保存的验证集阈值，没有在 test 上重新调阈值。

## 使用的 checkpoint

| 模式 | checkpoint | 最佳 epoch | 验证选模指标 | 验证 mean AUROC | 验证 mean AUPR |
|---|---|---:|---:|---:|---:|
| Sequential 顺序训练 | `/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_FGM/seed_2026/sequential_20261215_180426/best.pt` | 15 | 0.871617 | 0.865977 | 0.877258 |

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

## 注意事项

- PH unseen pair 只有 64 条，指标不稳定。
- PHT unseen triple 只有 660 条；class_code 分布为 000=1、010=328、100=1、111=330，稀有类别指标波动较大。
- PHT unseen TCR 集中有 3 / 6,808 个 TCR 在训练数据中出现，因此不满足严格 TCR 冷启动。

## 复现命令

```bash
cd /home/mjp/Project/PLM/UnifyImmun
python source/run_plm_stage_final_FGM.py benchmark \
  --config configs/plm_stage_final_FGM.yaml \
  --checkpoint trained_model/PLM_Stage_final_FGM/seed_2026/sequential_20261215_180426/best.pt \
  --split test --tasks ph pt pht --device cuda \
  --output-dir trained_model/PLM_Stage_final_FGM/seed_2026/benchmark_test_20261223/sequential
```
