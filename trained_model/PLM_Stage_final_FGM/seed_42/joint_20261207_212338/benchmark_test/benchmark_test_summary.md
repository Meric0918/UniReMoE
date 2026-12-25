# Stage Final FGM 最佳模型 Benchmark 测试总结

## 评估设置

- 评估日期：2026-12-13；评估设备：NVIDIA GeForce RTX 4090（PyTorch CUDA）。
- 模型：`stage_final_FGM_v1`；训练模式：`joint`；checkpoint epoch：7。
- 最佳模型：`/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final_FGM/seed_42/joint_20261207_212338/best.pt`（SHA-256：`1d4f78437a0d29ac09a59355dbe864845c63518a506c9bf31fd25e1cd97ceffa`）。
- 训练期验证集选模指标：`mean_task_auroc_aupr`，score **0.894714**；mean AUROC **0.888290**，mean AUPR **0.901138**。
- 测试文件：`dataset/PH/benchmarks`、`dataset/PT/benchmarks`、`dataset/PHT/benchmarks` 下所有 `test_*.csv`，共 10 个文件、450,756 条记录（PH 110,576；PT 298,034；PHT 42,146）。
- 实际评估读取配置快照 `training_logs/stage_final_20261110_160519/data`；其中 10 个测试文件与 `dataset/` 对应文件逐个 SHA-256 一致。无无效序列被丢弃。
- 分类阈值取自 checkpoint 保存的验证集阈值，未在测试集重新调阈值：PH `0.340705`, PT `0.422505`, PHT `1.77786e-05`.
- 测试集按 benchmark 分开计算指标，没有把不同 split 合并成 pooled 指标。测试 CSV 的正负样本数均相等。

## 各测试集指标

| 任务 / 测试集 | 样本数（正/负） | AUROC | AUPR | Accuracy | MCC | F1 | 阈值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PH / `test_unseen_hla.csv` | 47,748（23,874/23,874） | 0.865548 | 0.863810 | 0.788117 | 0.580997 | 0.773654 | 0.340705 |
| PH / `test_unseen_pair.csv` | 64（32/32） | 0.673340 | 0.610748 | 0.578125 | 0.184428 | 0.425532 | 0.340705 |
| PH / `test_unseen_peptide.csv` | 62,764（31,382/31,382） | 0.966971 | 0.964823 | 0.906603 | 0.815630 | 0.910067 | 0.340705 |
| PT / `test_unseen_pair.csv` | 10,274（5,137/5,137） | 0.771487 | 0.834882 | 0.758419 | 0.532166 | 0.725746 | 0.422505 |
| PT / `test_unseen_peptide.csv` | 144,800（72,400/72,400） | 0.732419 | 0.770177 | 0.653488 | 0.339805 | 0.558913 | 0.422505 |
| PT / `test_unseen_tcr.csv` | 142,960（71,480/71,480） | 0.911710 | 0.910165 | 0.829875 | 0.663168 | 0.838083 | 0.422505 |
| PHT / `test_unseen_hla.csv` | 19,670（9,835/9,835） | 0.994067 | 0.994682 | 0.942145 | 0.887216 | 0.944401 | 1.77786e-05 |
| PHT / `test_unseen_peptide.csv` | 14,118（7,059/7,059） | 0.988234 | 0.988706 | 0.934268 | 0.869397 | 0.932773 | 1.77786e-05 |
| PHT / `test_unseen_tcr.csv` | 7,698（3,849/3,849） | 0.999587 | 0.999594 | 0.990257 | 0.980565 | 0.990306 | 1.77786e-05 |
| PHT / `test_unseen_triple.csv` | 660（330/330） | 0.961575 | 0.957787 | 0.886364 | 0.774611 | 0.882261 | 1.77786e-05 |

## 冷启动审计

下面的 seen 数量表示该测试集所声明未见的实体在任一训练任务中出现的唯一实体数；pair/triple split 未声明单一冷实体。

| 任务 / 测试集 | 声明的未见实体 | 唯一实体数 | 训练集中已见 | 严格冷启动 |
|---|---|---:|---:|---|
| PH / `test_unseen_hla` | hla | 21 | 0 | 是 |
| PH / `test_unseen_pair` | — | — | — | 不适用（pair/triple） |
| PH / `test_unseen_peptide` | peptide | 41,668 | 0 | 是 |
| PT / `test_unseen_pair` | — | — | — | 不适用（pair/triple） |
| PT / `test_unseen_peptide` | peptide | 302 | 0 | 是 |
| PT / `test_unseen_tcr` | tcr | 33,061 | 0 | 是 |
| PHT / `test_unseen_hla` | hla | 22 | 0 | 是 |
| PHT / `test_unseen_peptide` | peptide | 268 | 0 | 是 |
| PHT / `test_unseen_tcr` | tcr | 6,808 | 3 | 否 |
| PHT / `test_unseen_triple` | — | — | — | 不适用（pair/triple） |

## 结果解读

- PH 未见 peptide 集表现较强（AUROC 0.966971，AUPR 0.964823）；PH 未见 HLA 集 AUROC 为 0.865548。
- PT 对未见 TCR 的排序表现（AUROC 0.911710）明显好于未见 peptide（AUROC 0.732419，AUPR 0.770177）；未见 peptide 是较弱的一项大型测试集。
- PHT 未见 TCR 指标最高（AUROC 0.999587，AUPR 0.999594），但 6,808 个 TCR 中有 3 个在训练任务中出现，因此该集不满足严格 TCR 冷启动条件。
- PH 未见 pair 仅 64 条；PHT 未见 triple 仅 660 条，其中 class_code 分布为 000=1、010=328、100=1、111=330；稀有类别和小样本会使指标不确定性较高，应谨慎解读。

## 产物与复现

- 详细指标：`metrics.json`、`metrics.md`。
- 逐样本预测：本目录下 10 个 `*_predictions.csv` 文件。
- 评估命令：

```bash
cd /home/mjp/Project/PLM/UnifyImmun
python source/run_plm_stage_final_FGM.py benchmark \
  --config configs/plm_stage_final_FGM.yaml \
  --checkpoint trained_model/PLM_Stage_final_FGM/seed_42/joint_20261207_212338/best.pt \
  --split test --tasks ph pt pht \
  --output-dir trained_model/PLM_Stage_final_FGM/seed_42/joint_20261207_212338/benchmark_test
```
