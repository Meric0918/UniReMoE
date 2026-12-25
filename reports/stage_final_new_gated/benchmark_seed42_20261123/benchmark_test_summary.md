# PLM Stage Final New Gated seed 42：PH / PT / PHT Benchmark Test 总结

> 评测日期：2026-11-23。共覆盖 10 个 `test_*.csv` benchmark 文件；每个模型各评测 450,756 条样本。

## 模型与评估设置

| 训练模式 | Checkpoint | best epoch | PH / PT / PHT 验证集阈值 |
|---|---|---:|---|
| joint | `joint_20261123_004754/best.pt` | 7 | PH `0.33720353` / PT `0.41727152` / PHT `4.7379055e-07` |
| sequential | `sequential_20261123_004754/best.pt` | 22 | PH `0.087563843` / PT `0.66454029` / PHT `6.2050494e-05` |

模型架构均为 `stage_final_new_gated_v1`。分类阈值直接读取各自 checkpoint 保存的验证集阈值；测试集未重新调阈值。
评估使用配置 [`eval_config.yaml`](eval_config.yaml) 指向的训练快照 `training_logs/stage_final_20261110_160519/data` 与已有 PLM embedding cache。该快照下的 10 个 benchmark 测试 CSV 均与 `dataset/PH|PT|PHT/benchmarks/` 对应文件 SHA256 一致。当前 `dataset/PHT/train.csv` 与训练快照中的 PHT 训练集不同；因此训练/验证重叠和冷实体审计使用模型实际训练时的快照，确保审计基于正确的训练记录。

## 各任务等权宏平均

以下指标先在单个 benchmark 文件内计算，再对同一任务的 benchmark 文件等权平均；总样本数为这些文件的样本数之和。阈值相关指标（Accuracy、MCC、F1）按各自模型的 checkpoint 阈值计算。

| 任务 | Benchmark 数 | 总样本数 | 模式 | AUROC | AUPR | Accuracy | MCC | F1 |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| PH | 3 | 110,576 | joint | 0.850144 | 0.819473 | 0.758716 | 0.525437 | 0.706714 |
| PH | 3 | 110,576 | sequential | 0.839463 | 0.814731 | 0.736613 | 0.476634 | 0.704638 |
| PH | 3 | 110,576 | Δ AUPR（sequential − joint） | — | -0.004742 | — | — | — |
| PT | 3 | 298,034 | joint | 0.797101 | 0.834042 | 0.752197 | 0.521726 | 0.718551 |
| PT | 3 | 298,034 | sequential | 0.812306 | 0.850276 | 0.772506 | 0.566163 | 0.736366 |
| PT | 3 | 298,034 | Δ AUPR（sequential − joint） | — | 0.016234 | — | — | — |
| PHT | 4 | 42,146 | joint | 0.952063 | 0.955662 | 0.889970 | 0.789027 | 0.875001 |
| PHT | 4 | 42,146 | sequential | 0.940754 | 0.912781 | 0.814296 | 0.651653 | 0.756205 |
| PHT | 4 | 42,146 | Δ AUPR（sequential − joint） | — | -0.042881 | — | — | — |

## Benchmark 明细

### PH

| Benchmark | N | AUROC（joint / sequential） | AUPR（joint / sequential） | Δ AUPR（S−J） | Accuracy（joint / sequential） | MCC（joint / sequential） | F1（joint / sequential） |
|---|---:|---:|---:|---:|---:|---:|---:|
| `test_unseen_hla` | 47,748 | 0.877783 / 0.854836 | 0.846905 / 0.853615 | 0.006709 | 0.798903 / 0.787384 | 0.601654 / 0.575980 | 0.786869 / 0.780260 |
| `test_unseen_pair` | 64 | 0.704102 / 0.717285 | 0.645354 / 0.649320 | 0.003966 | 0.562500 / 0.546875 | 0.144338 / 0.099834 | 0.416667 / 0.452830 |
| `test_unseen_peptide` | 62,764 | 0.968546 / 0.946266 | 0.966161 / 0.941259 | -0.024902 | 0.914744 / 0.875582 | 0.830318 / 0.754087 | 0.916608 / 0.880824 |

### PT

| Benchmark | N | AUROC（joint / sequential） | AUPR（joint / sequential） | Δ AUPR（S−J） | Accuracy（joint / sequential） | MCC（joint / sequential） | F1（joint / sequential） |
|---|---:|---:|---:|---:|---:|---:|---:|
| `test_unseen_pair` | 10,274 | 0.740645 / 0.772455 | 0.813071 / 0.833562 | 0.020491 | 0.740899 / 0.767179 | 0.503941 / 0.563555 | 0.696396 / 0.723212 |
| `test_unseen_peptide` | 144,800 | 0.735097 / 0.797046 | 0.775595 / 0.837952 | 0.062357 | 0.684565 / 0.743294 | 0.393710 / 0.515057 | 0.618163 / 0.692962 |
| `test_unseen_tcr` | 142,960 | 0.915561 / 0.867417 | 0.913460 / 0.879314 | -0.034146 | 0.831128 / 0.807044 | 0.667527 / 0.619878 | 0.841094 / 0.792926 |

### PHT

| Benchmark | N | AUROC（joint / sequential） | AUPR（joint / sequential） | Δ AUPR（S−J） | Accuracy（joint / sequential） | MCC（joint / sequential） | F1（joint / sequential） |
|---|---:|---:|---:|---:|---:|---:|---:|
| `test_unseen_hla` | 19,670 | 0.983308 / 0.895882 | 0.984528 / 0.776528 | -0.208000 | 0.922267 / 0.601017 | 0.846312 / 0.250119 | 0.924706 / 0.434256 |
| `test_unseen_peptide` | 14,118 | 0.983532 / 0.985263 | 0.978060 / 0.986415 | 0.008355 | 0.928743 / 0.929027 | 0.857818 / 0.858871 | 0.927740 / 0.927444 |
| `test_unseen_tcr` | 7,698 | 0.999496 / 0.999578 | 0.999499 / 0.999597 | 0.000098 | 0.983112 / 0.986230 | 0.966664 / 0.972670 | 0.983363 / 0.986372 |
| `test_unseen_triple` | 660 | 0.841915 / 0.882291 | 0.860561 / 0.888585 | 0.028024 | 0.725758 / 0.740909 | 0.485316 / 0.524953 | 0.664193 / 0.676749 |

## 测试集与冷实体审计

CLI 对每个 test benchmark 检查其监督记录未与训练快照中的 train/val 监督记录重叠；所有数据行均通过序列校验。下表的实体计数以原训练快照的所有训练任务为基准，`seen` 是测试集中唯一实体在任一训练任务中出现的数量。

| Benchmark | 声明的 unseen 实体 | 测试唯一实体 / 训练已见数 |
|---|---|---|
| `ph/test_unseen_hla` | hla | 21 / 0 |
| `ph/test_unseen_pair` | 组合 | peptide 55 / 0; hla 16 / 0 |
| `ph/test_unseen_peptide` | peptide | 41,668 / 0 |
| `pht/test_unseen_hla` | hla | 22 / 0 |
| `pht/test_unseen_peptide` | peptide | 268 / 0 |
| `pht/test_unseen_tcr` | tcr | 6,808 / 3 |
| `pht/test_unseen_triple` | 组合 | peptide 28 / 0; hla 14 / 0; tcr 644 / 0 |
| `pt/test_unseen_pair` | 组合 | peptide 193 / 0; tcr 9,382 / 0 |
| `pt/test_unseen_peptide` | peptide | 302 / 0 |
| `pt/test_unseen_tcr` | tcr | 33,061 / 0 |

其中 `pht/test_unseen_tcr` 的 6,808 个 TCR 中有 3 个在某个训练任务中出现；其余声明的 unseen 实体在训练快照中均为 0 个已见。

## 结果文件

- [joint 指标与诊断](joint/metrics.md)，机器可读指标见 [`joint/metrics.json`](joint/metrics.json)。
- [sequential 指标与诊断](sequential/metrics.md)，机器可读指标见 [`sequential/metrics.json`](sequential/metrics.json)。
- 两个模型各自的 10 份逐样本预测 CSV 位于对应目录；测试数据 SHA256 清单见 [`dataset_test_sha256.txt`](dataset_test_sha256.txt)。
