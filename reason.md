**现有证据更支持：Final sequential 在未见 HLA 上学到了失效的 PH/HLA 依赖，PT 融合没有补救这个错误；顺序训练和新增的梯度耦合可能促成了这种依赖。** 不能据此断言“门控迁移和一致性约束本身不兼容”，因为相同 Final 结构的 joint 模型在这个测试集上表现很好。

我对照了测试 Markdown、逐样本预测、训练 history 和实现代码，下面按证据解释。

**1. 下降集中在 unseen-HLA，并非所有能力都下降**

以下是 PHT 的 AUROC：

| 模型 | unseen-HLA | unseen-peptide | unseen-TCR | unseen-triple |
|---|---:|---:|---:|---:|
| MoE sequential | 0.7800 | 0.9816 | 0.9994 | 0.8083 |
| MoE_PT sequential | 0.8645 | 0.9864 | 0.9995 | 0.9171 |
| MoE_consis sequential | **0.9942** | 0.9864 | 0.9991 | **0.9852** |
| Final sequential | **0.1672** | **0.9897** | 0.9994 | 0.9109 |
| Final joint | 0.9830 | 0.9923 | 0.9994 | 0.9157 |

来源：[MoE 报告](/home/mjp/Project/PLM/UnifyImmun/reports/stage_MOE/sequential_20261027_193829_benchmarks_20261028/benchmark_test_report.md)、[MoE_PT 报告](/home/mjp/Project/PLM/UnifyImmun/reports/stage_MOE_PT/sequential_seed42_benchmarks_20261105/benchmark_test_report.md)、[Consis 报告](/home/mjp/Project/PLM/UnifyImmun/reports/stage_MOE_consis/alternating_training_seed42_benchmarks_20261108.md)、[Final sequential 报告](/home/mjp/Project/PLM/UnifyImmun/reports/stage_final/sequential_20261110_160519_benchmarks_20261114/metrics.md)、[Final joint 报告](/home/mjp/Project/PLM/UnifyImmun/reports/stage_final/joint_20261110_160519_benchmarks_20261114/metrics.md)。

还需要稍微修正“单模块都有提升”的范围：Consis 的 PHT 提升很大，但 **PT benchmark 宏平均 AUPR 从基础 MoE 的 0.8357 降到了 0.8029**。任务之间的收益已经存在取舍，并非所有分支同时变好。

Final 的 unseen-HLA AUROC 只有 0.167，说明正负排序明显反向，调整分类阈值无法解决。

**2. 最关键的定位结果：PT 识别正常，PH/HLA 路径失效**

我用 PHT unseen-HLA 的逐样本 CSV 重新统计了三个输出：

| 模型 | PH 输出对 PHT 标签的 AUROC¹ | PT 输出对 PHT 标签的 AUROC¹ | PHT AUROC | 阳性样本 PHT 概率中位数 |
|---|---:|---:|---:|---:|
| Consis sequential | 0.9821 | 0.9963 | 0.9942 | ≈1 |
| Final sequential | **0.1374** | **0.9975** | **0.1672** | **2.32×10⁻¹⁶** |
| Final joint | 0.9083 | 0.9931 | 0.9830 | ≈1 |

¹统一用 PHT 标签衡量各输出对这批样本的区分能力；该集主要是 `000/111`。另外用 Final sequential 的 PH/PT 各自标签复算，结果仍分别约为 0.1375/0.9975。

这意味着：**Final sequential 已经具备很强的 PT 判别信息，但最终 PHT 输出没有有效利用它。**

同时，Final sequential 的融合门控在不同测试集上明显不同：

| PHT 测试集 | 残基级 β 均值 |
|---|---:|
| unseen-HLA | **0.1265** |
| unseen-peptide | 0.4002 |
| unseen-TCR | 0.3856 |
| unseen-triple | 0.3763 |

unseen-HLA 中有 **54% 的残基 β 小于 0.05**；Final joint 在同一测试集上的 β 均值为 0.4519。[融合统计](/home/mjp/Project/PLM/UnifyImmun/reports/stage_final/sequential_20261110_160519_benchmarks_20261114/metrics.json)

代码恰好提供了这种失效的可能路径：

\[
U=\operatorname{CrossAttn}(Z_{PH},T)
\]

\[
\beta=\sigma\bigl(\operatorname{MLP}[
LN(U),LN(Z_{PT}),\overline H]\bigr)
\]

\[
U_{\mathrm{fused}}=U+\beta\,W\,LN(Z_{PT})
\]

也就是说，**HLA 同时影响 PHT 主路径和 PT 融合门控**。当 HLA 表征在分布外泛化失败时，既可能使主路径出错，也可能使 PT 补充信息受到抑制。[实现](/home/mjp/Project/PLM/UnifyImmun/source/plm_unified/stage_MOE_PT_model.py:29)

这里需要保持一个边界：PH 概率没有直接乘进 PHT，实际传递的是 PH 中间表征；β 小也不等于融合贡献一定小，还取决于投影残差的范数。上述结果支持这条解释，但尚未通过干预证明因果。

**3. 组合后新增了梯度耦合，单独有效不代表组合收益相加**

Consis 不只是“一致性约束”，还加入了 PHT 数据上的 PH/PT 辅助 BCE。Final 的 PHT batch 实际优化：

\[
L=L_{PHT}+0.1L_{PH}^{aux}+0.1L_{PT}^{aux}
+\lambda_H L_H+\lambda_T L_T
\]

加入融合后，PT 中间表征同时承担三种职责：

- 在独立 PT 数据上完成二元分类；
- 在 PHT 数据上接受 PT 辅助分类和一致性监督；
- 通过融合为 PHT 分类提供特征，并接收 PHT 损失的梯度。

尤其要注意当前 `detach()` 的含义。负类一致性项使用：

```python
relu(p_pht - p_pt.detach() - margin) ** 2
```

这只截断右侧 **PT 概率**的梯度。Final 的 `p_pht` 仍然依赖 `Z_PT`，所以该损失依然可以经融合路径更新 PT 模块。正类项虽然 `detach(p_pht)`，更新 PT 模块后，也会改变下一次前向的 PHT 输入。[损失实现](/home/mjp/Project/PLM/UnifyImmun/source/plm_unified/stage_MOE_consis_loss.py:47)

因此，组合后的“教师输出”和“被约束输出”在参数上耦合得更紧。**概率层面的定向约束，并没有实现分支参数层面的单向更新。** 这不是明显的实现错误，但会改变优化行为。

训练日志也提示不能只盯着一致性权重：Final sequential 最佳轮的 PHT batch 中：

| 损失项 | 加权后的平均贡献，约 |
|---|---:|
| PHT 原生 BCE | 0.00635 |
| PT 辅助 BCE × 0.1 | **0.01309** |
| PH 辅助 BCE × 0.1 | 0.00094 |
| 两项一致性约束合计 | 0.00060 |

后期 PT 辅助分类的标量损失贡献已经超过 PHT 原生 BCE。因此，“一致性约束太强把模型压坏了”目前缺乏直接证据；**辅助监督与融合之间的相互作用同样需要拆开检查**。损失大小也不能替代梯度范数测量。[训练 history](/home/mjp/Project/PLM/UnifyImmun/trained_model/PLM_Stage_final/seed_42/sequential_20261110_160519/history.json)

**4. Sequential 会放大融合输入的漂移，Joint 还改变了任务采样权重**

实际 sequential 每轮执行：

```text
PH： 9,096 次更新
 → PT：20,780 次更新
 → PHT：2,256 次更新
 → 验证
```

PH/PT 阶段会更新编码器、共享专家和相关分支；融合模块主要在最后的 PHT 阶段训练。这意味着融合层下一轮面对的输入表征，已经经过大量二元任务更新。PHT 阶段又把这些表征往三元任务方向调整，形成反复适应。[顺序训练代码](/home/mjp/Project/PLM/UnifyImmun/source/plm_unified/stage_final_sequential_trainer.py:54)

这个问题在基础模型里也有，但 Final 增加了直接的 PT 特征依赖以及辅助/一致性监督，任务间的相互影响更复杂。

不过，不能把 Final joint 的成功完全归因于“梯度同时更新”。当前 joint 每步累积三个任务的梯度，且会循环较短数据集：

| 每轮实际处理样本数 | PH | PT | PHT |
|---|---:|---:|---:|
| sequential | 291,052 | 664,952 | 72,185 |
| joint | ≈664,920 | 664,952 | ≈664,897 |

**Joint 每轮的 PHT 曝光量约为 sequential 的 9.2 倍。** 它同时改变了任务更新顺序和相对训练强度，能够更持续地约束融合路径。[joint 实现](/home/mjp/Project/PLM/UnifyImmun/source/plm_unified/stage_final_trainer.py:101)

所以当前结果支持“训练机制与组合结构发生了交互”，还不能单独证明“顺序更新导致灾难性遗忘”。

**5. 一致性约束无法阻止这种错误，验证选模也没有识别它**

当前约束主要惩罚：

\[
p_{PHT}>p_{PH}+m,\qquad p_{PHT}>p_{PT}+m
\]

当预测变成：

```text
pPH ≈ 0，pPT ≈ 1，pPHT ≈ 0
```

这两个不等式都可以满足。对于正类，当前一致性项主要用 PHT 输出提升不足的 PH/PT 输出；如果 PHT 本身已经很低，该项不能提供有效纠正。训练数据上的 BCE 仍然负责纠错，但未见 HLA 上的错误不会自动被这个先验修复。

这解释了一个容易误读的结果：Final sequential 在 unseen-HLA 上，PH/PT 一致性违反率只有约 **1%**，阳性召回率却只有 **5.81%**。低违反率可以与严重漏检并存。

选模也存在分布盲区：Final sequential 最佳轮的普通 PHT 验证 AUPR 为 **0.9813**，并未反映 unseen-HLA 上的失败。它的总体验证选模分数甚至略高于 Consis sequential（0.8861 对 0.8827）。

这个测试集还具有很强的 HLA 集中性：**9,835 个阳性中，9,291 个属于同一个 HLA 序列，占 94.47%。** Final sequential 在这个 HLA 分组上的 PH/PHT 概率中位数都接近零。因此，一个主要 HLA 分组的失效就足以造成整体指标崩溃。[逐样本预测](/home/mjp/Project/PLM/UnifyImmun/reports/stage_final/sequential_20261110_160519_benchmarks_20261114/pht_test_unseen_hla_predictions.csv)

**接下来最有判别力的验证，我建议按这个顺序做：**

1. **定位门控还是主路径。** 对现有 checkpoint 做诊断性前向干预：固定 β、关闭融合、打乱 HLA；同时记录 \(\|\beta W LN(Z_{PT})\|/\|U\|\)。这能判断“PT 信息被门控压制”是否真是主要原因，不能只看 β 均值。
2. **把辅助 BCE 与一致性拆开。** 在相同数据和初始化协议下比较“融合＋辅助 BCE”“融合＋一致性”“融合＋全部损失”。当前 Consis 对照同时改变了两种监督，无法把收益或冲突全部归因于一致性。
3. **直接测量顺序训练的漂移。** 每轮在 PH、PT、PHT 三个阶段结束后分别评估同一组验证样本，并测量各损失在 PH/PT 表征和共享专家上的梯度夹角。这样才能确认哪里发生遗忘或梯度冲突。
4. **控制训练预算后比较调度。** 比较完整任务遍历与小块交替，保持每个任务曝光量一致；用独立的 HLA 分组验证集选模，再做多种子复现。

我核对了 Consis 与 Final 实际使用的训练/验证文件：它们内容一致；相对早期 MoE/MoE_PT，PHT 训练集少了 5 条。因此 **Consis→Final 的巨大下降不能解释为两者训练数据不同**。现阶段最应优先验证的是 **HLA 表征、门控响应和顺序训练造成的共同变化**，而不是直接增大 β 或减小一致性权重。
