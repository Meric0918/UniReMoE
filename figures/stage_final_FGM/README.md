# UniReMoE · stage_final_FGM

## Figure caption

**UniReMoE architecture for peptide–HLA, peptide–TCR and pHLA–TCR binding prediction.** (a) Frozen ESM-C and TCR-BERT produce residue embeddings. Three independent projection and Transformer stacks encode the HLA pseudo-sequence (H), peptide (P) and TCR CDR3β loop (T). (b) Peptide queries attend to HLA and TCR separately. The unpooled PH mixture-of-experts (MoE) output queries TCR. An HLA-conditioned gate adds a projected PT residual at each peptide position before the PHT MoE. (c) Each branch uses its own masked attention pooling and classifier. (d) During training, the fast gradient method (FGM) temporarily perturbs the active sequence encoders. (e) Each branch combines two shared and two private experts using sample-specific weights. (f) On triplets, auxiliary pair losses complement the primary loss. Dashed arrows in (f) point from detached predictions to the heads receiving the consistency gradient.

## 图与代码的对应关系

按 [默认配置](../../configs/plm_stage_final_FGM.yaml) 绘制，展示三元样本的全预测头路径。PH、PT 二元样本单独运行对应分支。图中的分子仅表示序列来源，模型不读取三维坐标。残基条带表示可变长的肽序列，图中省略批次维。

| 位置 | 实现依据 |
| --- | --- |
| (a) 残基编码 | [SequenceEncoder](../../source/plm_unified/stage1_encoder_model.py#L29) 先投影到 256 维，再经过 3 层 8 头 Transformer 和末端层归一化。 |
| (b) 两条二元分支 | [_branch](../../source/plm_unified/stage_MOE_model.py#L111) 返回 MoE 后、池化前的序列。PH 和 PT 的查询均为肽编码，键和值分别来自 HLA 和 TCR。 |
| (b) 三元分支 | [_triplet](../../source/plm_unified/stage_MOE_PT_model.py#L81) 用 PH 序列查询 TCR，得到 U。[PTFusion](../../source/plm_unified/stage_MOE_PT_model.py#L37) 将归一化的 U、归一化的 PT 序列和广播后的 HLA 掩码均值拼接，经 MLP 与 sigmoid 得到逐残基标量 βᵢ。图中绿色节点用 H 的编码符号标明来源。 |
| (c) 三个预测头 | [AttentionPooling 与分类器](../../source/plm_unified/stage_MOE_model.py#L69) 对有效肽位置做注意力池化。MLP 为 256 → 128 → 1。模型返回 logit，[评估时](../../source/plm_unified/stage_final_evaluation.py#L171) 通过 sigmoid 得到图中的概率。 |
| (d) 仅训练 | [fgm_modules](../../source/plm_unified/stage_final_FGM_model.py#L10) 选择任务对应的编码器。[训练器](../../source/plm_unified/stage_final_FGM_trainer.py#L46) 分别反传干净损失和扰动损失，再恢复权重。合并目标为 (Lclean + w Ladv)/(1 + w)，ε 为 0.5，w 在前两个 epoch 升至 0.25。 |
| (e) 样本级路由 | [BranchMoE](../../source/plm_unified/stage_MOE_model.py#L45) 拼接当前交互序列及相关输入编码的掩码均值，经分支路由器和温度 softmax 得到 4 个权重。同一样本的所有肽位置共用这组权重。专家输出加权求和后经 dropout 与输入残差相加。 |
| (f) 仅训练 | [一致性损失](../../source/plm_unified/stage_MOE_consis_loss.py#L63) 对有效标签生效。三者均阳性时，PHT 概率作为固定参照，分别约束 PH 和 PT。若某二元标签与 PHT 标签均为阴性，则以该二元预测为固定参照约束 PHT。仅当 PHT 概率比对应二元概率高出 0.05 以上时产生惩罚。 |

## 分子示意图来源

根据 [RCSB PDB 1AO7](https://www.rcsb.org/structure/1AO7) 的坐标绘制简化投影，分别取 HLA 的肽结合区、肽和 TCR 可变区。来源为 Garboczi 等人的复合物结构，见 [PDB 条目 DOI](https://doi.org/10.2210/pdb1ao7/pdb)。三幅图以独立 SVG 嵌入，可整体移动和缩放。网络模块、文字和连线均为 Draw.io 原生对象。
