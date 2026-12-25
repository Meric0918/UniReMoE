# Stage Standard MoE 实现验证

`stage_standard_moe` 的实现验证通过。新阶段 20 项测试、原 `stage_final` 28 项回归测试全部通过，无跳过项；两组均包含默认模型尺寸的 CUDA bf16 前向、反向和一次优化更新。

## 模型与训练验证

- Top-2 权重和密集计算参考结果一致；每个专家只收到选中的样本，未选中的专家不执行前向，也不产生梯度。
- 在 Full 中替换为相同的新 MoE 后，logits、routing、attention、pooling_weights、features 及 fusion_beta 逐位一致，覆盖开启和关闭 PT 融合的情况。
- PH→PHT、PT 融合、辅助 BCE 和一致性损失的梯度路径通过验证。
- 合成 HDF5 缓存完成交替训练、恢复、测试和 benchmark；连续训练与完整 round 边界恢复后的参数逐位一致。
- 检查优化器分组、尾 batch、阈值和 margin 读取、架构及数据契约拒绝、SwanLab 稀疏路由字段。
- Shell 语法、14 个新增 Python 文件的语法和新增文件空白检查通过。

## 实际数据与缓存

使用新配置执行 `audit --splits train val --include-benchmarks`，共检查 16 个数据文件。PH/PT 投影监督泄漏均为 0，训练和验证数据指纹与 Full 的 seed 42 sequential 运行相同：

```text
5b06282d94a7000e9fdf9c1e0d05168e1c71cb107b9f0674194eb1d9ec0d9fd5
```

对这些文件中的有效序列逐一检查共享缓存索引，均可解析。缓存的预训练模型身份、维度、最大长度和 float16 类型检查通过。

| 实体 | 所需唯一序列 | 缓存缺失 | 输入维度 | 最大长度 |
|---|---:|---:|---:|---:|
| Peptide | 348,175 | 0 | 960 | 15 |
| HLA | 148 | 0 | 960 | 34 |
| TCR | 267,164 | 0 | 768 | 34 |

详细运行产物为 [数据审计](preflight/audit.json) 和 [缓存验证](preflight/cache_validation.json)。本次完成实现和验证，未启动正式全量训练；性能比较需在两个模型各自选出的 best checkpoint 上进行。
