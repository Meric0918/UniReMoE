# 联合 PCA → UMAP → HDBSCAN

输入为三个模型的最佳样本 CSV 对应的原始残基 HDF5 cache。合并并去重后 450,756 个样本参与一次联合拟合；三模型结果共享坐标与 cluster ID。

- 原始输入：HLA 34×960 + peptide 15×960 + TCR 34×768 = 73,152 维。每个实体右侧补零，缺失实体全零；保留全部原始残基值，无 pooling、无 trainable projection。
- PCA：全样本中心化 randomized PCA，256 维，oversampling=30，power_iterations=4，解释方差累计 86.0337%。利用重复实体的隐式矩阵乘法避免实体向量重复存储，不抽样拟合。组件保存在 pca_model.npz。
- UMAP：30 维，n_neighbors=30，min_dist=0，euclidean，n_epochs=200，random_state=42，init=pca。坐标位于 umap_coordinates.npy。
- HDBSCAN：min_cluster_size=200，min_samples=15，euclidean，eom，Boruvka KDTree。得到 337 个簇，噪声 24,737（5.49%）。cluster=-1 表示噪声，cluster_probability 为密度聚类成员强度，不是模型预测概率。

label、probability、source、模型归属均未用于 PCA/UMAP/HDBSCAN 拟合。上游模型归属由真实标签挑选最优概率而来，属于事后分组；聚类结果不能当作独立测试集上的模型选择准确率。

PH 缺失 TCR，PT 缺失 HLA，这种输入结构和序列长度可能主导部分聚类。请结合 cluster_source_counts.csv 与 cluster_summary.csv 解读；簇号本身没有预先指定的生物学含义。当前参数为一次探索性设定，未进行标签驱动调参。

## 输出

- unique_samples_clusters.csv：全部去重样本及聚类结果，sample_id 与 PCA/UMAP 数组行号一致。
- 各 stage_*_clustered_samples.csv：按原始三份模型 CSV 行序写回，保留 peptide/HLA/TCR/label/probability/source/model，并附聚类标签、成员强度、outlier_score、10 维 UMAP 坐标。并列样本在各模型文件中保持相同 sample_id/坐标/簇。
- pca_coordinates.npy、pca_model.npz、umap_coordinates.npy、umap_model.joblib、hdbscan_assignments.npz、hdbscan_model.joblib：数值结果与可复用拟合对象。
- model_summary.json、cluster_summary.csv、cluster_source_counts.csv：各模型/簇/来源组成。
- umap_clusters.png、umap_sources.png、umap_model_subsets.png：10 维 UMAP 的前两个坐标投影。聚类使用全部 10 维；图中的二维重叠不等同于同簇。
- pca_explained_variance.png：PCA 累计解释方差。

## 检查

隐式矩阵乘法已与独立显式矩阵参考比较。源 HDF5 offsets 与分段长度匹配，重复实体 embedding 抽查相同；PCA 抽取样本的显式投影与隐式结果一致，组件正交误差 9.54e-07。全部样本写回同一 sample_id 空间。
