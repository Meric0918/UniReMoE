# Task level HDBSCAN and future sample assignment

`cluster_umap_by_task_and_infer.py` fits one HDBSCAN model for each task after pooling all source datasets within that task. It uses the existing raw sequence embeddings, PCA 256 model, and UMAP 30 model.

For each cluster, the script counts the models that selected each member sample as its best predictor. Tied samples split one vote evenly among their tied models. The cluster is mapped to the model with the most votes. A new sample inherits that cluster model after HDBSCAN approximate prediction. A new sample predicted as noise (`cluster=-1`) is marked `unassigned`.

Fit models and produce cluster assignments:

```bash
python source/cluster_umap_by_task_and_infer.py fit
```

Predict a CSV with columns `sample_id,task,peptide,HLA,TCR`:

```bash
python source/cluster_umap_by_task_and_infer.py predict \
  --input-csv new_samples.csv \
  --output-csv new_samples_cluster_model.csv
```

For a task train file whose rows lack a `task` column, specify it explicitly. The same command works on large files in batches:

```bash
python source/cluster_umap_by_task_and_infer.py predict \
  --task PH \
  --input-csv dataset/PH/train.csv \
  --output-csv analysis_results/train_predictions/PH/predictions.csv \
  --batch-size 4096
```

Use task values `PH`, `PT`, or `PHT`. PH uses HLA and peptide, PT uses peptide and TCR, and PHT uses all three. The input sequences are encoded with ESMC-300M and TCR-BERT. The prediction file includes the assigned task cluster, HDBSCAN strength, mapped model, and the first two coordinates of the 30-dimensional UMAP embedding.

Large inputs are read and written in batches. If an individual sequence cannot be encoded, its source row is preserved with `encoding_status=encoding_failed`, `cluster=-1`, and `assigned_model=unassigned`; valid rows in the same batch continue through prediction.

Fit artifacts and training assignments are stored in:

`/home/mjp/Project/PLM/UnifyImmun/analysis_results/joint_embedding_task_clusters_pca256_umap30_20261127/`
