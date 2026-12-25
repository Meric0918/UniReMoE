#!/usr/bin/env python3
"""Joint, label-free PCA -> UMAP -> HDBSCAN on raw residue embeddings.

Raw matrices are right padded independently inside HLA/peptide/TCR slots.
An implicit centered matrix operator exploits repeated sequence embeddings;
it is algebraically the same matrix as the explicit 73,152-column input.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time

import h5py
import joblib
import numpy as np
import torch

ROOT = Path('/home/mjp/Project/PLM/UnifyImmun')
INPUT = ROOT / 'reports/sequential_best_sample_winners_20261126/ordered_embeddings'
OUTPUT = ROOT / 'analysis_results/joint_embedding_pca256_umap30_20261126'
MODELS = ('stage_final', 'stage_MOE_consis', 'stage_MOE_PT')
ENTITIES = ('HLA', 'peptide', 'TCR')
DIMS = (960, 960, 768)
MAX_LENGTHS = (34, 15, 34)
WIDTHS = tuple(d * length for d, length in zip(DIMS, MAX_LENGTHS))
log = logging.getLogger('joint_embeddings')


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def save_joblib(path, value, compress=0):
    temporary = path.with_suffix(path.suffix + '.tmp')
    joblib.dump(value, temporary, compress=compress)
    temporary.replace(path)


def read_metadata(input_dir, out):
    records, triples, lookup = [], [], {}
    maps, inputs, probabilities = {}, {}, {}
    for model in MODELS:
        path = input_dir / f'{model}_HLA_peptide_TCR_embeddings.h5'
        with h5py.File(path, 'r') as f:
            assert json.loads(f.attrs['segment_order']) == list(ENTITIES)
            assert json.loads(f.attrs['segment_dimensions']) == list(DIMS)
            md = f['metadata']
            arrays = {name: md[name].asstr()[:] for name in (*ENTITIES, 'source')}
            labels, probs = md['label'][:], md['probability'][:]
            ids = np.empty(len(labels), np.int64)
            for i in range(len(labels)):
                triple = tuple(arrays[e][i] for e in ENTITIES)
                source, label = arrays['source'][i], int(labels[i])
                sid = lookup.get(triple)
                if sid is None:
                    sid = len(records)
                    lookup[triple] = sid
                    triples.append(triple)
                    records.append((source, label))
                elif records[sid] != (source, label):
                    raise ValueError('Same raw feature tuple has inconsistent source/label')
                ids[i] = sid
            if len(np.unique(ids)) != len(ids):
                raise ValueError(f'Duplicate samples within {model}')
            maps[model], probabilities[model] = ids, probs
            inputs[model] = {
                'path': str(path), 'bytes': path.stat().st_size,
                'mtime_ns': path.stat().st_mtime_ns, 'rows': len(ids),
                'esmc_fingerprint': str(f.attrs['esmc_checkpoint_fingerprint']),
                'tcr_fingerprint': str(f.attrs['tcr_bert_checkpoint_fingerprint']),
            }
    sequences = [[''] + sorted({t[j] for t in triples if t[j]}) for j in range(3)]
    dictionaries = [{s: i for i, s in enumerate(seq)} for seq in sequences]
    entity_ids = np.array([[dictionaries[j][t[j]] for j in range(3)] for t in triples], np.int64)
    membership = np.zeros((len(records), 3), dtype=bool)
    for j, model in enumerate(MODELS):
        membership[maps[model], j] = True
    meta = dict(records=records, triples=triples, sequences=sequences,
                entity_ids=entity_ids, model_indices=maps, probabilities=probabilities,
                membership=membership, inputs=inputs)
    save_joblib(out / 'sample_mapping.joblib', meta, compress=3)
    log.info('Unique samples=%s; input rows=%s; tied samples=%s; unique entity counts=%s',
             len(records), sum(len(v) for v in maps.values()),
             int((membership.sum(1) > 1).sum()), [len(s)-1 for s in sequences])
    return meta


def extract_entity_features(meta):
    # Store each native entity matrix only once. Padding has fixed entity boundaries.
    matrices = [np.zeros((len(seq), width), np.float32)
                for seq, width in zip(meta['sequences'], WIDTHS)]
    seen = [np.zeros(len(seq), bool) for seq in meta['sequences']]
    for s in seen:
        s[0] = True
    compared = 0
    for model in MODELS:
        ids = meta['model_indices'][model]
        with h5py.File(meta['inputs'][model]['path'], 'r') as f:
            offsets, lengths = f['offsets'][:], f['segment_lengths'][:]
            assert np.array_equal(np.diff(offsets), (lengths.astype(np.uint64)*DIMS).sum(1))
            for start in range(0, len(ids), 256):
                stop = min(start+256, len(ids))
                batch_ids = meta['entity_ids'][ids[start:stop]]
                audit = (start % 8192 == 0)
                if not audit and all(seen[j][batch_ids[:, j]].all() for j in range(3)):
                    continue
                base = int(offsets[start])
                values = f['flat_embeddings'][base:int(offsets[stop])]
                for local, row in enumerate(range(start, stop)):
                    position = int(offsets[row]) - base
                    for j, dim in enumerate(DIMS):
                        length, eid = int(lengths[row, j]), int(batch_ids[local, j])
                        size = length*dim
                        if length > MAX_LENGTHS[j] or (eid == 0) != (length == 0):
                            raise ValueError('Invalid segment length or absent entity')
                        block = values[position:position+size]
                        if not seen[j][eid]:
                            matrices[j][eid, :size] = block
                            seen[j][eid] = True
                        elif audit and local == 0:
                            if not np.array_equal(matrices[j][eid, :size], block):
                                raise ValueError('Repeated sequence embeddings differ across input caches')
                            compared += 1
                        position += size
                if start % 32768 == 0:
                    log.info('Raw extraction %s %s/%s; unique entities loaded=%s',
                             model, stop, len(ids), [int(s.sum()) for s in seen])
    if not all(s.all() for s in seen):
        raise ValueError('Not all sequence vectors were extracted')
    for matrix in matrices:
        for start in range(0, len(matrix), 4096):
            if not np.isfinite(matrix[start:start+4096]).all():
                raise ValueError('Nonfinite raw embeddings')
    log.info('Raw extraction complete; repeated block equality checks=%s', compared)
    return matrices, compared


class CenteredEntityMatrix:
    def __init__(self, matrices, ids, device):
        self.n = len(ids)
        self.matrices = [torch.as_tensor(m, device=device, dtype=torch.float32) for m in matrices]
        self.ids = [torch.as_tensor(ids[:, j].copy(), device=device) for j in range(len(matrices))]
        self.widths = [m.shape[1] for m in self.matrices]
        self.device = device
        self.means, self.frequencies = [], []
        for e, index in zip(self.matrices, self.ids):
            freq = torch.bincount(index, minlength=len(e)).float()
            self.frequencies.append(freq)
            self.means.append((freq @ e) / self.n)

    def right(self, v):
        result = torch.zeros((self.n, v.shape[1]), device=self.device)
        offset = 0
        for e, ids, mean, width in zip(self.matrices, self.ids, self.means, self.widths):
            block = v[offset:offset+width]
            result += (e @ block)[ids] - (mean @ block)
            offset += width
        return result

    def left(self, q):
        result, qsum = [], q.sum(0)
        for e, ids, mean in zip(self.matrices, self.ids, self.means):
            aggregated = torch.zeros((len(e), q.shape[1]), device=self.device)
            aggregated.index_add_(0, ids, q)
            result.append(e.T @ aggregated - mean[:, None]*qsum)
        return torch.cat(result, dim=0)

    def total_ss(self):
        total = torch.zeros((), device=self.device, dtype=torch.float64)
        for e, freq, mean in zip(self.matrices, self.frequencies, self.means):
            for start in range(0, len(e), 2048):
                norms = e[start:start+2048].square().sum(1, dtype=torch.float64)
                total += (norms*freq[start:start+2048]).sum()
            total -= self.n*mean.double().square().sum()
        return float(total.cpu())


def operator_reference_check():
    rng = np.random.default_rng(17)
    matrices = [rng.normal(size=(7, 9)).astype('float32'), rng.normal(size=(5, 4)).astype('float32')]
    ids = np.column_stack([rng.integers(0, 7, 31), rng.integers(0, 5, 31)])
    operator = CenteredEntityMatrix(matrices, ids, 'cpu')
    x = np.concatenate([m[ids[:, j]] for j, m in enumerate(matrices)], axis=1)
    x -= x.mean(0)
    v = rng.normal(size=(13, 6)).astype('float32')
    q = rng.normal(size=(31, 6)).astype('float32')
    np.testing.assert_allclose(operator.right(torch.from_numpy(v)).numpy(), x@v, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(operator.left(torch.from_numpy(q)).numpy(), x.T@q, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(operator.total_ss(), np.square(x).sum(), rtol=1e-5)
    log.info('Implicit centered operator matches independent explicit-matrix reference')


def run_pca(meta, out, args):
    operator_reference_check()
    matrices, checks = extract_entity_features(meta)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        required = sum(m.nbytes for m in matrices) + 3*1024**3
        free, _ = torch.cuda.mem_get_info()
        if free < required:
            log.info('GPU memory insufficient; using CPU operator')
            device = 'cpu'
    torch.set_num_threads(args.jobs)
    torch.backends.cuda.matmul.allow_tf32 = False
    operator = CenteredEntityMatrix(matrices, meta['entity_ids'], device)
    del matrices
    gc.collect()
    log.info('PCA device=%s shape=(%s,%s) rank=%s power_iterations=%s',
             device, operator.n, sum(WIDTHS), args.pca_components, args.power_iterations)
    total_ss = operator.total_ss()
    generator = torch.Generator(device=device).manual_seed(args.seed)
    rank = args.pca_components+30
    omega = torch.randn((sum(WIDTHS), rank), generator=generator, device=device)
    q = torch.linalg.qr(operator.right(omega), mode='reduced').Q
    del omega
    for iteration in range(args.power_iterations):
        z = torch.linalg.qr(operator.left(q), mode='reduced').Q
        q = torch.linalg.qr(operator.right(z), mode='reduced').Q
        log.info('PCA power iteration %s/%s', iteration+1, args.power_iterations)
    b = operator.left(q).T.double()
    values, vectors = torch.linalg.eigh(b @ b.T)
    order = torch.argsort(values, descending=True)[:args.pca_components]
    singular = values[order].clamp_min(0).sqrt()
    if (singular <= 1e-8).any():
        raise ValueError('Insufficient numerical PCA rank')
    components = ((vectors[:, order].T @ b)/singular[:, None]).float()
    signs = torch.sign(components[torch.arange(len(components), device=device), components.abs().argmax(1)])
    components *= signs[:, None]
    scores = operator.right(components.T)
    variance = scores.double().square().sum(0)/(operator.n-1)
    ratios = variance/(total_ss/(operator.n-1))
    orth_error = float((components@components.T-torch.eye(len(components), device=device)).abs().max())
    probe = torch.as_tensor(np.linspace(0, operator.n-1, 23, dtype=int), device=device)
    explicit = torch.cat([e[index[probe]]-mean for e,index,mean in zip(operator.matrices,operator.ids,operator.means)],1)
    check = explicit@components.T
    torch.testing.assert_close(check, scores[probe], rtol=2e-4, atol=2e-3)
    if orth_error > 0.005:
        raise ValueError(f'PCA orthogonality error={orth_error}')
    score_array = scores.cpu().numpy()
    mean = torch.cat(operator.means).cpu().numpy()
    np.save(out/'pca_coordinates.npy', score_array)
    np.savez_compressed(out/'pca_model.npz', mean=mean, components=components.cpu().numpy(),
                        explained_variance=variance.cpu().numpy(), explained_variance_ratio=ratios.cpu().numpy(),
                        singular_values=singular.cpu().numpy())
    stats = dict(raw_dimension=sum(WIDTHS), components=args.pca_components,
                 cumulative_explained_variance=float(ratios.sum()), orthogonality_max_error=orth_error,
                 repeated_raw_block_checks=checks, samples=operator.n, device=device,
                 algorithm='all-sample implicit centered randomized PCA', oversamples=30,
                 power_iterations=args.power_iterations, pooling='none', standardization='centering only')
    save_json(out/'pca_summary.json',stats)
    log.info('PCA finished, explained variance %.4f%%',100*stats['cumulative_explained_variance'])
    del operator, scores, q, b, components, explicit
    gc.collect()
    if device == 'cuda': torch.cuda.empty_cache()
    return score_array


def run_umap(scores, out, args):
    import umap
    from sklearn.utils import check_random_state
    from threadpoolctl import threadpool_limits
    knn_path = out/'knn_graph.joblib'
    if knn_path.exists():
        knn = joblib.load(knn_path)
    else:
        log.info('UMAP nearest-neighbor search, %s samples, jobs=%s',len(scores),args.jobs)
        with threadpool_limits(limits=1):
            knn = umap.umap_.nearest_neighbors(
                scores, n_neighbors=args.neighbors, metric='euclidean', metric_kwds={},
                angular=False, random_state=check_random_state(args.seed),
                low_memory=True,n_jobs=args.jobs,verbose=True)
        save_joblib(knn_path,knn)
    log.info('UMAP layout: %s dimensions, %s epochs',args.umap_dimensions,args.epochs)
    reducer = umap.UMAP(n_neighbors=args.neighbors,n_components=args.umap_dimensions,
                        min_dist=0.0,metric='euclidean',n_epochs=args.epochs,
                        random_state=args.seed,n_jobs=1,low_memory=True,init=args.umap_init,
                        precomputed_knn=knn,verbose=True,tqdm_kwds={'disable': True})
    with threadpool_limits(limits=1):
        coords = reducer.fit_transform(scores)
    if coords.shape != (len(scores),args.umap_dimensions) or not np.isfinite(coords).all():
        raise ValueError('Invalid UMAP coordinates')
    np.save(out/'umap_coordinates.npy',coords)
    save_joblib(out/'umap_model.joblib',reducer)
    log.info('UMAP finished')
    return coords


def run_hdbscan(coords, out, args):
    sys.path.insert(0,str(out/'dependencies'))
    import hdbscan
    log.info('HDBSCAN starting min_cluster_size=%s min_samples=%s',args.min_cluster_size,args.min_samples)
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=args.min_cluster_size,min_samples=args.min_samples,
        metric='euclidean',algorithm='boruvka_kdtree',core_dist_n_jobs=args.jobs,
        cluster_selection_method='eom',approx_min_span_tree=True,
        prediction_data=False)
    labels = clusterer.fit_predict(coords)
    probs, outliers = clusterer.probabilities_, clusterer.outlier_scores_
    if not np.isfinite(probs).all(): raise ValueError('Invalid HDBSCAN membership probabilities')
    np.savez_compressed(out/'hdbscan_assignments.npz',labels=labels,probabilities=probs,outlier_scores=outliers)
    save_joblib(out/'hdbscan_model.joblib',clusterer)
    summary=dict(clusters=len(set(labels)-{-1}),noise_samples=int((labels==-1).sum()),
                 noise_fraction=float((labels==-1).mean()),min_cluster_size=args.min_cluster_size,
                 min_samples=args.min_samples,cluster_selection_method='eom',algorithm='boruvka_kdtree',
                 cluster_persistence=clusterer.cluster_persistence_.tolist(),
                 nonfinite_outlier_scores=int((~np.isfinite(outliers)).sum()))
    save_json(out/'clustering_summary.json',summary)
    log.info('HDBSCAN finished: %s clusters, noise=%.2f%%',summary['clusters'],100*summary['noise_fraction'])
    return labels,probs,outliers


def export_results(meta,coords,labels,probs,outliers,out,args):
    from collections import Counter
    n=len(labels)
    fields=['sample_id','peptide','HLA','TCR','label','probability','source','model',
            'cluster','cluster_probability','outlier_score']+[f'UMAP_{i+1}' for i in range(coords.shape[1])]
    for model in MODELS:
        with (out/f'{model}_clustered_samples.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(fields)
            for j,sid in enumerate(meta['model_indices'][model]):
                h,p,t=meta['triples'][sid];source,label=meta['records'][sid]
                writer.writerow([sid,p,h,t,label,meta['probabilities'][model][j],source,model,
                                 labels[sid],probs[sid],outliers[sid],*coords[sid]])
    with (out/'unique_samples_clusters.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow([s for s in fields if s!='probability'])
        for sid in range(n):
            h,p,t=meta['triples'][sid];source,label=meta['records'][sid]
            members='|'.join(m for j,m in enumerate(MODELS) if meta['membership'][sid,j])
            writer.writerow([sid,p,h,t,label,source,members,labels[sid],probs[sid],outliers[sid],*coords[sid]])
    grouped=Counter((int(labels[i]),meta['records'][i][0]) for i in range(n))
    with (out/'cluster_source_counts.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['cluster','source','samples'])
        writer.writerows((*key,value) for key,value in sorted(grouped.items()))
    sources=sorted({r[0] for r in meta['records']})
    stats=[]
    for cluster in sorted(set(labels)):
        indices=np.flatnonzero(labels==cluster)
        counts=Counter(meta['records'][i][0] for i in indices)
        dominant,dc=counts.most_common(1)[0]
        stats.append([int(cluster),len(indices),sum(meta['records'][i][1] for i in indices)/len(indices),
                      float(probs[indices].mean()),dominant,dc/len(indices),
                      *meta['membership'][indices].sum(0).tolist()])
    with (out/'cluster_summary.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['cluster','samples','positive_fraction','mean_cluster_probability',
                         'dominant_source','dominant_source_fraction',*MODELS])
        writer.writerows(stats)
    by_model={}
    for model,ids in meta['model_indices'].items():
        by_model[model]={'samples':len(ids),'clusters':len(set(labels[ids])-{-1}),
                         'noise_samples':int((labels[ids]==-1).sum()),'noise_fraction':float((labels[ids]==-1).mean())}
    save_json(out/'model_summary.json',by_model)
    make_plots(meta,coords,labels,out)
    pca=json.loads((out/'pca_summary.json').read_text())
    clustering=json.loads((out/'clustering_summary.json').read_text())
    connectivity_path=out/'neighbor_connectivity.json'
    connectivity_note=''
    if connectivity_path.exists():
        connectivity=json.loads(connectivity_path.read_text())
        connectivity_note=(f"邻居图含 {connectivity['components']} 个连通分量，"
                           f"最大分量大小为 {connectivity['largest_component_sizes'][:5]}；"
                           f"孤立样本 {connectivity['isolated_samples']}，详见 neighbor_connectivity.json。")
    report=f'''# 联合 PCA → UMAP → HDBSCAN

输入为三个模型的最佳样本 CSV 对应的原始残基 HDF5 cache。合并并去重后 {n:,} 个样本参与一次联合拟合；三模型结果共享坐标与 cluster ID。

- 原始输入：HLA 34×960 + peptide 15×960 + TCR 34×768 = 73,152 维。每个实体右侧补零，缺失实体全零；保留全部原始残基值，无 pooling、无 trainable projection。
- PCA：全样本中心化 randomized PCA，{args.pca_components} 维，oversampling=30，power_iterations={args.power_iterations}，解释方差累计 {pca['cumulative_explained_variance']:.4%}。利用重复实体的隐式矩阵乘法避免实体向量重复存储，不抽样拟合。组件保存在 pca_model.npz。
- UMAP：{args.umap_dimensions} 维，n_neighbors={args.neighbors}，min_dist=0，euclidean，n_epochs={args.epochs}，random_state={args.seed}，init={args.umap_init}。坐标位于 umap_coordinates.npy。{connectivity_note}
- HDBSCAN：min_cluster_size={args.min_cluster_size}，min_samples={args.min_samples}，euclidean，eom，Boruvka KDTree。得到 {clustering['clusters']} 个簇，噪声 {clustering['noise_samples']:,}（{clustering['noise_fraction']:.2%}）。cluster=-1 表示噪声，cluster_probability 为密度聚类成员强度，不是模型预测概率。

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

隐式矩阵乘法已与独立显式矩阵参考比较。源 HDF5 offsets 与分段长度匹配，重复实体 embedding 抽查相同；PCA 抽取样本的显式投影与隐式结果一致，组件正交误差 {pca['orthogonality_max_error']:.3g}。全部样本写回同一 sample_id 空间。
'''
    (out/'README.md').write_text(report)
    log.info('CSV exports, summaries and plots complete')


def make_plots(meta,coords,labels,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'figure.dpi':150})
    rng=np.random.default_rng(42)
    order=rng.permutation(len(coords))
    def clusters(ax, indices):
        noise=indices[labels[indices]==-1]; valid=indices[labels[indices]>=0]
        ax.scatter(coords[noise,0],coords[noise,1],s=.15,c='#bdbdbd',alpha=.25,rasterized=True)
        ax.scatter(coords[valid,0],coords[valid,1],s=.15,c=labels[valid],cmap='turbo',
                   vmin=0,vmax=max(1,int(labels.max())),alpha=.4,rasterized=True)
        ax.set(xlabel='UMAP 1 (of 10 dimensions)',ylabel='UMAP 2 (of 10 dimensions)')
    fig,ax=plt.subplots(figsize=(9,7));clusters(ax,order)
    ax.set_title(f'HDBSCAN: {len(set(labels)-{-1})} clusters; noise {(labels==-1).mean():.1%}')
    fig.tight_layout();fig.savefig(out/'umap_clusters.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,7))
    sources=sorted({r[0] for r in meta['records']})
    source_ids=np.asarray([sources.index(r[0]) for r in meta['records']])
    for j,source in enumerate(sources):
        idx=order[source_ids[order]==j]
        ax.scatter(coords[idx,0],coords[idx,1],s=.15,c=[plt.get_cmap('tab10')(j)],alpha=.4,label=source,rasterized=True)
    ax.set(xlabel='UMAP 1 (of 10 dimensions)',ylabel='UMAP 2 (of 10 dimensions)',title='Dataset sources in the shared embedding')
    ax.legend(markerscale=12,loc='center left',bbox_to_anchor=(1,0.5));fig.tight_layout()
    fig.savefig(out/'umap_sources.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(18,6),sharex=True,sharey=True)
    for ax,model in zip(axes,MODELS):
        idx=meta['model_indices'][model];clusters(ax,rng.permutation(idx));ax.set_title(f'{model}\nN={len(idx):,}')
    fig.tight_layout();fig.savefig(out/'umap_model_subsets.png');plt.close(fig)
    ratios=np.load(out/'pca_model.npz')['explained_variance_ratio']
    fig,ax=plt.subplots(figsize=(8,5));ax.plot(np.arange(1,len(ratios)+1),np.cumsum(ratios))
    ax.set(xlabel='PCA components',ylabel='Cumulative explained variance',ylim=(0,1),title='Full-sample raw-embedding PCA')
    ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'pca_explained_variance.png');plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,default=INPUT)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    parser.add_argument('--pca-components',type=int,default=256)
    parser.add_argument('--power-iterations',type=int,default=4)
    parser.add_argument('--umap-dimensions',type=int,default=30)
    parser.add_argument('--umap-init',choices=['pca','spectral','random'],default='pca')
    parser.add_argument('--neighbors',type=int,default=30)
    parser.add_argument('--epochs',type=int,default=200)
    parser.add_argument('--min-cluster-size',type=int,default=200)
    parser.add_argument('--min-samples',type=int,default=15)
    parser.add_argument('--jobs',type=int,default=12)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(),logging.FileHandler(out/'pipeline.log')])
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    path=out/'run_config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('Existing output directory has different parameters; use another output-dir')
    save_json(path,config)
    start=time.time()
    if (out/'sample_mapping.joblib').exists():
        meta=joblib.load(out/'sample_mapping.joblib')
        for record in meta['inputs'].values():
            p=Path(record['path'])
            if p.stat().st_size!=record['bytes'] or p.stat().st_mtime_ns!=record['mtime_ns']:
                raise ValueError('Input changed since cached stages')
    else: meta=read_metadata(args.input_dir,out)
    if (out/'pca_coordinates.npy').exists() and (out/'pca_summary.json').exists():
        scores=np.load(out/'pca_coordinates.npy')
    else: scores=run_pca(meta,out,args)
    if (out/'umap_coordinates.npy').exists() and (out/'umap_model.joblib').exists(): coords=np.load(out/'umap_coordinates.npy')
    else: coords=run_umap(scores,out,args)
    if (out/'hdbscan_assignments.npz').exists() and (out/'clustering_summary.json').exists() and (out/'hdbscan_model.joblib').exists():
        c=np.load(out/'hdbscan_assignments.npz');labels,probs,outliers=c['labels'],c['probabilities'],c['outlier_scores']
    else: labels,probs,outliers=run_hdbscan(coords,out,args)
    export_results(meta,coords,labels,probs,outliers,out,args)
    import sklearn,umap
    save_json(out/'completion.json',{'completed':True,'seconds_this_invocation':time.time()-start,
               'samples':len(meta['records']),'inputs':meta['inputs'],
               'versions':{'numpy':np.__version__,'torch':torch.__version__,'sklearn':sklearn.__version__,
                           'umap':umap.__version__,'hdbscan':'0.8.40'}})
    log.info('COMPLETE %s',out)


if __name__=='__main__':
    main()
