#!/usr/bin/env python3
"""Fit independent HDBSCAN clusterings per source dataset and compare models."""
from __future__ import annotations
import csv, json, logging, sys
from collections import Counter
from pathlib import Path
import joblib
import numpy as np

ROOT=Path('/home/mjp/Project/PLM/UnifyImmun')
BASE=ROOT/'analysis_results/joint_embedding_pca256_umap30_20261126'
OUT=ROOT/'analysis_results/joint_embedding_clusters_by_dataset_pca256_umap30_20261126'
MODELS=('stage_final','stage_MOE_consis','stage_MOE_PT')
TASKS=('PH','PT','PHT')
MIN_CLUSTER_SIZE=200
MIN_SAMPLES=15
log=logging.getLogger('hdbscan_by_source')

def atomic_json(path,obj):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)

def task_from_source(source): return source.split('/',1)[0]

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(OUT/'pipeline.log')])
 sys.path.insert(0,str(BASE/'dependencies'))
 import hdbscan
 meta=joblib.load(BASE/'sample_mapping.joblib')
 coords=np.load(BASE/'umap_coordinates.npy',mmap_mode='r')
 if coords.shape!=(len(meta['records']),30): raise ValueError(f'Unexpected coordinate shape {coords.shape}')
 sources=sorted({r[0] for r in meta['records']})
 assignments=np.full(len(meta['records']),-9999,dtype=np.int32)
 probabilities=np.zeros(len(meta['records']),dtype=np.float32)
 outlier_scores=np.full(len(meta['records']),np.nan,dtype=np.float32)
 summaries=[]
 for source in sources:
  ids=np.asarray([i for i,r in enumerate(meta['records']) if r[0]==source],dtype=np.int64)
  done=OUT/f'{source.replace("/","_")}_hdbscan.npz'
  if done.exists():
   result=np.load(done)
   if len(result['labels'])==len(ids):
    assignments[ids]=result['labels'];probabilities[ids]=result['probabilities'];outlier_scores[ids]=result['outlier_scores']
    log.info('Reused %s (%s samples)',source,len(ids));continue
  log.info('HDBSCAN fit %s (%s samples)',source,len(ids))
  model=hdbscan.HDBSCAN(min_cluster_size=MIN_CLUSTER_SIZE,min_samples=MIN_SAMPLES,
     metric='euclidean',algorithm='boruvka_kdtree',core_dist_n_jobs=12,
     cluster_selection_method='eom',approx_min_span_tree=True,prediction_data=False)
  labels=model.fit_predict(np.asarray(coords[ids],dtype=np.float32))
  probs=np.asarray(model.probabilities_,dtype=np.float32)
  outliers=np.asarray(model.outlier_scores_,dtype=np.float32)
  np.savez_compressed(done,labels=labels,probabilities=probs,outlier_scores=outliers)
  assignments[ids]=labels;probabilities[ids]=probs;outlier_scores[ids]=outliers
  n_clusters=len(set(labels)-{-1});noise=int((labels==-1).sum())
  summaries.append({'source':source,'samples':len(ids),'clusters':n_clusters,'noise_samples':noise,
      'noise_fraction':noise/len(ids),'cluster_sizes':{str(int(c)):int((labels==c).sum()) for c in sorted(set(labels)) if c>=0},
      'min_cluster_size':MIN_CLUSTER_SIZE,'min_samples':MIN_SAMPLES})
  log.info('%s done: clusters=%d noise=%d (%.2f%%)',source,n_clusters,noise,100*noise/len(ids))
  joblib.dump(model,OUT/f'{source.replace("/","_")}_hdbscan_model.joblib',compress=0)
 # Re-read all saved per-source summaries and ensure every sample was assigned.
 summaries=[]
 for source in sources:
  ids=np.asarray([i for i,r in enumerate(meta['records']) if r[0]==source],dtype=np.int64)
  p=OUT/f'{source.replace("/","_")}_hdbscan.npz'
  d=np.load(p);labels=d['labels'];
  if len(labels)!=len(ids): raise ValueError(f'Count mismatch: {source}')
  assignments[ids]=labels;probabilities[ids]=d['probabilities'];outlier_scores[ids]=d['outlier_scores']
  if np.any(labels==-9999): raise ValueError('Unassigned source sample')
  sizes=Counter(int(x) for x in labels if x>=0);noise=int((labels==-1).sum())
  summaries.append({'source':source,'samples':len(ids),'clusters':len(sizes),'noise_samples':noise,'noise_fraction':noise/len(ids),
    'cluster_sizes':{str(k):v for k,v in sorted(sizes.items())},'min_cluster_size':MIN_CLUSTER_SIZE,'min_samples':MIN_SAMPLES})
 np.savez_compressed(OUT/'all_dataset_hdbscan_assignments.npz',labels=assignments,probabilities=probabilities,outlier_scores=outlier_scores)
 atomic_json(OUT/'dataset_hdbscan_summary.json',{'input_umap':str(BASE/'umap_coordinates.npy'),'coordinates_shared':True,
  'fit_separately_by_source':True,'source_count':len(sources),'parameters':{'min_cluster_size':MIN_CLUSTER_SIZE,'min_samples':MIN_SAMPLES,'metric':'euclidean','cluster_selection_method':'eom','algorithm':'boruvka_kdtree'},'datasets':summaries})
 # Global unique sample assignment table.
 with (OUT/'unique_samples_clusters.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['sample_id','peptide','HLA','TCR','label','source','cluster','cluster_probability','outlier_score','UMAP_1','UMAP_2'])
  for i,(source,label) in enumerate(meta['records']):
   h,p,t=meta['triples'][i];w.writerow([i,p,h,t,label,source,assignments[i],probabilities[i],outlier_scores[i],*coords[i,:2]])
 # Per-model CSVs preserve original per-model winning probabilities and ties.
 for model,ids in meta['model_indices'].items():
  with (OUT/f'{model}_clustered_samples.csv').open('w',newline='') as f:
   w=csv.writer(f);w.writerow(['sample_id','peptide','HLA','TCR','label','probability','source','model','cluster','cluster_probability','outlier_score','UMAP_1','UMAP_2'])
   for j,i in enumerate(ids):
    source,label=meta['records'][i];h,p,t=meta['triples'][i]
    w.writerow([i,p,h,t,label,meta['probabilities'][model][j],source,model,assignments[i],probabilities[i],outlier_scores[i],*coords[i,:2]])
 # Summaries by dataset and model.
 with (OUT/'model_dataset_summary.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['task','source','model','samples','clusters','noise_samples','noise_fraction'])
  for source in sources:
   source_ids=np.asarray([i for i,r in enumerate(meta['records']) if r[0]==source],dtype=np.int64)
   for model,model_ids in meta['model_indices'].items():
    ids=np.intersect1d(source_ids,model_ids,assume_unique=True)
    labels=assignments[ids];noise=int((labels==-1).sum())
    w.writerow([task_from_source(source),source,model,len(ids),len(set(labels)-{-1}),noise,noise/len(ids) if len(ids) else 0])
 atomic_json(OUT/'completion.json',{'completed':True,'unique_samples':len(meta['records']),'model_rows':{k:len(v) for k,v in meta['model_indices'].items()},'source_datasets':len(sources)})
 log.info('Complete: %s',OUT)

if __name__=='__main__':main()
