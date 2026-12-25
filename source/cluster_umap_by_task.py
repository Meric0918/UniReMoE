#!/usr/bin/env python3
"""Fit one independent HDBSCAN per PH/PT/PHT task using shared 30D UMAP."""
from pathlib import Path
from collections import Counter
import csv
import json
import sys
import joblib
import numpy as np

ROOT=Path('/home/mjp/Project/PLM/UnifyImmun')
BASE=ROOT/'analysis_results/joint_embedding_pca256_umap30_20261126'
OUT=ROOT/'analysis_results/joint_embedding_clusters_by_task_pca256_umap30_20261127'
TASKS=('PH','PT','PHT')
MODELS=('stage_final','stage_MOE_consis','stage_MOE_PT')
MARKERS=('o','s','^','D','v','P','X','<','>','*')
MIN_CLUSTER_SIZE=200
MIN_SAMPLES=15

def write_json(path,value):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)

def main():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.colors import Normalize
 from matplotlib.lines import Line2D
 sys.path.insert(0,str(BASE/'dependencies'))
 import hdbscan
 OUT.mkdir(parents=True,exist_ok=True)
 meta=joblib.load(BASE/'sample_mapping.joblib')
 coords=np.load(BASE/'umap_coordinates.npy',mmap_mode='r')
 if coords.shape!=(len(meta['records']),30):raise ValueError(f'Expected 30D UMAP, got {coords.shape}')
 n=len(meta['records'])
 task_labels=np.full(n,-9999,dtype=np.int32)
 task_probs=np.zeros(n,dtype=np.float32)
 task_outliers=np.full(n,np.nan,dtype=np.float32)
 summaries=[]
 for task in TASKS:
  ids=np.asarray([i for i,r in enumerate(meta['records']) if r[0].startswith(task+'/')],dtype=np.int64)
  if not len(ids):raise ValueError(f'No samples in task {task}')
  print(f'Fitting {task}: n={len(ids):,}',flush=True)
  model=hdbscan.HDBSCAN(min_cluster_size=MIN_CLUSTER_SIZE,min_samples=MIN_SAMPLES,
      metric='euclidean',algorithm='boruvka_kdtree',core_dist_n_jobs=12,
      cluster_selection_method='eom',approx_min_span_tree=True,prediction_data=False)
  labels=model.fit_predict(np.asarray(coords[ids],dtype=np.float32))
  probs=np.asarray(model.probabilities_,dtype=np.float32)
  outliers=np.asarray(model.outlier_scores_,dtype=np.float32)
  task_labels[ids]=labels;task_probs[ids]=probs;task_outliers[ids]=outliers
  np.savez_compressed(OUT/f'{task}_hdbscan_assignments.npz',sample_ids=ids,labels=labels,probabilities=probs,outlier_scores=outliers)
  joblib.dump(model,OUT/f'{task}_hdbscan_model.joblib',compress=0)
  sizes=Counter(int(x) for x in labels if x>=0);noise=int((labels==-1).sum())
  summary={'task':task,'samples':len(ids),'clusters':len(sizes),'noise_samples':noise,'noise_fraction':noise/len(ids),
     'min_cluster_size':MIN_CLUSTER_SIZE,'min_samples':MIN_SAMPLES,'cluster_selection_method':'eom',
     'cluster_sizes':{str(k):v for k,v in sorted(sizes.items())}}
  summaries.append(summary)
  print(f"{task}: clusters={len(sizes)} noise={noise:,} ({noise/len(ids):.2%})",flush=True)
  # One task figure: all test sets together. Shape indicates split; color indicates task-level cluster.
  fig,ax=plt.subplots(figsize=(11,8))
  sources=sorted({r[0] for i,r in enumerate(meta['records']) if r[0].startswith(task+'/')})
  for source_idx,source in enumerate(sources):
   source_ids=ids[np.asarray([meta['records'][i][0]==source for i in ids])]
   local_labels=task_labels[source_ids]
   noise_ids=source_ids[local_labels==-1]
   cluster_ids=source_ids[local_labels>=0]
   marker=MARKERS[source_idx%len(MARKERS)]
   if len(noise_ids):
    ax.scatter(coords[noise_ids,0],coords[noise_ids,1],s=3,marker=marker,c='#bdbdbd',alpha=.42,linewidths=0,rasterized=True)
   if len(cluster_ids):
    ax.scatter(coords[cluster_ids,0],coords[cluster_ids,1],s=4,marker=marker,c=task_labels[cluster_ids],
       cmap='turbo',norm=Normalize(vmin=0,vmax=max(1,len(sizes)-1)),alpha=.74,linewidths=0,rasterized=True)
  handles=[]
  for source_idx,source in enumerate(sources):
   source_n=sum(1 for i in ids if meta['records'][i][0]==source)
   handles.append(Line2D([0],[0],marker=MARKERS[source_idx%len(MARKERS)],linestyle='None',markersize=7,
        markerfacecolor='#555555',markeredgecolor='none',label=f'{source.split("/",1)[1]} (n={source_n:,})'))
  ax.legend(handles=handles,title='Test sets (marker; samples)',loc='upper left',frameon=True,fontsize=8)
  sm=plt.cm.ScalarMappable(norm=Normalize(vmin=0,vmax=max(1,len(sizes)-1)),cmap='turbo');sm.set_array([])
  cb=fig.colorbar(sm,ax=ax,pad=.02,fraction=.035);cb.set_label('Task-level HDBSCAN cluster')
  ax.set_title(f'{task}: one HDBSCAN fit across all task test sets; {len(sizes)} clusters; noise {noise:,}/{len(ids):,} ({noise/len(ids):.1%})')
  ax.set_xlabel('UMAP 1 (projection of 30D UMAP)');ax.set_ylabel('UMAP 2 (projection of 30D UMAP)')
  ax.grid(alpha=.12);fig.tight_layout();fig.savefig(OUT/f'{task}_task_hdbscan_umap.png',bbox_inches='tight');plt.close(fig)
 if np.any(task_labels==-9999):raise ValueError('Some samples have no task-level cluster assignment')
 np.savez_compressed(OUT/'all_task_hdbscan_assignments.npz',labels=task_labels,probabilities=task_probs,outlier_scores=task_outliers)
 write_json(OUT/'task_hdbscan_summary.json',{'input_umap':str(BASE/'umap_coordinates.npy'),'input_umap_dimensions':30,
      'fit_scope':'one independent HDBSCAN per task; all source test splits within a task are combined',
      'parameters':{'min_cluster_size':MIN_CLUSTER_SIZE,'min_samples':MIN_SAMPLES,'metric':'euclidean','cluster_selection_method':'eom','algorithm':'boruvka_kdtree'},
      'tasks':summaries,'total_task_local_clusters':sum(x['clusters'] for x in summaries)})
 for model,ids in meta['model_indices'].items():
  with (OUT/f'{model}_task_clustered_samples.csv').open('w',newline='') as f:
   w=csv.writer(f);w.writerow(['sample_id','peptide','HLA','TCR','label','probability','source','model','task_cluster','cluster_probability','outlier_score','UMAP_1','UMAP_2'])
   for j,sid in enumerate(ids):
    source,label=meta['records'][sid];h,p,t=meta['triples'][sid]
    w.writerow([sid,p,h,t,label,meta['probabilities'][model][j],source,model,task_labels[sid],task_probs[sid],task_outliers[sid],*coords[sid,:2]])
 write_json(OUT/'completion.json',{'completed':True,'unique_samples':n,'model_rows':{k:len(v) for k,v in meta['model_indices'].items()},'tasks':len(TASKS)})
 print(f'Complete: {OUT}',flush=True)

if __name__=='__main__':main()
