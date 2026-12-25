#!/usr/bin/env python3
"""Plot independently fitted dataset-specific HDBSCAN clusters by task."""
from pathlib import Path
from collections import Counter
import json
import joblib
import numpy as np

ROOT=Path('/home/mjp/Project/PLM/UnifyImmun')
BASE=ROOT/'analysis_results/joint_embedding_pca256_umap30_20261126'
CLUSTERS=ROOT/'analysis_results/joint_embedding_clusters_by_dataset_pca256_umap30_20261126'
MODELS=('stage_final','stage_MOE_consis','stage_MOE_PT')
TASKS=('PH','PT','PHT')
MARKERS=('o','s','^','D','v','P','X','<','>','*')

def main():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.colors import Normalize
 from matplotlib.lines import Line2D
 plt.rcParams.update({'font.size':10,'figure.dpi':180})
 meta=joblib.load(BASE/'sample_mapping.joblib')
 coords=np.load(BASE/'umap_coordinates.npy',mmap_mode='r')
 assignments=np.load(CLUSTERS/'all_dataset_hdbscan_assignments.npz')
 labels=assignments['labels']
 if coords.shape!=(len(meta['records']),30) or labels.shape!=(len(meta['records']),):
  raise ValueError('Expected shared 30D UMAP coordinates and one HDBSCAN label per unique sample')
 if np.any(labels==-9999):raise ValueError('Found samples without an HDBSCAN assignment')
 summary=json.loads((CLUSTERS/'dataset_hdbscan_summary.json').read_text())
 sources=sorted({r[0] for r in meta['records']})
 counts={r['source']:r['clusters'] for r in summary['datasets']}
 for task in TASKS:
  task_sources=[s for s in sources if s.startswith(task+'/')]
  cluster_key={}; ranges={}; cursor=0
  for source in task_sources:
   unique=sorted(int(c) for c in set(labels[i] for i,r in enumerate(meta['records']) if r[0]==source) if c>=0)
   ranges[source]=(cursor,cursor+len(unique))
   for local in unique:cluster_key[(source,local)]=cursor;cursor+=1
  fig,ax=plt.subplots(figsize=(11,8))
  model_ids={m:set(int(i) for i in meta['model_indices'][m]) for m in MODELS}
  for s_index,source in enumerate(task_sources):
   ids=np.asarray([i for i,r in enumerate(meta['records']) if r[0]==source],dtype=np.int64)
   labs=labels[ids]
   noise_ids=ids[labs==-1]
   valid_ids=ids[labs>=0]
   marker=MARKERS[s_index%len(MARKERS)]
   if len(noise_ids):
    ax.scatter(coords[noise_ids,0],coords[noise_ids,1],s=3,marker=marker,c='#bdbdbd',alpha=.45,
               linewidths=0,rasterized=True)
   if len(valid_ids):
    color_ids=np.asarray([cluster_key[(source,int(labels[i]))] for i in valid_ids])
    ax.scatter(coords[valid_ids,0],coords[valid_ids,1],s=4,marker=marker,c=color_ids,
               cmap='turbo',norm=Normalize(vmin=0,vmax=max(1,cursor-1)),alpha=.75,
               linewidths=0,rasterized=True)
  # source marker legend and one categorical color scale for dataset-local clusters
  source_handles=[]
  for i,source in enumerate(task_sources):
   n=sum(1 for r in meta['records'] if r[0]==source)
   start,end=ranges[source]
   source_handles.append(Line2D([0],[0],marker=MARKERS[i%len(MARKERS)],linestyle='None',
       markersize=7,markerfacecolor='#555555',markeredgecolor='none',
       label=f'{source.split("/",1)[1]} (n={n:,}; k={counts[source]})'))
  ax.legend(handles=source_handles,title='Test sets (marker; sample count; clusters)',
            loc='upper left',frameon=True,fontsize=8)
  if cursor:
   sm=plt.cm.ScalarMappable(norm=Normalize(0,max(1,cursor-1)),cmap='turbo');sm.set_array([])
   cb=fig.colorbar(sm,ax=ax,pad=.02,fraction=.035)
   ticks=[];ticklabels=[]
   for source in task_sources:
    a,b=ranges[source]
    if b>a:
     ticks.append((a+b-1)/2)
     ticklabels.append(source.split('/',1)[1])
   cb.set_ticks(ticks);cb.set_ticklabels(ticklabels);cb.set_label('Dataset-local HDBSCAN cluster colors')
  noise=int(sum((labels[i]==-1) for i,r in enumerate(meta['records']) if r[0].startswith(task+'/')))
  n=sum(1 for r in meta['records'] if r[0].startswith(task+'/'))
  ax.set_title(f'{task}: HDBSCAN fitted separately for each test set; {cursor} clusters total; noise {noise:,}/{n:,} ({noise/n:.1%})')
  ax.set_xlabel('UMAP 1 (projection of 30D UMAP)')
  ax.set_ylabel('UMAP 2 (projection of 30D UMAP)')
  ax.grid(alpha=.12)
  fig.tight_layout()
  path=CLUSTERS/f'{task}_hdbscan_clusters_umap.png'
  fig.savefig(path,bbox_inches='tight');plt.close(fig)
  print(task,'clusters',cursor,'noise',noise,'file',path)

if __name__=='__main__':main()
