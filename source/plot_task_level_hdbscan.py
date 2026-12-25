#!/usr/bin/env python3
"""Draw task-pooled HDBSCAN clusters in the shared 30D UMAP embedding."""
from pathlib import Path
import json
import joblib
import numpy as np

ROOT=Path('/home/mjp/Project/PLM/UnifyImmun')
BASE=ROOT/'analysis_results/joint_embedding_pca256_umap30_20261126'
OUT=ROOT/'analysis_results/joint_embedding_task_clusters_pca256_umap30_20261127'
TASKS=('PH','PT','PHT')
MODELS=('stage_final','stage_MOE_consis','stage_MOE_PT')

def main():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.colors import BoundaryNorm
 plt.rcParams.update({'font.size':10,'figure.dpi':180})
 meta=joblib.load(BASE/'sample_mapping.joblib')
 coords=np.load(BASE/'umap_coordinates.npy',mmap_mode='r')
 assignments=np.load(OUT/'task_cluster_assignments.npz')
 labels=assignments['labels']
 mapping=json.loads((OUT/'cluster_model_map.json').read_text())
 summary=json.loads((OUT/'fit_summary.json').read_text())
 if coords.shape!=(len(meta['records']),30) or labels.shape!=(len(meta['records']),):
  raise ValueError('Expected aligned 30D UMAP coordinates and task-level assignments')
 for task in TASKS:
  ids=np.asarray([i for i,r in enumerate(meta['records']) if r[0].startswith(task+'/')],dtype=np.int64)
  task_labels=labels[ids]
  noise=ids[task_labels==-1]
  valid=ids[task_labels>=0]
  n_clusters=summary['tasks'][task]['clusters']
  fig,ax=plt.subplots(figsize=(11,8))
  if len(noise):
   ax.scatter(coords[noise,0],coords[noise,1],s=2,c='#bdbdbd',alpha=.45,
              linewidths=0,rasterized=True,label='Noise')
  if len(valid):
   ax.scatter(coords[valid,0],coords[valid,1],s=3,c=labels[valid],cmap='turbo',
              vmin=0,vmax=max(1,n_clusters-1),alpha=.72,linewidths=0,rasterized=True)
   sm=plt.cm.ScalarMappable(cmap='turbo',norm=plt.Normalize(vmin=0,vmax=max(1,n_clusters-1)))
   sm.set_array([])
   cb=fig.colorbar(sm,ax=ax,pad=.02,fraction=.035)
   cb.set_label('HDBSCAN cluster ID (task-local)')
   ticks=np.unique(np.linspace(0,max(0,n_clusters-1),min(8,n_clusters),dtype=int))
   cb.set_ticks(ticks)
  model_counts=summary['tasks'][task]['cluster_model_counts']
  owner_text='\n'.join(f'{m}: {model_counts.get(m,0)} clusters' for m in MODELS)
  ax.text(.99,.98,owner_text,transform=ax.transAxes,ha='right',va='top',fontsize=9,
          bbox={'boxstyle':'round,pad=.35','facecolor':'white','alpha':.88,'edgecolor':'#bbbbbb'})
  n=len(ids);n_noise=len(noise)
  ax.set_title(f'{task}: task-level HDBSCAN — {n_clusters} clusters; noise {n_noise:,}/{n:,} ({n_noise/n:.1%})')
  ax.set_xlabel('UMAP 1 (projection of 30D UMAP)')
  ax.set_ylabel('UMAP 2 (projection of 30D UMAP)')
  ax.grid(alpha=.12)
  fig.tight_layout()
  path=OUT/f'{task}_task_hdbscan_clusters_umap.png'
  fig.savefig(path,bbox_inches='tight');plt.close(fig)
  print(path)

if __name__=='__main__':main()
