#!/usr/bin/env python3
"""Plot all source datasets for each task together, colored by model membership."""
from pathlib import Path
import joblib
import numpy as np

BASE=Path('/home/mjp/Project/PLM/UnifyImmun/analysis_results/joint_embedding_pca256_umap30_20261126')
OUT=Path('/home/mjp/Project/PLM/UnifyImmun/analysis_results/joint_embedding_clusters_by_dataset_pca256_umap30_20261126')
MODELS=('stage_final','stage_MOE_consis','stage_MOE_PT')
TASKS=('PH','PT','PHT')
COLORS={'stage_final':'#2878B5','stage_MOE_consis':'#E68613','stage_MOE_PT':'#31A354'}
MARKERS=('o','s','^','D','v','P','X','<','>','*')

def main():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.lines import Line2D
 plt.rcParams.update({'font.size':10,'figure.dpi':180})
 meta=joblib.load(BASE/'sample_mapping.joblib')
 coords=np.load(BASE/'umap_coordinates.npy',mmap_mode='r')
 sources=sorted({source for source,label in meta['records']})
 marker_by_source={source:MARKERS[i%len(MARKERS)] for i,source in enumerate(sources)}
 for task in TASKS:
  fig,ax=plt.subplots(figsize=(10,8))
  counts={}
  for model in MODELS:
   model_ids=np.asarray(meta['model_indices'][model],dtype=np.int64)
   task_ids=np.asarray([i for i in model_ids if meta['records'][i][0].startswith(task+'/')],dtype=np.int64)
   counts[model]=len(task_ids)
   for source in sources:
    if not source.startswith(task+'/'):continue
    ids=np.asarray([i for i in task_ids if meta['records'][i][0]==source],dtype=np.int64)
    if not len(ids):continue
    split=source.split('/',1)[1]
    ax.scatter(coords[ids,0],coords[ids,1],s=4,c=COLORS[model],marker=marker_by_source[source],
               alpha=.45,linewidths=0,rasterized=True)
  model_handles=[Line2D([0],[0],marker='o',linestyle='None',markersize=8,
                 markerfacecolor=COLORS[m],markeredgecolor='none',label=f'{m} (n={counts[m]:,})') for m in MODELS]
  source_handles=[Line2D([0],[0],marker=marker_by_source[s],linestyle='None',markersize=7,
                 markerfacecolor='#555555',markeredgecolor='none',label=s.split('/',1)[1])
                  for s in sources if s.startswith(task+'/')]
  first=ax.legend(handles=model_handles,title='Model',loc='upper left',frameon=True)
  ax.add_artist(first)
  ax.legend(handles=source_handles,title='Test set',loc='upper right',frameon=True)
  ax.set_title(f'{task}: all test sets on shared UMAP coordinates, colored by model',pad=14)
  ax.set_xlabel('UMAP 1 (projection of 30D UMAP)')
  ax.set_ylabel('UMAP 2 (projection of 30D UMAP)')
  ax.grid(alpha=.13)
  fig.tight_layout()
  target=OUT/f'{task}_models_umap.png'
  fig.savefig(target,bbox_inches='tight')
  plt.close(fig)
  print(f'{target} models={counts}')

if __name__=='__main__':main()
