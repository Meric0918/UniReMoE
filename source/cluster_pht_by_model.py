#!/usr/bin/env python3
"""Pool all PHT datasets, fit one HDBSCAN, and color samples by model membership."""
from __future__ import annotations
import argparse,csv,json,logging,sys
from collections import Counter
from pathlib import Path
import joblib,numpy as np

ROOT=Path('/home/mjp/Project/PLM/UnifyImmun')
BASE=ROOT/'analysis_results/joint_embedding_pca256_umap30_20261126'
OUT=ROOT/'analysis_results/joint_embedding_pht_clusters_pca256_umap30_20261201'
MODELS=('stage_final','stage_MOE_consis','stage_MOE_PT')
COLORS={'stage_final':'#2878B5','stage_MOE_consis':'#E68613','stage_MOE_PT':'#31A354'}
log=logging.getLogger('pht_hdbscan')

def atomic_json(path,obj):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--base',type=Path,default=BASE)
 parser.add_argument('--output-dir',type=Path,default=OUT)
 parser.add_argument('--min-cluster-size',type=int,default=200)
 parser.add_argument('--min-samples',type=int,default=15)
 parser.add_argument('--jobs',type=int,default=12)
 args=parser.parse_args()
 logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
 sys.path.insert(0,str(args.base/'dependencies'))
 import hdbscan
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.lines import Line2D
 meta=joblib.load(args.base/'sample_mapping.joblib')
 coords=np.load(args.base/'umap_coordinates.npy',mmap_mode='r')
 if coords.shape!=(len(meta['records']),30):raise ValueError(f'Expected (N,30) coordinates, got {coords.shape}')
 ids=np.asarray([i for i,(source,_) in enumerate(meta['records']) if source.startswith('PHT/')],dtype=np.int64)
 x=np.asarray(coords[ids],dtype=np.float32)
 model_ids={m:set(int(i) for i in meta['model_indices'][m]) for m in MODELS}
 memberships=np.asarray([[int(int(i) in model_ids[m]) for m in MODELS] for i in ids],dtype=np.uint8)
 if not memberships.any(axis=1).all():raise ValueError('Every PHT sample must belong to at least one winning model')
 clusterer=hdbscan.HDBSCAN(min_cluster_size=args.min_cluster_size,min_samples=args.min_samples,
   metric='euclidean',algorithm='boruvka_kdtree',core_dist_n_jobs=args.jobs,
   cluster_selection_method='eom',approx_min_span_tree=True,prediction_data=True)
 labels=clusterer.fit_predict(x)
 strengths=np.asarray(clusterer.probabilities_,dtype=np.float32)
 outliers=np.asarray(clusterer.outlier_scores_,dtype=np.float32)
 cluster_map={}
 for cluster in sorted(set(int(v) for v in labels if v>=0)):
  local=np.flatnonzero(labels==cluster)
  votes=Counter()
  for row in local:
   winners=np.flatnonzero(memberships[row])
   for j in winners:votes[MODELS[int(j)]]+=1/len(winners)
  total=sum(votes.values())
  dominant=max(MODELS,key=lambda m:(votes[m],-MODELS.index(m)))
  cluster_map[str(cluster)]={'model':dominant,'sample_count':len(local),
    'model_votes':{m:round(float(votes[m]),6) for m in MODELS},
    'model_vote_fraction':{m:(round(float(votes[m]/total),6) if total else 0) for m in MODELS},
    'model_confidence':round(float(votes[dominant]/total),6) if total else 0}
 counts=Counter(int(v) for v in labels)
 args.output_dir.mkdir(parents=True,exist_ok=True)
 joblib.dump(clusterer,args.output_dir/'PHT_hdbscan.joblib',compress=0)
 np.savez_compressed(args.output_dir/'pht_cluster_assignments.npz',sample_ids=ids,labels=labels,
                     strengths=strengths,outlier_scores=outliers,memberships=memberships)
 atomic_json(args.output_dir/'cluster_model_map.json',{'PHT':cluster_map})
 summary={'task':'PHT','samples':len(ids),'clusters':len(cluster_map),'noise_samples':counts.get(-1,0),
  'noise_fraction':counts.get(-1,0)/len(ids),'min_cluster_size':args.min_cluster_size,'min_samples':args.min_samples,
  'cluster_to_model':'fractional vote among winning-model memberships; tie votes split evenly',
  'model_membership_counts':{m:int(memberships[:,j].sum()) for j,m in enumerate(MODELS)},
  'samples_with_multiple_winning_models':int((memberships.sum(1)>1).sum()),
  'input_base':str(args.base),'umap_dimensions':30}
 atomic_json(args.output_dir/'fit_summary.json',summary)
 with (args.output_dir/'pht_unique_clusters.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['sample_id','source','peptide','HLA','TCR','label','cluster','cluster_strength','outlier_score','stage_final_member','stage_MOE_consis_member','stage_MOE_PT_member'])
  for j,sid in enumerate(ids):
   source,label=meta['records'][sid];h,p,t=meta['triples'][sid]
   w.writerow([int(sid),source,p,h,t,label,int(labels[j]),strengths[j],outliers[j],*memberships[j].tolist()])
 for model,all_ids in meta['model_indices'].items():
  prob=meta['probabilities'][model]
  with (args.output_dir/f'{model}_PHT_clusters.csv').open('w',newline='') as f:
   w=csv.writer(f);w.writerow(['sample_id','source','peptide','HLA','TCR','label','probability','cluster','cluster_strength','cluster_model'])
   for j,sid in enumerate(all_ids):
    source,label=meta['records'][sid]
    if not source.startswith('PHT/'):continue
    local=int(np.searchsorted(ids,sid));owner=cluster_map.get(str(int(labels[local])),{}).get('model','unassigned') if labels[local]>=0 else 'unassigned'
    h,p,t=meta['triples'][sid]
    w.writerow([int(sid),source,p,h,t,label,prob[j],int(labels[local]),strengths[local],owner])
 # Model colors represent the existing sample-level winning-model membership; ties appear in each tied model's color.
 fig,ax=plt.subplots(figsize=(11,8));marker_names={'cluster':'o','noise':'^'}
 for j,model in enumerate(MODELS):
  member_rows=np.flatnonzero(memberships[:,j].astype(bool))
  for noise_flag,marker in ((False,marker_names['cluster']),(True,marker_names['noise'])):
   choose=labels[member_rows]==-1 if noise_flag else labels[member_rows]>=0
   rows=member_rows[choose]
   if len(rows):ax.scatter(x[rows,0],x[rows,1],s=7 if noise_flag else 5,c=COLORS[model],marker=marker,
     alpha=.55,linewidths=0,rasterized=True)
 model_handles=[Line2D([0],[0],marker='o',linestyle='None',markersize=8,markerfacecolor=COLORS[m],markeredgecolor='none',
   label=f'{m} (memberships={int(memberships[:,j].sum()):,})') for j,m in enumerate(MODELS)]
 first=ax.legend(handles=model_handles,title='Winning model membership',loc='upper left',frameon=True)
 ax.add_artist(first)
 status=[Line2D([0],[0],marker='o',linestyle='None',markersize=7,markerfacecolor='#666',markeredgecolor='none',label='HDBSCAN cluster'),
         Line2D([0],[0],marker='^',linestyle='None',markersize=7,markerfacecolor='#666',markeredgecolor='none',label='Noise (-1)')]
 ax.legend(handles=status,title='HDBSCAN status',loc='upper right',frameon=True)
 ax.set_title(f'PHT pooled test data: {len(cluster_map)} clusters; noise {counts.get(-1,0):,}/{len(ids):,} ({counts.get(-1,0)/len(ids):.1%})')
 ax.set_xlabel('UMAP 1 (projection of 30D UMAP)');ax.set_ylabel('UMAP 2 (projection of 30D UMAP)');ax.grid(alpha=.12)
 fig.tight_layout();fig.savefig(args.output_dir/'PHT_hdbscan_colored_by_model.png',bbox_inches='tight');plt.close(fig)
 log.info('PHT only: N=%d clusters=%d noise=%d tied_membership_samples=%d',len(ids),len(cluster_map),counts.get(-1,0),summary['samples_with_multiple_winning_models'])
 log.info('Outputs: %s',args.output_dir)

if __name__=='__main__':main()
