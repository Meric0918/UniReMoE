#!/usr/bin/env python3
"""Fit one HDBSCAN model per task and predict future sample clusters/models.

The fit pools every source dataset within PH, PT, or PHT. Cluster-to-model
mapping uses fractional votes: a sample selected by k tied models contributes
1/k vote to each. New rows are embedded with ESMC-300M/TCR-BERT, projected by
the saved PCA(256) and UMAP(30) models, and assigned with HDBSCAN
approximate_predict. Noise receives model='unassigned'.
"""
from __future__ import annotations
import argparse,csv,json,logging,sys
import os
from collections import Counter,defaultdict
from pathlib import Path
import joblib
import numpy as np

ROOT=Path('/home/mjp/Project/PLM/UnifyImmun')
BASE=ROOT/'analysis_results/joint_embedding_pca256_umap30_20261126'
OUT=ROOT/'analysis_results/joint_embedding_task_clusters_pca256_umap30_20261127'
TASKS=('PH','PT','PHT')
MODELS=('stage_final','stage_MOE_consis','stage_MOE_PT')
ENCODER_CACHE={}
CACHE_READERS={}
log=logging.getLogger('task_hdbscan')

def atomic_json(path,obj):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)

def fit(args):
 sys.path.insert(0,str(args.base/'dependencies'))
 import hdbscan
 meta=joblib.load(args.base/'sample_mapping.joblib')
 coords=np.load(args.base/'umap_coordinates.npy',mmap_mode='r')
 if coords.shape!=(len(meta['records']),30):raise ValueError(f'Expected (N,30) UMAP coordinates, got {coords.shape}')
 out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
 model_ids={m:set(int(i) for i in meta['model_indices'][m]) for m in MODELS}
 labels_all=np.full(len(meta['records']),-9999,np.int32)
 strengths_all=np.zeros(len(meta['records']),np.float32)
 noise_all=np.full(len(meta['records']),np.nan,np.float32)
 summaries={}; mappings={}
 for task in TASKS:
  ids=np.asarray([i for i,(source,_) in enumerate(meta['records']) if source.startswith(task+'/')],dtype=np.int64)
  x=np.asarray(coords[ids],dtype=np.float32)
  clusterer=hdbscan.HDBSCAN(min_cluster_size=args.min_cluster_size,min_samples=args.min_samples,
    metric='euclidean',algorithm='boruvka_kdtree',core_dist_n_jobs=args.jobs,
    cluster_selection_method='eom',approx_min_span_tree=True,prediction_data=True)
  local_labels=clusterer.fit_predict(x)
  local_strength=np.asarray(clusterer.probabilities_,dtype=np.float32)
  local_noise=np.asarray(clusterer.outlier_scores_,dtype=np.float32)
  labels_all[ids]=local_labels;strengths_all[ids]=local_strength;noise_all[ids]=local_noise
  cluster_map={}
  for cluster in sorted(set(int(v) for v in local_labels if v>=0)):
   members=ids[local_labels==cluster]
   votes=Counter()
   for sid in members:
    winning=[m for m in MODELS if sid in model_ids[m]]
    if not winning:continue
    vote=1/len(winning)
    for m in winning:votes[m]+=vote
   total=sum(votes.values())
   # MODELS order defines deterministic tie-break order.
   dominant=max(MODELS,key=lambda m:(votes[m],-MODELS.index(m))) if total else 'unassigned'
   cluster_map[str(cluster)]={'model':dominant,'sample_count':len(members),
       'model_votes':{m:round(float(votes[m]),6) for m in MODELS},
       'model_vote_fraction':{m:(round(float(votes[m]/total),6) if total else 0.0) for m in MODELS},
       'model_confidence':(round(float(votes[dominant]/total),6) if total and dominant in votes else 0.0)}
  mappings[task]=cluster_map
  counts=Counter(int(v) for v in local_labels)
  summaries[task]={'samples':len(ids),'clusters':len(cluster_map),'noise_samples':counts.get(-1,0),
      'noise_fraction':counts.get(-1,0)/len(ids),'cluster_model_counts':dict(Counter(v['model'] for v in cluster_map.values())),
      'min_cluster_size':args.min_cluster_size,'min_samples':args.min_samples}
  joblib.dump(clusterer,out/f'{task}_hdbscan.joblib',compress=0)
  log.info('%s: samples=%d clusters=%d noise=%d (%.2f%%)',task,len(ids),len(cluster_map),counts.get(-1,0),100*counts.get(-1,0)/len(ids))
 if np.any(labels_all==-9999):raise ValueError('Not all samples received a task cluster assignment')
 np.savez_compressed(out/'task_cluster_assignments.npz',labels=labels_all,strengths=strengths_all,outlier_scores=noise_all)
 atomic_json(out/'cluster_model_map.json',mappings)
 atomic_json(out/'fit_summary.json',{'input_base':str(args.base),'tasks':summaries,
    'cluster_to_model':'fractional vote over samples selected by model; ties split evenly',
    'noise_model':'unassigned','total_task_local_clusters':sum(v['clusters'] for v in summaries.values())})
 # All unique samples and model-membership rows retain task-level cluster ID.
 with (out/'unique_task_clusters.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['sample_id','task','source','peptide','HLA','TCR','label','cluster','cluster_strength','outlier_score','cluster_model',*[f'{m}_member' for m in MODELS]])
  for sid,(source,label) in enumerate(meta['records']):
   task=source.split('/',1)[0];h,p,t=meta['triples'][sid];c=int(labels_all[sid])
   owner=mappings[task].get(str(c),{}).get('model','unassigned') if c>=0 else 'unassigned'
   w.writerow([sid,task,source,p,h,t,label,c,strengths_all[sid],noise_all[sid],owner,*[int(sid in model_ids[m]) for m in MODELS]])
 for model,ids0 in meta['model_indices'].items():
  ids=np.asarray(ids0,dtype=np.int64)
  with (out/f'{model}_task_clusters.csv').open('w',newline='') as f:
   w=csv.writer(f);w.writerow(['sample_id','task','source','peptide','HLA','TCR','label','original_probability','cluster','cluster_strength','cluster_model'])
   for j,sid in enumerate(ids):
    source,label=meta['records'][sid];task=source.split('/',1)[0];c=int(labels_all[sid]);owner=mappings[task].get(str(c),{}).get('model','unassigned') if c>=0 else 'unassigned';h,p,t=meta['triples'][sid]
    w.writerow([sid,task,source,p,h,t,label,meta['probabilities'][model][j],c,strengths_all[sid],owner])
 atomic_json(out/'inference_artifacts.json',{'base':str(args.base),'pca_model':str(args.base/'pca_model.npz'),
   'umap_model':str(args.base/'umap_model.joblib'),'hdbscan_models':{t:str(out/f'{t}_hdbscan.joblib') for t in TASKS},
   'cluster_model_map':str(out/'cluster_model_map.json'),'raw_dimension':73152,'pca_dimensions':256,'umap_dimensions':30,
   'segment_order':['HLA','peptide','TCR'],'segment_shapes':[[34,960],[15,960],[34,768]]})
 log.info('Fit artifacts and assignments saved to %s',out)

def embed_input_rows(rows,device='cuda'):
 """Encode CSV sequences and return fixed-slot raw features for prediction."""
 os.environ.setdefault('CUDA_HOME','/home/mjp/miniconda3/envs/unifyimmun/cuda')
 import torch
 sys.path.insert(0,str(ROOT/'source'))
 from plm_unified.encoders import ESMCResidueEncoder,TCRBertResidueEncoder
 from plm_unified.cache import EmbeddingCache
 use_cuda=device.startswith('cuda') and torch.cuda.is_available()
 device_obj=torch.device(device if use_cuda else 'cpu')
 esmc=None;tcr_encoder=None
 try:
  sequence_vectors={};encoding_errors={}
  def encode_unique(entity,encoder_class,checkpoint,sequences,max_length):
   unique=sorted(set(s for s in sequences if s))
   cache=CACHE_READERS.get(entity)
   if cache is None:
    cache=EmbeddingCache('/home/mjp/Project/PLM/UnifyImmun/embedding_cache/plm_stage_MOE/'+entity)
    CACHE_READERS[entity]=cache
   missing=[];locators=[];cached_sequences=[]
   for seq in unique:
    try: loc=cache.resolve(seq);locators.append(loc);cached_sequences.append(seq)
    except KeyError: missing.append(seq)
   if locators:
    hidden,_=cache.get_many(locators)
    for i,(seq,loc) in enumerate(zip(cached_sequences,locators)):
     sequence_vectors[(entity,seq)]=hidden[i,:loc.length].copy()
   if missing:
    encoder=ENCODER_CACHE.get(entity)
    if encoder is None:
     encoder=encoder_class(checkpoint,max_length=max_length,device=device_obj,dtype='float16')
     ENCODER_CACHE[entity]=encoder
    encoder.max_length=max_length
    for start in range(0,len(missing),16):
     batch=missing[start:start+16]
     try:
      encoded=encoder.encode(batch)
      hidden=encoded.hidden.detach().cpu().numpy()
      lengths=encoded.lengths.detach().cpu().numpy()
      for i,seq in enumerate(batch):sequence_vectors[(entity,seq)]=hidden[i,:int(lengths[i])].astype(np.float16,copy=True)
     except ValueError:
      # Isolate a malformed/unsupported sequence instead of discarding the batch.
      for seq in batch:
       try:
        encoded=encoder.encode([seq])
        sequence_vectors[(entity,seq)]=encoded.hidden[0,:int(encoded.lengths[0])].detach().cpu().numpy().astype(np.float16,copy=True)
       except Exception as error:
        encoding_errors[(entity,seq)]=f'{type(error).__name__}: {error}'
        log.warning('Could not encode %s sequence %r: %s',entity,seq,encoding_errors[(entity,seq)])
   log.info('%s: %d sequences reused from cache, %d encoded',entity,len(cached_sequences),len(missing))
  hla_sequences=[r['HLA'] for r in rows if r['task'] in ('PH','PHT')]
  peptide_sequences=[r['peptide'] for r in rows]
  tcr_sequences=[r['TCR'] for r in rows if r['task'] in ('PT','PHT')]
  if any(hla_sequences):encode_unique('hla',ESMCResidueEncoder,'/home/mjp/model/ESMC-300M',hla_sequences,34)
  encode_unique('peptide',ESMCResidueEncoder,'/home/mjp/model/ESMC-300M',peptide_sequences,15)
  if any(tcr_sequences):encode_unique('tcr',TCRBertResidueEncoder,'/home/mjp/model/TCR-Bert',tcr_sequences,34)
  features=np.zeros((len(rows),73152),dtype=np.float32)
  valid=np.ones(len(rows),dtype=bool);row_errors=['']*len(rows)
  for i,r in enumerate(rows):
   task=r['task'];offset=0
   for entity,field,length,dim,active in (
     ('hla','HLA',34,960,task in ('PH','PHT')),
     ('peptide','peptide',15,960,True),
     ('tcr','TCR',34,768,task in ('PT','PHT'))):
    seq=r[field] if active else ''
    if seq:
     error=encoding_errors.get((entity,seq))
     if error:
      valid[i]=False;row_errors[i]=f'{entity}: {error}';offset+=length*dim;continue
     block=sequence_vectors[(entity,seq)]
     if len(block)>length:raise ValueError(f'{entity} length {len(block)} exceeds max {length}; row {i+1}')
     features[i,offset:offset+len(block)*dim]=block.reshape(-1)
    offset+=length*dim
  return features,valid,row_errors
 finally:
  # The frozen PLMs stay loaded between batches; sequence tensors remain batch-local.
  pass

def predict(args):
 sys.path.insert(0,str(args.base/'dependencies'))
 import hdbscan
 import umap  # noqa: load UMAP serialized class modules
 from hdbscan.prediction import approximate_predict
 out=args.output
 pca=np.load(args.base/'pca_model.npz')
 reducer=joblib.load(args.base/'umap_model.joblib')
 # UMAP's default transform uses n_epochs // 3 updates per new point.
 # Keep batch inference practical while preserving the fitted 30D training layout.
 reducer.n_epochs=args.umap_transform_epochs*3
 log.info('UMAP transform epochs per sample: %d',args.umap_transform_epochs)
 maps=json.loads((args.output_dir/'cluster_model_map.json').read_text())
 out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['sample_id','task','source','split_type','peptide','HLA','TCR','label','PH','PT','PHT','cluster','cluster_strength','assigned_model','encoding_status','encoding_error','UMAP_1','UMAP_2'])
  with args.input_csv.open(newline='',encoding='utf-8-sig') as source:
   reader=csv.DictReader(source)
   if not reader.fieldnames:raise ValueError(f'{args.input_csv}: missing CSV header')
   header={name.strip().lower():name for name in reader.fieldnames if name}
   def get(row,*names):
    for name in names:
     original=header.get(name.lower())
     if original is not None and row.get(original) is not None:return row[original].strip()
    return ''
   row_count=0; batch=[]
   def process_batch(records):
    if not records:return
    raw,valid,row_errors=embed_input_rows(records,args.device)
    coords=np.full((len(records),30),np.nan,dtype=np.float32)
    clusters=np.full(len(records),-1,dtype=np.int32);strengths=np.zeros(len(records),dtype=np.float32);owners=np.full(len(records),'unassigned',dtype=object)
    valid_positions=np.flatnonzero(valid)
    if len(valid_positions):
     projected=(raw[valid_positions]-pca['mean'])@pca['components'].T
     coords[valid_positions]=reducer.transform(projected.astype(np.float32))
    for task in sorted({records[i]['task'] for i in valid_positions}):
     positions=np.asarray([i for i in valid_positions if records[i]['task']==task],dtype=np.int64)
     clusterer=joblib.load(args.output_dir/f'{task}_hdbscan.joblib')
     cluster,confidence=approximate_predict(clusterer,coords[positions].astype(np.float64))
     for pos,c,strength in zip(positions,cluster,confidence):
      rec=records[int(pos)];c=int(c)
      owner=maps[task].get(str(c),{}).get('model','unassigned') if c>=0 else 'unassigned'
      clusters[pos]=c;strengths[pos]=float(strength);owners[pos]=owner
    for i,rec in enumerate(records):
     w.writerow([rec['sample_id'],rec['task'],rec['source'],rec['split_type'],rec['peptide'],rec['HLA'],rec['TCR'],rec['label'],rec['PH'],rec['PT'],rec['PHT'],int(clusters[i]),float(strengths[i]),owners[i],'ok' if valid[i] else 'encoding_failed',row_errors[i],*coords[i,:2]])
    if not valid.all():log.warning('Batch has %d unencodable samples',int((~valid).sum()))
    log.info('Predicted %s rows so far',row_count+len(records))
   for line,row in enumerate(reader,start=2):
    task=(get(row,'task') or args.task or '').strip().upper()
    if task not in TASKS:raise ValueError(f'{args.input_csv}:{line}: provide --task PH/PT/PHT or a task column')
    label=get(row,'label')
    ph=get(row,'PH');pt=get(row,'PT');pht=get(row,'PHT')
    if not label:
     label=ph if task=='PH' else pt if task=='PT' else pht
    batch.append({'sample_id':get(row,'sample_id','id') or str(line-1),'task':task,
      'source':get(row,'source','source_file'),'split_type':get(row,'split_type'),
      'peptide':get(row,'peptide').upper(),'HLA':get(row,'HLA').upper(),
      'TCR':get(row,'TCR','tcr').upper(),'label':label,'PH':ph,'PT':pt,'PHT':pht})
    if len(batch)>=args.batch_size:
     process_batch(batch);row_count+=len(batch);batch=[]
   if batch:process_batch(batch);row_count+=len(batch)
 log.info('Predicted %d rows -> %s',row_count,out)

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 sub=parser.add_subparsers(dest='command',required=True)
 pfit=sub.add_parser('fit');pfit.add_argument('--base',type=Path,default=BASE);pfit.add_argument('--output-dir',type=Path,default=OUT);pfit.add_argument('--min-cluster-size',type=int,default=200);pfit.add_argument('--min-samples',type=int,default=15);pfit.add_argument('--jobs',type=int,default=12)
 pp=sub.add_parser('predict');pp.add_argument('--base',type=Path,default=BASE);pp.add_argument('--output-dir',type=Path,default=OUT);pp.add_argument('--input-csv',type=Path,required=True);pp.add_argument('--output-csv',type=Path,required=True);pp.add_argument('--task',choices=TASKS);pp.add_argument('--batch-size',type=int,default=1024);pp.add_argument('--umap-transform-epochs',type=int,default=20);pp.add_argument('--device',default='cuda')
 args=parser.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
 if args.command=='fit':fit(args)
 else:args.output=args.output_csv;predict(args)

if __name__=='__main__':main()
