"""Binary routing, frozen preprocessing and checkpoint lifecycle contracts."""
from pathlib import Path
from dataclasses import asdict
from copy import deepcopy
import sys
import tempfile
from unittest.mock import patch
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tests/stage_final'))
from test_stage_final import fixture, inputs
from source.plm_unified.stage_final_manual import (StageFinalManualConfig, StageFinalManualSettings,
    StageFinalManualBindingModel, StageFinalManualOutput, DEFAULT_SELECTOR)
from source.plm_unified.stage_final_manual_selector import FrozenSelector
from source.plm_unified.stage_final_model import StageFinalBindingModel
from source.plm_unified.stage_MOE_consis_loss import compute_stage_MOE_consis_loss
from source.plm_unified.stage_final_trainer import build_stage_final_optimizer, StageFinalTrainer
from source.plm_unified.stage_final_sequential_trainer import StageFinalSequentialTrainer
from source.plm_unified.stage_final_data import audit_stage_final_data, open_caches
from source.plm_unified.stage_final_evaluation import evaluate_task
from source.plm_unified.stage_final_checkpoint import load_checkpoint

torch.set_num_threads(1)


def config(root):
    base, _ = fixture(root)
    base.paths.output_root = root / 'stage_final_manual_output'
    return StageFinalManualConfig(base.paths, base.model,
        StageFinalManualSettings(**asdict(base.stage_final)), base.swanlab)


def test_selector_preprocessing_and_freeze():
    selector = FrozenSelector(DEFAULT_SELECTOR)
    torch.manual_seed(4)
    x=[]
    for dim in (960,960,768):
        h=torch.randn(3,4,dim); m=torch.tensor([[1,1,0,0]]*3,dtype=torch.bool)
        h[:,2:]=float('nan');x.extend((h,m))
    expected=np.concatenate([x[i][:,:2].numpy().mean(1,dtype=np.float32) for i in (2,0,4)],-1).astype(np.float16).astype(np.float32)
    expected=(expected-selector.mean.numpy())/selector.scale.numpy()
    torch.testing.assert_close(selector.features(*x),torch.from_numpy(expected),rtol=0,atol=0)
    selector.train(); assert not selector.training and not selector.network.training
    assert all(not p.requires_grad for p in selector.parameters())
    c=torch.load(DEFAULT_SELECTOR,map_location='cpu',weights_only=False)
    from source.train_model_selection_mlp import ResidualMLP
    reference=ResidualMLP(input_dim=2688).eval(); reference.load_state_dict(c['model_state_dict'])
    assert torch.equal(selector(*x), reference(torch.from_numpy(expected)).argmax(-1)+1)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        assert torch.equal(selector(*x), reference(torch.from_numpy(expected)).argmax(-1)+1)
    x[1][:]=False
    with pytest.raises(ValueError,match='complete'): selector(*x)


def test_mixed_routes_pair_bypass_and_baseline(tmp_path):
    c=config(tmp_path); m=StageFinalManualBindingModel(c); x=inputs(c)
    classes=torch.tensor([1,2,3])
    with patch.object(m.selector,'forward',return_value=classes) as predict:
        m.train(); out=m.forward_all(*x)
        assert torch.equal(out.sample_fusion_gate,torch.tensor([1.,0.,1.]))
        assert torch.equal(out.sample_constraint_gate,torch.tensor([0.,1.,1.]))
        assert (out.fusion_beta[1]==0).all()
        m('ph',*x[:4]);m('pt',*x[:2],*x[4:]);assert predict.call_count==1
        assert not m.selector.training
        m.eval();out=m.forward_all(*x);assert predict.call_count==1
        base=StageFinalBindingModel(c).eval()
        base.load_state_dict({k:v for k,v in m.state_dict().items() if not k.startswith('selector.')})
        torch.testing.assert_close(out.logits['pht'],base.forward_all(*x).logits['pht'])
        c.stage_final.eval_use_selector=True
        m.forward_all(*x);assert predict.call_count==2
        c.stage_final.eval_use_selector=False;c.stage_final.pt_fusion_enabled=False
        disabled=m.forward_all(*x)
        base.pt_fusion_enabled=False
        torch.testing.assert_close(disabled.logits['pht'],base.forward_all(*x).logits['pht'])
        c.stage_final.pt_fusion_enabled=True
        m.eval();c.stage_final.eval_use_selector=True
        out=m.forward_all(*x)
        out.logits['pht'][1].backward()
        assert all(p.grad is None or not p.grad.any() for p in m.fusion.parameters())
    opt=build_stage_final_optimizer(m,c.stage_final)
    ids={id(p) for g in opt.param_groups for p in g['params']}
    assert not any(id(p) in ids for p in m.selector.parameters())


def test_consistency_mask_gradients_and_normalization(tmp_path):
    s=config(tmp_path).stage_final
    logits={k:torch.tensor([0.,0.,0.],requires_grad=True) for k in ('ph','pt')}
    logits['pht']=torch.tensor([2.,2.,2.],requires_grad=True)
    masks={k:torch.ones(3,dtype=torch.bool) for k in logits}
    labels={k:torch.zeros(3) for k in logits}
    out=StageFinalManualOutput(logits,{'pht':torch.full((3,4),.25)})
    def loss(mask,epoch=1):
        return compute_stage_MOE_consis_loss(out,labels,masks,task='pht',settings=s,epoch=epoch,consistency_mask=mask)
    result=loss(torch.tensor([False,True,True]));base=loss(None)
    torch.testing.assert_close(result.supervised,base.supervised)
    torch.testing.assert_close(result.components['hierarchy'],base.components['hierarchy'])
    assert result.counts['hierarchy_negative']==2 and result.counts['aux_ph_bce']==3
    (result.components['hierarchy']+result.components['pt_implication']).backward(retain_graph=True)
    assert logits['pht'].grad[0]==0 and (logits['pht'].grad[1:]>0).all()
    assert logits['ph'].grad is None or not logits['ph'].grad.any()
    result.supervised.backward();assert logits['ph'].grad[0]!=0
    off=loss(torch.zeros(3,dtype=torch.bool))
    assert off.components['hierarchy']==0 and off.components['pt_implication']==0
    labels['ph'][0]=float('nan');masks['ph'][0]=False
    assert torch.isfinite(loss(torch.ones(3,dtype=torch.bool)).total)
    s.consistency_warmup_epochs=3
    assert loss(None,1).weights['hierarchy']==0


@pytest.mark.parametrize('trainer_cls',[StageFinalTrainer,StageFinalSequentialTrainer])
def test_lifecycle_embedded_selector(tmp_path,trainer_cls):
    c=config(tmp_path); c.stage_final.max_steps_per_epoch=1
    datasets,report=audit_stage_final_data(c); caches=open_caches(c)
    try:
        # Small fixture embeddings test trainer integration; real dimensions are checked separately above.
        with patch.object(FrozenSelector,'forward',side_effect=lambda p,*args:torch.arange(p.shape[0])%3+1):
            torch.manual_seed(9)
            full=trainer_cls(StageFinalManualBindingModel(c),c,datasets,caches,report['dataset_fingerprint'],tmp_path/'full')
            full.fit()
            torch.manual_seed(9)
            part=trainer_cls(StageFinalManualBindingModel(c),c,datasets,caches,report['dataset_fingerprint'],tmp_path/'part')
            part.fit(stop_after_epoch=1)
            saved=load_checkpoint(part.run_dir/'last.pt',config=c)
            c._manual_checkpoint=saved
            with patch('source.plm_unified.stage_final_manual_selector.torch.load',side_effect=AssertionError('external reload')):
                restored=StageFinalManualBindingModel(c)
            resumed=trainer_cls(restored,c,datasets,caches,report['dataset_fingerprint'],part.run_dir)
            resumed.fit(resume=part.run_dir/'last.pt')
            for k,v in full.model.state_dict().items():
                torch.testing.assert_close(v,resumed.model.state_dict()[k],rtol=0,atol=0)
            assert full.history[0]['training']['selector_classes']=={'1':2,'2':1,'3':1}
            assert 'selector_classes' not in full.history[0]['validation']['tasks']['pht']
            assert 'selector.mean' in saved['model'] and 'selector.source_sha256' in saved['model']
    finally:
        for cache in caches.values(): cache.close()
