"""Task-head ownership, neutral residuals and checkpoint lifecycle."""
import json
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tests/stage_MOE_consis'))
from test_stage_MOE_consis import fixture, inputs

from source.plm_unified.stage_final_checkpoint import load_checkpoint
from source.plm_unified.stage_final_cli import main
from source.plm_unified.stage_final_data import audit_stage_final_data, open_caches
from source.plm_unified.stage_final_gated_config import StageFinalGatedConfig, StageFinalGatedSettings
from source.plm_unified.stage_final_gated_loss import compute_stage_final_gated_loss
from source.plm_unified.stage_final_gated_model import StageFinalGatedBindingModel
from source.plm_unified.stage_final_gated_task import (
    StageFinalGatedTaskConfig, StageFinalGatedTaskBindingModel, load_stage_final_gated_task_config,
)
from source.plm_unified.stage_final_model import TASKS
from source.plm_unified.stage_MOE_model import StageMOEOutput
from source.plm_unified.stage_final_sequential_trainer import StageFinalSequentialTrainer
from source.plm_unified.stage_final_trainer import StageFinalTrainer, build_stage_final_optimizer
from source.plm_unified.trainer import set_global_seed


def fixed(ph=1., pt=1., pht=1.):
    return dict(mode='fixed', ph=ph, pt=pt, pht=pht)


@pytest.fixture
def experiment(tmp_path):
    config, path = fixture(tmp_path)
    raw = config.to_dict()
    stage = StageFinalGatedTaskConfig.stage_name
    raw[stage] = raw.pop('stage_MOE_consis')
    raw['paths']['output_root'] = str(tmp_path / stage)
    path.write_text(yaml.safe_dump(raw))
    return load_stage_final_gated_task_config(path), path


def targets():
    codes = ('000', '010', '100', '111')
    labels = {t: torch.tensor([float(c[i]) for c in codes]) for i, t in enumerate(TASKS)}
    return labels, {t: torch.ones(4, dtype=torch.bool) for t in TASKS}


def test_unit_weights_and_branch_ownership(experiment):
    config, _ = experiment
    settings = config.stage_final
    settings.feature_task_gates = settings.supervision_task_gates = fixed()
    model = StageFinalGatedTaskBindingModel(config).eval()
    base_args = config.to_dict()[config.stage_name]
    for key in config.extra_model_settings:
        del base_args[key]
    base = StageFinalGatedSettings(**base_args, sample_constraint_enabled=False, sample_fusion_enabled=False)
    ref = StageFinalGatedBindingModel(StageFinalGatedConfig(config.paths, config.model, base)).eval()
    shared = {k: v for k, v in model.state_dict().items() if k in ref.state_dict()}
    missing, unexpected = ref.load_state_dict(shared, strict=False)
    assert not unexpected and all(k.startswith(('sample_fusion.', 'sample_constraint.')) for k in missing)
    x = inputs(config, 4)
    old, new = ref.forward_all(*x), model.forward_all(*x)
    torch.testing.assert_close(new.logits, old.logits, rtol=0, atol=0)
    torch.testing.assert_close(new.fusion_beta, old.residue_beta, rtol=0, atol=0)
    labels, masks = targets()
    for t in TASKS:
        expected = compute_stage_final_gated_loss(old, labels, masks, task=t, settings=base, epoch=2)
        actual = model.compute_loss(new, labels, masks, task=t, settings=settings, epoch=2)
        for k, v in actual.components.items():
            torch.testing.assert_close(v, expected.components[k])

    captured_pt = []
    def capture(module, args, output):
        captured_pt.append(args[1].detach().clone())
    with model.fusion.register_forward_hook(capture):
        model.forward_all(*x)
        model.moe['pt'].residual_gate.fixed_weight.zero_()
        changed = model.forward_all(*x)
    assert not torch.equal(captured_pt[0], captured_pt[1])
    assert not torch.equal(changed.logits['pt'], new.logits['pt'])
    torch.testing.assert_close(changed.logits['ph'], new.logits['ph'], rtol=0, atol=0)
    torch.testing.assert_close(model('pt', *x[:2], *x[4:]).logits['pt'], changed.logits['pt'])
    torch.testing.assert_close(model.forward_triplet(*x).logits['pht'], changed.logits['pht'])


def test_target_head_weights_and_missing_labels(experiment):
    config, _ = experiment
    s = config.stage_final
    s.supervision_task_gates = fixed(0.5, 2., 3.)
    model = StageFinalGatedTaskBindingModel(config)
    logits = {t: torch.logit(torch.full((4,), p)).requires_grad_()
              for t, p in zip(TASKS, (.2, .3, .8))}
    output = StageMOEOutput(logits, {t: torch.full((4, 4), .25) for t in TASKS})
    labels, masks = targets()
    def loss(t, epoch=1):
        return model.compute_loss(output, labels, masks, task=t, settings=s, epoch=epoch)

    bce = {t: F.binary_cross_entropy_with_logits(logits[t], labels[t]) for t in TASKS}
    result = loss('pht')
    torch.testing.assert_close(result.supervised, 3*bce['pht'] + .05*bce['ph'] + .2*bce['pt'])
    torch.testing.assert_close(loss('pt').supervised, 2*bce['pt'])
    for key, weight, excess, head in [('hierarchy_positive', .5, .55, 'ph'), ('hierarchy_negative', 3, .55, 'pht'),
                                      ('pt_positive', 2, .45, 'pt'), ('pt_negative', 3, .45, 'pht')]:
        term = result.components[key]
        assert term.item() == pytest.approx(weight * excess**2)
        grads = torch.autograd.grad(term, list(logits.values()), allow_unused=True, retain_graph=True)
        assert [t for t, g in zip(TASKS, grads) if g is not None and g.abs().sum()] == [head]
    s.consistency_warmup_epochs = 2
    warmup = loss('pht')
    torch.testing.assert_close(warmup.total, warmup.supervised)
    labels['pt'].fill_(float('nan'))
    masks['pt'].fill_(False)
    partial = loss('pht', epoch=4)
    torch.testing.assert_close(partial.total, 3*bce['pht'] + .05*bce['ph'])
    assert partial.counts['aux_pt_bce'] == 0


@pytest.mark.parametrize('feature,supervision', [('learned', 'fixed'), ('fixed', 'learned'), ('learned', 'learned')])
def test_gate_optimizer_and_report(experiment, feature, supervision):
    config, _ = experiment
    s = config.stage_final
    s.feature_task_gates = fixed(0, 2, 1) if feature == 'fixed' else {'mode': 'learned'}
    s.supervision_task_gates = fixed(2, 1, 0) if supervision == 'fixed' else {'mode': 'learned'}
    model = StageFinalGatedTaskBindingModel(config)
    opt = build_stage_final_optimizer(model, s)
    before = model.task_gate_report()
    output = model.forward_all(*inputs(config, 4))
    model.compute_loss(output, *targets(), task='pht', settings=s, epoch=2).total.backward()
    router_ids = {id(p) for group in opt.param_groups if group['lr'] == s.router_learning_rate for p in group['params']}
    gate_params = [p for n, p in model.named_parameters() if 'residual_gate' in n or n == 'supervision_gate_logits']
    assert gate_params and all(id(p) in router_ids and torch.isfinite(p.grad).all() for p in gate_params)
    if feature == supervision == 'learned':
        assert all(p.grad.abs().sum() > 0 for p in gate_params)
    # A fixed zero supervision weight can disable the direct PHT objective, but PH/PT still get gradients.
    opt.step()
    after = model.task_gate_report()
    for group, mode in [('feature', feature), ('supervision', supervision)]:
        if mode == 'fixed':
            assert after[group] == before[group]
        else:
            assert list(before[group].values()) == pytest.approx([1.]*3)
            assert after[group] != before[group]
    if supervision == 'learned':
        assert min(after['supervision'].values()) >= .05 and sum(after['supervision'].values()) == pytest.approx(3.)


@pytest.mark.parametrize('trainer_cls', [StageFinalTrainer, StageFinalSequentialTrainer])
def test_resume_and_reports(experiment, tmp_path, trainer_cls):
    config, path = experiment
    sequential = trainer_cls is StageFinalSequentialTrainer
    # Cover fixed buffers alongside learned parameters in a checkpoint.
    if sequential:
        config.stage_final.feature_task_gates = fixed(1., .75, 1.25)
        path.write_text(yaml.safe_dump(config.to_dict()))
    def cli(action, *args):
        return main(action, ['--config', str(path), *map(str, args)], stage=config.stage_name,
                    config_loader=load_stage_final_gated_task_config, model_type=StageFinalGatedTaskBindingModel)
    action = 'train-sequential' if sequential else 'train'
    full, partial = tmp_path / 'full', tmp_path / 'partial'
    cli(action, '--output-dir', full)
    data, audit = audit_stage_final_data(config)
    caches = open_caches(config)
    try:
        set_global_seed(config.stage_final.seed)
        trainer = trainer_cls(StageFinalGatedTaskBindingModel(config), config, data, caches,
                              audit['dataset_fingerprint'], partial)
        trainer.fit(stop_after_epoch=1)
    finally:
        for cache in caches.values():
            cache.close()
    cli(action, '--resume', partial / 'last.pt')
    expected, actual = (load_checkpoint(d / 'last.pt', config=config) for d in (full, partial))
    torch.testing.assert_close(actual['model'], expected['model'], rtol=0, atol=0)
    train = actual['history'][-1]['training']
    assert train['loss_details'] == expected['history'][-1]['training']['loss_details']
    # history.json represents undefined classification metrics as null.
    validations = [json.loads((d / 'history.json').read_text())[-1]['validation'] for d in (full, partial)]
    assert validations[0] == validations[1]
    x = inputs(config)
    predictions = []
    for checkpoint in (actual, expected):
        restored = StageFinalGatedTaskBindingModel(config).eval()
        restored.load_state_dict(checkpoint['model'])
        restored.temperature = checkpoint['temperature']
        predictions.append(restored.forward_all(*x).logits)
    torch.testing.assert_close(*predictions, rtol=0, atol=0)
    for action in ('evaluate', 'benchmark'):
        dest = tmp_path / action
        cli(action, '--checkpoint', partial / 'last.pt', '--output-dir', dest)
        report = json.loads((dest / 'metrics.json').read_text())
        assert report['task_gates'] == train['task_gates']
        assert report['architecture'] == 'stage_final_gated_task_v1'
        assert any(v['fusion']['residues'] > 0 for v in report['results'].values())
        assert 'Expert residual' in (dest / 'metrics.md').read_text()
    config.stage_final.supervision_task_gates = fixed()
    with pytest.raises(ValueError, match='model configuration mismatch'):
        load_checkpoint(partial / 'last.pt', config=config)


@pytest.mark.parametrize('spec', [dict(mode='fixed', ph=1, pt=2), fixed(pt=-1), fixed(ph=float('nan')),
                                  fixed(pt=True), dict(mode='learned', pt=2), dict(mode='other')])
def test_invalid_gate_config(experiment, spec):
    config, _ = experiment
    config.stage_final.supervision_task_gates = spec
    with pytest.raises(ValueError, match='supervision_task_gates'):
        config.validate()
