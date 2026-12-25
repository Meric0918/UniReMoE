"""Learned constraint allocation, gradient isolation, and checkpoint lifecycle."""
import json
from pathlib import Path
import sys

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tests/stage_final'))
from test_stage_final import CODES, fixture, inputs
from source.plm_unified.stage_final_PT_consis_diff import (
    StageFinalPTConsisDiffBindingModel as Model, load_stage_final_PT_consis_diff_config as load_config)
from source.plm_unified.stage_MOE_model import StageMOEOutput
from source.plm_unified.stage_final_checkpoint import load_checkpoint
from source.plm_unified.stage_final_cli import main
from source.plm_unified.stage_final_data import audit_stage_final_data, open_caches
from source.plm_unified.stage_final_model import StageFinalBindingModel, TASKS
from source.plm_unified.stage_final_trainer import StageFinalTrainer, build_stage_final_optimizer
from source.plm_unified.stage_final_sequential_trainer import StageFinalSequentialTrainer
from source.plm_unified.stage_final_two_stage_trainer import StageFinalTwoStageTrainer
from source.plm_unified.trainer import set_global_seed


@pytest.fixture
def experiment(tmp_path):
    base, path = fixture(tmp_path)
    raw = base.to_dict()
    stage = 'stage_final_PT_consis_diff'
    raw[stage] = raw.pop('stage_final')
    raw['paths']['output_root'] = str(tmp_path / stage)
    path.write_text(yaml.safe_dump(raw))
    return base, load_config(path), path


def labels_masks():
    labels = {t: torch.tensor([float(c[i]) for c in CODES]) for i, t in enumerate(TASKS)}
    return labels, {t: torch.ones(4, dtype=torch.bool) for t in TASKS}


def test_initial_equivalence(experiment):
    base, config, _ = experiment
    ref, model = StageFinalBindingModel(base).eval(), Model(config).eval()
    missing, extra = model.load_state_dict(ref.state_dict(), strict=False)
    assert missing == ['consistency_logit'] and not extra
    x = inputs(config, 4)
    expected, actual = ref.forward_all(*x), model.forward_all(*x)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
    kwargs = dict(task='pht', settings=config.stage_final, epoch=1)
    labels, masks = labels_masks()
    old = ref.compute_loss(expected, labels, masks, **kwargs)
    new = model.compute_loss(actual, labels, masks, **kwargs)
    torch.testing.assert_close(new.total, old.total)
    old.total.backward()
    new.total.backward()
    for name, param in ref.named_parameters():
        torch.testing.assert_close(model.get_parameter(name).grad, param.grad)
    assert model.consistency_weight_report(1)['base'] == pytest.approx(
        {'hierarchy': .05, 'pt_implication': .03})
    config.stage_final.consistency_margin = .1
    with pytest.raises(ValueError, match='margin'):
        config.validate()


@pytest.mark.parametrize('ph,pt,direction', [(.2, .7, -1), (.7, .2, 1)])
def test_updates_and_inactive_batches(experiment, ph, pt, direction):
    _, config, _ = experiment
    model = Model(config)
    settings = config.stage_final
    settings.consistency_warmup_epochs = 3
    optimizer = build_stage_final_optimizer(model, settings)
    group, = [g for g in optimizer.param_groups if g['name'] == 'consistency']
    assert group['params'][0] is model.consistency_logit
    assert (group['lr'], group['weight_decay']) == (settings.router_learning_rate, 0.0)
    logits = {t: torch.logit(torch.full((4,), p)).requires_grad_()
              for t, p in zip(TASKS, (ph, pt, .9))}
    output = StageMOEOutput(logits, {t: torch.full((4, 4), .25) for t in TASKS})
    labels, masks = labels_masks()
    def step(task, epoch):
        optimizer.zero_grad(set_to_none=True)
        model.compute_loss(output, labels, masks, task=task, settings=settings, epoch=epoch).total.backward()
        optimizer.step()
    initial = model.consistency_logit.item()
    step('pht', 4)
    learned = model.consistency_logit.item()
    assert (learned - initial) * direction > 0
    weights = model.consistency_weight_report(1)['base']
    assert sum(weights.values()) == pytest.approx(.08)
    assert min(weights.values()) >= .005
    # Existing Adam momentum must not move the scalar on any inactive batch.
    for task, epoch in [('ph', 4), ('pt', 4), ('pht', 3), ('pht', 4)]:
        if task == 'pht' and epoch == 4:
            masks['ph'].fill_(False)
        step(task, epoch)
        assert model.consistency_logit.grad is None
        assert model.consistency_logit.item() == learned


@pytest.mark.parametrize('trainer_type', [StageFinalTrainer, StageFinalSequentialTrainer])
def test_one_update_after_all_batches(experiment, tmp_path, trainer_type, monkeypatch):
    _, config, _ = experiment
    data, audit = audit_stage_final_data(config)
    caches = open_caches(config)
    try:
        model = Model(config)
        # Make PH violations larger than PT violations on the synthetic triplets.
        with torch.no_grad():
            for task, bias in zip(TASKS, (-3.0, 0.0, 3.0)):
                model.classifiers[task][-1].bias.fill_(bias)
        trainer = trainer_type(model, config, data, caches, audit['dataset_fingerprint'], tmp_path / 'epoch')
        scalar = model.consistency_logit
        values, gradients = [], []
        compute = model.compute_loss
        def observe(*args, **kwargs):
            values.append(scalar.item())
            return compute(*args, **kwargs)
        monkeypatch.setattr(model, 'compute_loss', observe)
        with scalar.register_hook(lambda grad: gradients.append(grad.detach().clone())):
            for epoch in (1, 2):
                values.clear()
                gradients.clear()
                before = scalar.item()
                report = trainer.train_epoch(epoch)
                assert len(values) > 1 and all(value == before for value in values)
                info = report['consistency_epoch_update']
                assert info['optimizer_steps'] == 1
                assert info['contributing_batches'] == len(gradients) >= 2
                state = trainer.optimizer.state[scalar]
                assert state['step'].item() == epoch
                assert scalar.item() < before
                if epoch == 1:
                    # Adam's first moment after its first step is (1-beta1) * mean gradient.
                    torch.testing.assert_close(state['exp_avg'], .1 * torch.stack(gradients).mean())
                assert trainer.global_step == trainer.steps_per_epoch * epoch
                assert trainer.scheduler.last_epoch == trainer.global_step

        # Even with existing Adam momentum, an inactive epoch must not move the scalar.
        config.stage_final.consistency_warmup_epochs = 3
        before = scalar.item()
        inactive = trainer.train_epoch(3)['consistency_epoch_update']
        assert inactive['optimizer_steps'] == inactive['contributing_batches'] == 0
        assert scalar.item() == before and trainer.optimizer.state[scalar]['step'].item() == 2
    finally:
        for cache in caches.values():
            cache.close()


@pytest.mark.parametrize('mode', ['joint', 'sequential', 'two_stage_joint', 'two_stage_sequential'])
def test_lifecycle(experiment, tmp_path, mode):
    _, config, path = experiment
    two_stage = mode.startswith('two_stage')
    second = mode.split('_')[-1]
    action = 'train-two-stage' if two_stage else ('train' if mode == 'joint' else 'train-sequential')
    options = ['--second-stage-mode', second] if two_stage else []
    def cli(action, *args):
        return main(action, ['--config', str(path), *map(str, args)], stage=config.stage_name,
                    config_loader=load_config, model_type=Model)
    full, partial = tmp_path / 'full', tmp_path / 'partial'
    cli(action, '--output-dir', full, *options)
    data, audit = audit_stage_final_data(config)
    caches = open_caches(config)
    try:
        set_global_seed(config.stage_final.seed)
        args = (Model(config), config, data, caches, audit['dataset_fingerprint'], partial)
        if two_stage:
            trainer = StageFinalTwoStageTrainer(*args, second_stage_mode=second)
            initial_logit = trainer.model.consistency_logit.item()
            trainer.fit(stop_after_phase=1)
            saved = load_checkpoint(partial / 'phase1/last.pt', config=config)
            assert saved['history'][-1]['training']['consistency_weights']['effective'] == dict.fromkeys(
                ('hierarchy', 'pt_implication'), 0.)
            assert saved['model']['consistency_logit'].item() == initial_logit
            trainer._start_second_phase()
        else:
            trainer = (StageFinalTrainer if mode == 'joint' else StageFinalSequentialTrainer)(*args)
        trainer.fit(stop_after_epoch=1)
    finally:
        for cache in caches.values():
            cache.close()
    leaf = Path('phase2') if two_stage else Path('.')
    last = partial / leaf / 'last.pt'
    cli(action, '--resume', last, *options)
    expected, actual = [load_checkpoint(d / leaf / 'last.pt', config=config) for d in (full, partial)]
    torch.testing.assert_close(actual['model'], expected['model'], rtol=0, atol=0)
    assert actual['optimizer']['param_groups'] == expected['optimizer']['param_groups']
    torch.testing.assert_close(actual['optimizer']['state'], expected['optimizer']['state'], rtol=0, atol=0)
    history = json.loads((partial / leaf / 'history.json').read_text())
    learned = history[-1]['training']['consistency_weights']
    assert learned['margin'] == .05
    for action in ('evaluate', 'benchmark'):
        dest = tmp_path / action
        cli(action, '--checkpoint', last, '--output-dir', dest)
        report = json.loads((dest / 'metrics.json').read_text())
        assert report['architecture'] == 'stage_final_PT_consis_diff_v1'
        assert report['consistency_weights'] == learned
        assert all(v['consistency']['margin'] == .05 for k, v in report['results'].items() if k.startswith('pht/'))
        assert 'Consistency weights' in (dest / 'metrics.md').read_text()
