"""Learned consistency margins, inactive optimizer steps and evaluation parity."""
import csv
import json
from pathlib import Path
import sys

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tests/stage_final'))
from test_stage_final import fixture
from source.plm_unified.stage_final_PT_consis_diff_double import (
    StageFinalPTConsisDiffDoubleBindingModel as Model, load_stage_final_PT_consis_diff_double_config as load_config)
from source.plm_unified.stage_MOE_model import StageMOEOutput, TASKS
from source.plm_unified.stage_final_checkpoint import load_checkpoint
from source.plm_unified.stage_final_cli import main
from source.plm_unified.stage_final_data import audit_stage_final_data, make_loader, move_batch, open_caches
from source.plm_unified.stage_final_trainer import StageFinalTrainer, build_stage_final_optimizer
from source.plm_unified.stage_final_sequential_trainer import StageFinalSequentialTrainer
from source.plm_unified.stage_final_two_stage_trainer import StageFinalTwoStageTrainer
from source.plm_unified.stage_final_FGM_trainer import StageFinalFGMTrainer, StageFinalFGMSequentialTrainer
from source.plm_unified.stage_final_FGM_two_stage_trainer import StageFinalFGMTwoStageTrainer
from source.plm_unified.trainer import set_global_seed


@pytest.fixture
def experiment(tmp_path):
    base, path = fixture(tmp_path)
    stage = 'stage_final_PT_consis_diff_double'
    raw = base.to_dict()
    raw[stage] = raw.pop('stage_final')
    raw[stage].update(hierarchy_lambda=.0625, pt_implication_lambda=.0375)
    raw['paths']['output_root'] = str(tmp_path / stage)
    path.write_text(yaml.safe_dump(raw))
    return load_config(path), path


def loss(model, settings, code='111', task='pht', epoch=8, probs=(.5, .5, .55), valid=True):
    labels = {t: torch.tensor([float(x)]) for t, x in zip(TASKS, code)}
    masks = {t: torch.tensor([valid]) for t in TASKS}
    logits = {t: torch.logit(torch.tensor([p])).requires_grad_() for t, p in zip(TASKS, probs)}
    output = StageMOEOutput(logits, {t: torch.full((1, 4), .25) for t in TASKS})
    return model.compute_loss(output, labels, masks, task=task, settings=settings, epoch=epoch)


def test_distinct_margins_and_schedule(experiment):
    config, _ = experiment
    model = Model(config)
    s = config.stage_final
    s.consistency_warmup_epochs, s.consistency_ramp_epochs = 3, 5
    for epoch, total in [(3, 0.), (4, .02), (8, .10)]:
        report = model.consistency_weight_report(s.consistency_ramp(epoch))
        assert sum(report['effective'].values()) == pytest.approx(total)
    assert report['base'] == pytest.approx({'hierarchy': .0625, 'pt_implication': .0375})
    assert report['margins'] == pytest.approx({'hierarchy': .03, 'pt_implication': .07})
    result = loss(model, s)
    assert result.components['hierarchy'].item() == pytest.approx(.02**2, abs=1e-9)
    assert result.components['pt_implication'].item() == 0.
    result.total.backward()
    assert model.margin_logits['hierarchy'].grad < 0
    assert abs(model.margin_logits['pt_implication'].grad.item()) < 1e-8
    assert model.weight_logit.grad > 0


def test_reversion_and_absent_groups(experiment):
    config, _ = experiment
    model, s = Model(config), config.stage_final
    opt = build_stage_final_optimizer(model, s)
    group, = [g for g in opt.param_groups if g['name'] == 'consistency']
    assert len(group['params']) == 3 and group['weight_decay'] == 0.
    assert group['lr'] == s.router_learning_rate
    s.consistency_warmup_epochs = 3
    # Establish momentum on every scalar, then isolate each type of inactive batch.
    loss(model, s, code='000', probs=(.2, .3, .8)).total.backward()
    assert all(p.grad.abs() > 0 for p in group['params'])
    opt.step()
    for task, code, epoch, valid, names in [
            ('pht', '010', 8, True, ['pt_implication']),
            ('pht', '100', 8, True, ['hierarchy']),
            ('ph', '111', 8, True, list(model.margin_logits)),
            ('pt', '111', 8, True, list(model.margin_logits)),
            ('pht', '111', 3, True, list(model.margin_logits)),
            ('pht', '111', 8, False, list(model.margin_logits))]:
        inactive = [model.margin_logits[n] for n in names]
        if len(names) == 2:
            inactive.append(model.weight_logit)
        before = [p.item() for p in inactive]
        opt.zero_grad(set_to_none=True)
        loss(model, s, task=task, code=code, epoch=epoch, valid=valid).total.backward()
        assert all(p.grad is None for p in inactive)
        opt.step()
        assert before == [p.item() for p in inactive]
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.margin_logits['hierarchy'].fill_(1.)
    result = loss(model, s, code='010', probs=(.9, .9, .1))
    result.total.backward()
    assert model.margin_logits['hierarchy'].grad > 0
    assert result.components['hierarchy_margin_penalty'] > 0


@pytest.mark.parametrize('trainer_type', [StageFinalTrainer, StageFinalSequentialTrainer,
                                          StageFinalFGMTrainer, StageFinalFGMSequentialTrainer])
def test_epoch_updates(experiment, tmp_path, trainer_type, monkeypatch):
    config, _ = experiment
    use_fgm = trainer_type in (StageFinalFGMTrainer, StageFinalFGMSequentialTrainer)
    config.stage_final.fgm_enabled = use_fgm
    data, audit = audit_stage_final_data(config)
    caches = open_caches(config)
    try:
        model = Model(config)
        with torch.no_grad():
            for task, bias in zip(TASKS, (-4., -2., 3.)):
                model.classifiers[task][-1].bias.fill_(bias)
        trainer = trainer_type(model, config, data, caches, audit['dataset_fingerprint'], tmp_path / 'epoch')
        params = model.epoch_consistency_parameters()
        before = [p.item() for p in params]
        seen = []
        compute = model.compute_loss
        def observe(*args, **kwargs):
            seen.append([p.item() for p in params])
            return compute(*args, **kwargs)
        monkeypatch.setattr(model, 'compute_loss', observe)
        gradients = {p: [] for p in params}
        for p in params:
            p.register_hook(lambda grad, p=p: gradients[p].append(grad.detach().clone()))
        epoch = trainer.train_epoch(1)
        info = epoch['consistency_epoch_update']
        if use_fgm:
            assert not trainer.fgm._backup
            assert all(epoch['fgm'][t]['attacked_parameters'] > 0 for t in TASKS)
            assert info['contributing_batches'] * 2 == len(gradients[model.weight_logit])
            assert info['weights_used'] == {
                'base': pytest.approx({'hierarchy': .0625, 'pt_implication': .0375}),
                'effective': pytest.approx({'hierarchy': .0625, 'pt_implication': .0375}),
                'margins': pytest.approx({'hierarchy': .03, 'pt_implication': .07}), 'ramp': 1.0}
        assert info['optimizer_steps'] == 1 and info['contributing_batches'] > 1
        assert len(seen) > 1 and all(values == before for values in seen)
        for p, prior in zip(params, before):
            state = trainer.optimizer.state[p]
            assert state['step'].item() == 1 and p.item() != prior
            per_batch = torch.stack(gradients[p]).reshape(-1, 2 if use_fgm else 1)
            if use_fgm:
                assert per_batch[:, 1].abs().sum() > 0
            torch.testing.assert_close(state['exp_avg'], .1 * per_batch.sum(dim=1).mean())
        assert trainer.scheduler.last_epoch == trainer.global_step == trainer.steps_per_epoch

        # Existing Adam momentum must also stay idle during an inactive epoch.
        config.stage_final.consistency_warmup_epochs = 3
        after = [p.item() for p in params]
        assert trainer.train_epoch(2)['consistency_epoch_update']['optimizer_steps'] == 0
        assert after == [p.item() for p in params]
        assert all(trainer.optimizer.state[p]['step'].item() == 1 for p in params)
    finally:
        for cache in caches.values():
            cache.close()


@pytest.mark.parametrize('mode', ['joint', 'sequential', 'two_stage_joint', 'two_stage_sequential'])
@pytest.mark.parametrize('fgm', [True, False])
def test_lifecycle(experiment, tmp_path, mode, fgm):
    config, path = experiment
    assert config.stage_final.fgm_enabled is True
    if not fgm:
        config.stage_final.fgm_enabled = False
        path.write_text(yaml.safe_dump(config.to_dict()))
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
            two_stage_type = StageFinalFGMTwoStageTrainer if fgm else StageFinalTwoStageTrainer
            trainer = two_stage_type(*args, second_stage_mode=second)
            initial_logit = trainer.model.weight_logit.item()
            trainer.fit(stop_after_phase=1)
            saved = load_checkpoint(partial / 'phase1/last.pt', config=config)
            assert saved['history'][-1]['training']['consistency_weights']['effective'] == dict.fromkeys(
                ('hierarchy', 'pt_implication'), 0.)
            assert saved['model']['weight_logit'].item() == initial_logit
            if fgm:
                first = saved['history'][0]['training']
                assert set(first['fgm']) == {'ph', 'pt'}
                assert first['fgm']['ph']['weight'] == .125
                assert first['consistency_epoch_update']['optimizer_steps'] == 0
                assert all(first['fgm'][t]['attacked_parameters'] > 0 for t in ('ph', 'pt'))
            trainer._start_second_phase()
        else:
            joint = StageFinalFGMTrainer if fgm else StageFinalTrainer
            sequential = StageFinalFGMSequentialTrainer if fgm else StageFinalSequentialTrainer
            trainer = (joint if mode == 'joint' else sequential)(*args)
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
    assert ('fgm' in history[0]['training']) == fgm
    if fgm:
        assert 'FGM' in actual['config']['swanlab']['tags']
        for task in TASKS:
            first = history[0]['training']['fgm'][task]
            assert first['weight'] == .125 and first['epsilon'] == .5
            assert first['attacked_parameters'] > 0 and first['mean_gradient_norm'] > 0
            assert history[1]['training']['fgm'][task]['weight'] == .25
        assert history[0]['training']['consistency_epoch_update']['optimizer_steps'] == 1
        parts = history[0]['training']['loss_details']['components']
        assert parts['pht/combined_total']['mean'] == pytest.approx(
            (parts['pht/total']['mean'] + .125 * parts['pht/adversarial_total']['mean']) / 1.125)
    learned = history[-1]['training']['consistency_weights']
    assert sum(learned['base'].values()) == pytest.approx(.10)
    validation = actual['validation']['tasks']['pht']['consistency']
    assert learned['margins'] == validation['margins']
    assert any(abs(learned['margins'][k] - v) > 1e-7 for k, v in
               [('hierarchy', .03), ('pt_implication', .07)])
    for action in ('evaluate', 'benchmark'):
        dest = tmp_path / action
        cli(action, '--checkpoint', last, '--output-dir', dest)
        report = json.loads((dest / 'metrics.json').read_text())
        assert report['architecture'] == config.architecture
        assert report['consistency_weights'] == learned
        for key, entry in report['results'].items():
            if not key.startswith('pht/'):
                continue
            diagnostics = entry['consistency']
            assert diagnostics['margins'] == learned['margins']
            assert diagnostics['reference_margin'] == .05
            with (dest / (key.replace('/', '_') + '_predictions.csv')).open() as f:
                rows = list(csv.DictReader(f))
            for name, pair in [('hierarchy', 'ph'), ('pt_implication', 'pt')]:
                diffs = [float(row['p_pht']) - float(row['p_' + pair]) for row in rows]
                m = learned['margins'][name]
                for row, diff in zip(rows, diffs):
                    assert float(row[name + '_margin']) == m
                    assert float(row[name + '_excess']) == pytest.approx(max(0., diff - m))
                    assert (row[name + '_violation'] == 'True') == (diff > m)
                stats = diagnostics['constraints'][name]['all']
                assert stats['violation_rate'] == pytest.approx(sum(v > m for v in diffs) / len(rows))
                assert stats['reference_violation_rate'] == pytest.approx(sum(v > .05 for v in diffs) / len(rows))
        assert 'Learned margin' in (dest / 'metrics.md').read_text()


@pytest.mark.parametrize('mode', ['joint', 'two_stage_sequential'])
def test_pre_fgm_resume_and_evaluation(experiment, tmp_path, mode):
    config, path = experiment
    stage = config.stage_name
    config.stage_final.fgm_enabled = False
    path.write_text(yaml.safe_dump(config.to_dict()))
    two_stage = mode.startswith('two_stage')
    action = 'train-two-stage' if two_stage else 'train'
    options = ['--second-stage-mode', 'sequential'] if two_stage else []

    def cli(action, *args):
        return main(action, ['--config', str(path), *map(str, args)], stage=stage,
                    config_loader=load_config, model_type=Model)

    run = tmp_path / 'legacy'
    cli(action, '--output-dir', run, *options)
    leaf = run / 'phase2' if two_stage else run
    checkpoint = load_checkpoint(leaf / 'last.pt', config=config)
    # Recreate the on-disk schema from before the FGM fields existed.
    for payload in (checkpoint, checkpoint['best_payload']):
        contract = payload['contract']
        settings = [contract['training'], payload['config'][stage]]
        if two_stage:
            settings.append(contract['two_stage']['second_stage_training'])
        for mapping in settings:
            for key in list(mapping):
                if 'fgm' in key or 'adversarial' in key:
                    del mapping[key]
    torch.save(checkpoint, leaf / 'last.pt')
    torch.save(checkpoint['best_payload'], leaf / 'best.pt')
    config.stage_final.fgm_enabled = True
    path.write_text(yaml.safe_dump(config.to_dict()))
    cli('evaluate', '--checkpoint', leaf / 'best.pt', '--output-dir', tmp_path / 'eval')
    previous_best = (leaf / 'best.pt').read_bytes()
    cli(action, '--resume', leaf / 'last.pt', *options)
    assert (leaf / 'best.pt').read_bytes() == previous_best
    assert json.loads((run / 'config.json').read_text())[stage]['fgm_enabled'] is False


def test_fgm_config_and_strict_resume(experiment, tmp_path):
    config, path = experiment
    s = config.stage_final
    for field, invalid in [('fgm_enabled', 'false'), ('fgm_epsilon', 0),
                           ('ph_adversarial_loss_weight', -1), ('adversarial_warmup_epochs', -1)]:
        original = getattr(s, field)
        setattr(s, field, invalid)
        with pytest.raises(ValueError, match=field):
            config.validate()
        setattr(s, field, original)
    run = tmp_path / 'fgm'
    kwargs = dict(stage=config.stage_name, config_loader=load_config, model_type=Model)
    main('train', ['--config', str(path), '--output-dir', str(run)], **kwargs)
    s.pht_fgm_epsilon = .7
    path.write_text(yaml.safe_dump(config.to_dict()))
    with pytest.raises(ValueError, match='contract mismatch'):
        main('train', ['--config', str(path), '--resume', str(run / 'last.pt')], **kwargs)


def test_attack_scope_and_restore_on_error(experiment, tmp_path, monkeypatch):
    config, _ = experiment
    data, audit = audit_stage_final_data(config)
    caches = open_caches(config)
    try:
        model = Model(config)
        trainer = StageFinalFGMTrainer(model, config, data, caches, audit['dataset_fingerprint'], tmp_path / 'scope')
        clean = {name: p.detach().clone() for name, p in model.named_parameters()}
        forward = trainer._forward_task
        attacked = []

        def observe(task, batch, epoch):
            changed = {name.split('.')[0] for name, p in model.named_parameters()
                       if not torch.equal(clean[name], p)}
            if changed:
                attacked.append(changed)
                if task == 'pht':
                    raise RuntimeError('interrupted adversarial pass')
            return forward(task, batch, epoch)

        monkeypatch.setattr(trainer, '_forward_task', observe)
        for task in TASKS:
            trainer.optimizer.zero_grad(set_to_none=True)
            loader = make_loader(data['train'][task], task, caches, config.stage_final)
            batch = move_batch(next(iter(loader)), trainer.device)
            if task == 'pht':
                with pytest.raises(RuntimeError, match='interrupted adversarial pass'):
                    trainer._forward_with_fgm(task, batch, 1)
            else:
                trainer._forward_with_fgm(task, batch, 1)
            assert not trainer.fgm._backup
            assert all(torch.equal(clean[name], p) for name, p in model.named_parameters())
        assert attacked == [{'peptide_encoder', 'hla_encoder'}, {'peptide_encoder', 'tcr_encoder'},
                            {'peptide_encoder', 'hla_encoder', 'tcr_encoder'}]
    finally:
        for cache in caches.values():
            cache.close()
