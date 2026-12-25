"""Validation-only thresholds, paired controls and standalone deployment export."""
import csv
import json

import numpy as np
import torch

from .metrics import compute_binary_metrics
from .stage8_evaluation import select_mcc_threshold
from .stage_final_checkpoint import atomic_save, load_checkpoint
from .stage_final_data import file_sha256
from .stage_final_evaluation import write_json
from .stage_final_FGM_Adapter_v1 import AdapterBindingModel, ResidualBranch, STAGE
from .stage_final_FGM_Adapter_v1_trainer import Batches, load_state, run_epoch, scenario_scores
from .stage_final_config import parse_stage_final_config
from .stage_final_FGM_config import StageFinalFGMConfig, load_stage_final_FGM_config
from .stage_final_FGM_Gate_v1 import RECEPTOR, SCENARIOS
from .stage_final_FGM_Gate_v1_trainer import prediction_set
from .stage_final_FGM_model import StageFinalFGMBindingModel


def frozen_joint(paths, contract):
    if (file_sha256(paths['joint']) != contract['joint']['sha256'] or
            file_sha256(paths['expert_config']) != contract['expert_config_sha256']):
        raise ValueError('Joint or its configuration changed')
    cfg = load_stage_final_FGM_config(paths['expert_config'])
    ckpt = load_checkpoint(paths['joint'], config=cfg, role='best')
    if ckpt['training_mode'] != 'joint' or ckpt['data_fingerprint'] != contract['joint']['fingerprint']:
        raise ValueError('Expected matching Joint best checkpoint')
    model = StageFinalFGMBindingModel(cfg)
    model.load_state_dict(ckpt['model'], strict=True)
    model.temperature = ckpt['temperature']
    return model.requires_grad_(False).eval(), ckpt


def predictions(data, branch, head, baseline, settings, state, device):
    outputs, _ = prediction_set(baseline, data, device)
    outputs['gate_v1'] = outputs.pop('gate')
    outputs.pop('task_prior')
    _, candidate, weight, norm = run_epoch(
        branch, head, Batches(data, device), state['phase'], settings, state['contract']['precision'])
    outputs['candidate'] = candidate
    outputs['selected'] = candidate if state['enabled'] else outputs['joint']
    return outputs, weight, norm


def describe(labels, outputs, thresholds, gate, norm, mask):
    y = labels[mask]
    stats = {'samples': len(y), 'positive_rows': int(y.sum()),
             'gate_mean': float(gate[mask].mean()), 'gate_std': float(gate[mask].std()),
             'residual_norm': float(norm[mask].mean())}
    for name, values in outputs.items():
        p = values[mask]
        nll = -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-7, 1)).mean()
        metrics = compute_binary_metrics(y, p, loss=float(nll), threshold=thresholds[name])
        stats[name] = {k: float(getattr(metrics, k)) for k in
                       ('auroc', 'aupr', 'accuracy', 'f1', 'mcc', 'brier', 'ece', 'nll')}
    return stats


def report(folder, task, data, outputs, weight, norm, state):
    thresholds = state['thresholds']
    scenario = data.scenario
    def summarize(mask):
        return describe(data.labels, outputs, thresholds, weight, norm, mask)
    result = dict(task=task, variant=state['settings']['variant'], enabled=state['enabled'],
                  thresholds=thresholds, threshold_source='gate_v1_validation_partition',
                  all=summarize(slice(None)),
                  by_scenario={SCENARIOS[i]: summarize(scenario == i) for i in np.unique(scenario)},
                  by_split={str(k): summarize(data.split_type == k) for k in np.unique(data.split_type)})
    if np.all(data.partition == 'validation'):
        result['macro'] = {k: scenario_scores(data, p)[0] for k, p in outputs.items()}
    write_json(folder / 'metrics.json', result)
    with (folder / 'predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source_row', 'split_type', 'peptide', RECEPTOR[task], 'scenario', 'label',
                         'candidate_gate', 'residual_norm', 'p_joint', 'p_sequential', 'p_mean',
                         'p_gate_v1', 'p_candidate', 'probability', 'prediction', 'threshold'])
        threshold = thresholds['selected']
        for i, p in enumerate(outputs['selected']):
            writer.writerow([data.source_row[i], data.split_type[i], data.peptide[i], data.receptor[i],
                             SCENARIOS[scenario[i]], int(data.labels[i]), weight[i], norm[i],
                             *(outputs[k][i] for k in ('joint', 'sequential', 'mean', 'gate_v1', 'candidate')),
                             p, int(p >= threshold), threshold])
    print(json.dumps({'output': str(folder), 'enabled': state['enabled'],
                      'selected': result['all']['selected']}), flush=True)
    return result


def evaluate_task(pair, task, head, folder, action, log):
    settings, device = pair.settings, pair.device
    selecting = action in ('train', 'resume')
    phase = 'gate' if settings.gated else 'adapter'
    src = folder / phase if selecting else folder
    state = load_state(src / 'best.pt', task, settings, pair.contract)
    if state['phase'] != phase:
        raise ValueError(f'{src}: wrong phase for {settings.variant}')
    branch = ResidualBranch(pair.config.model.model_dim, settings).to(device)
    branch.load_state_dict(state['model'], strict=True)
    branch.eval().requires_grad_(False)
    gate, _ = pair.baseline(task)
    if action == 'benchmark':
        summary, chunks = {}, []
        for name, data in pair.benchmarks(task):
            values = predictions(data, branch, head, gate, settings, state, device)
            info = report(folder / 'benchmark_test' / name, task, data, *values, state)
            summary[name] = info['all']
            # Keep only small prediction columns, never concatenate pooled embeddings.
            probs, weights, norms = values
            chunks.append((data.labels, data.scenario, dict(probs), weights.copy(), norms.copy()))
        labels, scenarios, guesses, weights, norms = zip(*chunks)
        y, scenario = np.concatenate(labels), np.concatenate(scenarios)
        outputs = {k: np.concatenate([d[k] for d in guesses]) for k in guesses[0]}
        weights, norms = np.concatenate(weights), np.concatenate(norms)
        by_group = {name: describe(y, outputs, state['thresholds'], weights, norms, scenario == i)
                    for i, name in enumerate(SCENARIOS) if np.any(scenario == i)}
        cold = [by_group[k] for k in SCENARIOS[:3] if k in by_group
                and 0 < by_group[k]['positive_rows'] < by_group[k]['samples']]
        scores = {k: float(np.mean([(group[k]['auroc'] + group[k]['aupr']) / 2
                                     for group in cold])) for k in outputs} if cold else {}
        write_json(folder / 'benchmark_test' / 'metrics.json',
                   dict(by_split=summary, by_scenario=by_group, macro=scores,
                        eligible_scenarios=len(cold), enabled=state['enabled'],
                        thresholds=state['thresholds']))
        return
    data, _ = pair.development(task)
    val = data.subset(data.partition == 'validation')
    values = predictions(val, branch, head, gate, settings, state, device)
    if selecting:
        state['thresholds'] = {k: float(select_mcc_threshold(val.labels, p)[0])
                               for k, p in values[0].items()}
        atomic_save(state, folder / 'best.pt')
    info = report(folder / 'validation', task, val, *values, state)
    log({task: {'best': info['all'], 'macro': info['macro'], 'enabled': int(state['enabled'])}})


def export_model(run, paths, settings, contract, tasks):
    """Create a self-contained student, even for single-task or fallback runs."""
    joint, original = frozen_joint(paths, contract)
    config = original['config']
    cfg = parse_stage_final_config(paths['joint'], config, StageFinalFGMConfig)
    states = {t: load_state(run / t / 'best.pt', t, settings, contract) for t in tasks}
    enabled = [t for t, state in states.items() if state['enabled']]
    model = AdapterBindingModel(cfg, settings, enabled)
    weights = model.state_dict()
    weights.update(joint.state_dict())
    model.load_state_dict(weights, strict=True)
    thresholds = dict(original['thresholds'])
    selection = {}
    for t, state in states.items():
        model.branches[t].load_state_dict(state['model'], strict=True)
        thresholds[t] = state['thresholds']['selected']
        selection[t] = {k: state[k] for k in ('epoch', 'phase', 'enabled', 'macro_delta', 'delta')}
    # Sanitize all metadata to primitives so deployments can use weights_only=True.
    metadata = dict(architecture=STAGE, format_version=1, role='best', training_mode='adapter',
                    config=cfg.to_dict(), settings=states[tasks[0]]['settings'],
                    temperature=original['temperature'], thresholds=thresholds,
                    enabled=enabled, selection=selection, encoders=original['encoders'],
                    epoch=original['epoch'], data_fingerprint=original['data_fingerprint'],
                    joint_sha256=contract['joint']['sha256'], precision=contract['precision'])
    payload = json.loads(json.dumps(metadata, allow_nan=False))
    atomic_save(dict(payload, model=model.state_dict()), run / 'best.pt')
    write_json(run / 'export.json', dict(selection=selection, thresholds=thresholds,
                                         enabled=enabled, checkpoint_sha256=file_sha256(run / 'best.pt')))
    print(f"Exported {run / 'best.pt'}; active adapters: {enabled}", flush=True)
