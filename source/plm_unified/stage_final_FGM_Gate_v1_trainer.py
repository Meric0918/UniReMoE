"""Optimize only the Gate and compare against identical, aligned expert outputs."""
from __future__ import annotations

import csv
from dataclasses import asdict
import json

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
import torch
from torch.nn import functional as F

from .metrics import compute_binary_metrics
from .stage8_evaluation import select_mcc_threshold
from .stage_final_checkpoint import atomic_save, capture_rng, restore_rng
from .stage_final_evaluation import write_json
from .stage_final_FGM_Gate_v1 import (DynamicExpertGate, RECEPTOR, SCENARIOS,
                                     STAGE, fit_task_prior)
from .stage_final_FGM_Gate_v1_data import grouped_split
from .trainer import set_global_seed


def selection_score(data, probabilities):
    """Equal weight per observable cold scenario with two classes."""
    scores = {}
    scenario = data.scenario
    for index, name in enumerate(SCENARIOS):
        mask = scenario == index
        y, p = data.labels[mask], probabilities[mask]
        if len(np.unique(y)) < 2:
            continue
        precision, recall, _ = precision_recall_curve(y, p)
        scores[name] = float((roc_auc_score(y, p) + auc(recall, precision)) / 2)
    if not scores:
        raise ValueError('Gate validation needs at least one two-class scenario')
    return float(np.mean(list(scores.values()))), scores


@torch.inference_mode()
def predict(model, data, device):
    model.eval()
    x = torch.from_numpy(data.inputs).to(device)
    probability, alpha = model(x)
    if not torch.isfinite(probability).all():
        raise FloatingPointError('Nonfinite Gate prediction')
    return probability.cpu().numpy(), alpha.cpu().numpy()


def prediction_set(model, data, device):
    gate, alpha = predict(model, data, device)
    joint, seq = data.inputs[:, 2:4].T
    prior = model.prior.item()
    return {'joint': joint, 'sequential': seq, 'mean': (joint + seq) / 2,
            'task_prior': prior * joint + (1 - prior) * seq, 'gate': gate}, alpha


def describe(data, predictions, alpha, thresholds, mask):
    y = data.labels[mask]
    weights = alpha[mask]
    report = {
        'samples': len(y), 'positive_rows': int(y.sum()),
        'alpha_mean': float(weights.mean()), 'alpha_std': float(weights.std()),
        'sequential_weight_mean': float(1 - weights.mean()),
        'alpha_gt_0.8': float((weights > 0.8).mean()),
        'alpha_lt_0.2': float((weights < 0.2).mean()),
        'mean_disagreement': float(np.abs(data.inputs[mask, 2] - data.inputs[mask, 3]).mean())}
    for mode, probabilities in predictions.items():
        p = probabilities[mask]
        nll = -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-7, 1.)).mean()
        m = compute_binary_metrics(y, p, loss=float(nll), threshold=thresholds[mode])
        report[mode] = {k: float(getattr(m, k)) for k in
                        ('auroc', 'aupr', 'mcc', 'f1', 'accuracy', 'nll', 'brier', 'ece')}
    return report


def report_predictions(output, task, data, model, thresholds, device):
    output.mkdir(parents=True, exist_ok=True)
    predictions, alpha = prediction_set(model, data, device)
    scenario = data.scenario
    report = {'task': task, 'thresholds': thresholds, 'prior': model.prior.item(),
              'all': describe(data, predictions, alpha, thresholds, slice(None)),
              'by_scenario': {}, 'by_split': {}}
    for i in np.unique(scenario):
        report['by_scenario'][SCENARIOS[i]] = describe(
            data, predictions, alpha, thresholds, scenario == i)
    for name in np.unique(data.split_type):
        report['by_split'][str(name)] = describe(
            data, predictions, alpha, thresholds, data.split_type == name)
    write_json(output / 'metrics.json', report)
    with (output / 'predictions.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['source_row', 'split_type', 'peptide', RECEPTOR[task], 'label',
                         'peptide_seen', 'receptor_seen', 'scenario', 'p_joint', 'p_sequential',
                         'alpha_joint', 'alpha_sequential', 'probability', 'prediction', 'threshold'])
        threshold = thresholds['gate']
        for i, (seen_p, seen_r, joint, seq) in enumerate(data.inputs):
            prob = predictions['gate'][i]
            writer.writerow([data.source_row[i], data.split_type[i], data.peptide[i],
                             data.receptor[i], int(data.labels[i]), int(seen_p), int(seen_r),
                             SCENARIOS[scenario[i]], joint, seq, alpha[i], 1 - float(alpha[i]),
                             prob, int(prob >= threshold), threshold])
    print(json.dumps({'output': str(output), 'gate': report['all']['gate']}), flush=True)
    return report


def development_split(data, task, settings, output=None):
    parts, report = grouped_split(data, task, settings.validation_fraction, settings.split_seed)
    if output is not None:
        write_json(output / 'split.json', report)
        with (output / 'split.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['source_row', 'split_type', 'scenario', 'gate_partition'])
            writer.writerows(zip(data.source_row, data.split_type, np.array(SCENARIOS)[data.scenario], parts))
    return data.subset(parts == 'train'), data.subset(parts == 'validation')


def train_epoch(model, optimizer, inputs, labels, settings):
    model.train()
    totals = torch.zeros(2, device=inputs.device)
    for idx in torch.randperm(len(inputs), device=inputs.device).split(settings.batch_size):
        optimizer.zero_grad(set_to_none=True)
        p, alpha = model(inputs[idx])
        bce = F.binary_cross_entropy(p.clamp(1e-7, 1 - 1e-7), labels[idx])
        penalty = (alpha - model.prior).square().mean()
        loss = bce + settings.regularization * penalty
        loss.backward()
        optimizer.step()
        totals += torch.stack((bce.detach(), penalty.detach())) * len(idx)
    bce, penalty = (totals / len(inputs)).tolist()
    return {'bce': bce, 'penalty': penalty, 'loss': bce + settings.regularization * penalty}


def load_best(folder, task, contract, device):
    checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
    if (checkpoint['stage'] != STAGE or checkpoint['task'] != task
            or checkpoint['contract'] != contract):
        raise ValueError(f'{folder}: wrong task, data snapshot or frozen experts')
    model = DynamicExpertGate(dropout=checkpoint['settings']['dropout'])
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval(), checkpoint


def fit(data, task, folder, settings, contract, device, resume=False, log=None):
    set_global_seed(settings.seed)
    folder.mkdir(parents=True, exist_ok=True)
    meta = {'stage': STAGE, 'task': task, 'contract': contract, 'settings': asdict(settings)}
    state = None
    last = folder / 'last.pt'
    if resume and last.exists():
        state = torch.load(last, map_location='cpu', weights_only=False)
        if any(state[k] != v for k, v in meta.items()):
            raise ValueError(f'{folder}: resume settings or experts differ')
    elif any(folder.iterdir()) and not resume:
        raise FileExistsError(f'Use a new Gate training folder: {folder}')
    train, val = development_split(data, task, settings, folder)
    prior = fit_task_prior(train.inputs, train.labels)
    supported = np.bincount(train.scenario, minlength=4) > 0
    model = DynamicExpertGate(settings.dropout, prior, supported).to(device)
    if log is not None:
        log({task: {'train_rows': len(train.labels), 'validation_rows': len(val.labels),
                    'parameters': sum(p.numel() for p in model.parameters()), 'prior': prior}})
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate,
                                  weight_decay=settings.weight_decay)
    x = torch.from_numpy(train.inputs).to(device)
    y = torch.from_numpy(train.labels).to(device)
    history, bad_epochs, best_score = [], 0, -float('inf')
    if state is not None:
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history, bad_epochs, best_score = state['history'], state['bad_epochs'], state['best_score']
        restore_rng(state['rng'])

    for epoch in range(len(history) + 1, settings.max_epochs + 1):
        if bad_epochs >= settings.patience:
            break
        losses = train_epoch(model, optimizer, x, y, settings)
        p, alpha = predict(model, val, device)
        score, by_scenario = selection_score(val, p)
        if score > best_score + settings.min_delta:
            best_score, bad_epochs = score, 0
            # Thresholds for all five methods use only the Gate holdout.
            predictions, _ = prediction_set(model, val, device)
            thresholds = {k: float(select_mcc_threshold(val.labels, prob)[0])
                          for k, prob in predictions.items()}
            atomic_save(dict(meta, model=model.state_dict(), epoch=epoch, score=score,
                             thresholds=thresholds), folder / 'best.pt')
        else:
            bad_epochs += 1
        history.append({'epoch': epoch, 'task': task, 'training': losses, 'score': score,
                        'by_scenario': by_scenario, 'best_score': best_score,
                        'bad_epochs': bad_epochs, 'prior': prior, 'alpha_mean': float(alpha.mean())})
        print(json.dumps(history[-1]), flush=True)
        atomic_save(dict(meta, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         history=history, best_score=best_score, bad_epochs=bad_epochs,
                         rng=capture_rng()), last)
        write_json(folder / 'history.json', history)
        if log is not None:
            precision, recall, _ = precision_recall_curve(val.labels, p)
            log({task: {**history[-1], 'validation': {
                'auroc': roc_auc_score(val.labels, p), 'aupr': auc(recall, precision),
                'alpha_std': float(alpha.std()), 'alpha_gt_0.8': float((alpha > 0.8).mean()),
                'alpha_lt_0.2': float((alpha < 0.2).mean())}}})
    best, checkpoint = load_best(folder, task, contract, device)
    return report_predictions(folder / 'validation', task, val, best,
                              checkpoint['thresholds'], device)
