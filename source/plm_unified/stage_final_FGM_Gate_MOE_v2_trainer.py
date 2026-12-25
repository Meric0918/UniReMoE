"""Fit one v2 Gate per task, selecting and thresholding on the v1 holdout only."""
from dataclasses import asdict
import json
import math

import numpy as np
import torch

from .stage8_evaluation import select_mcc_threshold
from .stage_final_checkpoint import atomic_save, capture_rng, restore_rng
from .stage_final_evaluation import write_json
from .stage_final_FGM_Gate_v1 import SCENARIOS, fit_task_prior
from .stage_final_FGM_Gate_v1_trainer import predict, selection_score, train_epoch
from .stage_final_FGM_Gate_MOE_v2 import STAGE, STATS, RoutingGate
from .stage_final_FGM_Gate_MOE_v2_analysis import bin_edges
from .trainer import set_global_seed


def load_best(folder, task, contract, device):
    state = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
    if (state['stage'], state['task'], state['contract']) != (STAGE, task, contract):
        raise ValueError(f'{folder}: wrong task, v1 baseline, schema or expert snapshot')
    model = RoutingGate(state['settings']['dropout'])
    model.load_state_dict(state['model'], strict=True)
    return model.to(device).eval(), state


def fit(train, val, task, folder, settings, contract, device, baseline, *,
        resume=False, log=None, stop_after=None):
    set_global_seed(settings.seed)
    meta = {'stage': STAGE, 'task': task, 'contract': contract, 'settings': asdict(settings)}
    previous = None
    last = folder / 'last.pt'
    if resume and last.exists():
        previous = torch.load(last, map_location='cpu', weights_only=False)
        if any(previous[k] != v for k, v in meta.items()):
            raise ValueError('Resume settings or data differ')
    elif last.exists() or (folder / 'best.pt').exists():
        raise FileExistsError(f'{folder}: existing checkpoint without a matching resume state')

    prior = fit_task_prior(train.inputs, train.labels)
    if not settings.smoke and not math.isclose(
            prior, baseline['model']['prior'].item(), abs_tol=1e-6):
        raise ValueError('v1/v2 prior mismatch on identical training partition')
    supported = np.bincount(train.scenario, minlength=4) > 0
    model = RoutingGate(settings.dropout, prior, supported).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate,
                                  weight_decay=settings.weight_decay)
    x = torch.from_numpy(train.inputs).to(device)
    y = torch.from_numpy(train.labels).to(device)
    bins = bin_edges(train)
    history, bad, best_score = [], 0, -math.inf
    if previous is not None:
        model.load_state_dict(previous['model'])
        optimizer.load_state_dict(previous['optimizer'])
        history, bad, best_score = previous['history'], previous['bad_epochs'], previous['best_score']
        restore_rng(previous['rng'])
    if log:
        log({task: {'train_rows': len(y), 'validation_rows': len(val.labels),
                    'parameters': sum(p.numel() for p in model.parameters()), 'prior': prior}})
    routing = dict(zip(STATS, val.inputs[:, 4:].mean(0, dtype=np.float64).tolist()))
    scenario = val.scenario
    for epoch in range(len(history) + 1, settings.max_epochs + 1):
        if bad >= settings.patience:
            break
        losses = train_epoch(model, optimizer, x, y, settings)
        p, alpha = predict(model, val, device)
        score, scores = selection_score(val, p)
        if score > best_score + settings.min_delta:
            best_score, bad = score, 0
            thresholds = dict(baseline['thresholds'])
            thresholds['gate_v1'] = thresholds.pop('gate')
            thresholds['gate_v2'] = float(select_mcc_threshold(val.labels, p)[0])
            if settings.smoke:
                pj, ps = val.inputs[:, 2:4].T
                thresholds['task_prior'] = float(select_mcc_threshold(
                    val.labels, prior * pj + (1 - prior) * ps)[0])
            atomic_save(dict(meta, model=model.state_dict(), epoch=epoch, score=score,
                             thresholds=thresholds, bins=bins, v1_epoch=baseline['epoch']),
                        folder / 'best.pt')
        else:
            bad += 1
        item = dict(task=task, epoch=epoch, training=losses, score=score, best_score=best_score,
                    bad_epochs=bad, by_scenario=scores, prior=prior, routing=routing,
                    alpha_mean=float(alpha.mean()), alpha_std=float(alpha.std()),
                    alpha_by_scenario={SCENARIOS[i]: float(alpha[scenario == i].mean())
                                       for i in np.unique(scenario)})
        history.append(item)
        print(json.dumps(item), flush=True)
        atomic_save(dict(meta, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         history=history, best_score=best_score, bad_epochs=bad,
                         rng=capture_rng()), last)
        write_json(folder / 'history.json', history)
        if log:
            log({task: item})
        if stop_after and epoch == stop_after:
            return False
    return True
