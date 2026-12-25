"""Per-task training, epoch checkpoints and holdout-only selection."""
from dataclasses import asdict
import csv
import json

import numpy as np
import torch
from torch.nn import functional as F

from .stage_MOE_checkpoint import atomic_save, capture_rng, restore_rng
from .stage_MOE_data import ENTITIES
from .stage_MOE_evaluation import write_json
from .stage8_evaluation import select_mcc_threshold
from .trainer import set_global_seed
from .stage_MOE_Gate_v1 import STAGE, SampleGate, fit_prior, supported_scenarios
from .stage_MOE_Gate_v1_report import predict, ranking, selection, report


def partitions(rows, task, folder):
    folder.mkdir(parents=True, exist_ok=True)
    names = ENTITIES[task]
    codes = np.array([format(i, f'0{len(names)}b') for i in range(2**len(names))])[rows.scenario]
    stats = {}
    for part in np.unique(rows.part):
        mask = rows.part == part
        stats[str(part)] = dict(rows=int(mask.sum()), positives=int(rows.y[mask].sum()),
            by_scenario={str(k): int(n) for k, n in zip(*np.unique(codes[mask], return_counts=True))},
            cold_entities={e: len(set(rows.keys[mask & ~rows.flags[:, i], i]))
                           for i, e in enumerate(names)})
    write_json(folder / 'split.json', stats)
    with (folder / 'split.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source_row', 'split_type', 'seen_mask', 'gate_partition'])
        writer.writerows(zip(rows.source_row, rows.split_type, codes, rows.part))
    train, val = (rows.take(rows.part == p) for p in ('train', 'validation'))
    if any(len(np.unique(d.y)) != 2 for d in (train, val)):
        raise ValueError(f'{task} needs both classes in both partitions')
    return train, val


def train_epoch(model, optimizer, x, y, cfg):
    model.train()
    total = torch.zeros(2, device=x.device)
    for idx in torch.randperm(len(x), device=x.device).split(cfg.batch_size):
        optimizer.zero_grad(set_to_none=True)
        p, alpha = model(x[idx])
        bce = F.binary_cross_entropy(p.clamp(1e-7, 1-1e-7), y[idx])
        penalty = (alpha - model.prior).square().mean()
        (bce + cfg.regularization * penalty).backward()
        optimizer.step()
        total += torch.stack((bce.detach(), penalty.detach())) * len(idx)
    bce, penalty = (total / len(x)).tolist()
    return dict(bce=bce, penalty=penalty, loss=bce + cfg.regularization * penalty)


def load_best(folder, task, contract, device):
    ckpt = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
    if (ckpt['stage'], ckpt['task'], ckpt['contract']) != (STAGE, task, contract):
        raise ValueError('Checkpoint task, expert or data mismatch')
    model = SampleGate(task, dropout=ckpt['settings']['dropout'])
    model.load_state_dict(ckpt['model'], strict=True)
    return model.to(device).eval(), ckpt


def fit(rows, task, folder, cfg, contract, device, log, resume=False, stop_after=None):
    set_global_seed(cfg.seed)
    meta = dict(stage=STAGE, task=task, settings=asdict(cfg), contract=contract)
    last = folder / 'last.pt'
    train, val = partitions(rows, task, folder)
    prior = fit_prior(train.prob, train.y)
    supported = supported_scenarios(train.flags, train.y)
    if not supported.any():
        raise ValueError('No trainable two-class scenario')
    model = SampleGate(task, cfg.dropout, prior, supported).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                  weight_decay=cfg.weight_decay)
    x, y = train.tensor(device), torch.from_numpy(train.y).to(device)
    history, best, bad = [], None, 0
    if resume and last.exists():
        state = torch.load(last, map_location='cpu', weights_only=False)
        if any(state[key] != value for key, value in meta.items()):
            raise ValueError('Resume configuration or data mismatch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history, best, bad = state['history'], state['best'], state['bad_epochs']
        restore_rng(state['rng'])
    log({task: {'train_rows': len(train.y), 'validation_rows': len(val.y), 'prior': prior,
                'parameters': sum(p.numel() for p in model.parameters())}})
    for epoch in range(len(history) + 1, cfg.max_epochs + 1):
        if bad >= cfg.patience or (stop_after and epoch > stop_after):
            break
        train_metrics = train_epoch(model, optimizer, x, y, cfg)
        pred, alpha = predict(model, val, device)
        score, groups = selection(val, pred['gate'], alpha)
        if best is None or score > best['score'] + cfg.min_delta:
            best = dict(meta, epoch=epoch, score=score,
                        model={k: v.detach().cpu().clone() for k,v in model.state_dict().items()})
            bad = 0
        else:
            bad += 1
        entry = dict(epoch=epoch, train=train_metrics, lr=optimizer.param_groups[0]['lr'],
                     validation=ranking(val.y, pred['gate']), score=score, best_score=best['score'],
                     best_epoch=best['epoch'], bad_epochs=bad, alpha_mean=float(alpha.mean()),
                     alpha_std=float(alpha.std()), by_scenario=groups)
        history.append(entry)
        atomic_save(dict(meta, history=history, best=best, bad_epochs=bad, model=model.state_dict(),
                         optimizer=optimizer.state_dict(), rng=capture_rng()), last)
        write_json(folder / 'history.json', history)
        print(task, json.dumps({k: v for k,v in entry.items() if k != 'by_scenario'}), flush=True)
        log({task: entry})
    if stop_after and len(history) < cfg.max_epochs and bad < cfg.patience:
        return False
    model.load_state_dict(best['model'])
    pred, _ = predict(model, val, device)
    best['thresholds'] = {k: float(select_mcc_threshold(val.y, p)[0]) for k, p in pred.items()}
    atomic_save(best, folder / 'best.pt')
    model, ckpt = load_best(folder, task, contract, device)
    result = report(folder / 'validation', task, val, model, ckpt, device)
    log({task: {'completed': 1, 'selected': result['all'], 'thresholds': best['thresholds']}})
    print(f"{task} best epoch {best['epoch']} validation {result['all']['gate']}", flush=True)
    return True
