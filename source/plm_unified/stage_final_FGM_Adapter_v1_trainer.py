"""Independent distillation and gate optimizers with epoch-boundary resume."""
from dataclasses import asdict
import json

import numpy as np
import torch
from torch.nn import functional as F

from .stage_final_checkpoint import atomic_save, capture_rng, restore_rng
from .stage_final_evaluation import autocast_context, write_json
from .stage_final_FGM_Adapter_v1 import ResidualBranch, STAGE
from .stage_final_FGM_Gate_v1 import SCENARIOS
from .stage_final_FGM_Gate_v1_trainer import selection_score
from .trainer import set_global_seed


class Batches:
    """Only numeric features enter the branch. Metadata stays on CPU for scoring."""
    def __init__(self, data, device):
        self.device = device
        self.arrays = [torch.from_numpy(x).to(device) for x in
                       (data.pooled, data.routes, data.joint, data.teacher, data.labels)]

    def batches(self, size, shuffle):
        n = len(self.arrays[0])
        if shuffle:
            for idx in torch.randperm(n, device=self.device).split(size):
                yield tuple(a[idx] for a in self.arrays)
        else:
            for start in range(0, n, size):
                yield tuple(a[start:start + size] for a in self.arrays)


def objective(phase, settings, logits, teacher, labels, weight):
    if phase == 'adapter' and settings.variant != 'E4':
        temp = settings.temperature
        return temp ** 2 * F.binary_cross_entropy_with_logits(
            logits / temp, (teacher / temp).sigmoid())
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    if phase == 'gate':
        loss = loss + settings.regularization * weight.square().mean()
    return loss


def run_epoch(branch, head, batches, phase, settings, precision, optimizer=None):
    """Head weights stay frozen. Its input gradient is needed in both passes."""
    train = optimizer is not None
    branch.eval()
    if train:
        getattr(branch, phase).train()
    total = torch.zeros((), device=batches.device)
    outputs = []
    with torch.set_grad_enabled(train):
        for h, routes, joint, teacher, labels in batches.batches(settings.batch_size, train):
            if train:
                optimizer.zero_grad(set_to_none=True)
            fused, weight, norm = branch(h, routes, joint, unit_gate=phase == 'adapter')
            with autocast_context(batches.device, precision):
                logits = head(fused).squeeze(-1).float()
            loss = objective(phase, settings, logits, teacher, labels, weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'{phase}: non-finite loss')
            if train:
                loss.backward()
                optimizer.step()
            else:
                outputs.append(torch.stack((logits.sigmoid(), weight, norm), dim=1))
            total += loss.detach() * len(labels)
    mean_loss = float(total / len(batches.arrays[0]))
    if train:
        return mean_loss
    values = torch.cat(outputs).cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError('Non-finite validation outputs')
    return mean_loss, *values.T


def scenario_scores(data, probs, *, require_all=True):
    # Gate v1 assigns both_seen outside train/validation. Only the three cold
    # groups may affect early stopping and the regression guard.
    cold = data.scenario != 3
    if cold.all():
        score, groups = selection_score(data, probs)
    else:
        score, groups = selection_score(data.subset(cold), probs[cold])
    if require_all and set(groups) != set(SCENARIOS[:3]):
        raise ValueError('Need positives and negatives in all three cold validation groups')
    return score, groups


def compare(val, probs, baseline, settings):
    score, groups = scenario_scores(val, probs)
    original, by_group = baseline
    changes = {name: value - by_group[name] for name, value in groups.items()}
    safe = min(changes.values()) >= -settings.max_scenario_drop
    return dict(score=score, by_scenario=groups, delta=changes, macro_delta=score-original,
                eligible=safe, enabled=safe and score > original)


def snapshot(module):
    return {key: tensor.detach().cpu().clone() for key, tensor in module.state_dict().items()}


def phase_fit(branch, head, task, phase, folder, train, val, settings, contract, device,
              resume, log, parent_epoch=None):
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(stage=STAGE, task=task, phase=phase, settings=asdict(settings),
                contract=contract, parent_epoch=parent_epoch)
    branch.eval().requires_grad_(False)
    module = getattr(branch, phase)
    module.requires_grad_(True)
    lr = settings.learning_rate if phase == 'adapter' else settings.gate_learning_rate
    optimizer = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=settings.weight_decay)
    last = folder / 'last.pt'
    best, history, bad, patience_rank = None, [], 0, None
    if resume and last.exists():
        state = torch.load(last, map_location='cpu', weights_only=False)
        if any(state[k] != v for k, v in meta.items()):
            raise ValueError(f'{folder}: incompatible training state')
        branch.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        history, best, bad = state['history'], state['best'], state['bad_epochs']
        patience_rank = state.get('patience_rank', best['rank'])
        restore_rng(state['rng'])
    elif any(folder.iterdir()):
        raise FileExistsError(f'{folder}: existing files without matching resume state')
    precision = contract['precision']
    base = scenario_scores(val, val.inputs[:, 2])
    train_batches, val_batches = Batches(train, device), Batches(val, device)
    for epoch in range(len(history) + 1, settings.max_epochs + 1):
        if bad >= settings.patience:
            break
        loss = run_epoch(branch, head, train_batches, phase, settings, precision, optimizer)
        vloss, p, w, norms = run_epoch(branch, head, val_batches, phase, settings, precision)
        comparison = compare(val, p, base, settings)
        # Keep an unconstrained candidate for diagnostics until a safe one exists.
        # Stage 2 always minimizes distillation loss (label BCE for E4).
        rank = (0, -vloss) if phase == 'adapter' else (
            int(comparison['enabled']), comparison['score'])
        # Retain the true optimum. min_delta only controls the patience counter.
        improved = best is None or rank > best['rank']
        if improved:
            best = dict(meta, epoch=epoch, model=snapshot(branch), rank=rank,
                        validation_loss=vloss, **comparison)
        if (patience_rank is None or rank[0] > patience_rank[0] or
                (rank[0] == patience_rank[0] and rank[1] > patience_rank[1] + settings.min_delta)):
            patience_rank, bad = rank, 0
        else:
            bad += 1
        entry = dict(epoch=epoch, loss=loss, validation_loss=vloss, **comparison,
                     best_epoch=best['epoch'], bad_epochs=bad,
                     teacher_mae=float(np.abs(p - val.inputs[:, 3]).mean()),
                     residual_norm=float(norms.mean()), gate_mean=float(w.mean()),
                     gate_std=float(w.std()), gate_p10=float(np.quantile(w, .1)),
                     gate_p90=float(np.quantile(w, .9)))
        history.append(entry)
        atomic_save(dict(meta, model=branch.state_dict(), optimizer=optimizer.state_dict(),
                         history=history, best=best, bad_epochs=bad, patience_rank=patience_rank,
                         rng=capture_rng()), last)
        if improved:
            atomic_save(best, folder / 'best.pt')
        write_json(folder / 'history.json', history)
        print(json.dumps({task: {phase: entry}}), flush=True)
        log({task: {phase: entry}})
    if best is None:
        raise RuntimeError(f'{folder}: no valid epoch')
    # last.pt is authoritative if interrupted between the two atomic saves.
    atomic_save(best, folder / 'best.pt')
    write_json(folder / 'history.json', history)
    branch.load_state_dict(best['model'], strict=True)
    branch.eval().requires_grad_(False)
    return best


def fit_phase(task, phase, folder, data, head, settings, contract, device, resume, log):
    set_global_seed(settings.seed + (task == 'pt') + 2 * (phase == 'gate'))
    branch = ResidualBranch(data.pooled.shape[1], settings).to(device)
    parent_epoch = None
    if phase == 'gate':
        parent = load_state(folder / 'adapter' / 'best.pt', task, settings, contract)
        if parent['phase'] != 'adapter':
            raise ValueError('Expected an Adapter distillation checkpoint')
        branch.load_state_dict(parent['model'], strict=True)
        parent_epoch = parent['epoch']
    train = data.subset(data.partition == 'train')
    val = data.subset(data.partition == 'validation')
    head.requires_grad_(False).eval()
    log({task: {phase: {'train_samples': len(train.labels), 'val_samples': len(val.labels),
                        'parameters': sum(p.numel() for p in getattr(branch, phase).parameters())}}})
    return phase_fit(branch, head, task, phase, folder / phase, train, val, settings,
                     contract, device, resume, log, parent_epoch)


def load_state(path, task, settings, contract):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if (state['stage'] != STAGE or state['task'] != task
            or state['settings'] != asdict(settings) or state['contract'] != contract):
        raise ValueError(f'{path}: wrong experiment, settings, inputs or task')
    return state
