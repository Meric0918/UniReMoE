"""Paired frozen-expert inference and entity-grouped Gate development data."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from .stage_final_FGM_config import load_stage_final_FGM_config
from .stage_final_FGM_model import StageFinalFGMBindingModel
from .stage_final_FGM_Gate_v1 import RECEPTOR, SCENARIOS, STAGE
from .stage_final_checkpoint import load_checkpoint
from .stage_final_data import (TASKS, collect_sequences, file_sha256, make_loader,
                               move_batch, open_caches, read_task_records)
from .stage_final_evaluation import autocast_context
from .stage_final_model import forward_batch


@dataclass
class GateData:
    inputs: np.ndarray
    labels: np.ndarray
    peptide: np.ndarray
    receptor: np.ndarray
    source_row: np.ndarray
    split_type: np.ndarray

    @property
    def scenario(self):
        return (2 * self.inputs[:, 0] + self.inputs[:, 1]).astype(np.int64)

    def subset(self, mask):
        return GateData(**{key: value[mask] for key, value in vars(self).items()})


def grouped_split(data, task, fraction, seed):
    """Hold out whole cold entities. Purge training edges crossing the holdout."""
    cold_p, cold_r = (data.inputs[:, :2] == 0).T
    # For dual-cold examples, group on the less numerous cold entity type.
    primary_p = cold_p if task == 'pt' else cold_p & ~cold_r
    scenario = data.scenario
    rng = np.random.default_rng(seed)
    val = np.zeros(len(scenario), dtype=bool)
    for mask, entity in ((primary_p, data.peptide), (~primary_p & cold_r, data.receptor)):
        if not mask.any():
            continue
        groups, ids = np.unique(entity[mask], return_inverse=True)
        if len(groups) < 2:
            raise ValueError(f'{task}: need at least two independent cold groups')
        # Group sizes are very uneven. Select solely by row coverage, never by
        # validation labels, predictions, or the downstream Gate score.
        counts = np.zeros((len(groups), 4), dtype=np.int64)
        np.add.at(counts, (ids, scenario[mask]), 1)
        totals = counts.sum(axis=0)
        size = min(len(groups) - 1, max(1, round(fraction * len(groups))))
        best = float('inf')
        for _ in range(64):
            selected = rng.choice(len(groups), size=size, replace=False)
            error = np.abs(counts[selected].sum(axis=0) - fraction * totals)
            cost = (error / np.maximum(totals, 1)).sum()
            if cost < best:
                best, chosen = cost, selected
        val[mask] = np.isin(ids, chosen)

    # A second cold entity can connect rows in otherwise disjoint groups.
    train = ~val & (cold_p | cold_r)
    for values, cold in ((data.peptide, cold_p), (data.receptor, cold_r)):
        held = set(values[val & cold])
        train &= ~np.fromiter((v in held for v in values), dtype=bool, count=len(val))
    if any(len(np.unique(data.labels[m])) < 2 for m in (train, val)):
        raise ValueError(f'{task}: grouped split needs both classes in train and validation')
    parts = np.full(len(val), 'purged', dtype='<U10')
    parts[train], parts[val] = 'train', 'validation'
    parts[scenario == 3] = 'both_seen'
    report = {}
    for part in np.unique(parts):
        mask = parts == part
        report[str(part)] = {
            'rows': int(mask.sum()), 'positives': int(data.labels[mask].sum()),
            'cold_peptides': len(set(data.peptide[mask & cold_p])),
            'cold_receptors': len(set(data.receptor[mask & cold_r])),
            'scenarios': dict(zip(SCENARIOS, np.bincount(scenario[mask], minlength=4).tolist()))}
    return parts, report


class FrozenPair:
    """Cache the two expert probabilities in a single, row-aligned table."""

    def __init__(self, paths, device, workers):
        self.config = load_stage_final_FGM_config(paths['expert_config'])
        self.root = self.config.paths.data_root
        settings = self.config.stage_final
        settings.num_workers = workers
        if settings.limit_eval_samples is not None:
            raise ValueError('Gate requires the complete expert validation set')
        self.progress = None
        self.device = device
        self.paths = paths
        self.models, self.caches, self.seen = {}, {}, None
        self.known = {t: set() for t in RECEPTOR}
        # Only train/val inputs participate in preparation and model selection.
        files = {f'{t}/{s}': file_sha256(self.root / t.upper() / f'{s}.csv')
                 for s in ('train', 'val') for t in TASKS}
        self.contract = {'stage': STAGE, 'version': 1, 'files': files,
                         'precision': settings.mixed_precision if device.type == 'cuda' else 'none'}
        for mode in ('joint', 'sequential'):
            path = paths[mode]
            audit = json.loads((path.parent / 'audit.json').read_text())
            if any(audit['files'][k]['sha256'] != sha for k, sha in files.items()):
                raise ValueError(f'{mode}: train/val snapshot differs from expert audit')
            self.contract[mode] = dict(sha256=file_sha256(path),
                                       fingerprint=audit['dataset_fingerprint'])
        key = hashlib.sha256(json.dumps(self.contract, sort_keys=True).encode()).hexdigest()
        self.cache_dir = paths['output_root'] / 'prepared' / key

    def close(self):
        for cache in self.caches.values():
            cache.close()
        self.caches.clear()
        self.models.clear()

    def _load(self):
        if self.models:
            return
        self.caches = open_caches(self.config)
        for mode in ('joint', 'sequential'):
            ckpt = load_checkpoint(self.paths[mode], config=self.config, role='best')
            if (ckpt['training_mode'] != mode or ckpt['data_fingerprint'] !=
                    self.contract[mode]['fingerprint']):
                raise ValueError(f'{mode}: wrong training mode or data snapshot')
            for entity, cache in self.caches.items():
                expected = ckpt['encoders'][entity]['checkpoint_fingerprint']
                if expected != cache.manifest['model']['checkpoint_fingerprint']:
                    raise ValueError(f'{mode}: mismatched {entity} embedding cache')
            model = StageFinalFGMBindingModel(self.config)
            model.load_state_dict(ckpt['model'], strict=True)
            model.temperature = ckpt['temperature']
            self.models[mode] = model.requires_grad_(False).eval().to(self.device)
        training = {}
        for task in TASKS:
            training[task], _ = read_task_records(self.root / task.upper() / 'train.csv',
                                                  task, self.config.model, expected_split='train')
        self.seen = collect_sequences({'train': training})
        for task in RECEPTOR:
            for source in (task, 'pht'):
                self.known[task].update(r.key(task) for r in training[source]
                                        if r.masks[TASKS.index(task)])

    @torch.inference_mode()
    def _infer(self, task, path, split):
        self._load()
        rows, _ = read_task_records(path, task, self.config.model, expected_split=split)
        blocked = self.known[task]
        if split == 'test':
            validation = self.validation(task)
            blocked = blocked.union(zip(validation.peptide, validation.receptor))
        if any(row.key(task) in blocked for row in rows):
            raise ValueError(f'{path}: overlaps supervised training or Gate development pairs')
        receptor = RECEPTOR[task]
        loader = make_loader(rows, task, self.caches, self.config.stage_final)
        probabilities = []
        for index, batch in enumerate(loader, 1):
            batch = move_batch(batch, self.device)
            with autocast_context(self.device, self.contract['precision']):
                logits = [forward_batch(self.models[m], task, batch).logits[task]
                          for m in ('joint', 'sequential')]
            probabilities.append(torch.stack(logits, dim=1).float().sigmoid().cpu().numpy())
            if index == 1 or index % 25 == 0 or index == len(loader):
                print(f'{task} expert inference {index}/{len(loader)}', flush=True)
                if self.progress is not None:
                    self.progress({task: {'prepare': {'batch': index, 'batches': len(loader),
                                                      'fraction': index / len(loader)}}})
        probs = np.concatenate(probabilities)
        if probs.shape != (len(rows), 2) or not np.isfinite(probs).all():
            raise ValueError(f'{path}: invalid frozen expert probabilities')
        peptide = np.array([r.peptide for r in rows])
        partner = np.array([getattr(r, receptor) for r in rows])
        inputs = np.column_stack(([p in self.seen['peptide'] for p in peptide],
                                  [r in self.seen[receptor] for r in partner], probs)).astype('float32')
        return GateData(inputs, np.array([r.labels[TASKS.index(task)] for r in rows], dtype='float32'),
                        peptide, partner, np.array([r.source_row for r in rows]),
                        np.array([r.split_type or path.stem for r in rows]))

    def _get(self, task, path, split):
        target = self.cache_dir / task / f'{path.stem}_{file_sha256(path)}.npz'
        if target.exists():
            print(f'Reusing {target}', flush=True)
            with np.load(target, allow_pickle=False) as arrays:
                return GateData(**dict(arrays))
        print(f'Frozen Joint + Sequential inference: {path}', flush=True)
        data = self._infer(task, path, split)
        target.parent.mkdir(exist_ok=True, parents=True)
        temporary = target.with_suffix(f'.{os.getpid()}.tmp.npz')
        try:
            np.savez_compressed(temporary, **vars(data))
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return data

    def validation(self, task):
        return self._get(task, self.root / task.upper() / 'val.csv', 'val')

    def benchmarks(self, task):
        paths = sorted((self.root / task.upper() / 'benchmarks').glob('test_*.csv'))
        if not paths:
            raise FileNotFoundError(f'No benchmarks for {task}')
        for path in paths:
            yield path.stem, self._get(task, path, 'test')
