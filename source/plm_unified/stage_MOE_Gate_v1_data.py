"""Common frozen inference and entity-disjoint Gate partitions."""
from dataclasses import dataclass
import hashlib
import json
import os

import numpy as np
import torch

from .stage_MOE_data import (ENTITIES, TASKS, cache_identity, file_sha256, make_loader,
                             move_batch, open_caches, read_task_records)
from .stage_MOE_evaluation import autocast_context, write_json
from .stage_MOE_model import forward_batch
from .stage_MOE_consis_checkpoint import load_checkpoint as load_consis
from .stage_MOE_consis_config import load_stage_MOE_consis_config
from .stage_MOE_consis_model import StageMOEConsisBindingModel
from .stage_MOE_PT_checkpoint import load_checkpoint as load_pt
from .stage_MOE_PT_config import load_stage_MOE_PT_config
from .stage_MOE_PT_model import StageMOEPTBindingModel
from .stage_MOE_Gate_v1 import STAGE, EXPERTS, scenario_ids


@dataclass
class Rows:
    keys: np.ndarray
    source_row: np.ndarray
    split_type: np.ndarray
    flags: np.ndarray
    y: np.ndarray
    part: np.ndarray
    prob: np.ndarray

    def take(self, mask):
        return Rows(**{k: v[mask] for k, v in vars(self).items()})

    def tensor(self, device):
        return torch.as_tensor(np.column_stack((self.flags, self.prob)), device=device,
                               dtype=torch.float32)

    @property
    def scenario(self):
        return scenario_ids(self.flags)


def group_split(task, keys, flags, settings):
    """Select groups by row coverage, then purge train edges crossing the holdout."""
    rng = np.random.default_rng(settings.split_seed)
    fraction = settings.validation_fraction
    priority = {'ph': (1, 0), 'pt': (0, 1), 'pht': (1, 0, 2)}[task]
    ids = scenario_ids(flags)
    available = np.ones(len(keys), dtype=bool)
    val = np.zeros(len(keys), dtype=bool)
    for i in priority:
        primary = available & ~flags[:, i]
        available[primary] = False
        if not primary.any():
            continue
        groups, inverse = np.unique(keys[primary, i], return_inverse=True)
        if len(groups) == 1:
            continue
        counts = np.zeros((len(groups), 2**flags.shape[1]), dtype=int)
        np.add.at(counts, (inverse, ids[primary]), 1)
        totals = counts.sum(0)
        num = max(1, min(len(groups) - 1, round(len(groups) * fraction)))
        cost = np.inf
        for _ in range(64):
            choice = rng.choice(len(groups), num, replace=False)
            error = np.abs(counts[choice].sum(0) - totals * fraction)
            score = (error / np.maximum(totals, 1)).sum()
            if score < cost:
                cost, hold = score, choice
        val[primary] = np.isin(inverse, hold)
    train = ~val & ~available
    for i in range(keys.shape[1]):
        held = set(keys[val & ~flags[:, i], i])
        train &= ~np.fromiter((v in held for v in keys[:, i]), bool, len(keys))
        if held.intersection(keys[train, i]):
            raise ValueError('Unseen entity crosses Gate partitions')
    part = np.full(len(keys), 'purged', dtype='<U10')
    part[available], part[val], part[train] = 'all_seen', 'validation', 'train'
    return part


def smoke_indices(part, flags, y, seed):
    rng = np.random.default_rng(seed)
    strata = scenario_ids(flags) * 2 + y
    selected = []
    for group, cap in [('train', 1024), ('validation', 384)]:
        mask = part == group
        for key in np.unique(strata[mask]):
            idx = np.flatnonzero(mask & (strata == key))
            n = min(len(idx), max(4, round(cap * len(idx) / mask.sum())))
            selected.extend(rng.choice(idx, n, replace=False))
    return np.sort(selected)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


class ExpertPair:
    def __init__(self, paths, cfg, device, log):
        self.cfg, self.device, self.log = cfg, device, log
        self.root = paths['dataset']
        self.models, self.caches = [], {}
        self.seen, self.supervised = None, None
        self.roots = {}
        self.contract = dict(version=1, stage=STAGE, smoke=cfg.smoke, split_seed=cfg.split_seed,
                             fraction=cfg.validation_fraction, precision='bf16' if device.type == 'cuda' else 'none')
        specs = [(load_stage_MOE_consis_config, load_consis, StageMOEConsisBindingModel),
                 (load_stage_MOE_PT_config, load_pt, StageMOEPTBindingModel)]
        self.validation_hashes = {t: file_sha256(self.root / t.upper() / 'val.csv') for t in TASKS}
        self.contract['validation'] = self.validation_hashes
        for name, (configure, load, model_type) in zip(EXPERTS, specs):
            path = paths[name]
            config = configure(path.parent / 'config.json')
            ckpt = load(path, config=config, role='best')
            audit = json.loads((path.parent / 'audit.json').read_text())
            if ckpt['training_mode'] != 'sequential' or ckpt['data_fingerprint'] != audit['dataset_fingerprint']:
                raise ValueError(f'{name}: expected Sequential checkpoint and matching audit')
            root = config.paths.data_root
            self.roots[name] = root
            for task in TASKS:
                for split in ('train', 'val'):
                    sha = file_sha256(root / task.upper() / f'{split}.csv')
                    if (audit['files'][f'{task}/{split}']['sha256'] != sha or
                            (split == 'val' and sha != self.validation_hashes[task])):
                        raise ValueError(f'{name} snapshot mismatch for {task}/{split}')
            if name == 'consis':
                self.config = config
                self.inference = config.stage_MOE_consis
                self.inference.num_workers = cfg.num_workers
                self.inference.limit_eval_samples = None
                if cfg.smoke:
                    self.inference.eval_batch_size = 64
                self.cache_ids = ckpt['contract']['cache_fingerprints']
            elif config.model != self.config.model or self.cache_ids != ckpt['contract']['cache_fingerprints']:
                raise ValueError('Experts need identical PLM features and cache identities')
            if ckpt['contract']['training'].get('limit_train_samples') is not None:
                raise ValueError('Sample-limited expert is unsupported')
            self.contract[name] = dict(sha256=file_sha256(path), architecture=ckpt['architecture'],
                                       epoch=ckpt['epoch'], fingerprint=ckpt['data_fingerprint'])
            model = model_type(config)
            model.load_state_dict(ckpt['model'], strict=True)
            model.temperature = ckpt['temperature']
            self.models.append(model.requires_grad_(False).eval())
        self.cache_dir = paths['output_root'] / 'prepared' / digest(self.contract)
        write_json(self.cache_dir / 'contract.json', self.contract)

    def close(self):
        for cache in self.caches.values():
            cache.close()
        self.caches.clear()
        self.models.clear()

    def _index_training(self):
        # Only Consis used projected pair labels. Both experts saw their own triplets.
        self.seen = {e: set() for e in ENTITIES['pht']}
        self.supervised = {t: set() for t in TASKS}
        visited = set()
        for mode, root in self.roots.items():
            for t in TASKS:
                path = root / t.upper() / 'train.csv'
                key = (t, file_sha256(path))
                if key in visited:
                    continue
                visited.add(key)
                records, _ = read_task_records(path, t, self.config.model, expected_split='train')
                for r in records:
                    for e in ENTITIES[t]:
                        self.seen[e].add(getattr(r, e))
                    self.supervised[t].add(r.key(t))
                    if mode == 'consis' and t == 'pht':
                        self.supervised['ph'].add(r.key('ph'))
                        self.supervised['pt'].add(r.key('pt'))
                del records

    @torch.inference_mode()
    def _infer(self, task, records, name):
        if not self.caches:
            self.caches = open_caches(self.config)
            if cache_identity(self.caches) != self.cache_ids:
                raise ValueError('PLM cache does not match expert training')
            for model in self.models:
                model.to(self.device)
                if model.training or any(p.requires_grad for p in model.parameters()):
                    raise RuntimeError('Expected frozen experts in evaluation mode')
        loader = make_loader(records, task, self.caches, self.inference)
        offset, prob = 0, []
        for step, batch in enumerate(loader, 1):
            rows = batch['records']
            if any(r.source_row != records[offset+i].source_row for i, r in enumerate(rows)):
                raise ValueError('Loader changed sample order')
            offset += len(rows)
            batch = move_batch(batch, self.device)
            with autocast_context(self.device, self.contract['precision']):
                logits = [forward_batch(m, task, batch).logits[task] for m in self.models]
            prob.append(torch.stack(logits, 1).float().sigmoid().cpu().numpy())
            if step == 1 or step % 50 == 0 or step == len(loader):
                print(f'{task}/{name} frozen inference {step}/{len(loader)}', flush=True)
                self.log({task: {name: {'inference_fraction': step / len(loader)}}})
        return np.concatenate(prob)

    def get(self, task, path=None):
        testing = path is not None
        if testing and self.cfg.smoke:
            raise ValueError('Smoke checkpoints cannot run benchmarks')
        path = path or self.root / task.upper() / 'val.csv'
        sha = file_sha256(path)
        if not testing and sha != self.validation_hashes[task]:
            raise ValueError('Validation file changed during preparation')
        target = self.cache_dir / task / f'{path.stem}_{sha}.npz'
        if target.exists():
            with np.load(target, allow_pickle=False) as data:
                rows = Rows(**dict(data))
        else:
            if self.seen is None:
                self._index_training()
            records, audit = read_task_records(path, task, self.config.model,
                                               expected_split='test' if testing else 'val')
            if any(r.key(task) in self.supervised[task] for r in records):
                raise ValueError(f'Training supervision overlaps {path}')
            if testing:
                val = self.get(task)
                blocked = set(map(tuple, val.keys))
                if any(r.key(task) in blocked for r in records):
                    raise ValueError(f'Gate development overlap with {path}')
            keys = np.array([r.key(task) for r in records])
            flags = np.column_stack([[v in self.seen[e] for v in keys[:, i]]
                                     for i, e in enumerate(ENTITIES[task])])
            y = np.array([r.labels[TASKS.index(task)] for r in records], dtype=np.float32)
            part = (np.full(len(records), 'test') if testing else
                    group_split(task, keys, flags, self.cfg))
            if self.cfg.smoke:
                indices = smoke_indices(part, flags, y, self.cfg.split_seed)
                records = [records[i] for i in indices]
                keys, flags, y, part = keys[indices], flags[indices], y[indices], part[indices]
            rows = Rows(keys, np.array([r.source_row for r in records]),
                        np.array([r.split_type for r in records]), flags, y, part,
                        self._infer(task, records, path.stem))
            write_json(target.with_suffix('.json'), audit)
        if (rows.prob.shape != (len(rows.y), 2) or not np.isfinite(rows.prob).all()
                or np.any((rows.prob < 0) | (rows.prob > 1))):
            raise ValueError(f'Invalid paired probabilities: {target}')
        if not target.exists():
            tmp = target.with_suffix(f'.{os.getpid()}.tmp.npz')
            try:
                np.savez_compressed(tmp, **vars(rows))
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
        return rows
