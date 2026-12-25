"""Extract both frozen routers in the same forwards as the aligned v1 probabilities."""
from dataclasses import dataclass
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from .stage_final_data import TASKS, file_sha256, make_loader, move_batch, read_task_records
from .stage_final_evaluation import autocast_context, write_json
from .stage_final_model import forward_batch
from .stage_final_FGM_Gate_v1 import RECEPTOR, SCENARIOS
from .stage_final_FGM_Gate_v1_data import FrozenPair, GateData, grouped_split
from .stage_final_FGM_Gate_v1_trainer import load_best as load_v1
from .stage_final_FGM_Gate_MOE_v2 import (
    FEATURES, MODES, SMOKE_LIMITS, STAGE, routing_statistics)


@dataclass
class RoutedData(GateData):
    routes: np.ndarray

    def subset(self, mask):
        return RoutedData(**{k: v[mask] for k, v in vars(self).items()})


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def check_alignment(data, ref):
    n = len(ref.labels)
    if (data.inputs.shape != (n, 8) or data.routes.shape != (n, 2, 4)
            or not np.isfinite(data.inputs).all() or not np.isin(data.labels, [0, 1]).all()
            or np.any((data.inputs < 0) | (data.inputs > 1))):
        raise ValueError('Invalid v2 cache shape or values')
    for key in ('labels', 'peptide', 'receptor', 'source_row', 'split_type'):
        if not np.array_equal(getattr(data, key), getattr(ref, key)):
            raise ValueError(f'v1/v2 {key} mismatch')
    if not np.array_equal(data.inputs[:, :2], ref.inputs[:, :2]):
        raise ValueError('v1/v2 cold entity flags differ')
    error = np.abs(data.inputs[:, 2:4] - ref.inputs[:, 2:4])
    if not np.isfinite(error).all() or error.max() > 1e-6:
        raise ValueError(f'v1/v2 frozen probabilities differ, maximum error {error.max():.8g}')
    if not np.allclose(data.inputs[:, 4:], routing_statistics(data.routes), atol=1e-7, rtol=0):
        raise ValueError('Cached routing statistics differ from raw weights')
    return float(error.max())


def aligned_parts(path, ref, task, settings):
    """Check every saved assignment, including purged edges, before subsampling."""
    expected, report = grouped_split(ref, task, settings.validation_fraction, settings.split_seed)
    names = np.asarray(SCENARIOS)[ref.scenario]
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        for row, src, kind, name, part in zip(reader, ref.source_row, ref.split_type,
                                              names, expected, strict=True):
            if (int(row['source_row']), row['split_type'], row['scenario'],
                    row['gate_partition']) != (src, kind, name, part):
                raise ValueError(f'{task} v1 partition mismatch at source row {src}')
    return expected, report


def smoke_indices(data, parts, seed):
    """Stratify each saved partition by scenario and class before expert inference."""
    rng = np.random.default_rng(seed)
    strata = 2 * data.scenario + data.labels.astype(int)
    selected = []
    for part, limit in SMOKE_LIMITS.items():
        ix = np.flatnonzero(parts == part)
        groups = [rng.permutation(ix[strata[ix] == k]) for k in np.unique(strata[ix])]
        if not groups:
            raise ValueError(f'No {part} rows')
        # Interleaving covers small groups and redistributes unused quota.
        order = np.concatenate([np.arange(len(g)) for g in groups]).argsort(kind='stable')
        selected.extend(np.concatenate(groups)[order[:limit]])
    return np.sort(selected)


def save_split(folder, data, parts, report, smoke):
    summary = {}
    for name in np.unique(parts):
        mask = parts == name
        summary[str(name)] = dict(rows=int(mask.sum()), positives=int(data.labels[mask].sum()),
            scenarios=dict(zip(SCENARIOS, np.bincount(data.scenario[mask], minlength=4).tolist())))
    write_json(folder / 'split.json', {'smoke': smoke, 'used': summary, 'original_v1': report})
    with (folder / 'split.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source_row', 'split_type', 'scenario', 'gate_partition'])
        writer.writerows(zip(data.source_row, data.split_type, np.asarray(SCENARIOS)[data.scenario], parts))


class RoutedPair(FrozenPair):
    def __init__(self, paths, device, settings, tasks):
        super().__init__(paths, device, settings.num_workers)
        self.settings = settings
        self.v1_dir = paths['v1_run_dir']
        baseline = json.loads((self.v1_dir / 'config.json').read_text())
        if baseline['contract'] != self.contract:
            raise ValueError('v1 frozen experts, data or precision mismatch')
        for key in ('split_seed', 'validation_fraction'):
            if baseline['settings'][key] != getattr(settings, key):
                raise ValueError(f'v1 {key} mismatch')
        self.v1_contract = self.contract
        self.v1_cache = Path(baseline['paths']['output_root']) / 'prepared' / digest(self.v1_contract)
        self.contract = dict(self.v1_contract, stage=STAGE, version=2, features=list(FEATURES),
                             routing='joint,seq: shared[0:2], private[2:4], entropy/log(4)',
                             limits=SMOKE_LIMITS if settings.smoke else None,
                             split_seed=settings.split_seed, baseline={})
        for t in tasks:
            self.contract['baseline'][t] = {
                k: file_sha256(self.v1_dir / t / k) for k in ('split.csv', 'best.pt')}
        self.cache_dir = paths['output_root'] / 'prepared' / digest(self.contract)

    def baseline(self, task):
        return load_v1(self.v1_dir / task, task, self.v1_contract, self.device)

    def reference(self, task, path):
        target = self.v1_cache / task / f'{path.stem}_{file_sha256(path)}.npz'
        if not target.is_file():
            raise FileNotFoundError(f'Missing matching v1 reference cache: {target}')
        with np.load(target, allow_pickle=False) as arrays:
            return GateData(**dict(arrays)), target

    @torch.inference_mode()
    def infer_routes(self, task, path, split, indices, validation=None):
        self._load()
        rows, _ = read_task_records(path, task, self.config.model, expected_split=split)
        blocked = self.known[task]
        if validation is not None:
            blocked = blocked.union(zip(validation.peptide, validation.receptor))
        if any(row.key(task) in blocked for row in rows):
            raise ValueError(f'{path}: overlap with supervised training or Gate development')
        if indices is not None:
            rows = [rows[i] for i in indices]
        loader = make_loader(rows, task, self.caches, self.config.stage_final)
        probabilities, routes = [], []
        for index, batch in enumerate(loader, 1):
            batch = move_batch(batch, self.device)
            with autocast_context(self.device, self.contract['precision']):
                outputs = [forward_batch(self.models[m], task, batch) for m in MODES]
            probabilities.append(torch.stack([o.logits[task] for o in outputs], 1)
                                 .float().sigmoid().cpu().numpy())
            routes.append(torch.stack([o.routing[task] for o in outputs], 1).float().cpu().numpy())
            if index == 1 or index % 25 == 0 or index == len(loader):
                print(f'{task} paired inference {index}/{len(loader)}', flush=True)
                if self.progress:
                    self.progress({task: {'prepare': {'fraction': index / len(loader)}}})
        receptor = RECEPTOR[task]
        peptide = np.array([r.peptide for r in rows])
        partner = np.array([getattr(r, receptor) for r in rows])
        raw = np.concatenate(routes)
        x = np.column_stack(([p in self.seen['peptide'] for p in peptide],
                             [r in self.seen[receptor] for r in partner],
                             np.concatenate(probabilities), routing_statistics(raw))).astype(np.float32)
        return RoutedData(x, np.array([r.labels[TASKS.index(task)] for r in rows], dtype=np.float32),
                          peptide, partner, np.array([r.source_row for r in rows]),
                          np.array([r.split_type or path.stem for r in rows]), raw)

    def paired(self, task, path, ref, cache, indices=None, validation=None):
        target = self.cache_dir / task / cache.name
        if target.exists():
            print(f'Reusing {target}', flush=True)
            with np.load(target, allow_pickle=False) as arrays:
                data = RoutedData(**dict(arrays))
            check_alignment(data, ref)
            return data
        split = 'test' if validation is not None else 'val'
        data = self.infer_routes(task, path, split, indices, validation)
        error = check_alignment(data, ref)
        print(f'{task} {len(ref.labels)} aligned rows, max probability error={error:g}', flush=True)
        target.parent.mkdir(exist_ok=True, parents=True)
        tmp = target.with_suffix(f'.{os.getpid()}.tmp.npz')
        try:
            np.savez_compressed(tmp, **vars(data))
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        return data

    def development(self, task):
        path = self.root / task.upper() / 'val.csv'
        ref, cache = self.reference(task, path)
        parts, report = aligned_parts(self.v1_dir / task / 'split.csv', ref, task, self.settings)
        indices = None
        if self.settings.smoke:
            indices = smoke_indices(ref, parts, self.settings.split_seed)
            ref, parts = ref.subset(indices), parts[indices]
        data = self.paired(task, path, ref, cache, indices)
        return data, parts, report

    def benchmarks(self, task):
        if self.settings.smoke:
            raise ValueError('Smoke runs cannot evaluate benchmark data')
        root = self.root / task.upper()
        val, _ = self.reference(task, root / 'val.csv')
        paths = sorted((root / 'benchmarks').glob('test_*.csv'))
        if not paths:
            raise FileNotFoundError(f'No benchmarks for {task}')
        for path in paths:
            ref, cache = self.reference(task, path)
            yield path.stem, self.paired(task, path, ref, cache, validation=val)
