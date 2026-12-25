"""Aligned frozen features, raw logits and Gate v1 partitions for distillation."""
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np
import torch

from .stage_final_data import TASKS, file_sha256, make_loader, move_batch, read_task_records
from .stage_final_evaluation import autocast_context
from .stage_final_FGM_Adapter_v1 import STAGE
from .stage_final_FGM_Gate_v1 import RECEPTOR
from .stage_final_FGM_Gate_v1_data import GateData, FrozenPair
from .stage_final_FGM_Gate_v1_trainer import load_best as load_gate
from .stage_final_FGM_Gate_MOE_v2_data import aligned_parts, digest
from .stage_final_model import forward_batch


@dataclass
class Features(GateData):
    pooled: np.ndarray
    routes: np.ndarray
    joint: np.ndarray
    teacher: np.ndarray
    partition: np.ndarray

    def subset(self, mask):
        return Features(**{k: v[mask] for k, v in vars(self).items()})

    def check(self, ref, parts, dim):
        for field in vars(ref):
            if not np.array_equal(getattr(self, field), getattr(ref, field)):
                raise ValueError(f'Feature cache differs from Gate v1: {field}')
        if not np.array_equal(self.partition, parts):
            raise ValueError('Stale partition in Adapter cache')
        n = len(parts)
        for k, shape in [('pooled', (n, dim)), ('routes', (n, 4)),
                         ('joint', (n,)), ('teacher', (n,))]:
            a = getattr(self, k)
            if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError(f'Invalid {k} feature array, expected {shape} float32')
        if (np.any(self.routes < 0) or
                not np.allclose(self.routes.sum(-1), 1, rtol=0, atol=1e-6)):
            raise ValueError('Invalid Joint routing probabilities')
        probs = torch.from_numpy(np.column_stack((self.joint, self.teacher))).sigmoid().numpy()
        if not np.allclose(probs, ref.inputs[:, 2:4], atol=1e-6, rtol=0):
            raise ValueError('Frozen logits do not reproduce the paired Gate v1 probabilities')


class AdapterData(FrozenPair):
    def __init__(self, paths, device, settings, tasks):
        super().__init__(paths, device, settings.num_workers)
        self.settings = settings
        self.v1 = paths['v1_run_dir']
        info = json.loads((self.v1 / 'config.json').read_text())
        if info['contract'] != self.contract:
            raise ValueError('Gate v1 expert fingerprints, dataset or precision differ')
        for key in ('split_seed', 'validation_fraction'):
            if info['settings'][key] != getattr(settings, key):
                raise ValueError(f'{key} differs from Gate v1')
        self.v1_contract = self.contract
        self.reference_dir = Path(info['paths']['output_root']) / 'prepared' / digest(self.contract)
        self.contract = dict(self.v1_contract, stage=STAGE, version=1,
                             expert_config_sha256=file_sha256(paths['expert_config']),
                             features='joint_pool_routes_raw_logits_v1',
                             split_seed=settings.split_seed,
                             validation_fraction=settings.validation_fraction,
                             baseline={t: {k: file_sha256(self.v1 / t / k)
                                           for k in ('split.csv', 'best.pt')} for t in tasks})
        # One feature cache per expert pair. A PH-only run and a two-task run
        # can share the same PH arrays, regardless of the Gate v1 weights.
        self.feature_contract = {k: v for k, v in self.contract.items() if k != 'baseline'}
        self.cache_dir = paths['output_root'] / 'prepared' / digest(self.feature_contract)

    def baseline(self, task):
        return load_gate(self.v1 / task, task, self.v1_contract, self.device)

    def reference(self, task, path):
        name = f'{path.stem}_{file_sha256(path)}.npz'
        src = self.reference_dir / task / name
        if not src.is_file():
            raise FileNotFoundError(f'Missing aligned Gate v1 reference: {src}')
        with np.load(src, allow_pickle=False) as values:
            ref = GateData(**dict(values))
        split_sha = self.contract['baseline'][task]['split.csv']
        return ref, self.cache_dir / task / split_sha / name

    @torch.inference_mode()
    def extract(self, task, path, ref, parts, validation):
        self._load()
        split = 'test' if validation is not None else 'val'
        rows, _ = read_task_records(path, task, self.config.model, expected_split=split)
        blocked = self.known[task]
        if validation is not None:
            blocked = blocked.union(zip(validation.peptide, validation.receptor))
        receptor = RECEPTOR[task]
        for i, (row, src) in enumerate(zip(rows, ref.source_row, strict=True)):
            peptide, partner = row.key(task)
            if row.key(task) in blocked:
                raise ValueError(f'{path}:{src}: overlapping supervision')
            seen = (peptide in self.seen['peptide'], partner in self.seen[receptor])
            if (row.source_row != src or (row.split_type or path.stem) != ref.split_type[i]
                    or peptide != ref.peptide[i] or partner != ref.receptor[i]
                    or ref.labels[i] != row.labels[TASKS.index(task)]
                    or tuple(ref.inputs[i, :2]) != seen):
                raise ValueError(f'{path}:{src}: rows differ from Gate v1')
        loader = make_loader(rows, task, self.caches, self.config.stage_final)
        tensors = []
        for step, raw in enumerate(loader, 1):
            batch = move_batch(raw, self.device)
            with autocast_context(self.device, self.contract['precision']):
                joint = self.models['joint'](
                    task, batch['peptide_hidden'], batch['peptide_mask'],
                    batch[f'{receptor}_hidden'], batch[f'{receptor}_mask'], return_features=True)
                teacher = forward_batch(self.models['sequential'], task, batch)
            tensors.append(tuple(x.float().cpu() for x in (
                joint.features[task], joint.routing[task], joint.logits[task], teacher.logits[task])))
            if step == 1 or step % 25 == 0 or step == len(loader):
                print(f'{task}/{path.stem}: frozen features {step}/{len(loader)}', flush=True)
                if self.progress:
                    self.progress({task: {'prepare': {'fraction': step / len(loader)}}})
        pooled, routes, joint, teacher = (torch.cat(xs).numpy() for xs in zip(*tensors))
        return Features(**vars(ref), pooled=pooled, routes=routes, joint=joint,
                        teacher=teacher, partition=parts)

    def cached(self, task, path, ref, target, parts, validation=None):
        if target.exists():
            with np.load(target, allow_pickle=False) as arrays:
                result = Features(**dict(arrays))
            result.check(ref, parts, self.config.model.model_dim)
            return result
        result = self.extract(task, path, ref, parts, validation)
        result.check(ref, parts, self.config.model.model_dim)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(f'.{os.getpid()}.tmp.npz')
        try:
            np.savez_compressed(temp, **vars(result))
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
        return result

    def development(self, task):
        path = self.root / task.upper() / 'val.csv'
        ref, target = self.reference(task, path)
        parts, report = aligned_parts(self.v1 / task / 'split.csv', ref, task, self.settings)
        return self.cached(task, path, ref, target, parts), report

    def benchmarks(self, task):
        root = self.root / task.upper()
        validation, _ = self.reference(task, root / 'val.csv')
        paths = sorted((root / 'benchmarks').glob('test_*.csv'))
        if not paths:
            raise FileNotFoundError(f'No {task} benchmarks')
        for path in paths:
            ref, target = self.reference(task, path)
            parts = np.full(len(ref.labels), 'test')
            yield path.stem, self.cached(task, path, ref, target, parts, validation)
