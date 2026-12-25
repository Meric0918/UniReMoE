"""CLI for frozen-expert preparation, PH/PT Gate fitting and evaluation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import sys

import yaml

_cuda_home = Path(sys.executable).resolve().parent.parent / 'cuda'
if _cuda_home.is_dir():
    os.environ.setdefault('CUDA_HOME', str(_cuda_home))

import torch

from plm_unified.stage_final_FGM_Gate_v1 import GateSettings, RECEPTOR, STAGE
from plm_unified.stage_final_FGM_Gate_v1_data import FrozenPair
from plm_unified.stage_final_FGM_Gate_v1_trainer import (
    development_split, fit, load_best, report_predictions)
from plm_unified.stage_final_evaluation import write_json
from plm_unified.stage_final_tracking import scalar_metrics
from plm_unified.trainer import resolve_device


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'train', 'resume', 'evaluate', 'benchmark'])
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]
                        / 'configs' / f'plm_{STAGE}.yaml')
    parser.add_argument('--tasks', nargs='+', choices=list(RECEPTOR))
    parser.add_argument('--run-dir', type=Path, help='Parent directory of ph/ and pt/ checkpoints')
    parser.add_argument('--swanlab-mode', choices=['online', 'disabled'])
    parser.add_argument('--device')
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--seed', type=int, help='Gate initialization seed; does not change the split')
    args = parser.parse_args()
    if args.action in ('resume', 'evaluate', 'benchmark') and not args.run_dir:
        parser.error(f'{args.action} requires --run-dir')
    if args.seed is not None and args.action != 'train':
        parser.error('--seed applies only to a new train run')
    return args


def start_tracking(folder, metadata, config, resume):
    import swanlab
    info_path = folder / 'swanlab.json'
    old = json.loads(info_path.read_text()) if resume and info_path.exists() else {}
    tasks = '-'.join(metadata['tasks'])
    seed = metadata['settings']['seed']
    run = swanlab.init(
        project=config.project, workspace=config.workspace, mode='online',
        group=STAGE, name=f'{STAGE}-{tasks}-seed{seed}-{folder.name}',
        tags=[STAGE, 'Joint', 'Sequential', *metadata['tasks']], job_type='train',
        config={'stage': STAGE, 'tasks': metadata['tasks'], **metadata['settings'],
                'joint_sha256': metadata['contract']['joint']['sha256'],
                'sequential_sha256': metadata['contract']['sequential']['sha256']},
        log_dir=str(folder / 'swanlog'),
        **({'id': old['run_id'], 'resume': 'must'} if old else {'resume': 'never'}))
    write_json(info_path, {'mode': 'online', 'project': config.project,
                           'run_id': run.id, 'url': run.url})
    print(f'SwanLab: {run.url}', flush=True)
    return run


def main():
    args = parse_args()
    raw = yaml.safe_load(args.config.read_text())
    paths = {key: (args.config.resolve().parent / Path(value).expanduser()).resolve()
             for key, value in raw['paths'].items()}
    settings = GateSettings(**raw[STAGE])
    tasks = list(dict.fromkeys(args.tasks or RECEPTOR))
    run = args.run_dir.resolve() if args.run_dir else None
    existing = args.action in ('resume', 'evaluate', 'benchmark')
    if existing:
        saved = json.loads((run / 'config.json').read_text())
        if saved['stage'] != STAGE:
            raise ValueError(f'Expected a {STAGE} run')
        settings = GateSettings(**saved['settings'])
        if not args.tasks:
            tasks = saved['tasks']
        if not set(tasks).issubset(saved['tasks']):
            raise ValueError('Requested task is not in the original run')
    for key in ('seed', 'device', 'num_workers'):
        if getattr(args, key) is not None:
            setattr(settings, key, getattr(args, key))
    settings.validate()
    device = resolve_device(settings.device)
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    experts = FrozenPair(paths, device, settings.num_workers)
    metadata = {'stage': STAGE, 'tasks': tasks, 'settings': asdict(settings),
                'paths': {k: str(v) for k, v in paths.items()}, 'contract': experts.contract}
    mode = args.swanlab_mode or (saved.get('swanlab_mode') if existing else None) or 'disabled'
    metadata['swanlab_mode'] = mode
    if existing and saved['contract'] != experts.contract:
        raise ValueError('Expert hashes, data snapshot or inference precision changed')
    if args.action == 'train':
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        run = run or paths['output_root'] / f'seed_{settings.seed}' / f'train_{stamp}'
        if run.exists() and any(run.iterdir()):
            raise FileExistsError(f'Nonempty run directory: {run}')
        write_json(run / 'config.json', metadata)
    if args.action == 'prepare':
        run = experts.cache_dir
        write_json(run / 'contract.json', experts.contract)
    print(f'{STAGE} {args.action}: {run}', flush=True)
    tracker = None

    def log(values):
        if tracker is not None:
            tracker.log(scalar_metrics(values))

    try:
        if args.action in ('train', 'resume') and mode == 'online':
            tracker = start_tracking(run, metadata, experts.config.swanlab, args.action == 'resume')
            experts.progress = log
            log({'run': {'started': 1, 'tasks': len(tasks), 'seed': settings.seed}})
        for task in tasks:
            folder = run / task
            if args.action == 'prepare':
                data = experts.validation(task)
                print(f'{task}: {len(data.labels)} aligned validation rows', flush=True)
            elif args.action in ('train', 'resume'):
                log({task: {'started': 1}})
                result = fit(experts.validation(task), task, folder, settings, experts.contract,
                             device, resume=args.action == 'resume', log=log)
                log({task: {'completed': 1, 'best': result['all'],
                            'thresholds': result['thresholds'],
                            'best_by_scenario': {key: value['gate']
                                                 for key, value in result['by_scenario'].items()}}})
            else:
                gate, checkpoint = load_best(folder, task, experts.contract, device)
                if args.action == 'evaluate':
                    _, val = development_split(experts.validation(task), task, settings)
                    report_predictions(folder / 'validation', task, val, gate,
                                       checkpoint['thresholds'], device)
                else:
                    summary = {}
                    for name, data in experts.benchmarks(task):
                        summary[name] = report_predictions(folder / 'benchmark_test' / name,
                            task, data, gate, checkpoint['thresholds'], device)['all']
                    write_json(folder / 'benchmark_test' / 'metrics.json', summary)
    except BaseException:
        if tracker is not None:
            tracker.finish(state='crashed')
        raise
    else:
        if tracker is not None:
            tracker.finish(state='success')
    finally:
        experts.close()
    print(f'Artifacts: {run}', flush=True)


if __name__ == '__main__':
    main()
