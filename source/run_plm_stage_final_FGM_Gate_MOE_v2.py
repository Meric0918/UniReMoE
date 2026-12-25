"""Train or inspect PH/PT routing-aware gates against an existing frozen v1 run."""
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

from plm_unified.stage_final_FGM_Gate_v1 import RECEPTOR
from plm_unified.stage_final_FGM_Gate_MOE_v2 import Settings, STAGE
from plm_unified.stage_final_FGM_Gate_MOE_v2_analysis import report_predictions
from plm_unified.stage_final_FGM_Gate_MOE_v2_data import RoutedPair, save_split
from plm_unified.stage_final_FGM_Gate_MOE_v2_trainer import fit, load_best
from plm_unified.stage_final_evaluation import write_json
from plm_unified.stage_final_tracking import scalar_metrics
from plm_unified.trainer import resolve_device


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'train', 'resume', 'evaluate', 'benchmark'])
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]
                        / 'configs' / f'plm_{STAGE}.yaml')
    parser.add_argument('--tasks', nargs='+', choices=list(RECEPTOR))
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--v1-run-dir', type=Path)
    parser.add_argument('--swanlab-mode', choices=['online', 'disabled'])
    parser.add_argument('--device')
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--smoke', action='store_true',
                        help='Limit train/validation to 2048/512 rows per task, 2 epochs; no benchmark')
    parser.add_argument('--stop-after-epoch', type=int, choices=[1],
                        help='Pause a smoke train run after epoch one to exercise resume')
    args = parser.parse_args()
    if args.action in ('resume', 'evaluate', 'benchmark') and not args.run_dir:
        parser.error(f'{args.action} requires --run-dir')
    if args.seed is not None and args.action != 'train':
        parser.error('--seed applies only to a new train run')
    if args.stop_after_epoch and not (args.action == 'train' and args.smoke):
        parser.error('--stop-after-epoch requires train --smoke')
    return args


def tracking(folder, metadata, config, resume):
    import swanlab
    path = folder / 'swanlab.json'
    saved = json.loads(path.read_text()) if resume and path.exists() else {}
    tracker = swanlab.init(project=config.project, workspace=config.workspace, mode='online',
                           group=STAGE, name=f"{STAGE}-seed{metadata['settings']['seed']}-{folder.name}",
                           tags=[STAGE, 'Joint', 'Sequential', *metadata['tasks']], job_type='train',
                           config={'stage': STAGE, 'tasks': metadata['tasks'], **metadata['settings'],
                                   'joint_sha256': metadata['contract']['joint']['sha256'],
                                   'sequential_sha256': metadata['contract']['sequential']['sha256']},
                           log_dir=str(folder / 'swanlog'),
                           **({'id': saved['run_id'], 'resume': 'must'} if saved else {'resume': 'never'}))
    write_json(path, {'mode': 'online', 'project': config.project, 'run_id': tracker.id,
                      'url': tracker.url})
    return tracker


def run_task(pair, task, args, settings, run, log):
    device = pair.device
    if args.action == 'prepare':
        pair.development(task)
        return
    folder = run / task
    v1, baseline = pair.baseline(task)
    if args.action == 'benchmark':
        gate, state = load_best(folder, task, pair.contract, device)
        output = folder / 'benchmark_test'
        summary = {}
        for name, data in pair.benchmarks(task):
            result = report_predictions(output / name, task, data, gate, state, v1, device, settings)
            summary[name] = result['all']
        write_json(output / 'metrics.json', summary)
        return
    data, parts, report = pair.development(task)
    val = data.subset(parts == 'validation')
    if args.action in ('train', 'resume'):
        folder.mkdir(exist_ok=True, parents=True)
        save_split(folder, data, parts, report, settings.smoke)
        done = fit(data.subset(parts == 'train'), val, task, folder, settings, pair.contract,
                   device, baseline, resume=args.action == 'resume', log=log,
                   stop_after=args.stop_after_epoch)
        if not done:
            print(f'{task} paused after epoch one; run resume to finish the smoke check')
            return
    gate, state = load_best(folder, task, pair.contract, device)
    result = report_predictions(folder / 'validation', task, val, gate, state, v1, device, settings)
    log({task: {'best': result['all'], 'scores': result['scenario_macro_score'],
                'thresholds': result['thresholds']}})


def main():
    args = parse_args()
    raw = yaml.safe_load(args.config.read_text())
    paths = {k: (args.config.resolve().parent / Path(v).expanduser()).resolve()
             for k, v in raw['paths'].items()}
    existing = args.action in ('resume', 'evaluate', 'benchmark')
    run = args.run_dir.resolve() if args.run_dir else None
    saved = json.loads((run / 'config.json').read_text()) if existing else {}
    if existing and saved['stage'] != STAGE:
        raise ValueError(f'Expected a {STAGE} run')
    settings = Settings(**(saved['settings'] if existing else raw[STAGE]))
    if existing:
        paths.update({k: Path(v) for k, v in saved['paths'].items()})
        if args.smoke and not settings.smoke:
            raise ValueError('Cannot switch a full run to smoke')
    elif args.smoke:
        settings.smoke = True
        settings.batch_size, settings.max_epochs, settings.permutations = 128, 2, 3
    if settings.smoke and (args.action == 'benchmark' or args.swanlab_mode == 'online'):
        raise ValueError('Smoke runs disable benchmark and online tracking')
    if args.v1_run_dir:
        paths['v1_run_dir'] = args.v1_run_dir.resolve()
    if args.seed is not None:
        settings.seed = args.seed
    if not existing:
        for key in ('device', 'num_workers'):
            if getattr(args, key) is not None:
                setattr(settings, key, getattr(args, key))
    settings.validate()
    tasks = list(dict.fromkeys(args.tasks or saved.get('tasks', RECEPTOR)))
    if existing and not set(tasks).issubset(saved['tasks']):
        raise ValueError('Task not in original run')
    device = resolve_device(args.device or settings.device)
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    pairs = RoutedPair(paths, device, settings, saved.get('tasks', tasks))
    if args.num_workers is not None:
        pairs.config.stage_final.num_workers = args.num_workers
    if existing and pairs.contract != saved['contract']:
        raise ValueError('Frozen experts, data, v1 run or precision changed')
    mode = args.swanlab_mode or saved.get('swanlab_mode', 'disabled')
    metadata = dict(stage=STAGE, settings=asdict(settings), tasks=tasks,
                    paths={k: str(v) for k, v in paths.items()}, contract=pairs.contract,
                    swanlab_mode=mode)
    if args.action == 'train':
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        kind = 'smoke' if settings.smoke else f'seed_{settings.seed}'
        run = run or paths['output_root'] / kind / f'train_{stamp}'
        if run.exists() and any(run.iterdir()):
            raise FileExistsError(f'Use an empty run directory: {run}')
        write_json(run / 'config.json', metadata)
    if args.action == 'prepare':
        run = pairs.cache_dir
        write_json(run / 'contract.json', pairs.contract)
    print(f'{STAGE} {args.action} smoke={settings.smoke} device={device}: {run}', flush=True)
    tracker = None

    def log(values):
        if tracker is not None:
            tracker.log(scalar_metrics(values))

    try:
        if mode == 'online' and args.action in ('train', 'resume'):
            tracker = tracking(run, metadata, pairs.config.swanlab, existing)
            pairs.progress = log
        for task in tasks:
            run_task(pairs, task, args, settings, run, log)
    except BaseException:
        if tracker is not None:
            tracker.finish(state='crashed')
        raise
    else:
        if tracker is not None:
            tracker.finish(state='success')
    finally:
        pairs.close()
    print(f'Artifacts: {run}', flush=True)


if __name__ == '__main__':
    main()
