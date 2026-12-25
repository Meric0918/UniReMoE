"""Train independent MoE Gates, lock thresholds, and optionally run benchmarks."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import sys

import yaml
import torch

cuda_home = Path(sys.executable).resolve().parent.parent / 'cuda'
if cuda_home.is_dir():
    os.environ.setdefault('CUDA_HOME', str(cuda_home))

from plm_unified.stage_MOE_data import TASKS, file_sha256
from plm_unified.stage_MOE_evaluation import write_json
from plm_unified.stage_MOE_tracking import scalar_metrics
from plm_unified.trainer import resolve_device
from plm_unified.stage_MOE_Gate_v1 import STAGE, Settings
from plm_unified.stage_MOE_Gate_v1_data import ExpertPair
from plm_unified.stage_MOE_Gate_v1_trainer import fit, load_best
from plm_unified.stage_MOE_Gate_v1_report import report, summarize


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'train', 'resume', 'evaluate', 'benchmark'])
    p.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]
                   / 'configs' / f'plm_{STAGE}.yaml')
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--tasks', nargs='+', choices=TASKS)
    p.add_argument('--device')
    p.add_argument('--seed', type=int)
    p.add_argument('--num-workers', type=int)
    p.add_argument('--swanlab-mode', choices=['online', 'disabled'])
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--stop-after-epoch', type=int)
    p.add_argument('--benchmark-after', action='store_true')
    args = p.parse_args()
    if args.action in ('resume', 'evaluate', 'benchmark') and not args.run_dir:
        p.error('Specify --run-dir for existing runs')
    if args.benchmark_after and args.action not in ('train', 'resume'):
        p.error('--benchmark-after requires train or resume')
    if args.stop_after_epoch is not None and (args.stop_after_epoch < 1 or args.benchmark_after):
        p.error('Invalid stop point or incompatible --benchmark-after')
    return args


def start_tracking(run, meta, resume):
    import swanlab
    info = run / 'swanlab.json'
    old = json.loads(info.read_text()) if resume and info.exists() else None
    cfg = meta['settings']
    tracker = swanlab.init(
        project=meta['project'], mode='online', group=STAGE, job_type='train',
        name=f"{STAGE}-Sequential-seed{cfg['seed']}-{run.name}",
        tags=[STAGE, 'Sequential', 'MOE_consis', 'MOE_PT', *meta['tasks']],
        config={**cfg, 'tasks': meta['tasks'], 'expert_contract': meta['contract']},
        log_dir=str(run / 'swanlog'),
        **({'id': old['id'], 'resume': 'must'} if old else {'resume': 'never'}))
    write_json(info, dict(id=tracker.id, url=tracker.url, project=meta['project'], mode='online'))
    print('SwanLab', tracker.url, flush=True)
    return tracker


def benchmark(run, tasks, pair, device, log):
    results = {}
    for task in tasks:
        model, ckpt = load_best(run / task, task, pair.contract, device)
        paths = sorted((pair.root / task.upper() / 'benchmarks').glob('test_*.csv'))
        if not paths:
            raise FileNotFoundError(f'No benchmark files for {task}')
        for path in paths:
            name = path.stem
            key = f'{task}/{name}'
            data = pair.get(task, path)
            folder = run / task / 'benchmark_test' / name
            values = report(folder, task, data, model, ckpt, device,
                            strict_tcr=name == 'test_unseen_tcr')
            values['sha256'] = file_sha256(path)
            write_json(folder / 'metrics.json', values)
            results[key] = values['all']
            if 'strict_tcr' in values:
                results[key + '/strict_tcr'] = values['strict_tcr']
            log({'benchmark': {key: {'gate': values['all']['gate'],
                                     'alpha_mean': values['all']['alpha_mean']}}})
            print(key, values['all']['gate'], flush=True)
    summarize(run, results)
    log({'benchmark': {'completed': 1}})


def main():
    args = arguments()
    run = args.run_dir.resolve() if args.run_dir else None
    existing = args.action in ('evaluate', 'benchmark', 'resume')
    if existing:
        saved = json.loads((run / 'config.json').read_text())
        if saved['stage'] != STAGE:
            raise ValueError('Expected a Sequential MoE Gate run')
        paths = {k: Path(v) for k,v in saved['paths'].items()}
        cfg = Settings(**saved['settings'])
        tasks = list(dict.fromkeys(args.tasks or saved['tasks']))
        if not set(tasks).issubset(saved['tasks']) or (args.smoke and not cfg.smoke):
            raise ValueError('Incompatible task or smoke override')
        mode, project = saved['swanlab_mode'], saved['project']
    else:
        raw = yaml.safe_load(args.config.read_text())
        paths = {k: (args.config.resolve().parent / v).resolve() for k,v in raw['paths'].items()}
        cfg = Settings(**{**raw[STAGE], 'smoke': args.smoke,
                          **{k: getattr(args, k) for k in ('device','seed','num_workers')
                             if getattr(args, k) is not None}})
        mode, project = raw['swanlab']['mode'], raw['swanlab']['project']
        tasks = list(dict.fromkeys(args.tasks or TASKS))
    mode = args.swanlab_mode or mode
    if cfg.smoke:
        mode = 'disabled'
        if args.action == 'benchmark' or args.benchmark_after:
            raise ValueError('Benchmark is disabled for smoke runs')
    device = resolve_device(args.device or cfg.device)
    tracker = None

    def log(metrics):
        if tracker is not None:
            tracker.log(scalar_metrics(metrics))

    pair = ExpertPair(paths, cfg, device, log)
    try:
        if existing and pair.contract != saved['contract']:
            raise ValueError('Frozen expert, inference precision or data changed')
        if args.action == 'prepare':
            for task in tasks:
                print(task, len(pair.get(task).y), pair.cache_dir, flush=True)
            return
        if args.action == 'train':
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            run = run or paths['output_root'] / f'seed_{cfg.seed}' / f'train_{stamp}'
            if run.exists() and any(run.iterdir()):
                raise FileExistsError(f'Use an empty directory or resume: {run}')
            saved = dict(stage=STAGE, tasks=tasks, settings=asdict(cfg), contract=pair.contract,
                         paths={k: str(v) for k,v in paths.items()}, swanlab_mode=mode, project=project)
            write_json(run / 'config.json', saved)
        print(STAGE, args.action, run, flush=True)
        if args.action in ('train', 'resume'):
            if mode == 'online':
                tracker = start_tracking(run, saved, args.action == 'resume')
            log({'run': {'started': 1, 'tasks': len(tasks)}})
            finished = []
            for task in tasks:
                log({task: {'started': 1}})
                finished.append(fit(pair.get(task), task, run / task, cfg, pair.contract,
                                    device, log, resume=args.action == 'resume',
                                    stop_after=args.stop_after_epoch))
            if all(finished):
                log({'run': {'training_completed': 1}})
                if args.benchmark_after:
                    benchmark(run, tasks, pair, device, log)
        elif args.action == 'evaluate':
            for task in tasks:
                model, ckpt = load_best(run / task, task, pair.contract, device)
                rows = pair.get(task)
                result = report(run / task / 'validation', task,
                                rows.take(rows.part == 'validation'), model, ckpt, device)
                print(task, result['all']['gate'], flush=True)
        else:
            benchmark(run, tasks, pair, device, log)
    except BaseException:
        if tracker is not None:
            tracker.finish(state='crashed')
        raise
    else:
        if tracker is not None:
            tracker.finish(state='success')
        print('Artifacts', run, flush=True)
    finally:
        pair.close()


if __name__ == '__main__':
    main()
