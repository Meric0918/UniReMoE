"""Train or export a Joint-only student with independent distilled PH/PT adapters."""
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

from plm_unified.stage_final_FGM_Adapter_v1 import STAGE, VARIANTS, Settings, AdapterBindingModel
from plm_unified.stage_final_FGM_Adapter_v1_data import AdapterData
from plm_unified.stage_final_FGM_Adapter_v1_evaluation import evaluate_task, export_model, frozen_joint
from plm_unified.stage_final_FGM_Adapter_v1_trainer import fit_phase
from plm_unified.stage_final_FGM_Gate_v1 import RECEPTOR
from plm_unified.stage_final_FGM_Gate_MOE_v2_data import save_split
from plm_unified.stage_final_FGM_config import StageFinalFGMConfig
from plm_unified.stage_final_config import parse_stage_final_config
from plm_unified.stage_final_data import open_caches
from plm_unified.stage_final_evaluation import write_json
from plm_unified.stage_final_tracking import scalar_metrics
from plm_unified.trainer import resolve_device


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'train', 'resume', 'evaluate', 'benchmark', 'export'))
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]
                        / 'configs' / f'plm_{STAGE}.yaml')
    parser.add_argument('--tasks', nargs='+', choices=['ph', 'pt', 'pht'])
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--checkpoint', type=Path, help='Standalone student benchmark without teachers')
    parser.add_argument('--output-dir', type=Path, help='Output for standalone benchmark')
    parser.add_argument('--variant', choices=VARIANTS, help='E4 labels, E5 KD, E6 scalar, E7 dynamic, E8 no routes')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--device')
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--swanlab-mode', choices=['online', 'disabled'])
    args = parser.parse_args()
    if args.checkpoint and (args.action != 'benchmark' or args.run_dir):
        parser.error('--checkpoint is for benchmark and is exclusive with --run-dir')
    if args.output_dir and not args.checkpoint:
        parser.error('--output-dir requires --checkpoint')
    if args.action not in ('prepare', 'train') and not (args.run_dir or args.checkpoint):
        parser.error(f'{args.action} requires --run-dir')
    if args.action in ('resume', 'export') and args.tasks:
        parser.error('resume/export use the original task list')
    if not args.checkpoint and 'pht' in (args.tasks or ()):
        parser.error('PHT uses frozen Joint; use benchmark --checkpoint for triplets')
    if (args.seed is not None or args.variant) and args.action != 'train':
        parser.error('--seed and --variant apply only to new training runs')
    if args.num_workers is not None and args.num_workers < 0:
        parser.error('--num-workers cannot be negative')
    if args.swanlab_mode and args.action not in ('train', 'resume'):
        parser.error('--swanlab-mode applies only to train/resume')
    if args.action == 'prepare' and args.run_dir:
        parser.error('prepare uses the fingerprinted cache directory under output_root')
    return args


def benchmark_export(args):
    from plm_unified.stage_final_cli import evaluate
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if (state.get('architecture'), state.get('role'), state.get('format_version')) != (STAGE, 'best', 1):
        raise ValueError(f'Expected an exported {STAGE} checkpoint')
    settings = Settings(**state['settings'])
    settings.validate()
    cfg = parse_stage_final_config(args.checkpoint.resolve(), state['config'], StageFinalFGMConfig)
    cfg.stage_final.device = args.device or 'auto'
    if args.num_workers is not None:
        cfg.stage_final.num_workers = args.num_workers
    args.tasks = list(dict.fromkeys(args.tasks or ['ph', 'pt', 'pht']))
    args.split = 'test'
    output = args.output_dir or args.checkpoint.resolve().parent / 'benchmark_export'
    output.mkdir(parents=True, exist_ok=True)
    caches = open_caches(cfg)
    try:
        evaluate(cfg, args, 'benchmark', caches, output,
                 model_type=lambda config: AdapterBindingModel(config, settings, state['enabled']),
                 checkpoint=state)
    finally:
        for c in caches.values():
            c.close()
    print(f'Export benchmark: {output}', flush=True)


def tracking(run, metadata, cfg, resume):
    import swanlab
    saved = run / 'swanlab.json'
    previous = json.loads(saved.read_text()) if resume and saved.exists() else {}
    opts = metadata['settings']
    tracker = swanlab.init(
        project=cfg.project, workspace=cfg.workspace, mode='online', group=STAGE,
        name=f"{STAGE}-{opts['variant']}-seed{opts['seed']}-{run.name}",
        tags=[STAGE, opts['variant'], *metadata['tasks']], job_type='train',
        config={'stage': STAGE, **opts, 'tasks': metadata['tasks'],
                'joint_sha256': metadata['contract']['joint']['sha256'],
                'sequential_sha256': metadata['contract']['sequential']['sha256']},
        log_dir=str(run / 'swanlog'),
        **({'id': previous['run_id'], 'resume': 'must'} if previous else {'resume': 'never'}))
    write_json(saved, {'project': cfg.project, 'run_id': tracker.id, 'url': tracker.url})
    return tracker


def train(pair, tasks, heads, run, resume, log):
    settings = pair.settings
    phases = ('adapter', 'gate') if settings.gated else ('adapter',)
    for phase in phases:
        for task in tasks:
            folder = run / task
            folder.mkdir(parents=True, exist_ok=True)
            data, report = pair.development(task)
            pair.close()  # Keep only the classifier and cached numeric inputs during optimization.
            if phase == 'adapter':
                save_split(folder, data, data.partition, report, False)
            fit_phase(task, phase, folder, data, heads[task], settings, pair.contract,
                      pair.device, resume, log)
            del data


def main():
    args = parse_args()
    if args.checkpoint:
        return benchmark_export(args)
    existing = args.action in ('resume', 'evaluate', 'benchmark', 'export')
    run = args.run_dir.resolve() if args.run_dir else None
    if existing:
        saved = json.loads((run / 'config.json').read_text())
        if saved['stage'] != STAGE:
            raise ValueError(f'Expected {STAGE} run')
        paths = {k: Path(v) for k, v in saved['paths'].items()}
        settings = Settings(**saved['settings'])
        tasks = list(dict.fromkeys(args.tasks or saved['tasks']))
        if not set(tasks).issubset(saved['tasks']):
            raise ValueError('Task was not included in the original run')
    else:
        saved = {}
        raw = yaml.safe_load(args.config.read_text())
        paths = {k: (args.config.resolve().parent / Path(v).expanduser()).resolve()
                 for k, v in raw['paths'].items()}
        settings = Settings(**raw[STAGE])
        for k in ('seed', 'variant', 'device', 'num_workers'):
            if getattr(args, k) is not None:
                setattr(settings, k, getattr(args, k))
        tasks = [t for t in RECEPTOR if not args.tasks or t in args.tasks]
    settings.validate()
    if args.action == 'export':
        export_model(run, paths, settings, saved['contract'], tasks)
        return
    device = resolve_device(args.device or settings.device)
    mode = args.swanlab_mode or saved.get('swanlab_mode', 'disabled')
    pair = AdapterData(paths, device, settings, saved.get('tasks', tasks))
    if args.num_workers is not None:
        pair.config.stage_final.num_workers = args.num_workers
    if existing and pair.contract != saved['contract']:
        raise ValueError('Experts, Gate v1, precision or data contract changed')
    meta = dict(stage=STAGE, tasks=tasks, settings=asdict(settings), contract=pair.contract,
                paths={k: str(v) for k, v in paths.items()}, swanlab_mode=mode)
    if args.action == 'train':
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        run = run or paths['output_root'] / f'seed_{settings.seed}' / f'{settings.variant}_{stamp}'
        if run.exists() and any(run.iterdir()):
            raise FileExistsError(f'Use an empty training directory: {run}')
        write_json(run / 'config.json', meta)
    if args.action == 'prepare':
        run = pair.cache_dir
    print(f'{STAGE} {args.action} {settings.variant} device={device}: {run}', flush=True)
    tracker = None

    def log(values):
        if tracker is not None:
            tracker.log(scalar_metrics(values))

    try:
        if args.action in ('prepare', 'train', 'resume'):
            write_json(pair.cache_dir / 'contract.json', pair.feature_contract)
        if args.action == 'prepare':
            for task in tasks:
                pair.development(task)
            return
        joint, original = frozen_joint(paths, pair.contract)
        heads = joint.classifiers.to(device).eval()
        del joint, original
        if args.action in ('train', 'resume'):
            if mode == 'online':
                tracker = tracking(run, meta, pair.config.swanlab, existing)
                pair.progress = log
            train(pair, tasks, heads, run, existing, log)
        for task in tasks:
            evaluate_task(pair, task, heads[task], run / task, args.action, log)
    except BaseException:
        if tracker is not None:
            tracker.finish(state='crashed')
        raise
    else:
        if tracker is not None:
            tracker.finish(state='success')
    finally:
        pair.close()
    print(f'Artifacts: {run}', flush=True)


if __name__ == '__main__':
    main()
