"""Evaluate the saved best model on original dataset benchmark files.

Run from the project root with the Python environment used for training.
The training configuration stays unchanged so audits use the actual training pool.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'source'))

from plm_unified.stage_standard_moe_cli import cold_report
from plm_unified.stage_standard_moe_checkpoint import load_checkpoint
from plm_unified.stage_standard_moe_config import load_stage_standard_moe_config
from plm_unified.stage_standard_moe_evaluation import evaluate_task, write_json
from plm_unified.stage_standard_moe_model import StageStandardMoEBindingModel
from plm_unified.stage_final_data import (
    TASKS, audit_stage_final_data, file_sha256, make_loader, open_caches, read_task_records,
)
from plm_unified.metrics import compute_binary_metrics
from plm_unified.trainer import resolve_device, set_global_seed

import numpy as np
import torch


def log(event, **values):
    import json
    print(json.dumps({'time': datetime.now().astimezone().isoformat(),
                      'event': event, **values}, ensure_ascii=False), flush=True)


class ProgressLoader:
    def __init__(self, loader, key):
        self.loader, self.key = loader, key

    def __iter__(self):
        for index, batch in enumerate(self.loader, 1):
            yield batch
            if index == 1 or index % 100 == 0 or index == len(self.loader):
                log('inference_progress', dataset=self.key, batches=index,
                    total_batches=len(self.loader))


def verify_predictions(path, result):
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    labels = np.array([int(float(r['label'])) for r in rows])
    scores = np.array([float(r['probability']) for r in rows])
    predictions = np.array([int(r['prediction']) for r in rows])
    threshold = result['threshold']
    assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
    assert np.array_equal(predictions, scores >= threshold)
    assert all(float(r['threshold']) == threshold for r in rows)
    assert len(rows) == result['metrics']['samples'] == result['data']['retained_rows']
    repeated = compute_binary_metrics(labels, scores, loss=result['metrics']['loss'],
                                      threshold=threshold).to_dict()
    for name in ('auroc', 'aupr', 'accuracy', 'mcc', 'f1', 'precision', 'recall',
                 'specificity', 'nll', 'brier', 'ece'):
        a, b = repeated[name], result['metrics'][name]
        assert (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, abs_tol=1e-10), name
    result['confusion_matrix'] = {
        'tn': int(((labels == 0) & (predictions == 0)).sum()),
        'fp': int(((labels == 0) & (predictions == 1)).sum()),
        'fn': int(((labels == 1) & (predictions == 0)).sum()),
        'tp': int(((labels == 1) & (predictions == 1)).sum()),
    }
    result['metrics_at_fixed_0_5'] = compute_binary_metrics(
        labels, scores, loss=result['metrics']['loss'], threshold=0.5).to_dict()
    result['prediction_verification'] = {'rows': len(rows), 'metrics_match': True,
                                         'saved_threshold_predictions_match': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--benchmark-root', type=Path, default=ROOT / 'dataset')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--num-workers', type=int, default=2)
    args = parser.parse_args()
    started = time.monotonic()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'metrics.json').exists():
        raise FileExistsError('Use a new output directory to preserve completed results')
    config = load_stage_standard_moe_config(args.config)
    config.stage_standard_moe.device = args.device
    config.stage_standard_moe.num_workers = args.num_workers
    config.stage_standard_moe.limit_eval_samples = None
    config.swanlab.mode = 'disabled'
    config.validate()
    set_global_seed(config.stage_standard_moe.seed)
    checkpoint = load_checkpoint(args.checkpoint, config=config, role='best')
    checkpoint_hash = file_sha256(args.checkpoint)
    log('audit_training_start', checkpoint_epoch=checkpoint['epoch'])
    training, audit = audit_stage_final_data(config)
    assert audit['dataset_fingerprint'] == checkpoint['data_fingerprint']
    write_json(output / 'training_audit.json', audit)

    known = {split: {task: {r.key(task) for r in rows}
                     for task, rows in tasks.items()}
             for split, tasks in training.items()}
    projected_training = {
        task: {r.key(task) for pool in (training['train'][task], training['train']['pht'])
               for r in pool if r.masks[index]}
        for index, task in enumerate(('ph', 'pt'))}
    cases, manifests = [], {}
    for task in TASKS:
        paths = sorted((args.benchmark_root.resolve() / task.upper() / 'benchmarks').glob('test_*.csv'))
        if not paths:
            raise FileNotFoundError(f'No original {task} benchmark files')
        for path in paths:
            records, stats = read_task_records(path, task, config.model, expected_split='test')
            keys = {r.key(task) for r in records}
            overlaps = {split: len(keys & known[split][task]) for split in ('train', 'val')}
            assert not any(overlaps.values()), (path, overlaps)
            projected = len(keys & projected_training[task]) if task in projected_training else None
            assert not projected, (path, 'projected_training_overlap', projected)
            key = f'{task}/{path.stem}'
            manifest = {**stats, 'native_supervision_overlap': overlaps,
                        'projected_training_pair_overlap': projected,
                        'cold_audit': cold_report(records, path, training['train'])}
            cases.append((task, path, records, manifest))
            manifests[key] = manifest
            log('benchmark_audit', dataset=key, input_rows=stats['input_rows'],
                retained_rows=len(records), positive_rows=stats['positive_rows'],
                invalid_rows=stats['invalid_sequence_rows'], duplicates=stats['duplicates'])
    write_json(output / 'benchmark_audit.json', manifests)
    write_json(output / 'effective_config.json', config.to_dict())
    device = resolve_device(config.stage_standard_moe.device)
    model = StageStandardMoEBindingModel(config).to(device)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.temperature = checkpoint['temperature']
    model.consistency_margin = checkpoint['config']['stage_standard_moe']['consistency_margin']
    result = {
        'created_at': datetime.now().astimezone().isoformat(),
        'architecture': checkpoint['architecture'], 'checkpoint': str(args.checkpoint.resolve()),
        'checkpoint_sha256': checkpoint_hash, 'checkpoint_epoch': checkpoint['epoch'],
        'global_step': checkpoint['global_step'], 'swanlab_run_id': checkpoint['swanlab_run_id'],
        'validation_selection_score': checkpoint['validation']['score'],
        'selection_metric': checkpoint['validation']['selection_metric'],
        'threshold_source': 'checkpoint_validation_maximum_MCC',
        'thresholds': checkpoint['thresholds'], 'temperature': checkpoint['temperature'],
        'consistency_margin': model.consistency_margin,
        'data_fingerprint': audit['dataset_fingerprint'],
        'benchmark_root': str(args.benchmark_root.resolve()),
        'parameters': sum(p.numel() for p in model.parameters()),
        'expert_parameters': sum(p.numel() for branch in model.moe.values()
                                 for p in branch.experts.parameters()),
        'environment': {'python': sys.version, 'torch': torch.__version__,
                        'cuda_runtime': torch.version.cuda, 'device': str(device),
                        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                        'mixed_precision': config.stage_standard_moe.mixed_precision,
                        'eval_batch_size': config.stage_standard_moe.eval_batch_size,
                        'num_workers': args.num_workers, 'seed': config.stage_standard_moe.seed,
                        'cpu_threads': torch.get_num_threads()},
        'command': sys.argv, 'results': {},
    }
    caches = open_caches(config)
    try:
        for entity, cache in caches.items():
            assert checkpoint['encoders'][entity]['checkpoint_fingerprint'] == cache.manifest['model']['checkpoint_fingerprint']
        for task, path, records, manifest in cases:
            key = f'{task}/{path.stem}'
            log('inference_start', dataset=key, samples=len(records), threshold=checkpoint['thresholds'][task])
            case_start = time.monotonic()
            # Loader construction verifies every retained sequence is present in the cache.
            loader = make_loader(records, task, caches, config.stage_standard_moe)
            predictions_path = output / f'{task}_{path.stem}_predictions.csv'
            values = evaluate_task(
                model, ProgressLoader(loader, key), task,
                precision=config.stage_standard_moe.mixed_precision,
                threshold=checkpoint['thresholds'][task], prediction_path=predictions_path)
            values.update(data=manifest, cold_audit=manifest['cold_audit'],
                          prediction_file=predictions_path.name,
                          evaluation_seconds=time.monotonic() - case_start)
            verify_predictions(predictions_path, values)
            result['results'][key] = values
            write_json(output / 'metrics.partial.json', result)
            log('inference_complete', dataset=key, seconds=values['evaluation_seconds'],
                auroc=values['metrics']['auroc'], aupr=values['metrics']['aupr'],
                accuracy=values['metrics']['accuracy'], mcc=values['metrics']['mcc'],
                csv_verified=True)
            del loader
    finally:
        for cache in caches.values():
            cache.close()
    assert file_sha256(args.checkpoint) == checkpoint_hash
    result['total_seconds'] = time.monotonic() - started
    result['completed_at'] = datetime.now().astimezone().isoformat()
    result['verification'] = {'checkpoint_unchanged': True,
                              'all_prediction_csvs_verified': True,
                              'all_benchmark_files_evaluated': len(cases) == len(result['results']),
                              'benchmark_files': len(cases)}
    write_json(output / 'metrics.json', result)
    log('complete', output=str(output), datasets=len(cases), total_seconds=result['total_seconds'])


if __name__ == '__main__':
    main()
