"""Validation-only threshold selection and native-task test metrics."""
from __future__ import annotations
from contextlib import nullcontext
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .stage_MOE_PT_evaluation import FusionStatistics
from .metrics import compute_binary_metrics
from .stage8_evaluation import select_mcc_threshold
from .stage_final_gated_statistics import ScalarGateStatistics
from .stage_final_data import move_batch
from .stage_final_model import forward_batch


PH_HIERARCHY = ('hierarchy', 'ph', ('000', '010'))
CONSTRAINTS = (PH_HIERARCHY, ('pt_implication', 'pt', ('000', '100')))


def triplet_diagnostics(rows, threshold, margin, *, ph_only=False, margins=None):
    """Probability diagnostics use all rows; directed masks require complete labels."""
    result = {'margin': margin, 'classes': {}, 'constraints': {}}
    if margins is not None:
        result.pop('margin')
        result.update(margins=margins, reference_margin=margin)
    for code in ('000', '010', '100', '111'):
        selected = [r for r in rows if r['class_code'] == code]
        rate = sum(r['p_pht'] >= threshold for r in selected) / len(selected) if selected else None
        result['classes'][code] = {'samples': len(selected),
                                  'recall' if code == '111' else 'false_positive_rate': rate}
    for name, pair, negative_codes in ((PH_HIERARCHY,) if ph_only else CONSTRAINTS):
        if ph_only:
            positive = [r for r in rows if r['y_ph'] == 1 and r['y_pht'] == 1]
            negative = [r for r in rows if r['y_ph'] == 0 and r['y_pht'] == 0]
            scopes = {'applicable': positive + negative, 'positive': positive, 'negative': negative}
        else:
            scopes = {'all': rows,
                      'applicable': [r for r in rows if r['complete_labels'] and r['class_code'] in ('111', *negative_codes)],
                      'positive': [r for r in rows if r['complete_labels'] and r['class_code'] == '111'],
                      'negative': [r for r in rows if r['complete_labels'] and r['class_code'] in negative_codes]}
        result['constraints'][name] = {}
        for scope, selected in scopes.items():
            active_margin = margin if margins is None else margins[name]
            differences = [r['p_pht'] - r[f'p_{pair}'] for r in selected]
            excess = [max(diff - active_margin, 0.0) for diff in differences]
            result['constraints'][name][scope] = {'samples': len(excess),
                'violation_rate': sum(v > 0 for v in excess) / len(excess) if excess else None,
                'mean_excess': sum(excess) / len(excess) if excess else None}
            if margins is not None:
                result['constraints'][name][scope]['reference_violation_rate'] = (
                    sum(diff > margin for diff in differences) / len(differences) if differences else None)
    return result


def autocast_context(device, precision):
    if device.type != 'cuda' or precision == 'none':
        return nullcontext()
    return torch.autocast('cuda', dtype=torch.bfloat16 if precision == 'bf16' else torch.float16)


def write_json(path, value):
    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, (tuple, list)):
            return [clean(v) for v in obj]
        if isinstance(obj, float) and not math.isfinite(obj):
            return None
        return obj
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


class StageFusionStatistics:
    """Summarize fusion and, when present, both triplet sample gates."""
    def __init__(self):
        self.fusion = FusionStatistics()
        self.residue = FusionStatistics()
        self.sample_gates = {}
        self.selector_counts = None

    def update(self, output, peptide_mask, rows=slice(None)):
        classes = getattr(output, 'selector_classes', None)
        if classes is not None:
            if self.selector_counts is None:
                self.selector_counts = {str(k): 0 for k in (1, 2, 3)}
            for k in (1, 2, 3):
                self.selector_counts[str(k)] += int((classes[rows] == k).sum())
        mask = peptide_mask[rows]
        if output.fusion_beta is not None:
            alpha = output.fusion_alpha
            if alpha is not None and alpha.ndim == 1:
                alpha = alpha[rows]
            self.fusion.update(output.fusion_beta[rows], mask, alpha=alpha)
        residue = getattr(output, 'residue_beta', None)
        if residue is not None:
            self.residue.update(residue[rows], mask)
        for name in ('sample_fusion_gate', 'sample_constraint_gate'):
            gate = getattr(output, name, None)
            if gate is not None:
                if name not in self.sample_gates:
                    self.sample_gates[name] = ScalarGateStatistics()
                self.sample_gates[name].update(gate[rows])

    def result(self):
        report = {'fusion': self.fusion.result()}
        if self.selector_counts is not None:
            report['selector_classes'] = dict(self.selector_counts)
        if self.sample_gates:
            report['sample_gates'] = {k: v.result() for k, v in self.sample_gates.items()}
            report['residue_beta'] = self.residue.result()
        return report


class RoutingStatistics:
    def __init__(self):
        self.sums, self.entropies, self.counts = {}, {}, {}

    def update(self, routing):
        for task, gates in routing.items():
            gates = gates.detach().float()
            self.sums[task] = self.sums.get(task, 0) + gates.sum(0).cpu().numpy()
            self.entropies[task] = self.entropies.get(task, 0.0) + float(-(gates * gates.clamp_min(1e-12).log()).sum())
            self.counts[task] = self.counts.get(task, 0) + len(gates)

    def result(self):
        result = {}
        for task, count in self.counts.items():
            weights = self.sums[task] / count
            result[task] = {'samples': count, 'mean_weights': weights.tolist(),
                            'mean_entropy': self.entropies[task] / count,
                            'shared_fraction': float(weights[:2].sum()),
                            'private_fraction': float(weights[2:].sum())}
        return result


@torch.inference_mode()
def evaluate_task(model, loader, task, *, precision='none', threshold=None, select_threshold=False,
                  prediction_path=None):
    if select_threshold == (threshold is not None):
        raise ValueError('Select a threshold on validation OR provide a saved threshold')
    model.eval()
    device = next(model.parameters()).device
    labels, probabilities, rows = [], [], []
    ph_only = model.ph_only_triplets
    margins = None
    if task == 'pht' and hasattr(model, 'consistency_margins'):
        margins = {name: float(m) for name, m in model.consistency_margins().items()}
    prediction_tasks = ('ph', 'pht') if ph_only else ('ph', 'pt', 'pht')
    diagnostics = []
    stats = RoutingStatistics()
    fusion = StageFusionStatistics()
    loss_sum, count = 0.0, 0
    for raw in loader:
        batch = move_batch(raw, device)
        with autocast_context(device, precision):
            output = forward_batch(model, task, batch)
        logits = output.logits[task].float()
        valid = batch['masks'][task] & torch.isfinite(batch['labels'][task])
        if not valid.any():
            continue
        targets, selected = batch['labels'][task][valid], logits[valid]
        loss_sum += float(F.binary_cross_entropy_with_logits(selected, targets, reduction='sum'))
        count += len(targets)
        probs = selected.sigmoid().cpu().numpy()
        if not np.isfinite(probs).all():
            raise FloatingPointError('Non-finite prediction')
        labels.extend(targets.cpu().tolist())
        probabilities.extend(probs.tolist())
        stats.update({t: g[valid] for t, g in output.routing.items()})
        alpha = output.fusion_alpha
        fusion.update(output, batch['peptide_mask'], valid)
        details = {}
        if task == 'pht':
            indices = valid.nonzero().flatten().cpu().tolist()
            predictions = {t: output.logits[t].float().sigmoid().detach().cpu().tolist() for t in prediction_tasks}
            if any(not np.isfinite(v).all() for v in predictions.values()):
                raise FloatingPointError('Non-finite auxiliary prediction')
            if prediction_path and alpha is not None:
                sample_alphas = alpha.expand_as(logits).cpu().tolist()
            sample_gates = {}
            if prediction_path:
                for name in ('sample_fusion_gate', 'sample_constraint_gate', 'selector_classes'):
                    gate = getattr(output, name, None)
                    if gate is not None:
                        sample_gates[name] = gate.cpu().tolist()
            for index in indices:
                record = raw['records'][index]
                complete = record.masks[0] and record.masks[2] if ph_only else all(record.masks)
                code = record.class_code or (''.join(str(int(v)) for v in record.labels) if all(record.masks) else '')
                if ph_only and not code and complete and record.labels[0] == 1:
                    code = '111' if record.labels[2] == 1 else '100'
                detail = {'class_code': code, 'complete_labels': complete,
                          **{f'y_{t}': record.labels[j] if record.masks[j] else None
                             for j, t in enumerate(('ph', 'pt', 'pht')) if t in prediction_tasks},
                          **{f'p_{t}': predictions[t][index] for t in predictions}}
                if prediction_path:
                    detail.update({k: values[index] for k, values in sample_gates.items()})
                    detail['fusion_alpha'] = sample_alphas[index] if alpha is not None else None
                for name, pair, _ in ((PH_HIERARCHY,) if ph_only else CONSTRAINTS):
                    if ph_only and (not complete or detail['y_ph'] != detail['y_pht']):
                        detail[f'{name}_excess'] = detail[f'{name}_violation'] = None
                        continue
                    margin = model.consistency_margin if margins is None else margins[name]
                    excess = max(detail['p_pht'] - detail[f'p_{pair}'] - margin, 0.0)
                    if margins is not None and prediction_path:
                        detail[f'{name}_margin'] = margin
                    detail[f'{name}_excess'] = excess
                    detail[f'{name}_violation'] = excess > 0
                details[index] = detail
                diagnostics.append(detail)
        if prediction_path:
            gates = output.routing[task][valid].cpu().tolist()
            indices = valid.nonzero().flatten().cpu().tolist()
            for index, prob, gate in zip(indices, probs, gates):
                record = raw['records'][index]
                rows.append({'source_file': record.source_file, 'source_row': record.source_row,
                             'source': record.source, 'split_type': record.split_type,
                             'peptide': record.peptide, 'hla': record.hla, 'tcr': record.tcr,
                             'label': float(raw['labels'][task][index]), 'probability': float(prob),
                             'fusion_beta_mean': (float(output.fusion_beta[index][batch['peptide_mask'][index].bool()].mean())
                                                  if output.fusion_beta is not None else None),
                             **details.get(index, {}),
                             **{f'expert_{j}': v for j, v in enumerate(gate)}})
    if not count:
        raise ValueError(f'{task}: no valid evaluation labels')
    if select_threshold:
        threshold, _ = select_mcc_threshold(labels, probabilities)
    metrics = compute_binary_metrics(labels, probabilities, loss=loss_sum / count, threshold=threshold).to_dict()
    metrics.update(positive_samples=int(sum(labels)), negative_samples=count - int(sum(labels)),
                   positive_fraction=sum(labels) / count)
    if prediction_path:
        target = Path(prediction_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=[*rows[0], 'prediction', 'threshold'])
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, 'prediction': int(row['probability'] >= threshold), 'threshold': threshold})
    result = {'metrics': metrics, 'threshold': float(threshold), 'routing': stats.result(), **fusion.result()}
    if task == 'pht':
        result['consistency'] = triplet_diagnostics(diagnostics, threshold, model.consistency_margin, ph_only=ph_only, margins=margins)
    return result


def evaluate_validation(model, loaders, precision):
    tasks = {task: evaluate_task(model, loader, task, precision=precision, select_threshold=True)
             for task, loader in loaders.items()}
    if not tasks:
        raise ValueError('Validation requires at least one task')
    mean_auroc = sum(value['metrics']['auroc'] for value in tasks.values()) / len(tasks)
    mean_aupr = sum(value['metrics']['aupr'] for value in tasks.values()) / len(tasks)
    score = (mean_auroc + mean_aupr) / 2
    if not math.isfinite(score):
        raise ValueError('All validation tasks need finite AUROC and AUPR')
    return {'tasks': tasks, 'score': score, 'selection_metric': 'mean_task_auroc_aupr',
            'mean_auroc': mean_auroc, 'mean_aupr': mean_aupr,
            'thresholds': {task: value['threshold'] for task, value in tasks.items()}}
