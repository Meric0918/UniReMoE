"""Aligned validation and benchmark reports for all five methods."""
import csv

import numpy as np
import torch
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

from .metrics import compute_binary_metrics
from .stage_MOE_data import ENTITIES
from .stage_MOE_evaluation import write_json

METHODS = ('consis', 'moe_pt', 'mean', 'task_prior', 'gate')
METRICS = ('auroc', 'aupr', 'accuracy', 'mcc', 'f1', 'nll', 'brier', 'ece')


def ranking(y, p):
    prec, recall, _ = precision_recall_curve(y, p)
    return dict(auroc=float(roc_auc_score(y, p)), aupr=float(auc(recall, prec)))


def selection(rows, p, alpha):
    ids = rows.scenario
    groups, scores = {}, []
    for i in np.unique(ids):
        m = ids == i
        key = format(i, f'0{rows.flags.shape[1]}b')
        groups[key] = {'alpha': float(alpha[m].mean()), 'samples': int(m.sum())}
        if len(np.unique(rows.y[m])) == 2:
            values = ranking(rows.y[m], p[m])
            groups[key].update(values)
            scores.append((values['auroc'] + values['aupr']) / 2)
    if not scores:
        raise ValueError('No two-class validation scenario')
    return float(np.mean(scores)), groups


@torch.inference_mode()
def predict(model, rows, device):
    model.eval()
    p, alpha = model(rows.tensor(device))
    if not torch.isfinite(p).all():
        raise FloatingPointError('Non-finite Gate output')
    c, t = rows.prob.T
    w = model.prior.item()
    return dict(consis=c, moe_pt=t, mean=(c + t) / 2,
                task_prior=w * c + (1-w) * t, gate=p.cpu().numpy()), alpha.cpu().numpy()


def describe(rows, pred, alpha, thresholds, mask):
    y, a = rows.y[mask], alpha[mask]
    result = dict(samples=len(y), positives=int(y.sum()), alpha_mean=float(a.mean()),
                  alpha_std=float(a.std()), alpha_gt_08=float((a > .8).mean()),
                  alpha_lt_02=float((a < .2).mean()),
                  alpha_quantiles=np.quantile(a, [.05, .25, .5, .75, .95]).tolist())
    for name, prob in pred.items():
        p = prob[mask]
        loss = -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-7, 1.)).mean()
        m = compute_binary_metrics(y, p, loss=float(loss), threshold=thresholds[name])
        result[name] = {k: float(getattr(m, k)) for k in METRICS}
    result['gate_minus'] = {name: {k: result['gate'][k] - result[name][k] for k in METRICS}
                            for name in METHODS[:-1]}
    return result


def report(folder, task, rows, model, checkpoint, device, *, strict_tcr=False):
    folder.mkdir(exist_ok=True, parents=True)
    thresholds = checkpoint['thresholds']
    pred, alpha = predict(model, rows, device)
    ids = rows.scenario
    names = ENTITIES[task]
    supported = model.supported.cpu().numpy()
    output = dict(task=task, epoch=checkpoint['epoch'], prior=model.prior.item(),
                  threshold_source='gate_validation_mcc', thresholds=thresholds,
                  all=describe(rows, pred, alpha, thresholds, slice(None)), by_scenario={})
    for i in np.unique(ids):
        group = describe(rows, pred, alpha, thresholds, ids == i)
        group['fallback'] = not bool(supported[i])
        output['by_scenario'][format(i, f'0{len(names)}b')] = group
    if strict_tcr:
        cold = ~rows.flags[:, names.index('tcr')]
        output['excluded_seen_tcr'] = int((~cold).sum())
        output['strict_tcr'] = describe(rows, pred, alpha, thresholds, cold)
    write_json(folder / 'metrics.json', output)
    with (folder / 'predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source_row', 'split_type', *names, 'label', *[e+'_seen' for e in names],
                         'fallback', 'alpha_consis', 'alpha_moe_pt', *['p_'+m for m in METHODS],
                         'threshold', 'prediction'])
        for i, p in enumerate(pred['gate']):
            writer.writerow([rows.source_row[i], rows.split_type[i], *rows.keys[i], int(rows.y[i]),
                             *rows.flags[i].astype(int), int(not supported[ids[i]]), alpha[i],
                             1 - float(alpha[i]), *[pred[m][i] for m in METHODS],
                             thresholds['gate'], int(p >= thresholds['gate'])])
    return output


def summarize(run, results):
    """Write paired deltas and the complete per-method table in the same order."""
    write_json(run / 'benchmark.json', results)
    text = ['# Sequential MoE Gate v1', '',
            '单元格为 AUROC / AUPR。α 是 Consis 的平均权重。strict_tcr 只保留两个专家都未见过的 TCR。',
            '', '| 测试集 | 样本数 | Consis | MOE_PT | 等权 | 任务固定 | Gate | α |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    with (run / 'benchmark.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['split', 'samples', 'alpha_mean', 'method', *METRICS,
                         *['gate_minus_method_'+k for k in METRICS]])
        for key, data in results.items():
            cells = []
            for m in METHODS:
                values = data[m]
                cells.append(f"{values['auroc']:.5f} / {values['aupr']:.5f}")
                writer.writerow([key, data['samples'], data['alpha_mean'], m,
                                 *[values[k] for k in METRICS],
                                 *[data['gate'][k] - values[k] for k in METRICS]])
            text.append(f"| {key} | {data['samples']} | " + ' | '.join(cells)
                        + f" | {data['alpha_mean']:.4f} |")
    text.extend(['', '所有方法各自使用 Gate 留出集选定的 MCC 阈值。原验证集也曾用于专家选模。',
                 '完整指标与差值保存在 benchmark.csv。差值为 Gate 减去对应方法，NLL、Brier、ECE 越低越好。'])
    (run / 'benchmark.md').write_text('\n'.join(text) + '\n')
