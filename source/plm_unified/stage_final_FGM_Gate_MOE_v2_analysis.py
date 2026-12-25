"""Paired diagnostics for routing, strategy preference and predictive quality."""
import csv

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

from .stage_final_FGM_Gate_v1 import RECEPTOR, SCENARIOS
from .stage_final_FGM_Gate_v1_trainer import describe, predict
from .stage_final_FGM_Gate_MOE_v2 import MODES, STATS
from .stage_final_evaluation import write_json


def groups(data):
    yield 'all', slice(None)
    scenario = data.scenario
    for i in np.unique(scenario):
        yield SCENARIOS[i], scenario == i


def variables(inputs):
    j, h, s, e = inputs[:, 4:].T
    return {**dict(zip(STATS, (j, h, s, e))), 'shared_diff': j - s, 'entropy_diff': h - e}


def bin_edges(train):
    return {name: {k: np.quantile(x[mask], [.2, .4, .6, .8]).tolist()
                   for k, x in variables(train.inputs).items()}
            for name, mask in groups(train)}


def nll(y, p):
    prob = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return -np.log(np.where(y == 1, prob, 1 - prob))


def correlation(x, y):
    if len(x) < 3:
        return {'rho': None, 'reason': 'fewer than three rows'}
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return {'rho': None, 'reason': 'constant input'}
    return {'rho': float(spearmanr(x, y).statistic)}


def associations(x, a1, a2, advantage, gain, edges):
    result = {'samples': len(x), 'features': {}}
    for key, values in variables(x).items():
        measures = {'alpha_v1': a1, 'alpha_v2': a2, 'alpha_change': a2 - a1,
                    'joint_nll_advantage': advantage}
        entry = {'spearman': {k: correlation(values, v) for k, v in measures.items()},
                 'edges': edges.get(key), 'bins': []}
        result['features'][key] = entry
        if key not in edges:
            entry['reason'] = 'no training support'
            continue
        bins = np.searchsorted(edges[key], values, side='right')
        for i in range(5):
            mask = bins == i
            row = {'quintile': i + 1, 'samples': int(mask.sum())}
            if mask.any():
                row.update(alpha_v1=float(a1[mask].mean()), alpha_v2=float(a2[mask].mean()),
                           joint_better=float((advantage[mask] > 0).mean()),
                           tie_fraction=float((advantage[mask] == 0).mean()),
                           joint_nll_advantage=float(advantage[mask].mean()),
                           v2_nll_gain=float(gain[mask].mean()))
            entry['bins'].append(row)
    return result


def shuffled_inputs(x, scenario, rng):
    shuffled = x.copy()
    for i in np.unique(scenario):
        rows = np.flatnonzero(scenario == i)
        shuffled[rows, 4:] = x[rng.permutation(rows), 4:]
    return shuffled


def quality(y, p):
    values = {'nll': float(nll(y, p).mean()), 'auroc': None, 'aupr': None}
    if len(np.unique(y)) == 2:
        precision, recall, _ = precision_recall_curve(y, p)
        values.update(auroc=float(roc_auc_score(y, p)), aupr=float(auc(recall, precision)))
    return values


@torch.inference_mode()
def permutation(model, data, device, settings, original, alpha):
    """Shuffle all four features together within scenario, never labels or scores."""
    rng = np.random.default_rng(settings.permutation_seed)
    strata = dict(groups(data))
    scenario = data.scenario
    base = {k: quality(data.labels[m], original[m]) for k, m in strata.items()}
    runs = {k: [] for k in strata}
    model.eval()
    for _ in range(settings.permutations):
        x = shuffled_inputs(data.inputs, scenario, rng)
        p, a = model(torch.from_numpy(x).to(device))
        p, a = p.cpu().numpy(), a.cpu().numpy()
        for name, mask in strata.items():
            q = quality(data.labels[mask], p[mask])
            change = {k: None if v is None else (v - base[name][k]) * (1 if k == 'nll' else -1)
                      for k, v in q.items()}
            change['abs_alpha_change'] = float(np.abs(a[mask] - alpha[mask]).mean())
            runs[name].append(change)
    result = {'seed': settings.permutation_seed, 'repeats': settings.permutations,
              'definition': 'AUROC/AUPR original minus shuffled; NLL shuffled minus original',
              'groups': {}}
    for name, trials in runs.items():
        stats = {}
        for k in trials[0]:
            values = [row[k] for row in trials if row[k] is not None]
            stats[k] = ({'mean': float(np.mean(values)), 'std': float(np.std(values))}
                        if values else {'mean': None, 'std': None, 'reason': 'one class'})
        result['groups'][name] = {'original': base[name], 'changes': stats, 'trials': trials}
    return result


def write_rows(path, task, data, predictions, a1, a2, threshold, advantage, gain):
    with path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source_row', 'split_type', 'peptide', RECEPTOR[task], 'label',
                         'peptide_seen', 'receptor_seen', 'scenario', 'p_joint', 'p_sequential',
                         *(f'{m}_expert_{i}' for m in MODES for i in range(4)), *STATS,
                         'alpha_v1', 'alpha_joint', 'alpha_sequential', 'alpha_change',
                         'probability_v1', 'probability', 'prediction', 'threshold',
                         'joint_nll_advantage', 'v2_nll_gain'])
        scenario = data.scenario
        for i, x in enumerate(data.inputs):
            # numpy.float32 prints a shortened decimal, which can move a threshold tie.
            p = float(predictions['gate_v2'][i])
            writer.writerow([data.source_row[i], data.split_type[i], data.peptide[i],
                             data.receptor[i], int(data.labels[i]), int(x[0]), int(x[1]),
                             SCENARIOS[scenario[i]], *x[2:4].tolist(), *data.routes[i].ravel().tolist(),
                             *x[4:].tolist(), float(a1[i]), float(a2[i]), 1 - float(a2[i]),
                             float(a2[i]) - float(a1[i]), float(predictions['gate_v1'][i]),
                             p, int(p >= threshold), threshold,
                             advantage[i], gain[i]])


def figures(folder, data, analysis, a1, a2):
    from matplotlib.figure import Figure
    folder.mkdir(exist_ok=True)
    strata = dict(groups(data))
    keys = list(analysis['all']['features'])
    targets = ['alpha_v1', 'alpha_v2', 'alpha_change', 'joint_nll_advantage']
    fig = Figure(figsize=(4.2 * len(strata), 5.2), layout='constrained')
    axes = fig.subplots(1, len(strata), squeeze=False)[0]
    for ax, name in zip(axes, strata):
        table = analysis[name]['features']
        r = np.array([[table[k]['spearman'][t]['rho'] for t in targets] for k in keys], float)
        im = ax.imshow(r, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        ax.set_xticks(range(4), ['v1 alpha', 'v2 alpha', 'delta alpha', 'Joint advantage'],
                      rotation=32, ha='right')
        ax.set_yticks(range(len(keys)), keys if name == 'all' else [])
        ax.set_title(name.replace('_', ' ').title())
        for (i, j), v in np.ndenumerate(r):
            ax.text(j, i, f'{v:.2f}' if np.isfinite(v) else 'n/a', ha='center', va='center',
                    color='white' if abs(v) > .55 else '#152539')
    fig.colorbar(im, ax=axes.tolist(), shrink=.75, label='Spearman rho')
    fig.savefig(folder / 'spearman.png', dpi=140)

    fig = Figure(figsize=(4 * len(strata), 3.4), layout='constrained')
    for ax, (name, mask) in zip(fig.subplots(1, len(strata), squeeze=False)[0], strata.items()):
        for a, label, color in ((a1, 'v1', '#62738a'), (a2, 'v2', '#008676')):
            ax.hist(a[mask], bins=np.linspace(0, 1, 26), label=label, color=color,
                    histtype='step', linewidth=2)
        ax.set(title=name.replace('_', ' ').title(), xlabel='Joint weight', ylabel='Rows')
        ax.legend(frameon=False)
    fig.savefig(folder / 'weights.png', dpi=140)

    fig = Figure(figsize=(12, 6.6), layout='constrained')
    for ax, k in zip(fig.subplots(2, 3).flat, keys):
        for name in strata:
            bins = analysis[name]['features'][k]['bins']
            if bins:
                ax.plot(range(1, 6), [b.get('v2_nll_gain', np.nan) for b in bins],
                        marker='o', label=name.replace('_', ' '))
        ax.axhline(0, color='gray', ls=':', lw=1)
        ax.set(title=k.replace('_', ' '), xticks=range(1, 6), xlabel='Training quintile',
               ylabel='NLL v1 minus v2')
    fig.get_layout_engine().set(rect=(0, .07, 1, .93))
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc='lower center',
               frameon=False, ncol=len(strata), fontsize=9)
    fig.savefig(folder / 'quintile_gain.png', dpi=140)


def markdown(folder, report, perm, smoke):
    def fmt(x):
        return '—' if x is None or not np.isfinite(x) else f'{x:.5f}'

    header = f"# {report['task'].upper()} · {folder.name} · 路由与融合对照"
    lines = [header, '']
    if smoke:
        lines += ['**小规模流程验证。v2 仅用抽样数据训练，分数不能用于判断正式效果。**', '']
    lines += [f"本组共 {report['all']['samples']} 条。正的路由置换降幅表示打乱路由后表现变差。",
              '', '| 方法 | AUROC | AUPR | MCC | F1 | Accuracy | NLL | Brier | ECE |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in ('joint', 'sequential', 'mean', 'task_prior', 'gate_v1', 'gate_v2', 'v2_minus_v1'):
        lines.append('| ' + k + ' | ' + ' | '.join(fmt(v) for v in report['all'][k].values()) + ' |')
    lines += ['', '| 场景 | 行数 | v1 α | v2 α | ΔAUROC | ΔAUPR | 置换 AUROC 降幅 | 置换 NLL 增量 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, item in report['by_scenario'].items():
        changes = perm['groups'][name]['changes']
        delta = item['v2_minus_v1']
        values = [item['alpha_v1_mean'], item['alpha_mean'], delta['auroc'], delta['aupr'],
                  changes['auroc']['mean'], changes['nll']['mean']]
        lines.append(f"| {name} | {item['samples']} | " + ' | '.join(map(fmt, values)) + ' |')
    lines += ['', 'Δ 为 v2 减 v1。相对误差为 Sequential NLL 减 Joint NLL，正值表示 Joint 更优。',
              '分箱边界来自 Gate 训练集。相关性与场景内置换反映关联和依赖程度，不能单独证明因果。',
              '', '![场景内相关性](figures/spearman.png)', '', '![权重分布](figures/weights.png)',
              '', '![分箱收益](figures/quintile_gain.png)', '']
    (folder / 'comparison.md').write_text('\n'.join(lines), encoding='utf-8')


@torch.inference_mode()
def report_predictions(folder, task, data, model, checkpoint, v1, device, settings):
    folder.mkdir(parents=True, exist_ok=True)
    thresholds = checkpoint['thresholds']
    pj, ps = data.inputs[:, 2:4].T
    p1, a1 = v1.eval()(torch.from_numpy(data.inputs[:, :4]).to(device))
    p1, a1 = p1.cpu().numpy(), a1.cpu().numpy()
    p2, a2 = predict(model, data, device)
    prior = model.prior.item()
    preds = {'joint': pj, 'sequential': ps, 'mean': (pj + ps) / 2,
             'task_prior': prior * pj + (1 - prior) * ps, 'gate_v1': p1, 'gate_v2': p2}
    if not all(np.isfinite(p).all() for p in preds.values()):
        raise ValueError('Nonfinite paired prediction')
    y = data.labels
    advantage = nll(y, ps) - nll(y, pj)
    gain = nll(y, p1) - nll(y, p2)

    def summary(mask):
        s = describe(data, preds, a2, thresholds, mask)
        s['alpha_v1_mean'] = float(a1[mask].mean())
        s['v2_minus_v1'] = {k: v - s['gate_v1'][k] for k, v in s['gate_v2'].items()}
        return s

    report = dict(task=task, smoke=settings.smoke, thresholds=thresholds, prior=prior,
                  v1_epoch=checkpoint['v1_epoch'], v2_epoch=checkpoint['epoch'],
                  all=summary(slice(None)), by_scenario={}, by_split={})
    analysis = {}
    for name, mask in groups(data):
        if name != 'all':
            report['by_scenario'][name] = summary(mask)
        analysis[name] = associations(data.inputs[mask], a1[mask], a2[mask], advantage[mask],
                                      gain[mask], checkpoint['bins'].get(name, {}))
    for name in np.unique(data.split_type):
        report['by_split'][str(name)] = summary(data.split_type == name)
    eligible = [s for s in report['by_scenario'].values() if np.isfinite(s['gate_v2']['auroc'])]
    report['scenario_macro_score'] = {
        k: float(np.mean([(s[k]['auroc'] + s[k]['aupr']) / 2 for s in eligible]))
        if eligible else None for k in preds}
    perm = permutation(model, data, device, settings, p2, a2)
    write_json(folder / 'metrics.json', report)
    write_json(folder / 'routing_analysis.json', analysis)
    write_json(folder / 'permutation_importance.json', perm)
    write_rows(folder / 'predictions.csv', task, data, preds, a1, a2, thresholds['gate_v2'],
               advantage, gain)
    figures(folder / 'figures', data, analysis, a1, a2)
    markdown(folder, report, perm, settings.smoke)
    print(f"{task} {folder.name}: {len(y)} rows, scores {report['scenario_macro_score']}", flush=True)
    return report
