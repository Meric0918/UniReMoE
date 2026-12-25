"""Build a Chinese Markdown report and plot from verified benchmark results."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
TASKS = ('ph', 'pt', 'pht')


def fmt(value, digits=6):
    return '—' if value is None or not math.isfinite(value) else f'{value:.{digits}f}'


def pct(value):
    return '—' if value is None else f'{value * 100:.2f}%'


def table(lines, headers, rows):
    lines.extend(['| ' + ' | '.join(headers) + ' |',
                  '| ' + ' | '.join(['---'] * len(headers)) + ' |'])
    lines.extend('| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in rows)
    lines.append('')


def main():
    report = json.loads((OUT / 'metrics.json').read_text())
    results = report['results']
    expected = {f'{task}/{p.stem}' for task in TASKS
                for p in (Path(report['benchmark_root']) / task.upper() / 'benchmarks').glob('test_*.csv')}
    assert set(results) == expected
    assert all(v['prediction_verification']['metrics_match'] for v in results.values())
    total_raw = sum(v['data']['input_rows'] for v in results.values())
    total = sum(v['metrics']['samples'] for v in results.values())
    invalid = sum(v['data']['invalid_sequence_rows'] for v in results.values())
    duplicates = sum(v['data']['duplicates'] for v in results.values())
    summary = []
    for task in TASKS:
        values = [v for k, v in results.items() if k.startswith(task + '/')]
        item = {'task': task.upper(), 'benchmark_files': len(values),
                'retained_rows_sum': sum(v['metrics']['samples'] for v in values)}
        for metric in ('auroc', 'aupr', 'accuracy', 'mcc', 'f1'):
            finite = [v['metrics'][metric] for v in values if v['metrics'][metric] is not None]
            item[metric + '_benchmark_macro_mean'] = float(np.mean(finite)) if finite else None
            item[metric + '_valid_benchmarks'] = len(finite)
        summary.append(item)
    with (OUT / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for ax, task in zip(axes, TASKS):
        selected = [(k.split('/')[1].removeprefix('test_'), v)
                    for k, v in results.items() if k.startswith(task + '/')]
        x = np.arange(len(selected))
        for offset, (metric, color, label) in zip((-.24, 0, .24), (
                ('auroc', '#377cb8', 'AUROC'), ('aupr', '#3c9b77', 'PR-AUC'),
                ('mcc', '#d99044', 'MCC'))):
            values = [v['metrics'][metric] if v['metrics'][metric] is not None else np.nan
                      for _, v in selected]
            ax.bar(x + offset, values, .23, color=color, label=label)
        ax.scatter(x, [v['metrics']['positive_fraction'] for _, v in selected],
                   marker='D', color='#333333', s=22, label='Positive fraction', zorder=4)
        lower = min(-.1, min(v['metrics']['mcc'] for _, v in selected) - .05)
        ax.set(xticks=x, xticklabels=[k.replace('unseen_', '') for k, _ in selected],
               ylim=(lower, 1.08), title=task.upper(), xlabel='Unseen split', ylabel='Metric')
        ax.tick_params(axis='x', labelrotation=20)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
    axes[0].legend(fontsize=9, loc='lower right')
    fig.suptitle('Best round 23 / original dataset benchmarks / saved validation thresholds', fontsize=14)
    fig.savefig(OUT / 'benchmark_metrics.png', dpi=180)
    fig.savefig(OUT / 'benchmark_metrics.svg')
    plt.close(fig)

    lines = ['# Stage Standard MoE 最佳模型：PH、PT、PHT Benchmark 测试报告', '',
             f'生成时间：{report["completed_at"]}。本报告使用 SwanLab run `{report["swanlab_run_id"]}` '
             f'的第 **{report["checkpoint_epoch"]} 轮最佳模型**，直接读取 `dataset/PH/benchmarks`、'
             '`dataset/PT/benchmarks`、`dataset/PHT/benchmarks` 下全部 `test_*.csv`。', '',
             f'共评估 **{len(results)} 个测试文件**，原始 {total_raw:,} 行；按训练时相同的序列规则过滤 '
             f'{invalid:,} 行无效序列、去重 {duplicates:,} 行，保留 **{total:,} 个文件内样本**。'
             '这里的总数是各文件样本数之和，不表示跨文件去重后的独立样本数。', '',
             '## 1. 测试结果', '',
             '主表使用检查点中固定的验证集 MCC 最优阈值，未在任何测试集上重新搜索阈值、校准或选模。'
             'PR-AUC 为 precision–recall 曲线的梯形积分，与训练选模口径相同；不是 average precision。'
             '正例比例用于辅助解读类别不平衡，单类别数据的 AUROC 和 PR-AUC 记为“—”。', '']
    table(lines, ['任务 / 测试集', 'N', '正例比例', 'AUROC', 'PR-AUC', 'Accuracy', 'F1', 'MCC'],
          [[k, f'{v["metrics"]["samples"]:,}', pct(v['metrics']['positive_fraction']),
            *[fmt(v['metrics'][m]) for m in ('auroc', 'aupr', 'accuracy', 'f1', 'mcc')]]
           for k, v in results.items()])
    lines.extend(['![Benchmark 测试指标](benchmark_metrics.png)', '',
                  '### 按任务的 benchmark 宏平均', '',
                  '以下对同一任务的各 benchmark 指标做等权算术平均；缺失指标不计入该指标的平均。'
                  '这不是合并预测后重算的指标，也不是训练选模使用的验证集分数。', ''])
    table(lines, ['任务', '文件数', 'N 合计', 'AUROC', 'PR-AUC', 'Accuracy', 'F1', 'MCC'],
          [[r['task'], r['benchmark_files'], f'{r["retained_rows_sum"]:,}',
            *[fmt(r[m + '_benchmark_macro_mean']) for m in ('auroc', 'aupr', 'accuracy', 'f1', 'mcc')]]
           for r in summary])
    lines.extend(['### 结果解读', ''])
    for task in TASKS:
        pairs = [(k, v['metrics']['aupr']) for k, v in results.items()
                 if k.startswith(task + '/') and v['metrics']['aupr'] is not None]
        if pairs:
            best, worst = max(pairs, key=lambda x: x[1]), min(pairs, key=lambda x: x[1])
            lines.append(f'- {task.upper()}：最高 PR-AUC 为 `{best[0]}` 的 **{best[1]:.6f}**；'
                         f'最低为 `{worst[0]}` 的 **{worst[1]:.6f}**。')
    hla = results['pht/test_unseen_hla']['metrics']
    triple = results['pht/test_unseen_triple']['metrics']
    lines.extend([
        f'- **主要短板是 PHT unseen HLA**：AUROC {hla["auroc"]:.6f}、PR-AUC {hla["aupr"]:.6f}、'
        f'MCC {hla["mcc"]:.6f}，在保存阈值下正例召回率仅 {pct(hla["recall"])}。'
        'AUROC 和 PR-AUC 不依赖分类阈值，因此该集的排序能力不足不能仅靠更换阈值解决。',
        f'- PHT unseen triple 的 AUROC 为 {triple["auroc"]:.6f}、PR-AUC 为 {triple["aupr"]:.6f}，'
        f'但固定阈值下 Recall 为 {pct(triple["recall"])}，说明排序指标与实际召回应同时报告。',
        '- PHT unseen TCR 的高分需结合冷启动审计解读：其中 3 个唯一 TCR 在其他任务训练池中已见；'
        '本报告没有删去这些样本，也没有将整个文件标为严格跨任务 TCR 冷启动。',
    ])
    lines.extend(['', '本次各测试文件的正负样本比例均为 1:1；不同划分的序列、实体和来源构成不同，'
                  '不能仅按 PR-AUC 大小把某种实体泛化能力直接排序。'
                  'PH unseen pair 仅有 64 条样本，相关结果和等权宏平均应结合样本量解读。'
                  '文件名中的 unseen 声明是否对整个多任务训练池成立，见第 4 节。', '',
                  '## 2. 模型、阈值与运行设置', ''])
    table(lines, ['项目', '值'], [
        ['Checkpoint', f'`{report["checkpoint"]}`'],
        ['Checkpoint SHA-256', f'`{report["checkpoint_sha256"]}`'],
        ['架构', f'`{report["architecture"]}`'],
        ['最佳轮次 / global step', f'{report["checkpoint_epoch"]} / {report["global_step"]}'],
        ['验证选模指标', f'三任务 PR-AUC 等权均值：{report["validation_selection_score"]:.9f}'],
        ['下游参数 / 专家参数', f'{report["parameters"]:,} / {report["expert_parameters"]:,}'],
        ['路由温度 / 一致性 margin', f'{report["temperature"]} / {report["consistency_margin"]}'],
        ['训练与验证数据指纹', f'`{report["data_fingerprint"]}`'],
        ['GPU / Torch / CUDA runtime', f'{report["environment"]["gpu"]} / {report["environment"]["torch"]} / {report["environment"]["cuda_runtime"]}'],
        ['精度 / batch size / workers / seed', f'{report["environment"]["mixed_precision"]} / {report["environment"]["eval_batch_size"]} / {report["environment"]["num_workers"]} / {report["environment"]["seed"]}'],
        ['总耗时（包括审计、推理和 CSV 校验）', f'{report["total_seconds"]:.1f} 秒'],
    ])
    table(lines, ['任务', '固定验证阈值'], [[t.upper(), f'{report["thresholds"][t]:.12g}'] for t in TASKS])
    lines.extend(['所有序列使用训练时的冻结 PLM 残基缓存；逐项检查编码器指纹、缓存维度和序列覆盖，'
                  '严格加载下游模型权重。评估时关闭 dropout，并沿用训练验证时的 bf16 推理设置。', '',
                  '## 3. 数据处理与标签分布', '',
                  '序列合法性、长度上限、归一化及文件内去重规则复用训练阶段的数据读取器。'
                  '所有被剔除的原始行号和原因记录在 [benchmark_audit.json](benchmark_audit.json)。', ''])
    table(lines, ['任务 / 测试集', '原始行', '无效序列', '重复行', '保留行', '正例', '负例'],
          [[k, *[v['data'][name] for name in ('input_rows', 'invalid_sequence_rows', 'duplicates',
                                             'retained_rows', 'positive_rows', 'negative_rows')]]
           for k, v in results.items()])
    lines.extend(['## 4. 样本重叠与冷启动审计', '',
                  '审计读取 checkpoint 实际使用的 `training_logs/stage_final_20261110_160519/data` '
                  '下 PH、PT、PHT 的训练和验证文件。'
                  '所有 benchmark 均检查本任务的完整输入组合是否与实际训练或验证集重叠；'
                  'PH、PT 还检查 PHT 辅助监督投影到对应二元配对后是否造成训练泄漏。', ''])
    table(lines, ['任务 / 测试集', '完整组合重叠：训练', '完整组合重叠：验证', '含 PHT 投影的训练配对重叠'],
          [[k, v['data']['native_supervision_overlap']['train'],
            v['data']['native_supervision_overlap']['val'],
            v['data']['projected_training_pair_overlap'] if v['data']['projected_training_pair_overlap'] is not None else '不适用']
           for k, v in results.items()])
    cold_rows, nonstrict = [], []
    for key, value in results.items():
        cold = value['cold_audit']
        entity = cold['claimed_cold_entity']
        if entity:
            stats = cold[entity]
            strict = stats['strict_cold_eligible']
            cold_rows.append([key, entity, stats['unique_entities'], stats['seen_in_any_training_task'],
                              '是' if strict else '否'])
            if not strict:
                nonstrict.append(key)
        else:
            entities = [e for e in ('peptide', 'hla', 'tcr') if e in cold]
            all_cold = all(cold[e]['strict_cold_eligible'] for e in entities)
            cold_rows.append([key, 'pair / triple 组合', '—', '—',
                              '所有组成实体也均未见' if all_cold else '完整组合未见，实体可能已见'])
    table(lines, ['任务 / 测试集', '文件名声称未见的实体', '唯一实体数', '在任一任务训练池中已见', '严格跨任务实体冷启动'], cold_rows)
    table(lines, ['任务 / 测试集', 'peptide：唯一 / 已见', 'HLA：唯一 / 已见', 'TCR：唯一 / 已见'],
          [[key, *[f'{value["cold_audit"][e]["unique_entities"]} / {value["cold_audit"][e]["seen_in_any_training_task"]}'
                    if e in value['cold_audit'] else '不适用' for e in ('peptide', 'hla', 'tcr')]]
           for key, value in results.items()])
    if nonstrict:
        lines.extend(['**以下划分不能解释为严格的跨任务实体冷启动：** ' + '、'.join(f'`{k}`' for k in nonstrict) + '。'
                      '其测试组合虽未见，部分目标实体已通过其他任务进入训练。', ''])
    overlap_path = OUT / 'pht_unseen_tcr_overlap_details.json'
    if overlap_path.exists():
        overlap = json.loads(overlap_path.read_text())
        n = results['pht/test_unseen_tcr']['metrics']['samples']
        lines.extend([
            f'进一步核对发现，这 {overlap["overlap_unique_tcrs"]} 个 TCR 来自 PT 训练池，涉及 '
            f'{overlap["overlap_test_rows"]} / {n:,} 条测试记录（{overlap["overlap_test_rows"] / n * 100:.4f}%）。'
            '该重叠比例很小，本报告不将高分归因于这几条记录；具体序列和任务来源见 '
            '[重叠详情](pht_unseen_tcr_overlap_details.json)。', ''])
    lines.extend(['所有实体的完整审计结果（peptide、HLA、TCR）见 [benchmark_audit.json](benchmark_audit.json)。', '',
                  '## 5. 固定阈值下的错误构成与概率校准', ''])
    table(lines, ['任务 / 测试集', 'Precision', 'Recall', 'Specificity', 'TP', 'FP', 'TN', 'FN'],
          [[k, *[fmt(v['metrics'][m]) for m in ('precision', 'recall', 'specificity')],
            *[v['confusion_matrix'][m] for m in ('tp', 'fp', 'tn', 'fn')]] for k, v in results.items()])
    table(lines, ['任务 / 测试集', 'BCE（logits）', 'NLL（概率）', 'Brier', 'ECE'],
          [[k, *[fmt(v['metrics'][m]) for m in ('loss', 'nll', 'brier', 'ece')]] for k, v in results.items()])
    lines.extend(['BCE 直接从 logits 计算；NLL 从截断到 `[1e-7, 1-1e-7]` 的概率计算，极端预测下两者可能不同。'
                  'ECE 使用 15 个等样本数分箱，以概率 0.5 定义类别和置信度，沿用项目实现；'
                  '它不使用任务的 MCC 最优阈值。', '',
                  '### 预先固定阈值 0.5 的辅助对照', '',
                  '本表仅展示统一阈值 0.5 的结果，帮助判断从验证到测试的阈值迁移问题；'
                  '主结果仍使用 checkpoint 阈值，不根据测试表现选择阈值。', ''])
    table(lines, ['任务 / 测试集', '保存阈值 Accuracy', '0.5 Accuracy', '保存阈值 F1', '0.5 F1', '保存阈值 MCC', '0.5 MCC'],
          [[k, *[fmt(metrics[m]) for m in ('accuracy', 'f1', 'mcc')
                  for metrics in (v['metrics'], v['metrics_at_fixed_0_5'])]] for k, v in results.items()])
    lines.extend(['## 6. PHT 类别表现与一致性', '',
                  '`class_code` 按 `(PH, PT, PHT)` 排列。`111` 报告召回率，其他类别报告 PHT 假阳性率；'
                  '样本数为 0 的类别记为“—”。', ''])
    class_rows, constraint_rows = [], []
    for key, value in results.items():
        if 'consistency' not in value:
            continue
        for code, stats in value['consistency']['classes'].items():
            class_rows.append([key, code, stats['samples'],
                               'Recall' if code == '111' else 'FPR',
                               pct(stats.get('recall', stats.get('false_positive_rate')))])
        for name, scopes in value['consistency']['constraints'].items():
            for scope, stats in scopes.items():
                constraint_rows.append([key, name, scope, stats['samples'],
                                        pct(stats['violation_rate']), fmt(stats['mean_excess'])])
    table(lines, ['PHT 测试集', '类别', 'N', '指标', '值'], class_rows)
    lines.extend(['`hierarchy` 检查 `pPHT > pPH + 0.05`；`pt_implication` 检查 `pPHT > pPT + 0.05`。'
                  '`all` 表示所有样本；`applicable` 是具有完整标签且符合该定向约束的样本，'
                  '`positive` 和 `negative` 是其中的正、负类别子集。违反率基于连续概率，与分类阈值无关。', ''])
    table(lines, ['PHT 测试集', '约束', '范围', 'N', '违反率', '平均超出量'], constraint_rows)
    lines.extend(['## 7. 当前任务分支的专家平均权重', '',
                  '这里只列出与测试任务同名分支的路由结果；PHT 输入下 PH、PT 分支的路由和融合统计也保存在 metrics.json。'
                  '每个样本选择两个专家，平均权重包含未选择时的零权重，各行约等于 100%。', ''])
    table(lines, ['任务 / 测试集', 'E0', 'E1', 'E2', 'E3', '平均路由熵'],
          [[k, *[pct(w) for w in v['routing'][k.split('/')[0]]['mean_weights']],
            fmt(v['routing'][k.split('/')[0]]['mean_entropy'])] for k, v in results.items()])
    lines.extend(['## 8. 复现与产物', '',
                  '从项目根目录执行：', '', '```bash',
                  'OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \\',
                  '  /home/mjp/miniconda3/envs/unifyimmun/bin/python \\',
                  '  reports/stage_standard_moe/run_o2ohcvou_benchmarks_20261111/run_benchmarks.py \\',
                  '  --checkpoint trained_model/PLM_Stage_standard_moe/seed_42/sequential_20261110_220010/best.pt \\',
                  '  --config training_logs/stage_standard_moe_20261110_220010/config.yaml \\',
                  '  --benchmark-root dataset --device cuda --num-workers 2 \\',
                  '  --output-dir reports/stage_standard_moe/run_o2ohcvou_benchmarks_reproduce',
                  '```', '',
                  '本次原始运行参数和环境保存在 [metrics.json](metrics.json)；有效配置见 '
                  '[effective_config.json](effective_config.json)，完整运行日志见 [evaluation.log](evaluation.log)。', '',
                  '- [metrics.json](metrics.json)：所有指标、混淆矩阵、模型哈希、环境、耗时、路由、融合和一致性统计。',
                  '- [summary.csv](summary.csv)：按任务等权 benchmark 宏平均。',
                  '- [training_audit.json](training_audit.json)：实际训练与验证数据审计。',
                  '- [benchmark_audit.json](benchmark_audit.json)：原始测试文件 SHA-256、过滤记录、重叠与冷启动审计。',
                  '- [benchmark_metrics.png](benchmark_metrics.png) / [SVG](benchmark_metrics.svg)：测试指标图。', ''])
    for key, value in results.items():
        lines.append(f'- `{key}` 逐样本预测：[{value["prediction_file"]}]({value["prediction_file"]})。')
    lines.extend(['', '## 9. 验证与解释边界', '',
                  '- 全部测试文件均完整推理，无抽样限制；样本数与过滤后数据逐文件一致。',
                  '- 从保存的预测 CSV 重新计算 AUROC、PR-AUC、Accuracy、MCC、F1、Precision、Recall、Specificity、NLL、Brier 和 ECE，均与推理结果一致。',
                  '- 逐行检查保存预测等于 `probability >= checkpoint_threshold`，并确认所有文件使用该任务相同的保存阈值。',
                  '- 评估前后 checkpoint SHA-256 一致，未修改权重、训练数据或源 benchmark。',
                  '- 本报告是单个 seed、单个已选 checkpoint 的测试结果，没有多种子显著性检验。',
                  '- 实体冷启动按标准化序列的完全一致性检查；没有额外按序列相似度或同源性聚类排除训练近邻。',
                  '- 本次范围仅为三个任务 `benchmarks/test_*.csv`，不包含各任务顶层 `test.csv`、`new` 或 PHT `balanced_test`。', ''])
    (OUT / 'benchmark_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'report': str(OUT / 'benchmark_report.md'), 'files': len(results),
                      'input_rows': total_raw, 'retained_rows': total,
                      'invalid_rows': invalid, 'duplicates': duplicates,
                      'summary': summary}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
