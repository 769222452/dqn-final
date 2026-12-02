"""Descriptive V4Q development-set analysis; no network/causal success claim."""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from .joint_plan import methods
from .plan_identity import PlanStore, content_hash, file_sha256


def _write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def _ci(x):
    x = np.asarray(x, float)
    if not len(x):
        return [None, None]
    rng = np.random.default_rng(1729)
    means = x[rng.integers(0, len(x), size=(10000, len(x)))].mean(axis=1)
    return np.quantile(means, [.025, .975]).tolist()


def report(old, out):
    from .joint_experiment import read, save
    out, old = Path(out), Path(old)
    dst = out/'report'; dst.mkdir(parents=True, exist_ok=True)
    manifest = read(out/'identity.json')
    selected = read(out/'selected_cases.json')
    ids = [c['case'] for c in selected]
    strata = {c['case']: c['stratum'] for c in selected}
    store = PlanStore(out/'store', manifest, plan_count=12)
    records = []
    missing = []
    for c in ids:
        for m in methods():
            key = dict(case=c, method=m['id'])
            path = out/'store/results/flights'/(content_hash(key)+'.json')
            if not path.exists():
                missing.append(key); continue
            envelope = read(path)
            row = store.read_result('flights', key, envelope['dependency_identity'])
            for rel, expected in row['files'].items():
                if file_sha256(out/rel) != expected:
                    raise RuntimeError('Evidence digest mismatch: '+rel)
            records.append(row)
    oldrows = [json.loads(s) for s in (old/'plan_labels.jsonl').open(encoding='utf-8')]
    oldrows = [r for r in oldrows if r['t'] == 0]
    best = max(range(16), key=lambda p: (np.mean([r['G'] for r in oldrows if r['plan'] == p]), -p))
    reused = [dict(r, method=f"OLD_{r['plan']:02d}", stratum=strata[r['case']]) for r in oldrows if r['case'] in ids]
    fields = ['case', 'stratum', 'method', 'hit', 'G', 'range_km', 'V_end', 'dD_km', 'dV_mps',
              't_end', 'failure_category', 'physical_violation', 'total_failure', 'n_switches', 'wall_s']
    flat = [{k: r.get(k) for k in fields} | dict(
        oracle_attempts=r['evidence_stats']['oracle_attempts'], oracle_accepted=r['evidence_stats']['oracle_accepted'],
        nominal_predictions=r.get('controller', {}).get('nominal_predictions'),
        nominal_prediction_wall_s=r.get('controller', {}).get('nominal_prediction_wall_s')) for r in records+reused]
    _write_csv(dst/'all_flights.csv', flat)
    table = []
    for name in ['OLD_04', f'OLD_{best:02d}']+[m['id'] for m in methods()]:
        if any(r['method'] == name and r['stratum'] == 'all' for r in table):
            continue
        for stratum in ['all', 'M', 'F']:
            rr = [r for r in records+reused if r['method'] == name and (stratum == 'all' or r['stratum'] == stratum)]
            if not rr:
                continue
            # Never exclude failed flights from the principal performance table.
            table.append(dict(method=name, stratum=stratum, n=len(rr), hits=sum(r['hit'] for r in rr),
                hit_rate=float(np.mean([r['hit'] for r in rr])), mean_G=float(np.mean([r['G'] for r in rr if r['G'] is not None])),
                mean_abs_dD_km=float(np.mean([abs(r['dD_km']) for r in rr])),
                mean_abs_dV_mps=float(np.mean([abs(r['dV_mps']) for r in rr])),
                physical_violations=sum(r['physical_violation'] for r in rr),
                other_failures=sum(r['total_failure'] and not r['physical_violation'] for r in rr),
                mean_switches=float(np.mean([r['n_switches'] for r in rr])),
                mean_wall_s=float(np.mean([r['wall_s'] for r in rr]))))
    _write_csv(dst/'method_comparison.csv', table)
    by = {(r['case'], r['method']): r for r in records+reused}
    pairs = []
    for a, b in [('Q11', 'OLD_04'), ('Q11', f'OLD_{best:02d}'), ('Q11', 'Q12'), ('Q11', 'Q10'),
                 ('Q05', 'Q02'), ('Q06', 'Q04'), ('Q07', 'Q03'), ('Q08', 'Q03')]:
        paired = [(by[c, a], by[c, b]) for c in ids if (c, a) in by and (c, b) in by]
        if not paired:
            continue
        for metric in ['G', 'hit', 'dD_km', 'dV_mps']:
            values = [float(x[metric])-float(y[metric]) if metric in ['G', 'hit'] else abs(x[metric])-abs(y[metric])
                      for x, y in paired if x.get(metric) is not None and y.get(metric) is not None]
            ci = _ci(values)
            pairs.append(dict(method=a, reference=b, metric=metric, n=len(values),
                              mean_difference=float(np.mean(values)), ci95_low=ci[0], ci95_high=ci[1]))
    _write_csv(dst/'paired_comparisons.csv', pairs)
    coverage = []
    for stratum in ['all', 'M', 'F']:
        cc = [c for c in ids if stratum == 'all' or strata[c] == stratum]
        oldhits = {c for c in cc if any(r['case'] == c and r['hit'] for r in reused)}
        fixedhits = {c for c in cc if any(r['case'] == c and r['method'] in [m['id'] for m in methods()[:8]] and r['hit'] for r in records)}
        allhits = {c for c in cc if any(r['case'] == c and r['hit'] for r in records)}
        coverage.append(dict(stratum=stratum, n=len(cc), old_16_joint=len(oldhits),
            new_8_rules_joint=len(fixedhits), old_plus_8_rules_joint=len(oldhits|fixedhits),
            old_plus_all_12_joint=len(oldhits|allhits), newly_solved_by_rules=sorted(fixedhits-oldhits),
            newly_solved_by_any=sorted(allhits-oldhits)))
    save(dst/'coverage.json', coverage)
    calibration = []
    for r in records:
        for row in r.get('calibration', []):
            for mode in ['plan', 'no_brake']:
                p, actual = row[mode], row['actual']
                usable = p['complete'] and actual['completed']
                calibration.append(dict(case=r['case'], method=r['method'], t=row['t'], mode=mode,
                    predicted_complete=p['complete'], actual_complete=actual['completed'], usable=usable,
                    error_D_km=p['endpoint'][0]-actual['range_km'] if usable else None,
                    error_V_mps=p['endpoint'][1]-actual['V_mps'] if usable else None))
    _write_csv(dst/'prediction_calibration_48s.csv', calibration)
    failures = [r for r in flat if r['method'].startswith('Q') and r['total_failure']]
    _write_csv(dst/'failures.csv', failures)
    statuses = {s: read(out/f'{s}_state.json') for s in ['plans', 'pc'] if (out/f'{s}_state.json').exists()}
    summary = dict(identity=manifest['id'], commit=manifest['source']['commit'], expected=240,
                   completed=len(records), missing=missing, best_old_fixed_plan=best,
                   physical_violations=sum(r['physical_violation'] for r in records),
                   failure_counts=dict(Counter(r['failure_category'] for r in records)),
                   coverage=coverage, stages=statuses, no_network_training=True,
                   independence='development training cases only; not a new independent test')
    save(dst/'verdict.json', summary)
    lines = ['# V4Q-1—V4Q-3 联合控制开发实验', '',
             f"源码提交：`{manifest['source']['commit']}`；实验身份：`{manifest['id']}`。", '',
             f'新增完整任务记录 {len(records)}/240；缺失 {len(missing)}。记录完成与任务成功分别统计。',
             '本轮没有训练网络，也没有运行多轮强化学习。所有新飞行使用原认证执行链。', '',
             '## 旧证据核查', '',
             'V4P 32个训练场景：航程单独可达30/32，末速单独可达30/32，联合15/32；M层联合2/16。',
             '旧终点预测维持当前CL并假定后续w=0，不能区分候选制动计划。详细核查见 ../audit/。', '',
             '## 完整任务对比', '',
             '下表均为20个开发场景；旧固定计划在原全部32个训练场景上选定，编号 '+str(best)+'。', '',
             '|方法|完成|命中|平均回报|平均绝对航程误差 km|平均绝对末速误差 m/s|真实越限|其他失败|平均耗时 s|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in table:
        if r['stratum'] == 'all':
            lines.append(f"|{r['method']}|{r['n']}|{r['hits']}|{r['mean_G']:.6f}|{r['mean_abs_dD_km']:.3f}|{r['mean_abs_dV_mps']:.3f}|{r['physical_violations']}|{r['other_failures']}|{r['mean_wall_s']:.2f}|")
    lines += ['', '## 计划空间与可部署方法分开判断', '']
    for c in coverage:
        lines.append(f"- {c['stratum']}：旧16计划事后联合可完成 {c['old_16_joint']}/{c['n']}；加入8条新规则后 {c['old_plus_8_rules_joint']}/{c['n']}；加入全部12方法后 {c['old_plus_all_12_joint']}/{c['n']}。")
    lines += ['', '上述集合并集需要事后知道每个场景结果，不是一个部署策略的命中率。各方法的实际表现见上表。',
              '', '## 预测与执行', '',
              'Q10/Q11为同预算预测模式消融；Q12是独立经典对照。内部预测使用当前测量和估计，保持连续瞬时变构近似；实际执行仍有8 s变构、动作锁定、离散构型选择和认证。',
              'prediction_calibration_48s.csv 给出相同状态、相同计划在下一48 s窗口的配对误差；未完成窗口单列，不能删掉再称为全样本准确率。',
              '完整终点还受随后重规划影响，不将末端预报偏差解释为冻结计划误差。', '',
              '## 安全、失败与耗时', '',
              f"失败分类：{summary['failure_counts']}。真实物理越限：{summary['physical_violations']}。"]
    for s, st in statuses.items():
        lines.append(f"- {s}：{st['status']}，记录{st['completed']}/{st['expected']}，墙钟{st['elapsed_s']:.2f} s。")
    lines += ['', '## 结论边界', '',
              '本次只回答计划控制空间与经典预测—校正的开发结果。20个训练场景的配对区间见 paired_comparisons.csv，不是独立泛化证明。',
              '当前尚未实施新计划的留出可学性检查，因此不能据本轮声称神经网络超过经典方法，或已经具备正式计划级强化学习的实证依据。',
              '', '## 原始证据', '',
              '所有尝试在 ../attempts/；逐个任务的完整控制器候选、预测失败、认证/真实积分/OCP记录保留。../store/results/flights/ 为身份绑定结果。',
              '每个结果含对应压缩原始日志的SHA-256；本报告生成前逐文件验证。全部失败保留。']
    (dst/'V4Q_REPORT_ZH.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    _plots(dst, table, records, reused, ids, calibration)
    hashes = {p.relative_to(out).as_posix(): file_sha256(p) for p in out.rglob('*')
              if p.is_file() and p.name != 'SHA256SUMS' and p.suffix != '.lock'}
    (out/'SHA256SUMS').write_text(''.join(f'{h}  {p}\n' for p, h in sorted(hashes.items())), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ['completed', 'physical_violations', 'failure_counts', 'coverage']}, ensure_ascii=False))


def _plots(dst, table, records, reused, ids, calibration):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': ['Microsoft YaHei', 'DejaVu Sans'], 'axes.unicode_minus': False,
                         'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 220})
    rows = [r for r in table if r['stratum'] == 'all']
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.bar([r['method'] for r in rows], [100*r['hit_rate'] for r in rows], color='#21618C')
    ax.set(ylabel='任务成功率 / %', ylim=(0, 100), xlabel='控制方法')
    ax.grid(axis='y', alpha=.2); fig.tight_layout(); fig.savefig(dst/'success_rates.png'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {'OLD_04': '#777777', 'Q09': '#8C6BB1', 'Q10': '#D79A42', 'Q11': '#168B8C', 'Q12': '#21618C'}
    for name, color in colors.items():
        rr = [r for r in records+reused if r['method'] == name]
        ax.scatter([r['dD_km'] for r in rr], [r['dV_mps'] for r in rr], s=22, alpha=.8, label=name, color=color)
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((-5, -25), 10, 50, facecolor='#168B8C', alpha=.12, edgecolor='none'))
    ax.axvline(0, lw=.6, color='#999999'); ax.axhline(0, lw=.6, color='#999999')
    ax.set(xlabel='终点航程误差 / km', ylabel='终点速度误差 / (m/s)'); ax.legend(ncol=3, frameon=False)
    fig.tight_layout(); fig.savefig(dst/'joint_terminal_errors.png'); plt.close(fig)
    if calibration:
        paired = [r for r in calibration if r['usable']]
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
        for ax, key, label in zip(axes, ['error_D_km', 'error_V_mps'], ['航程预测误差 / km', '速度预测误差 / (m/s)']):
            vals = [np.abs([r[key] for r in paired if r['mode'] == mode]) for mode in ['no_brake', 'plan']]
            ax.boxplot(vals, tick_labels=['无后续制动', '计划相关'], showfliers=False)
            ax.set_ylabel(label)
        fig.tight_layout(); fig.savefig(dst/'prediction_error_48s.png'); plt.close(fig)
