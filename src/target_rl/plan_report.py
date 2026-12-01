"""Evidence-based Chinese report for the isolated plan feasibility experiment.

All comparisons pair the same complete disturbance scenarios. Fit seeds are
not treated as independent copies of a flight scenario. Inference aliases save
repeated computation and remain explicit in every exported comparison.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import math

import numpy as np

from . import config
from .offline_plan import BASE, PLANS, PLAN_TIMES
from .plan_identity import PlanStore, file_sha256, verify_identity
from .util import load_json, save_json


BOOTSTRAP_SEED = 20261201
FAMILY_ZH = {'base': '起点规则', 'fixed': '固定计划', 'schedule': '分时计划',
             'ridge': '岭回归', 'mlp': '五网络集成'}
COLORS = {'base': '#7A8087', 'fixed': '#C49A51', 'schedule': '#58959D',
          'ridge': '#466D9C', 'mlp': '#AD5361'}
FAILURE_ZH = {'COMPLETED_HIT': '完成并命中', 'COMPLETED_MISS': '完成未命中',
              'PHYSICAL_CONSTRAINT_VIOLATION': '实际物理越限',
              'CERTIFICATION_REJECTED': '认证拒绝', 'EXECUTION_REJECTED': '执行拒绝',
              'AERODYNAMIC_MODEL_DOMAIN_EXIT': '气动模型域退出',
              'NUMERICAL_FAILURE': '数值失败', 'ENGINEERING_EXCEPTION': '工程异常',
              'OTHER_FAILURE': '其他失败', 'INCOMPLETE': '未完成'}


def _number(row, *keys):
    for key in keys:
        if row.get(key) is not None:
            value = float(row[key])
            if math.isfinite(value):
                return value
            break
    raise ValueError(f'Missing/nonfinite flight value {keys} at case {row.get("case")}')


def _case_rows(rows):
    result = {}
    for row in rows:
        key = int(row['case'])
        if key in result:
            raise ValueError(f'Duplicate scenario result: {key}')
        result[key] = row
    return result


def flight_metrics(rows):
    """Separate flown limit violations from all other task failures."""
    if not rows:
        return {'n': 0}
    _case_rows(rows)
    g = np.array([_number(r, 'G', 'G_end') for r in rows])
    dd = np.array([_number(r, 'dD_km', 'dD') for r in rows])
    dv = np.array([_number(r, 'dV_mps', 'dV') for r in rows])
    physical = [bool(r.get('physical_violation', False)) for r in rows]
    failed = [bool(r.get('total_failure', r.get('failed', not r.get('feasible', True)))) for r in rows]
    wall = np.array([_number(r, 'wall_s') for r in rows])
    return dict(n=len(rows), hits=sum(bool(r['hit']) for r in rows),
                hit_rate=float(np.mean([bool(r['hit']) for r in rows])), mean_G=float(g.mean()),
                mean_abs_dD_km=float(np.abs(dd).mean()), mean_abs_dV_mps=float(np.abs(dv).mean()),
                mean_signed_dD_km=float(dd.mean()), mean_signed_dV_mps=float(dv.mean()),
                physical_violations=sum(physical), other_failures=sum(f and not p for f, p in zip(failed, physical)),
                total_failures=sum(failed), completed_misses=sum(r.get('failure_category') == 'COMPLETED_MISS' for r in rows),
                mean_switches=float(np.mean([_number(r, 'n_switches') for r in rows])),
                mean_wall_s=float(wall.mean()), sum_worker_wall_s=float(wall.sum()),
                min_wall_s=float(wall.min()), max_wall_s=float(wall.max()),
                failure_categories=dict(Counter(str(r.get('failure_category', 'UNKNOWN')) for r in rows)))


def bootstrap_interval(values, resamples=10000, seed=BOOTSTRAP_SEED):
    values = np.asarray(values, float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Bootstrap needs finite per-scenario values')
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(0, len(values), size=(int(resamples), len(values)))].mean(1)
    return [float(np.quantile(sampled, .025)), float(np.quantile(sampled, .975))]


def paired_statistics(method_rows, reference_rows, resamples=10000):
    method, reference = _case_rows(method_rows), _case_rows(reference_rows)
    if not method or set(method) != set(reference):
        raise ValueError('Paired methods must have exactly the same complete scenario IDs')
    cases = sorted(method)
    delta = defaultdict(list)
    hits_gained = hits_lost = 0
    for c in cases:
        a, b = method[c], reference[c]
        delta['G'].append(_number(a, 'G', 'G_end')-_number(b, 'G', 'G_end'))
        delta['hit'].append(float(a['hit'])-float(b['hit']))
        delta['abs_dD_km'].append(abs(_number(a, 'dD_km', 'dD'))-abs(_number(b, 'dD_km', 'dD')))
        delta['abs_dV_mps'].append(abs(_number(a, 'dV_mps', 'dV'))-abs(_number(b, 'dV_mps', 'dV')))
        delta['physical_violation'].append(float(a.get('physical_violation', False))-float(b.get('physical_violation', False)))
        delta['other_failure'].append(float(a.get('total_failure', False) and not a.get('physical_violation', False))-
                                      float(b.get('total_failure', False) and not b.get('physical_violation', False)))
        delta['switches'].append(_number(a, 'n_switches')-_number(b, 'n_switches'))
        delta['wall_s'].append(_number(a, 'wall_s')-_number(b, 'wall_s'))
        hits_gained += int(bool(a['hit']) and not bool(b['hit']))
        hits_lost += int(bool(b['hit']) and not bool(a['hit']))
    return dict(n_scenarios=len(cases), scenario_ids=cases, hits_gained=hits_gained, hits_lost=hits_lost,
                positive_scenarios=sum(v > 1e-6 for v in delta['G']),
                negative_scenarios=sum(v < -1e-6 for v in delta['G']),
                metrics={k: {'mean': float(np.mean(v)), 'ci95': bootstrap_interval(v, resamples),
                             'scenario_values': v} for k, v in delta.items()})


def _csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def _read_optional(path, default=None):
    return load_json(path) if Path(path).is_file() else default


def _selector_entries(root, index):
    items = index.get('selectors', [])
    entries = [dict(v, name=k) for k, v in items.items()] if isinstance(items, dict) else [dict(x) for x in items]
    names = [e['name'] for e in entries]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate names in deployment index')
    for e in entries:
        if not {'canonical_name', 'dependency_identity', 'policy_fingerprint'}.issubset(e):
            raise ValueError(f'Incomplete deployment identity: {e["name"]}')
        if 'kind' not in e:
            p = Path(e['path'])
            candidates = [p] if p.is_absolute() else [root/p, root/'learning/selectors'/p]
            candidates = [p for p in candidates if p.is_file()]
            if not candidates:
                raise FileNotFoundError(e['path'])
            artifact = load_json(candidates[0])
            e.update(kind=artifact['parameters']['kind'], target=artifact['parameters'].get('target'), seed=artifact.get('seed'))
    return entries


def read_deployments(store, entries, case_count):
    """Read explicit aliases, reject inconsistent mappings, expose missing cases."""
    by_name = {e['name']: e for e in entries}
    data, missing, invalid = {}, [], []
    for e in entries:
        canonical = e['canonical_name']
        if canonical not in by_name:
            raise ValueError(f'Unknown canonical policy {canonical}')
        canonical_entry = by_name[canonical]
        if canonical_entry['policy_fingerprint'] != e['policy_fingerprint']:
            raise ValueError('Alias does not have identical inference identity')
        rows = []
        for case in range(case_count):
            row = store.read_result('deployment', {'policy': canonical, 'case': case},
                                    canonical_entry['dependency_identity'])
            if row is None:
                missing.append({'policy': e['name'], 'canonical_name': canonical, 'case': case})
            elif row.get('failure_category') == 'INCOMPLETE':
                invalid.append({'policy': e['name'], 'case': case, 'reason': 'Nonterminal stored outcome'})
            else:
                if int(row['case']) != case or row['policy'] != canonical:
                    raise ValueError('Deployment key and recorded policy/case disagree')
                rows.append(row)
        data[e['name']] = rows
    return data, missing, invalid


def _group_averages(entries, data, case_count):
    """Collapse fitting seeds within each scenario before any bootstrap."""
    groups = defaultdict(list)
    for e in entries:
        if len(data[e['name']]) == case_count:
            groups[(e['kind'], e.get('target'))].append(e)
    result = {}
    for key, es in groups.items():
        records = [_case_rows(data[e['name']]) for e in es]
        if any(set(r) != set(range(case_count)) for r in records):
            raise ValueError('Family aggregation must cover all scenarios')
        result[key] = {'names': [e['name'] for e in es], 'fit_seeds': [e.get('seed') for e in es],
                       'cases': [{
                           'case': c,
                           'G': float(np.mean([_number(r[c], 'G', 'G_end') for r in records])),
                           'hit': float(np.mean([bool(r[c]['hit']) for r in records])),
                           'abs_dD_km': float(np.mean([abs(_number(r[c], 'dD_km', 'dD')) for r in records])),
                           'abs_dV_mps': float(np.mean([abs(_number(r[c], 'dV_mps', 'dV')) for r in records])),
                           'physical_violation': float(np.mean([bool(r[c].get('physical_violation', False)) for r in records])),
                           'other_failure': float(np.mean([bool(r[c].get('total_failure', False)) and
                                                          not r[c].get('physical_violation', False) for r in records])),
                           'switches': float(np.mean([_number(r[c], 'n_switches') for r in records])),
                           'wall_s': float(np.mean([_number(r[c], 'wall_s') for r in records]))
                       } for c in range(case_count)]}
    return result


def _group_pair(left, right, resamples):
    a, b = _case_rows(left['cases']), _case_rows(right['cases'])
    if set(a) != set(b):
        raise ValueError('Scenario-average groups do not align')
    return {k: {'mean': float(np.mean([a[c][k]-b[c][k] for c in sorted(a)])),
                'ci95': bootstrap_interval([a[c][k]-b[c][k] for c in sorted(a)], resamples)}
            for k in ('G', 'hit', 'abs_dD_km', 'abs_dV_mps', 'physical_violation', 'other_failure', 'switches', 'wall_s')}


def _offline_groups(predictions, resamples):
    grouped = defaultdict(lambda: defaultdict(list))
    for r in predictions:
        grouped[(r['family'], r['target'])][int(r['case'])].append(float(r['true_adv']))
    # Time-local branch outcomes stay separate observations inside the scenario
    # mean. They are never summed or interpreted as a deployed flight.
    return {f'{family}|{target}': dict(scenarios=len(cs), mean_adv=float(np.mean([np.mean(v) for v in cs.values()])),
                                     ci95=bootstrap_interval([np.mean(v) for v in cs.values()], resamples))
            for (family, target), cs in grouped.items()}


def reproduction_audit(store, train_count):
    rows = []
    for case in range(train_count):
        prefix = store.read_result('prefix', {'case': case})
        if prefix is None:
            continue
        for t in PLAN_TIMES:
            if store.missing_plans(case, t) == list(range(len(PLANS))):
                continue
            label = store.read_plan(case, t, BASE)
            if label is None or label['status'] != 'completed':
                continue
            r = label['row']
            rows.append({'case': case, 't': t,
                         'prefix_G': _number(prefix, 'G', 'G_end'), 'branch_G': _number(r, 'G', 'G_end'),
                         'delta_G': _number(r, 'G', 'G_end')-_number(prefix, 'G', 'G_end'),
                         'delta_range_km': _number(r, 'range_km')-_number(prefix, 'range_km'),
                         'delta_speed_mps': _number(r, 'V_end')-_number(prefix, 'V_end'),
                         'same_reason': r['reason'] == prefix['reason']})
    return {'states': len(rows), 'max_abs_delta_G': max((abs(r['delta_G']) for r in rows), default=None),
            'max_abs_delta_range_km': max((abs(r['delta_range_km']) for r in rows), default=None),
            'max_abs_delta_speed_mps': max((abs(r['delta_speed_mps']) for r in rows), default=None),
            'reason_mismatches': sum(not r['same_reason'] for r in rows), 'rows': rows}


def verify_flight_evidence(rows, experiment_id):
    """Check saved summaries against the footer of each original evidence log."""
    seen, audit = {}, []
    for row in rows:
        if not row.get('evidence_path'):
            raise ValueError(f'Missing raw flight evidence path for case {row.get("case")}')
        path = Path(row['evidence_path'])
        if path not in seen:
            digest = file_sha256(path)
            with gzip.open(path, 'rt', encoding='utf-8') as fh:
                first = fh.readline()
                last = ''
                for line in fh:
                    if line.strip():
                        last = line
            header, footer = json.loads(first), json.loads(last)
            if header.get('kind') != 'header' or footer.get('kind') != 'outcome':
                raise ValueError(f'Raw evidence lacks complete header/outcome: {path}')
            if header.get('metadata', {}).get('identity') != experiment_id:
                raise ValueError(f'Raw evidence experiment identity differs: {path}')
            seen[path] = digest, footer
        digest, footer = seen[path]
        if row.get('evidence_sha256') and row['evidence_sha256'] != digest:
            raise ValueError(f'Raw evidence SHA256 changed: {path}')
        for keys in [('G', 'G_end'), ('dD_km', 'dD'), ('dV_mps', 'dV'), ('t_end',), ('n_switches',)]:
            if _number(row, *keys) != _number(footer, *keys):
                raise ValueError(f'Summary differs from raw evidence ({keys[0]}): {path}')
        for key in ('hit', 'reason', 'failure_category', 'physical_violation'):
            if row.get(key) != footer.get(key):
                raise ValueError(f'Summary differs from raw evidence ({key}): {path}')
        audit.append({'path': str(path), 'sha256': digest, 'summary_matches_raw': True})
    return audit


def _constraint_rows(entries, data):
    output = []
    for e in entries:
        margins = defaultdict(list)
        for r in data[e['name']]:
            for key, value in r.get('evidence_stats', {}).get('minimum_margins', {}).items():
                margins[key].append(float(value))
        output.extend(dict(policy=e['name'], constraint=k, observed_flights=len(v),
                           minimum_margin=float(min(v)), physical_violation_flights=sum(x < -1e-7 for x in v))
                      for k,v in sorted(margins.items()))
    return output


def _execution_counts(store, label_rows, unique_deployments, train_count):
    """Prefix counters inherited by a fork must not be counted as new work."""
    scalar_keys = ('committed_steps','attempted_steps','attempted_certificates','oracle_attempts','oracle_accepted')
    phases = {k: {field:0 for field in (*scalar_keys,'oracle_pre_calls','oracle_post_calls')}
              for k in ('prefix','branches','deployment')}
    def accumulate(phase, result, before=None):
        s, b = result.get('evidence_stats',{}), before or {}
        for key in scalar_keys:
            delta = s.get(key,0)-b.get(key,0)
            if delta < 0:
                raise ValueError(f'Counter reset between stored prefix and branch: {key}')
            phases[phase][key] += delta
        for head in ('pre','post'):
            phases[phase]['oracle_'+head+'_calls'] += (s.get('oracle_solver_calls',{}).get(head,0)-
                                                       b.get('oracle_solver_calls',{}).get(head,0))
    for c in range(train_count):
        r=store.read_result('prefix',{'case':c})
        if r is not None:
            accumulate('prefix',r)
    for r in label_rows:
        if r['record_status']=='completed':
            state=store.read_state(r['case'],r['t'])
            accumulate('branches',r,state.get('checkpoint',{}).get('evidence_stats',{}))
    for r in unique_deployments:
        accumulate('deployment',r)
    return phases


def _plot_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    preferred = ['Microsoft YaHei', 'Microsoft YaHei UI', 'SimHei', 'Noto Sans CJK SC', 'Arial Unicode MS']
    available = [n for n in preferred if n in names]
    plt.rcParams.update({'font.family': available or ['DejaVu Sans'], 'font.size': 10,
                         'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': .8, 'axes.labelcolor': '#222831', 'xtick.color': '#424953',
                         'ytick.color': '#424953', 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.dpi': 300})
    return plt


def _save_figure(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder/(name+'.png'), bbox_inches='tight')
    fig.savefig(folder/(name+'.pdf'), bbox_inches='tight')


def make_figures(folder, entries, data, aggregate, group_pairs, offline, headroom, predictions, case_count):
    """Static, exportable scientific figures; no headline inside the plot area."""
    plt = _plot_setup()
    figures = []
    if headroom.get('by_time'):
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2), constrained_layout=True)
        times = [str(int(t)) for t in PLAN_TIMES if headroom['by_time'].get(str(int(t)), {}).get('states')]
        x = np.arange(len(times))
        for ax, metric, ylabel in [(axes[0], 'G', '平均任务回报'), (axes[1], 'hits', '命中分支比例')]:
            for offset, key, label, color in [(-.24, 'base', '起点规则', COLORS['base']),
                                             (0, 'hindsight_fixed', '已测最佳固定计划', COLORS['ridge']),
                                             (.24, 'oracle', '各状态已测最佳计划', COLORS['mlp'])]:
                values = []
                for t in times:
                    row = headroom['by_time'][t]
                    values.append(row[key+'_mean_G'] if metric == 'G' else row[key+'_hits']/row['states'])
                ax.bar(x+offset, values, width=.23, label=label, color=color)
            ax.set(xticks=x, xticklabels=times, xlabel='高层决策时刻 / s', ylabel=ylabel)
            ax.grid(axis='y', alpha=.18)
            ax.set_axisbelow(True)
        axes[0].legend(fontsize=8, frameon=False, loc='best')
        _save_figure(fig, folder, '01_plan_headroom'); plt.close(fig); figures.append('01_plan_headroom')
    if offline:
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), constrained_layout=True)
        for ax, target in zip(axes, ('G', 'S')):
            families = [f for f in ('fixed', 'schedule', 'ridge', 'mlp') if f+'|'+target in offline]
            for x, family in enumerate(families):
                r = offline[family+'|'+target]
                ax.errorbar(x, r['mean_adv'], yerr=np.array([[max(0.,r['mean_adv']-r['ci95'][0])],
                                                           [max(0.,r['ci95'][1]-r['mean_adv'])]]),
                            fmt='o', color=COLORS[family], capsize=4, markersize=7)
            ax.axhline(0, color='#7A8087', linestyle='--', linewidth=.8)
            ax.set(xticks=range(len(families)), xticklabels=[FAMILY_ZH[f] for f in families],
                   ylabel='留出状态的平均真实优势', xlabel='命中回报拟合' if target == 'G' else '平滑回报拟合')
            ax.grid(axis='y', alpha=.18)
        _save_figure(fig, folder, '02_offline_scenario_advantage'); plt.close(fig); figures.append('02_offline_scenario_advantage')
    if group_pairs:
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), constrained_layout=True)
        for ax, target in zip(axes, ('G', 'S')):
            families = [f for f in ('fixed', 'schedule', 'ridge', 'mlp') if f+'|'+target+'__base|None' in group_pairs]
            for x, family in enumerate(families):
                row = group_pairs[family+'|'+target+'__base|None']['G']
                ci, mu = row['ci95'], row['mean']
                ax.errorbar(x, mu, yerr=np.array([[max(0., mu-ci[0])], [max(0., ci[1]-mu)]]),
                            fmt='o', color=COLORS[family], capsize=4, markersize=8)
                per_seed = [np.mean([_number(r, 'G', 'G_end') for r in data[e['name']]]) for e in entries
                            if e['kind'] == family and e.get('target') == target and len(data[e['name']]) == case_count]
                bas = aggregate.get(('base', None), {}).get('cases', [])
                if bas:
                    baseline = np.mean([r['G'] for r in bas])
                    ax.scatter(x+np.linspace(-.09, .09, len(per_seed)), np.asarray(per_seed)-baseline,
                               s=15, color=COLORS[family], alpha=.45, zorder=3)
            ax.axhline(0, color='#7A8087', linestyle='--', linewidth=.8)
            ax.set(xticks=range(len(families)), xticklabels=[FAMILY_ZH[f] for f in families],
                   ylabel='闭环平均回报增量', xlabel='命中回报拟合' if target == 'G' else '平滑回报拟合')
            ax.grid(axis='y', alpha=.18)
        _save_figure(fig, folder, '03_closed_loop_advantage'); plt.close(fig); figures.append('03_closed_loop_advantage')
    complete = [e for e in entries if len(data[e['name']]) == case_count]
    if complete:
        from matplotlib.patches import Rectangle
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.7), constrained_layout=True)
        for ax, target in zip(axes, ('G', 'S')):
            for family in ('base', 'fixed', 'schedule', 'ridge', 'mlp'):
                rows = [r for e in complete if e['kind'] == family and (family == 'base' or e.get('target') == target)
                        for r in data[e['name']]]
                if not rows:
                    continue
                ax.scatter([_number(r, 'dD_km', 'dD') for r in rows], [_number(r, 'dV_mps', 'dV') for r in rows],
                           s=12, alpha=.4, color=COLORS[family], label=FAMILY_ZH[family], edgecolors='none')
            ax.add_patch(Rectangle((-5, -25), 10, 50, fill=False, color='#172B4D', linewidth=1))
            ax.axhline(0, color='#BEC4CA', linewidth=.5); ax.axvline(0, color='#BEC4CA', linewidth=.5)
            ax.set(xlabel='终点航程误差 / km', ylabel='终点速度误差 / (m/s)')
        axes[0].legend(fontsize=8, frameon=False)
        _save_figure(fig, folder, '04_terminal_errors'); plt.close(fig); figures.append('04_terminal_errors')
    if predictions:
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), constrained_layout=True)
        for ax, target in zip(axes, ('G', 'S')):
            ps = [r for r in predictions if r['family'] == 'mlp' and r['target'] == target]
            if not ps:
                continue
            matrix = np.zeros((len(PLAN_TIMES), len(PLANS)))
            for j, t in enumerate(PLAN_TIMES):
                rs = [r for r in ps if r['t'] == t]
                if rs:
                    matrix[j] = np.bincount([r['chosen_plan'] for r in rs], minlength=len(PLANS))/len(rs)
            image = ax.imshow(matrix, aspect='auto', vmin=0, vmax=1, cmap='Blues')
            ax.set(yticks=range(len(PLAN_TIMES)), yticklabels=[str(int(t)) for t in PLAN_TIMES],
                   xticks=range(0, len(PLANS), 2), xlabel='计划编号（0—15）', ylabel='高层决策时刻 / s')
            fig.colorbar(image, ax=ax, fraction=.035, label='留出状态选择比例')
        _save_figure(fig, folder, '05_plan_selection'); plt.close(fig); figures.append('05_plan_selection')
    return figures


def _pretty(value, places=4):
    if value is None:
        return '—'
    return f'{value:.{places}f}'


def _ci_text(record):
    return f"{record['mean']:+.4f} [{record['ci95'][0]:+.4f}, {record['ci95'][1]:+.4f}]"


def _method_label(e):
    label = FAMILY_ZH[e['kind']]
    if e['kind'] != 'base':
        label += f"/{e.get('target')}/种子{e.get('seed')}"
    return label


def _answers(headroom, offline, group_pairs, entries, data, complete):
    zero = headroom.get('by_time', {}).get('0', {})
    if zero.get('states'):
        q1 = (f"t=0 的 {zero['states']} 个训练场景中，各状态已测最佳计划的平均回报增量为 "
              f"{zero['oracle_mean_adv']:.6f}，命中数由 {zero['base_hits']} 增至 {zero['oracle_hits']}；"
              f"同一组训练数据上的最佳固定计划命中 {zero['hindsight_fixed_hits']}。"
              + ('存在已测的计划改进空间。' if zero['oracle_mean_adv'] > 1e-6 else '未测得超过数值容差的计划改进空间。')
              + '这是已枚举计划的事后上限，不是学习器已实现的闭环收益。')
    else:
        q1 = '计划标签尚不完整，目前不能判断提升空间。'
    findings, supported = [], []
    for target in ('G', 'S'):
        key = 'mlp|'+target
        off = offline.get(key)
        base = group_pairs.get(key+'__base|None')
        if off is None or base is None:
            findings.append(f'{target} 目标尚缺完整离线或闭环结果。')
            continue
        classic = {k: v for k, v in group_pairs.items() if k.startswith(key+'__') and
                   k.split('__')[1].split('|')[0] in ('fixed', 'schedule', 'ridge')}
        es = [e for e in entries if e['kind'] == 'mlp' and e.get('target') == target]
        baseline = next((data[e['name']] for e in entries if e['kind'] == 'base'), [])
        seed_means = [paired_statistics(data[e['name']], baseline, resamples=1000)['metrics']['G']['mean']
                      for e in es if len(data[e['name']]) == len(baseline) and baseline]
        positive_seeds = sum(v > 0 for v in seed_means)
        text = (f"{target} 目标：离线真实优势 {_pretty(off['mean_adv'], 6)}，场景置信区间 "
                f"[{off['ci95'][0]:.6f}, {off['ci95'][1]:.6f}]；闭环相对起点规则 "
                f"{_ci_text(base['G'])}，{positive_seeds}/{len(seed_means)} 个拟合种子的平均增量为正。")
        beats_classic = bool(classic) and all(v['G']['ci95'][0] > 0 for v in classic.values())
        safe = base['physical_violation']['mean'] <= 0 and base['hit']['mean'] >= 0
        stable = (complete and len(seed_means) >= 5 and positive_seeds == len(seed_means) and
                  off['ci95'][0] > 0 and base['G']['ci95'][0] > 0 and beats_classic and safe)
        text += ' 相对各经典方法的配对结果见完整CSV。'
        findings.append(text)
        if stable:
            supported.append(target)
    q2 = ' '.join(findings)
    if not complete:
        q3 = '闭环验证尚未完成，不能据此进入正式策略迭代。'
    elif supported:
        q3 = ('当前数据为 '+ '、'.join(supported) +' 目标的后续计划级策略迭代提供积极证据。'
              '需另行冻结迭代与采纳方案；本次只完成选择器可行性实验，未执行多轮强化学习。')
    else:
        q3 = ('当前数据尚不足以支持立即开展大规模计划级策略迭代。应优先检查经典计划已获得的收益、'
              '闭环状态分布变化以及负收益选择，保留现有物理链与对照，不盲目增加网络深度或训练轮数。')
    return {'plan_headroom': q1, 'neural_utilisation': q2, 'formal_rl': q3,
            'targets_with_consistently_positive_evidence': supported,
            'interpretation': 'Evidence summary, not a new preregistered significance/acceptance gate.'}


def _hash_delivery(root, completed):
    paths = []
    if completed:
        for p in root.rglob('*'):
            if not p.is_file() or p.name in ('SHA256SUMS', 'progress.json', 'stage_state.json', 'stage_history.jsonl',
                                             'stage_history.json', 'runner_state.json'):
                continue
            if p.suffix in ('.json', '.jsonl', '.gz', '.csv', '.md', '.png', '.pdf', '.npz'):
                paths.append(p)
    else:
        paths = [p for p in (root/'report').rglob('*') if p.is_file() and p.name != 'SHA256SUMS']
    lines = [f'{file_sha256(p)}  {p.relative_to(root).as_posix()}' for p in sorted(paths)]
    (root/'report/SHA256SUMS').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return len(paths)


def report(workers=None, *, root=None, resamples=10000, draw_figures=True):
    root = Path(root or config.runs_dir()/'plan')
    manifest = load_json(root/'identity.json')
    verify_identity(manifest)
    store = PlanStore(root/'store', manifest)
    out = root/'report'
    out.mkdir(parents=True, exist_ok=True)
    train_count, case_count = len(manifest['training_cases']), len(manifest['acceptance_cases'])
    expected_states = [(c, t) for c in range(train_count) for t in PLAN_TIMES]
    registered = {(s['case'], s['t']) for s in store.states()}
    coverage = [store.state_status(c, t) if (c, t) in registered else
                dict(case=c, t=t, expected=len(PLANS), recorded=0, missing_plans=list(range(len(PLANS))),
                     status_counts={}, accounted_complete=False, labels_complete=False)
                for c, t in expected_states]
    _csv(out/'label_coverage.csv', coverage)
    rows = store.rows(require_complete=False)
    counts = Counter(r['record_status'] for r in rows)
    labels_done = all(r['accounted_complete'] for r in coverage)
    reproduction = reproduction_audit(store, train_count)
    _csv(out/'baseline_reproduction.csv', reproduction['rows'])
    save_json(out/'baseline_reproduction.json', reproduction)
    learned = _read_optional(root/'learning/learning_state.json', {})
    headroom = _read_optional(root/'learning/headroom.json', {})
    offline_raw = _read_optional(root/'learning/offline_report.json', {})
    predictions = _read_optional(root/'learning/offline_predictions.json', {}).get('predictions', [])
    _csv(out/'offline_predictions.csv', predictions)
    offline = _offline_groups(predictions, resamples)
    save_json(out/'offline_scenario_statistics.json', offline)
    offline_rows = []
    for seed, results in offline_raw.get('seeds', {}).items():
        for key, metrics in results.items():
            family, target = key.split('|')
            for window, stats in [('all', metrics['all']), *metrics.get('by_time', {}).items()]:
                offline_rows.append(dict(seed=int(seed), family=family, target=target, decision_time=window, **stats))
    _csv(out/'offline_by_seed.csv', offline_rows)
    entries = _selector_entries(root, _read_optional(root/'deployment_index.json', {}))
    data, missing, invalid = read_deployments(store, entries, case_count)
    complete_entries = [e for e in entries if len(data[e['name']]) == case_count]
    expected_seed_ids = manifest.get('protocol',{}).get('seeds',list(range(5)))
    required_selectors = {(f,t,s) for f in ('fixed','schedule','ridge','mlp') for t in ('G','S') for s in expected_seed_ids}
    actual_selectors = {(e['kind'],e.get('target'),e.get('seed')) for e in entries if e['kind']!='base'}
    selector_contract_complete = (actual_selectors == required_selectors and
                                  sum(e['kind']=='base' for e in entries)==1 and len(expected_seed_ids)>=5)
    complete = (selector_contract_complete and not missing and not invalid and labels_done and
                learned.get('status') == 'COMPLETED' and set(offline_raw.get('seeds',{})) == set(map(str,expected_seed_ids)))
    method_rows, flight_rows = [], []
    for e in entries:
        method_rows.append(dict(name=e['name'], kind=e['kind'], target=e.get('target'), seed=e.get('seed'),
                                canonical_name=e['canonical_name'], actual_unique=e['canonical_name'] == e['name'],
                                status='COMPLETE' if len(data[e['name']]) == case_count else 'INCOMPLETE',
                                **flight_metrics(data[e['name']])))
        flight_rows.extend(dict(requested_method=e['name'], canonical_method=e['canonical_name'],
                                kind=e['kind'], fitting_target=e.get('target'), fit_seed=e.get('seed'), **r)
                           for r in data[e['name']])
    _csv(out/'closed_loop_methods.csv', method_rows)
    _csv(out/'closed_loop_flights.csv', flight_rows)
    _csv(out/'constraint_margins.csv', _constraint_rows(entries,data))
    refs = [e for e in complete_entries if e['kind'] in ('base', 'fixed', 'schedule', 'ridge')]
    pairs, pair_rows = {}, []
    for e in complete_entries:
        for ref in refs:
            if e['name'] == ref['name']:
                continue
            p = paired_statistics(data[e['name']], data[ref['name']], resamples)
            pairs[e['name']+'__'+ref['name']] = p
            pair_rows.append(dict(method=e['name'], reference=ref['name'], n_scenarios=p['n_scenarios'],
                                  hits_gained=p['hits_gained'], hits_lost=p['hits_lost'],
                                  positive_scenarios=p['positive_scenarios'], negative_scenarios=p['negative_scenarios'],
                                  **{k+'_'+name: value for k, v in p['metrics'].items()
                                     for name, value in [('mean', v['mean']), ('ci95_low', v['ci95'][0]), ('ci95_high', v['ci95'][1])]}))
    _csv(out/'paired_method_comparisons.csv', pair_rows)
    save_json(out/'paired_method_comparisons.json', pairs)
    aggregate = _group_averages(entries, data, case_count)
    group_pairs = {}
    for key, group in aggregate.items():
        for ref_key, ref in aggregate.items():
            if ref_key[0] in ('base', 'fixed', 'schedule', 'ridge') and key != ref_key:
                group_pairs['|'.join(map(str,key))+'__'+'|'.join(map(str,ref_key))] = _group_pair(group, ref, resamples)
    save_json(out/'paired_family_comparisons.json', group_pairs)
    save_json(out/'family_scenario_means.json', {'|'.join(map(str,k)): v for k,v in aggregate.items()})
    answers = _answers(headroom, offline, group_pairs, entries, data, complete)
    canonical_names = {e['canonical_name'] for e in entries}
    unique_results = [r for name in canonical_names for r in data.get(name, [])]
    execution_counts=_execution_counts(store,rows,unique_results,train_count)
    save_json(out/'actual_execution_counts.json',execution_counts)
    evidence_check=[]
    if complete:
        evidence_check=verify_flight_evidence([r for r in rows if r['record_status']=='completed']+unique_results,
                                              manifest['id'])
        _csv(out/'raw_evidence_verification.csv',evidence_check)
    stage_history=_read_optional(root/'stage_history.json',[])
    if (root/'stage_history.jsonl').is_file():
        stage_history=[json.loads(line) for line in (root/'stage_history.jsonl').read_text(encoding='utf-8').splitlines()
                       if line.strip()]
    summary = dict(schema='plan-report/1', generated_utc=datetime.now(timezone.utc).isoformat(),
                   experiment_identity=manifest['id'], status='COMPLETED' if complete else 'INCOMPLETE',
                   training_cases=train_count, acceptance_cases=case_count,
                   expected_states=len(expected_states), expected_labels=len(expected_states)*len(PLANS),
                   registered_states=len(registered), recorded_labels=len(rows), label_status_counts=dict(counts),
                   fitting_states=sum(r['labels_complete'] for r in coverage),
                   logical_methods=len(entries), unique_inference_methods=len(canonical_names),
                   selector_contract_complete=selector_contract_complete,
                   missing_selector_fits=sorted([list(v) for v in required_selectors-actual_selectors]),
                   completed_logical_evaluations=sum(len(v) for v in data.values()),
                   completed_actual_evaluations=len(unique_results), expected_actual_evaluations=len(canonical_names)*case_count,
                   missing_evaluations=missing, invalid_evaluations=invalid,
                   methods=method_rows, answers=answers, bootstrap=dict(unit='whole_scenario', resamples=resamples,
                       seed=BOOTSTRAP_SEED, fit_seeds_averaged_within_scenario=True, correction='unadjusted exploratory 95% intervals'),
                   source=manifest['source'], resources=manifest.get('resources', {}), runtime=manifest.get('runtime', {}),
                   execution_counts=execution_counts, raw_evidence_verified=len(evidence_check),
                   actual_deployment_worker_wall_s=sum(_number(r, 'wall_s') for r in unique_results),
                   branch_worker_wall_s=sum(_number(r, 'wall_s') for r in rows if r['record_status'] == 'completed'),
                   stage_state=_read_optional(root/'stage_state.json', {}),
                   stage_history=stage_history)
    figures = make_figures(out/'figures', entries, data, aggregate, group_pairs, offline, headroom,
                           predictions, case_count) if draw_figures else []
    summary['figures'] = figures
    save_json(out/'comparison_summary.json', summary)
    by_name = {r['name']: r for r in method_rows}
    text = ['# 计划级学习可行性与认证闭环实验', '',
            f"运行状态：**{'已完成' if complete else '尚未完成；以下为已落盘证据的阶段报告'}**。",
            f"源码提交：`{manifest['source']['commit']}`；实验身份：`{manifest['id']}`。", '',
            '## 1. 实验定义与完整性', '',
            '保留 2091 构型气动库、96 个预筛候选、P2 气动、1200 s 任务、8 s 变构锁定、'
            '双阶段 OCP 代理、后置校正、30 s 前视与独立审计，真实 OCP 备用接管开启。'
            '标签和闭环飞行均走真实认证执行链；内部名义预测仅用作控制输入。', '',
            f"训练场景 {train_count} 个，独立采纳场景 {case_count} 个。高层时刻 0、300、600、900 s，"
            '16 种冻结计划；每个计划仍按原 12 s 反馈、3 s 认证执行。', '',
            f"预期 {len(expected_states)} 个决策状态、{len(expected_states)*len(PLANS)} 项计划证据；"
            f"已登记 {len(registered)} 个状态、记录 {len(rows)} 项。状态分类：`{dict(counts)}`。"
            '不可达的后期状态明确保留；不为不存在的分支编造航程或回报。', '',
            f"部署比较共 {len(entries)} 个方法/拟合版本，对应 {len(canonical_names)} 个不同冻结推理策略；"
            f"已完成实际飞行 {len(unique_results)}/{len(canonical_names)*case_count} 条。"
            '完全相同的推理策略共享既有飞行，别名和完整策略哈希见 deployment_index.json。', '',
            '## 2. 计划空间的已测改进潜力', '']
    if headroom.get('by_time'):
        text += ['| 决策时刻 / s | 有效状态 | 起点平均回报 | 已测最佳固定 | 各状态已测最佳 | 最佳优势 | 起点/最佳命中 |',
                 '|---:|---:|---:|---:|---:|---:|---:|']
        for t in map(lambda v:str(int(v)), PLAN_TIMES):
            h = headroom['by_time'].get(t, {})
            if h.get('states'):
                text.append(f"| {t} | {h['states']} | {h['base_mean_G']:.4f} | {h['hindsight_fixed_mean_G']:.4f} | "
                            f"{h['oracle_mean_G']:.4f} | {h['oracle_mean_adv']:.4f} | {h['base_hits']}/{h['oracle_hits']} |")
        text += ['', '“各状态已测最佳”使用该状态全部候选结果事后选择，仅表征计划空间上限。'
                 '不同时间点的优势不相加，也不冒充完整闭环收益。', '',
                 '| 时刻 / s | 计划间航程误差标准差中位数 / km | 末速误差标准差中位数 / (m/s) | 同偏置下制动差异 | 同制动下偏置差异 |',
                 '|---:|---:|---:|---:|---:|']
        for t, h in headroom['by_time'].items():
            if h.get('states'):
                text.append(f"| {t} | {h['median_plan_std_dD_km']:.4f} | {h['median_plan_std_dV_mps']:.4f} | "
                            f"{h['mean_within_aim_brake_range']:.4f} | {h['mean_within_brake_aim_range']:.4f} |")
        text += ['', '最后两列为标签中平均回报极差，属于因素敏感性描述；逐对制动/偏置比较完整保存在 headroom.json。']
    else:
        text += ['标签或离线分析尚未完整生成。']
    text += ['', '## 3. 场景隔离的离线学习', '',
             '按完整扰动场景做 4 折外层评估与 3 折内层选择；归一化、成员早停及选择门槛只用训练折。'
             '五个拟合种子与 G/S 两种目标全部保留，不依据外层或采纳集挑目标。'
             '神经网络成员以整场景 bootstrap，训练与早停场景互斥。', '',
             '| 方法 | 目标 | 拟合种子 | 平均真实优势 | 命中增加/损失 | 正/负收益选择 | 遗憾 | 上限恢复比例 |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in offline_rows:
        if r['decision_time'] == 'all' and r.get('states'):
            text.append(f"| {FAMILY_ZH[r['family']]} | {r['target']} | {r['seed']} | {r['mean_adv']:.6f} | "
                        f"{r['hits_gained']}/{r['hits_lost']} | {r['positive']}/{r['negative']} | "
                        f"{r['regret_mean']:.6f} | {_pretty(r.get('recovery'))} |")
    text += ['', '这里的命中与选择次数以不同决策状态的反事实分支计数，不能当作 32 次完整部署的命中数。', '',
             '## 4. 独立场景的完整闭环结果', '',
             '| 方法/目标/拟合种子 | 完成评价数 | 命中 | 平均回报 | 平均绝对航程误差 / km | 平均绝对末速误差 / (m/s) | 实际越限 | 其他失败 | 平均变构次数 | 平均耗时 / s |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for e in entries:
        r = by_name[e['name']]
        if r['n']:
            text.append(f"| {_method_label(e)} | {r['n']}/{case_count} | {r['hits']} | {r['mean_G']:.4f} | "
                        f"{r['mean_abs_dD_km']:.3f} | {r['mean_abs_dV_mps']:.3f} | {r['physical_violations']} | "
                        f"{r['other_failures']} | {r['mean_switches']:.2f} | {r['mean_wall_s']:.2f} |")
    text += ['', '误差对所有已评价场景计算，失败结果没有剔除；正负有向误差同时保存在 CSV。'
             '正常飞完但未命中与认证/执行/物理失败分列。不能把认证拒绝解释为实际物理越限。', '',
             '### 配对差值与不确定性', '',
             '以下先在每个场景内平均五个拟合种子，再按完整场景重采样，避免把种子重复当作独立场景。'
             f'采用 {resamples} 次 bootstrap 的未作多重比较校正的 95% 区间。'
             '每个种子对起点规则及每个经典选择器的完整配对结果见 paired_method_comparisons.csv。', '',
             '| 方法（五种子） | 比较对象 | 平均回报差 [95% CI] | 命中率差 [95% CI] |',
             '|---|---|---:|---:|']
    for key, values in group_pairs.items():
        lhs, rhs = key.split('__')
        if lhs.startswith('mlp|') or rhs == 'base|None':
            lf, lt = lhs.split('|'); rf, rt = rhs.split('|')
            text.append(f"| {FAMILY_ZH[lf]}/{lt} | {FAMILY_ZH[rf]}/{rt} | {_ci_text(values['G'])} | {_ci_text(values['hit'])} |")
    classical = [r for r in method_rows if r['kind'] in ('fixed','schedule','ridge') and r['n'] == case_count]
    if classical:
        best = max(classical, key=lambda r:r['mean_G'])
        text += ['', f"采纳集上观察到的最高经典平均回报为 {best['mean_G']:.6f}（`{best['name']}`）。"
                 '这是事后描述，不用于调参、挑选待部署模型或宣称独立选择后的显著性；所有经典比较均已保留。']
    text += ['', '## 5. 认证、复现与计算成本', '',
             f"基准前缀与 BASE 计划重新续飞对照 {reproduction['states']} 个状态，最大绝对回报差 "
             f"{_pretty(reproduction['max_abs_delta_G'], 9)}，最大航程差 {_pretty(reproduction['max_abs_delta_range_km'], 9)} km，"
             f"最大末速差 {_pretty(reproduction['max_abs_delta_speed_mps'], 9)} m/s，终止原因不一致 {reproduction['reason_mismatches']} 项。"
             '差异表完整保留；含墙钟预算的认证搜索可能导致分叉，不能将有差异的续飞称为逐位一致。', '',
             f"标签分支累计 worker 墙钟 {_pretty(summary['branch_worker_wall_s']/3600, 3)} h；"
             f"实际唯一部署累计 worker 墙钟 {_pretty(summary['actual_deployment_worker_wall_s']/3600, 3)} h。"
             '并行 worker 累计时间不等于用户等待的全流程墙钟。阶段真实起止与耗时见 stage_history；'
             '每条飞行的耗时包含原认证和证据记录开销，没有替换为快模型。', '',
             f"运行资源：`{manifest.get('resources', {})}`。Python/依赖版本完整记录在 identity.json。", '',
             f"原始证据与汇总一致性核验 {len(evidence_check)} 条；实际新增认证和 OCP 调用数见 actual_execution_counts.json。"
             '分支继承的前缀计数已扣除，完全相同策略的别名不重复计费。', '',
             '## 6. 三个核心问题', '',
             '**计划级决策本身是否有提升空间？** '+answers['plan_headroom'], '',
             '**神经网络能否稳定利用空间并超过经典方法？** '+answers['neural_utilisation'], '',
             '**是否足以开展正式计划级强化学习？** '+answers['formal_rl'], '',
             '本次是冻结 16 计划的选择器可行性实验；没有执行多轮计划级反事实策略迭代，不宣称全局最优。', '',
             '## 7. 原始数据与交付文件', '',
             '- `../identity.json`：源码、实际配置、物理输入、候选库、模型、场景与资源身份。',
             '- `../store/states/`：完整前缀状态与逐计划不可覆盖记录；`../plan_labels.jsonl` 为便捷导出。',
             '- `../learning/selectors/`：完整冻结策略、权重、归一化、输入与计划定义、门槛和哈希。',
             '- `../learning/outer_cv/`：每折模型、隔离场景与预测；`offline_by_seed.csv` 与 `offline_predictions.csv` 为完整汇总。',
             '- `../evidence/`：压缩原始飞行、实际积分样本、证书、审计与 OCP 调用记录。',
             '- `closed_loop_flights.csv`、`closed_loop_methods.csv`：全部闭环结果与失败分类。',
             '- `paired_method_comparisons.csv`：每个拟合版本对全部经典参照的场景配对结果。',
             '- `comparison_summary.json`、`baseline_reproduction.csv`、`figures/`、`SHA256SUMS`。', '']
    if not complete:
        text += [f"尚缺 {len(missing)} 个逻辑方法×场景结果；非终态记录 {len(invalid)} 项。未完成项见 comparison_summary.json。", '']
    (out/'PLAN_EXPERIMENT_REPORT_ZH.md').write_text('\n'.join(text), encoding='utf-8', newline='\n')
    _hash_delivery(root, complete)
    print(f"Plan report {summary['status']}: {out/'PLAN_EXPERIMENT_REPORT_ZH.md'}", flush=True)
    return summary
