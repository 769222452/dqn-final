"""Scenario-paired, fit-seed-aware V4R independent-test reporting."""

from __future__ import annotations

from collections import Counter
from io import BytesIO
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from target_rl.plan_identity import _write_once, content_hash

from .validation import InvalidScientificOutcome, validate_outcome


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write_text_once(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding='utf-8') != value:
            raise ValueError('Refusing to overwrite a different V4R report')
        return
    fd, temp = tempfile.mkstemp(prefix='.'+path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        if os.name == 'nt':
            os.rename(temp, path)
        else:
            os.link(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def validate_evaluation_outcomes(outcomes, case_ids, *, method, cfg=None):
    """Reject incomplete or invalid certified terminals before test aggregation.

    Both a newly dispatched evaluation and an identity-matching cached result
    pass through this boundary. A cache hash proves immutability, not that its
    contents were valid scientific measurements.
    """
    expected = tuple(case_ids)
    # The early-rejection reader may legitimately have no finished jobs at startup.
    if ((not expected and method != 'gate_partial') or len(expected) != len(set(expected))
            or not isinstance(outcomes, dict) or set(outcomes) != set(expected)):
        raise InvalidScientificOutcome(f'{method}: missing, duplicate, or unexpected independent-test case')

    def require_finite(value, context):
        if isinstance(value, float) and not math.isfinite(value):
            raise InvalidScientificOutcome(f'{context}: nonfinite diagnostic value')
        if isinstance(value, str) and value in ('NaN', '+Infinity', '-Infinity'):
            raise InvalidScientificOutcome(f'{context}: nonfinite diagnostic value')
        if isinstance(value, dict):
            if '__nonfinite_float__' in value:
                raise InvalidScientificOutcome(f'{context}: nonfinite diagnostic value')
            for key, part in value.items():
                require_finite(part, f'{context}/{key}')
        elif isinstance(value, list):
            for index, part in enumerate(value):
                require_finite(part, f'{context}/{index}')

    for case_id in expected:
        context = f'{method}/{case_id}'
        row = validate_outcome(outcomes[case_id], context=context, cfg=cfg)
        require_finite(row, context)
        stats = row.get('evidence_stats', {})
        if any(key in stats for key in ('attempted_steps', 'committed_steps')):
            from .paired_evidence import _check_counts
            try:
                _check_counts(row, 0.)
            except ValueError as exc:
                raise InvalidScientificOutcome(f'{context}: {exc}') from exc
        for key in ('hit', 'physical_violation', 'total_failure'):
            if type(row.get(key)) is not bool:
                raise InvalidScientificOutcome(f'{context}: missing/invalid {key}')
        switches = row.get('n_switches')
        if type(switches) is not int or switches < 0:
            raise InvalidScientificOutcome(f'{context}: missing/invalid n_switches')
        wall = row.get('wall_s')
        if isinstance(wall, bool) or not isinstance(wall, (int, float)) or not math.isfinite(wall) or wall < 0:
            raise InvalidScientificOutcome(f'{context}: missing/nonfinite wall_s')
        category = row['failure_category']
        completed = category in ('COMPLETED_HIT', 'COMPLETED_MISS')
        if (row['hit'] != (category == 'COMPLETED_HIT') or
                row['total_failure'] == completed or
                row['physical_violation'] != (category == 'PHYSICAL_CONSTRAINT_VIOLATION')):
            raise InvalidScientificOutcome(f'{context}: inconsistent terminal flags')
    return outcomes


def _summarize(outcomes, expected_cases=1024):
    rows = list(outcomes.values())
    if len(rows) != expected_cases:
        raise ValueError('Incomplete independent-test denominator')
    categories = Counter(row['failure_category'] for row in rows)
    completed = [row for row in rows if row['reason'] == 'END']
    return dict(cases=len(rows), hits=sum(row['hit'] for row in rows),
                hit_rate=float(np.mean([row['hit'] for row in rows])),
                mean_G=float(np.mean([row['G'] for row in rows])),
                completed=len(completed),
                mean_abs_dD_completed_km=float(np.mean([abs(row['dD_km']) for row in completed])) if completed else None,
                mean_abs_dV_completed_mps=float(np.mean([abs(row['dV_mps']) for row in completed])) if completed else None,
                true_physical_violations=sum(row['physical_violation'] for row in rows),
                total_scientific_failures=sum(row['total_failure'] for row in rows),
                failure_categories=dict(sorted(categories.items())),
                mean_switches=float(np.mean([row['n_switches'] for row in rows])),
                total_wall_s=float(sum(row['wall_s'] for row in rows)))


def _plots(out, summary, comparisons, seeds, *, morph_only=False):
    """Create compact, deterministic figures from the frozen independent test."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    colors = {'fixed': '#205081', 'morph': '#178A8D'}
    names = [('legacy_fixed', 'Rule\nfixed'), ('strong_pc_fixed', 'PC\nfixed'),
             ('rl_fixed', 'API\nfixed'), ('legacy_morph', 'Rule\nmorph'),
             ('strong_pc_morph', 'PC\nmorph'), ('rl_morph', 'API\nmorph')]
    if morph_only:
        names = [(key, display) for key, display in names if key != 'rl_fixed']
    fig = Figure(figsize=(9, 3.7), facecolor='white')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    for axis, metric, label in zip(axes, ('hit_rate', 'mean_G'),
                                   ('Hit rate', 'Mean task return')):
        for position, (key, display) in enumerate(names):
            mode = 'fixed' if key.endswith('fixed') else 'morph'
            if key.startswith('rl_'):
                values = [summary[f'{key}_s{seed}'][metric] for seed in seeds]
                axis.scatter([position] * len(values), values, s=23,
                             color=colors[mode], alpha=.7, zorder=3)
                axis.plot([position-.19, position+.19], [np.mean(values)] * 2,
                          color=colors[mode], linewidth=2.5, zorder=4)
            else:
                axis.scatter(position, summary[key][metric], s=58,
                             color=colors[mode], marker='s', zorder=3)
        axis.set_xticks(range(len(names)), [name for _, name in names], fontsize=9)
        axis.set_ylabel(label, fontsize=10)
        axis.grid(axis='y', color='#DCE4EA', linewidth=.7)
        axis.set_axisbelow(True)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylim(-.02, 1.02)
    fig.tight_layout(pad=1.5)

    out = Path(out)
    files = {}
    for filename, figure in [('V4R_METHOD_SUMMARY.png', fig)]:
        stream = BytesIO()
        figure.savefig(stream, dpi=220, format='png', metadata={'Software': 'V4R'})
        payload = stream.getvalue()
        _write_binary_once(out/filename, payload)
        files[filename] = hashlib.sha256(payload).hexdigest()

    fig = Figure(figsize=(8, 2.9), facecolor='white')
    FigureCanvasAgg(fig)
    axis = fig.subplots()
    for position, item in enumerate(comparisons):
        center = 100 * item['mean_hit_difference']
        low, high = [100 * x for x in item['bonferroni_97_5pct_two_sided']]
        axis.plot([low, high], [position, position], color='#178A8D', linewidth=2.4)
        axis.scatter(center, position, color='#205081', s=56, zorder=3)
    axis.axvline(0, color='#788896', linewidth=1, linestyle='--')
    axis.set_yticks([0, 1], ['API morph − PC morph',
                           'API morph − Rule morph' if morph_only else 'API morph − API fixed'])
    axis.invert_yaxis()
    axis.set_xlabel('Paired hit-rate difference / percentage points')
    axis.set_xlim(min(0, *(100 * x for item in comparisons for x in
                          item['bonferroni_97_5pct_two_sided'])) - 2,
                  max(0, *(100 * x for item in comparisons for x in
                          item['bonferroni_97_5pct_two_sided'])) + 2)
    axis.grid(axis='x', color='#DCE4EA', linewidth=.7)
    axis.set_axisbelow(True)
    axis.spines[['top', 'right', 'left']].set_visible(False)
    fig.tight_layout(pad=1.4)
    stream = BytesIO()
    fig.savefig(stream, dpi=220, format='png', metadata={'Software': 'V4R'})
    payload = stream.getvalue()
    filename = 'V4R_PRIMARY_COMPARISONS.png'
    _write_binary_once(out/filename, payload)
    files[filename] = hashlib.sha256(payload).hexdigest()
    return files


def _write_binary_once(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError('Refusing to overwrite a different V4R figure')
        return
    fd, temp = tempfile.mkstemp(prefix='.'+path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if os.name == 'nt':
            os.rename(temp, path)
        else:
            os.link(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _paired_effects(methods, cases, seeds, comparison, bootstraps):
    left_pattern, right_pattern = comparison
    by_scenario = {}
    for case in cases:
        by_scenario.setdefault(case['scenario_id'], []).append(case['case_id'])
    scenarios = sorted(by_scenario)
    if len(scenarios) != 512 or any(len(by_scenario[s]) != 2 for s in scenarios):
        raise ValueError('Paired V4R bootstrap needs 512 whole two-target scenario clusters')
    values = np.empty((len(seeds), len(scenarios)), float)
    case_differences = np.empty((len(seeds), len(scenarios), 2), float)
    reward = np.empty_like(values)
    for i, seed in enumerate(seeds):
        left = methods[left_pattern.format(seed=seed)]
        right = methods[right_pattern.format(seed=seed)]
        for j, name in enumerate(scenarios):
            pair = by_scenario[name]
            case_differences[i, j, :] = [float(left[c]['hit'])-float(right[c]['hit']) for c in pair]
            values[i, j] = case_differences[i, j, :].mean()
            reward[i, j] = np.mean([float(left[c]['G'])-float(right[c]['G']) for c in pair])
    rng = np.random.default_rng(20261202)
    bootstrap = np.empty(int(bootstraps), float)
    for k in range(len(bootstrap)):
        row = rng.integers(0, len(seeds), len(seeds))
        col = rng.integers(0, len(scenarios), len(scenarios))
        bootstrap[k] = float(values[np.ix_(row, col)].mean())
    return dict(comparison=f'{left_pattern} minus {right_pattern}',
                mean_hit_difference=float(values.mean()),
                mean_G_difference=float(reward.mean()),
                each_fit_seed_hit_difference={str(seed): float(values[i].mean()) for i, seed in enumerate(seeds)},
                descriptive_95pct_two_sided=[float(x) for x in np.quantile(bootstrap, [.025, .975])],
                bonferroni_97_5pct_two_sided=[float(x) for x in np.quantile(bootstrap, [.0125, .9875])],
                paired_case_discordance_fraction=float(np.mean(case_differences != 0)),
                paired_scenario_any_discordance_fraction=float(np.mean(np.any(case_differences != 0, axis=2))),
                paired_scenario_net_discordance_fraction=float(np.mean(values != 0)),
                paired_scenario_discordance_fraction=float(np.mean(values != 0)),
                scenario_clusters=len(scenarios), independent_fit_seeds=len(seeds),
                both_targets_preserved_within_cluster=True)


def build_report(out, manifest, cfg, cases):
    out = Path(out)
    ids = [case['case_id'] for case in cases]
    if len(ids) != 1024 or len(set(ids)) != 1024:
        raise ValueError('Independent-test case manifest is incomplete or duplicated')
    names = ['legacy_fixed', 'strong_pc_fixed', 'legacy_morph', 'strong_pc_morph']
    for morph in (False, True):
        for seed in cfg['v4r']['training_seeds']:
            names.append(f'rl_{"morph" if morph else "fixed"}_s{seed}')
    methods = {}
    for name in names:
        row = _read(out/'evaluation'/f'{name}.json')
        raw = {key: value for key, value in row.items() if key != 'sha256'}
        if (row.get('schema') != 'v4r-independent-test/1' or
                row.get('experiment_id') != manifest['id'] or
                row.get('method') != name or
                type(row.get('morph')) is not bool or
                row['morph'] != ('_morph' in name) or
                (row.get('policy_hash') is None) != name.startswith('strong_pc_') or
                row.get('sha256') != content_hash(raw)):
            raise ValueError('Test result identity mismatch: '+name)
        methods[name] = validate_evaluation_outcomes(row.get('outcomes'), ids, method=name, cfg=cfg)
    summary = {name: _summarize(rows) for name, rows in methods.items()}
    seeds = cfg['v4r']['training_seeds']
    comparisons = [
        _paired_effects(methods, cases, seeds,
                        ('rl_morph_s{seed}', 'strong_pc_morph'), cfg['experiment']['bootstrap']),
        _paired_effects(methods, cases, seeds,
                        ('rl_morph_s{seed}', 'rl_fixed_s{seed}'), cfg['experiment']['bootstrap']),
    ]
    claims_positive = all(item['bonferroni_97_5pct_two_sided'][0] > 0 for item in comparisons)
    figures = _plots(out, summary, comparisons, seeds)
    report = dict(schema='v4r-final-report/1', experiment_id=manifest['id'],
                  source_commit=manifest['source']['commit'],
                  method_summaries=summary, primary_comparisons=comparisons,
                  both_primary_hit_improvements_supported=bool(claims_positive),
                  scientific_limits=['F/M denote empirical finite-plan hull strata, not physical reachability',
                                     'The physical model retains assumed all-pairs morphing and linear coefficient blending',
                                     'Zero observed violations are counts, not zero risk',
                                     'Acceptance cases were reused for improvement decisions; this test set was not'],
                  test_cases=1024, scenario_clusters=512, training_seeds=seeds,
                  figures=figures)
    report['sha256'] = content_hash(report)
    _write_once(out/'V4R_REPORT.json', report)
    lines = ['# V4R 独立测试结果', '',
             f'实验身份：`{manifest["id"]}`；源码提交：`{manifest["source"]["commit"]}`。',
             '每种方法均在预先冻结的 512 个独立扰动场景 × 2 个目标上测试，全部预定案例进入分母。',
             '', '| 方法 | 命中/1024 | 平均 G | 真实越限 | 总科学失败 | 平均变构次数 | 总计算秒 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name in names:
        row = summary[name]
        lines.append(f'| {name} | {row["hits"]} | {row["mean_G"]:.6f} | '
                     f'{row["true_physical_violations"]} | {row["total_scientific_failures"]} | '
                     f'{row["mean_switches"]:.2f} | {row["total_wall_s"]:.1f} |')
    lines += ['', '## 预先指定的两项配对比较', '']
    for item in comparisons:
        lo95, hi95 = item['descriptive_95pct_two_sided']
        lo, hi = item['bonferroni_97_5pct_two_sided']
        lines.append(f'- {item["comparison"]}：命中率差 {item["mean_hit_difference"]:.6f}；'
                     f'描述性 95% 区间 [{lo95:.6f}, {hi95:.6f}]；'
                     f'Bonferroni 97.5% 区间 [{lo:.6f}, {hi:.6f}]。')
    lines += ['', f'两项命中率正收益同时得到区间支持：**{"是" if claims_positive else "否"}**。',
              '5 个完整训练种子与每个种子内的 5 个集成成员分别计数；区间同时按训练种子和整场景重采样。',
              'F/M 为有限计划样本的经验凸包内外；固定构型为工程指定 F8D_01351。',
              '模型仍使用全对可变构假设与线性气动系数过渡，不能外推为真实机构或高保真 CFD 验证。',
              '方法汇总见 V4R_METHOD_SUMMARY.png；两项主要配对比较见 V4R_PRIMARY_COMPARISONS.png。',
              '完整原始方法表、失败分类及逐案例结果见 V4R_REPORT.json 与 evaluation/。', '']
    _write_text_once(out/'V4R_REPORT_ZH.md', '\n'.join(lines))
    return report
