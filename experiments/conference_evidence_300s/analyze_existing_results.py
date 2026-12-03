"""Analyze archived data only. No production package is imported or executed."""
import argparse
import collections
import csv
import io
from pathlib import Path
import re

import numpy as np

from common import (BASE, HERE, ROOT, SCHEMA, comparable, completion, digest, evidence,
                    paired_statistics, prefix, geometry_check, read_json, read_steps,
                    sha, validate_inventory, write_output)


def scenario(offset):
    dh, dv = offset if offset is not None else (0., 0.)
    return f'dh{dh:g}_dv{dv:g}'


def read_case(path, window):
    summary = read_json(path)
    setup_path = path.with_name('setup.json')
    setup = read_json(setup_path) if setup_path.exists() else {}
    policy = summary['policy']
    trained = re.search(r'train_(pi|blocks)_seed(\d+)', path.parent.name)
    if trained:
        policy_id = trained.group(0)
        seed = int(trained.group(2))
    elif 'constant CL ' in policy:
        policy_id = 'const' + policy.split('constant CL ')[1]
        seed = None
    else:
        hit = re.search(r'seed(\d+)', policy)
        seed = int(hit.group(1)) if hit else None
        policy_id = f'seed{seed}' if seed is not None else policy
    sid = scenario(summary.get('initial_offset_h_V'))
    steps_path = path.with_name('steps.jsonl.gz')
    steps = read_steps(steps_path) if steps_path.exists() else []
    record = prefix(steps, summary, window)
    geom = geometry_check(steps)
    assets = [evidence(path)]
    if setup_path.exists():
        assets.append(evidence(setup_path))
    if steps_path.exists():
        assets.append(evidence(steps_path))
    chain = setup.get('chain')
    # This is the recorded policy representation, not a claim of reloadable weights.
    policy_hash = digest(chain) if chain is not None else (digest({'constant_cl': policy_id}) if seed is None else None)
    contract = digest({k: setup[k] for k in ('ocp', 'safety', 'inner', 'model_sha256') if k in setup}) if setup else None
    record.update(schema_version=SCHEMA, protocol_id='historical_improve_1200s',
                  method_id=summary['objective']+'|'+summary['inner']+'|'+policy_id,
                  policy_id=policy_id, execution_arm=summary['objective'],
                  morph_mode='MORPH_OBSERVED' if geom['morph_observed'] else 'UNVERIFIED',
                  source_commit=setup.get('source', {}).get('commit'), evidence_base_commit=BASE,
                  source_dirty=setup.get('source', {}).get('uncommitted_changes'),
                  experiment_identity=None, physics_asset_hash=None, aerodynamic_database_hash=None,
                  execution_contract_hash=contract, information_contract_hash=None,
                  recorded_surrogate_model_hash=setup.get('model_sha256'), policy_hash=policy_hash,
                  scenario_id=sid, scenario_kind='nominal' if sid == 'dh0_dv0' else 'initial_state_offset',
                  training_seed=seed, ensemble_member_count=5 if seed is not None else None,
                  ensemble_count_basis='historical ensemble definition; full training run count is separate',
                  task_duration_s=1200., observation_time_s=window, original_task_id='MISSION_DRIVEN_MORPHING',
                  data_use='historical_development_evidence', range_at_original_end_km=summary['range_km'],
                  original_terminal_state=None, original_metrics=summary.get('metrics', {}),
                  actual_geometry_record_validation=geom, elapsed_wall_s=summary.get('wall_s'),
                  source_evidence=assets, data_manifest_hash=digest(assets), record_status='UNVERIFIED',
                  null_reasons={'experiment_identity': 'No complete per-run dependency manifest in historical record',
                                'physics_asset_hash': 'Do not substitute present tree assets for unrecorded historical assets',
                                'aerodynamic_database_hash': 'Not recorded per historical flight',
                                'information_contract_hash': 'No formal information-contract identity recorded',
                                'original_terminal_state': 'Summary does not preserve complete terminal state',
                                'missing_setup_or_steps': 'Missing files remain missing; no regenerated flight',
                                'policy_hash': 'Null when no serialized policy or constant definition is archived'})
    return record


def formal_comparisons(rows, manifest, inventory):
    """Only explicitly assigned, complete, identified 2x2 data may enter primary comparisons."""
    out = {}
    required = ('C_F', 'C_M', 'R_F', 'R_M')
    present = {r.get('group') for r in rows}
    missing_groups = [g for g in required if g not in present]
    for a, b in [('R_M', 'R_F'), ('R_M', 'C_M'), ('C_M', 'C_F'), ('R_F', 'C_F')]:
        name = a+'-'+b
        issues = []
        if inventory['status'] != 'VERIFIED':
            issues.append('NO_COMPLETE_FROZEN_EXPECTED_CASES')
        if a not in present or b not in present:
            issues.append('MISSING_GROUP')
        if issues:
            out[name] = {'status': 'BLOCKED', 'reasons': issues}
            continue
        aa = [r for r in rows if r.get('group') == a and r.get('scenario_kind') != 'nominal']
        bb = [r for r in rows if r.get('group') == b and r.get('scenario_kind') != 'nominal']
        seeds = sorted({r['training_seed'] for r in aa}, key=str)
        scenario_ids = sorted({r['scenario_id'] for r in aa})
        matrix = []
        for seed in seeds:
            values = []
            for sid in scenario_ids:
                left = [r for r in aa if r['training_seed'] == seed and r['scenario_id'] == sid]
                right = [r for r in bb if r['training_seed'] in (seed, None) and r['scenario_id'] == sid]
                if len(left) != 1 or len(right) != 1:
                    issues.append('MISSING_OR_AMBIGUOUS_PAIR')
                    continue
                x, y = left[0], right[0]
                issues.extend(comparable(x, y))
                for row in (x, y):
                    if row.get('actual_geometry_record_validation', {}).get('fixed_audit_status') != 'VERIFIED' and row['group'].endswith('_F'):
                        issues.append('FIXED_GEOMETRY_NOT_VERIFIED')
                    if row.get('observation_window_validity') != 'VERIFIED':
                        issues.append('WINDOW_CONSTRAINTS_NOT_VERIFIED')
                if x.get('range_at_observation_km') is None or y.get('range_at_observation_km') is None:
                    issues.append('MISSING_OBSERVATION_NO_FAILURE_IMPUTATION')
                    continue
                values.append(x['range_at_observation_km']-y['range_at_observation_km'])
            matrix.append(values)
        if not matrix or not scenario_ids:
            issues.append('NO_PAIRED_RANDOM_SCENARIOS')
        if issues:
            out[name] = {'status': 'BLOCKED', 'reasons': sorted(set(issues))}
        else:
            # Bonferroni two-primary family => each interval 97.5%; auxiliaries descriptive 95%.
            out[name] = {'status': 'VERIFIED', 'comparison_kind': 'primary' if a == 'R_M' else 'descriptive',
                         'statistics': paired_statistics(matrix, confidence=.975 if a == 'R_M' else .95),
                         'matrix': matrix, 'seeds': seeds, 'scenario_ids': scenario_ids}
    out['interaction'] = {'status': 'BLOCKED', 'reasons': ['COMPLETE_IDENTIFIED_FOUR_GROUP_MATRIX_REQUIRED']}
    if all(out[k]['status'] == 'VERIFIED' for k in ('R_M-R_F', 'C_M-C_F')):
        rm, cm = out['R_M-R_F'], out['C_M-C_F']
        if rm['scenario_ids'] == cm['scenario_ids'] and (cm['seeds'] == [None] or cm['seeds'] == rm['seeds']):
            matrix = np.asarray(rm['matrix'])-np.asarray(cm['matrix'])
            out['interaction'] = {'status': 'VERIFIED', 'comparison_kind': 'descriptive',
                                  'statistics': paired_statistics(matrix)}
    return {'missing_groups': missing_groups, 'comparisons': out}


def archived_seven_seed():
    path = ROOT/'experiments/aoa_fix/v16_heldout3_archive.json'
    doc = read_json(path)
    data = doc['ranges']
    reference = data['const0.025']
    seeds = sorted(int(k[4:]) for k in data if k.startswith('seed'))
    ids = sorted(k for k in reference if k != 'dh0_dv0')
    if any(set(data[f'seed{s}']) != set(reference) for s in seeds):
        raise ValueError('Archive scenario coverage mismatch')
    matrix, rows = [], []
    for seed in seeds:
        values = [data[f'seed{seed}'][i]['range_km']-reference[i]['range_km'] for i in ids]
        matrix.append(values)
        rows.append({'seed': seed, 'paired_scenarios': len(ids),
                     'mean_gain_km': float(np.mean(values)),
                     'recorded_DONE_count': sum(data[f'seed{seed}'][i]['stop'] == 'DONE' for i in ids),
                     'stops': dict(collections.Counter(data[f'seed{seed}'][i]['stop'] for i in ids)),
                     'nominal_gain_km': data[f'seed{seed}']['dh0_dv0']['range_km']-reference['dh0_dv0']['range_km'],
                     'statistics': paired_statistics([values])})
    return {'status': 'VERIFIED_ARITHMETIC_ONLY', 'evidence': evidence(path), 'source_description': doc['source'],
            'rows': rows, 'overall': paired_statistics(matrix), 'reference_replicates': len(ids),
            'matrix_seed_by_scenario': matrix, 'scenario_ids': ids,
            'notes': ['All seven seeds retained, including seed59 refusal and truncated range.',
                      'DONE alone is not an independently verified full-flight success.',
                      'No archived 300 s states here; this is historical full-task range arithmetic.',
                      'Shared classical reference is not seven independent reference experiments.',
                      'Intervals descriptive; historical data already inspected, not a new held-out claim.']}


def analyze(window, expected=None):
    rows, errors = [], []
    for path in sorted((ROOT/'experiments/improve').rglob('summary.json')):
        try:
            rows.append(read_case(path, window))
        except (ValueError, OSError, EOFError, KeyError, TypeError) as exc:
            errors.append({'path': path.relative_to(ROOT).as_posix(), 'error_type': type(exc).__name__, 'message': str(exc)})
    inventory = validate_inventory(rows, expected)
    if errors:
        inventory['status'] = 'INCOMPLETE'
    original_path = ROOT/'experiments/improve/report_local/report.json'
    original = read_json(original_path)
    original_reproduction = []
    for arm, stored in sorted(original['arms'].items()):
        # Compare only the archived 21-state training summaries; nominal sweeps are separate experiments.
        found = [r for r in rows if 'flights_trained/' in r['source_evidence'][0]['path'] and
                 r['execution_arm']+'|'+r['policy_id'] == arm]
        mean = float(np.mean([r['range_at_original_end_km'] for r in found])) if found else None
        original_reproduction.append({'arm': arm, 'reported': stored, 'available_case_count': len(found),
                                      'recomputed_range_km': mean,
                                      'reproduction_status': ('VERIFIED' if len(found) == stored['states'] and
                                         abs(mean-stored['range_km']) < 1e-9 else 'UNVERIFIED')})
    arms = original['arms']
    attribution = {
        'v16_RL_minus_v16_constant_km': arms['v16|seed101']['range_km']-arms['v16|const0.025']['range_km'],
        'execution_layer_at_constant_CL_km': arms['aligned@minimal_first|const0.025']['range_km']-arms['v16|const0.025']['range_km'],
        'retrained_pi17_minus_aligned_constant_km': arms['aligned@minimal_first|train_pi_seed17']['range_km']-arms['aligned@minimal_first|const0.025']['range_km'],
        'retrained_blocks17_minus_pi17_km': arms['aligned@minimal_first|train_blocks_seed17']['range_km']-arms['aligned@minimal_first|train_pi_seed17']['range_km']}
    by_policy = {}
    for policy in ('train_pi_seed17', 'train_blocks_seed17'):
        found = [r for r in rows if r['policy_id'] == policy]
        nominal = [r for r in found if r['scenario_kind'] == 'nominal']
        perturbed = [r for r in found if r['scenario_kind'] != 'nominal']
        by_policy[policy] = {'nominal_count': len(nominal), 'perturbed_count': len(perturbed),
                             'nominal_range_km': nominal[0]['range_at_original_end_km'] if len(nominal) == 1 else None,
                             'perturbed_mean_range_km': float(np.mean([r['range_at_original_end_km'] for r in perturbed])) if perturbed else None,
                             'full_independent_training_seeds': [17], 'internal_ensemble_count': 5}
    paired = {}
    pi = {r['scenario_id']: r for r in rows if r['policy_id'] == 'train_pi_seed17'}
    blocks = {r['scenario_id']: r for r in rows if r['policy_id'] == 'train_blocks_seed17'}
    if set(pi) == set(blocks) and pi:
        for name, ids in [('historical_21_including_nominal', sorted(pi)),
                          ('perturbed_20_only', sorted(set(pi)-{'dh0_dv0'}))]:
            vals = [blocks[s]['range_at_original_end_km']-pi[s]['range_at_original_end_km'] for s in ids]
            paired[name] = {'status': 'VERIFIED_ARITHMETIC_ONLY', 'statistics': paired_statistics([vals]),
                            'scenario_ids': ids, 'differences_km': vals,
                            'note': 'Descriptive existing-summary comparison; missing per-run identity and trajectory remains unresolved'}
    report = {'schema_version': SCHEMA, 'base_commit': BASE, 'status': 'DRAFT' if not errors else 'INCOMPLETE',
              'analysis_kind': 'prefix_observation', 'original_task_duration_s': 1200., 'observation_window_end_s': window,
              'inventory': inventory, 'read_errors': errors, 'record_count': len(rows),
              'attempted_source_summary_count': len(rows)+len(errors),
              'exact_prefix_observations': sum(r['observation_available'] for r in rows),
              'prefix_missing_reasons': dict(collections.Counter(r['reason'] for r in rows if not r['observation_available'])),
              'completion_categories': dict(collections.Counter(r['completion_category'] for r in rows)),
              'original_report': evidence(original_path), 'original_aggregate_checks': original_reproduction,
              'historical_attribution_from_report': attribution, 'nominal_and_perturbed_separated': by_policy,
              'blocks_minus_pi_recomputed': paired,
              'historical_comparisons_as_reported_not_recomputed': original['comparisons'],
              'formal_2x2': formal_comparisons(rows, expected, inventory),
              'seven_seed_historical_archive': archived_seven_seed(),
              'new_independent_300s_results': False,
              'scope_note': 'Existing data only; exploratory coverage cannot establish complete formal denominator or fresh validation'}
    return report, rows


def render(report):
    lines = ['# 最大航程历史结果证据报告', '', f"基础：`{BASE}`。状态：{report['status']}；没有新飞行或训练。",
             '', '## 用户指定结果及可复算范围', '', '| 方法 | 原报告平均航程/km | 原报告样本 | 本分支逐例复算 |', '|---|---:|---:|---|']
    for x in report['original_aggregate_checks']:
        lines.append(f"| {x['arm']} | {x['reported']['range_km']:.6f} | {x['reported']['states']} | {x['reproduction_status']}（{x['available_case_count']} 份逐例摘要） |")
    lines += ['', '21 个初态包含 1 个名义点和 20 个扰动初态；不是 21 个独立随机点。',
              '原表 12 组中，10 组在本分支缺少完整逐例结果，不能凭表重建配对置信区间；两组重训练各 21 份摘要均可复算均值。',
              '', '## 贡献归因', '']
    for k, v in report['historical_attribution_from_report'].items():
        lines.append(f'- `{k}`：{v:+.6f} km（已有汇总表算术）。')
    lines += ['', '执行层贡献与 RL 增益分开。RL 重训练每种算法只有 seed17，五个网络成员不等于五次训练。',
              '松弛非线性优化数值仅作数值参考；本次不将其重新认证为全局物理上界。',
              '', '## 300 s 观察窗口', '',
              f"读取 {report['record_count']} 份逐例摘要；{report['exact_prefix_observations']} 份有精确窗口记录。",
              '42 份重训练摘要没有逐步日志，因此无法恢复其 300 s 状态。其余日志按 pre_context.x 对应 t_start_s、range_m 对应 t_end_s 读取。',
              '现有采样热流可计算 0.5 s 左端点累计值；没有完整独立审计证据时，窗口约束有效性仍为 UNVERIFIED。',
              '原任务在窗口后失败仍保留此前记录；窗口前失败不补造终态。',
              '', '## 四组对照', '',
              'C_F、C_M、R_F、R_M 尚无冻结、身份完备的逐案例清单。正式比较 BLOCKED；常值 CL 不可命名为固定外形。',
              '有轨迹的常值 CL 案例确实观测到换形。原归档含不同执行层、内环及策略，不自动作为同条件四组。',
              '', '## 七训练种子历史复核（独立于 improve 单种子结果）', '',
              '| 种子 | 40 个扰动初态平均差/km | 原记录 DONE |', '|---|---:|---:|']
    for x in report['seven_seed_historical_archive']['rows']:
        lines.append(f"| {x['seed']} | {x['mean_gain_km']:+.6f} | {x['recorded_DONE_count']}/40 |")
    avg = report['seven_seed_historical_archive']['overall']['mean']
    lines += ['', f'保留全部种子的等权均值：{avg:+.6f} km。seed59 的认证拒绝保留，未改称物理超限。',
              '原 DONE 缺少终止时间及原始轨迹复核，不等于本次独立验证成功。描述性区间按种子与共享场景交叉重采样，不能把 280 个单元当独立样本。',
              '', '原始引用、哈希、缺失字段原因、全部逐例记录见同目录 JSON/CSV。', '']
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--window', type=float, default=300.)
    p.add_argument('--expected', type=Path)
    p.add_argument('--out', type=Path, default=HERE/'reports')
    a = p.parse_args()
    expected = read_json(a.expected) if a.expected else None
    report, rows = analyze(a.window, expected)
    write_output(a.out, 'REPORT.json', report)
    write_output(a.out, 'REPORT_ZH.md', render(report))
    write_output(a.out, 'RESULTS_LONG.json', rows)
    fields = ['method_id', 'scenario_id', 'scenario_kind', 'training_seed', 'ensemble_member_count',
              'analysis_kind', 'original_task_duration_s', 'observation_window_end_s',
              'observation_available', 'observation_window_completed', 'observation_window_validity',
              'range_at_observation_km', 'range_at_original_end_km', 'original_mission_completed',
              'completion_category', 'raw_stop_reason', 'morph_mode', 'reason']
    s = io.StringIO(newline='')
    writer = csv.DictWriter(s, fields, extrasaction='ignore', lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    write_output(a.out, 'RESULTS_LONG.csv', s.getvalue())
    print('Existing-data report written:', a.out)


if __name__ == '__main__':
    main()
