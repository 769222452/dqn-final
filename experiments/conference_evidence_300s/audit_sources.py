"""Static audit of the pinned project-latest tree; never constructs a flight."""
import argparse
import ast
import csv
import hashlib
from pathlib import Path

import numpy as np
import yaml

from common import BASE, HERE, ROOT, SCHEMA, digest, evidence, git, read_json, sha, write_output


def asset_match(meta, field, path):
    actual = sha(path) if path.exists() else None
    return {'field': field, 'path': path.relative_to(ROOT).as_posix(),
            'expected_sha256': meta.get(field), 'actual_sha256': actual,
            'status': 'MATCHED' if actual is not None and meta.get(field) == actual else 'BLOCKED'}


def audit():
    runtime = read_json(ROOT/'configs/runtime.json')
    physical = runtime['physical']
    mission = yaml.safe_load((ROOT/physical['mission']).read_text(encoding='utf-8-sig'))
    db = ROOT/physical['snapshot']
    manifest = read_json(db/'manifest.json')
    checks = []
    for item in manifest['files']:
        path = (db/item['path']).resolve()
        actual = sha(path) if path.is_relative_to(db) and path.is_file() else None
        checks.append({'path': item['path'], 'expected_sha256': item['sha256'],
                       'actual_sha256': actual,
                       'status': 'MATCHED' if actual == item['sha256'] else 'BLOCKED'})
    with np.load(db/'aerodynamics/p2_grid.npz', allow_pickle=False) as z:
        ids = z['geometry_ids'].astype(str).tolist()
        shape = list(z['CL'].shape)
        domain = {'mach': [float(z['mach_grid'][0]), float(z['mach_grid'][-1])],
                  'alpha_deg': [float(z['alpha_deg_grid'][0]), float(z['alpha_deg_grid'][-1])]}
        table_valid = bool(z['usable_p2'].all() and np.isfinite(z['CL']).all() and
                           np.isfinite(z['CD_pressure']).all() and (z['CD_pressure'] > 0).all())
    with (db/'action_index.csv').open(encoding='utf-8-sig', newline='') as f:
        index_ids = [r['geometry_id'] for r in csv.DictReader(f)]
    axes_ok = (ids == manifest['geometry_ids'] == index_ids and
               shape == manifest['tensor_shape'] and len(set(ids)) == len(ids) == manifest['geometry_count'])
    models = []
    model_paths = [ROOT/runtime['surrogate']]
    model_paths += sorted((ROOT/'experiments/improve/surrogate_aligned_local/models').glob('*/controller.npz'))
    model_paths += sorted((ROOT/'experiments/aoa_fix/surrogate_local/models').glob('*/controller.npz'))
    for model in model_paths:
        meta = read_json(model.with_suffix('.json'))
        links = [asset_match(meta, 'model_sha256', model),
                 asset_match(meta, 'snapshot_sha256', db/'manifest.json'),
                 asset_match(meta, 'mission_sha256', ROOT/physical['mission']),
                 asset_match(meta, 'trajectory_sha256', ROOT/physical['trajectory'])]
        models.append({'metadata': evidence(model.with_suffix('.json')),
                       'control_contract': meta.get('control_contract'), 'objective': meta.get('objective', 'v16'),
                       'status': 'MATCHED' if all(x['status'] == 'MATCHED' for x in links) else 'BLOCKED',
                       'links': links})
    source_paths = sorted(set((ROOT/'src/certified_flight').glob('*.py')) |
                          set((ROOT/'src/rollout_improvement').glob('*.py')) |
                          set((ROOT/'configs').glob('*')) |
                          {ROOT/'scripts/aoa_gate_experiment.py', ROOT/'scripts/analysis/improve_report.py',
                           ROOT/'experiments/improve/README.md', ROOT/'experiments/improve/comparisons.json'})
    sources = [evidence(p) for p in source_paths if p.is_file()]
    coupling = []
    for p in source_paths:
        if p.suffix not in ('.py', '.yaml', '.json'):
            continue
        for n, line in enumerate(p.read_text(encoding='utf-8-sig').splitlines(), 1):
            if '1200' in line or 'MISSION_S' in line or 'DECISION_S =' in line or "continuation='" in line:
                coupling.append({'path': p.relative_to(ROOT).as_posix(), 'line': n, 'text': line.strip(),
                                 'interpretation': 'Existing frozen semantics; independent 300 s migration needs review'})
    training = []
    for p in sorted((ROOT/'experiments/improve/train_local').glob('*/state.json')):
        state = read_json(p)
        omitted = []
        def walk(v, key=''):
            if isinstance(v, str) and 'omitted' in v:
                omitted.append({'field': key, 'value': v})
            elif isinstance(v, dict):
                for k, val in v.items():
                    walk(val, key+'.'+k)
            elif isinstance(v, list):
                for k, val in enumerate(v):
                    walk(val, key+f'[{k}]')
        walk(state)
        training.append({'evidence': evidence(p), 'seed': state['seed'], 'iterations': state['iteration'],
                         'policy_version': state['policy_version'], 'settings': state['settings'],
                         'omitted_fields': omitted, 'reloadable_policy_status': 'BLOCKED' if omitted else 'UNVERIFIED',
                         'ensemble_members_are_not_independent_training_seeds': True})
    base_changed = git('diff', '--name-only', BASE, '--', '.', ':(exclude)experiments/conference_evidence_300s').splitlines()
    tree = ast.parse((ROOT/'src/certified_flight/aero.py').read_text(encoding='utf-8-sig'))
    generate = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'generate')
    equal_lift_calls = [n for n in ast.walk(generate) if isinstance(n, ast.Call) and
                        isinstance(n.func, ast.Attribute) and n.func.attr == 'equal_lift']
    all_by_source = bool(equal_lift_calls and not base_changed)
    return {'schema_version': SCHEMA, 'audit_scope': 'pinned historical maximum-range task; static only',
            'base_commit': BASE, 'current_commit': git('rev-parse', 'HEAD'),
            'worktree_status': git('status', '--short').splitlines(),
            'base_tracked_files_changed': base_changed,
            'base_integrity_status': 'VERIFIED' if not base_changed else 'BLOCKED',
            'instructions': {'tracked_AGENTS': git('ls-files', '*AGENTS.md').splitlines(),
                             'user_correction': 'project-latest replaces the attachment V4R base'},
            'source_files': sources, 'source_manifest_hash': digest(sources),
            'database': {'path': physical['snapshot'], 'manifest': evidence(db/'manifest.json'),
                         'manifest_count': manifest['geometry_count'], 'npz_count': len(ids),
                         'unique_ids': len(set(ids)), 'tensor_shape': shape,
                         'axis_order': manifest['tensor_axis_order'],
                         'identity_axis_status': 'VERIFIED' if axes_ok else 'BLOCKED',
                         'table_values_status': 'VERIFIED' if table_valid else 'BLOCKED',
                         'effective_candidate_mode': 'all_table_rows_by_equal_lift_call' if all_by_source else 'UNVERIFIED',
                         'effective_candidate_count': len(ids) if all_by_source else None,
                         'candidate_ids_hash': digest(ids), 'candidate_ids': ids,
                         'selection_code': {'path': 'src/certified_flight/aero.py', 'line': generate.lineno},
                         'asset_status': 'VERIFIED' if all(c['status'] == 'MATCHED' for c in checks) else 'BLOCKED',
                         'asset_checks': checks, 'actual_domain': domain,
                         'declared_domain': {'mach': mission['model']['support_mach'],
                                             'alpha_deg': mission['model']['support_alpha_deg']},
                         'domain_difference': domain != {'mach': mission['model']['support_mach'],
                                                        'alpha_deg': mission['model']['support_alpha_deg']},
                         'domain_note': 'Metadata discrepancy is not evidence of executed extrapolation',
                         'native_geometry_files_present': len(list((db/'geometries').glob('*/native_geometry.mat'))),
                         'all_3d_leading_edges_rechecked': False,
                         'leading_edge_status': 'UNVERIFIED: file identity checked, geometry invariance not evaluated'},
            'surrogate_assets': models, 'runtime': runtime,
            'mission': {'name': mission['name'], 'duration_s': mission['duration_s'],
                        'objective': mission['objective'], 'reward_interface': mission['reward_interface']},
            'transition': {'definition': physical['transition'], 'evidence_level': 'NUMERICAL_ASSUMPTION_NOT_MECHANISM_VALIDATION'},
            'algorithm': {'actions': '19 absolute CL targets; geometry selected by equal-lift minimum pressure CD',
                          'decision_s': 12, 'certified_execution_step_s': 3, 'label_terminal_s': 1200,
                          'default_continuation': 'open-loop nominal action replay; state and certification recomputed',
                          'default_inputs': ['h', 'V', 'gamma', 't'],
                          'parent_identity': 'serialized chain/settings in historical state; some weights omitted',
                          'V4R_modules': 'NOT_APPLICABLE: src/target_rl absent in this base'},
            'duration_couplings': coupling, 'training_archives': training,
            'independent_300s_task_status': 'NOT_READY',
            'scientific_runs_started': 0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=HERE/'reports')
    a = p.parse_args()
    report = audit()
    write_output(a.out, 'SOURCE_AND_ASSET_AUDIT.json', report)
    db = report['database']
    md = ['# 历史最大航程版本静态核查', '', f"基础提交：`{BASE}`。原有文件变化：{report['base_tracked_files_changed']}。",
          f"构型表 {db['npz_count']} 个、唯一 ID {db['unique_ids']} 个、张量 {db['tensor_shape']}。有效候选数 {db['effective_candidate_count']}。",
          f"轴与 ID：{db['identity_axis_status']}；快照文件哈希：{db['asset_status']}。",
          f"实际支持域：{db['actual_domain']}；配置声明：{db['declared_domain']}。",
          f"原始几何 MAT {db['native_geometry_files_present']} 份；本次核验身份，没有逐一检验共同前缘。",
          '', '## 代理绑定', '', '| 模型 | 四项哈希 |', '|---|---|']
    md += [f"| {m['metadata']['path']} | {m['status']} |" for m in report['surrogate_assets']]
    md += ['', '## 方法与归档', '',
           '1200 s 最大航程，12 s CL 决策、3 s 认证执行、8 s 数值变构。默认标签干预后重放名义 CL 调度；不是 V4R 冻结父策略闭环延续。',
           '常值 CL 不锁定外形。全部 298 构型进入等升力查询；实际轨迹只使用部分构型不等于候选库被缩小。',
           '两份训练 state.json 存在 omitted 占位，不能据此完整恢复网络和原始标签。',
           '原协议时长耦合保持原样；独立 300 s 任务 NOT_READY。本次没有生成新飞行或新训练结果。', '']
    write_output(a.out, 'SOURCE_AUDIT_ZH.md', '\n'.join(md))
    print('Static audit written:', a.out)


if __name__ == '__main__':
    main()
