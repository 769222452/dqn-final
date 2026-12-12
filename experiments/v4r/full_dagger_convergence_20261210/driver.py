"""One immutable V4R seed-generation stage per cloud allocation."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(HERE))
os.environ.setdefault('TARGET_RL_CONFIG', 'configs/v4r_decision_restart_s23.yaml')

from convergence import assess
from target_rl import config
from target_rl.plan_identity import (content_hash, dependency_manifest, file_manifest, file_sha256,
                                     source_identity, runtime_versions)
from target_rl.v4r.paired_evidence import strict_json
from target_rl.v4r.policy_control import forward, verify_policy
from target_rl.v4r.paired_identity import verify_collection_index
import stage_checks as checks
import v4r_learned_drag as paired
from v4r_learned_drag import cases_for


def write_json(path, value):
    temp = path.with_name(path.name+'.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def read_json(path):
    return strict_json(Path(path).read_text(encoding='utf-8'))


def run(args):
    started = time.monotonic()
    print('COMMAND', ' '.join(map(str, args)), flush=True)
    subprocess.run([str(x) for x in args], cwd=ROOT, check=True)
    return time.monotonic()-started


def protocol():
    p = read_json(HERE/'protocol.json')
    revision = read_json(HERE/'review_v2.json')
    if (revision['schema'] != 'v4r-full-flight-dagger/2' or revision['base_protocol'] != 'protocol.json'
            or revision['collection_schema'] != 'v4r-mbrl-plan-data/4'
            or revision['label_contract'] != 'v4r-teacher-label-status/2'
            or revision['convergence']['rule'] != 'development_guard_v2'):
        raise ValueError('incompatible evidence protocol')
    p['schema'] = revision['schema']
    p['collection_schema'] = revision['collection_schema']
    p['label_contract'] = revision['label_contract']
    p['convergence'].update(revision['convergence'])
    assess([], p['convergence'], p['minimum_generations'], p['maximum_generations'])
    if (len(p['training_seed_ranges']) != 5 or p['train_scenarios_per_seed'] != 400
            or p['minimum_generations'] != 8 or p['maximum_generations'] != 30):
        raise RuntimeError('frozen training protocol has unexpected dimensions')
    ranges = [tuple(pair) for pair in p['training_seed_ranges'].values()]
    ranges += [tuple(p['development_scenario_range']), tuple(p['test_scenario_range'])]
    if any(hi-lo+1 != expected for (lo, hi), expected in zip(ranges, [400]*5+[400, 800])):
        raise RuntimeError('scenario cohort sizes differ from protocol')
    if len({n for lo, hi in ranges for n in range(lo, hi+1)}) != 3200:
        raise RuntimeError('scenario cohorts overlap')
    return p


def experiment_identity(p, include_cohorts=True):
    cfg = config.load()
    if os.environ.get('TARGET_RL_CONFIG') != p['config']:
        raise RuntimeError('resolved configuration path differs from protocol')
    source = source_identity(ROOT)
    if not source['source_clean']:
        raise RuntimeError('source is dirty')
    teacher = ROOT/p['teacher_model']
    if not teacher.is_file():
        raise FileNotFoundError(teacher)
    row = dict(schema='v4r-full-flight-dagger-identity/2', protocol_sha256=content_hash(p),
                base_protocol_sha256=file_sha256(HERE/'protocol.json'),
                revision_sha256=file_sha256(HERE/'review_v2.json'),
                source_commit=source['commit'], source_tree=source['tree'],
                source_files_sha256=source['sha256'], teacher_file_sha256=file_sha256(teacher),
                resolved_config_sha256=content_hash(cfg), runtime=runtime_versions(),
                orchestration_files=file_manifest(ROOT, [HERE.relative_to(ROOT)]),
                physical_dependencies=dependency_manifest(cfg, ROOT, active_only=True))
    if include_cohorts:
        row.update(scenario_cohorts={str(k): content_hash(cases_for(*v))
                    for k, v in p['training_seed_ranges'].items()},
                   development_cohort_sha256=content_hash(cases_for(*p['development_scenario_range'])),
                   test_cohort_sha256=content_hash(cases_for(*p['test_scenario_range'])))
    return row


def open_run(out, p):
    if out.exists():
        identity = read_json(out/'identity.json')
        actual = experiment_identity(p, include_cohorts=False)
        if (identity.get('id') != content_hash({k:v for k,v in identity.items() if k != 'id'})
                or any(identity.get(k) != value for k, value in actual.items())):
            raise RuntimeError('existing output belongs to a different experiment identity')
    else:
        identity = experiment_identity(p)
        identity['id'] = content_hash(identity)
        out.mkdir(parents=True, exist_ok=False)
        write_json(out/'identity.json', identity)
    return identity


def policy_mse(policy, key):
    values = (policy['plan_diagnostics'][key] + policy['correction_diagnostics'][key])
    arr = np.asarray(values, float)
    if arr.shape != (12,) or not np.isfinite(arr).all():
        raise ValueError('invalid policy fit diagnostics')
    return float(np.mean(arr*arr))


def probe_data(round0, out):
    path = out/'fixed_training_probe.npz'
    index = read_json(round0/'index.json')
    verify_collection_index(index, round0, 'collect')
    first, later, ids = [], [], []
    for row in index['flights'][:128]:
        cid = row['case']
        sample = round0/f'{cid}.npz'
        if file_sha256(sample) != row['sha256']:
            raise ValueError(f'changed R0 sample: {cid}')
        with np.load(sample, allow_pickle=False) as z:
            obs = z['obs']
            if obs.ndim != 2 or len(obs) != row['n_plans'] or not np.isfinite(obs).all():
                raise ValueError('invalid R0 probe input')
            if len(obs) < 2:
                continue
            first.append(obs[:1])
            later.append(obs[1:])
            ids.append(cid)
    if not first or not later:
        raise RuntimeError('no complete R0 states for policy probe')
    expected = dict(first=np.concatenate(first), later=np.concatenate(later),
                    case_ids=np.asarray(ids), index_sha256=np.asarray(file_sha256(round0/'index.json')))
    if path.exists():
        with np.load(path, allow_pickle=False) as probe:
            if set(probe.files) != set(expected) or any(
                    probe[k].dtype != v.dtype or not np.array_equal(probe[k], v)
                    for k, v in expected.items()):
                raise ValueError('frozen probe differs from the verified R0 collection')
    else:
        tmp = path.with_name(path.name+'.tmp.npz')
        with tmp.open('xb') as f:
            np.savez_compressed(f, **expected)
        os.replace(tmp, path)
    return np.load(path, allow_pickle=False)


def head_output(policy, head, states):
    mean, std = np.asarray(policy['obs_mean'], float), np.asarray(policy['obs_std'], float)
    if not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError('invalid policy normalization')
    params = [np.asarray(p, float) for p in policy[head]]
    logits = forward(params, (states-mean)/std)[0]
    return 1./(1.+np.exp(-logits))


def policy_difference(previous, current, probe):
    values = []
    for head, group in [('plan_head', 'first'), ('correction_head', 'later')]:
        x = probe[group]
        values.append(float(np.mean(np.abs(head_output(previous, head, x)-
                                           head_output(current, head, x)))))
    return float(np.mean(values))


def generation_rows(home):
    rows = []
    for i, path in enumerate(sorted(home.glob('generation_*.json')), 1):
        row = read_json(path)
        if path.name != f'generation_{i:02d}.json' or row.get('generation') != i:
            raise ValueError('generation records have a gap or duplicate')
        rows.append(row)
    return rows


def _identity(out, p):
    ident = read_json(out/'identity.json')
    if (ident.get('schema') != 'v4r-full-flight-dagger-identity/2'
            or ident.get('protocol_sha256') != content_hash(p)
            or ident.get('id') != content_hash({k:v for k,v in ident.items() if k != 'id'})):
        raise ValueError('invalid run identity or incompatible evidence version')
    return ident


def _teacher(p, identity):
    path = ROOT/p['teacher_model']
    return checks.model_binding(path, paired._load_model(path, identity['teacher_file_sha256']))


def _bootstrap_args(p):
    return ['--bootstrap-seed', p['bootstrap_seed'], '--bootstrap-replicates', p['bootstrap_replicates']]


def _generation_metadata(home, p, seed, i, identity, teacher, previous, inputs, indices):
    folder = home/f'round_{i-1:02d}'
    idx, binding = checks.collection(folder, p, identity, seed, previous,
                                     home/f'policy_v{i-1:02d}.json', teacher)
    indices.append(idx)
    inputs.append(binding)
    return idx


def _generation_record(home, p, seed, i, identity, model, counts, previous, idx, probe):
    dev = home/f'development_v{i:02d}'
    model_path = home/f'policy_v{i:02d}.json'
    result = checks.evaluation(dev, p, identity, {'mbrl_policy': (model_path, model)})
    metric = result['summary']['methods']['mbrl_policy']
    diff = 1. if previous is None else policy_difference(previous, model, probe)
    timing_path = home/f'round_{i-1:02d}_timing.jsonl'
    return dict(seed=seed, generation=i, round=f'R{i-1}', experiment_id=identity['id'],
                train_scenarios=p['train_scenarios_per_seed'], **checks.counts(idx), **counts,
                training_error=policy_mse(model, 'train_rmse'),
                internal_validation_error=policy_mse(model, 'holdout_rmse'),
                development_cases=result['summary']['cases'], development_hits=metric['hits'],
                development_hit_rate=metric['hit_rate'], development_mean_G=metric['mean_G'],
                development_failure_categories=metric['failure_categories'],
                normalized_policy_difference=diff, model_content_sha256=model['sha256'],
                model_file_sha256=file_sha256(model_path),
                collection_index_sha256=file_sha256(home/f'round_{i-1:02d}'/'index.json'),
                probe_sha256=file_sha256(home/'fixed_training_probe.npz'),
                development_result_sha256=file_sha256(dev/'result.json'),
                development_rows_sha256=file_sha256(dev/'flights.jsonl'),
                **checks.timing(timing_path))


def _decision(rows, p):
    return assess(rows, p['convergence'], p['minimum_generations'], p['maximum_generations'])


def _terminal(stop):
    return stop['status'] in ('EMPIRICALLY_STABLE', 'MAX_GENERATIONS_REACHED')


def _completion(seed, rows, stop):
    return dict(seed=seed, generations=len(rows), stop=stop['status'],
                history_sha256=content_hash(rows), convergence_sha256=content_hash(stop))


def _validate_history(out, p, seed, *, deep):
    home = out/f'seed_{seed}'
    rows = generation_rows(home)
    if len(rows) > p['maximum_generations']:
        raise ValueError('too many generations')
    for i, row in enumerate(rows, 1):
        checks.check_row(row, p, seed, i)
        if i > 1 and _terminal(_decision(rows[:i-1], p)):
            raise ValueError('generation recorded after stopping condition')
    stop = _decision(rows, p)
    completed = home/'completed.json'
    if completed.exists():
        if not rows or not _terminal(stop):
            raise ValueError('completion without a valid stop condition')
        checks.same(read_json(completed), _completion(seed, rows, stop), 'seed completion')
        checks.same(read_json(home/'convergence.json'), stop, 'convergence history')
    # Rebuild the complete record before selecting any winner or adopting a
    # missing stop marker. No metric is sourced from the marker being checked.
    if rows and (deep or not completed.exists()):
        identity = _identity(out, p)
        teacher = _teacher(p, identity)
        inputs, indices, previous = [], [], None
        with probe_data(home/'round_00', home) as probe:
            for i, row in enumerate(rows, 1):
                idx = _generation_metadata(home, p, seed, i, identity, teacher, previous, inputs, indices)
                path = home/f'policy_v{i:02d}.json'
                model, counts = checks.check_model(path, seed, p, teacher, inputs, indices)
                actual = _generation_record(home, p, seed, i, identity, model, counts, previous, idx, probe)
                checks.same(row, actual, f'seed {seed}, generation {i}')
                previous = model
    return rows, stop


def _record_stop(home, seed, rows, stop):
    path = home/'convergence.json'
    if not path.exists() or read_json(path) != stop:
        write_json(path, stop)
    if _terminal(stop):
        marker = _completion(seed, rows, stop)
        if (home/'completed.json').exists():
            checks.same(read_json(home/'completed.json'), marker, 'seed completion')
        else:
            write_json(home/'completed.json', marker)


def run_generation(out, p, seed, generation):
    home = out/f'seed_{seed}'
    home.mkdir(exist_ok=True)
    history = generation_rows(home)
    if (generation != len(history) or (home/'completed.json').exists()
            or _terminal(_decision(history, p))):
        raise ValueError('unexpected generation or terminal seed')
    identity = _identity(out, p)
    teacher = _teacher(p, identity)
    script = ROOT/'scripts/v4r_learned_drag.py'
    round_dir = home/f'round_{generation:02d}'
    i = generation + 1
    model_path = home/f'policy_v{i:02d}.json'
    dev = home/f'development_v{i:02d}'
    time_path = home/f'round_{generation:02d}_timing.jsonl'

    def timed(phase, command):
        elapsed = run(command)
        with time_path.open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(dict(phase=phase, seconds=elapsed), allow_nan=False)+'\n')
            stream.flush()
            os.fsync(stream.fileno())

    if not (round_dir/'index.json').exists():
        if model_path.exists() or dev.exists():
            raise ValueError('missing collection for existing fit or evaluation')
        command = [sys.executable, '-B', script, 'collect', '--seeds', *p['training_seed_ranges'][str(seed)],
                   '--model', ROOT/p['teacher_model'], '--certifier-q-margin', p['certifier_q_margin'],
                   '--out', round_dir, '--workers', p['workers'], '--resume', '--label-diagnostics',
                   '--batch-limit', p['batch_flights']]
        if generation:
            command += ['--policy', home/f'policy_v{generation:02d}.json', '--allow-repeat-scenarios']
        timed('collection', command)
    if not (round_dir/'index.json').exists():
        return
    inputs, indices, previous = [], [], None
    for j in range(1, i+1):
        idx = _generation_metadata(home, p, seed, j, identity, teacher, previous, inputs, indices)
        if j < i:
            previous, _ = checks.check_model(home/f'policy_v{j:02d}.json', seed, p, teacher, inputs, indices)
    if not model_path.exists():
        if dev.exists():
            raise ValueError('missing model for existing evaluation')
        timed('fit', [sys.executable, '-B', script, 'train-policy', '--data',
                      *(home/f'round_{j:02d}' for j in range(i)), '--model', ROOT/p['teacher_model'],
                      '--out', model_path, '--certifier-q-margin', p['certifier_q_margin'],
                      '--fit-seed', seed, '--allow-repeat-scenarios', '--respect-label-status'])
    model, counts = checks.check_model(model_path, seed, p, teacher, inputs, indices)
    if not (dev/'result.json').exists():
        timed('development', [sys.executable, '-B', script, 'evaluate', '--seeds',
             *p['development_scenario_range'], '--model', f'mbrl_policy={model_path}',
             '--methods', 'mbrl_policy', '--out', dev, '--workers', p['workers'], '--resume',
             '--batch-limit', p['batch_flights'], *_bootstrap_args(p)])
    if not (dev/'result.json').exists():
        return
    with probe_data(home/'round_00', home) as probe:
        row = _generation_record(home, p, seed, i, identity, model, counts, previous, idx, probe)
    checks.check_row(row, p, seed, i)
    stop = _decision(history+[row], p)
    path = home/f'generation_{i:02d}.json'
    if path.exists():
        raise FileExistsError(path)
    write_json(path, row)
    _record_stop(home, seed, history+[row], stop)
    print('GENERATION_COMPLETE', seed, i, row['development_hits'], '/', row['development_cases'],
          stop['status'], flush=True)


def next_generation(out, p):
    # Once selection is saved the run may only verify or finish that selection.
    # A deleted training record must never silently reopen model fitting.
    if (out/'model_selection.json').exists():
        return None
    if any((out/name).exists() for name in ('final_test', 'final_test_report.json', 'done.json')):
        raise ValueError('missing model selection for existing final evidence')
    for seed_text in p['training_seed_ranges']:
        seed = int(seed_text)
        home = out/f'seed_{seed}'
        rows, stop = _validate_history(out, p, seed, deep=False)
        if not (home/'completed.json').exists() and rows:
            _record_stop(home, seed, rows, stop)
        if not _terminal(stop):
            return seed, len(rows)
    return None


def freeze_selection(out, p):
    candidates = []
    per_seed = {}
    for seed_text in p['training_seed_ranges']:
        home = out/f'seed_{seed_text}'
        rows, stop = _validate_history(out, p, int(seed_text), deep=True)
        if not _terminal(stop) or not (home/'completed.json').exists():
            raise ValueError('incomplete training seed at selection')
        completed = read_json(home/'completed.json')
        best = min(rows, key=lambda r: (-r['development_hits'], -r['development_mean_G'],
                                        r['generation']))
        per_seed[seed_text] = dict(best_generation=best['generation'],
            best_development_hits=best['development_hits'], generations=len(rows),
            stop=completed['stop'], model_file_sha256=best['model_file_sha256'])
        candidates.append(best)
    winner = min(candidates, key=lambda r: (-r['development_hits'], -r['development_mean_G'],
                                            r['generation'], r['seed']))
    selected = dict(schema='v4r-full-dagger-selection/2',
        rule='max development hits, then mean G, then earlier generation, then lower seed',
        selected_seed=winner['seed'], selected_generation=winner['generation'],
        selected_development_hits=winner['development_hits'],
        selected_model_content_sha256=winner['model_content_sha256'],
        selected_model_file_sha256=winner['model_file_sha256'],
        per_seed=per_seed, identity_file_sha256=file_sha256(out/'identity.json'),
        test_opened=False)
    path = out/'model_selection.json'
    if path.exists():
        if content_hash(read_json(path)) != content_hash(selected):
            raise RuntimeError('frozen model selection differs from development evidence')
    else:
        if (out/'final_test').exists() or (out/'final_test_report.json').exists():
            raise ValueError('cannot regenerate selection after final evaluation opened')
        write_json(path, selected)
    return selected


def run_test(out, p, selection, *, verify_only=False):
    target = out/'final_test'
    identity = _identity(out, p)
    checks.same(read_json(out/'model_selection.json'), selection, 'model selection')
    if (list(selection['per_seed']) != list(p['training_seed_ranges'])
            or selection['identity_file_sha256'] != file_sha256(out/'identity.json')):
        raise ValueError('unbound selection')
    models, bindings = [], {}
    for seed_text, row in selection['per_seed'].items():
        path = out/f'seed_{seed_text}'/f"policy_v{row['best_generation']:02d}.json"
        if file_sha256(path) != row['model_file_sha256']:
            raise RuntimeError('frozen per-seed model bytes changed')
        model = verify_policy(read_json(path), cfg=config.load())
        if model['seed'] != int(seed_text):
            raise ValueError('selected model seed changed')
        bindings[f'mbrl_s{seed_text}'] = (path, model)
        models += ['--model', f'mbrl_s{seed_text}={path}']
    methods = ['strong_pc_morph']+[f'mbrl_s{s}' for s in p['training_seed_ranges']]
    if not (target/'result.json').exists():
        if verify_only or (out/'final_test_report.json').exists() or (out/'done.json').exists():
            raise ValueError('missing cached final result')
        run([sys.executable, '-B', ROOT/'scripts/v4r_learned_drag.py', 'evaluate',
             '--seeds', *p['test_scenario_range'], *models,
             '--methods', ','.join(methods), '--out', target,
             '--workers', p['workers'], '--evidence', '--resume',
             '--batch-limit', p['batch_flights'], *_bootstrap_args(p)])
    if not (target/'result.json').exists():
        return None
    result = checks.evaluation(target, p, identity, bindings, final=True)
    if result['summary']['scenarios'] != 800 or result['summary']['cases'] != 1600:
        raise RuntimeError('final test has incomplete scenario/case denominator')
    if result['opened']['methods'] != methods:
        raise RuntimeError('final test method set differs from frozen selection')
    selected_name = f"mbrl_s{selection['selected_seed']}"
    if result['opened']['models'][selected_name]['file_sha256'] != selection['selected_model_file_sha256']:
        raise RuntimeError('selected final test model differs from development winner')
    report = dict(schema='v4r-full-dagger-test/2', selected_method=selected_name,
                  selection_sha256=file_sha256(out/'model_selection.json'),
                  test_cohort_sha256=read_json(out/'identity.json')['test_cohort_sha256'],
                  summary=result['summary'], test_used_for_model_selection=False)
    if (out/'final_test_report.json').exists():
        checks.same(read_json(out/'final_test_report.json'), report, 'final report')
    elif verify_only:
        raise ValueError('missing final report')
    else:
        write_json(out/'final_test_report.json', report)
    return result


def publish_tables(out, p):
    histories = {str(s): generation_rows(out/f'seed_{s}') for s in p['training_seed_ranges']}
    all_rows = [r for rows in histories.values() for r in rows]
    fields = ['seed', 'generation', 'round', 'train_scenarios', 'collected_flights',
              'collected_plans', 'skipped_short_flights', 'fitted_flights', 'fitted_plans',
              'holdout_flights', 'holdout_plans', 'total_flights', 'total_plans',
              'excluded_flights', 'excluded_plans', 'experiment_id', 'probe_sha256',
              'development_rows_sha256', 'training_error', 'internal_validation_error', 'development_cases',
              'development_hits', 'development_hit_rate', 'development_mean_G',
              'normalized_policy_difference', 'collection_seconds', 'fit_seconds',
              'development_seconds', 'model_content_sha256', 'model_file_sha256',
              'collection_index_sha256', 'development_result_sha256',
              'collection_failure_categories', 'development_failure_categories']
    with (out/'generation_history.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: (json.dumps(row[k], sort_keys=True) if isinstance(row[k], dict)
                                 else row[k]) for k in fields})
    report = {s: read_json(out/f'seed_{s}'/'convergence.json') for s in histories}
    write_json(out/'convergence_report.json', dict(per_seed=report,
               empirical_only=True, mathematical_convergence=False))
    return histories


def final_report(out, p, selection, test, histories):
    summary = test['summary']
    selected = f"mbrl_s{selection['selected_seed']}"
    base = summary['methods']['strong_pc_morph']
    student = summary['methods'][selected]
    pair = next(x for x in summary['paired'] if x['comparison'] ==
                f'{selected} minus strong_pc_morph')
    lines = ['# 乘波体完整认证链多代 DAgger 实验', '',
             '所有飞行保留 V4R 冻结的 2091 构型、P2、1200 s 任务、8 s 变构、真实 OCP 备用接管和约束审计。',
             '', '## 训练与收敛', '',
             '| 拟合种子 | 实际代数 | 历史最佳代 | 最佳开发命中 | 停止原因 |',
             '|---:|---:|---:|---:|---|']
    for seed, info in selection['per_seed'].items():
        lines.append(f"| {seed} | {info['generations']} | {info['best_generation']} | "
                     f"{info['best_development_hits']}/800 | {info['stop']} |")
    lines += ['', f"开发集选中种子 {selection['selected_seed']} 的第 "
              f"{selection['selected_generation']} 代；未使用测试集选模。",
              '经验稳定不等于数学收敛或全局最优。', '',
              '## 封存测试（每方法 800 个扰动场景、1600 个 F/M 案例）', '',
              '| 方法 | 命中 | 平均回报 | 物理越限 | 总失败 |',
              '|---|---:|---:|---:|---:|']
    for method, row in summary['methods'].items():
        lines.append(f"| {method} | {row['hits']}/1600 ({row['hit_rate']:.3%}) | "
                     f"{row['mean_G']:.4f} | {row['physical_violations']} | "
                     f"{row['total_failures']} |")
    lines += ['', f"选中学生相对强 PC 的配对命中率差值：{pair['mean_hit_difference']:.3%}；"
              f"按完整扰动场景重采样的 95% 区间 "
              f"[{pair['hit_95pct'][0]:.3%}, {pair['hit_95pct'][1]:.3%}]。",
              f"两种方法的失败类别及完整分母见 `final_test/result.json` 和 `final_test/flights.jsonl`。",
              '', '## 证据', '',
              '- `generation_history.csv` 保存各代训练、内部验证、开发集表现、策略差异、时间与哈希。',
              '- `seed_*/round_*/` 保留每架次教师标签、学生访问状态与失败记录；'
              '`seed_*/development_v*/` 保留逐代开发集逐案例评价。',
              '- `final_test/evidence/` 保存正式测试压缩飞行证据。',
              '- `dataset_coverage.pdf` 描述冻结 F/M 目标分布；这不是对完整物理可达域的证明。', '']
    (out/'experiment_report_ZH.md').write_text('\n'.join(lines), encoding='utf-8')


def _done(out, selection):
    paths = ['model_selection.json', 'final_test_report.json', 'final_test/result.json',
             'generation_history.csv', 'convergence_report.json', 'experiment_report_ZH.md']
    figures = ('development_by_seed', 'development_mean_sd', 'loss_curves', 'policy_difference',
               'historical_best', 'dataset_coverage', 'final_baseline_comparison', 'learning_curves')
    paths += [f'{name}.{ext}' for name in figures for ext in ('pdf', 'svg', 'png')]
    return dict(status='COMPLETE', selected_seed=selection['selected_seed'],
                selected_generation=selection['selected_generation'],
                files={path:file_sha256(out/path) for path in paths})


def _verify_done(out, p):
    marker = read_json(out/'done.json')
    selection = read_json(out/'model_selection.json')
    checks.same(marker, _done(out, selection), 'completion marker')
    checks.same(freeze_selection(out, p), selection, 'completed selection')
    if run_test(out, p, selection, verify_only=True) is None:
        raise ValueError('no final result for completed run')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--step', action='store_true', help='run one seed-generation or final test stage')
    args = parser.parse_args()
    if not args.step:
        parser.error('only staged execution is supported for the full certified chain')
    p = protocol()
    out = args.out.resolve()
    open_run(out, p)
    if (out/'done.json').exists():
        # A marker by itself can never trigger another evaluation or a success.
        _verify_done(out, p)
        print('FULL_EXPERIMENT_ALREADY_COMPLETE', flush=True)
        return
    next_item = next_generation(out, p)
    if next_item is not None:
        run_generation(out, p, *next_item)
        return
    selection = freeze_selection(out, p)
    test = run_test(out, p, selection)
    if test is None:
        return
    histories = publish_tables(out, p)
    from plots import create_figures
    create_figures(out, p, histories, selection, test)
    final_report(out, p, selection, test, histories)
    write_json(out/'done.json', _done(out, selection))
    print('FULL_EXPERIMENT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
