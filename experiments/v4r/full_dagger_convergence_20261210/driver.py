"""One immutable V4R seed-generation stage per cloud allocation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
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
                                     source_identity)
from target_rl.v4r.paired_evidence import strict_json
from target_rl.v4r.policy_control import forward
from v4r_learned_drag import cases_for


def write_json(path, value):
    temp = path.with_name(path.name+'.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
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
    if (len(p['training_seed_ranges']) != 5 or p['train_scenarios_per_seed'] != 1600
            or p['minimum_generations'] != 8 or p['maximum_generations'] != 30):
        raise RuntimeError('frozen training protocol has unexpected dimensions')
    ranges = [tuple(pair) for pair in p['training_seed_ranges'].values()]
    ranges += [tuple(p['development_scenario_range']), tuple(p['test_scenario_range'])]
    if any(hi-lo+1 != expected for (lo, hi), expected in zip(ranges, [1600]*5+[400, 800])):
        raise RuntimeError('scenario cohort sizes differ from protocol')
    if len({n for lo, hi in ranges for n in range(lo, hi+1)}) != 9200:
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
    row = dict(schema='v4r-full-flight-dagger-identity/1', protocol_sha256=file_sha256(HERE/'protocol.json'),
                source_commit=source['commit'], source_tree=source['tree'],
                source_files_sha256=source['sha256'], teacher_file_sha256=file_sha256(teacher),
                resolved_config_sha256=content_hash(cfg),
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
        if any(identity.get(k) != value for k, value in actual.items()):
            raise RuntimeError('existing output belongs to a different experiment identity')
    else:
        identity = experiment_identity(p)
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
    if path.exists():
        return np.load(path, allow_pickle=False)
    index = read_json(round0/'index.json')
    first, later, ids = [], [], []
    for row in index['flights'][:128]:
        cid = row['case']
        with np.load(round0/f'{cid}.npz', allow_pickle=False) as z:
            obs = z['obs']
            if len(obs) < 2:
                continue
            first.append(obs[:1])
            later.append(obs[1:])
            ids.append(cid)
    if not first or not later:
        raise RuntimeError('no complete R0 states for policy probe')
    tmp = path.with_name(path.name+'.tmp.npz')
    np.savez_compressed(tmp, first=np.concatenate(first), later=np.concatenate(later),
                        case_ids=np.asarray(ids))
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
    for path in sorted(home.glob('generation_*.json')):
        rows.append(read_json(path))
    if [row['generation'] for row in rows] != list(range(1, len(rows)+1)):
        raise RuntimeError('generation records have a gap or duplicate')
    return rows


def run_generation(out, p, seed, generation):
    home = out/f'seed_{seed}'
    home.mkdir(exist_ok=True)
    lo, hi = p['training_seed_ranges'][str(seed)]
    round_dir = home/f'round_{generation:02d}'
    model_path = home/f'policy_v{generation+1:02d}.json'
    dev_dir = home/f'development_v{generation+1:02d}'
    previous_path = home/f'policy_v{generation:02d}.json'
    teacher = ROOT/p['teacher_model']
    script = ROOT/'scripts/v4r_learned_drag.py'
    time_path = home/f'round_{generation:02d}_timing.jsonl'
    def timed(phase, command):
        elapsed = run(command)
        with time_path.open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(dict(phase=phase, seconds=elapsed), allow_nan=False)+'\n')
    if not (round_dir/'index.json').exists():
        command = [sys.executable, '-B', script, 'collect', '--seeds', lo, hi,
                   '--model', teacher, '--certifier-q-margin', p['certifier_q_margin'],
                   '--out', round_dir, '--workers', p['workers'], '--resume',
                   '--batch-limit', p['batch_flights']]
        if generation:
            if not previous_path.is_file():
                raise RuntimeError('previous student policy is missing')
            command += ['--policy', previous_path, '--allow-repeat-scenarios']
        timed('collection', command)
    if not (round_dir/'index.json').exists():
        return
    from target_rl.v4r.paired_identity import verify_collection_index
    collection = read_json(round_dir/'index.json')
    verify_collection_index(collection, round_dir, 'collect')
    if len(collection['flights']) != 2*p['train_scenarios_per_seed']:
        raise RuntimeError('incomplete generation collection')
    if not model_path.exists():
        command = [sys.executable, '-B', script, 'train-policy', '--data']
        command += [home/f'round_{j:02d}' for j in range(generation+1)]
        command += ['--model', teacher, '--out', model_path,
                    '--certifier-q-margin', p['certifier_q_margin'],
                    '--fit-seed', seed, '--allow-repeat-scenarios']
        timed('fit', command)
    policy = read_json(model_path)
    if len(policy['fit_cases']) != 2*p['train_scenarios_per_seed']*(generation+1):
        # A short flight can carry no correction label; its count is retained in
        # the round index and training log, never silently interpreted as a full fit.
        if len(policy['fit_cases']) > 2*p['train_scenarios_per_seed']*(generation+1):
            raise RuntimeError('policy fit has more cases than collected')
    if not (dev_dir/'result.json').exists():
        timed('development', [
            sys.executable, '-B', script, 'evaluate', '--seeds',
            *p['development_scenario_range'], '--model', f'mbrl_policy={model_path}',
            '--methods', 'mbrl_policy', '--out', dev_dir, '--workers', p['workers'], '--resume',
            '--batch-limit', p['batch_flights']])
    if not (dev_dir/'result.json').exists():
        return
    timing = [read_json_line for read_json_line in
              (strict_json(line) for line in time_path.read_text(encoding='utf-8').splitlines())]
    times = {f'{phase}_seconds': sum(r['seconds'] for r in timing if r['phase'] == phase)
             for phase in ('collection', 'fit', 'development')}
    dev = read_json(dev_dir/'result.json')
    if (dev['summary']['scenarios'] != 400 or dev['summary']['cases'] != 800
            or set(dev['summary']['methods']) != {'mbrl_policy'}):
        raise RuntimeError('development result has wrong denominator or method')
    from target_rl.v4r.paired_evidence import require_valid
    validation = read_json(dev_dir/'validation.json')
    require_valid(validation)
    if dev['opened']['models']['mbrl_policy']['file_sha256'] != file_sha256(model_path):
        raise RuntimeError('development model bytes differ from fitted model')
    probe = probe_data(home/'round_00', home)
    previous = read_json(previous_path) if generation else None
    difference = 1. if previous is None else policy_difference(previous, policy, probe)
    probe.close()
    metric = dev['summary']['methods']['mbrl_policy']
    collection_failures = {}
    for flight in collection['flights']:
        category = str(flight['category'])
        collection_failures[category] = collection_failures.get(category, 0)+1
    row = dict(seed=seed, generation=generation+1, round=f'R{generation}',
               train_scenarios=p['train_scenarios_per_seed'],
               collected_flights=len(collection['flights']),
               collected_plans=sum(f['n_plans'] for f in collection['flights']),
               collection_failure_categories=collection_failures,
               fitted_flights=policy['n_flights'], fitted_plans=policy['n_plans'],
               skipped_short_flights=len(collection['flights'])-
                   (policy['n_flights']-(previous['n_flights'] if previous else 0)),
               training_error=policy_mse(policy, 'train_rmse'),
               internal_validation_error=policy_mse(policy, 'holdout_rmse'),
               development_cases=dev['summary']['cases'], development_hits=metric['hits'],
               development_hit_rate=metric['hit_rate'], development_mean_G=metric['mean_G'],
               development_failure_categories=metric['failure_categories'],
               normalized_policy_difference=difference,
               model_content_sha256=policy['sha256'], model_file_sha256=file_sha256(model_path),
               collection_index_sha256=file_sha256(round_dir/'index.json'),
               development_result_sha256=file_sha256(dev_dir/'result.json'), **times)
    path = home/f'generation_{generation+1:02d}.json'
    if path.exists():
        if read_json(path) != row:
            raise RuntimeError('existing generation record differs from verified artifacts')
    else:
        write_json(path, row)
    history = generation_rows(home)
    stop = assess(history, p['convergence'], p['minimum_generations'], p['maximum_generations'])
    write_json(home/'convergence.json', stop)
    if stop['status'] in ('EMPIRICALLY_STABLE', 'MAX_GENERATIONS_REACHED'):
        write_json(home/'completed.json', dict(seed=seed, generations=len(history), stop=stop['status']))
    print('GENERATION_COMPLETE', seed, generation+1, metric['hits'], '/800', stop['status'], flush=True)


def next_generation(out, p):
    for seed_text in p['training_seed_ranges']:
        seed = int(seed_text)
        home = out/f'seed_{seed}'
        if (home/'completed.json').exists():
            data = read_json(home/'completed.json')
            rows = generation_rows(home)
            if data['generations'] != len(rows):
                raise RuntimeError('seed completion record disagrees with generation count')
            continue
        count = len(generation_rows(home)) if home.exists() else 0
        if count >= p['maximum_generations']:
            raise RuntimeError('missing completion record at generation cap')
        return seed, count
    return None


def freeze_selection(out, p):
    candidates = []
    per_seed = {}
    for seed_text in p['training_seed_ranges']:
        home = out/f'seed_{seed_text}'
        completed = read_json(home/'completed.json')
        rows = generation_rows(home)
        if completed['generations'] != len(rows):
            raise RuntimeError('incomplete training seed at selection')
        best = min(rows, key=lambda r: (-r['development_hits'], -r['development_mean_G'],
                                        r['generation']))
        per_seed[seed_text] = dict(best_generation=best['generation'],
            best_development_hits=best['development_hits'], generations=len(rows),
            stop=completed['stop'], model_file_sha256=best['model_file_sha256'])
        candidates.append(best)
    winner = min(candidates, key=lambda r: (-r['development_hits'], -r['development_mean_G'],
                                            r['generation'], r['seed']))
    selected = dict(schema='v4r-full-dagger-selection/1',
        rule='max development hits, then mean G, then earlier generation, then lower seed',
        selected_seed=winner['seed'], selected_generation=winner['generation'],
        selected_development_hits=winner['development_hits'],
        selected_model_content_sha256=winner['model_content_sha256'],
        selected_model_file_sha256=winner['model_file_sha256'],
        per_seed=per_seed, identity_file_sha256=file_sha256(out/'identity.json'),
        test_opened=False)
    path = out/'model_selection.json'
    if path.exists():
        if read_json(path) != selected:
            raise RuntimeError('frozen model selection differs from development evidence')
    else:
        write_json(path, selected)
    return selected


def run_test(out, p, selection):
    target = out/'final_test'
    models = []
    for seed_text, row in selection['per_seed'].items():
        path = out/f'seed_{seed_text}'/f"policy_v{row['best_generation']:02d}.json"
        if file_sha256(path) != row['model_file_sha256']:
            raise RuntimeError('frozen per-seed model bytes changed')
        models += ['--model', f'mbrl_s{seed_text}={path}']
    methods = ['strong_pc_morph']+[f'mbrl_s{s}' for s in p['training_seed_ranges']]
    if not (target/'result.json').exists():
        run([sys.executable, '-B', ROOT/'scripts/v4r_learned_drag.py', 'evaluate',
             '--seeds', *p['test_scenario_range'], *models,
             '--methods', ','.join(methods), '--out', target,
             '--workers', p['workers'], '--evidence', '--resume',
             '--batch-limit', p['batch_flights']])
    if not (target/'result.json').exists():
        return None
    result = read_json(target/'result.json')
    if result['summary']['scenarios'] != 800 or result['summary']['cases'] != 1600:
        raise RuntimeError('final test has incomplete scenario/case denominator')
    if result['opened']['methods'] != methods:
        raise RuntimeError('final test method set differs from frozen selection')
    selected_name = f"mbrl_s{selection['selected_seed']}"
    if result['opened']['models'][selected_name]['file_sha256'] != selection['selected_model_file_sha256']:
        raise RuntimeError('selected final test model differs from development winner')
    report = dict(schema='v4r-full-dagger-test/1', selected_method=selected_name,
                  selection_sha256=file_sha256(out/'model_selection.json'),
                  test_cohort_sha256=read_json(out/'identity.json')['test_cohort_sha256'],
                  summary=result['summary'], test_used_for_model_selection=False)
    write_json(out/'final_test_report.json', report)
    return result


def publish_tables(out, p):
    histories = {str(s): generation_rows(out/f'seed_{s}') for s in p['training_seed_ranges']}
    all_rows = [r for rows in histories.values() for r in rows]
    fields = ['seed', 'generation', 'round', 'train_scenarios', 'collected_flights',
              'collected_plans', 'skipped_short_flights', 'fitted_flights', 'fitted_plans',
              'training_error', 'internal_validation_error', 'development_cases',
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
    write_json(out/'done.json', dict(status='COMPLETE', selected_seed=selection['selected_seed'],
                                    selected_generation=selection['selected_generation']))
    print('FULL_EXPERIMENT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
