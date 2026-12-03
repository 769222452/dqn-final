"""Bounded local validation, never training or a formal experimental run.

Four fresh processes compare frozen/current aero kernels in fixed/morph 1200 s
certified flights. All raw records are retained; only named timer fields are
excluded from the exact comparison. Run with PYTHONPATH=src and BLAS threads=1.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[1]
BASE = '2b8139d2b9cf0fa195fbb71805d4024ae887a8d9'
# Deliberately no wildcard suffix rules and no excluded evidence subtrees.
TIMERS = frozenset(('wall_s', 'recording_wall_s', 'wall_time',
    'reachability_wall_time', 'pre_wall_s', 'post_wall_s', 'generator_wall_s',
    'elapsed_s', 'solve_wall_s', 'wall_seconds', 'elapsed_wall_s',
    'lookahead_wall_s', 'post_correction_wall_s', 'ocp_wall_s',
    'measured_decision_wall_s', 'generator_wall_time', 'pre_wall_time',
    'post_wall_time', 'correction_wall_time', 'optimization_wall_s',
    'build_times_s', 'pre_surrogate_wall_time', 'final_surrogate_wall_time',
    'decision_wall_time'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, row):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(row, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def science(value):
    if isinstance(value, dict):
        return {k: science(v) for k, v in value.items() if k not in TIMERS}
    if isinstance(value, list):
        return [science(v) for v in value]
    return value


def encoded(value):
    return json.dumps(science(value), sort_keys=True, separators=(',', ':'), allow_nan=False)


def artifact_path(value, expected):
    """Retain the evidence-path field, after checking its exact raw-file target."""
    if isinstance(value, dict):
        result = {}
        for k, v in value.items():
            if k == 'evidence_path':
                if Path(v).resolve() != expected.resolve():
                    raise ValueError('Unexpected evidence artifact path: '+str(v))
                result[k] = '<verified-file-for-this-flight>'
            else:
                result[k] = artifact_path(v, expected)
        return result
    if isinstance(value, list):
        return [artifact_path(v, expected) for v in value]
    return value


def differences(a, b, path='', found=None):
    found = [] if found is None else found
    if len(found) >= 20:
        return found
    if type(a) is not type(b):
        found.append(dict(path=path, before=str(a)[:140], after=str(b)[:140]))
    elif isinstance(a, dict):
        if set(a) != set(b):
            found.append(dict(path=path, before=sorted(a), after=sorted(b)))
        else:
            for k in a:
                differences(a[k], b[k], path+'/'+k, found)
    elif isinstance(a, list):
        if len(a) != len(b):
            found.append(dict(path=path, before=len(a), after=len(b)))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                differences(x, y, path+'/'+str(i), found)
    elif json.dumps(a) != json.dumps(b):
        found.append(dict(path=path, before=a, after=b))
    return found


def worker(out, implementation, mode):
    from target_rl import config
    from certified_flight.aero import AeroDatabase
    from certified_flight import codegen
    if implementation == 'frozen':
        source = subprocess.check_output(['git', '-c', 'safe.directory='+ROOT.as_posix(),
            'show', BASE+':src/certified_flight/aero.py'], cwd=ROOT).decode('utf-8')
        module = types.ModuleType('frozen_aero_validation')
        exec(compile(source, 'frozen_aero_'+BASE, 'exec'), module.__dict__)
        # Only the two changed kernels are reverted, in this fresh test process.
        AeroDatabase.curves = module.AeroDatabase.curves
        AeroDatabase.generate = module.AeroDatabase.generate
    from target_rl.v4r.contracts import split_manifest, validate
    from target_rl.v4r.flights import full_policy_flight
    from target_rl.v4r.rollout import legacy_parent
    from target_rl.plan_evidence import json_value
    cfg = config.load()
    validate(cfg)
    case = split_manifest(cfg)['splits']['dev'][0]
    parent = legacy_parent(cfg, mode == 'morph', 'bounded-day-kernel-validation')
    start = time.perf_counter()
    row = full_policy_flight(case, parent, cfg, out/(implementation+'_'+mode+'.jsonl.gz'))
    wall = time.perf_counter()-start
    if row['result']['reason'] != 'END' or row['result']['t_end'] != 1200.:
        raise RuntimeError('Bounded full flight did not reach the required original terminal: '+str(row['result']))
    if codegen._FAILURES:
        raise RuntimeError('Compiled backend failure: '+str(codegen._FAILURES))
    write(out/(implementation+'_'+mode+'.json'), json_value(dict(
        payload=row, process_flight_wall_s=wall, case=case, compile_failures=codegen._FAILURES)))
    print(implementation, mode, '1200 s complete', round(wall, 3), 'wall s', flush=True)


def controlled_ocp(out):
    from target_rl import config
    from target_rl.chain import core
    from target_rl.v4r.contracts import split_manifest
    from target_rl.v4r.flights import new_flight
    from target_rl.v4r.actions import low_level_action, action_manifest
    from target_rl.plan_evidence import close_evidence, json_value
    from certified_flight.surrogate import OracleRequired
    cfg = config.load()
    case = split_manifest(cfg)['splits']['dev'][0]
    env = new_flight(case, True, out/'controlled_ocp.jsonl.gz')
    controller = core(False)['env'].controller
    original = controller.predict
    injected = [False]
    def reject_once(context, head):
        if not injected[0]:
            injected[0] = True
            raise OracleRequired('CONTROLLED_SURROGATE_REFUSAL', context, head)
        return original(context, head)
    controller.predict = reject_once
    try:
        env.step(low_level_action(env, action_manifest(cfg, True)[-1], cfg))
    finally:
        controller.predict = original
    stats = env._evidence_stats
    result = dict(t_end=env.t, done=env.done, injected=injected[0], stats=stats)
    close_evidence(env)
    write(out/'controlled_ocp.json', json_value(result))
    assert injected[0] and env.t == 12. and not env.done
    assert stats['oracle_attempts'] == stats['oracle_accepted'] == 1
    assert all(stats['oracle_solver_calls'][k] >= 1 for k in ('pre', 'post'))
    assert stats['channels']['TRUE_DUAL_OCP_ON_DEMAND'] == 1
    assert stats['nominal_audit_rejections'] == 0
    print('controlled dual OCP accepted, independent audit passed', flush=True)


def compare(out):
    reports = {}
    for mode in ('fixed', 'morph'):
        paths = [out/(impl+'_'+mode+'.jsonl.gz') for impl in ('frozen', 'current')]
        hashes = [hashlib.sha256(), hashlib.sha256()]
        mismatches = []
        lines = 0
        from itertools import zip_longest
        with gzip.open(paths[0], 'rt', encoding='utf-8') as a, gzip.open(paths[1], 'rt', encoding='utf-8') as b:
            for lines, (x, y) in enumerate(zip_longest(a, b), 1):
                if x is None or y is None:
                    mismatches.append(dict(line=lines, reason='Different record count'))
                    continue
                av, bv = artifact_path(json.loads(x), paths[0]), artifact_path(json.loads(y), paths[1])
                sx, sy = encoded(av), encoded(bv)
                hashes[0].update((sx+'\n').encode()); hashes[1].update((sy+'\n').encode())
                if sx != sy and len(mismatches) < 20:
                    mismatches.append(dict(line=lines, differences=differences(science(av), science(bv))))
        payload = [json.loads((out/(impl+'_'+mode+'.json')).read_text(encoding='utf-8'))
                   for impl in ('frozen', 'current')]
        delta = differences(science(artifact_path(payload[0]['payload'], paths[0])),
                            science(artifact_path(payload[1]['payload'], paths[1])))
        reports[mode] = dict(records=lines, science_sha256=[h.hexdigest() for h in hashes],
            science_equal=hashes[0].digest() == hashes[1].digest() and not delta and not mismatches,
            differences=mismatches, outcome_differences=delta,
            wall_s=[p['payload']['result']['wall_s'] for p in payload],
            endpoint=[p['payload']['result'] for p in payload],
            raw_sha256=[digest(p) for p in paths])
    result = dict(scope='Two development 1200 s pairs; fresh local single processes; not cloud throughput',
        frozen_source_commit=BASE, excluded_timer_keys=sorted(TIMERS), modes=reports,
        artifact_metadata='evidence_path retained and normalized only after exact path verification; raw file hashes retained',
        all_science_equal=all(r['science_equal'] for r in reports.values()))
    # Preserve earlier comparator attempts if the explicit timer inventory was
    # incomplete. Recompare existing raw flights; never rerun physics to hide it.
    result['comparator_script_sha256'] = digest(__file__)
    comparison_path = out/('comparison_'+digest(__file__)[:12]+'.json')
    write(comparison_path, result)
    print('Comparison evidence:', comparison_path, flush=True)
    print(json.dumps({mode: dict(equal=r['science_equal'], records=r['records'], wall_s=r['wall_s'],
                                differences=r['differences'][:2]) for mode, r in reports.items()}, indent=2))
    if not result['all_science_equal']:
        raise RuntimeError('Full-flight scientific difference: inspect retained evidence; no equivalence claim')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--worker', choices=['frozen', 'current', 'ocp'])
    parser.add_argument('--mode', choices=['fixed', 'morph'])
    parser.add_argument('--compare-only', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        if os.environ.get(name) != '1':
            raise RuntimeError(name+' must be 1 before Python imports')
    os.environ['TARGET_RL_CONFIG'] = str(ROOT/'configs/v4r_24h_full_physics.yaml')
    os.environ['CERTIFIED_FLIGHT_REQUIRE_COMPILED'] = '1'
    if args.worker == 'ocp':
        controlled_ocp(out)
    elif args.worker:
        worker(out, args.worker, args.mode)
    elif args.compare_only:
        compare(out)
    else:
        from certified_flight.integrity import verify
        verified = verify(ROOT)
        write(out/'validation_identity.json', dict(base_commit=BASE,
            aero_sha256=digest(ROOT/'src/certified_flight/aero.py'),
            config_sha256=digest(ROOT/'configs/v4r_24h_full_physics.yaml'),
            validation_script_sha256=digest(__file__), python=sys.version,
            verified_assets=verified, started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
        for mode in ('fixed', 'morph'):
            for impl in ('frozen', 'current'):
                subprocess.run([sys.executable, __file__, '--out', str(out), '--worker', impl,
                                '--mode', mode], check=True, cwd=ROOT)
        subprocess.run([sys.executable, __file__, '--out', str(out), '--worker', 'ocp'], check=True, cwd=ROOT)
        compare(out)


if __name__ == '__main__':
    main()
