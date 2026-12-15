"""Learned-drag strong PC: telemetry collection, model fit, paired certified evaluation.

  telemetry --seeds LO HI --out DIR [--workers N] [--model MODEL.json --certifier-q-margin M]
  fit       --telemetry DIR [DIR ...] --out MODEL.json [--kind poly|nn] [--members K] [--workers N]
  collect   --seeds LO HI --model MODEL.json --out DIR [--policy POLICY.json] [--workers N]
            [--certifier-q-margin M]
  train-policy --data DIR [DIR ...] --model MODEL.json --out POLICY.json [--hidden H]
            [--certifier-q-margin M]
  evaluate  --seeds LO HI --model [NAME=]MODEL.json [--model ...] --out DIR [--workers N] [--evidence]
            [--methods a,b] [--certifier-q-margin M]

Collect labels every visited 48 s cycle state with the plan the learned-drag planner
optimizes there; without --policy the planner flies (round-0 distillation data), with
--policy the policy flies and the planner relabels (DAgger). train-policy distills the
labeled plans into the flight policy network by supervised imitation. A policy json
passed to evaluate flies target_rl.v4r.policy_control.

Telemetry without a model records the unchanged strong PC; with a model it records the
learned-drag PC itself (on-policy data for the next fit). In evaluate, every model becomes
one method (default name learned_drag_pc_morph), compared with strong_pc_morph.
Seeds name disturbance scenarios; each scenario carries its F and M target (the frozen
V4R target sampler). Output directories are created exclusively and never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from functools import lru_cache
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('TARGET_RL_CONFIG', 'configs/v4r_decision_restart_s23.yaml')
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
sys.path.insert(0, str(ROOT/'src'))
os.chdir(ROOT)

from target_rl.v4r.paired_evidence import (audit_rows, require_valid, strict_json, stratum_summary,
                                          terminal_errors, paired_completed_errors,
                                          timing_and_events, validate_manifest)
from target_rl.v4r.paired_identity import (check_label_identity, check_policy_contract, controller_contracts,
                                          collection_manifest, evaluation_manifest, verify_collection_index)

BASELINE = 'strong_pc_morph'
DEFAULT_MODEL_METHOD = 'learned_drag_pc_morph'


def cases_for(lo, hi, allow_configured=False):
    from target_rl import config
    from target_rl.v4r.contracts import split_cases
    cfg = config.load()
    used = {name: tuple(v) for name, v in cfg['v4r']['splits'].items()}
    for name, (a, b) in used.items():
        if not (hi < a or lo > b) and not allow_configured:
            raise SystemExit(f'Seeds {lo}..{hi} overlap the configured {name} split {a}..{b}')
    cfg = dict(cfg, v4r=dict(cfg['v4r'], splits=dict(cfg['v4r']['splits'], test=[lo, hi])))
    out = []
    for c in split_cases(cfg, 'test'):
        c = dict(c, case_id=c['case_id'].replace('test_', 'ld_', 1))
        out.append(c)
    return out


def _write(path, text):
    # LF on every platform, so hashes of committed artifacts match their git checkout.
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)


def _sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _source():
    import subprocess
    git = ['git', '-c', f'safe.directory={ROOT.as_posix()}']
    commit = subprocess.check_output([*git, 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output([*git, 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT,
                                    text=True).strip()
    return dict(commit=commit, tracked_changes=bool(dirty))


@lru_cache(maxsize=4)
def _decode_model(raw):
    from target_rl.v4r.drag_residual import verify_model
    return verify_model(strict_json(raw.decode('utf-8')))


def _load_model(path, expected_sha256=None):
    raw = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"model file changed since collection opened: {path}")
    model = _decode_model(raw)
    if model['schema'].startswith('v4r-mbrl-policy/'):
        from target_rl import config
        check_policy_contract(model, config.load())
    return model


def _open_collection(out, stage, cases, metadata, paths, workers, resume=False):
    from target_rl import config
    from target_rl.plan_identity import content_hash
    files = {}
    for name, path in paths.items():
        digest = _sha(path)
        loaded = _load_model(path, digest)
        files[name] = dict(sha256=loaded['sha256'], file_sha256=digest, schema=loaded['schema'])
    manifest = collection_manifest(ROOT, config.load(), cases, stage, metadata, files, workers)
    if out.exists():
        if not resume or strict_json((out/'collection_manifest.json').read_text(encoding='utf-8')) != manifest:
            raise ValueError('existing collection has a different identity or resume was not requested')
    else:
        out.mkdir(parents=True, exist_ok=False)
        _write(out/'collection_manifest.json', json.dumps(manifest, indent=1, allow_nan=False))
    source = dict(commit=manifest['source']['commit'], source_clean=manifest['source']['source_clean'])
    return dict(**metadata, source=source, manifest_sha256=content_hash(manifest)), files


def _fit_seeds(model):
    seeds = {int(c.rsplit('_', 2)[1]) for c in model['fit_cases']}
    if 'drag_model' in model:
        seeds |= _fit_seeds(model['drag_model'])
    return seeds


def _repeat_cohort(model):
    """The frozen collection may include scenarios with no trainable rows."""
    identity = model.get('fit_identity') or {}
    if not identity.get('repeated_scenarios'):
        return None
    from target_rl.plan_identity import content_hash
    history = identity.get('plan_data')
    if not history or identity.get('id') != content_hash(history):
        raise ValueError('unbound training cohort')
    lo, hi = history[0]['seeds']
    if (type(lo) is not int or type(hi) is not int or lo > hi or
            any(row['seeds'] != [lo, hi] for row in history)):
        raise ValueError('mismatched repeated training cohorts')
    cohort = range(lo, hi + 1)
    if any(int(case.rsplit('_', 2)[1]) not in cohort for case in model['fit_cases']):
        raise ValueError('fitted case outside collection cohort')
    return cohort


def _refuse_fit_overlap(cases, models):
    seeds = {int(c['scenario']['seed']) for c in cases}
    for name, model in models.items():
        cohort = _repeat_cohort(model)
        if seeds & _fit_seeds(model) or (cohort is not None and any(s in cohort for s in seeds)):
            raise SystemExit(f'Scenarios overlap the model-fit scenarios of {name}')


def _check_collect_overlap(cases, actors, allow_repeat_scenarios):
    _refuse_fit_overlap(cases, {'drag_model': actors['drag_model']})
    if 'policy' not in actors:
        if allow_repeat_scenarios:
            raise ValueError('repeat-scenario collection requires a student policy actor')
        return
    if not allow_repeat_scenarios:
        _refuse_fit_overlap(cases, {'policy': actors['policy']})
        return
    actual = {int(c['scenario']['seed']) for c in cases}
    cohort = _repeat_cohort(actors['policy'])
    if cohort is not None:
        if len(actual) != len(cohort) or any(s not in cohort for s in actual):
            raise ValueError('DAgger repeat collection must use exactly the policy training cohort')
        return
    fitted = {int(name.rsplit('_', 2)[1]) for name in actors['policy']['fit_cases']}
    if actual != fitted:
        raise ValueError('DAgger repeat collection must use exactly the policy training cohort')


# ------------------------------------------------------------------------------------------- telemetry
def _telemetry_job(args):
    case, out, model_path, q_margin, digest = args
    from target_rl import config
    from target_rl.v4r.drag_residual import telemetry_flight
    t0 = time.perf_counter()
    model = _load_model(model_path, digest) if model_path else None
    result, rows = telemetry_flight(case, config.load(), model, q_margin)
    path = Path(out)/f"{case['case_id']}.npy"
    np.save(path, rows)
    return dict(case=case['case_id'], stratum=case['case_id'][-1], hit=bool(result['hit']), G=result['G'],
                dD=result['dD_km'], dV=result['dV_mps'], category=result['failure_category'],
                n_rows=int(len(rows)), sha256=_sha(path), wall=time.perf_counter()-t0)


def telemetry(a):
    cases = cases_for(a.seeds[0], a.seeds[1])
    controller = dict(kind='strong_pc')
    if a.model:
        model = _load_model(a.model)
        _refuse_fit_overlap(cases, {'controller': model})
        controller = dict(kind='learned_drag_pc', model_sha256=model['sha256'], model_file_sha256=_sha(a.model),
                          certifier_q_margin=a.certifier_q_margin)
    out = Path(a.out)
    model_path = str(Path(a.model).resolve()) if a.model else None
    from target_rl.v4r.drag_residual import TELEMETRY_SCHEMA, TELEMETRY_COLUMNS
    metadata = dict(columns=list(TELEMETRY_COLUMNS), seeds=list(a.seeds), controller=controller)
    opening, files = _open_collection(out, 'telemetry', cases, metadata,
                                      {'controller': model_path} if model_path else {}, a.workers)
    digest = files['controller']['file_sha256'] if model_path else None
    if model_path and (controller['model_sha256'], controller['model_file_sha256']) != (
            files['controller']['sha256'], digest):
        raise ValueError("controller changed during collection setup")
    rows = _pool(_telemetry_job, [(c, str(out), model_path, a.certifier_q_margin, digest) for c in cases], a.workers)
    index = dict(schema=TELEMETRY_SCHEMA, **opening, created=datetime.now(timezone.utc).isoformat(),
                 flights=sorted(rows, key=lambda r: r['case']))
    verify_collection_index(index, out, 'telemetry')
    _write(out/'index.json', json.dumps(index, indent=1))
    print('TELEMETRY_COMPLETE', sum(r['hit'] for r in rows), '/', len(rows), flush=True)


# ------------------------------------------------------------------------------------------- fit
def fit(a):
    from target_rl.plan_identity import content_hash
    from target_rl.v4r.drag_residual import fit_model, measurements
    out = Path(a.out)
    if out.exists():
        raise SystemExit('Model output exists; never overwritten')
    flights, identity = [], []
    for d in a.telemetry:
        d = Path(d)
        index = strict_json((d/'index.json').read_text(encoding='utf-8'))
        binding = verify_collection_index(index, d, 'telemetry')
        for f in index['flights']:
            path = d/f"{f['case']}.npy"
            if _sha(path) != f['sha256']:
                raise SystemExit('Telemetry file changed: '+str(path))
            flights.append((f['case'], measurements(np.load(path))))
        identity.append(dict(seeds=index['seeds'], source=index['source'], index_sha256=_sha(d/'index.json'), binding=binding,
                             controller=index.get('controller', dict(kind='strong_pc'))))
    fit_identity = dict(telemetry=identity, id=content_hash(identity))
    t0 = time.perf_counter()
    if a.kind == 'poly':
        model = fit_model(flights, fit_identity=fit_identity)
        hidden = ('beta',)
    else:
        from multiprocessing import get_context
        from target_rl.v4r.drag_nn import fit_nn_model
        with get_context('spawn').Pool(min(a.workers, a.members)) as pool:
            model = fit_nn_model(flights, n_members=a.members, fit_identity=fit_identity, pool=pool)
        hidden = ('table', 'spread', 'weights', 'member_diagnostics')
    _write(out, json.dumps(model, indent=1))
    print(json.dumps({k: model[k] for k in ('schema', 'n_flights', 'n_measurements', 'sha256')}),
          'fit_wall_s', round(time.perf_counter()-t0, 1))
    for key in ('h', 'g'):
        print(key, {k: v for k, v in model[key].items() if k not in hidden}, flush=True)


# Completed payloads are immutable. A small receipt precedes publication so
# a dead coordinator can adopt a completed worker result without a rerun.
def _receipt(folder, cid):
    return folder/'receipts'/f'{cid}.json'


def _commit_sample(path, temp, row, binding):
    if binding is not None:
        receipt = _receipt(path.parent, row['case'])
        receipt.parent.mkdir(exist_ok=True)
        body = dict(manifest_sha256=binding, row=row)
        with receipt.open('x', encoding='utf-8') as f:
            from target_rl.plan_identity import content_hash
            json.dump(dict(body, sha256=content_hash(body)), f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
    if path.exists():
        raise FileExistsError(path)
    os.replace(temp, path)


def verify_sample_files(folder, index):
    expected = {r['case']+'.npz' for r in index['flights']}
    if {p.name for p in folder.glob('*.npz')} != expected or any(folder.glob('*.npz.part')):
        raise ValueError('missing, unregistered or incomplete sample file')
    for r in index['flights']:
        path = folder/(r['case']+'.npz')
        if path.is_symlink() or _sha(path) != r['sha256']:
            raise ValueError(f'changed collection file: {path}')


def _recover_samples(folder, binding, expected, prior):
    from target_rl.plan_identity import content_hash
    rows = {r['case']: r for r in prior}
    recovered = []
    for receipt in sorted((folder/'receipts').glob('*.json')):
        body = strict_json(receipt.read_text(encoding='utf-8'))
        if (body.pop('sha256') != content_hash(body) or body['manifest_sha256'] != binding
                or body['row']['case'] != receipt.stem or receipt.stem not in expected):
            raise ValueError(f'invalid collection receipt: {receipt}')
        row = body['row']
        cid = row['case']
        if cid in rows:
            if content_hash(row) != content_hash(rows[cid]):
                raise ValueError('collection receipt differs from recorded progress')
            continue
        dest = folder/(cid+'.npz')
        temp = dest.with_suffix('.npz.part')
        if dest.exists() == temp.exists():
            raise ValueError(f'missing or conflicting collection payload: {cid}')
        file = dest if dest.exists() else temp
        if file.is_symlink() or _sha(file) != row['sha256']:
            raise ValueError(f'collection receipt hash mismatch: {cid}')
        if file == temp:
            os.replace(temp, dest)
        rows[cid] = row
        recovered.append(row)
    verify_sample_files(folder, dict(flights=list(rows.values())))
    if recovered:
        with (folder/'progress.jsonl').open('a', encoding='utf-8', newline='\n') as stream:
            for row in recovered:
                stream.write(json.dumps(row, allow_nan=False)+'\n')
            stream.flush()
            os.fsync(stream.fileno())
    return list(rows.values())


# ------------------------------------------------------------------------------------------- policy
def _collect_job(args):
    case, out, model_path, q_margin, policy_path, files = args[:6]
    label_options = args[6] if len(args) > 6 else {}
    from target_rl import config
    from target_rl.v4r.policy_control import collect_flight
    t0 = time.perf_counter()
    policy = _load_model(policy_path, files['policy']['file_sha256']) if policy_path else None
    row = collect_flight(case, config.load(), _load_model(model_path, files['drag_model']['file_sha256']),
                         q_margin, policy, **label_options) if label_options else \
        collect_flight(case, config.load(), _load_model(model_path, files['drag_model']['file_sha256']),
                       q_margin, policy)
    path = Path(out)/f"{case['case_id']}.npz"
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix('.npz.part')
    keys = ['obs', 'plans']
    if label_options:
        keys.extend(['label_status', 'label_trace_json', 'training_targets'])
    with temp.open('xb') as stream:
        np.savez(stream, **{key: row[key] for key in keys})
        stream.flush()
        os.fsync(stream.fileno())
    r = row['result']
    result = dict(case=case['case_id'], stratum=case['case_id'][-1], actor=row['actor'], hit=bool(r['hit']),
                  G=r['G'], dD=r['dD_km'], dV=r['dV_mps'], category=r['failure_category'],
                  n_plans=int(len(row['plans'])), max_plan_gap=row['max_plan_gap'], sha256=_sha(temp),
                  wall=time.perf_counter()-t0)
    if r.get('not_certified') is not None:
        result['not_certified'] = r['not_certified']
    if label_options:
        result['label_status_counts'] = dict(sorted(Counter(row['label_status'].tolist()).items()))
    _commit_sample(path, temp, result, args[7] if len(args) > 7 else None)
    return result


def _stage_cases(a, stage):
    """The original sampler is still the default for every historical command."""
    from target_rl import config
    from target_rl.v4r.paired_design import design
    if getattr(a, 'paired_cells', False):
        if getattr(a, 'development_reuse', False):
            raise ValueError('paired cells require fresh development scenarios')
        if stage == 'collect' and not getattr(a, 'label_diagnostics', False):
            raise ValueError('paired cells require --label-diagnostics')
        return design(config.load(), a.seeds, stage)
    if stage == 'collect':
        return cases_for(*a.seeds), None
    return cases_for(*a.seeds, a.development_reuse), None


def collect(a):
    if a.batch_limit < 0:
        raise ValueError('batch limit must be nonnegative')
    cases, sample_design = _stage_cases(a, 'collect')
    model = _load_model(a.model)
    actors = {'drag_model': model}
    if a.policy:
        actors['policy'] = _load_model(a.policy)
        actor = actors['policy']
        check_label_identity(dict(drag_model_sha256=actor['drag_model']['sha256'],
                                  certifier_q_margin=actor['certifier_q_margin']), model, a.certifier_q_margin)
    if a.policy:
        from target_rl.v4r.paired_design import verify_repeat
        verify_repeat(actors['policy'], sample_design)
    _check_collect_overlap(cases, actors, a.allow_repeat_scenarios)
    out = Path(a.out)
    model_path = str(Path(a.model).resolve())
    policy_path = str(Path(a.policy).resolve()) if a.policy else None
    metadata = dict(seeds=list(a.seeds),
                    planner=dict(drag_model_sha256=model['sha256'], certifier_q_margin=a.certifier_q_margin),
                    actor=dict(kind='policy', policy_sha256=actors['policy']['sha256']) if a.policy else dict(kind='planner'))
    if sample_design is not None:
        metadata['target_design'] = sample_design
    if a.allow_repeat_scenarios:
        metadata['repeat_training_scenarios'] = True
    label_options = dict(label_diagnostics=True, recovery_teacher=bool(getattr(a, 'recovery_teacher', False))) \
        if getattr(a, 'label_diagnostics', False) or getattr(a, 'recovery_teacher', False) else {}
    if label_options:
        metadata['label_contract'] = dict(schema='v4r-teacher-label-status/2', diagnostics=True,
                                          recovery_teacher=label_options['recovery_teacher'],
                                          clipped_target_validation='same_state_nominal_complete_feasible_nonworsening')
    paths = {'drag_model': model_path}
    if policy_path:
        paths['policy'] = policy_path
    opening, files = _open_collection(out, 'collect', cases, metadata, paths, a.workers,
                                      resume=a.resume)
    if any(files[name]['sha256'] != actor['sha256'] for name, actor in actors.items()):
        raise ValueError("model changed during collection setup")
    if a.resume and (out/'index.json').exists():
        index = strict_json((out/'index.json').read_text(encoding='utf-8'))
        verify_collection_index(index, out, 'collect')
        verify_sample_files(out, index)
        print('COLLECT_ALREADY_COMPLETE', len(index['flights']), flush=True)
        return
    prior = []
    progress = out/'progress.jsonl'
    if a.resume and progress.exists():
        prior = [strict_json(line) for line in progress.read_text(encoding='utf-8').splitlines()]
        expected = {c['case_id'] for c in cases}
        seen = set()
        for row in prior:
            cid = row['case']
            if cid in seen or cid not in expected or _sha(out/f'{cid}.npz') != row['sha256']:
                raise ValueError('invalid or changed collection progress')
            seen.add(cid)
    else:
        seen = set()
    prior = _recover_samples(out, opening['manifest_sha256'], {c['case_id'] for c in cases}, prior)
    seen = {r['case'] for r in prior}
    jobs = [(c, str(out), model_path, a.certifier_q_margin, policy_path, files,
             label_options, opening['manifest_sha256'])
            for c in cases if c['case_id'] not in seen]
    if a.batch_limit:
        jobs = jobs[:a.batch_limit]
    with progress.open('a', encoding='utf-8', newline='\n') as stream:
        rows = prior + _pool(_collect_job, jobs, a.workers, stream)
    if len(rows) < len(cases):
        print('COLLECT_PARTIAL', len(rows), '/', len(cases), flush=True)
        return
    index = dict(schema='v4r-mbrl-plan-data/4' if label_options else 'v4r-mbrl-plan-data/2',
                 **opening, created=datetime.now(timezone.utc).isoformat(),
                 flights=sorted(rows, key=lambda r: r['case']))
    verify_collection_index(index, out, 'collect')
    verify_sample_files(out, index)
    temp_index = out/'index.json.tmp'
    _write(temp_index, json.dumps(index, indent=1))
    os.replace(temp_index, out/'index.json')
    print('COLLECT_COMPLETE', sum(r['hit'] for r in rows), '/', len(rows), flush=True)


def train_policy(a):
    from target_rl.plan_identity import content_hash
    from target_rl.v4r.policy_control import fit_policy
    out = Path(a.out)
    if out.exists():
        raise SystemExit('Policy output exists; never overwritten')
    model = _load_model(a.model)
    samples, identity, dropped, groups = [], [], 0, []
    respect_status = bool(getattr(a, 'respect_label_status', False))
    statuses = [] if respect_status else None
    targets = [] if respect_status else None
    index_digests = set()
    sample_design = None
    for round_index, d in enumerate(a.data):
        d = Path(d)
        digest = _sha(d/'index.json')
        if digest in index_digests:
            raise ValueError('duplicate training collection')
        index_digests.add(digest)
        index = strict_json((d/'index.json').read_text(encoding='utf-8'))
        binding = verify_collection_index(index, d, 'collect')
        if round_index == 0:
            sample_design = index.get('target_design')
        if sample_design != index.get('target_design'):
            raise ValueError('cannot mix target designs or paired cohorts')
        if sample_design is not None:
            from target_rl import config
            from target_rl.v4r.paired_design import design
            _, expected = design(config.load(), index['seeds'], 'collect')
            opening = strict_json((d/'collection_manifest.json').read_text(encoding='utf-8'))
            if (sample_design != expected or content_hash(opening['cases']) != expected['cases_sha256']
                    or not respect_status or not a.allow_repeat_scenarios or a.fit_seed != expected['fit_seed']):
                raise ValueError('paired fit requires the bound cases, scenario groups, seed and status labels')
        schema = index['schema']
        if schema == 'v4r-mbrl-plan-data/3' or \
                respect_status != (schema == 'v4r-mbrl-plan-data/4'):
            raise ValueError('Validated label fit mode requires only /4 collections; /3 is audit-only')
        check_label_identity(index['planner'], model, a.certifier_q_margin)
        for f in index['flights']:
            path = d/f"{f['case']}.npz"
            if _sha(path) != f['sha256']:
                raise SystemExit('Plan data file changed: '+str(path))
            z = np.load(path)
            if respect_status:
                from target_rl.v4r.policy_control import LABEL_STATUSES, validate_label_record
                if set(z.files) != {'obs', 'plans', 'label_status', 'label_trace_json',
                                    'training_targets'}:
                    raise ValueError('Diagnostic collection is missing required label arrays')
                st = z['label_status']
                trace = z['label_trace_json']
                target = z['training_targets']
                if (len(st) != len(z['obs']) or len(trace) != len(st) or
                        st.dtype.kind not in 'US' or trace.dtype.kind not in 'US' or
                        not set(st.tolist()) <= LABEL_STATUSES or
                        target.shape != z['plans'].shape or not np.isfinite(target).all() or
                        dict(sorted(Counter(st.tolist()).items())) != f['label_status_counts']):
                    raise ValueError('Diagnostic labels do not match collection index')
                for j, (detail_text, status, actual_target) in enumerate(zip(trace, st, target)):
                    detail = strict_json(str(detail_text))
                    validate_label_record(z['obs'][j], z['plans'][j], actual_target,
                                          str(status), detail, initial=j == 0)
            # A flight that ends inside its first cycle (an early total failure of a bad
            # policy) carries no correction label; it is dropped and counted, never rerun.
            if len(z['obs']) < 2:
                dropped += 1
                continue
            case_name = f['case']
            if a.allow_repeat_scenarios:
                groups.append(case_name.rsplit('_', 1)[0])
                case_name = f'r{round_index}_{case_name}'
            samples.append((case_name, z['obs'], z['plans']))
            if respect_status:
                statuses.append(st.copy())
                targets.append(target.copy())
        identity.append(dict(seeds=index['seeds'], source=index['source'], actor=index['actor'], binding=binding,
                             index_sha256=_sha(d/'index.json')))
    if dropped:
        print('SKIPPED_SHORT_FLIGHTS', dropped, flush=True)
    fit_identity = dict(plan_data=identity, id=content_hash(identity))
    if sample_design is not None:
        fit_identity['target_design'] = sample_design
    if a.allow_repeat_scenarios or a.fit_seed != 20261208:
        fit_identity.update(fit_seed=a.fit_seed,
                            repeated_scenarios=bool(a.allow_repeat_scenarios))
    if respect_status:
        fit_identity['label_contract'] = dict(schema='v4r-teacher-label-status/2',
                                              fit_mode='use_validated_executable_training_targets')
    t0 = time.perf_counter()
    policy = fit_policy(samples, model, certifier_q_margin=a.certifier_q_margin, hidden=a.hidden,
                        seed=a.fit_seed, fit_identity=fit_identity,
                         scenario_groups=groups if a.allow_repeat_scenarios else None,
                         label_statuses=statuses, training_targets=targets) if respect_status else \
        fit_policy(samples, model, certifier_q_margin=a.certifier_q_margin, hidden=a.hidden,
                   seed=a.fit_seed, fit_identity=fit_identity,
                   scenario_groups=groups if a.allow_repeat_scenarios else None)
    temp_model = out.with_name(out.name+'.tmp')
    if temp_model.exists():
        raise SystemExit('Partial policy write exists; inspect before retry')
    _write(temp_model, json.dumps(policy, indent=1))
    os.replace(temp_model, out)
    print(json.dumps({k: policy[k] for k in ('schema', 'n_flights', 'n_plans', 'sha256')}),
          'train_wall_s', round(time.perf_counter()-t0, 1), flush=True)
    for head in ('plan', 'correction'):
        d = policy[head+'_diagnostics']
        print(head, json.dumps({k: d[k] for k in ('train_rmse', 'holdout_rmse')}), flush=True)


# ------------------------------------------------------------------------------------------- evaluate
def _eval_job(args):
    method, case, model_path, evidence_dir, q_margin = args[:5]
    from target_rl import config
    from target_rl.v4r.flights import pc_flight
    from target_rl.v4r.drag_residual import learned_pc_flight
    cfg = config.load()
    evidence = None
    if evidence_dir:
        evidence = Path(evidence_dir)/method/f"{case['case_id']}.jsonl.gz"
        evidence.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if model_path is None:
        if method != BASELINE:
            raise ValueError(method)
        out = pc_flight(case, True, cfg, evidence)
    else:
        model = _load_model(model_path, args[5] if len(args) > 5 else None)
        if model['schema'].startswith('v4r-mbrl-policy/'):
            from target_rl.v4r.policy_control import policy_flight
            out = policy_flight(case, cfg, model, evidence)
        else:
            out = learned_pc_flight(case, cfg, model, evidence, q_margin)
    r = out['result']
    keep = ('G', 'hit', 'feasible', 'reason', 't_end', 'range_km', 'V_end', 'h_end', 'dD_km', 'dV_mps',
            'n_switches', 'failure_category', 'total_failure', 'physical_violation', 'min_margin', 'channels',
            'exception', 'target', 'target_range_km', 'target_speed_mps', 'not_certified')
    row = dict(method=method, case_id=case['case_id'], scenario_id=case['scenario_id'],
               stratum=case['case_id'][-1], **{k: r[k] for k in keep if k in r},
               evidence_stats=r.get('evidence_stats'), wall_s=time.perf_counter()-t0,
               controller=out['controller'])
    if evidence is not None:
        row['evidence_sha256'] = _sha(evidence)
    return row


def cluster_bootstrap(rows, left, right, n=10000, seed=20261207):
    by = {}
    for r in rows:
        by.setdefault(r['scenario_id'], {}).setdefault(r['method'], {})[r['case_id']] = r
    diffs = []
    for sid in sorted(by):
        a, b = by[sid][left], by[sid][right]
        if set(a) != set(b):
            raise ValueError('Unpaired cluster '+sid)
        diffs.append([np.mean([float(a[c]['hit'])-float(b[c]['hit']) for c in a]),
                      np.mean([float(a[c]['G'])-float(b[c]['G']) for c in a])])
    d = np.asarray(diffs)
    rng = np.random.default_rng(seed)
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean(axis=0) for _ in range(n)])
    return dict(comparison=f'{left} minus {right}', clusters=len(d), mean_hit_difference=float(d[:, 0].mean()),
                hit_95pct=np.quantile(boot[:, 0], [.025, .975]).tolist(),
                mean_G_difference=float(d[:, 1].mean()), G_95pct=np.quantile(boot[:, 1], [.025, .975]).tolist(),
                bootstrap=n, resampling='whole disturbance scenario with both targets')


def hit_rate_interval(rows, method, n=10000, seed=20261207):
    by = {}
    for r in rows:
        if r['method'] == method:
            by.setdefault(r['scenario_id'], []).append(float(r['hit']))
    a = np.array([np.mean(v) for _, v in sorted(by.items())])
    rng = np.random.default_rng(seed)
    boot = np.array([a[rng.integers(0, len(a), len(a))].mean() for _ in range(n)])
    return np.quantile(boot, [.025, .975]).tolist()


def comparisons(methods):
    """Every method against the baseline (methods[0]), then the last method against the second."""
    pairs = [(m, methods[0]) for m in methods[1:]]
    if len(methods) > 2:
        pairs.append((methods[-1], methods[1]))
    return pairs


def summarize(rows, methods, cases, *, cfg=None):
    from target_rl import config
    require_valid(audit_rows(rows, methods, cases, cfg=config.load() if cfg is None else cfg))
    # This helper also reconstructs old unversioned files. New runs go through
    # _build_result with a manifest-bound reporting horizon.
    return _summarize_valid_rows(rows, methods, cases)


def _summarize_valid_rows(rows, methods, cases, *, seed=20261207, replicates=10000, duration_s=None):
    ids = sorted(c['case_id'] for c in cases)
    per = {m: {r['case_id']: r for r in rows if r['method'] == m} for m in methods}
    out = dict(cases=len(ids), scenarios=len({c['scenario_id'] for c in cases}), methods={}, paired=[])
    for m in methods:
        rr = list(per[m].values())
        errors = terminal_errors(rr)
        out['methods'][m] = dict(
            hits=sum(r['hit'] for r in rr), hit_rate=float(np.mean([r['hit'] for r in rr])),
            hit_rate_95pct=hit_rate_interval(rows, m, n=replicates, seed=seed),
            by_stratum={s: [sum(r['hit'] for r in rr if r['stratum'] == s), sum(r['stratum'] == s for r in rr)]
                        for s in 'FM'},
            mean_G=float(np.mean([r['G'] for r in rr])),
            mean_abs_dD_km=float(np.mean([abs(r['dD_km']) for r in rr])),
            mean_abs_dV_mps=float(np.mean([abs(r['dV_mps']) for r in rr])),
            terminal_error_denominators=errors,
            physical_violations=sum(bool(r['physical_violation']) for r in rr),
            total_failures=sum(bool(r['total_failure']) for r in rr),
            failure_categories=dict(sorted(Counter(r['failure_category'] for r in rr).items())),
            mean_switches=float(np.mean([r['n_switches'] for r in rr])))
        out['methods'][m].update(nonhits=len(rr)-out['methods'][m]['hits'],
                                 strata={s: stratum_summary([r for r in rr if r['stratum'] == s]) for s in 'FM'},
                                 timing_and_events=timing_and_events(rr, duration_s=duration_s))
    for a, b in comparisons(methods):
        pair = cluster_bootstrap(rows, a, b, n=replicates, seed=seed)
        pair['rescued'] = [c for c in ids if not per[b][c]['hit'] and per[a][c]['hit']]
        pair['lost'] = [c for c in ids if per[b][c]['hit'] and not per[a][c]['hit']]
        pair['table'] = dict(both_hit=sum(per[a][c]['hit'] and per[b][c]['hit'] for c in ids),
                             left_only=len(pair['rescued']), right_only=len(pair['lost']),
                             neither=sum(not per[a][c]['hit'] and not per[b][c]['hit'] for c in ids))
        pair['common_completed_terminal_errors'] = paired_completed_errors(per[a], per[b])
        pair['descriptive_stratum_hit_difference'] = {
            s: (out['methods'][a]['strata'][s]['hits']-out['methods'][b]['strata'][s]['hits'])
               / out['methods'][a]['strata'][s]['cases'] for s in 'FM'}
        out['paired'].append(pair)
    return out


def parse_models(entries):
    models = {}
    for entry in entries:
        name, path = entry.split('=', 1) if '=' in entry else (DEFAULT_MODEL_METHOD, entry)
        if name in models or name == BASELINE:
            raise SystemExit('Duplicate or reserved method name: '+name)
        models[name] = str(Path(path).resolve())
    return models


def reporting_horizon(manifest):
    if 'timing_schema' not in manifest:
        return None
    if manifest['timing_schema'] != 'termination-time/2':
        raise ValueError('unknown timing contract')
    return manifest['resolved_config']['mission']['duration_s']


def _build_result(rows, opened, manifest):
    methods = tuple(opened['methods'])
    summary = _summarize_valid_rows(rows, methods, manifest['cases'],
                                    duration_s=reporting_horizon(manifest), **opened['bootstrap'])
    result = dict(schema='v4r-learned-drag-paired-test/3', opened=opened, summary=summary)
    if methods == (BASELINE, 'mbrl_policy') and tuple(opened['seeds']) == (72000, 72255):
        result['preregistered_gates'] = policy_test_gates(summary, historical=True)
        result['directional_superiority'] = policy_test_gates(summary)
    return result


def verify_evaluation(out, manifest, opened):
    """Recompute every published statistic, including comparisons and timing, from the recorded rows."""
    from target_rl.plan_identity import content_hash
    def read(name):
        return strict_json((out/name).read_text(encoding='utf-8'))
    if (content_hash(read('manifest.json')) != content_hash(manifest)
            or content_hash(read('opened.json')) != content_hash(opened)
            or content_hash(manifest) != opened['manifest_sha256']
            or opened['models'] != manifest['models'] or opened['methods'] != manifest['methods']
            or opened['cases'] != len(manifest['cases'])):
        raise ValueError('evaluation input identity changed')
    rows = [strict_json(line) for line in (out/'flights.jsonl').read_text(encoding='utf-8').splitlines()]
    validation = audit_rows(rows, opened['methods'], manifest['cases'], manifest['controllers'],
                            out/'evidence' if opened['evidence'] else None, cfg=manifest['resolved_config'])
    require_valid(validation, expected=len(opened['methods'])*len(manifest['cases']))
    if opened['evidence'] and validation['decision_timelines_verified'] != len(rows):
        raise ValueError('incomplete decision evidence')
    if content_hash(read('validation.json')) != content_hash(validation):
        raise ValueError('stored validation differs from row audit')
    expected = _build_result(rows, opened, manifest)
    if content_hash(read('result.json')) != content_hash(expected):
        raise ValueError('stored result differs from recomputed row statistics')
    return expected


def evaluate(a):
    if a.batch_limit < 0:
        raise ValueError('batch limit must be nonnegative')
    from target_rl import config
    from target_rl.plan_identity import content_hash
    paths = parse_models(a.model)
    methods = tuple(a.methods.split(',')) if a.methods else (BASELINE, *paths)
    if any(m != BASELINE and m not in paths for m in methods):
        raise SystemExit('Every method other than the baseline needs a model')
    hashes = {name: _sha(p) for name, p in paths.items() if name in methods}
    models = {name: _load_model(paths[name], digest) for name, digest in hashes.items()}
    bootstrap = dict(seed=getattr(a, 'bootstrap_seed', 20261207),
                     replicates=getattr(a, 'bootstrap_replicates', 10000))
    if bootstrap['seed'] < 0 or bootstrap['replicates'] <= 0:
        raise ValueError('invalid bootstrap configuration')
    cases, sample_design = _stage_cases(a, 'evaluate')
    validate_manifest(cases, methods)
    _refuse_fit_overlap(cases, models)
    out = Path(a.out)
    opened = dict(opened=datetime.now(timezone.utc).isoformat(), seeds=list(a.seeds), methods=list(methods),
                  cases=len(cases), bootstrap=bootstrap,
                  models={n: dict(schema=m['schema'], sha256=m['sha256'], file_sha256=hashes[n])
                          for n, m in models.items()},
                  source=_source(), workers=a.workers, evidence=bool(a.evidence),
                  certifier_q_margin=a.certifier_q_margin,
                  development_reuse_of_configured_split=bool(a.development_reuse))
    if sample_design is not None:
        opened['target_design'] = sample_design
    controllers = controller_contracts(methods, models, BASELINE, a.certifier_q_margin)
    if a.selection:
        selection = strict_json(Path(a.selection).read_text(encoding='utf-8'))
        if selection['selected_model'] != opened['models'].get('mbrl_policy'):
            raise ValueError("independent evaluation model differs from selected dev model")
        opened['selection_file_sha256'] = _sha(a.selection)
    manifest = evaluation_manifest(ROOT, config.load(), cases, methods, controllers, opened['models'], a.workers)
    manifest['timing_schema'] = 'termination-time/2'
    if sample_design is not None:
        manifest['target_design'] = sample_design
    if opened['source']['commit'] != manifest['source']['commit']:
        raise ValueError("source commit changed during evaluation setup")
    opened['manifest_sha256'] = content_hash(manifest)
    if out.exists():
        if not a.resume:
            raise FileExistsError(out)
        old_manifest = strict_json((out/'manifest.json').read_text(encoding='utf-8'))
        old_opened = strict_json((out/'opened.json').read_text(encoding='utf-8'))
        if {k: v for k, v in old_manifest.items() if k != 'scheduler_allocation'} != {
                k: v for k, v in manifest.items() if k != 'scheduler_allocation'}:
            raise ValueError('existing evaluation belongs to a different experiment identity')
        manifest = old_manifest
        opened['manifest_sha256'] = content_hash(manifest)
        if {k: v for k, v in old_opened.items() if k != 'opened'} != {
                k: v for k, v in opened.items() if k != 'opened'}:
            raise ValueError('existing evaluation belongs to a different experiment identity')
        opened = old_opened
    else:
        out.mkdir(parents=True, exist_ok=False)
        _write(out/'manifest.json', json.dumps(manifest, indent=1, allow_nan=False))
        _write(out/'opened.json', json.dumps(opened, indent=1, allow_nan=False))
    if a.resume and (out/'result.json').exists():
        verify_evaluation(out, manifest, opened)
        print('EVALUATION_ALREADY_COMPLETE', len(cases)*len(methods), flush=True)
        return
    progress = out/'flights.jsonl'
    prior = [strict_json(line) for line in progress.read_text(encoding='utf-8').splitlines()] if a.resume and progress.exists() else []
    expected = {(m, c['case_id']) for c in cases for m in methods}
    seen = set()
    for row in prior:
        key = (row['method'], row['case_id'])
        if key in seen or key not in expected or any(
                row['controller'].get(k) != value for k, value in controllers[row['method']].items()):
            raise ValueError('invalid or changed evaluation progress')
        if a.evidence and _sha(out/'evidence'/row['method']/f"{row['case_id']}.jsonl.gz") != row.get('evidence_sha256'):
            raise ValueError('evaluation evidence changed after recording progress')
        seen.add(key)
    jobs = [(m, c, paths.get(m), str(out/'evidence') if a.evidence else None, a.certifier_q_margin,
             hashes.get(m))
            for c in cases for m in methods if (m, c['case_id']) not in seen]
    if a.batch_limit:
        jobs = jobs[:a.batch_limit]
    with progress.open('a', encoding='utf-8', newline='\n') as stream:
        rows = prior + _pool(_eval_job, jobs, a.workers, stream)
    if len(rows) < len(expected):
        print('EVALUATION_PARTIAL', len(rows), '/', len(expected), flush=True)
        return
    validation = audit_rows(rows, methods, cases, controllers, out/'evidence' if a.evidence else None,
                            cfg=manifest['resolved_config'])
    write_validation = out/'validation.json.tmp'
    _write(write_validation, json.dumps(validation, indent=1, allow_nan=False))
    os.replace(write_validation, out/'validation.json')
    require_valid(validation, expected=len(expected))
    if a.evidence and validation['decision_timelines_verified'] != len(expected):
        raise ValueError('incomplete decision evidence')
    result = _build_result(rows, opened, manifest)
    summary = result['summary']
    write_result = out/'result.json.tmp'
    _write(write_result, json.dumps(result, indent=1, allow_nan=False))
    os.replace(write_result, out/'result.json')
    print('EVALUATION_RESULT '+json.dumps({k: v for k, v in summary.items() if k != 'paired'}), flush=True)
    for p in summary['paired']:
        print('PAIRED '+json.dumps({k: v for k, v in p.items() if k not in ('rescued', 'lost')}),
              'rescued', len(p['rescued']), 'lost', len(p['lost']), flush=True)


def policy_test_gates(summary, *, historical=False):
    """The 2026-12-08 protocol used exclusion of zero in either direction."""
    rate = summary['methods']['mbrl_policy']['hit_rate']
    pairs = [p for p in summary['paired'] if p['comparison'] == 'mbrl_policy minus strong_pc_morph']
    if len(pairs) != 1:
        raise ValueError("expected one student-minus-baseline comparison")
    lo, hi = pairs[0]['hit_95pct']
    if not (0 <= rate <= 1 and -1 <= lo <= hi <= 1):
        raise ValueError("invalid hit rate or paired interval")
    if historical:
        excludes_zero = lo > 0 or hi < 0
        return dict(hit_rate_above_90pct=rate > .9, paired_interval_excludes_zero=excludes_zero,
                    both_met=rate > .9 and excludes_zero)
    return dict(hit_rate_above_90pct=rate > .9, paired_interval_strictly_positive=lo > 0,
                both_met=rate > .9 and lo > 0)


def _pool(fn, jobs, workers, stream=None):
    from multiprocessing import get_context
    rows = []
    ctx = get_context('spawn')
    with ctx.Pool(workers) as pool:
        for row in pool.imap_unordered(fn, jobs):
            rows.append(row)
            line = json.dumps(row, allow_nan=False)
            if stream is not None:
                stream.write(line+'\n')
                stream.flush()
                os.fsync(stream.fileno())
            brief = {k: row.get(k) for k in ('method', 'case_id', 'case', 'hit', 'dD_km', 'dV_mps', 'dD', 'dV')
                     if k in row}
            print(json.dumps(brief), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    margin_help = 'cap each phase r of the learned PC at (1-margin) times the measured density ratio'
    t = sub.add_parser('telemetry')
    t.add_argument('--seeds', nargs=2, type=int, required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--workers', type=int, default=6)
    t.add_argument('--model', default=None, help='record the learned-drag PC with this model')
    t.add_argument('--certifier-q-margin', type=float, default=None, help=margin_help)
    f = sub.add_parser('fit')
    f.add_argument('--telemetry', nargs='+', required=True)
    f.add_argument('--out', required=True)
    f.add_argument('--kind', choices=('poly', 'nn'), default='poly')
    f.add_argument('--members', type=int, default=5)
    f.add_argument('--workers', type=int, default=5)
    c = sub.add_parser('collect')
    c.add_argument('--seeds', nargs=2, type=int, required=True)
    c.add_argument('--paired-cells', action='store_true', help='opt in to paired-cells-v1 training design')
    c.add_argument('--model', required=True, help='drag model used by the planner that labels plans')
    c.add_argument('--out', required=True)
    c.add_argument('--workers', type=int, default=6)
    c.add_argument('--resume', action='store_true', help='verify and continue a matching partial collection')
    c.add_argument('--allow-repeat-scenarios', action='store_true',
                   help='DAgger actor may revisit exactly its frozen training cohort')
    c.add_argument('--batch-limit', type=int, default=0, help='maximum new flights in this resumable call')
    c.add_argument('--policy', default=None, help='the policy flies and the planner relabels its states')
    c.add_argument('--label-diagnostics', action='store_true',
                   help='write per-cycle teacher status and prediction diagnostics in a new collection schema')
    c.add_argument('--recovery-teacher', action='store_true',
                   help='screen bounded nominal recovery proposals; implies label diagnostics')
    c.add_argument('--certifier-q-margin', type=float, default=None, help=margin_help)
    p = sub.add_parser('train-policy')
    p.add_argument('--data', nargs='+', required=True)
    p.add_argument('--model', required=True, help='drag model embedded into the policy for flight')
    p.add_argument('--out', required=True)
    p.add_argument('--hidden', type=int, default=48)
    p.add_argument('--fit-seed', type=int, default=20261208)
    p.add_argument('--allow-repeat-scenarios', action='store_true',
                   help='tag each collection round while keeping whole physical scenarios in one holdout fold')
    p.add_argument('--respect-label-status', action='store_true',
                   help='fit only certified teacher holds/improvements from diagnostic collections')
    p.add_argument('--certifier-q-margin', type=float, default=None, help=margin_help)
    e = sub.add_parser('evaluate')
    e.add_argument('--seeds', nargs=2, type=int, required=True)
    e.add_argument('--paired-cells', action='store_true', help='development only, seeds 140000 140399')
    e.add_argument('--model', action='append', required=True, help='[NAME=]MODEL.json, repeatable')
    e.add_argument('--out', required=True)
    e.add_argument('--workers', type=int, default=6)
    e.add_argument('--selection', help='bind the independently evaluated policy to the dev selection JSON')
    e.add_argument('--evidence', action='store_true')
    e.add_argument('--resume', action='store_true', help='verify and continue a matching partial evaluation')
    e.add_argument('--batch-limit', type=int, default=0, help='maximum new flights in this resumable call')
    e.add_argument('--methods', default='')
    e.add_argument('--bootstrap-seed', type=int, default=20261207)
    e.add_argument('--bootstrap-replicates', type=int, default=10000)
    e.add_argument('--certifier-q-margin', type=float, default=None, help=margin_help)
    e.add_argument('--development-reuse', action='store_true',
                   help='allow already exposed configured splits; never for an independent test')
    a = ap.parse_args()
    dict(telemetry=telemetry, fit=fit, evaluate=evaluate, collect=collect,
         **{'train-policy': train_policy})[a.cmd](a)


if __name__ == '__main__':
    main()
