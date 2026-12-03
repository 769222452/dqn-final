"""Read-only evidence helpers. No flight, optimizer or learning imports."""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

BASE = '1a3ace45946f0a0b25e680cc051ba9382d30c669'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCHEMA = 'conference-evidence/1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('NONFINITE_NUMBER')
    if isinstance(value, dict):
        for v in value.values():
            finite(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            finite(v)
    return value


def pairs(items):
    out = {}
    for k, v in items:
        if k in out:
            raise ValueError('DUPLICATE_JSON_KEY: ' + k)
        out[k] = v
    return out


def loads(text):
    return finite(json.loads(text, object_pairs_hook=pairs))


def read_json(path):
    return loads(Path(path).read_text(encoding='utf-8-sig'))


def read_steps(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8-sig') as f:
        return [loads(line) for line in f if line.strip()]


def canonical(value):
    return json.dumps(finite(value), ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def evidence(path, root=ROOT):
    path = Path(path)
    return {'path': path.relative_to(root).as_posix(), 'sha256': sha(path),
            'bytes': path.stat().st_size}


def git(*args):
    result = subprocess.run(['git', '-c', 'safe.directory=' + ROOT.as_posix(),
                             '-C', str(ROOT), *args], capture_output=True, check=True)
    return result.stdout.decode('utf-8').strip()


def write_output(out, name, value):
    """Only the newly added evidence directory is writable; never overwrite differing output."""
    path = (Path(out) / name).resolve()
    if not path.is_relative_to(HERE) or path == HERE:
        raise ValueError('Output must be inside experiments/conference_evidence_300s/')
    text = (json.dumps(finite(value), ensure_ascii=False, indent=2, sort_keys=True,
                       allow_nan=False) + '\n') if not isinstance(value, str) else value
    data = text.encode('utf-8')
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError('Different existing output; choose a new --out directory: ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        f.write(data)


def completion(summary, duration):
    reason = summary.get('stop')
    flag = summary.get('completed')
    end = summary.get('t_end_s')
    normal = reason in ('SUCCESS', 'DONE')
    if flag is True and (not normal or end is None or abs(end - duration) > 1e-6):
        raise ValueError('CONTRADICTORY_COMPLETION')
    if reason == 'SUCCESS' and (flag is not True or end is None or abs(end-duration) > 1e-6):
        raise ValueError('CONTRADICTORY_COMPLETION')
    if flag is True:
        return 'COMPLETED_REPORTED'
    if reason == 'DONE':
        return 'UNVERIFIED_DONE'
    if reason == 'CONSTRAINT_VIOLATION':
        return 'PHYSICAL_VIOLATION'
    if reason == 'AERO_DOMAIN_EXIT':
        return 'AERO_DOMAIN_EXIT'
    if reason == 'NUMERICAL_FAILURE':
        return 'NUMERICAL_FAILURE'
    if reason == 'NEXT_STATE_NOT_CERTIFIED':
        return 'CERTIFICATION_REJECTION'
    if str(reason).startswith('EXECUTION_REFUSED'):
        return 'EXECUTION_REJECTION'
    if summary.get('error') or reason == 'ENGINEERING_ERROR':
        return 'ENGINEERING_ERROR'
    if reason in ('EXTERNAL_INTERRUPT', 'MAX_DECISIONS', 'INTERRUPTED'):
        return 'INTERRUPTED'
    if reason == 'NOT_EXECUTED':
        return 'NOT_EXECUTED'
    return 'UNVERIFIED'


def prefix(steps, summary, window=300., duration=1200.):
    """Existing exact states only. pre_context.x belongs to t_start_s, range_m to t_end_s."""
    finite(steps)
    if not 0 < window <= duration:
        raise ValueError('Invalid observation window')
    category = completion(summary, duration)
    out = {'analysis_kind': 'prefix_observation', 'original_task_duration_s': duration,
           'observation_window_end_s': window, 'observation_available': False,
           'observation_window_completed': False, 'observation_window_validity': 'UNVERIFIED',
           'original_mission_completed': summary.get('completed'),
           'original_terminal_time_s': summary.get('t_end_s'), 'completion_category': category,
           'raw_stop_reason': summary.get('stop'), 'range_at_observation_km': None,
           'state_at_observation_h_V_gamma_s': None, 'heat_load_at_observation_MJ_m2': None,
           'sampled_constraint_peaks': None, 'reason': 'NO_EXACT_SAMPLE',
           'state_time_semantics': 'pre_context.x@t_start_s; range_m@t_end_s'}
    cursor = 0.
    for s in steps:
        start, end = s['t_start_s'], s['t_end_s']
        if end <= start or abs(start-cursor) > 1e-8:
            raise ValueError('DUPLICATE_OR_GAPPED_STEP_SEQUENCE')
        if s.get('pre_context', {}).get('t') is not None and abs(s['pre_context']['t']-start) > 1e-8:
            raise ValueError('CONFLICTING_PRE_STATE_TIME')
        cursor = end
    terminal = summary.get('t_end_s')
    if steps and terminal is not None and cursor > terminal + 1e-8:
        raise ValueError('LOG_EXCEEDS_TERMINAL_TIME')
    if terminal is not None and terminal < window - 1e-8:
        out['reason'] = 'STOPPED_BEFORE_WINDOW'
        return out
    starts = [s for s in steps if abs(s['t_start_s']-window) < 1e-8]
    ends = [s for s in steps if abs(s['t_end_s']-window) < 1e-8]
    if starts and starts[0].get('pre_context', {}).get('x') is not None:
        state = starts[0]['pre_context']['x']
        if len(state) != 4:
            raise ValueError('INVALID_STATE_SHAPE')
        out['state_at_observation_h_V_gamma_s'] = state
        out['range_at_observation_km'] = state[3]/1000
    if ends and ends[0].get('range_m') is not None:
        km = ends[0]['range_m']/1000
        if out['range_at_observation_km'] is not None and abs(km-out['range_at_observation_km']) > 1e-8:
            raise ValueError('CONFLICTING_BOUNDARY_RANGE')
        out['range_at_observation_km'] = km
    out['observation_available'] = out['range_at_observation_km'] is not None
    out['observation_window_completed'] = bool(ends and cursor >= window)
    if out['observation_available']:
        out['reason'] = None if out['state_at_observation_h_V_gamma_s'] is not None else 'END_RANGE_ONLY_NO_END_STATE'
    inside = [s for s in steps if s['t_end_s'] <= window + 1e-8]
    q = [v for s in inside for v in (s.get('quantities_start') or [])]
    if inside and all(len(s.get('quantities_start') or []) == round((s['t_end_s']-s['t_start_s'])/.5)
                      for s in inside) and out['observation_window_completed']:
        a = np.asarray(q, float)
        out['heat_load_at_observation_MJ_m2'] = float(a[:, 1].sum()*.5/1e6)
        out['sampled_constraint_peaks'] = {'q_dyn_Pa': float(a[:, 0].max()),
                                         'heat_flux_W_m2': float(a[:, 1].max()),
                                         'load_factor_g': float(a[:, 2].max())}
    out['constraint_evidence_note'] = '0.5 s slot-start samples; not a dense independent audit or all-constraint proof'
    return out


def geometry_check(steps, expected_id=None):
    """A change refutes fixed; reduced pre-only logs cannot prove the last interval fixed."""
    contexts = [s.get('pre_context', {}) for s in steps]
    pairs_seen = [(c.get('source'), c.get('target')) for c in contexts]
    ids = sorted({v for p in pairs_seen for v in p if v is not None}, key=str)
    changed = len(ids) > 1 or any(s.get('transition_started') for s in steps)
    if expected_id is not None and any(v != expected_id for v in ids):
        changed = True
    return {'fixed_audit_status': 'BLOCKED' if changed else 'UNVERIFIED',
            'morph_observed': bool(changed), 'observed_geometry_indices': ids,
            'reason': 'SHAPE_CHANGE_OBSERVED' if changed else 'NO_COMPLETE_POST_STATE_AND_TRANSITION_PROOF'}


CASE_KEY = ('method_id', 'scenario_id', 'training_seed')
COMMON = ('protocol_id', 'physics_asset_hash', 'aerodynamic_database_hash',
          'execution_contract_hash', 'information_contract_hash', 'original_task_duration_s',
          'observation_window_end_s', 'analysis_kind', 'data_use')


def case_key(row):
    return tuple(row.get(k) for k in CASE_KEY)


def comparable(a, b):
    """Identity is layered: weights and predeclared morph permission may differ."""
    issues = []
    for k in COMMON:
        if a.get(k) is None or b.get(k) is None:
            issues.append('UNKNOWN:' + k)
        elif a[k] != b[k]:
            issues.append('MISMATCH:' + k)
    return issues


def validate_inventory(rows, expected=None):
    counts = collections.Counter(case_key(r) for r in rows)
    duplicates = [list(k) for k, n in counts.items() if n > 1]
    wanted = set(map(case_key, (expected or {}).get('cases', [])))
    actual = set(counts)
    formal = (expected or {}).get('status') == 'FROZEN'
    issues = []
    for r in rows:
        try:
            finite(r)
            if not r.get('method_id') or not r.get('scenario_id'):
                raise ValueError('MISSING_CASE_ID')
            if r.get('training_seed') is not None and (isinstance(r['training_seed'], bool) or not isinstance(r['training_seed'], int)):
                raise ValueError('INVALID_TRAINING_SEED')
            if r.get('analysis_kind') not in ('prefix_observation', 'independent_task_results'):
                raise ValueError('INVALID_ANALYSIS_KIND')
            if not 0 < r['observation_window_end_s'] <= r['original_task_duration_s']:
                raise ValueError('INVALID_OBSERVATION_WINDOW')
            if r.get('analysis_kind') == 'independent_task_results' and r.get('observation_window_end_s') != r.get('original_task_duration_s'):
                raise ValueError('PREFIX_MISLABELLED_AS_INDEPENDENT_TASK')
            if r.get('observation_available') and (r.get('original_terminal_time_s') is not None and
                   r['original_terminal_time_s'] < r['observation_window_end_s']-1e-8):
                raise ValueError('OBSERVATION_AFTER_TERMINATION')
            completion({'stop': r.get('raw_stop_reason'), 'completed': r.get('original_mission_completed'),
                        't_end_s': r.get('original_terminal_time_s')}, r['original_task_duration_s'])
        except (ValueError, TypeError, KeyError) as exc:
            issues.append({'key': list(case_key(r)), 'error': str(exc)})
    engineering = [list(case_key(r)) for r in rows if r.get('completion_category') in
                   ('ENGINEERING_ERROR', 'INTERRUPTED', 'NOT_EXECUTED') or r.get('record_status') == 'BLOCKED']
    missing = sorted(wanted-actual, key=str) if expected else []
    extra = sorted(actual-wanted, key=str) if expected else []
    invalid_expected = bool(formal and (not wanted or len(wanted) != len(expected['cases'])))
    heterogeneous = {}
    for field in COMMON:
        values = sorted({canonical(r[field]) for r in rows if r.get(field) is not None})
        if len(values) > 1:
            heterogeneous[field] = [loads(v) for v in values]
    if formal and heterogeneous:
        issues.append({'key': 'GLOBAL', 'error': 'UNDECLARED_COMMON_CONDITION_MIXTURE', 'fields': heterogeneous})
    if formal:
        for field in ('protocol_id', 'original_task_duration_s', 'observation_window_end_s', 'analysis_kind'):
            if field in expected and any(r.get(field) != expected[field] for r in rows):
                issues.append({'key': 'GLOBAL', 'error': 'MANIFEST_CONDITION_MISMATCH:' + field})
    status = 'INCOMPLETE' if duplicates or issues or engineering or (formal and (missing or extra or invalid_expected)) else ('VERIFIED' if formal else 'DRAFT')
    return {'status': status, 'denominator_source': 'FROZEN_MANIFEST' if formal else 'EXPLORATORY_INVENTORY_ONLY',
            'expected_count': len(wanted) if formal else None, 'observed_count': len(rows),
            'missing': [list(x) for x in missing], 'extra': [list(x) for x in extra],
            'duplicates': duplicates, 'invalid_expected_manifest': invalid_expected,
            'heterogeneous_common_fields': heterogeneous,
            'invalid_rows': issues, 'engineering_missing': engineering,
            'training_seeds': sorted({r['training_seed'] for r in rows if r.get('training_seed') is not None})}


def paired_statistics(matrix, confidence=.95, seed=0, samples=10000):
    """Rows=independent fit seeds, columns=shared scenarios. Resample both; preserve pairing."""
    x = np.asarray(matrix, float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError('Incomplete/nonfinite paired matrix')
    rng = np.random.default_rng(seed)
    boot = np.empty(samples)
    for i in range(samples):
        s = rng.integers(0, x.shape[0], x.shape[0])
        c = rng.integers(0, x.shape[1], x.shape[1])
        boot[i] = x[np.ix_(s, c)].mean()
    alpha = (1-confidence)/2
    return {'mean': float(x.mean()), 'confidence': confidence,
            'interval': np.quantile(boot, [alpha, 1-alpha]).tolist(),
            'fit_seeds': x.shape[0], 'shared_scenarios': x.shape[1],
            'per_seed_means': x.mean(axis=1).tolist(), 'resamples': samples, 'bootstrap_seed': seed,
            'method': 'crossed seed/scenario percentile bootstrap; one shared scenario draw per replicate',
            'single_seed_note': 'No estimate of training-seed variation' if x.shape[0] == 1 else None}
