"""Read-only historical evidence. Does not import any flight/control package."""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = HERE.with_name('conference_evidence_300s')
sys.path.insert(0, str(LEGACY))
from common import (BASE, canonical, completion, digest, evidence, finite, git,
                    paired_statistics, prefix, read_json, read_steps, sha)

PRIOR_REMOTE = '8f64ab8a8ed7d41944384bb0275f707c270b3a1f'
REFERENCE = '2b8139d2b9cf0fa195fbb71805d4024ae887a8d9'
GROUPS = {'A': '固定构型＋非学习控制', 'B': '固定构型＋轨迹优化',
          'C': '允许变构＋轨迹优化', 'D': '允许变构＋轨迹优化＋强化学习',
          'E': '固定构型＋轨迹优化＋强化学习'}
CONTRASTS = [('B', 'A'), ('C', 'B'), ('D', 'C'), ('D', 'E')]
COMMON = ('physics_hash', 'aero_hash', 'task_hash', 'constraints_hash',
          'numerics_hash', 'information_hash', 'scenario_hash', 'data_use',
          'original_duration_s', 'analysis_kind')


def write(out, name, value):
    path = (Path(out) / name).resolve()
    if not path.is_relative_to(HERE) or path == HERE:
        raise ValueError('OUTPUT_OUTSIDE_EVIDENCE_DIRECTORY')
    data = (json.dumps(finite(value), ensure_ascii=False, indent=2, sort_keys=True,
                       allow_nan=False) + '\n') if not isinstance(value, str) else value
    data = data.encode('utf-8')
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError('Different existing output: ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def csv_write(out, name, rows, fields=None):
    fields = fields or sorted({k for r in rows for k in r})
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, fields, extrasaction='ignore', lineterminator='\n')
    w.writeheader()
    w.writerows({k: canonical(v) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows)
    write(out, name, buf.getvalue())


def verify_base():
    git('merge-base', '--is-ancestor', BASE, 'HEAD')
    changes = git('diff', '--name-only', BASE, '--', '.',
                  ':(exclude)experiments/conference_evidence_300s',
                  ':(exclude)experiments/conference_evidence').splitlines()
    if changes:
        raise ValueError('HISTORICAL_FILES_CHANGED: ' + ','.join(changes))
    return {'base_commit': BASE, 'inherited_evidence_commit': PRIOR_REMOTE,
            'original_tracked_file_changes': changes,
            'analysis_kind': 'prefix_of_original_1200s', 'new_flights': 0}


def validate_manifest(rows, expected, base=BASE):
    ids = [r['case_id'] for r in rows]
    issues = []
    if base != BASE:
        issues.append('WRONG_BASE_VERSION')
    if len(ids) != len(set(ids)):
        issues.append('DUPLICATE_CASE_ID')
    if expected is not None:
        if len(expected) != len(set(expected)):
            issues.append('DUPLICATE_EXPECTED_CASE')
        if set(expected) - set(ids):
            issues.append('MISSING_CASE')
        if set(ids) - set(expected):
            issues.append('EXTRA_CASE')
    hashes = [r.get('trajectory_content_hash') for r in rows if r.get('trajectory_content_hash')]
    if len(hashes) != len(set(hashes)):
        issues.append('DUPLICATE_TRAJECTORY_CONTENT')
    return issues


def validation_summary(summary):
    """Old gate summaries omit completed. Preserve raw records; do not invent True."""
    if 'completed' not in summary and summary.get('stop') == 'SUCCESS':
        if summary.get('t_end_s') != 1200:
            raise ValueError('CONTRADICTORY_COMPLETION')
        return dict(summary, stop='DONE')  # legacy validator's unverified-success category
    return summary


def fixed_geometry(steps):
    """A complete pre/post identity record is needed; absence of switches is insufficient."""
    ids, missing = set(), False
    if not steps:
        return {'status': 'UNVERIFIED', 'ids': [], 'reason': 'NO_TRAJECTORY'}
    for s in steps:
        if s.get('transition_started'):
            return {'status': 'REFUTED', 'ids': [], 'reason': 'TRANSITION_STARTED'}
        for key in ('pre_context', 'post_context'):
            c = s.get(key, {})
            if any(k not in c for k in ('source', 'target', 'fraction', 'rate')):
                missing = True
            ids.update(c[k] for k in ('source', 'target') if c.get(k) is not None)
            if c.get('source') != c.get('target') or c.get('rate', 0) != 0:
                if c.get('source') is not None and c.get('target') is not None:
                    return {'status': 'REFUTED', 'ids': sorted(ids), 'reason': 'MIXED_OR_TRANSITIONING'}
    if len(ids) > 1:
        return {'status': 'REFUTED', 'ids': sorted(ids), 'reason': 'MULTIPLE_GEOMETRIES'}
    if missing or not ids:
        return {'status': 'UNVERIFIED', 'ids': sorted(ids), 'reason': 'INCOMPLETE_IDENTITY_LOG'}
    return {'status': 'VERIFIED', 'ids': sorted(ids), 'reason': 'COMPLETE_PRE_POST_CONSTANT_IDENTITY'}


def boundary(steps, summary, t):
    if summary.get('t_end_s') is not None and summary['t_end_s'] < t - 1e-8:
        return {'time_s': t, 'range_km': None, 'state': None, 'status': 'STOPPED_BEFORE_BOUNDARY'}
    candidates = [s['pre_context']['x'] for s in steps
                  if abs(s['t_start_s'] - t) < 1e-8 and s.get('pre_context', {}).get('x') is not None]
    state = candidates[0] if candidates else None
    ranges = [s['range_m']/1000 for s in steps if abs(s['t_end_s']-t) < 1e-8 and s.get('range_m') is not None]
    km = state[3]/1000 if state is not None else (ranges[0] if ranges else None)
    if ranges and state is not None and abs(km-ranges[0]) > 1e-8:
        raise ValueError('CONFLICTING_BOUNDARY_RANGE')
    # Summary is permitted only for its own exact terminal time, never an earlier boundary.
    if km is None and summary.get('t_end_s') == t:
        km = summary.get('range_km')
    return {'time_s': t, 'range_km': km, 'state': state,
            'status': 'STATE_RECORDED' if state is not None else 'RANGE_ONLY' if km is not None else 'MISSING'}


def energy(state, g0, radius):
    if state is None:
        return None
    h, v = state[:2]
    # Specific mechanical energy relative to sea level, spherical gravity, J/kg.
    return .5*v*v + g0*radius*h/(radius+h)


def trace_tables(steps, ids, g0, radius):
    states, slots, transitions = [], [], []
    for s in steps:
        c = s.get('pre_context', {})
        t = s['t_start_s']
        if c.get('x') is not None:
            x = c['x']
            states.append({'time_s': t, 'height_km': x[0]/1000, 'speed_mps': x[1],
                           'gamma_deg': math.degrees(x[2]), 'range_km': x[3]/1000,
                           'specific_energy_MJ_kg': energy(x, g0, radius)/1e6})
        alphas = s.get('plant', {}).get('alpha', [])
        q = s.get('quantities_start') or []
        n = round((s['t_end_s']-t)/.5)
        if alphas and len(alphas) != n:
            raise ValueError('INCOMPLETE_ALPHA_SLOTS')
        if q and (len(q) != n or any(len(v) != 8 for v in q)):
            raise ValueError('INVALID_QUANTITY_SLOTS')
        for i in range(n):
            z = q[i] if q else [None]*8
            slots.append(dict(time_s=t+i*.5, alpha_deg=math.degrees(alphas[i]) if alphas else None,
                              CL_cmd=s.get('CL_cmd'), q_dyn_Pa=z[0], heat_W_m2=z[1], n_g=z[2],
                              Mach=z[3], CL=z[4], CD=z[5], drag_N=z[6], lift_N=z[7],
                              LD=z[4]/z[5] if z[4] is not None and z[5] else None))
        def geom(key):
            val = c.get(key)
            if val is None:
                return None
            if not isinstance(val, int) or not 0 <= val < len(ids):
                raise ValueError('GEOMETRY_INDEX_OUT_OF_RANGE')
            return ids[val]
        transitions.append(dict(time_s=t, end_s=s['t_end_s'], source_index=c.get('source'),
                                target_index=c.get('target'), source_id=geom('source'), target_id=geom('target'),
                                fraction=c.get('fraction'), rate=c.get('rate'),
                                transition_started=s.get('transition_started'),
                                CL_cmd=s.get('CL_cmd'), requested_action=s.get('requested_action'),
                                action=s.get('action'), channel=s.get('channel'),
                                corrector_source=s.get('corrector_source'), lookahead_status=s.get('lookahead_status'),
                                refusals=s.get('refusals')))
    return states, slots, transitions


def segment(steps, summary, start, end, limits, g0, radius, states, slots):
    left, right = boundary(steps, summary, start), boundary(steps, summary, end)
    relevant = [s for s in steps if s['t_start_s'] >= start and s['t_end_s'] <= end]
    time_complete = bool(relevant and relevant[0]['t_start_s'] == start and relevant[-1]['t_end_s'] == end)
    stopped = summary.get('t_end_s') is not None and summary['t_end_s'] < end
    selected = [v for v in slots if start <= v['time_s'] < end]
    ss = [v for v in states if start <= v['time_s'] <= end]
    quantities_complete = time_complete and len(selected) == round((end-start)/.5) and all(v['heat_W_m2'] is not None for v in selected)
    alpha = [v['alpha_deg'] for v in selected if v['alpha_deg'] is not None]
    duration = end-start
    margins = {}
    for key, field in [('q_dyn_Pa', 'dynamic_pressure_pa_max'), ('heat_W_m2', 'heat_proxy_wm2_max'), ('n_g', 'load_factor_g_max')]:
        vals = [v[key] for v in selected if v[key] is not None]
        margins[key] = limits[field]-max(vals) if vals else None
    for field, values, bound in [('height_m', [v['height_km']*1000 for v in ss], limits['altitude_m']),
                                 ('speed_mps', [v['speed_mps'] for v in ss], limits['velocity_mps']),
                                 ('gamma_rad', [math.radians(v['gamma_deg']) for v in ss], limits['gamma_rad']),
                                 ('alpha_rad', [math.radians(v) for v in alpha], limits['alpha_rad'])]:
        margins[field] = min(min(values)-bound[0], bound[1]-max(values)) if values else None
    rates = np.abs(np.diff(alpha))/.5 if len(alpha)>1 and len(alpha)==len(selected) else []
    margins['alpha_rate_radps'] = limits['alpha_rate_radps']-math.radians(float(max(rates))) if len(rates) else None
    row = {'start_s': start, 'end_s': end, 'start': left, 'end': right,
           'window_status': 'STOPPED_EARLY' if stopped else 'COMPLETE_RECORDED_TIME' if time_complete else 'MISSING_TRAJECTORY',
           'range_increment_km': right['range_km']-left['range_km'] if not stopped and left['range_km'] is not None and right['range_km'] is not None else None,
           'specific_energy_start_J_kg': energy(left['state'],g0,radius),
           'specific_energy_end_J_kg': energy(right['state'],g0,radius),
           'sampled_heat_load_MJ_m2': sum(v['heat_W_m2']*.5/1e6 for v in selected) if quantities_complete and not stopped else None,
           'sampled_constraint_margins': margins, 'dense_audit_status': 'UNVERIFIED',
           'quantity_sample_count': sum(v['heat_W_m2'] is not None for v in selected),
           'state_sample_count': len(ss), 'alpha_sample_count': len(alpha),
           'alpha_total_variation_deg': float(np.abs(np.diff(alpha)).sum()) if len(rates) and time_complete else None,
           'alpha_abs_rate_p95_deg_s': float(np.quantile(rates,.95)) if len(rates) else None,
           'alpha_time_semantics': 'executed 0.5 s zero-order-held commands; first previous-alpha jump not included',
           'transition_start_count': sum(bool(s.get('transition_started')) for s in relevant) if time_complete else None,
           'action_substitution_count': sum(s.get('action') != s.get('requested_action') for s in relevant) if time_complete else None,
           'true_ocp_channel_count': sum(s.get('channel') == 'TRUE_DUAL_OCP_ON_DEMAND' for s in relevant) if time_complete and all('channel' in s for s in relevant) else None,
           'refusal_entries': sum(len(s.get('refusals') or []) for s in relevant) if time_complete else None,
           'missing_note': 'Missing exact boundary states remain null. Margins use recorded samples, not independent safety certification.'}
    for k in ('CL','CD','LD','Mach'):
        values = [v[k] for v in selected if v[k] is not None]
        row[k+'_sample_mean'] = float(np.mean(values)) if len(values)==round(duration/.5) and not stopped else None
    return row


def read_all():
    mission = yaml.safe_load((ROOT/'configs/mission.yaml').read_text(encoding='utf-8'))
    env = yaml.safe_load((ROOT/'configs/environment.yaml').read_text(encoding='utf-8'))['atmosphere']
    ids = read_json(ROOT/'data/geometry_subset/manifest.json')['geometry_ids']
    paths = sorted([p for name in ('improve','aoa_fix') for p in (ROOT/'experiments'/name).rglob('summary.json')])
    rows, errors, tables = [], [], {}
    for path in paths:
        cid = path.parent.relative_to(ROOT).as_posix()
        try:
            d = read_json(path)
            setup = read_json(path.with_name('setup.json')) if path.with_name('setup.json').exists() else {}
            logs = list(path.parent.glob('steps.jsonl*'))
            if len(logs)>1:
                raise ValueError('AMBIGUOUS_TRAJECTORY_FILES')
            steps = read_steps(logs[0]) if logs else []
            # Reuse the previously tested strict time and completion validator.
            valid_summary=validation_summary(d)
            prefix(steps,valid_summary,300)
            states, slots, transitions = trace_tables(steps,ids,env['g0'],env['R_earth'])
            windows = [segment(steps,d,a,b,mission['limits'],env['g0'],env['R_earth'],states,slots)
                       for a,b in [(0,90),(90,300),(0,300),(0,1200)]]
            policy = d.get('policy','UNKNOWN')
            hit = re.search(r'seed(\d+)',policy+' '+cid)
            seed = int(hit[1]) if hit else None
            model_hash = setup.get('model_sha256')
            assets = [evidence(path)] + [evidence(p) for p in [path.with_name('setup.json'), *logs] if p.exists()]
            geom = fixed_geometry(steps)
            inner = d.get('inner') or ('ocp' if 'gate_local' in cid else 'UNKNOWN')
            rows.append({'case_id':cid,'cohort': 'improve_retrained' if 'flights_trained' in cid else cid.split('/')[1]+'_nominal_development',
                         'scenario_id':canonical(d.get('initial_offset_h_V') or [0,0]),
                         'scenario_kind':'nominal' if not any(d.get('initial_offset_h_V') or [0,0]) else 'height_speed_offset',
                         'offset_h_V':d.get('initial_offset_h_V') or [0,0], 'policy':policy,'training_seed':seed,
                         'ensemble_count_is_not_training_seed_count':True,
                         'execution_arm':d.get('objective'),'inner':inner,'group':None,
                         'provisional_group':'D' if seed is not None else 'C',
                         'group_assignment_status':'NOT_IDENTIFIED_FOR_FORMAL_CONTRAST',
                         'analysis_kind':'prefix_of_original_1200s','original_duration_s':1200,
                         'summary':d,'recorded_source':setup.get('source'), 'recorded_model_sha256':model_hash,
                         'recorded_setup':setup, 'fixed_geometry':geom,'windows':windows,
                         'state_300':boundary(steps,d,300),'completion_category':completion(valid_summary,1200),
                         'completion_schema_note':'Raw SUCCESS without completed flag retained as UNVERIFIED_DONE' if valid_summary is not d else None,
                         'trajectory_content_hash':digest(steps) if steps else None,
                         'source_evidence':assets,'data_manifest_hash':digest(assets),
                         'record_status':'PARSED','new_flight':False})
            tables[cid] = {'states':states,'slots':slots,'transitions':transitions}
        except (ValueError,TypeError,KeyError,OSError,EOFError) as exc:
            error={'case_id':cid,'record_status':'INVALID_OR_UNREADABLE','error':type(exc).__name__+': '+str(exc)}
            errors.append(error);rows.append(error)
    return rows,tables,errors


def compare_groups(rows, expected_case_ids, metric='value'):
    """Strict reusable five-group interface. No automatic promotion of historical records."""
    global_issues = validate_manifest(rows, expected_case_ids)
    if not expected_case_ids:
        global_issues.append('EXPECTED_CASES_NOT_FROZEN')
    result={}
    for a,b in CONTRASTS:
        left=[r for r in rows if r.get('group')==a];right=[r for r in rows if r.get('group')==b]
        issues=list(global_issues);pairs=[]
        if not left or not right:
            issues.append('MISSING_GROUP')
        for x in left:
            matches=[y for y in right if y['scenario_id']==x['scenario_id'] and
                     y.get('training_seed') in (None,x.get('training_seed'))]
            if len(matches)!=1:
                issues.append('MISSING_OR_DUPLICATE_PAIR');continue
            y=matches[0]
            for key in COMMON:
                if x.get(key) is None or y.get(key) is None: issues.append('UNKNOWN:'+key)
                elif x[key]!=y[key]: issues.append('MISMATCH:'+key)
            for z in (x,y):
                if z['group'] in ('A','B','E') and z.get('fixed_geometry',{}).get('status')!='VERIFIED':
                    issues.append('FIXED_IDENTITY_NOT_VERIFIED')
                if z.get(metric) is None: issues.append('MISSING_METRIC_NO_IMPUTATION')
            if x.get(metric) is not None and y.get(metric) is not None:
                pairs.append({'scenario_id':x['scenario_id'],'seed':x.get('training_seed'), 'delta':x[metric]-y[metric]})
        used={p['scenario_id'] for p in pairs}
        if {r['scenario_id'] for r in right} != used and left and right:
            issues.append('ASYMMETRIC_SCENARIO_COVERAGE')
        seeds=sorted({p['seed'] for p in pairs},key=str);sids=sorted(used)
        matrix=[[p['delta'] for sid in sids for p in pairs if p['seed']==s and p['scenario_id']==sid] for s in seeds]
        if any(len(v)!=len(sids) for v in matrix):issues.append('UNBALANCED_SEED_SCENARIO_MATRIX')
        result[a+'-'+b]={'status':'BLOCKED' if issues else 'DESCRIPTIVE_COMPARABLE',
                         'issues':sorted(set(issues)),'pairs':pairs,
                         'statistics':paired_statistics(matrix) if matrix and not issues else None}
    return result
