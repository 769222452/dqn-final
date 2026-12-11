"""Read-only audit of terminal energy bounds for archived V4R v12 cases.

Usage:
  python -B audit_energy_bounds.py
  python -B audit_energy_bounds.py --evidence-root PATH --frozen-source PATH

This never runs a flight or modifies the archived experiment. Derived outputs are
written beside this script. A negative necessary-condition margin proves only
that a *stopping state* cannot hit the frozen target under the stated model.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

import numpy as np

FROZEN_COMMIT = '28b6f936a2d9f42debf56e15c57ea53a8ec78c5b'
DEFAULT_EVIDENCE = Path('D:/work/v4r-dagger-results-20261211/evidence/v4r_dagger/20261211')
DEFAULT_SOURCE = Path('D:/work/v4r-full-flight-dagger-400-20261210')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    def refuse_nonfinite(value):
        raise ValueError('Nonfinite JSON token ' + value + ': ' + str(path))
    return json.loads(path.read_text(encoding='utf-8'), parse_constant=refuse_nonfinite)


def finite_number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Nonfinite or nonnumeric ' + label + ': ' + repr(value))
    return float(value)


def compare_sha_with_manifest(source: Path, manifest: dict, rel: str) -> str:
    expected = manifest['source']['files'][rel]['sha256']
    actual = sha(source / rel)
    if actual != expected:
        raise AssertionError('Frozen file differs from experiment identity: ' + rel)
    return actual


def audit(evidence: Path, source: Path) -> dict:
    raw = evidence / 'raw/results/seed_17/development_v12'
    manifest_path = raw / 'manifest.json'
    rows_path = raw / 'flights.jsonl'
    gen_path = evidence / 'raw/results/seed_17/generation_12.json'
    manifest, generation = load_json(manifest_path), load_json(gen_path)
    if manifest['source']['commit'] != FROZEN_COMMIT or not manifest['source']['source_clean']:
        raise AssertionError('Unexpected or dirty frozen source identity')
    if generation['seed'] != 17 or generation['generation'] != 12:
        raise AssertionError('Unexpected generation')
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip() != FROZEN_COMMIT:
        raise AssertionError('Local frozen source is not the experiment commit')
    source_hashes = {}
    for rel in ('src/morphing_waverider/dynamics/point_mass_3dof.py',
                'src/morphing_waverider/dynamics/atmosphere.py',
                'src/certified_flight/truth.py',
                'configs/v4r_decision_restart_s23.yaml'):
        source_hashes[rel] = compare_sha_with_manifest(source, manifest, rel)
    cfg = manifest['resolved_config']
    mission, atmosphere, hit, plant = (cfg[k] for k in ('mission','atmosphere','hit','plant'))
    T = finite_number(mission['duration_s'], 'duration_s')
    h_min = finite_number(mission['limits']['altitude_m'][0], 'altitude lower limit')
    R = finite_number(atmosphere['R_earth'], 'Earth radius')
    g0 = finite_number(atmosphere['g0'], 'sea-level gravity')
    range_tol = finite_number(hit['range_km'], 'range tolerance')
    speed_tol = finite_number(hit['speed_mps'], 'speed tolerance')
    assert (T,R,g0,range_tol,speed_tol,h_min) == (1200.0,6371000.0,9.80665,5.0,25.0,20000.0)
    assert 0.0 <= finite_number(plant['morph_effect'],'morph effect') <= 1.0
    mach_min = finite_number(mission['mach_support'][0], 'minimum Mach')
    drag_multiplier_at_min_mach = 1.0 + finite_number(plant['extra_drag'],'extra drag') + finite_number(plant['drag_mach_slope'],'drag slope')*(mach_min-6.0)
    assert drag_multiplier_at_min_mach > 0.0
    mu = g0*R*R

    # Raw table nodes are strictly positive. PCHIP is shape-preserving in each
    # coordinate and the truth-model blend is convex for morph_effect in [0,1].
    # The density ratio is exponential and scenario k_drag is positive.
    aero_tables = []
    lib = cfg['aero']['libraries'][cfg['aero']['active']]
    for rel, expected in zip(lib['path'], lib['sha256']):
        path = source / rel
        digest = sha(path)
        if digest != expected:
            raise AssertionError('Aero table hash mismatch: ' + rel)
        with np.load(path, allow_pickle=False) as z:
            cd = z['CD_pressure']
            if not np.isfinite(cd).all() or not np.all(cd > 0):
                raise AssertionError('Aero table has nonpositive or nonfinite drag: ' + rel)
            aero_tables.append({'path':rel,'sha256':digest,'min_pressure_CD':float(cd.min()),'max_pressure_CD':float(cd.max()),'nodes':int(cd.size)})

    cases = {c['case_id']:c for c in manifest['cases']}
    rows = [json.loads(line,parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite '+x)))
            for line in rows_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(rows) != 800 or len(cases) != 800 or len({r['case_id'] for r in rows}) != 800:
        raise AssertionError('V12 case count or uniqueness mismatch')
    if set(cases) != {r['case_id'] for r in rows}:
        raise AssertionError('Result and case manifest differ')
    category_counts = dict(Counter(r['failure_category'] for r in rows))
    if category_counts != generation['development_failure_categories']:
        raise AssertionError('Classification disagrees with generation record')
    if generation['development_hits'] != sum(bool(r['hit']) for r in rows):
        raise AssertionError('Hit count disagrees with generation record')
    for c in cases.values():
        if finite_number(c['scenario']['k_drag'], 'scenario k_drag') <= 0:
            raise AssertionError('Nonpositive scenario drag multiplier')
    rejected = []
    for row in rows:
        case = cases[row['case_id']]
        for key in ('t_end','h_end','V_end','range_km','target_range_km','target_speed_mps','dD_km','dV_mps'):
            finite_number(row[key], row['case_id'] + '.' + key)
        if not math.isclose(row['range_km']-case['target']['range_km'],row['dD_km'],rel_tol=0,abs_tol=1e-7):
            raise AssertionError('Range/target inconsistency: ' + row['case_id'])
        if not math.isclose(row['V_end']-case['target']['speed_mps'],row['dV_mps'],rel_tol=0,abs_tol=1e-7):
            raise AssertionError('Speed/target inconsistency: ' + row['case_id'])
        if row['failure_category'] != 'CERTIFICATION_REJECTED':
            continue
        if row['reason'] != 'NOT_CERTIFIED' or row['hit'] or row['t_end'] >= T:
            raise AssertionError('Unexpected rejected state: ' + row['case_id'])
        if not (h_min <= row['h_end'] <= mission['limits']['altitude_m'][1]):
            raise AssertionError('Stop altitude outside permitted interval: ' + row['case_id'])
        if row['V_end'] <= 0 or row['range_km'] < 0 or row['target_range_km'] <= 0 or row['target_speed_mps'] <= 0:
            raise AssertionError('Invalid state/target: ' + row['case_id'])
        if row['target_range_km'] != case['target']['range_km'] or row['target_speed_mps'] != case['target']['speed_mps']:
            raise AssertionError('Embedded and manifest targets differ: ' + row['case_id'])
        h, V, t, s_km = (float(row[k]) for k in ('h_end','V_end','t_end','range_km'))
        v2_bound = V*V + 2*mu*(1/(R+h_min)-1/(R+h))
        if not math.isfinite(v2_bound) or v2_bound < 0:
            raise AssertionError('Invalid speed upper bound: ' + row['case_id'])
        v_bound = math.sqrt(v2_bound)
        range_bound_km = s_km + (T-t)*v_bound/1000
        range_gap_km = row['target_range_km'] - range_tol - range_bound_km
        speed_gap_mps = row['target_speed_mps'] - speed_tol - v_bound
        if not all(math.isfinite(x) for x in (v_bound,range_bound_km,range_gap_km,speed_gap_mps)):
            raise AssertionError('Nonfinite derived result: ' + row['case_id'])
        rejected.append({'case_id':row['case_id'],'stratum':row['stratum'],
                         't_end_s':t,'h_end_m':h,'V_end_mps':V,'range_end_km':s_km,
                         'target_range_km':row['target_range_km'],'target_speed_mps':row['target_speed_mps'],
                         'optimistic_speed_upper_mps':v_bound,'optimistic_range_upper_km':range_bound_km,
                         'range_gap_beyond_tolerance_km':range_gap_km,
                         'speed_gap_beyond_tolerance_mps':speed_gap_mps,
                         'range_necessary_condition_fails':range_gap_km>0,
                         'speed_necessary_condition_fails':speed_gap_mps>0})
    assert len(rejected) == 129
    assert sum(r['range_necessary_condition_fails'] for r in rejected) == 129
    assert sum(r['speed_necessary_condition_fails'] for r in rejected) == 129
    def stats(key):
        v=[r[key] for r in rejected]
        return {'min':min(v),'median':statistics.median(v),'max':max(v)}
    return {'schema':'v4r-v12-stopping-state-energy-audit/1',
            'frozen_source_commit':FROZEN_COMMIT,'input_sha256':{'manifest.json':sha(manifest_path),'flights.jsonl':sha(rows_path),'generation_12.json':sha(gen_path)},
            'verified_source_files_sha256':source_hashes,'positive_drag_table_nodes':aero_tables,
            'configured_constants':{'T_s':T,'h_min_m':h_min,'R_earth_m':R,'g0_mps2':g0,'mu_m3ps2':mu,
                                    'range_tolerance_km':range_tol,'speed_tolerance_mps':speed_tol,
                                    'minimum_truth_drag_multiplier_on_mach_support':drag_multiplier_at_min_mach},
            'all_development_cases':len(rows),'category_counts':category_counts,
            'rejected_cases':len(rejected),'strata':dict(Counter(r['stratum'] for r in rejected)),
            'range_necessary_condition_failures':129,'speed_necessary_condition_failures':129,
            'gap_summary':{'range_km':stats('range_gap_beyond_tolerance_km'),
                           'speed_mps':stats('speed_gap_beyond_tolerance_mps')},
            'cases':rejected}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--evidence-root',type=Path,default=DEFAULT_EVIDENCE)
    ap.add_argument('--frozen-source',type=Path,default=DEFAULT_SOURCE)
    args=ap.parse_args()
    output=audit(args.evidence_root,args.frozen_source)
    folder=Path(__file__).resolve().parent
    path=folder/'energy_bound_audit.json'
    path.write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'result':str(path),'rejected':output['rejected_cases'],
                      'range_failures':output['range_necessary_condition_failures'],
                      'speed_failures':output['speed_necessary_condition_failures'],
                      'gap_summary':output['gap_summary']},indent=2))


if __name__=='__main__':
    main()
