"""Read-only audit of the joint17 fit ledger; no flight, fitting, or development rows.

--partial validates complete files already present and prints a provisional
summary only.  A full audit requires exactly 120 sealed parents and the complete
action set at every checkpoint, including the three no-intervention checks.
"""
import argparse
import csv
import io
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

from .protocol import (ROOT, HERE, RULE, TIMES, MAIN, EDGES, PILOT, CASES, CL, W,
                       PARENT_SHA, c, ca, check, digest, file_sha256, identity,
                       keys, np, original, read, save, task_code, unpack, verify_roll)
from .rollouts import done, paths, ref, validate
from target_rl.dynamics import Model
from target_rl.scenario import Field, Scenario

NOOP = {45312078: 96, 45312000: 804, 45312020: 1104}
FLOOR = {45312000, 45312006, 45312008, 45312042, 45312044, 45312051, 45312087}
# Independent enumeration from the frozen 120 original v15 trajectories,
# before collection completed. No return or outcome enters these counts.
EXPECTED_N = {96:666, 408:44, 576:662, 768:658, 804:81, 960:636, 1104:617}
CFG = c.CFG
DYNAMICS = Model(CFG)
QMAX = CFG['mission']['limits']['dynamic_pressure_pa_max']
PROT = CFG['protection']
RLO, RHI = CFG['predictor_corrector']['r_bounds']
RDELTA = (.08, .08, .30)
SHA = re.compile('[0-9a-f]{64}')


def close(x, y):
    return math.isfinite(x) and math.isfinite(y) and abs(x-y) <= 1e-11


def nearest(x, options):
    gaps = [abs(x-v) for v in options]
    m = min(gaps)
    return next(i for i, d in enumerate(gaps) if d <= m + 1e-12)


@lru_cache(None)
def field(k):
    return Field(Scenario(**CASES[k]['scenario']), CFG)


def inputs(d, j):
    # Reconstruct only measurements at the request, never a forecast or label.
    k = d['row']['seed']
    if j:
        s = d['steps'][4*j-1]
        x, cl = s[2:6], s[6]
    else:
        x, cl = list(c.core(False)['x0']), d['cl0']
        x[0] += d['case']['scenario']['dh']
        x[1] += d['case']['scenario']['dv']
    rho = field(k)(x[3])
    q = .5*DYNAMICS.atm.density(x[0])*rho*x[1]**2
    return x, cl, rho, q


def primitive(x, cl, q, cap, iw):
    # Compute the same pressure-law reference independently of protocol.command.
    v = DYNAMICS.level_cl(x, q)*(1+PROT['kp']*(q/(cap*QMAX)-1))
    v = v-PROT['kg']*x[2]+CFG['execution']['kg']*x[2]
    return v, nearest(v-cl, CL)*len(W)+iw


def expected(d, e, t):
    """Enumerate independently, including checkpoints where there are no actions."""
    j = t//12
    q = d['requests'][j]
    phase = int(t >= 400) + int(t >= 800)
    obs = e['obs']
    x, cl, rho, pressure = inputs(d, j)
    old = d['requests'][j-1]['action'] % 6
    i = q['action'] % 6
    u = d['plans'][j//4][1]
    previous = d['plans'][j//4-1][1]
    a = u[phase]
    lo = max(RLO, previous[phase]-RDELTA[phase])
    hi = min(RHI, previous[phase]+RDELTA[phase])
    z = obs['onboard']
    check(obs['t'] == t and obs['phase'] == phase and obs['old_w'] == old
          and obs['level'] == i and obs['prior_action'] == q['action']
          and obs['plan'] == u and obs['previous'] == previous
          and obs['prev_r'] == previous[phase] and obs['r'] == a
          and obs['r_cap'] == q['capped'][phase] and obs['delta'] == q['delta_cl']
          and obs['raw_cl'] == q['continuous_cl'] and obs['raw_w'] == q['continuous_w']
          and obs['requested_w'] == W[i] and obs['cl_target'] == cl
          and lo-1e-12 <= a <= hi+1e-12 and SHA.fullmatch(e['fingerprint']),
          'invalid checkpoint identity or request')
    tr = d['execution'][4*j-1]
    check(obs['under_transition'] == (tr['source'] != tr['target'])
          and len(z) == 19 and all(math.isfinite(v) for v in z)
          and close(z[3], t/1200) and close(z[6], (rho-1)/.1)
          and close(z[7], (pressure/QMAX-.9)/.1) and z[15] == W[old]
          and z[16] == cl*10 and close(z[17], (t % 48)/48),
          'observation or transition mismatch')
    want = {}

    def option(tag, sign, dw):
        r = max(lo, min(hi, a+.06*sign))
        if sign and abs(r-a) < 1e-10:
            return
        if not 0 <= i+dw < len(W):
            return
        stop = t+12 if t in EDGES else (804 if t == 768 else t+48)
        cap = min((1-ca.Q)*rho, r)
        cont, code = primitive(x, cl, pressure, cap, i+dw)
        want[tag] = dict(tag=tag, start=t, end=stop, r=r, dw=dw,
                         initial_action=code, initial_cap=cap, initial_cont_cl=cont)

    if t in MAIN:
        for direction, mark in ((-1, '-'), (1, '+')):
            option('r'+mark, direction, 0)
            option('w'+mark, 0, direction)
            option('joint'+mark, direction, -1 if i else 1)
    elif old != i:
        option('edge', 0, 1 if old > i else -1)
    got = {p['tag']: p for p in e['actions']}
    check(len(got) == len(e['actions']) and got.keys() == want.keys(),
          'missing or duplicate action at '+str(t))
    for tag, p in got.items():
        check(p.keys() == want[tag].keys() and
              all(close(v, p[k]) if isinstance(v, float) else p[k] == v
                  for k, v in want[tag].items()), 'proposal mismatch '+tag)
    return got


def recheck(d, plan=None):
    """Reconstruct the q limit, original request and applied request for each 12 s step."""
    r = d['row']
    check(d['case']['split'] == 'fit' and d['policy'] == PARENT_SHA and
          r['method'] == ('reference_replay' if plan is None else
                          'noop' if plan == 'noop' else 'counterfactual'), 'wrong role')
    rc = CFG['reward']
    if r['failed']:
        reward = rc['violation']
    elif r['hit']:
        reward = rc['hit_bonus']
    else:
        z = math.hypot(r['dD_km']/CFG['hit']['range_km'], r['dV_mps']/CFG['hit']['speed_mps'])
        reward = -min(.5*math.log2(max(z, 1.)), rc['miss_cap'])
    check(close(r['G'], reward), 'wrong terminal reward')
    e = r['evidence_stats']
    check(not e['oracle_attempts'] and not e['oracle_accepted'], 'unexpected OCP event')
    umin = 1.
    cap_count = 0
    changed = 0
    for j, req in enumerate(d['requests']):
        t = 12*j
        x, cl, rho, pressure = inputs(d, j)
        lim = (1-ca.Q)*rho
        phase = int(t >= 400) + int(t >= 800)
        u = d['plans'][j//4][1]
        check(all(close(min(v, lim), a) for v, a in zip(u[:3], req['capped'][:3], strict=True)),
              'bad original q cap')
        base_cap = min(lim, u[phase])
        i = nearest(u[3+phase], W)
        cont, base = primitive(x, cl, pressure, base_cap, i)
        check(close(req['continuous_cl'], cont), 'unexpected base CL')
        active = isinstance(plan, dict) and plan['start'] <= t < plan['end']
        if active:
            cap = min(plan['r'], lim)
            extra, actual = primitive(x, cl, pressure, cap, i+plan['dw'])
            check(req['base_action'] == base and req['base_dcl'] == CL[base//6]
                  and req['base_w'] == W[i] and close(req['executed_cont_cl'], extra)
                  and close(req['executed_capped_r'], cap) and req['action'] == actual,
                  'temporary CL target or w mismatch')
            umin = min(umin, lim-cap)
            cap_count += int(cap < plan['r']-1e-12)
            changed += int(base != actual)
        else:
            check('intervention' not in req and req['action'] == base, 'unintended intervention')
    last, switches = -100., 0
    for step in d['execution']:
        if step['switches'] > switches:
            check(step['t'] >= last+8, 'new transition during lock')
            last = step['t']
            switches = step['switches']
    return cap_count, umin, changed


def pair_row(k, a, z, p):
    b = z['flight']
    cap_count, slack, changed = recheck(b, p)
    x, y = a['row'], b['row']
    t = p['start']
    start, stop = t//3, p['end']//3
    w = list(zip(a['execution'][start:stop], b['execution'][start:stop]))
    committed = [(i, j) for i, j in w if i['committed'] and j['committed']]
    req = list(zip(a['requests'][start//4:stop//4], b['requests'][start//4:stop//4]))
    complete = not x['failed'] and not y['failed']
    end = a['requests'][start//4]
    physical = bool(y['physical_violation'])
    qmax = y['evidence_stats']['quantity_extrema'].get('q_pa', [None,None])[1]
    return dict(k=k, t=t, tag=p['tag'], seconds_planned=p['end']-t, dw=p['dw'],
                r_base=end['retained'][int(t>=400)+int(t>=800)], r_temporary=p['r'],
                w_base=end['requested_w'], w_temporary=W[p['initial_action']%6],
                parent_action=end['action'], first_action=p['initial_action'],
                first_changed=end['action'] != p['initial_action'], n_requests=len(req),
                changed_vs_own_base=changed, changed_vs_parent=sum(i['action'] != j['action'] for i,j in req),
                cl_requests_changed=any(i['delta_cl'] != j['delta_cl'] for i,j in req),
                w_requests_changed=any(i['requested_w'] != j['requested_w'] for i,j in req),
                q_clipped=cap_count, min_cap_slack=slack,
                committed_pairs=len(committed), planned_steps=stop-start,
                certified_cl_changed=any(i['certified_index'] != j['certified_index'] for i,j in committed),
                geometry_changed=any((i['source'],i['target']) != (j['source'],j['target']) for i,j in committed),
                base_hit=x['hit'], hit=y['hit'], gained=int(y['hit'])-int(x['hit']),
                base_cat=x['failure_category'], category=y['failure_category'], physical=physical,
                failed=y['failed'], min_margin=y['min_margin'], peak_q_pa=qmax,
                G0=x['G'], G=y['G'], advantage=z['advantage'],
                base_dD_km=x['dD_km'], base_dV_mps=x['dV_mps'], dD_km=y['dD_km'], dV_mps=y['dV_mps'],
                delta_D_km=(y['dD_km']-x['dD_km']) if complete else None,
                delta_V_mps=(y['dV_mps']-x['dV_mps']) if complete else None,
                duration=y['t_end'], wall_s=y['wall_s'])


def stats(rows):
    def mean(col):
        xs = [abs(r[col]) for r in rows if r[col] is not None]
        return sum(xs)/len(xs) if xs else None
    n = len(rows)
    return dict(n=n, parents=len({r['k'] for r in rows}),
                positive=sum(r['advantage'] > 0 for r in rows),
                zero=sum(r['advantage'] == 0 for r in rows),
                negative=sum(r['advantage'] < 0 for r in rows),
                mean_advantage=sum(r['advantage'] for r in rows)/n if n else None,
                new_hits=sum(r['gained'] > 0 for r in rows), lost_hits=sum(r['gained'] < 0 for r in rows),
                physical=sum(r['physical'] for r in rows), failed=sum(r['failed'] for r in rows),
                any_request=sum(r['changed_vs_parent'] > 0 for r in rows),
                first_changed=sum(r['first_changed'] for r in rows),
                any_cl=sum(r['cl_requests_changed'] for r in rows), any_w=sum(r['w_requests_changed'] for r in rows),
                capped=sum(r['q_clipped'] > 0 for r in rows),
                peak_q_pa=max((r['peak_q_pa'] for r in rows if r['peak_q_pa'] is not None), default=None),
                min_margin=min((r['min_margin'] for r in rows), default=None),
                cl_executed=sum(r['certified_cl_changed'] for r in rows),
                geometry_executed=sum(r['geometry_changed'] for r in rows),
                any_executed=sum(r['geometry_changed'] or r['certified_cl_changed'] for r in rows),
                complete_endpoints=sum(r['delta_D_km'] is not None for r in rows),
                mean_abs_delta_km=mean('delta_D_km'), mean_abs_delta_mps=mean('delta_V_mps'),
                wall_s=sum(r['wall_s'] for r in rows))

def grouping(rows, cols):
    by = defaultdict(list)
    for r in rows:
        by[tuple(r[c] for c in cols)].append(r)
    return by


def summarise(rows, parents):
    n = len(parents)
    base_hits = sum(a['hit'] for a in parents.values())
    by_k = grouping(rows, ['k'])
    choices, fixed = [], []
    for k, a in sorted(parents.items()):
        options = by_k.get((k,), [])
        best = max(options, key=lambda r: r['advantage'], default=None)
        use = best and best['advantage'] > 0
        choices.append(dict(k=k, n=len(options), base_hit=a['hit'],
                            t=best['t'] if use else None, tag=best['tag'] if use else 'keep',
                            G0=a['G'], G=best['G'] if use else a['G'],
                            advantage=best['advantage'] if use else 0.,
                            hit=best['hit'] if use else a['hit']))
    for (t, tag), lines in sorted(grouping(rows, ['t', 'tag']).items()):
        check(len({a['k'] for a in lines}) == len(lines), 'duplicate fixed action')
        fixed.append(dict(t=t, tag=tag, n=n, allowed=len(lines), kept_unavailable=n-len(lines),
                          base_hits=base_hits, hits=base_hits+sum(r['gained'] for r in lines),
                          gains=sum(r['gained'] > 0 for r in lines), losses=sum(r['gained'] < 0 for r in lines),
                          mean_gain=sum(r['advantage'] for r in lines)/n,
                          physical=sum(r['physical'] for r in lines), failed=sum(r['failed'] for r in lines)))
    best = dict(n=n, base_hits=base_hits, hits=sum(r['hit'] for r in choices),
                rescued=[r['k'] for r in choices if r['hit'] and not r['base_hit']],
                remaining=[r['k'] for r in choices if not r['hit']],
                mean_gain=sum(r['advantage'] for r in choices)/n)
    return choices, fixed, best


def as_csv(rows):
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode('utf-8-sig')


def run(partial=False):
    ident = identity()
    ids = keys('fit')
    check(len(ids) == len(set(ids)) == 120 and set(PILOT) == set(NOOP),
          'unexpected training or smoke-test denominator')
    check(tuple(TIMES) == (96,408,576,768,804,960,1104) and RULE['r_step'] == .06
          and tuple(W) == (0.,.2,.4,.6,.8,1.) and tuple(CL) == (-.005,-.0025,0.,.0025,.005),
          'this audit only applies to the frozen joint17 action design')
    check(read(ROOT/'cohorts.json') == {str(k):v for k,v in CASES.items()}, 'cohort drift')
    if not partial:
        check({p.name for p in (ROOT/'parents').glob('*.json.gz')} == {paths(k).name for k in ids},
              'parent file set mismatch')
        check({p.name for p in (ROOT/'resolved').glob('*.json')} == {done(k).name for k in ids},
              'unsealed, missing or unknown scenarios')
    rows, controls, floor = [], [], []
    expected_files, actual_digests, base = set(), {}, {}
    sealed = 0
    for k in ids:
        pp, marker = paths(k), done(k)
        if partial and not pp.exists():
            continue
        parent = unpack(pp)
        check(parent['run'] == ident and parent['k'] == k, 'parent identity drift')
        a = parent['base']
        verify_roll(a, k)
        recheck(a)
        saved = ref(k)
        original.equivalence(saved, a)
        check(all(a[name] == saved[name] for name in ('steps','plans','requests','execution')),
              'historical trajectory mismatch')
        base[k] = a['row']
        # The historical seven are the no-trigger subset of all eleven short
        # misses with zero requested w on the 48 s grid. Recompute the old
        # timing gate on the original training requests; do not use 816 s.
        scheduled = a['requests'][4::4]
        if (not base[k]['hit'] and base[k]['dD_km'] < -5 and
                all(q['requested_w'] == 0. for q in scheduled) and
                all(original.neighbor(q['t'], q['continuous_w'], q['action']) is None
                    for q in scheduled)):
            floor.append(k)
        check([e['obs']['t'] for e in parent['events']] == list(TIMES), 'incomplete times')
        manifest = read(marker) if marker.exists() else None
        plans = {}
        for e in parent['events']:
            t = e['obs']['t']
            opts = expected(a, e, t)
            if t == NOOP.get(k):
                opts['noop'] = None
            for label, p in opts.items():
                name = task_code(k,t,label)+'.json.gz'
                check(name not in plans, 'duplicate action path')
                plans[name] = (e,p)
        if manifest is not None:
            sealed += 1
            check(manifest['k'] == k and manifest['run'] == ident and
                  manifest['parent'] == file_sha256(pp) and set(manifest['files']) == set(plans),
                  f'{k} incomplete action manifest')
            actual_digests[str(k)] = file_sha256(marker)
        else:
            check(partial, 'missing resolution receipt')
        expected_files.update(plans)
        for name, (e,p) in plans.items():
            path = ROOT/'tails'/name
            if partial and manifest is None and not path.exists():
                continue
            if manifest is not None:
                check(manifest['files'][name] == file_sha256(path), 'bad tail digest '+name)
            z = unpack(path)
            validate(z, parent, e, p)
            check(z['flight']['cl0'] == a['cl0'], 'different initial CL')
            if p is None:
                recheck(z['flight'], 'noop')
                check(all(a[key] == z['flight'][key] for key in ('execution','requests','plans')),
                      'no-op controller drift')
                controls.append(dict(k=k,t=z['t'],transition=e['obs']['under_transition'],equivalent=True))
            else:
                rows.append(pair_row(k,a,z,p))
        if not partial and len(base)%12 == 0:
            print('verified',len(base),'scenarios',len(rows),'counterfactuals',flush=True)

    overall = stats(rows)
    if partial:
        print('PARTIAL, no results written. Available files only, not an estimate of the full cohort.')
        print(dict(parents=len(base), sealed=sealed, noops=controls, available=overall))
        return
    check(expected_files == {p.name for p in (ROOT/'tails').glob('*.json.gz')}, 'extra or missing tail files')
    check(Counter(r['t'] for r in rows) == EXPECTED_N, 'independent time counts disagree')
    check(len(controls) == 3 and sealed == len(base) == 120 and set(floor) == FLOOR, 'incomplete audit')
    group_rows = []
    for cols in (['t'], ['tag'], ['base_hit'], ['t','tag'], ['t','tag','base_hit']):
        for values, cases in sorted(grouping(rows, cols).items()):
            labels = dict(t='', tag='', base_hit='')
            labels.update(zip(cols, values))
            group_rows.append(dict(group='_'.join(cols), **labels, **stats(cases)))
    best_rows, fixed, potential = summarise(rows, base)
    edges = [r for r in rows if r['k'] in floor and r['t']==804 and r['tag']=='edge']
    check({r['k'] for r in edges} == FLOOR and all(r['dw'] == -1 and r['parent_action']%6 == 1 for r in edges),
          'seven former floor cases do not all have the designated 804 s intervention')
    check(potential['base_hits'] == 95 and sum(r['failed'] for r in base.values()) == 0, 'different v15 baseline')
    tables = {
        'pair_audit.csv': rows, 'pair_audit_groups.csv': group_rows,
        'pair_audit_best.csv': best_rows, 'pair_audit_fixed.csv': fixed, 'pair_audit_edge804.csv': edges,
    }
    for name, lines in tables.items():
        path = ROOT/name
        b = as_csv(lines)
        if path.exists():
            check(path.read_bytes() == b, 'refusing different existing report '+name)
        else:
            with path.open('xb') as stream:
                stream.write(b)
    result = dict(
        schema='joint17.fit_pair_audit/1', run=ident, script=file_sha256(HERE/'audit_pairs.py'),
        receipts=digest(actual_digests), policy=PARENT_SHA, sealed=sealed, files=len(expected_files),
        noops=controls, overall=overall, by_time={str(t): stats([r for r in rows if r['t']==t]) for t in TIMES},
        by_action={tag:stats(lines) for (tag,), lines in grouping(rows,['tag']).items()},
        by_parent_hit={str(hit):stats(lines) for (hit,),lines in grouping(rows,['base_hit']).items()},
        outcomes=Counter(r['category'] for r in rows), potential=potential, fixed=fixed,
        floor804=dict(ids=sorted(floor), **stats(edges)),
        tables={name:file_sha256(ROOT/name) for name in tables},
        notes=[
            'Only original fit scenarios and actual paired suffixes. No result is a held-out policy estimate.',
            'potential is post hoc parent-or-one-action per case, never a sum over checkpoints.',
            'fixed is the named t and tag once per scenario if available, otherwise keep the parent.',
            'Counts of gains/losses in grouped statistics count actions; multiple rows can share a parent.',
            'Execution differences cover jointly committed 3 s steps within the intervention window.',
            'delta_D and delta_V only compare complete endpoints. Failures remain in G and hit denominators.',
            'r is the dynamic-pressure reference ratio. r+ does not mean higher CL.',
            'floor804 is the seven short misses with no previous threshold trigger and all zero w on the correction grid.',
            'Fingerprint linkage is verified against the parent receipt. Hidden state was checked in memory by the collector.',
        ])
    save(ROOT/'pair_audit.json', result)
    print(dict(sealed=sealed, controls=controls, overall=overall, potential=potential, floor804=stats(edges)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true', help='Only inspect available rows. Write nothing.')
    run(parser.parse_args().partial)
