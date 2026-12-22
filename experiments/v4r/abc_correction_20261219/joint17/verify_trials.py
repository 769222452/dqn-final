"""Read-only evidence checks for the two joint17 trial drivers.

Run python -B -m joint17.verify_trials after both panels of both drivers
are complete. --hold-only checks just the primary 40-case archive in advance.
No simulator, fit, policy selection, or report writer is called here.
"""
import argparse
import csv
import math
from collections import Counter

from . import evaluate, control_evaluation
from .audit_pairs import (CFG, RDELTA, close, expected, field, inputs,
                          nearest, primitive)
from .learner import reload_model
from .protocol import (CASES, CL, HERE, PARENT_SHA, ROOT, RULE, TIMES, W,
                       c, ca, check, digest, file_sha256, identity, keys, np,
                       model, read, unpack)


def verify_outcome(d):
    """Recalculate reward, and check the certified execution evidence."""
    r = d['row']
    cfg = CFG['reward']
    if r['failed']:
        g = cfg['violation']
    elif r['hit']:
        g = cfg['hit_bonus']
    else:
        err = math.hypot(r['dD_km']/CFG['hit']['range_km'],
                         r['dV_mps']/CFG['hit']['speed_mps'])
        g = -min(.5*math.log2(max(err, 1.)), cfg['miss_cap'])
    stats = r['evidence_stats']
    check(close(g, r['G']) and not stats['oracle_attempts']
          and not stats['oracle_accepted'], 'reward or OCP mismatch')
    last, count = -100., 0
    for e in d['execution']:
        if e['switches'] != count:
            check(e['switches'] == count+1 and e['t'] >= last+8, 'transition lock')
            last, count = e['t'], e['switches']
    check(count == r['n_switches'], 'incorrect switch count')


def verify_prefix(ref, d, pick):
    # The archive may have been produced on a different numerical platform.
    # Keep all discrete comparisons exact and bound absolute round-off separately.
    n = pick['start']//12 if pick is not None else len(d['requests'])
    end = 4*n
    check(ref['execution'][:end] == d['execution'][:end], 'execution prefix mismatch')
    x = np.asarray([r[1:12] for r in ref['steps'][:end]])
    y = np.asarray([r[1:12] for r in d['steps'][:end]])
    check(x.shape == y.shape and np.max(np.abs(x-y)) < 1e-5, 'state prefix mismatch')
    j = n + int(pick is not None)
    for a, b in zip(ref['requests'][:j], d['requests'][:j], strict=True):
        check(a['action'] == b.get('base_action', b['action']), 'original action drift')
        for key in ('continuous_cl', 'continuous_w', 'retained', 'capped'):
            check(np.allclose(a[key], b[key], rtol=0., atol=1e-8), 'prefix '+key)
    # Unclipped first requests recover the initial CL without recomputing the
    # nominal range map (which itself runs nominal flights).
    lo, hi = CFG['actions']['cl_clip']
    cl = ref['steps'][0][6]
    check(lo < cl < hi and close(cl-ref['requests'][0]['delta_cl'], d['cl0']),
          'initial CL is not uniquely verified')


def verify_commands(d, pick, counts):
    """Check every request from recorded state, including the intervention tail."""
    check(d['row']['method'] == 'candidate' and d['policy'] == PARENT_SHA,
          'unexpected trial role')
    for j, q in enumerate(d['requests']):
        t = 12*j
        x, cl, rho, pressure = inputs(d, j)
        lim = (1-ca.Q)*rho
        phase = int(t >= 400) + int(t >= 800)
        stamp, u = d['plans'][j//4]
        check(stamp == 48*(j//4) and q['retained'] == u, 'plan clock')
        check(all(close(min(v, lim), s) for v, s in
                  zip(u[:3], q['capped'][:3], strict=True)), 'original cap')
        iw = nearest(u[3+phase], W)
        cont, base = primitive(x, cl, pressure, min(u[phase], lim), iw)
        check(close(q['continuous_cl'], cont) and q['continuous_w'] == u[3+phase],
              'original CL or w')
        active = pick is not None and pick['start'] <= t < pick['end']
        if active:
            cap = min(pick['r'], lim)
            iw2 = iw+pick['dw']
            check(0 <= iw2 < len(W) and abs(iw2-iw) <= 1, 'illegal w step')
            cont, actual = primitive(x, cl, pressure, cap, iw2)
            check(q['intervention'] == pick['tag'] and q['base_action'] == base
                  and q['base_dcl'] == CL[base//6] and q['base_w'] == W[iw]
                  and close(q['executed_capped_r'], cap)
                  and close(q['executed_cont_cl'], cont), 'temporary cap or CL')
            counts['active_requests'] += 1
            counts['clipped_active'] += int(cap < pick['r']-1e-12)
            counts['changed_active'] += int(actual != base)
        else:
            check(not any(k in q for k in ('intervention', 'base_action', 'base_dcl',
                  'base_w', 'executed_cont_cl', 'executed_capped_r')), 'stray override')
            actual = base
        check(q['action'] == actual and q['requested_w'] == W[actual%6]
              and q['delta_cl'] == CL[actual//6], 'wrong applied action')
        counts['requests'] += 1
    counts['steps'] += len(d['execution'])


def verify_events(z, counts):
    """Re-enumerate every allowed option at every pre-intervention checkpoint."""
    d, pick = z['flight'], z['chosen']
    reqs = list(d['requests'])
    if pick:
        j = pick['start']//12
        q = reqs[j]
        # The actor stored its original command alongside the executed one.
        # verify_commands checked these three original values independently.
        reqs[j] = dict(q, action=q['base_action'], delta_cl=q['base_dcl'],
                       requested_w=q['base_w'])
    pre = dict(d, requests=reqs)
    checkpoints = [t for t in TIMES if t <= reqs[-1]['t'] and
                   (pick is None or t <= pick['start'])]
    check([r['t'] for r in z['events']] == checkpoints, 'missing checkpoint')
    seen = {}
    for event in z['events']:
        e, t = event['state'], event['t']
        j = t//12
        # expected() requires a syntactically valid digest. Evaluation drivers
        # do not log training snapshots. Bind the local check to this actual
        # archive prefix only; this is not a simulator snapshot verification.
        stamp = digest([z['k'], t, d['steps'][4*j-1], reqs[j], d['plans'][j//4]])
        actions = expected(pre, dict(e, fingerprint=stamp), t)
        check(set(actions) == set(event['scores']), 'incomplete scoring')
        x = d['steps'][4*j-1][2:6]
        target = CASES[z['k']]['target']
        prior_rho = field(z['k'])(d['steps'][4*j-5][5])
        b = e['obs']['onboard']
        distance = (x[3]-c.core(False)['x0'][3])/1000.
        observed = {0: (x[0]-40000)/1e4, 1: (x[1]-2400)/800, 2: x[2]/.1,
                    4: (target['range_km']-distance)/1000.,
                    5: (x[1]-target['speed_mps'])/500., 10: (prior_rho-1)/.1,
                    11: target['range_km']/1000., 12: target['speed_mps']/1000.}
        check(all(close(b[i], v) for i, v in observed.items()) and b[18] in (0., 1.)
              and math.isfinite(e['obs']['estimate_scale']), 'observation mismatch')
        counts['events'] += 1
        counts['options'] += len(actions)
        seen[t] = digest(dict(state=e, scores=event['scores']))
    return seen


def verify_summary(stat, before, after, ids, rows):
    paired = evaluate.compare(before, after, ids)
    n = paired['gains']+paired['losses']
    m = min(paired['gains'], paired['losses'])
    p = min(1., 2*sum(math.comb(n, j) for j in range(m+1))/2**n)
    delta = np.asarray([[int(after[k]['hit'])-int(before[k]['hit']),
                         after[k]['G']-before[k]['G']] for k in ids])
    rng = np.random.default_rng(RULE['bootstrap'])
    draws = rng.integers(0, len(ids), size=(20000, len(ids)))
    ci = np.quantile(delta[draws].mean(axis=1), [.025, .975], axis=0).T
    paired.update(base=c.summary([before[k] for k in ids]),
                  candidate=c.summary([after[k] for k in ids]),
                  recovered=[k for k, v in zip(ids, delta[:, 0]) if v > 0],
                  lost=[k for k, v in zip(ids, delta[:, 0]) if v < 0],
                  positive=int(sum(delta[:, 1] > 1e-8)), negative=int(sum(delta[:, 1] < -1e-8)),
                  interventions=sum(r['tag'] != 'keep' for r in rows),
                  types=dict(Counter(r['tag'] for r in rows)), mcnemar_exact=p, ci95=ci.tolist())
    for name, value in paired.items():
        check(stat[name] == value, 'summary mismatch '+name)


def panel(split, refs, direct=False, primary=None):
    driver = control_evaluation if direct else evaluate
    name = ('control_' if direct else '')+split
    ids = keys(split)
    folder = ROOT/name
    stat = read(ROOT/(name+'_report.json'))
    check(stat['frozen'] == reload_model()[0] and stat['n'] == len(ids)
          and set(stat['files']) == set(map(str, ids)), 'wrong panel or model')
    if direct:
        check(stat['diagnostic_only'] is True and stat['design'] == digest(driver.sealed()),
              'control design not sealed')
    else:
        check('diagnostic_only' not in stat and 'design' not in stat, 'unexpected main report')
    check({p.name for p in folder.glob('*.json.gz')} == {f'{k}.json.gz' for k in ids},
          'trial file denominator')
    code = file_sha256(HERE/('control_evaluation.py' if direct else 'evaluate.py'))
    rows, before, after, observations = [], {}, {}, {}
    counts = Counter()
    for k in ids:
        try:
            path = folder/f'{k}.json.gz'
            check(file_sha256(path) == stat['files'][str(k)], 'archive SHA-256')
            z = unpack(path)
            check(z['driver'] == code and z['enabled'] is True and z['split'] == split,
                  'wrong driver or panel')
            d = z['flight']
            a = refs[k]
            rows.append(driver.paired(k, a, z))
            verify_outcome(d)
            verify_prefix(a, d, z['chosen'])
            verify_commands(d, z['chosen'], counts)
            observations[k] = verify_events(z, counts)
            if primary is not None:
                shared = set(primary[k]).intersection(observations[k])
                check(len(shared) == min(len(primary[k]), len(observations[k]))
                      and all(primary[k][t] == observations[k][t] for t in shared),
                      'different scores or observations before policy divergence')
                counts['common_events'] += len(shared)
            before[k], after[k] = a['row'], d['row']
        except Exception as exc:
            raise ValueError(f'{name} case {k}: {exc}') from exc
    verify_summary(stat, before, after, ids, rows)
    with (ROOT/(name+'_pairs.csv')).open(encoding='utf-8-sig', newline='') as f:
        exported = list(csv.DictReader(f))
    check(exported == [{k: '' if v is None else str(v) for k, v in r.items()} for r in rows],
          'paired CSV mismatch')
    print(f"PASS {name} pairs={len(ids)} SHA256={len(ids)} "
          f"interventions={stat['interventions']} events={counts['events']} "
          f"options={counts['options']} requests={counts['requests']} steps={counts['steps']} "
          f"active={counts['active_requests']} clipped={counts['clipped_active']} "
          f"changed={counts['changed_active']} "
          + (f"matched_predecision_events={counts['common_events']} " if direct else '')
          + 'CSV=PASS summary=PASS', flush=True)
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hold-only', action='store_true')
    args = parser.parse_args()
    check(len(set(keys('fit')+keys('hold')+keys('dev'))) == 280, 'overlapping panels')
    h, _, rule, qualified = reload_model()
    cfg = read(ROOT/'calibration.json')['nets']
    check(rule == cfg['selected']['rule'] and qualified is cfg['qualified'], 'selection drift')
    check(tuple(model(15)['delta'][:3]) == RDELTA,
          'unexpected plan delta limits')
    for split in (('hold',) if args.hold_only else ('hold', 'dev')):
        refs = evaluate.baseline(split)
        for d in refs.values():
            verify_outcome(d)
        primary = panel(split, refs)
        if not args.hold_only:
            panel(split, refs, direct=True, primary=primary)
    if args.hold_only:
        print('PRELIMINARY primary hold only. Full comparison and release not verified.')
        return
    release = read(ROOT/'release.json')
    check(release == evaluate.release() and release['sha256'] == h
          and release['run'] == identity() and release['test_access'] is False,
          'release mismatch')
    print('PASS primary and diagnostic comparator, 320 paired records on 160 scenarios, '
          f"promotion={release['promotion']}, test_access=False")


if __name__ == '__main__':
    main()
