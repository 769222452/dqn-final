"""Plan-level (temporally abstract) decisions: offline feasibility diagnosis (README_V4C.md, v4e). No retraining.

  python -m target_rl.offline_plan labels --workers 4    # plan branches on the 32 training cases (resumable)
  python -m target_rl.offline_plan learn  --workers 4    # case-held-out plan selection: classical rules vs networks
  python -m target_rl.offline_plan deploy --workers 4    # small closed-loop check on the 32 held-out acceptance cases

Division of work. The lower level is unchanged: the start rule (policy stage 'pfb') decides every 12 s in closed loop on the
certified chain (protection loop, morph transitions, disturbance and model mismatch as in v4e). A plan is a set of its
parameters with a task meaning, held from the plan decision until the end of the flight (or until the next plan decision
in the deployed policy):
  aim_D_km   range aim bias: the rule steers the predicted range to target + aim (offsets the bias of the nominal
             prediction under mismatch); -5, 0, +5, +10 km
  brake      (t_brake, v_brake): from when, and above which predicted excess end speed, the rule commands the brake
             morph level; (1000 s, 25 m/s) = start rule, (800, 25), (800, 0), (600, 0)
16 plans, plan 0-index BASE = the start rule. Plan decisions at 0, 300, 600, 900 s.

Labels (mode C, as v4e): at each plan time the start rule has flown the prefix; each plan is then flown to the end, the
base plan included (checks that the base branch reproduces the start rule's flight). The candidate set is all 16 plans at
every state, so labels and deployable candidates coincide.

At t = 0 a plan choice is a whole-flight policy (one decision per flight): the per-state return there IS the closed-loop
return. At 300-900 s a branch is one plan change with the start rule's prefix; branch returns of different states of a
flight are never added up as a policy return. The deploy stage flies the replanning policies in closed loop.
"""
import argparse
import json
import math
import os

import numpy as np

from . import config
from .offline import out_dir, smooth_return
from .util import load_json, save_json

AIMS = (-5., 0., 5., 10.)
BRAKES = ((1000., 25.), (800., 25.), (800., 0.), (600., 0.))
PLANS = [dict(aim_D_km=a, t_brake=tb, v_brake=vb) for a in AIMS for tb, vb in BRAKES]
BASE = PLANS.index(dict(aim_D_km=0., t_brake=1000., v_brake=25.))
PLAN_TIMES = (0., 300., 600., 900.)
MARGINS = (0., .02, .05, .1, .2, .3, .5, math.inf)


def plan_chain(k):
    cfg = config.load()
    st = dict(kind='pfb', morph=True, **cfg['start_rule'])
    st.update(PLANS[k])
    return [st]


def plan_name(k):
    p = PLANS[k]
    return f"aim{p['aim_D_km']:+.0f}/tb{p['t_brake']:.0f}/vb{p['v_brake']:.0f}"


def inputs():
    from .policy import BASE as B, EXTRA, GUIDE, PRED, input_index
    return input_index(B+EXTRA+GUIDE+PRED)        # EXTRA: density ratio, q, lift/drag estimates (mismatch information)


# ----------------------------------------------------------------------------------------------- flights (workers)
def label_job(kw):
    from .train import end_info, fly, make_env
    sc, tg = kw['case']
    env = make_env(sc, tg, True)
    fly(env, plan_chain(BASE), until=kw['t'])
    if env.done:
        return dict(rows=[])
    f = env.features(extra=True)
    rows = []
    for k in range(len(PLANS)):
        b = fly(env.fork(), plan_chain(k))
        rows.append(dict(case=kw['case_id'], t=kw['t'], plan=k, features=f, **end_info(b)))
    return dict(rows=rows)


def deploy_job(kw):
    """Closed-loop flight of a plan policy: at each plan time the selector picks the plan held until the next one."""
    from .train import fly, make_env
    sc, tg = kw['case']
    env = make_env(sc, tg, True)
    chosen = []
    for j, t in enumerate(PLAN_TIMES):
        if env.done:
            break
        k = select(kw['selector'], np.asarray(env.features(extra=True), float), t)
        chosen.append(int(k))
        nxt = PLAN_TIMES[j+1] if j+1 < len(PLAN_TIMES) else None
        fly(env, plan_chain(k), until=nxt)
    s = env.summary()
    return dict(case=kw['case_id'], policy=kw['name'], plans=chosen, G=s['G'], hit=s['hit'], feasible=s['feasible'],
                reason=s['reason'], dD=s['dD_km'], dV=s['dV_mps'], min_margin=s['min_margin'])


# ----------------------------------------------------------------------------------------------- selectors
def select(sel, f, t):
    """Plan index chosen by a fitted selector (plain dict, picklable) for the full feature vector f at plan time t."""
    if sel['kind'] == 'base':
        return BASE
    if sel['kind'] == 'const':          # as scores(): the training-mean gain of the constant plan must exceed the margin
        key = str(int(t))
        return int(sel['plan'][key]) if sel['gain'].get(key, 0.) > sel['margin'] else BASE
    x = (f[sel['inputs']]-np.asarray(sel['mu']))/np.asarray(sel['sd'])
    if sel['kind'] == 'ridge':
        score = x@np.asarray(sel['coef'])+np.asarray(sel['intercept'])
    else:
        from .ensemble import as_arrays, mlp_forward
        out = np.array([mlp_forward(m, x[None])[0] for m in as_arrays(sel['members'])])/sel['scale']
        score = out.mean(0)-out.std(0)
    score = score-score[BASE]
    k = int(np.argmax(score))
    return k if score[k] > sel['margin'] else BASE


# ----------------------------------------------------------------------------------------------- data
def build(rows):
    states = {}
    for r in rows:
        st = states.setdefault((r['case'], r['t']), dict(f=r['features'], br={}))
        st['br'][r['plan']] = r
    keys = sorted(k for k, s in states.items() if len(s['br']) == len(PLANS))
    n, P = len(keys), len(PLANS)
    d = dict(keys=keys, X=np.array([states[k]['f'] for k in keys], float), groups=np.array([k[0] for k in keys]),
             t=np.array([k[1] for k in keys], float))
    for name in ('G', 'S', 'D', 'V'):
        d[name] = np.zeros((n, P))
    d['fail'] = np.zeros((n, P), bool)
    d['reason'] = np.empty((n, P), object)
    for i, k in enumerate(keys):
        for p, r in states[k]['br'].items():
            d['G'][i, p], d['D'][i, p], d['V'][i, p] = r['G_end'], r['dD'], r['dV']
            d['S'][i, p] = smooth_return(r['dD'], r['dV'], r['failed'])
            d['fail'][i, p], d['reason'][i, p] = r['failed'], r['reason']
    return d


def adv(d, target):
    Y = d[target]
    return Y-Y[:, [BASE]]


# ----------------------------------------------------------------------------------------------- fitting
def standardise(X, rows):
    mu = X[rows].mean(0)
    sd = X[rows].std(0)
    sd[sd < 1e-9] = 1.
    return mu, sd


def fit_const(d, rows, target):
    A = adv(d, target)
    plan = {}
    for t in PLAN_TIMES:
        r = rows[d['t'][rows] == t]
        m = A[r].mean(0) if len(r) else np.zeros(len(PLANS))
        plan[str(int(t))] = int(np.argmax(m))
    return dict(kind='const', plan=plan, gain={str(int(t)): float(A[rows[d['t'][rows] == t]].mean(0).max())
                                               for t in PLAN_TIMES if (d['t'][rows] == t).any()})


def fit_ridge(d, rows, target, alpha=3.):
    from sklearn.linear_model import Ridge
    inp = inputs()
    mu, sd = standardise(d['X'][:, inp], rows)
    Xs = (d['X'][rows][:, inp]-mu)/sd
    m = Ridge(alpha=alpha).fit(Xs, adv(d, target)[rows])
    return dict(kind='ridge', inputs=inp, mu=mu.tolist(), sd=sd.tolist(), coef=m.coef_.T.tolist(),
                intercept=m.intercept_.tolist())


def mlp_jobs(d, rows, target, rng):
    from .ensemble import MEMBERS
    inp = inputs()
    mu, sd = standardise(d['X'][:, inp], rows)
    Xs = (d['X'][:, inp]-mu)/sd
    A = adv(d, target)
    nb = np.ones_like(A, bool)
    nb[:, BASE] = False
    scale = 1./max(float(A[rows][nb[rows]].std()), 1e-9)
    M = np.ones_like(A, bool)
    sizes = (len(inp),)+tuple(config.load()['training']['hidden'])+(len(PLANS),)
    jobs = []
    for _ in range(MEMBERS):
        boot = rng.choice(rows, len(rows))
        oob = np.setdiff1d(rows, np.unique(boot))
        jobs.append(('fit_member', dict(X=Xs[boot], A=A[boot]*scale, M=M[boot], Xo=Xs[oob], Ao=A[oob]*scale, Mo=M[oob],
                                        seed=int(rng.integers(1 << 30)), sizes=sizes, Wt=M[boot].astype(float),
                                        Wo=M[oob].astype(float))))
    meta = dict(kind='mlp', inputs=inp, mu=mu.tolist(), sd=sd.tolist(), scale=scale)
    return jobs, meta


FAMILIES = ('const', 'ridge', 'mlp')
TARGETS = ('G', 'S')


def fit_all(d, rows, rng, workers):
    """{(family, target): selector without margin}."""
    from .parallel import pool_map
    out, jobs, metas = {}, [], []
    for tg in TARGETS:
        out[('const', tg)] = fit_const(d, rows, tg)
        out[('ridge', tg)] = fit_ridge(d, rows, tg)
        j, meta = mlp_jobs(d, rows, tg, rng)
        jobs += j
        metas.append((tg, meta, len(j)))
    res = pool_map(jobs, workers)
    k = 0
    for tg, meta, n in metas:
        out[('mlp', tg)] = dict(meta, members=[p for p, _ in res[k:k+n]])
        k += n
    return out


def scores(sel, d, rows):
    """Score of each plan relative to the base (selector's own units) for the states rows."""
    if sel['kind'] == 'const':
        S = np.full((len(rows), len(PLANS)), -np.inf)
        for r, i in enumerate(rows):
            S[r, BASE] = 0.
            S[r, sel['plan'][str(int(d['t'][i]))]] = max(sel['gain'].get(str(int(d['t'][i])), 0.), 0.)
        return S
    X = (d['X'][rows][:, sel['inputs']]-np.asarray(sel['mu']))/np.asarray(sel['sd'])
    if sel['kind'] == 'ridge':
        S = X@np.asarray(sel['coef'])+np.asarray(sel['intercept'])
    else:
        from .ensemble import as_arrays, mlp_forward
        out = np.array([mlp_forward(m, X) for m in as_arrays(sel['members'])])/sel['scale']
        S = out.mean(0)-out.std(0)
    return S-S[:, [BASE]]


def choose(S, margin):
    k = S.argmax(1)
    return np.where(S[np.arange(len(S)), k] > margin, k, BASE)


def pick_margin(d, rows, S):
    A = adv(d, 'G')
    best = None
    for m in MARGINS:
        s = float(A[rows, choose(S, m)].sum())
        if best is None or s >= best[0]-1e-12:
            best = (s, m)
    return best[1]


def fold_of(groups, folds, rng):
    uniq = np.array(sorted(set(groups)))
    perm = rng.permutation(uniq)
    f = {g: i % folds for i, g in enumerate(perm)}
    return np.array([f[g] for g in groups])


def cv_select(d, rows, rng, workers, inner=3):
    """Fit every (family, target) on rows with its margin from an inner CV by case on rows."""
    fi = fold_of(d['groups'][rows], inner, rng)
    oof = {}
    for j in range(inner):
        itr, ite = rows[fi != j], rows[fi == j]
        sels = fit_all(d, itr, rng, workers)
        for key, sel in sels.items():
            oof.setdefault(key, np.zeros((len(rows), len(PLANS))))[fi == j] = scores(sel, d, ite)
    sels = fit_all(d, rows, rng, workers)
    for key in sels:
        sels[key]['margin'] = pick_margin(d, rows, oof[key])
    return sels


# ----------------------------------------------------------------------------------------------- metrics
def metrics(d, rows, ch):
    A = adv(d, 'G')[rows]
    a = A[np.arange(len(rows)), ch]
    best = np.maximum(A.max(1), 0.)
    hit0 = d['G'][rows, BASE] >= 1.-1e-9
    hit1 = d['G'][rows, ch] >= 1.-1e-9
    sw = ch != BASE
    out = dict(states=int(len(rows)), switches=int(sw.sum()), positive=int((a[sw] > 1e-6).sum()),
               negative=int((a[sw] < -1e-6).sum()), mean_adv=float(a.mean()), hits_base=int(hit0.sum()),
               hits=int(hit1.sum()), hits_gained=int((hit1 & ~hit0).sum()), hits_lost=int((hit0 & ~hit1).sum()),
               fails=int(d['fail'][rows, ch].sum()), regret_mean=float((best-a).mean()),
               recovery=float(a.sum()/best.sum()) if best.sum() > 0 else None)
    return out


def headroom(d):
    """Improvement space and distinctness of the plans, per plan time."""
    A = adv(d, 'G')
    out = {}
    for t in PLAN_TIMES:
        r = np.where(d['t'] == t)[0]
        if not len(r):
            continue
        a = A[r]
        out[str(int(t))] = dict(
            states=int(len(r)), base_hits=int((d['G'][r, BASE] >= 1-1e-9).sum()), base_mean_G=float(d['G'][r, BASE].mean()),
            oracle_hits=int((d['G'][r].max(1) >= 1-1e-9).sum()), oracle_mean_G=float(d['G'][r].max(1).mean()),
            best_constant_plan_in_hindsight=plan_name(int(a.mean(0).argmax())),
            best_constant_mean_G=float(d['G'][r, int(a.mean(0).argmax())].mean()),
            best_constant_hits=int((d['G'][r, int(a.mean(0).argmax())] >= 1-1e-9).sum()),
            states_with_gain_over_0_1=int((a.max(1) > .1).sum()),
            plan_spread_dD_km=float(np.median(d['D'][r].std(1))), plan_spread_dV_mps=float(np.median(d['V'][r].std(1))),
            fails=int(d['fail'][r].sum()), fail_reasons=sorted({str(x) for x in d['reason'][r][d['fail'][r]]}),
            per_plan_mean_adv={plan_name(k): float(a[:, k].mean()) for k in range(len(PLANS))},
            per_plan_positive_frac={plan_name(k): float((a[:, k] > 1e-6).mean()) for k in range(len(PLANS))})
    return out


# ----------------------------------------------------------------------------------------------- stages
def labels_path():
    return out_dir()/'plan_labels.jsonl'


def read_rows():
    p = labels_path()
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def stage_labels(workers):
    from .parallel import pool_imap
    from .region import training_cases
    done = {(r['case'], r['t']) for r in read_rows()}
    cs = training_cases()
    jobs = [('offline_plan_label', dict(case=cs[c], case_id=c, t=t)) for t in PLAN_TIMES for c in range(len(cs))
            if (c, t) not in done]
    print(f'plan labels: {len(jobs)} states x {len(PLANS)} plans', flush=True)
    with labels_path().open('a') as fh:
        for n, r in enumerate(pool_imap(jobs, workers)):
            if 'error' in r:
                raise RuntimeError(r['error'])
            for row in r['rows']:
                fh.write(json.dumps(row)+'\n')
            fh.flush()
            print(f'  state {n+1}/{len(jobs)}', flush=True)


def stage_learn(workers, seeds=(0, 1, 2, 3, 4), folds=4):
    d = build(read_rows())
    pi0 = load_json(out_dir()/'pi0.json')['flights']
    t0 = [i for i in range(len(d['keys'])) if d['t'][i] == 0.]
    repro = max(abs(d['G'][i, BASE]-pi0[d['keys'][i][0]]['G']) for i in t0) if t0 else None
    rep = dict(states=len(d['keys']), plans=[plan_name(k) for k in range(len(PLANS))], base=plan_name(BASE),
               base_branch_vs_recorded_start_rule_max_abs_G=repro, headroom=headroom(d), seeds={})
    print(json.dumps(dict(states=rep['states'], repro=repro)), flush=True)
    for tt, h in rep['headroom'].items():
        print(f"  t={tt}: base hits {h['base_hits']}/{h['states']} meanG {h['base_mean_G']:+.3f} | oracle hits {h['oracle_hits']} "
              f"meanG {h['oracle_mean_G']:+.3f} | hindsight-constant {h['best_constant_plan_in_hindsight']} hits "
              f"{h['best_constant_hits']} meanG {h['best_constant_mean_G']:+.3f} | spread dD {h['plan_spread_dD_km']:.1f} km "
              f"dV {h['plan_spread_dV_mps']:.1f} m/s | fails {h['fails']}", flush=True)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        fo = fold_of(d['groups'], folds, rng)
        ch = {}
        for k in range(folds):
            trn, te = np.where(fo != k)[0], np.where(fo == k)[0]
            sels = cv_select(d, trn, rng, workers)
            for key, sel in sels.items():
                ch.setdefault(key, np.full(len(d['keys']), BASE))[te] = choose(scores(sel, d, te), sel['margin'])
            print(f'  seed {seed} fold {k+1}/{folds}', flush=True)
        res = {}
        for (fam, tg), c in ch.items():
            all_rows = np.arange(len(d['keys']))
            res[f'{fam}|{tg}'] = dict(all=metrics(d, all_rows, c[all_rows]),
                                      **{f't{int(t)}': metrics(d, np.where(d['t'] == t)[0], c[d['t'] == t])
                                         for t in PLAN_TIMES if (d['t'] == t).any()})
        rep['seeds'][str(seed)] = res
        for key, v in res.items():
            a, z = v['all'], v.get('t0', {})
            print(f"  seed {seed} {key:8s} sw {a['switches']:3d} +{a['positive']}/-{a['negative']} meanAdv {a['mean_adv']:+.3f} "
                  f"hits +{a['hits_gained']}/-{a['hits_lost']} fails {a['fails']} recov {a['recovery']} | t0 meanAdv "
                  f"{z.get('mean_adv', float('nan')):+.3f} hits {z.get('hits')}/{z.get('states')} (base {z.get('hits_base')})",
                  flush=True)
        save_json(out_dir()/'plan_learn.json', rep)
    return rep


def stage_deploy(workers, seed=0):
    """Fit the selectors on all training-case labels (margins by inner CV on the training cases), then fly the 32 held-out
    acceptance cases in closed loop: start rule, best constant plan, and the replanning selectors. The family target
    (G or smooth) is the one with the larger mean cross-validated advantage over the seeds (plan_learn.json)."""
    from .parallel import pool_map
    from .region import v2_cases
    d = build(read_rows())
    rep = load_json(out_dir()/'plan_learn.json')
    pick = {}
    for fam in FAMILIES:
        vals = {tg: np.mean([rep['seeds'][s][f'{fam}|{tg}']['all']['mean_adv'] for s in rep['seeds']]) for tg in TARGETS}
        pick[fam] = max(vals, key=vals.get)
    rng = np.random.default_rng(seed)
    sels = cv_select(d, np.arange(len(d['keys'])), rng, workers, inner=4)
    policies = dict(start_rule=dict(kind='base'))
    for fam in FAMILIES:
        policies[f'{fam}|{pick[fam]}'] = sels[(fam, pick[fam])]
    cs = v2_cases('accept')
    path = out_dir()/'plan_deploy.jsonl'
    done = set()
    if path.exists():
        done = {(r['policy'], r['case']) for r in map(json.loads, path.read_text().splitlines())}
    jobs = [('offline_plan_deploy', dict(case=cs[c], case_id=c, name=name, selector=sel))
            for name, sel in policies.items() for c in range(len(cs)) if (name, c) not in done]
    print(f'deploy: {len(jobs)} flights; families {pick}; margins '
          f"{ {k: v.get('margin') for k, v in policies.items()} }", flush=True)
    with path.open('a') as fh:
        for r in pool_map(jobs, workers):
            fh.write(json.dumps(r)+'\n')
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    keep = lambda kk, vv: ('never' if kk == 'margin' and not math.isfinite(vv) else vv)
    out = dict(cases=len(cs), families=pick,
               selectors={k: {kk: keep(kk, vv) for kk, vv in v.items() if kk not in ('members', 'coef', 'intercept', 'mu', 'sd', 'inputs')}
                          for k, v in policies.items()}, policies={})
    by = {}
    for r in rows:
        by.setdefault(r['policy'], {})[r['case']] = r
    base = by.get('start_rule', {})
    brng = np.random.default_rng(12345)
    for name, rs in by.items():
        G = np.array([rs[c]['G'] for c in sorted(rs)])
        diff = np.array([rs[c]['G']-base[c]['G'] for c in sorted(rs) if c in base])
        boots = [brng.choice(diff, len(diff)).mean() for _ in range(5000)] if len(diff) else [0.]
        out['policies'][name] = dict(flights=len(rs), hits=int(sum(r['hit'] for r in rs.values())), mean_G=float(G.mean()),
                                     fails=int(sum(not r['feasible'] for r in rs.values())),
                                     fail_reasons=sorted({r['reason'] for r in rs.values() if not r['feasible']}),
                                     mean_diff_vs_start_rule=float(diff.mean()) if len(diff) else None,
                                     ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                     plan_switches=int(sum(sum(p != BASE for p in r['plans']) for r in rs.values())))
        print(f"  {name:12s} hits {out['policies'][name]['hits']}/{len(rs)} meanG {G.mean():+.3f} fails "
              f"{out['policies'][name]['fails']} diff {out['policies'][name]['mean_diff_vs_start_rule']} CI {out['policies'][name]['ci95']}",
              flush=True)
    save_json(out_dir()/'plan_deploy.json', out)
    return out


def main(argv=None):
    import sys
    actual = list(sys.argv[1:] if argv is None else argv)
    if actual and actual[0] == 'formal':
        from .plan_experiment import main as formal_main
        return formal_main(actual[1:])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=('labels', 'learn', 'deploy'))
    p.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    a = p.parse_args(argv)
    {'labels': stage_labels, 'learn': stage_learn, 'deploy': stage_deploy}[a.stage](a.workers)


if __name__ == '__main__':
    main()
