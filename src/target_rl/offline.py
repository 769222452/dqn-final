"""v4e offline checks before any retraining (README_V4C.md, section v4e). Nothing here changes a policy.

  python -m target_rl.offline base     --workers 4    # pi0 (start rule) on the training cases: recorded flights
  python -m target_rl.offline compare  --workers 4    # A/B/C(+hold) on a small set of states, all CL and w alternatives
  python -m target_rl.offline labels   --workers 4    # branch labels for the learnability check (training.counterfactual)
  python -m target_rl.offline learn                   # case-held-out learnability vs the zero predictor; report

compare: same states, same alternatives, same disturbance field; continuation after the changed decision:
  A increment  replay the recorded actions (a CL increment persists)
  B pulse      replay and restore the recorded absolute CL target (12 s pulse)
  C closed     the start rule flies on in closed loop (standard advantage); its own closed-loop baseline from the same
               state is flown too (reproducibility of the recorded return)
  C48 hold     closed loop, the changed w level held for 4 decisions (48 s): a sustained morph change
w alternatives are identical under A and B (w is absolute; the CL target is unchanged), so B is flown for CL only.
learn: the labels of `labels` (training cases, phase-mixed decision times, every w level, CL alternatives with a distinct
first executed chain CL); 4 folds by case; per fold the training ensemble (5 members) is fitted exactly as in training and
compared with predicting zero advantage, for the hit return G and for a smooth return (no jump at the hit boundary), and
for the physical end changes dD, dV. Decision metrics: at each held-out state the action the model stage would choose
(LCB > margin within the neighbourhood) and its TRUE advantage.
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from . import config, flight as F
from .util import load_json, save_json

MODES = (('increment', 1), ('pulse', 1), ('closed', 1), ('closed', 4))


def out_dir():
    p = config.runs_dir()/'offline'
    p.mkdir(parents=True, exist_ok=True)
    return p


def pi0():
    cfg = config.load()
    return [dict(kind='pfb', morph=True, **cfg['start_rule'])]


def cases():
    from .region import training_cases
    return training_cases()


# --------------------------------------------------------------------------------------------- jobs (worker side)
def compare_job(kw):
    from .policy import alternatives
    from .train import end_info, first_cl, fly, make_env, schedule_dict
    sc, tg = kw['case']
    sched = schedule_dict(kw['schedule'])
    env = make_env(sc, tg, True)
    chain = kw['chain']
    rows = []
    for t_b in kw['times']:
        fly(env, chain, schedule=sched, until=t_b, mode='pulse')
        if env.done:
            break
        f = env.features(extra=True)
        e0 = sched[int(round(t_b))]
        a0 = int(e0[0])
        i0, j0 = F.decode(a0)
        base = fly(env.fork(), chain, mode='closed')                       # closed-loop baseline from this state
        rows.append(dict(case=kw['case_id'], t=t_b, mode='closed_baseline', hold=1, action=a0, base_action=a0,
                         features=f, **end_info(base)))
        cands = alternatives(a0, t_b, 0, True)                               # training.alternatives: full, no dedup
        for mode, hold in MODES:
            for a in cands:
                i, j = F.decode(a)
                if mode == 'pulse' and i == i0:
                    continue          # w branch: identical to increment
                if hold > 1 and i != i0:
                    continue          # hold only for w branches
                b = fly(env.fork(), chain, override=(t_b, a, hold), schedule=sched, mode=mode)
                rows.append(dict(case=kw['case_id'], t=t_b, mode=mode, hold=hold, action=int(a), base_action=a0,
                                 features=f, kind='cl' if i != i0 else 'w', cl_first=first_cl(env, a, True),
                                 cl_first_base=first_cl(env, a0, True), **end_info(b)))
    return dict(rows=rows)


# --------------------------------------------------------------------------------------------- stages
def stage_base(workers):
    from .parallel import pool_map
    path = out_dir()/'pi0.json'
    if path.exists():
        return load_json(path)
    cs = cases()
    res = pool_map([('candidate', dict(case=c, chain=pi0(), morph=True)) for c in cs], workers)
    d = dict(chain=pi0(), flights=[{k: v for k, v in r.items()} for r in res])
    save_json(path, d)
    print(f"pi0 on {len(cs)} training cases: hits {sum(r['hit'] for r in res)}, violations {sum(not r['feasible'] for r in res)}, "
          f"invalid predictions {sum(r.get('n_invalid_predictions', 0) for r in res)} of "
          f"{sum(r.get('n_predictions', 0) for r in res)}", flush=True)
    return d


def compare_times(k):
    """Four states per case: early, middle, before the start rule's braking, end phase; all four prediction ages."""
    return [b+12.*((k+j) % 4) for j, b in enumerate((144., 528., 912., 1104.))]


def stage_compare(workers, n_cases=8):
    from .parallel import pool_imap
    base = stage_base(workers)
    path = out_dir()/'compare.jsonl'
    done = set()
    if path.exists():
        done = {(r['case'], r['t']) for r in map(json.loads, path.read_text().splitlines())}
    cs = cases()
    pick = list(range(0, len(cs), max(1, len(cs)//n_cases)))[:n_cases]
    jobs = [('offline_compare', dict(case=cs[c], case_id=c, chain=base['chain'], times=[t],
                                     schedule=base['flights'][c]['schedule']))
            for c in pick for t in compare_times(c) if (c, t) not in done]
    print(f'compare: {len(jobs)} states to fly', flush=True)
    with path.open('a') as fh:
        for n, r in enumerate(pool_imap(jobs, workers)):
            if 'error' in r:
                raise RuntimeError(r['error'])
            for row in r['rows']:
                fh.write(json.dumps(row)+'\n')
            fh.flush()
            print(f'  state {n+1}/{len(jobs)}', flush=True)


LABEL_STATES, LABEL_STRIDE, LABEL_LATE = 8, 144., 2    # offline budget: 10 states per case (0-1188 s, all four ages)


def label_times(c, visit=0):
    from .train import state_times
    return state_times(visit+c, LABEL_STATES, LABEL_STRIDE, 12., 1200., mix=True, late=LABEL_LATE, key=c)


def stage_labels(workers):
    from .parallel import pool_imap
    base = stage_base(workers)
    path = out_dir()/f"labels_{config.load()['training']['counterfactual']}.jsonl"
    done = set()
    if path.exists():
        done = {(r['case'], r['t']) for r in map(json.loads, path.read_text().splitlines())}
    cs = cases()
    jobs = [('branch', dict(case=cs[c], case_id=c, chain=base['chain'], times=[t], sweep=0,
                            schedule=base['flights'][c]['schedule'], morph=True))
            for c in range(len(cs)) for t in label_times(c) if (c, t) not in done]
    print(f'labels: {len(jobs)} states to fly ({path.name})', flush=True)
    with path.open('a') as fh:
        for n, r in enumerate(pool_imap(jobs, workers)):
            if 'error' in r:
                raise RuntimeError(r['error'])
            for t, a0, f in r['prefix']:
                fh.write(json.dumps(dict(case=jobs[n][1]['case_id'], t=t, prefix=True, action=a0, base_action=a0,
                                         features=f))+'\n')
            for row in r['rows']:
                fh.write(json.dumps(row)+'\n')
            fh.flush()
            if (n+1) % 10 == 0:
                print(f'  state {n+1}/{len(jobs)}', flush=True)


# --------------------------------------------------------------------------------------------- returns
def smooth_return(dD, dV, failed):
    """Smooth return for learning only: -0.5 log2(1 + z^2), z = end error in units of the hit tolerance; no jump at the
    hit boundary (the hit return jumps by > 1 there); a violation -4 as in the hit return."""
    if failed:
        return float(config.load()['reward']['violation'])
    h = config.load()['hit']
    z = math.hypot(dD/h['range_km'], dV/h['speed_mps'])
    return -.5*math.log2(1.+z*z)


# --------------------------------------------------------------------------------------------- analysis
def _read(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def analyse_compare(rows, base):
    """Sign / rank agreement of A, B, C, C48 on the same (state, action)."""
    case_G = {k: f['G'] for k, f in enumerate(base['flights'])}
    out = dict(states=len({(r['case'], r['t']) for r in rows}))
    cb = [r for r in rows if r['mode'] == 'closed_baseline']
    out['closed_baseline_minus_recorded'] = dict(max_abs=float(max(abs(r['G_end']-case_G[r['case']]) for r in cb)) if cb else None,
                                                 n=len(cb))
    adv = {}
    for r in rows:
        if r['mode'] == 'closed_baseline':
            continue
        key = f"{r['mode']}{'' if r['hold'] == 1 else r['hold']*12}"
        adv.setdefault(key, {})[(r['case'], r['t'], r['action'])] = r['G_end']-case_G[r['case']]
    for r in rows:            # B for w branches = A (not flown twice)
        if r['mode'] == 'increment' and r.get('kind') == 'w':
            k = (r['case'], r['t'], r['action'])
            adv.setdefault('pulse', {}).setdefault(k, adv['increment'][k])
    eps = 1e-6
    stats = {}
    for m, d in adv.items():
        a = np.array(list(d.values()))
        stats[m] = dict(n=len(a), positive=int((a > eps).sum()), negative=int((a < -eps).sum()), zero=int((abs(a) <= eps).sum()),
                        over_0_03=int((a > .03).sum()), mean=float(a.mean()) if len(a) else None)
    out['per_mode'] = stats
    pairs = {}
    names = sorted(adv)
    for i, m1 in enumerate(names):
        for m2 in names[i+1:]:
            common = sorted(set(adv[m1]) & set(adv[m2]))
            if not common:
                continue
            x = np.array([adv[m1][k] for k in common])
            y = np.array([adv[m2][k] for k in common])
            nz = (abs(x) > eps) | (abs(y) > eps)
            same = np.sign(np.where(abs(x) > eps, x, 0)) == np.sign(np.where(abs(y) > eps, y, 0))
            # best action per state agreement
            states = sorted({k[:2] for k in common})
            agree = 0
            for s in states:
                ks = [k for k in common if k[:2] == s]
                bx = max(ks, key=lambda k: adv[m1][k])
                by = max(ks, key=lambda k: adv[m2][k])
                agree += int(bx == by or (adv[m1][bx] <= eps and adv[m2][by] <= eps))
            pairs[f'{m1} vs {m2}'] = dict(n=len(common), sign_agree=float(same.mean()), sign_agree_nonzero=float(same[nz].mean()) if nz.any() else None,
                                          corr=float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None,
                                          best_action_agree=f'{agree}/{len(states)}')
    out['pairs'] = pairs
    # CL branches with the same first executed CL as the base: are they ~ 0?
    same = [r for r in rows if r.get('kind') == 'cl' and r['mode'] == 'pulse' and r.get('cl_first') == r.get('cl_first_base')]
    diff = [r for r in rows if r.get('kind') == 'cl' and r['mode'] == 'pulse' and r.get('cl_first') != r.get('cl_first_base')]
    f = lambda rs: dict(n=len(rs), zero=int(sum(abs(r['G_end']-case_G[r['case']]) <= eps for r in rs)),
                        median_abs=float(np.median([abs(r['G_end']-case_G[r['case']]) for r in rs])) if rs else None)
    out['cl_same_first_exec'] = f(same)
    out['cl_diff_first_exec'] = f(diff)
    return out


def label_table(rows, base, reward):
    """(X features, A [states, actions] advantage, M mask, groups by case) of the labels for one return definition.
    reward: 'hit' (task return G), 'smooth', 'dD', 'dV' (end-error change, units of the tolerance)."""
    fl = base['flights']
    h = config.load()['hit']

    def value(r, k):
        if reward == 'hit':
            return r['G_end'] if r is not None else fl[k]['G']
        dD = r['dD'] if r is not None else fl[k]['dD_km']
        dV = r['dV'] if r is not None else fl[k]['dV_mps']
        failed = r['failed'] if r is not None else not fl[k]['feasible']
        if reward == 'smooth':
            return smooth_return(dD, dV, failed)
        return dD/h['range_km'] if reward == 'dD' else dV/h['speed_mps']
    n_a = F.n_actions(True)
    states = {}
    for r in rows:
        key = (r['case'], r['t'])
        st = states.setdefault(key, dict(features=r['features'], base=r['base_action'], adv={}))
        if r.get('prefix'):
            continue
        st['adv'][r['action']] = value(r, r['case'])-value(None, r['case'])
    keys = sorted(states)
    X = np.array([states[k]['features'] for k in keys], float)
    A = np.zeros((len(keys), n_a))
    M = np.zeros((len(keys), n_a), bool)
    for i, k in enumerate(keys):
        b = states[k]['base']
        A[i, b], M[i, b] = 0., True
        for a, v in states[k]['adv'].items():
            A[i, a], M[i, a] = v, True
    groups = np.array([k[0] for k in keys])
    base_actions = np.array([states[k]['base'] for k in keys])
    return X, A, M, groups, base_actions, keys


def cv(X, A, M, groups, base_actions, inputs, scale, workers, folds=4, seed=0, margins=(3., 10.)):
    """Case-grouped cross-validation of the training ensemble. Returns RMSE (original units) of the model and of the zero
    predictor over the labelled non-base actions, R2, and the decision metrics of the model stage at each margin."""
    from .ensemble import MEMBERS
    from .parallel import pool_map
    from .policy import neighbourhood
    tr = config.load()['training']
    hidden = tr['hidden']
    uniq = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    fold_of = {g: i % folds for i, g in enumerate(perm)}
    Y = np.clip(A*scale, -tr['label_clip'], tr.get('label_clip_upper', 1e9))
    pred = np.zeros((MEMBERS,)+A.shape)
    Xi = X[:, inputs]
    sizes = (len(inputs),)+tuple(hidden)+(A.shape[1],)
    for k in range(folds):
        te = np.array([fold_of[g] == k for g in groups])
        trn = ~te
        jobs = []
        idx = np.where(trn)[0]
        for m in range(MEMBERS):
            boot = rng.choice(idx, len(idx))
            oob = np.setdiff1d(idx, np.unique(boot))
            jobs.append(('fit_member', dict(X=Xi[boot], A=Y[boot], M=M[boot], Xo=Xi[oob], Ao=Y[oob], Mo=M[oob],
                                            seed=seed*1000+k*10+m, sizes=sizes, Wt=M[boot].astype(float),
                                            Wo=M[oob].astype(float))))
        res = pool_map(jobs, workers)
        from .ensemble import as_arrays, mlp_forward
        for m, (params, _) in enumerate(res):
            pred[m][te] = mlp_forward(as_arrays([params])[0], Xi[te])/scale
    mu, sd = pred.mean(0), pred.std(0)
    nb = M.copy()
    nb[np.arange(len(A)), base_actions] = False
    err = (mu-A)[nb]
    rmse, rmse0 = float(np.sqrt(np.mean(err**2))), float(np.sqrt(np.mean(A[nb]**2)))
    ss = float(np.sum((A[nb]-A[nb].mean())**2))
    out = dict(pairs=int(nb.sum()), states=int(len(A)), rmse=rmse, rmse_zero=rmse0,
               r2=1-float(np.sum(err**2))/ss if ss > 0 else None, skill_vs_zero=1-rmse**2/rmse0**2 if rmse0 > 0 else None)
    # within-state ranking (Spearman) over labelled actions
    rhos = []
    for i in range(len(A)):
        idx = np.where(M[i])[0]
        if len(idx) >= 3 and A[i, idx].std() > 1e-9:
            if np.ptp(mu[i, idx]) > 1e-12:             # average ranks for ties (many labels are exactly 0)
                rhos.append(spearmanr(A[i, idx], mu[i, idx]).statistic)
    out['spearman_within_state'] = float(np.mean(rhos)) if rhos else None
    out['oracle_best_mean'] = float(np.mean([max(0., A[i][M[i]].max()) for i in range(len(A))]))
    dec = {}
    for mg in margins:
        lcb = (mu-sd)*scale
        sw, true, unl = 0, [], 0
        for i in range(len(A)):
            a = int(base_actions[i])
            nbh = [j for j in neighbourhood(a) if j != a]
            c = max(nbh, key=lambda j: lcb[i, j])
            if lcb[i, c] > mg and lcb[i, c] > lcb[i, a]:
                sw += 1
                if M[i, c]:
                    true.append(A[i, c])
                else:
                    unl += 1
        true = np.array(true)
        dec[f'margin {mg:g}'] = dict(switches=sw, labelled=len(true), unlabelled=unl,
                                     true_positive=int((true > 1e-6).sum()), true_zero=int((abs(true) <= 1e-6).sum()),
                                     true_negative=int((true < -1e-6).sum()),
                                     mean_true_adv=float(true.mean()) if len(true) else None,
                                     sum_true_adv=float(true.sum()))
    out['decisions'] = dec
    return out


def stage_learn(workers, mode=None):
    from .policy import BASE, EXTRA, GUIDE, PRED, input_index
    base = load_json(out_dir()/'pi0.json')
    mode = mode or config.load()['training']['counterfactual']
    rows = _read(out_dir()/f'labels_{mode}.jsonl')
    tr = config.load()['training']
    res = dict(mode=mode, label_rows=sum(not r.get('prefix') for r in rows))
    for reward, scale in (('hit', tr['label_scale']), ('smooth', tr['label_scale']), ('dD', 10.), ('dV', 10.)):
        X, A, M, groups, b, keys = label_table(rows, base, reward)
        for name, inp in (('base+guide+pred', BASE+GUIDE+PRED), ('base+guide (v4d)', BASE+GUIDE),
                          ('+extra', BASE+EXTRA+GUIDE+PRED)):
            r = cv(X, A, M, groups, b, input_index(inp), scale, workers)
            res[f'{reward} | {name}'] = r
            print(f"{reward:6s} {name:18s} rmse {r['rmse']:.4f} zero {r['rmse_zero']:.4f} skill {r['skill_vs_zero']:+.3f} "
                  f"rho {r['spearman_within_state'] if r['spearman_within_state'] is None else round(r['spearman_within_state'], 3)} "
                  + ' '.join(f"[{k}: sw {v['switches']} +{v['true_positive']} 0:{v['true_zero']} -{v['true_negative']} "
                             f"sum {v['sum_true_adv']:+.3f}]" for k, v in r['decisions'].items()), flush=True)
    save_json(out_dir()/f'learn_{mode}.json', res)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=('base', 'compare', 'labels', 'learn', 'report'))
    p.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    p.add_argument('--cases', type=int, default=8, help='compare: number of training cases')
    p.add_argument('--mode', default=None, help='learn: label file of this counterfactual mode')
    a = p.parse_args(argv)
    try:
        if a.stage == 'base':
            stage_base(a.workers)
        elif a.stage == 'compare':
            stage_compare(a.workers, a.cases)
            r = analyse_compare(_read(out_dir()/'compare.jsonl'), load_json(out_dir()/'pi0.json'))
            save_json(out_dir()/'compare_summary.json', r)
            print(json.dumps(r, indent=1))
        elif a.stage == 'labels':
            stage_labels(a.workers)
        elif a.stage == 'learn':
            stage_learn(a.workers, a.mode)
    finally:
        from .parallel import close
        close()


if __name__ == '__main__':
    main()
