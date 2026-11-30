"""v4e offline diagnosis: predict physical end changes instead of the scalar advantage (README_V4C.md, v4e).

Uses only runs/<tag>/<lib>/offline/labels_closed.jsonl and pi0.json; flies nothing, changes no policy.

  python -m target_rl.offline_physics --workers 4 --seeds 0 1 2

Per state s (training case, decision time t) the labels hold the start rule's closed-loop end (dD0, dV0, G0) and, for each
branch action a, the end (dD_a, dV_a, G_a) after changing that one decision (closed-loop continuation, mode C).

Candidate set: the labelled actions of the state = base + every other w level + the CL increments whose first executed chain
CL differs (policy.alternatives 'full' + policy.distinct_cl). Both are computable online, so this IS the deployable
candidate rule (no hindsight mask). The coverage of the current model-stage neighbourhood (joint CL x w moves) is reported.

Models (training ensemble: 5 bootstrap members, same MLP, same fit), outputs standardised per model on the training fold:
  hit      scalar advantage G_a - G0 (as in training), select by LCB = mean - std
  smooth   smooth-return advantage, select by its LCB; evaluated on the true G
  sep      two nets: dD change, dV change (tolerance units)
  joint    one net, both changes
  anchor   one net: correction of the policy's nominal prediction to the start rule's true end, dD0 - eD, dV0 - eV
Physical models give E[G(a)] by Monte Carlo (shared anchor noise across actions of a state, so the base and the
alternatives are compared on the same anchor draw) with
  anchor  ideal      true dD0, dV0 of the start rule (NOT deployable: hindsight; checks the value of the change model only)
          pred       the nominal prediction eD, eV (features)
          pred_corr  eD, eV + anchor-net correction
  spread  sd^2 = residual sd^2 (out-of-fold, training fold only, per time bin) + ensemble sd^2
and switch when E[G(a*)] - E[G(base)] > tau. Diagnostics (not deployable): the true changes with the deployable anchors.
tau and the residual sds come from an inner 3-fold CV by case inside the training fold; the outer held-out fold is used
for evaluation only. No branch failed in the labels, so no failure model can be fitted (reported).
"""
import argparse
import json
import math
import os

import numpy as np
from scipy.stats import spearmanr

from . import config, flight as F
from .offline import _read, out_dir, smooth_return
from .util import load_json, save_json

TAUS = (0., .01, .02, .05, .1, .2, .3, math.inf)
T_BINS = (300., 600., 900.)
K_MC = 400
MODELS = ('hit', 'smooth', 'dD', 'dV', 'joint', 'anchor')


# ----------------------------------------------------------------------------------------------- data
def build(rows, base):
    from .policy import NAMES
    h = config.load()['hit']
    fl = base['flights']
    n_a = F.n_actions(True)
    states = {}
    for r in rows:
        st = states.setdefault((r['case'], r['t']), dict(f=r['features'], b=r['base_action'], br={}))
        if not r.get('prefix'):
            st['br'][r['action']] = r
    keys = sorted(states)
    n = len(keys)
    d = dict(keys=keys, X=np.array([states[k]['f'] for k in keys], float), n_a=n_a)
    for k in ('D', 'V', 'G', 'S'):
        d[k] = np.zeros((n, n_a))
    d['M'] = np.zeros((n, n_a), bool)
    d['D0'], d['V0'], d['G0'], d['S0'] = (np.zeros(n) for _ in range(4))
    d['b'] = np.array([states[k]['b'] for k in keys])
    d['groups'] = np.array([k[0] for k in keys])
    d['t'] = np.array([k[1] for k in keys], float)
    n_fail = 0
    for i, k in enumerate(keys):
        f = fl[k[0]]
        d0, v0, g0 = f['dD_km'], f['dV_mps'], f['G']
        s0 = smooth_return(d0, v0, not f['feasible'])
        d['D0'][i], d['V0'][i], d['G0'][i], d['S0'][i] = d0, v0, g0, s0
        b = d['b'][i]
        d['M'][i, b], d['G'][i, b], d['S'][i, b] = True, g0, s0
        for a, r in states[k]['br'].items():
            n_fail += bool(r['failed'])
            d['M'][i, a] = True
            d['D'][i, a], d['V'][i, a] = (r['dD']-d0)/h['range_km'], (r['dV']-v0)/h['speed_mps']
            d['G'][i, a], d['S'][i, a] = r['G_end'], smooth_return(r['dD'], r['dV'], r['failed'])
    d['eD'] = d['X'][:, NAMES.index('pred_range_error')]*100./h['range_km']        # tolerance units
    d['eV'] = d['X'][:, NAMES.index('pred_speed_error')]*100./h['speed_mps']
    d['D0n'], d['V0n'] = d['D0']/h['range_km'], d['V0']/h['speed_mps']
    d['n_fail'] = n_fail
    return d


def g_of(dD, dV):
    """Task return for end errors in tolerance units (flight._finish, log_tol shape; no violation)."""
    r = config.load()['reward']
    hit = (np.abs(dD) <= 1.) & (np.abs(dV) <= 1.)
    z = np.hypot(dD, dV)
    return np.where(hit, r['hit_bonus'], -np.minimum(.5*np.log2(np.maximum(z, 1.)), r['miss_cap']))


def t_bin(t):
    return np.searchsorted(np.asarray(T_BINS), t, side='right')


# ----------------------------------------------------------------------------------------------- fitting
def targets(d, model):
    """(Y [n, out], mask [n, out]) of one model, unscaled."""
    nb = d['M'].copy()
    if model == 'hit':
        return d['G']-d['G0'][:, None], d['M']
    if model == 'smooth':
        return d['S']-d['S0'][:, None], d['M']
    if model == 'dD':
        return d['D'], d['M']
    if model == 'dV':
        return d['V'], d['M']
    if model == 'joint':
        return np.hstack([d['D'], d['V']]), np.hstack([nb, nb])
    if model == 'anchor':
        Y = np.stack([d['D0n']-d['eD'], d['V0n']-d['eV']], 1)
        return Y, np.ones_like(Y, bool)
    raise ValueError(model)


def fit_jobs(d, inputs, trn, model, seed, rng):
    """Jobs of the 5 members on rows trn; returns (jobs, scale)."""
    from .ensemble import MEMBERS
    tr = config.load()['training']
    Y, Mk = targets(d, model)
    if model == 'anchor':
        sc = 1./max(np.std(Y[trn], 0).max(), 1e-9)
    else:
        nb = Mk[trn].copy()
        if model in ('hit', 'smooth', 'dD', 'dV'):
            nb[np.arange(len(trn)), d['b'][trn]] = False
        else:
            nb[np.arange(len(trn)), d['b'][trn]] = False
            nb[np.arange(len(trn)), d['b'][trn]+d['n_a']] = False
        sc = 1./max(float(np.std(Y[trn][nb])), 1e-9)
    Xi = d['X'][:, inputs]
    sizes = (len(inputs),)+tuple(tr['hidden'])+(Y.shape[1],)
    jobs = []
    for m in range(MEMBERS):
        boot = rng.choice(trn, len(trn))
        oob = np.setdiff1d(trn, np.unique(boot))
        jobs.append(('fit_member', dict(X=Xi[boot], A=Y[boot]*sc, M=Mk[boot], Xo=Xi[oob], Ao=Y[oob]*sc, Mo=Mk[oob],
                                        seed=int(rng.integers(1 << 30)), sizes=sizes, Wt=Mk[boot].astype(float),
                                        Wo=Mk[oob].astype(float))))
    return jobs, sc


def predict(params_list, sc, Xi):
    from .ensemble import as_arrays, mlp_forward
    out = np.array([mlp_forward(p, Xi) for p in as_arrays(params_list)])/sc
    return out.mean(0), out.std(0)


def cv_predictions(d, inputs, trn, evl, seed, workers, rng):
    """Fit every model on rows trn, predict rows evl: {model: (mu, sd)}."""
    from .parallel import pool_map
    jobs, scales = [], {}
    for m in MODELS:
        j, scales[m] = fit_jobs(d, inputs, trn, m, seed, rng)
        jobs += j
    res = pool_map(jobs, workers)
    Xi = d['X'][evl][:, inputs]
    out, k = {}, 0
    for m in MODELS:
        n = len(jobs)//len(MODELS)
        out[m] = predict([p for p, _ in res[k:k+n]], scales[m], Xi)
        k += n
    return out


def fold_of(groups, folds, rng):
    uniq = np.array(sorted(set(groups)))
    perm = rng.permutation(uniq)
    f = {g: i % folds for i, g in enumerate(perm)}
    return np.array([f[g] for g in groups])


# ----------------------------------------------------------------------------------------------- scores
def residual_sds(d, rows, P):
    """Per-time-bin residual sds (tolerance units) on out-of-fold predictions P of rows: change models and anchors."""
    tb = t_bin(d['t'][rows])
    M = d['M'][rows].copy()
    M[np.arange(len(rows)), d['b'][rows]] = False
    out = {}

    def per_bin(err, mask):
        s = np.zeros(len(T_BINS)+1)
        for k in range(len(s)):
            e = err[(tb == k)[:, None] & mask] if err.ndim == 2 else err[(tb == k) & mask]
            s[k] = math.sqrt(float(np.mean(e**2))) if e.size else math.sqrt(float(np.mean(err[mask]**2)))
        return s
    n_a = d['n_a']
    out['sep_D'] = per_bin(P['dD'][0]-d['D'][rows], M)
    out['sep_V'] = per_bin(P['dV'][0]-d['V'][rows], M)
    out['joint_D'] = per_bin(P['joint'][0][:, :n_a]-d['D'][rows], M)
    out['joint_V'] = per_bin(P['joint'][0][:, n_a:]-d['V'][rows], M)
    allr = np.ones(len(rows), bool)
    out['pred_D'] = per_bin(d['eD'][rows]-d['D0n'][rows], allr)
    out['pred_V'] = per_bin(d['eV'][rows]-d['V0n'][rows], allr)
    out['corr_D'] = per_bin(d['eD'][rows]+P['anchor'][0][:, 0]-d['D0n'][rows], allr)
    out['corr_V'] = per_bin(d['eV'][rows]+P['anchor'][0][:, 1]-d['V0n'][rows], allr)
    return out


def expected_g(aD, aV, sAD, sAV, dD, dV, sD, sV, cand, base, seed):
    """E[G] of the candidate actions of one state: shared anchor noise, independent change noise per action."""
    rng = np.random.default_rng(seed)
    zA = rng.standard_normal((K_MC, 2))
    z = rng.standard_normal((K_MC, len(cand), 2))
    mD = aD+sAD*zA[:, :1]+dD[cand][None]+sD[cand][None]*z[..., 0]
    mV = aV+sAV*zA[:, 1:]+dV[cand][None]+sV[cand][None]*z[..., 1]
    return g_of(mD, mV).mean(0)


def scores(d, rows, P, sds, method):
    """Score [len(rows), n_a] of each labelled action relative to the base (base = 0; unlabelled = -inf)."""
    n_a = d['n_a']
    S = np.full((len(rows), n_a), -np.inf)
    kind, _, anchor = method.partition('|')
    tb = t_bin(d['t'][rows])
    for r, i in enumerate(rows):
        cand = np.where(d['M'][i])[0]
        b = d['b'][i]
        if kind in ('hit', 'smooth'):
            mu, sd = P[kind][0][r], P[kind][1][r]
            s = mu-sd
            S[r, cand] = s[cand]-s[b]
            S[r, b] = 0.
            continue
        if kind == 'true':           # diagnostic: the true changes, anchor uncertainty only
            dD, dV = d['D'][i].copy(), d['V'][i].copy()
            sD = sV = np.zeros(n_a)
        else:
            if kind == 'sep':
                (mD, eD), (mV, eV) = (P['dD'][0][r], P['dD'][1][r]), (P['dV'][0][r], P['dV'][1][r])
            else:
                mD, mV = P['joint'][0][r][:n_a], P['joint'][0][r][n_a:]
                eD, eV = P['joint'][1][r][:n_a], P['joint'][1][r][n_a:]
            rD, rV = sds[f'{kind}_D'][tb[r]], sds[f'{kind}_V'][tb[r]]
            dD, dV = mD.copy(), mV.copy()
            sD, sV = np.sqrt(rD**2+eD**2), np.sqrt(rV**2+eV**2)
            dD[b] = dV[b] = 0.
            sD = sD.copy(); sV = sV.copy()
            sD[b] = sV[b] = 0.
        if anchor == 'ideal':
            aD, aV, sAD, sAV = d['D0n'][i], d['V0n'][i], 0., 0.
        elif anchor == 'pred':
            aD, aV = d['eD'][i], d['eV'][i]
            sAD, sAV = sds['pred_D'][tb[r]], sds['pred_V'][tb[r]]
        else:
            aD, aV = d['eD'][i]+P['anchor'][0][r][0], d['eV'][i]+P['anchor'][0][r][1]
            sAD = math.hypot(sds['corr_D'][tb[r]], P['anchor'][1][r][0])
            sAV = math.hypot(sds['corr_V'][tb[r]], P['anchor'][1][r][1])
        eg = expected_g(aD, aV, sAD, sAV, dD, dV, sD, sV, cand, b, seed=int(i))
        S[r, cand] = eg-eg[list(cand).index(b)]
    return S


def choose(d, rows, S, tau):
    """Chosen action per row: best-scoring labelled action if its score > tau, else the base."""
    ch = d['b'][rows].copy()
    for r in range(len(rows)):
        a = int(np.argmax(S[r]))
        if S[r, a] > tau and a != ch[r]:
            ch[r] = a
    return ch


def true_adv(d, rows, ch):
    return d['G'][rows, ch]-d['G0'][rows]


def pick_tau(d, rows, S):
    best = None
    for tau in TAUS:
        s = float(true_adv(d, rows, choose(d, rows, S, tau)).sum())
        if best is None or s >= best[0]-1e-12:     # ties: the larger tau (fewer switches)
            best = (s, tau)
    return best[1]


METHODS = ('hit', 'smooth', 'sep|ideal', 'joint|ideal', 'sep|pred', 'joint|pred', 'sep|pred_corr', 'joint|pred_corr',
           'true|pred', 'true|pred_corr')
DEPLOYABLE = ('hit', 'smooth', 'sep|pred', 'joint|pred', 'sep|pred_corr', 'joint|pred_corr')


# ----------------------------------------------------------------------------------------------- run
def run_seed(d, inputs, seed, workers, folds=4, inner=3):
    rng = np.random.default_rng(seed)
    fo = fold_of(d['groups'], folds, rng)
    n = len(d['keys'])
    res = {m: dict(chosen=np.zeros(n, int), score=np.zeros((n, d['n_a'])), tau=[]) for m in METHODS}
    phys = dict(D=np.zeros((n, d['n_a'])), V=np.zeros((n, d['n_a'])), J=np.zeros((n, 2*d['n_a'])),
                A=np.zeros((n, 2)))
    for k in range(folds):
        trn, te = np.where(fo != k)[0], np.where(fo == k)[0]
        fi = fold_of(d['groups'][trn], inner, rng)
        oof = {m: (np.zeros((len(trn),)+s), np.zeros((len(trn),)+s)) for m, s in
               (('hit', (d['n_a'],)), ('smooth', (d['n_a'],)), ('dD', (d['n_a'],)), ('dV', (d['n_a'],)),
                ('joint', (2*d['n_a'],)), ('anchor', (2,)))}
        for j in range(inner):
            itr, ite = np.where(fi != j)[0], np.where(fi == j)[0]
            P = cv_predictions(d, inputs, trn[itr], trn[ite], seed, workers, rng)
            for m in MODELS:
                oof[m][0][ite], oof[m][1][ite] = P[m]
        sds = residual_sds(d, trn, oof)
        P = cv_predictions(d, inputs, trn, te, seed, workers, rng)
        phys['D'][te], phys['V'][te], phys['J'][te], phys['A'][te] = P['dD'][0], P['dV'][0], P['joint'][0], P['anchor'][0]
        for m in METHODS:
            tau = pick_tau(d, trn, scores(d, trn, oof, sds, m))
            S = scores(d, te, P, sds, m)
            res[m]['chosen'][te] = choose(d, te, S, tau)
            res[m]['score'][te] = S
            res[m]['tau'].append(tau)
            res[m].setdefault('tau0_chosen', np.zeros(n, int))[te] = choose(d, te, S, 0.)
        print(f'  seed {seed} fold {k+1}/{folds} done', flush=True)
    return res, phys, fo


def spearman_ties(d, S):
    """Mean within-state Spearman (average ranks for ties) of the score vs the true G over the labelled actions."""
    rh = []
    for i in range(len(S)):
        c = np.where(d['M'][i])[0]
        x, y = S[i, c], d['G'][i, c]
        if len(c) >= 3 and np.ptp(y) > 1e-9 and np.ptp(x) > 1e-12:
            rh.append(spearmanr(x, y).statistic)
    return float(np.mean(rh)) if rh else None


def decision_metrics(d, ch):
    rows = np.arange(len(d['keys']))
    adv = true_adv(d, rows, ch)
    sw = ch != d['b']
    best = np.array([max(0., float((d['G'][i][d['M'][i]]-d['G0'][i]).max())) for i in rows])
    hit0 = d['G0'] >= 1.-1e-9
    hit1 = d['G'][rows, ch] >= 1.-1e-9
    return dict(switches=int(sw.sum()), unlabelled=int((~d['M'][rows, ch]).sum()),
                positive=int((adv[sw] > 1e-6).sum()), zero=int((np.abs(adv[sw]) <= 1e-6).sum()),
                negative=int((adv[sw] < -1e-6).sum()), sum_adv=float(adv.sum()),
                mean_adv_switch=float(adv[sw].mean()) if sw.any() else None,
                hits_gained=int((hit1 & ~hit0).sum()), hits_lost=int((hit0 & ~hit1).sum()),
                regret_mean=float((best-adv).mean()), recovery=float(adv.sum()/best.sum()) if best.sum() > 0 else None,
                oracle_sum=float(best.sum()), oracle_states=int((best > 1e-6).sum()))


def physics_skill(d, phys):
    M = d['M'].copy()
    M[np.arange(len(M)), d['b']] = False
    n_a = d['n_a']
    out = {}
    for name, P, Y in (('sep dD', phys['D'], d['D']), ('sep dV', phys['V'], d['V']),
                       ('joint dD', phys['J'][:, :n_a], d['D']), ('joint dV', phys['J'][:, n_a:], d['V'])):
        e, z = (P-Y)[M], Y[M]
        out[name] = dict(rmse=float(np.sqrt(np.mean(e**2))), rmse_zero=float(np.sqrt(np.mean(z**2))),
                         skill=float(1-np.mean(e**2)/np.mean(z**2)))
    tb = t_bin(d['t'])
    for lab, aD, aV in (('pred', d['eD'], d['eV']), ('pred_corr', d['eD']+phys['A'][:, 0], d['eV']+phys['A'][:, 1])):
        out[f'anchor {lab}'] = {f'bin{k}': dict(rmse_D_km=float(np.sqrt(np.mean((aD-d['D0n'])[tb == k]**2)))*config.load()['hit']['range_km'],
                                                rmse_V_mps=float(np.sqrt(np.mean((aV-d['V0n'])[tb == k]**2)))*config.load()['hit']['speed_mps'],
                                                states=int((tb == k).sum()))
                                for k in range(len(T_BINS)+1)}
    return out


def coverage(d):
    from .policy import neighbourhood, alternatives
    nb_n = nb_l = al_n = al_l = 0
    for i in range(len(d['keys'])):
        b = int(d['b'][i])
        nb = [a for a in neighbourhood(b) if a != b]
        nb_n += len(nb)
        nb_l += int(d['M'][i, nb].sum())
        al = alternatives(b, d['t'][i], 0, True)
        al_n += len(al)
        al_l += int(d['M'][i, al].sum())
    n = len(d['keys'])
    return dict(states=n, neighbourhood_per_state=nb_n/n, neighbourhood_labelled_frac=nb_l/nb_n,
                single_axis_per_state=al_n/n, single_axis_labelled_frac=al_l/al_n,
                labelled_per_state=float(d['M'].sum(1).mean()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--mode', default=None)
    a = p.parse_args(argv)
    from .policy import BASE, GUIDE, PRED, input_index
    mode = a.mode or config.load()['training']['counterfactual']
    d = build(_read(out_dir()/f'labels_{mode}.jsonl'), load_json(out_dir()/'pi0.json'))
    inputs = input_index(BASE+GUIDE+PRED)
    rep = dict(mode=mode, inputs='base+guide+pred', states=len(d['keys']), failed_branches=d['n_fail'],
               coverage=coverage(d), seeds={})
    print(json.dumps(rep['coverage']), f"failed branches {d['n_fail']}", flush=True)
    for seed in a.seeds:
        res, phys, _ = run_seed(d, inputs, seed, a.workers)
        r = dict(physics=physics_skill(d, phys), methods={})
        for m in METHODS:
            r['methods'][m] = dict(decision_metrics(d, res[m]['chosen']), tau=[t if math.isfinite(t) else 'never' for t in res[m]['tau']],
                                   spearman_ties=spearman_ties(d, res[m]['score']),
                                   tau0=decision_metrics(d, res[m]['tau0_chosen']), deployable=m in DEPLOYABLE)
        rep['seeds'][str(seed)] = r
        print(f'seed {seed}: ' + json.dumps(r['physics']), flush=True)
        for m, v in r['methods'].items():
            print(f"  {m:16s} sw {v['switches']:3d} +{v['positive']} 0:{v['zero']} -{v['negative']} sum {v['sum_adv']:+.3f} "
                  f"hits +{v['hits_gained']}/-{v['hits_lost']} recov {v['recovery']:+.3f} rho {v['spearman_ties']} "
                  f"tau {v['tau']} | tau0 sw {v['tau0']['switches']} sum {v['tau0']['sum_adv']:+.3f}", flush=True)
        save_json(out_dir()/f'physics_{mode}.json', rep)
    return rep


if __name__ == '__main__':
    main()
