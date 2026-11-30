"""Counterfactual-advantage policy iteration on the training cases (PREREGISTRATION.md section 5).

Same method as the original project (rollout_improvement.scenario_training): exact counterfactual branch labels
with open-loop continuation, bootstrap advantage ensemble, conservative model stages, monotone acceptance.
A case = disturbance scenario + target; a case is deterministic, so a branch label (change one decision, replay
the recorded actions to the end, compare the returns) is exact. Differences to the previous stage: two-dimensional
actions; a candidate is accepted if its mean return over all training cases is higher AND it does not have more
cases ending in a limit violation than the current policy.

Variants (round 2, PREREGISTRATION.md amendment 5): every variant flies with the execution feedback
CL target - kg gamma (kg from configs/task.yaml execution) and starts from the target lookup table, except:
  full     inputs h,V,gamma,t,range_to_go,speed_error; morphing; LCB          (the method)
  nodamp   kg = 0 (round-1 execution)
  single   initial policy = one constant action for every target (round-1 start)
  fixed    no morphing
  dist     + measured density ratio, dynamic pressure, online bias estimates, previous density ratio (not run)
  mean     ensemble mean instead of the LCB (not run)
Study A (PREREGISTRATION.md amendment 6, configs/study_a.yaml):
  pcguided the cheap strong predictor-corrector flies (guided.py); the policy chooses an offset to its planned
           morph level; inputs BASE + the corrector's predicted errors and plan; initial policy = offset 0
Study R (PREREGISTRATION.md amendment 7, configs/study_r.yaml):
  rel      the policy flies (CL target increments + w), one coarse prediction as input (guided.RelPredFlight);
           initial policy = the feedback rule of configs/study_r.yaml start_rule
  relfixed the same without morphing

    python -m target_rl.train --variant full --seed 17 --workers 14
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np

from . import config, flight as F
from .ensemble import LABEL_DECAY, LABEL_KEEP, fit_ensemble, retained_labels
from .parallel import pool_map
from .policy import BASE, EXTRA, GUIDE, PRED, alternatives, chain_action, input_index
from .scenario import Scenario, Target
from .util import load_json, save_json

VARIANTS = dict(full=dict(inputs=BASE, morph=True, score='lcb', kg=None, start='lookup'),
                nodamp=dict(inputs=BASE, morph=True, score='lcb', kg=0., start='lookup'),
                single=dict(inputs=BASE, morph=True, score='lcb', kg=None, start='single'),
                fixed=dict(inputs=BASE, morph=False, score='lcb', kg=None, start='lookup'),
                dist=dict(inputs=BASE+EXTRA, morph=True, score='lcb', kg=None, start='lookup'),
                mean=dict(inputs=BASE, morph=True, score='mean', kg=None, start='lookup'),
                pcguided=dict(inputs=BASE+GUIDE, morph=True, score='lcb', kg=None, start='plan'),
                rel=dict(inputs=BASE+GUIDE, morph=True, score='lcb', kg=None, start='rule'),
                relfixed=dict(inputs=BASE+GUIDE, morph=False, score='lcb', kg=None, start='rule'),
                # v4e (certified chain): + age and validity of the prediction
                rel2=dict(inputs=BASE+GUIDE+PRED, morph=True, score='lcb', kg=None, start='rule'),
                rel2fixed=dict(inputs=BASE+GUIDE+PRED, morph=False, score='lcb', kg=None, start='rule'))


def training_identity(cfg):
    """Identity of a training setting (run_identity without the stopping-rule settings, which may be raised mid-run)."""
    import copy as _copy
    from .util import run_identity
    c = _copy.deepcopy(cfg)
    for k in ('iterations', 'no_acceptance_iterations'):
        c.get('training', {}).pop(k, None)
    return run_identity(c)


def variant_kg(v):
    """Execution feedback gain of a variant (None = the configured gain)."""
    return float(config.load()['execution']['kg'] if v['kg'] is None else v['kg'])


# ------------------------------------------------------------------------------------------- cases
def case_to_json(case):
    sc, tg = case
    return dict(scenario=sc.__dict__, target=tg.__dict__)


def case_from_json(d):
    return Scenario(**d['scenario']), Target(**d['target'])


# ------------------------------------------------------------------------------------------- flights
COUNTERFACTUALS = ('increment', 'pulse', 'closed')


def cf_mode():
    """How a branch continues after its changed decision (training.counterfactual):
      increment  (A; rounds 1-3, v4c) the recorded actions are replayed, so a changed CL increment persists;
      pulse      (B; v4d) the recorded actions are replayed and the recorded ABSOLUTE CL target is restored before each, so
                 a changed CL increment acts for 12 s only;
      closed     (C; v4e) the current policy flies on in closed loop from the new state (standard advantage of the policy).
    The baseline is the recorded flight of the current policy in every mode (a replay of a deterministic flight)."""
    m = config.load()['training'].get('counterfactual', 'increment')
    if m not in COUNTERFACTUALS:
        raise ValueError(f'training.counterfactual: {m}')
    return m


def pulse_mode():
    return cf_mode() == 'pulse'


def fly(env, chain, override=None, schedule=None, until=None, log=None, mode=None):
    """schedule: {decision time (s): action} or, recorded with the CL target, {time: (action, CL target before it)}.
    override: (t, action) or (t, action, hold): the action at decision time t. With mode 'closed' (no replay after t) and
    hold = k > 1, the w level of the action also replaces the policy's w level for the next k-1 decisions (a sustained
    morph change; the CL increment is applied once, so the CL target offset persists until the policy corrects it)."""
    mode = mode or cf_mode()
    pulse = mode == 'pulse'
    hold = int(override[2]) if override is not None and len(override) > 2 else 1
    dec = float(config.load()['mission']['decision_s'])
    while not env.done and (until is None or env.t < until-1e-9):
        t = int(round(env.t))
        after = override is not None and env.t > override[0]+1e-6
        if override is not None and abs(env.t-override[0]) < 1e-6:
            a = int(override[1])
        elif after and mode == 'closed':
            a = chain_action(chain, env.features(extra=True), env.morph)
            if env.t < override[0]+hold*dec-1e-6:
                a = F.encode(F.decode(a, env.morph)[0], F.decode(int(override[1]), env.morph)[1], env.morph)
        elif schedule is not None and t in schedule:
            entry = schedule[t]                      # open-loop continuation: replay the recorded actions
            if isinstance(entry, tuple):
                a, cl_before = int(entry[0]), entry[1]
                if pulse and cl_before is not None and override is not None and env.t > override[0]+1e-6:
                    env.cl_t = float(cl_before)      # restore the recorded absolute CL target (12 s pulse)
            else:
                a = int(entry)
        else:            # closed loop; with a schedule only past the end of a recorded flight that ended in a violation
            a = chain_action(chain, env.features(extra=True), env.morph)
        if log is not None:
            cl = getattr(env, 'cl_t', None)
            log.append((float(env.t), int(a)) if cl is None else (float(env.t), int(a), float(cl)))
        env.step(a)
    return env


def schedule_dict(rows):
    """{decision time: action} or {time: (action, CL target before the action)} from a recorded decision log."""
    return {int(round(r[0])): (int(r[1]), float(r[2])) if len(r) > 2 else int(r[1]) for r in rows}


def make_env(sc, tg, morph=True, kg=None):
    from .guided import make
    return make(sc, tg, morph, kg=kg)


def candidate_job(kw):
    sc, tg = kw['case']
    dec = []
    env = fly(make_env(sc, tg, kw['morph'], kg=kw.get('kg')), kw['chain'], log=dec)
    return dict(env.summary(), schedule=dec)


def end_info(env):
    """Raw end quantities of a flight (v4e: stored with every label, so any reward can be computed afterwards)."""
    dD, dV = env.errors()
    return dict(G_end=env.G, dD=float(dD), dV=float(dV), failed=bool(env.failed), reason=env.reason,
                min_margin=float(env.min_margin))


def first_cl(env, a, morph):
    """First executed chain CL of action a at env's state (the certifier's first choice), None off the chain."""
    if not hasattr(env, 'preferred_chain_cl'):
        return None
    return env.preferred_chain_cl(env.cl_t+F.world(morph)['cl_levels'][F.decode(a, morph)[0]])


def branch_job(kw):
    from .policy import distinct_cl
    sc, tg = kw['case']
    morph = kw['morph']
    sched = schedule_dict(kw['schedule'])
    env = make_env(sc, tg, morph, kg=kw.get('kg'))
    mode = kw.get('mode')
    rows, prefix = [], []
    for t_b in kw['times']:
        fly(env, kw['chain'], schedule=sched, until=t_b)
        if env.done:
            break
        f = env.features(extra=True)
        e0 = sched[int(round(t_b))]
        a0 = int(e0[0]) if isinstance(e0, tuple) else int(e0)
        prefix.append((t_b, a0, f))
        cands = alternatives(a0, t_b, kw['sweep'], morph)
        if config.load()['training'].get('alternatives') == 'full' and not kw.get('all_cl'):
            cands = distinct_cl(env, a0, cands, morph)
        for a in cands:
            b = fly(env.fork(), kw['chain'], override=(t_b, a, kw.get('hold', 1)), schedule=sched, mode=mode)
            rows.append(dict(case=kw['case_id'], t=t_b, action=int(a), base_action=a0, features=f,
                             cl_first=first_cl(env, a, morph), cl_first_base=first_cl(env, a0, morph), **end_info(b)))
    return dict(rows=rows, prefix=prefix)


def fly_set(chain, cases, morph, workers, kg=None):
    return pool_map([('candidate', dict(case=c, chain=chain, morph=morph, kg=kg)) for c in cases], workers)


def set_stats(res):
    return float(np.mean([r['G'] for r in res])), int(sum(not r['feasible'] for r in res)), \
        int(sum(r['hit'] for r in res))


# ------------------------------------------------------------------------------------------- schedule
def state_times(iteration, states, stride, decision=12., horizon=1200., mix=False, late=0, late_from=1008., key=0):
    """Decision times labelled at one visit of a case (iteration = the case's visit number with per-case offsets).
    Default: one offset for all slots (v4d: the first visit only saw times 0, 96, 192, ..., all right after a prediction).
    mix (v4e): slot j gets the offset decision*((visit+j) mod stride/decision), so every visit contains all four ages of
    the 48 s prediction and eight visits still cover every decision time. late: extra times from late_from on (end phase)."""
    n = int(round(stride/decision))
    if mix:
        out = [decision*((iteration+j) % n)+stride*j for j in range(states)]
    else:
        out = [decision*(iteration % n)+stride*j for j in range(states)]
    out = [t for t in out if t <= horizon-decision+1e-9]
    m = int(round((horizon-late_from)/decision))
    for k in range(int(late)):
        t = late_from+decision*((iteration*7+key*3+k*5) % m)
        if all(abs(t-u) > 1e-6 for u in out):
            out.append(t)
    return sorted(out)


def improvable_fraction(new, min_advantage):
    states = sorted({(x['case'], x['t']) for x in new})
    if not states:
        return 1.
    return sum(1 for s in states if max(x['advantage'] for x in new if (x['case'], x['t']) == s) > min_advantage)/len(states)


def stop_reason(history, patience, sweeps=2, stall=3, no_acceptance_iterations=None):
    n = 0
    for r in reversed(history):
        if r['accepted'] or r['positive_pairs'] or r['invalid']:
            break
        n += 1
    if n >= patience*sweeps:
        return f'{sweeps} clean sweeps ({n} iterations): no positive pair, no violating branch, no acceptance'
    limit = patience*stall if no_acceptance_iterations is None else int(no_acceptance_iterations)
    if len(history) >= limit and not any(r['accepted'] for r in history[-limit:]):
        return f'no candidate accepted in {limit} iterations'
    return None


# ------------------------------------------------------------------------------------------- pi0
def initial_stage(morph, kg, start, workers, cases):
    """First policy stage, cached in runs/<tag>/<library>/start_<morph|fixed>_kg<kg>.json.

    Every constant action is flown on every training case (with the variant's execution gain):
      single  the action with the highest mean return             -> dict(kind='constant', action)
      lookup  for every training case the action with the highest return; a flight uses the entry whose target
              is nearest to its own target                        -> dict(kind='lookup', targets, actions)"""
    from .baselines import constant_table
    path = config.runs_dir()/f"start_{'morph' if morph else 'fixed'}_kg{kg:g}.json"
    if path.exists():
        tab = load_json(path)
    else:
        G, viol = constant_table(cases, workers, morph, kg)
        tab = dict(G=G.tolist(), violations=viol.tolist(), targets=[[c[1].range_km, c[1].speed_mps] for c in cases],
                   kg=kg, morph=morph)
        save_json(path, tab)
    G = np.asarray(tab['G'])                                   # [action, case]
    if start == 'single':
        a = int(np.argmax(G.mean(1)))
        return dict(kind='constant', action=a, decoded=F.decode(a, morph))
    return dict(kind='lookup', targets=tab['targets'], actions=[int(a) for a in np.argmax(G, 0)])


# ------------------------------------------------------------------------------------------- training
def _log(msg):
    print(msg, flush=True)


def train(variant, seed, workers=4, out=None, iterations=None, cases=None, pi0=None, overrides=None, log=_log):
    """overrides / cases / pi0 (an action index or a stage dict): only for the tests; runs use the configuration."""
    from .region import training_cases
    cfg = config.load()
    tr = dict(cfg['training'], **(overrides or {}))
    v = VARIANTS[variant]
    morph, inputs = v['morph'], input_index(v['inputs'])
    kg = variant_kg(v)
    out = Path(out or config.runs_dir()/'train'/f'{variant}_s{seed}')
    out.mkdir(parents=True, exist_ok=True)
    path = out/'state.json'
    iterations = tr['iterations'] if iterations is None else iterations
    patience = int(tr['stride_s']//cfg['mission']['decision_s'])
    n_actions = F.n_actions(morph)
    ident = training_identity(cfg)
    if path.exists():
        st = load_json(path)
        cases = [case_from_json(c) for c in st['cases']]
        if 'run_identity' in st and st['run_identity'] != ident and not os.environ.get('TARGET_RL_ALLOW_RESUME'):
            raise RuntimeError(f'{path}: the configuration, chain runtime or code changed since this training state was '
                               'written; delete it to start again (or set TARGET_RL_ALLOW_RESUME=1 to continue anyway)')
    else:
        cases = cases or training_cases()
        if v['start'] == 'rule':
            cfg_ = config.load()
            if cfg_.get('guidance', {}).get('kind') not in ('rel_pred', 'chain'):
                raise ValueError('variants rel/relfixed need the study R configuration (TARGET_RL_CONFIG=configs/study_r.yaml)')
            first = dict(kind='pfb', morph=morph, **cfg_['start_rule'])
        elif v['start'] == 'plan':
            from .guided import enabled, plan_action
            if not enabled():
                raise ValueError('variant pcguided needs the study A configuration (TARGET_RL_CONFIG=configs/study_a.yaml)')
            first = dict(kind='plan', action=plan_action(morph))
        elif pi0 is None:
            first = initial_stage(morph, kg, v['start'], workers, cases)
        else:
            first = pi0 if isinstance(pi0, dict) else dict(kind='constant', action=int(pi0))
        st = dict(variant=variant, seed=seed, iteration=0, policy_version=0, chain=[first], run_identity=ident,
                  cases=[case_to_json(c) for c in cases], label_archive=[], history=[],
                  settings=dict(inputs=list(v['inputs']), morph=morph, score=v['score'], kg=kg, start=v['start'],
                                training=tr))
    if st.get('converged'):
        log(f"[{variant} s{seed}] already finished: {st['converged']['reason']}")
        return st
    held = bool(tr.get('held_out_acceptance'))      # v3b: a candidate must also improve on held-out acceptance cases
    if held and 'acc_cases' not in st:
        from .region import v2_cases
        st['acc_cases'] = [case_to_json(c) for c in v2_cases('accept')]
    acc_cases = [case_from_json(c) for c in st['acc_cases']] if held else []
    if held and 'acc_G' not in st:
        st['acc_G'], st['acc_violations'], st['acc_hits'] = set_stats(fly_set(st['chain'], acc_cases, morph, workers, kg))
        save_json(path, st)
        log(f"[{variant} s{seed}] pi0 on {len(acc_cases)} acceptance cases: mean G {st['acc_G']:.4f}, hits {st['acc_hits']}, "
            f"violations {st['acc_violations']}")
    if 'G' not in st:
        res = fly_set(st['chain'], cases, morph, workers, kg)
        st['G'], st['violations'], st['hits'] = set_stats(res)
        st['schedules'] = [r['schedule'] for r in res]
        st['case_G'] = [r['G'] for r in res]
        save_json(path, st)
        log(f"[{variant} s{seed}] pi0: mean G {st['G']:.4f}, hits {st['hits']}/{len(cases)}, "
            f"violations {st['violations']}")
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(cases)))
    stop_at = min(st['iteration']+iterations, tr['iterations'])
    while st['iteration'] < stop_at:
        i = st['iteration']
        t0 = time.perf_counter()
        k = tr['scenarios_per_iteration']
        pick = [int(order[(i*k+j) % len(order)]) for j in range(k)]
        dec, hor = cfg['mission']['decision_s'], cfg['mission']['duration_s']
        if tr.get('per_case_offsets'):
            # v4d: each case advances its own time offset on every visit (v4c: the offset followed the iteration and the
            # case order repeated with the same period, so a case always got the same decision times)
            visits = st.setdefault('visits', {})
            times_of = {c: state_times(visits.get(str(c), 0), tr['states'], tr['stride_s'], dec, hor,
                                       mix=bool(tr.get('phase_mix')), late=int(tr.get('late_states', 0)), key=c)
                        for c in pick}
            for c in pick:
                visits[str(c)] = visits.get(str(c), 0)+1
        else:
            times_of = {c: state_times(i, tr['states'], tr['stride_s'], dec, hor) for c in pick}
        sweep = i//patience
        jobs = [('branch', dict(case=cases[c], case_id=c, chain=st['chain'], times=[t], sweep=sweep,
                                schedule=st['schedules'][c], morph=morph, kg=kg)) for c in pick for t in times_of[c]]
        res = pool_map(jobs, workers)
        new = []
        for w in res:
            for t, a0, f in w['prefix']:
                new.append(dict(case=None, t=float(t), features=f, action=a0, base_action=a0, advantage=0.))
        rows = [r for w in res for r in w['rows']]
        for r in rows:
            new.append(dict(case=r['case'], t=r['t'], features=r['features'], action=r['action'],
                            base_action=r['base_action'], advantage=r['G_end']-st['case_G'][r['case']],
                            **{k: r[k] for k in ('dD', 'dV', 'failed', 'cl_first', 'cl_first_base') if k in r}))
        n_fail = sum(r['failed'] for r in rows)
        n_pos = sum(1 for x in new if x['action'] != x['base_action'] and x['advantage'] > tr['min_advantage'])
        version = st['policy_version']
        for x in new:
            x['v'] = version
        st['label_archive'] += new
        fit_labels, fit_w = retained_labels(st['label_archive'], version, LABEL_KEEP, LABEL_DECAY)
        st['label_archive'] = fit_labels
        members, fit = fit_ensemble(fit_labels, seed*1000+i, n_actions, inputs, tr['hidden'], fit_w, workers)
        label_times = sorted({float(x['t']) for x in fit_labels})
        specs = [st['chain']+[dict(kind='model', run=f'{variant}_s{seed}', members=members, margin=m, iteration=i,
                                   times=label_times, window=tr['window_s'], score=v['score'], inputs=inputs)]
                 for m in sorted(tr['margins'])]
        allc = cases+acc_cases
        cres = pool_map([('candidate', dict(case=c, chain=ch, morph=morph, kg=kg)) for ch in specs for c in allc],
                        workers)
        n, na = len(cases), len(allc)
        cands = []
        for j, ch in enumerate(specs):
            part = cres[j*na:j*na+n]
            G, viol, hits = set_stats(part)
            c = dict(chain=ch, G=G, violations=viol, hits=hits, part=part, margin=ch[-1]['margin'])
            if held:
                c['acc_G'], c['acc_violations'], c['acc_hits'] = set_stats(cres[j*na+n:(j+1)*na])
            cands.append(c)
        ok = [c for c in cands if c['violations'] <= st['violations']]
        gate = tr.get('acceptance', {}) or {}
        min_gain = float(gate.get('min_gain', 1e-9))
        if gate.get('no_hit_loss'):  # v4e: no fewer hits on either set (v4d accepted +5e-6 mean return, hits unchanged)
            ok = [c for c in ok if c['hits'] >= st['hits'] and (not held or c['acc_hits'] >= st['acc_hits'])]
        if held:     # better on the training cases AND on the held-out acceptance cases, no more violations on either; best on the held-out
            ok = [c for c in ok if c['G'] > st['G']+1e-9 and c['acc_G'] > st['acc_G']+min_gain
                  and c['acc_violations'] <= st['acc_violations']]
            best = max(ok, key=lambda c: c['acc_G']) if ok else None
        else:
            best = max(ok, key=lambda c: c['G']) if ok else None
        accepted = bool(best and best['G'] > st['G']+1e-9)
        rec = dict(iteration=i, cases=pick, labels=len(new), invalid=n_fail, positive_pairs=n_pos,
                   improvable_fraction=improvable_fraction([x for x in new if x['case'] is not None],
                                                           tr['min_advantage']),
                   G_before=st['G'], accepted=accepted, fit=fit, wall_s=None,
                   candidates=[dict(margin=c['margin'], G=c['G'], violations=c['violations'], hits=c['hits'],
                                    **({k: c[k] for k in ('acc_G', 'acc_violations', 'acc_hits')} if held else {}))
                               for c in cands])
        if accepted:
            st['chain'], st['G'], st['violations'], st['hits'] = best['chain'], best['G'], best['violations'], best['hits']
            st['schedules'] = [r['schedule'] for r in best['part']]
            st['case_G'] = [r['G'] for r in best['part']]
            st['policy_version'] = version+1
            rec['accepted_margin'] = best['margin']
            if held:
                st['acc_G'], st['acc_violations'], st['acc_hits'] = best['acc_G'], best['acc_violations'], best['acc_hits']
        rec['wall_s'] = time.perf_counter()-t0
        st['history'].append(rec)
        st['iteration'] = i+1
        reason = stop_reason(st['history'], patience, no_acceptance_iterations=tr.get('no_acceptance_iterations'))
        if reason or st['iteration'] >= tr['iterations']:
            st['converged'] = dict(iteration=i, reason=reason or 'iteration limit', G=st['G'])
        save_json(path, st)
        log(f"[{variant} s{seed}] iter {i}: {len(new)} labels, {n_pos} positive, {n_fail} violating branches; "
            + (f"accepted margin {best['margin']:g}" if accepted else 'kept')
            + f"; mean G {st['G']:.4f}, hits {st['hits']}/{n}, violations {st['violations']}"
            + (f"; acceptance set G {st['acc_G']:.4f}, hits {st['acc_hits']}/{len(acc_cases)}, violations {st['acc_violations']}"
               if held else '') + f" ({rec['wall_s']:.0f} s)")
        if st.get('converged'):
            break
    return st


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--variant', choices=sorted(VARIANTS))
    p.add_argument('--seed', type=int)
    p.add_argument('--pi0', action='store_true',
                   help='only build the initial-policy tables of the configured variants (constant actions on all cases)')
    p.add_argument('--variants', default=None, help='with --pi0: variants to build tables for (default: configured)')
    p.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    p.add_argument('--iterations', type=int, default=None, help='iterations in this call (default: up to the limit)')
    a = p.parse_args(argv)
    if not a.pi0 and (a.variant is None or a.seed is None):
        p.error('--variant and --seed are required')
    try:
        if a.pi0:
            from .region import training_cases
            cases = training_cases()
            done = set()
            names = (a.variants.replace(',', ' ').split() if a.variants else config.load()['experiment']['variants'])
            for name in names:
                v = VARIANTS[name]
                key = (v['morph'], variant_kg(v))
                if key in done:
                    continue
                done.add(key)
                for start in ('single', 'lookup'):
                    st = initial_stage(v['morph'], variant_kg(v), start, a.workers, cases)
                    desc = (f"action {st['action']} = (CL level, w level) {F.decode(st['action'], v['morph'])}"
                            if st['kind'] == 'constant' else f"lookup table of {len(st['actions'])} targets, "
                            f"{len(set(st['actions']))} distinct actions")
                    print(f"pi0 ({'morphing' if v['morph'] else 'fixed'}, kg {variant_kg(v):g}, {start}): {desc}", flush=True)
        else:
            train(a.variant, a.seed, a.workers, iterations=a.iterations)
    finally:
        from .parallel import close
        close()


if __name__ == '__main__':
    main()
