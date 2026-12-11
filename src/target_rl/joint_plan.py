"""V4Q diagnostic controllers; the certified execution chain is not modified.

All controller outputs are ordinary action indices for RecordedChainFlight.step.
Only the existing nominal fast model is used inside optimization. No learned
selector, future disturbance, or truth rollout is used to choose an action.
"""
from __future__ import annotations

from copy import deepcopy
import time

import numpy as np
from scipy.optimize import minimize

from . import baselines as B, config, flight as F, policy


PHASES = (300., 600., 900.)
CYCLE = 48.
MARGIN = .005


def methods():
    rows = []
    for name, tb, iw, scale in (
        ('Q01', 800, 1, 1), ('Q02', 800, 2, 1), ('Q03', 800, 3, 1),
        ('Q04', 800, 4, 1), ('Q05', 600, 2, 1), ('Q06', 600, 4, 1),
        ('Q07', 800, 3, .5), ('Q08', 800, 3, 2),
    ):
        rows.append(dict(id=name, kind='pfb', aim_D_km=5., t_brake=tb,
                         v_brake=0., i_w_brake=iw, d1=4.*scale, d2=15.*scale))
    rows.extend([
        dict(id='Q09', kind='numerical', phases=list(PHASES), maxfev=150),
        dict(id='Q10', kind='joint_pc', phases=list(PHASES), predict_w0=True),
        dict(id='Q11', kind='joint_pc', phases=list(PHASES), predict_w0=False),
        dict(id='Q12', kind='legacy_pc', phases=[400., 800.]),
    ])
    return rows


def phase(t, phases=PHASES):
    return int(np.searchsorted(phases, t+1e-9, side='right'))


def nearest_index(values, value):
    """Deterministic nearest action; mathematical ties choose the lower index."""
    distance = np.abs(np.asarray(values, float)-float(value))
    return int(np.flatnonzero(distance <= distance.min()+1e-12)[0])


def action_to_target(env, cl_target, requested_w):
    ic = nearest_index(env.w['cl_levels'], float(cl_target)-env.cl_t)
    iw = nearest_index(env.w['w_levels'], requested_w)
    return F.encode(ic, iw, getattr(env, 'morph', True))


def planned_target(env, u, phases, kind='cl'):
    k = phase(env.t, phases)
    n = len(phases)+1
    if kind == 'cl':
        cl = float(u[k])
    else:
        p = env.w['prot']
        # ChainFlight.desired_cl applies -kg*gamma itself. Return the target
        # before that feedback, avoiding an accidental double subtraction.
        cl = F.law_cl(env.w['model'], env.x, env.q(), u[k], env.w['qmax'],
                      p['kp'], p['kg']) + env.kg*env.x[2]
    return cl, float(u[n+k])


def nominal_prediction(env, u, phases=PHASES, kind='cl', w0=False, horizon=None, copy=None):
    """Nominal prediction only: current measured rho and estimated kL/kD.

    Nominal morphing remains instantaneous/continuous as in the inherited
    model; actual execution uses the untouched certified eight-second morph.
    CL requests obey the original twelve-second incremental action interface.
    copy(env), if given, replaces env._nominal_copy() as the predicted vehicle.
    """
    tick = time.perf_counter()
    p = env._nominal_copy() if copy is None else copy(env)
    p.cl_t = float(env.cl_t)
    end = env.w['T'] if horizon is None else min(env.t+horizon, env.w['T'])
    held = dict(next=env.t, target=p.cl_t)

    def command(q):
        desired, wl = planned_target(q, u, phases, kind)
        if q.t >= held['next']-1e-9:
            ic = nearest_index(q.w['cl_levels'], desired-held['target'])
            held['target'] = float(np.clip(held['target']+q.w['cl_levels'][ic], *q.w['cl_clip']))
            held['next'] = q.t+q.w['decision']
        return held['target']-q.kg*q.x[2], (0. if w0 else wl)

    error = None
    try:
        F.TargetFlight.advance(p, end-p.t, command)
    except (ValueError, FloatingPointError, OverflowError, ZeroDivisionError) as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
    endpoint = [float(p.range_km()), float(p.x[1])]
    complete = bool(error is None and not p.failed and p.t >= end-1e-6 and np.isfinite(endpoint).all())
    return dict(endpoint=endpoint, t_end=float(p.t), complete=complete,
                feasible=bool(complete and p.min_margin >= MARGIN),
                min_margin=float(p.min_margin), reason=p.reason, error=error,
                wall_s=time.perf_counter()-tick, w0=bool(w0), horizon=float(end-env.t))


class JointController:
    def __init__(self, specification, env, emit=None):
        self.spec = deepcopy(specification)
        self.emit = emit or (lambda row: None)
        self.next_cycle = 0.
        self.n_predictions = 0
        self.prediction_wall_s = 0.
        self.optimization_wall_s = 0.
        self.cycles = 0
        self.phases = tuple(self.spec.get('phases', PHASES))
        self.kind = self.spec['kind']
        self.u = np.array([env.cl_t]*4+[0.]*4, float)
        self.legacy = None
        self.optimization_stop = None
        self.candidate_log = []
        if self.kind in ('legacy_pc', 'legacy_pc_fixed'):
            self.legacy = B.PredictorCorrector('pc_strong_fixed' if self.kind == 'legacy_pc_fixed'
                                               else 'pc_strong')
            self.u = self.legacy.u.copy()
            # Only its prediction adapter changes: the old optimizer, bounds,
            # differences, cost scales and iteration counts are retained.
            self.legacy._predict = self._legacy_prediction

    def _predict(self, env, u, w0=None, horizon=None, tag='trial'):
        w0 = self.spec.get('predict_w0', False) if w0 is None else w0
        row = nominal_prediction(env, u, self.phases,
                                 'r' if self.kind in ('legacy_pc', 'legacy_pc_fixed') else 'cl', w0, horizon)
        self.n_predictions += 1
        self.prediction_wall_s += row['wall_s']
        self.emit(dict(kind='nominal_prediction', method=self.spec['id'], t=float(env.t),
                       parameters=np.asarray(u).tolist(), purpose=tag, **row))
        return row

    def _legacy_prediction(self, env, u):
        self.legacy.n_predictions += 1
        row = self._predict(env, u)
        self.legacy._last_prediction_detail = row
        return np.asarray(row['endpoint']), row['feasible'], row['complete']

    @staticmethod
    def _score(row, env):
        if not row['complete']:
            return float('inf')
        e = (np.asarray(row['endpoint'])-[env.target.range_km, env.target.speed_mps])/[5., 25.]
        return float(e@e)

    def _joint_correct(self, env):
        n = len(self.phases)+1
        lo = np.array([env.w['cl_clip'][0]]*n+[0.]*n)
        hi = np.array([env.w['cl_clip'][1]]*n+[1.]*n)
        k = phase(env.t, self.phases)
        free = list(range(k, n))+list(range(n+k, 2*n))
        u = np.clip(self.u.copy(), lo, hi)
        iterations = 4 if env.t == 0 else 1
        stop = 'iteration_budget'
        for it in range(iterations):
            base = self._predict(env, u, tag=f'gn_{it}_base')
            if not base['complete']:
                stop = 'incomplete_base_prediction_retained'
                break
            e = (np.asarray(base['endpoint'])-[env.target.range_km, env.target.speed_mps])/[5., 25.]
            J = np.zeros((2, len(free)))
            jac_ok = True
            for c, j in enumerate(free):
                d = .0025 if j < n else .2
                uu = u.copy()
                uu[j] = u[j]+d if u[j]+d <= hi[j] else u[j]-d
                trial = self._predict(env, uu, tag=f'gn_{it}_diff_{j}')
                if not trial['complete']:
                    jac_ok = False
                    continue
                J[:, c] = (np.asarray(trial['endpoint'])-base['endpoint'])/[5., 25.]/(uu[j]-u[j])
            if not jac_ok or not np.isfinite(J).all():
                stop = 'invalid_finite_difference_retained'
                break
            delta = np.linalg.lstsq(J, -e, rcond=None)[0]
            limit = np.array([.01 if j < n else .3 for j in free])
            delta = np.clip(delta, -limit, limit)
            accepted = False
            for frac in (1., .5, .25):
                un = u.copy()
                un[free] = np.clip(u[free]+frac*delta, lo[free], hi[free])
                new = self._predict(env, un, tag=f'gn_{it}_line_{frac}')
                if new['feasible'] and (not base['feasible'] or self._score(new, env) <= self._score(base, env)+1e-12):
                    u, accepted = un, True
                    break
            self.emit(dict(kind='correction', t=env.t, iteration=it, accepted=accepted,
                           parameters=u.tolist(), scaled_error=e.tolist()))
            if not accepted:
                stop = 'no_feasible_nonworsening_step'
                break
        self.u, self.optimization_stop = u, stop

    def _numerical(self, env):
        n = len(self.phases)+1
        bounds = [tuple(env.w['cl_clip'])]*n+[(0., 1.)]*n
        best = dict(score=float('inf'), u=self.u.copy())
        def objective(u):
            row = self._predict(env, u, tag='nelder_mead')
            score = self._score(row, env)
            if row['feasible'] and score < best['score']:
                best.update(score=score, u=np.asarray(u).copy())
            return score if row['feasible'] else 1e9+(env.w['T']-row['t_end'])*1e3
        simplex = np.tile(self.u, (2*n+1, 1))
        for j in range(2*n):
            simplex[j+1, j] = np.clip(simplex[j+1, j]+(.005 if j < n else .2), *bounds[j])
        result = minimize(objective, self.u, method='Nelder-Mead', bounds=bounds,
                          options=dict(maxfev=self.spec['maxfev'], initial_simplex=simplex,
                                       xatol=1e-5, fatol=1e-5))
        self.u = best['u']
        self.optimization_stop = dict(message=str(result.message), nfev=int(result.nfev),
                                      status=int(result.status), success=bool(result.success),
                                      found_feasible=bool(np.isfinite(best['score'])))

    def prepare(self, env, label_diagnostics=False):
        if self.kind == 'pfb' or env.t < self.next_cycle-1e-9:
            return
        tick = time.perf_counter()
        if self.kind in ('legacy_pc', 'legacy_pc_fixed'):
            if label_diagnostics:
                detail = {}
                self.legacy.correct(env, self.legacy.pc['newton_first'] if env.t == 0 else self.legacy.pc['newton'],
                                    diagnostics=detail)
                self.last_label_diagnostic = detail
            else:
                self.legacy.correct(env, self.legacy.pc['newton_first'] if env.t == 0 else self.legacy.pc['newton'])
            self.u = self.legacy.u.copy()
            self.optimization_stop = 'legacy_iteration_budget'
        elif self.kind == 'numerical':
            self._numerical(env)
        else:
            self._joint_correct(env)
        self.cycles += 1
        self.next_cycle = float('inf') if self.kind == 'numerical' else env.t+CYCLE
        self.optimization_wall_s += time.perf_counter()-tick
        self.emit(dict(kind='selected_plan', method=self.spec['id'], t=env.t,
                       parameters=self.u.tolist(), phases=self.phases,
                       next_replan=self.next_cycle, stop=self.optimization_stop))

    def action(self, env):
        self.prepare(env)
        if self.kind == 'pfb':
            stage = dict(config.load()['start_rule'], **self.spec)
            stage.update(kind='pfb', morph=env.morph)
            return policy.initial_action(stage, env.features(extra=True))
        cl, wl = planned_target(env, self.u, self.phases,
                                'r' if self.kind in ('legacy_pc', 'legacy_pc_fixed') else 'cl')
        return action_to_target(env, cl, wl)

    def short_predictions(self, env):
        """Paired same-state calibration over the next *fixed* 48-s window.

        Receding-horizon controllers are not recalibrated mid-window. Rule-based
        methods do not have a fixed scheduled plan and are omitted here.
        """
        if self.kind == 'pfb':
            return None
        self.prepare(env)
        return dict(t=env.t, t_target=min(env.t+CYCLE, env.w['T']),
                    plan=self._predict(env, self.u, w0=False, horizon=CYCLE, tag='calibration_plan'),
                    no_brake=self._predict(env, self.u, w0=True, horizon=CYCLE, tag='calibration_no_brake'))

    def summary(self):
        return dict(nominal_predictions=self.n_predictions, nominal_prediction_wall_s=self.prediction_wall_s,
                    optimization_wall_s=self.optimization_wall_s, optimization_cycles=self.cycles,
                    final_parameters=self.u.tolist(), optimization_stop=self.optimization_stop)
