"""Strong PC with a drag model learned from certified flight measurements.

The strong PC predicts the terminal state with the fast nominal model scaled by
the online drag estimate. Measured flights show that the ratio of the actual
drag to that model changes systematically with Mach number, lift coefficient
and morph level, so a scale measured at the current state is a biased estimate
of the drag later in the flight. Here the within-flight shape of that ratio is
learned from strong-PC flights on dedicated model-fit scenarios:

    log(measured drag / (q S CD_fast(M, CL, w_req))) = a_flight + h(M, CL, w_req)
    log(measured drag / (q S CD_lib))                = a_flight + g(M, CL, w_eff)

a_flight absorbs the unknown scenario factor and is never learned. In flight,
a_flight is estimated from the existing online estimate (log kD_est - g at the
current executed state) and the predictor flies k_hat * CD_fast * exp(h).
The PC equations, optimizer, bounds, iteration counts, certified execution
chain, hidden truth plant and task are unchanged; only the drag inside the
controller's own nominal prediction differs.
"""
from __future__ import annotations

from copy import deepcopy
import dataclasses
import math
import time

import numpy as np

from target_rl import flight as F
from target_rl.joint_plan import JointController, action_to_target, nominal_prediction, planned_target
from target_rl.plan_identity import content_hash

SCHEMA = 'v4r-learned-drag-residual/1'
TELEMETRY_SCHEMA = 'v4r-drag-telemetry/1'
SPEC = dict(id='v4r_pc_learned_drag', kind='legacy_pc', phases=[400., 800.])
BASIS_NAMES = ('m', 'c', 'w', 'm2', 'c2', 'w2', 'mc', 'mw', 'cw', 'mw2', 'cw2', 'm2w')
TELEMETRY_COLUMNS = ('t_after_step', 'h0', 'V0', 'gamma0', 's0', 'h1', 'V1', 'gamma1', 's1', 'CL_lib', 'CD_lib',
                     'k_rho_measured', 'dt', 'w_requested', 'kL_est_before', 'kD_est_before')
LOG_CLIP = 0.7
SCALE_BOUNDS = (0.5, 2.0)


def basis(mach, cl, w):
    mach, cl, w = np.broadcast_arrays(np.asarray(mach, float), np.asarray(cl, float), np.asarray(w, float))
    m = (mach-6.)/2.
    c = (cl-.06)/.04
    return np.stack([m, c, w, m*m, c*c, w*w, m*c, m*w, c*w, m*w*w, c*w*w, m*m*w], axis=-1)


# ---------------------------------------------------------------------------------------------- telemetry
_SINKS = {}


class RecordingEstimator(F.LoadEstimator):
    """The unchanged online estimator; the actual flight's own instance also logs its inputs.

    Copies made for predictions are different objects and are never recorded.
    """

    def add(self, w, x0, x1, cl, cd_nom, k_rho_measured, dt):
        sink = _SINKS.get(id(self))
        if sink is not None and sink[0].est is self:
            env, rows = sink
            kl, kd = self.values
            rows.append([float(env.t), *map(float, x0), *map(float, x1), float(cl), float(cd_nom),
                         float(k_rho_measured), float(dt), float(env.w_cur), float(kl), float(kd)])
        return super().add(w, x0, x1, cl, cd_nom, k_rho_measured, dt)


def attach_recorder(env):
    old = env.est
    if type(old) is not F.LoadEstimator or len(old.num) != 2 or len(old.den) != 2:
        raise ValueError('Unexpected estimator state')
    rec = RecordingEstimator(forget=old.forget)
    rec.num, rec.den = list(old.num), list(old.den)
    if vars(rec) != vars(old):
        raise ValueError('Recorder must start from the identical estimator state')
    env.est = rec
    rows = []
    _SINKS[id(rec)] = (env, rows)
    return rows


def detach_recorder(env):
    _SINKS.pop(id(env.est), None)


def telemetry_flight(case, cfg, model=None, certifier_q_margin=None):
    """One certified flight returning its outcome and per-0.5 s estimator inputs.

    Without a model this is the unchanged strong PC; with one it is the learned-drag PC
    (on-policy data for the next model fit).
    """
    from .flights import pc_flight, new_flight
    from . import flights as FL
    created = []

    def tracked(case_, morph, evidence_path=None, metadata=None):
        env = new_flight(case_, morph, evidence_path, metadata)
        created.append((env, attach_recorder(env)))
        return env
    FL.new_flight = tracked
    try:
        if model is None:
            out = pc_flight(case, True, cfg)
        else:
            out = learned_pc_flight(case, cfg, model, None, certifier_q_margin)
    finally:
        FL.new_flight = new_flight
        for env, _ in created:
            detach_recorder(env)
    if len(created) != 1:
        raise RuntimeError('Telemetry flight must create exactly one environment')
    return out['result'], np.asarray(created[0][1], float)


def measurements(rows, world=None):
    """Measured drag ratio, Mach, CL, requested and effective morph levels, from estimator inputs only."""
    w = world or F.world(True)
    model, drag = w['model'], w['drag']
    out = []
    for r in np.asarray(rows, float):
        t, h0, V0, g0, s0, h1, V1, g1, s1, cl, cd, kr, dt, wreq, kl, kd = r
        xm = [(h0+h1)/2, (V0+V1)/2, (g0+g1)/2, (s0+s1)/2]
        _, q = model.rhs(xm, cl, cd, kr)
        grav = model.atm.gravity(xm[0])
        d_hat = -model.m*(V1-V0)-model.m*grav*math.sin(xm[2])*dt
        den = q['q_dyn']*model.S*dt
        mach = xm[1]/model.atm.speed_of_sound(xm[0])
        lo, hi = drag.cd(mach, cl, 0.), drag.cd(mach, cl, 1.)
        out.append([t, mach, cl, wreq, (cd-lo)/(hi-lo) if hi-lo > 1e-9 else 0., d_hat/den, cd,
                    drag.cd(mach, cl, wreq), kd])
    a = np.asarray(out, float).reshape(-1, 9)
    return a[(a[:, 5] > 0) & np.isfinite(a).all(axis=1)]


# ---------------------------------------------------------------------------------------------- fitting
def _within_fit(groups, y, X, ridge=1e-6):
    Xd, yd = X.copy(), y.copy()
    for g in np.unique(groups):
        s = groups == g
        Xd[s] -= X[s].mean(axis=0)
        yd[s] -= y[s].mean()
    return np.linalg.solve(Xd.T@Xd+ridge*np.eye(X.shape[1]), Xd.T@yd)


def _within_r2(groups, y, X, beta):
    res = tot = 0.
    for g in np.unique(groups):
        s = groups == g
        yy = y[s]-y[s].mean()
        pp = X[s]@beta
        res += ((yy-(pp-pp.mean()))**2).sum()
        tot += (yy**2).sum()
    return float(1-res/tot)


def fit_model(flights, holdout_frac=.25, seed=20261207, fit_identity=None):
    """flights: list of (case_id, measurement array). Holdout is by whole disturbance scenario."""
    if len(flights) < 8:
        raise ValueError('Too few model-fit flights')
    names = [c for c, _ in flights]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate model-fit flight')
    scen = np.array([c.rsplit('_', 1)[0] for c in names])
    uniq = np.unique(scen)
    rng = np.random.default_rng(seed)
    hold = set(rng.choice(uniq, int(round(len(uniq)*holdout_frac)), replace=False).tolist())
    data = [m for _, m in flights]
    groups = np.concatenate([np.full(len(m), i) for i, m in enumerate(data)])
    is_hold = np.concatenate([np.full(len(m), scen[i] in hold) for i, m in enumerate(data)])
    A = np.concatenate(data)
    out = dict(schema=SCHEMA, basis=list(BASIS_NAMES), log_clip=LOG_CLIP, scale_bounds=list(SCALE_BOUNDS),
               n_flights=len(data), n_measurements=int(len(A)), holdout_scenarios=sorted(hold),
               fit_identity=fit_identity, fit_cases=sorted(names))
    for key, y, X in (('h', np.log(A[:, 5]/A[:, 7]), basis(A[:, 1], A[:, 2], A[:, 3])),
                      ('g', np.log(A[:, 5]/A[:, 6]), basis(A[:, 1], A[:, 2], np.clip(A[:, 4], 0., 1.)))):
        tr = ~is_hold
        b_tr = _within_fit(groups[tr], y[tr], X[tr])
        beta = _within_fit(groups, y, X)
        icpt = np.array([np.mean(y[groups == g]-X[groups == g]@beta) for g in np.unique(groups)])
        out[key] = dict(beta=beta.tolist(), train_within_r2=_within_r2(groups[tr], y[tr], X[tr], b_tr),
                        holdout_within_r2=_within_r2(groups[is_hold], y[is_hold], X[is_hold], b_tr),
                        intercept_mean=float(icpt.mean()), intercept_sd=float(icpt.std()))
    out['prior_log_scale'] = out['g']['intercept_mean']
    out['sha256'] = content_hash(out)
    return out


def verify_model(model):
    from . import drag_nn
    if model.get('schema') == drag_nn.SCHEMA:
        return drag_nn.verify_nn_model(model)
    if model.get('schema', '').startswith('v4r-mbrl-policy/'):
        from . import policy_control
        return policy_control.verify_policy(model)
    if model.get('schema') != SCHEMA or model.get('sha256') != content_hash({k: v for k, v in model.items()
                                                                           if k != 'sha256'}):
        raise ValueError('Learned drag model identity mismatch')
    if tuple(model['basis']) != BASIS_NAMES or len(model['h']['beta']) != len(BASIS_NAMES) or \
            len(model['g']['beta']) != len(BASIS_NAMES):
        raise ValueError('Learned drag model basis mismatch')
    for key in ('h', 'g'):
        if not np.isfinite(model[key]['beta']).all():
            raise ValueError('Nonfinite learned drag model')
    return model


# ---------------------------------------------------------------------------------------------- controller
class LearnedDrag:
    def __init__(self, model):
        from . import drag_nn
        self.model = verify_model(deepcopy(model))
        self.clip = float(self.model['log_clip'])
        self.bounds = tuple(map(float, self.model['scale_bounds']))
        self.prior = math.exp(float(self.model['prior_log_scale']))
        if self.model['schema'] == drag_nn.SCHEMA:
            self._h = drag_nn.Table(self.model['h']['table'])
            self._g = drag_nn.Table(self.model['g']['table'])
        else:
            bh = np.asarray(self.model['h']['beta'], float)
            bg = np.asarray(self.model['g']['beta'], float)
            self._h = lambda mach, cl, w: float(basis(mach, cl, w)@bh)
            self._g = lambda mach, cl, w: float(basis(mach, cl, w)@bg)

    def h(self, mach, cl, w):
        return float(min(max(self._h(mach, cl, w), -self.clip), self.clip))

    def g(self, mach, cl, w_eff):
        return float(min(max(self._g(mach, cl, min(max(w_eff, 0.), 1.)), -self.clip), self.clip))

    def scale(self, env):
        """Scenario drag scale relative to the learned model, from the existing online estimate."""
        if env.t < 1e-9:
            # Before the first measurement the online estimator holds only its unit prior.
            return self.prior
        from target_rl.chain import core
        st = env.chain_state
        z = st['transition']
        plant = core(env.phys)['env'].ocp.plant
        qq = plant.quantities(np.asarray(env.x, float), float(st['alpha']), z.source, z.target, z.fraction(env.t))
        cl, cd = float(qq[4]), float(qq[5])
        mach = env.x[1]/env.w['model'].atm.speed_of_sound(env.x[0])
        drag = env.w['drag']
        lo, hi = drag.cd(mach, cl, 0.), drag.cd(mach, cl, 1.)
        w_eff = (cd-lo)/(hi-lo) if hi-lo > 1e-9 else 0.
        return float(env.est.values[1])*math.exp(-self.g(mach, cl, w_eff))

    def nominal_copy_factory(self, env):
        k_hat = float(np.clip(self.scale(env), *self.bounds))

        def build(env_):
            p = type(env_)._nominal_copy(env_)
            p.sc = dataclasses.replace(p.sc, k_drag=k_hat)
            fast = p._cd
            p._cd = lambda mach, cl, wl: fast(mach, cl, wl)*math.exp(self.h(mach, cl, wl))
            return p
        return build, k_hat


def cap_q_ratio(u, n_phases, k_rho, margin):
    """Limit each phase's dynamic-pressure ratio r so that r q_max / k_rho <= (1 - margin) q_max.

    The r-law tracks the measured dynamic pressure r q_max, but the certified
    chain audits the limit on its nominal model with the standard density, where
    the same flight has dynamic pressure r q_max / k_rho. In thin air an
    uncapped plan can therefore leave every action uncertifiable.
    """
    if margin is None:
        return np.asarray(u, float)
    out = np.array(u, float)
    out[:n_phases] = np.minimum(out[:n_phases], (1.-margin)*float(k_rho))
    return out


class LearnedDragController(JointController):
    """The unchanged strong PC whose own nominal prediction flies the learned drag model.

    With certifier_q_margin set, the executed and the predicted r of every phase
    is capped by cap_q_ratio at the measured density of the current state; the
    optimizer's own parameters are left uncapped.
    """

    def __init__(self, env, model, emit=None, certifier_q_margin=None):
        spec = dict(SPEC, model_sha256=model['sha256'])
        if certifier_q_margin is not None:
            spec['certifier_q_margin'] = float(certifier_q_margin)
        super().__init__(spec, env, emit)
        self.learned = LearnedDrag(model)
        self.q_margin = self.spec.get('certifier_q_margin')
        self.n_r = len(self.phases)+1

    def _capped(self, env, u):
        return cap_q_ratio(u, self.n_r, env.k_rho(), self.q_margin)

    def _predict(self, env, u, w0=None, horizon=None, tag='trial'):
        w0 = self.spec.get('predict_w0', False) if w0 is None else w0
        build, k_hat = self.learned.nominal_copy_factory(env)
        flown = self._capped(env, u)
        row = nominal_prediction(env, flown, self.phases, 'r', w0, horizon, copy=build)
        self.n_predictions += 1
        self.prediction_wall_s += row['wall_s']
        self.emit(dict(kind='nominal_prediction', method=self.spec['id'], t=float(env.t),
                       parameters=np.asarray(u).tolist(), flown_parameters=flown.tolist(), purpose=tag,
                       drag_scale=k_hat, **row))
        return row

    def action(self, env):
        self.prepare(env)
        cl, wl = planned_target(env, self._capped(env, self.u), self.phases, 'r')
        return action_to_target(env, cl, wl)


def learned_pc_flight(case, cfg, model, evidence_path=None, certifier_q_margin=None):
    """Same recorded execution chain and loop as flights.pc_flight, with the learned-drag PC."""
    from target_rl.plan_evidence import close_evidence, flight_result
    from .flights import new_flight
    env = new_flight(case, True, evidence_path,
                     dict(method='learned_drag_pc_morph', case=case['case_id'], model_sha256=model['sha256'],
                          certifier_q_margin=certifier_q_margin))
    controller = LearnedDragController(env, model, certifier_q_margin=certifier_q_margin)
    decisions = []
    started = time.perf_counter()
    while not env.done:
        t0 = float(env.t)
        action = controller.action(env)
        env.step(action)
        decisions.append(dict(t=t0, low_action=int(action), t_end=float(env.t),
                              requested_w=float(env.w_cur), reason=env.reason))
    outcome = flight_result(env, time.perf_counter()-started)
    close_evidence(env)
    return dict(result=outcome, decisions=decisions,
                controller=dict(kind='legacy_pc_learned_drag', cycles=controller.cycles,
                                predictions=controller.n_predictions,
                                optimization_wall_s=controller.optimization_wall_s,
                                model_sha256=model['sha256'], certifier_q_margin=controller.q_margin))
