"""Bounded nominal recovery proposals for a new V4R diagnostic experiment.

These proposals use the frozen learned-drag predictor. A complete, feasible
nominal prediction is a screening result, never a certified flight outcome or
an expert label. Paired, same-state certified suffixes are required before a
proposal can support a policy improvement claim.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from target_rl.joint_plan import phase

from .drag_residual import LearnedDragController
from .policy_control import DELTA, bounds


def executable_proposals(plan, t, phases, delta=DELTA, maximum=12):
    """Deterministic local directions in the deployed correction head's box.

    Already completed phases are held exactly. Morph requests remain continuous
    plan parameters; the original action interface quantizes them at execution.
    """
    base = np.asarray(plan, float)
    step = np.asarray(delta, float)
    if base.shape != (6,) or step.shape != (6,) or not np.isfinite(base).all():
        raise ValueError('A finite six-parameter base plan is required')
    if np.any(step <= 0) or maximum < 1:
        raise ValueError('Invalid deployed correction limits or proposal budget')
    lo, hi = bounds()
    k = phase(float(t), phases)
    if k not in (0, 1, 2):
        raise ValueError('Outside the three-stage recovery plan')
    current_r, current_w = [k], [k+3]
    future_r, future_w = list(range(k, 3)), list(range(k+3, 6))
    directions = [
        ('current_w_down', current_w, -1.),
        ('future_w_down', future_w, -1.),
        ('future_w_half_down', future_w, -.5),
        ('current_r_up', current_r, 1.),
        ('future_r_up', future_r, 1.),
        ('future_r_down', future_r, -1.),
        ('w_down_r_up', future_w, -1., future_r, 1.),
        ('w_down_r_down', future_w, -1., future_r, -1.),
        ('current_w_down_r_up', current_w, -1., current_r, 1.),
        ('current_w_down_r_down', current_w, -1., current_r, -1.),
    ]
    found = set()
    proposals = []
    for parts in directions:
        candidate = base.copy()
        for indices, direction in zip(parts[1::2], parts[2::2]):
            candidate[indices] += direction*step[indices]
        candidate = np.clip(candidate, lo, hi)
        if np.array_equal(candidate, base):
            continue
        if np.any(np.abs(candidate-base) > step+1e-12):
            raise AssertionError('Recovery exceeded the deployed correction box')
        if not np.array_equal(candidate[:k], base[:k]) or not np.array_equal(candidate[3:3+k], base[3:3+k]):
            raise AssertionError('Recovery changed an already completed phase')
        key = tuple(candidate.tolist())
        if key in found:
            continue
        found.add(key)
        proposals.append((parts[0], candidate))
        if len(proposals) >= maximum:
            break
    return proposals


def nominal_recovery_search(predict, env, base_plan, *, phases=(400., 800.), delta=DELTA,
                            maximum=12):
    """Find the best completed, path-feasible candidate in a fixed local list.

    An incomplete prediction's endpoint never enters the terminal objective.
    The result contains the entire screening trace, including failed options.
    """
    tested = []
    best = None
    for name, plan in executable_proposals(base_plan, env.t, phases, delta, maximum):
        row = predict(env, plan, tag='recovery_'+name)
        record = dict(name=name, plan=plan.tolist(), complete=bool(row['complete']),
                      feasible=bool(row['feasible']), t_end=float(row['t_end']),
                      reason=row.get('reason'), min_margin=float(row['min_margin']))
        if row['complete'] and row['feasible'] and np.isfinite(row['endpoint']).all():
            error = (np.asarray(row['endpoint'], float)-
                     [env.target.range_km, env.target.speed_mps])/[5., 25.]
            record['terminal_score'] = float(error@error)
            if best is None or record['terminal_score'] < best['terminal_score']:
                best = record
        tested.append(record)
    return dict(status='NOMINAL_CANDIDATE_ONLY' if best is not None else 'NOT_FOUND',
                selected=best, tested=tested, candidate_budget=int(maximum),
                complete_feasible_count=sum(bool(x['feasible']) for x in tested))


class RecoveryLearnedDragController(LearnedDragController):
    """Optional teacher that records an early local recovery candidate.

    The candidate is not a positive training label until a separate certified
    branch comparison validates its complete-task return. This class does not
    change the old LearnedDragController or the stopped experiment.
    """

    def prepare(self, env, label_diagnostics=False):
        if env.t < self.next_cycle-1e-9:
            return
        super().prepare(env, label_diagnostics=True)
        diagnostic = deepcopy(self.last_label_diagnostic)
        if diagnostic['status'] != 'FAILED_HOLD' or diagnostic['base_complete'] is not False:
            return
        base = np.asarray(diagnostic['initial_plan'], float)
        search = nominal_recovery_search(self._predict, env, base, phases=self.phases)
        diagnostic['base_diagnostic'] = deepcopy(self.last_label_diagnostic)
        diagnostic['recovery'] = search
        if search['selected'] is not None:
            candidate = np.asarray(search['selected']['plan'], float)
            delta = candidate-base
            if np.any(np.abs(delta) > DELTA+1e-12):
                raise AssertionError('Recovery label cannot be executed by correction head')
            self.u = self.legacy.u = candidate.copy()
            diagnostic['status'] = 'NOMINAL_CANDIDATE_ONLY'
            diagnostic['raw_delta'] = delta.tolist()
            diagnostic['executable_delta'] = delta.tolist()
            diagnostic['final_plan'] = candidate.tolist()
            diagnostic['stop_reason'] = 'nominal_recovery_requires_certified_pair'
        else:
            diagnostic['stop_reason'] = 'nominal_recovery_not_found'
        self.last_label_diagnostic = diagnostic
        self.legacy.last_correction = deepcopy(diagnostic)
        self.optimization_stop = diagnostic['stop_reason']
        self.emit(dict(kind='recovery_screen', method=self.spec['id'], t=float(env.t),
                       result=search))
