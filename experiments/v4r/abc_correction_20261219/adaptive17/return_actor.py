"""One conservative policy-improvement step after the DAgger holdout selection.

Only pairs measured under the current collector belong here. The caller audits
the two flights, their shared prefix, task return and safety before calling us.
The hidden features of the selected DAgger head stay frozen. Its output layer
learns directly from preferences between *retained* plans. The resulting
student still needs independent paired closed-loop admission.
"""
from collections import Counter
import os

import center17 as c

np, pc, check = c.np, c.pc, c.check
SPEC = dict(
    schema="adaptive17/return-actor/1",
    preferred="positive: intervention; negative: baseline; zero: no update",
    mass="equal informative cases; equal nonzero pairs within case; changed axes only",
    advantage_cap=1., ridge=.10, max_logit_change=.20,
    fit="one ridge step on frozen tanh features towards retained preferred plans",
    guard="no positive retained shift along any measured harmful joint direction",
    projection_sweeps=32, backtracks=12, tolerance=1e-12,
)
if os.environ.get("ADAPTIVE17_OPEN") == "1":
    SPEC.update(schema="adaptive17/return-actor/3", retry_zero_projection=True,
                mode_selection=dict(
                    schema="adaptive17/return-modes/1", state=["case_id", "index"],
                    rank=["highest uncapped advantage", "nearest squared retained distance "
                          "to DAgger in normalized coordinates within tolerance",
                          "lexicographic absolute action"],
                    target="one measured positive plan per state, no coordinate mixing",
                    mass="pool positive mass on union of positive intervention axes",
                    negative="retain every negative baseline term and joint guard"),
                adaptive_projection=True, projection_checkpoints=[32, 128, 512, 2048],
                fallback=["null harmful observation rows per involved axis, keep others",
                          "feature-wise signed retained gradient, least norm, L1 bound per column"],
                selection="lowest retained preference loss among verified steps incl. v2 incumbent",
                guard_origin="pre-return head, after joint imitation protection when configured")


def _array(value, shape):
    a = np.asarray(value)
    check(a.shape == shape and a.dtype.kind in "iuf" and np.isfinite(a).all(),
          "invalid actor input or shape")
    return a.astype(float)


def _measured(head, examples):
    """Map absolute retained plans back to the head's fixed sigmoid coordinates.

    For corrections the representable interval shrinks at a physical boundary.
    Comparisons use the clipped retained output, so two raw deltas clipped to
    the same plan cannot produce a fictitious learning signal.
    """
    from .arm import FIXED
    lo, hi = pc.bounds(c.CFG)
    eps = SPEC["tolerance"]
    rows, states = {}, {}
    for e in examples:
        check(isinstance(e, dict) and e.get("split", "fit") == "fit" and
              {"case_id", "index", "obs", "prev", "base", "action", "advantage"} <= e.keys(),
              "invalid fit pair")
        key, i, adv = e["case_id"], e["index"], e["advantage"]
        check(isinstance(key, str) and key and type(i) is int and 0 <= i < 25 and
              (i == 0) == (head == "plan") and (e["prev"] is None) == (i == 0),
              "wrong case, head or cycle")
        check(not isinstance(adv, (bool, np.bool_)) and
              isinstance(adv, (int, float, np.integer, np.floating)) and np.isfinite(adv),
              "invalid paired return")
        obs = _array(e["obs"], (pc.OBS_DIM,))
        prev = _array(e["prev"] if i else pc.U0, (6,))
        check(np.array_equal(obs[-6:], prev) and abs(obs[3]-i*pc.CYCLE/1200.) <= eps,
              "observation and plan memory disagree")
        b, a = _array(e["base"], (6,)), _array(e["action"], (6,))
        plans = np.stack([prev, b, a])
        if FIXED:
            check(np.all(plans[:, 3:] == 0.), "illegal morph decision on locked aircraft")
        check((plans >= lo-eps).all() and (plans <= hi+eps).all() and
              (not i or (np.abs(plans[1:]-prev) <= pc.DELTA+eps).all()),
              "unexecutable plan pair")
        state = (tuple(obs), tuple(b))
        check(states.setdefault((key, i), state) == state, "inconsistent baseline state")
        token = (key, i, tuple(a))
        check(token not in rows and np.max(np.abs(a-b)) > eps, "duplicate or identical action")
        origin, scale = (prev-pc.DELTA, 2*pc.DELTA) if i else (lo, hi-lo)
        lower = np.maximum(0., (lo-origin)/scale)
        upper = np.minimum(1., (hi-origin)/scale)
        if FIXED:
            lower[3:] = upper[3:] = (0.-origin[3:])/scale[3:]
        base, action = np.clip((plans[1:]-origin)/scale, lower, upper)
        rows[token] = (key, obs, base, action, lower, upper, float(adv))
    return sorted(rows.items())


def _pairs(head, examples):
    """Keep the original seven-field normalized rows for archived evidence audits."""
    return [row for _, row in _measured(head, examples)]


def _select_modes(tokens, adv, action, start, mask, mass, weight):
    """Assign positive supervision to one measured endpoint at each state.

    Tokens are sorted by the validated absolute plan. Use that order to
    break distance ties, including floating point noise in symmetric pairs.
    On an axis explored only by a runner-up the chosen plan specifies a
    hold at the collector value. A joint winner remains a single vector.
    Negative terms and their separate forward guards remain intact.
    """
    groups = {}
    for j, (case, index, _) in enumerate(tokens):
        group = groups.setdefault((case, index), [])
        if adv[j] > 0.:
            group.append(j)
    chosen = []
    for (case, index), positive in groups.items():
        if not positive:
            continue
        best = max(adv[positive])
        tied = [j for j in positive if adv[j] == best]
        distance = np.sum((action[tied]-start[tied])**2, axis=1)
        winner = next(j for j, d in zip(tied, distance)
                      if d <= distance.min()+SPEC["tolerance"])
        axes = mask[positive].any(axis=0)
        if len(positive) > 1:
            weight[positive] = 0.
            weight[winner, axes] = mass[positive].sum()/axes.sum()
        chosen.append(dict(case_id=case, index=index, positive=len(positive),
                           top_ties=len(tied), action=list(tokens[winner][2]),
                           capped_advantage=float(min(best, SPEC["advantage_cap"])),
                           axes=np.flatnonzero(axes).tolist()))
    return dict(states=len(groups), positive_states=len(chosen),
                multiple_positive=sum(row["positive"] > 1 for row in chosen),
                discarded_positive=sum(row["positive"]-1 for row in chosen), chosen=chosen)


def _step(features, desired, weight):
    """Ridge in logit space, anchored to the DAgger output layer."""
    update = np.zeros((features.shape[1], 6))
    for j, (d, w) in enumerate(zip(desired.T, weight.T)):
        if not np.any(w):
            continue
        gram = (features.T*w) @ features + SPEC["ridge"]*np.eye(features.shape[1])
        update[:, j] = np.linalg.solve(gram, features.T @ (w*d))
    return update


def _retain(logits, low, high):
    return np.clip(pc.squash(np.clip(logits, -700., 700.), 0., 1.), low, high)


def _path(step, features, z, start, low, high, forbidden, checkpoints):
    """A bad *joint* action does not make each of its coordinates harmful.

    Project the proposed update onto the local half-spaces defined by the
    secants of the clipped sigmoid. These are only a solver heuristic. Always
    check the actual retained changes, including after any backtracking.
    """
    tol, cap = SPEC["tolerance"]/2, SPEC["max_logit_change"]
    neg = np.flatnonzero(np.any(forbidden, axis=1))
    # Bounded tanh features and column L1 bounds limit logit drift at any
    # input. Sigmoid is 1/4-Lipschitz and clipping is nonexpansive.
    step /= np.maximum(1., np.abs(step).sum(axis=0)/cap)
    for sweep in range(1, checkpoints[-1]+1):
        ok = True
        for i in neg:
            dz = features[i] @ step
            shift = _retain(z[i]+dz, low[i], high[i])-start[i]
            toward = forbidden[i] @ shift
            if toward > tol:
                ok = False
                slope = np.divide(shift, dz, out=np.zeros_like(shift), where=dz != 0.)
                normal = np.outer(features[i], slope*forbidden[i])
                step -= normal*(toward/np.sum(normal**2))
        if not ok:
            step /= np.maximum(1., np.abs(step).sum(axis=0)/cap)
        if ok or sweep in checkpoints:
            yield sweep, step.copy(), ok
        if ok:
            break


def _protect(step, features, z, start, low, high, forbidden):
    """Legacy v1/v2 column freeze, retained as an independently checked incumbent."""
    tol = SPEC["tolerance"]/2
    _, step, ok = next(_path(step, features, z, start, low, high, forbidden,
                             [SPEC["projection_sweeps"]]))
    if ok:
        return step, []
    # Freeze the affected columns if opposing constraints do not settle.
    # A frozen column may unbalance another joint pair, so check again.
    blocked = np.zeros(6, bool)
    for _ in range(6):
        shift = _retain(z+features @ step, low, high)-start
        violated = (shift*forbidden).sum(axis=1) > tol
        if not violated.any():
            break
        blocked |= np.any(forbidden[violated], axis=0)
        step[:, blocked] = 0.
    return step, np.flatnonzero(blocked).tolist()


def _neutral(update, features, forbidden):
    """Conservative fallback, not the main joint constraint.

    Keep the corresponding logits fixed at measured harmful observations.
    Directions in the orthogonal complement can still help other observations.
    Rank truncation or rounding never substitutes for the final forward check.
    """
    step = update.copy()
    for j in range(step.shape[1]):
        f = features[forbidden[:, j] != 0.]
        if len(f) and np.any(step[:, j]):
            _, singular, vt = np.linalg.svd(f, full_matrices=False)
            basis = vt[singular > np.finfo(float).eps*max(f.shape)*singular[0]]
            step[:, j] -= basis.T @ (basis @ step[:, j])
    return step / np.maximum(1., np.abs(step).sum(axis=0)/SPEC["max_logit_change"])


def _guarded_gradient(geometry, weight, preferred):
    """Extra candidate when opposing guards slow down the joint projection.

    At each distinct hidden feature row, form the loss descent direction in
    logit coordinates. Keep components that are individually non-harmful at
    that row, even if the same component has the opposite sign elsewhere.
    This restriction applies only to this fallback. The joint search may
    still trade off components. Recover a low-norm output-layer step and
    let the same retained-output test handle rank loss and clipping.
    """
    features, z, start, low, high, forbidden = geometry
    raw = pc.squash(np.clip(z, -700., 700.), 0., 1.)
    slope = raw*(1.-raw)*((raw > low) & (raw < high))
    f, inverse = np.unique(features, axis=0, return_inverse=True)
    index = inverse.reshape(-1)
    target = np.zeros((len(f), 6))
    np.add.at(target, index, weight*(preferred-start)*slope)
    rows, axes = np.nonzero(forbidden*target[index] > 0.)
    target[index[rows], axes] = 0.
    target[np.abs(target) <= SPEC["tolerance"]] = 0.
    step = np.linalg.lstsq(f, target, rcond=None)[0]
    norms = np.abs(step).sum(axis=0)
    return step*np.divide(SPEC["max_logit_change"], norms, out=np.zeros_like(norms),
                          where=norms > SPEC["tolerance"])


def _solve(update, geometry, weight, preferred, score, info):
    """Try longer projections without destroying the proposal at the v2 cutoff.

    Compare to the exact v2 search on the same inputs. Only the training
    preferences and measured negative directions participate in this search.
    A checkpoint is a proposal, never evidence that the step is safe.
    """
    solver = info["solver"]
    # Opposing targets can cancel in the ridge direction. This need not
    # cancel the retained-output gradient at distinct observations.
    zero_ridge = not np.any(update)
    if zero_ridge and not np.any((weight > 0.) & (np.abs(preferred-geometry[2]) > SPEC["tolerance"])):
        solver["status"] = "zero_proposal"
        return None
    best = None
    best_loss = info["loss_before"]

    def consider(step, method, k, sweep=0, blocked=None):
        nonlocal best, best_loss
        solver["attempts"] += 1
        result = score(step)
        if result is None:
            return False
        solver["feasible"] += 1
        loss = result[1]["loss_after"]
        if loss < best_loss:
            best, best_loss = result, loss
            info.update(blocked_axes=blocked or [], step_fraction=2.**-k)
            solver.update(method=method, chosen_sweep=sweep, status="updated")
        return True

    # v2 used the first acceptable reduced ridge step. Preserve this option
    # even if our extended projection is infeasible after physical clipping.
    solver["status"] = "no_verified_improvement"
    scales = range(SPEC["backtracks"]+1)
    for k in scales:
        step, blocked = _protect(update*2.**-k, *geometry)
        solver["legacy_blocked_axes"] = blocked
        if consider(step, "legacy", k, blocked=blocked):
            solver["legacy_changed"] = True
            solver["legacy_loss"] = best_loss
            break

    # The additional projection budget is shared across all step sizes.
    # Backtracking a joint step can violate a nonlinear secant constraint.
    features, z, start, low, high, forbidden = geometry
    for sweep, step, settled in _path(update.copy(), *geometry, SPEC["projection_checkpoints"]):
        residual = ((_retain(z+features @ step, low, high)-start)*forbidden).sum(axis=1)
        solver["path"].append(dict(sweep=sweep, settled=settled,
                                   max_bad_projection=float(residual.max(initial=0.))))
        for k in scales:
            consider(step*2.**-k, "projection", k, sweep)
    if np.any(forbidden) or zero_ridge:
        for method, step in (("neutral", _neutral(update, features, forbidden)),
                             ("guarded_gradient", _guarded_gradient(geometry, weight, preferred))):
            for k in scales:
                consider(step*2.**-k, method, k)
    return best


def improve(head, weights, mean, std, examples, *, retention=None, joint=None, veto_only=()):
    """Return a new single head and audit diagnostics without touching the input."""
    check(head in ("plan", "correction") and len(weights) == 6, "invalid student head")
    h, n = pc.HIDDEN, pc.OBS_DIM
    shapes = [(n, h), (h,), (h, h), (h,), (h, 6), (6,)]
    params = [_array(p, shape) for p, shape in zip(weights, shapes)]
    mean, std = _array(mean, (n,)), _array(std, (n,))
    check((std > 0.).all(), "invalid actor scale")
    measured = _measured(head, examples)
    rows = [row for _, row in measured]
    active = [r for r in rows if r[-1] != 0.]
    counts = Counter(r[0] for r in active)
    before = [p.tolist() for p in params]
    info = dict(head=head, n=len(rows), cases=len({r[0] for r in rows}),
                positive=sum(r[-1] > 0 for r in rows), negative=sum(r[-1] < 0 for r in rows),
                zero=len(rows)-len(active), informative_cases=len(counts),
                before_sha256=c.digest(before), after_sha256=c.digest(before),
                changed=False, step_fraction=0., parameter_l2=0., logit_bound=0.,
                max_retained_shift=0., mean_retained_shift=0., blocked_axes=[],
                loss_before=None, loss_after=None, max_case_mass=0., max_bad_projection=0.)
    adaptive = SPEC.get("adaptive_projection", False)
    veto = _pairs(head, veto_only)
    if veto:
        check(adaptive and retention is None and joint is None and
              all(v[-1] < 0 and v[0] not in counts for v in veto),
              "only disjoint negative retests may guard a fresh proposal")
        info["veto_only"] = len(veto)
    guard = None
    if retention is not None:
        from .return_guard import Guard
        guard = Guard(retention, head, params, mean, std, joint)
        info["retention"] = guard.record
    if adaptive:
        info["solver"] = dict(status="no_informative_pairs", method="unchanged",
                              attempts=0, feasible=0, chosen_sweep=0, path=[],
                              legacy_changed=False, legacy_blocked_axes=[], legacy_loss=None)
    if not active:
        if "mode_selection" in SPEC:
            info["modes"] = dict(states=0, positive_states=0, multiple_positive=0,
                                 discarded_positive=0, chosen=[])
        return before, info

    ids, obs, b, a, low, high, adv = zip(*active)
    b, a, low, high, adv = map(np.asarray, (b, a, low, high, adv))
    x = (np.asarray(obs)-mean)/std
    z, acts = pc.forward(params, x)
    check(np.isfinite(x).all() and np.isfinite(z).all(), "nonfinite policy outputs")
    features = np.column_stack((acts[-2], np.ones(len(active))))
    if guard is not None:
        # The solver must see the same restricted geometry as the final candidate.
        features = features @ guard.P

    start = _retain(z, low, high)
    mask = np.abs(a-b) > SPEC["tolerance"]
    check(mask.any(axis=1).all(), "indistinguishable plans after clipping")
    preferred = np.where((adv > 0)[:, None], a, b)
    forbidden = np.where((adv < 0)[:, None], (a-b)/np.linalg.norm(a-b, axis=1, keepdims=True), 0.)
    mass = np.minimum(1., np.abs(adv)/SPEC["advantage_cap"])
    mass /= np.array([len(counts)*counts[key] for key in ids])
    weight = mask * (mass / mask.sum(axis=1))[:, None]
    if "mode_selection" in SPEC:
        tokens = [token for token, row in measured if row[-1] != 0.]
        info["modes"] = _select_modes(tokens, adv, a, start, mask, mass, weight)
    by_case = Counter()
    for key, value in zip(ids, mass):
        by_case[key] += float(value)
    info["max_case_mass"] = max(by_case.values())
    # Retests do not enter the ridge objective, case masses or positive-mode selection.
    # They contribute half-spaces and a final nonlinear check in retained coordinates.
    if veto:
        _, vx, vb, va, vl, vh, _ = zip(*veto)
        extra_x = (np.asarray(vx)-mean)/std
        extra_z, hidden = pc.forward(params, extra_x)
        check(np.isfinite(extra_z).all(), "invalid retest logits")
        extra_start = _retain(extra_z, vl, vh)
        direction = np.subtract(va, vb)
        norm = np.linalg.norm(direction, axis=1, keepdims=True)
        check((norm > 0).all(), "empty retest direction")
        x = np.vstack([x, extra_x])
        z = np.vstack([z, extra_z])
        features = np.vstack([features, np.column_stack([hidden[-2], np.ones(len(veto))])])
        start = np.vstack([start, extra_start])
        low, high = np.vstack([low, vl]), np.vstack([high, vh])
        forbidden = np.vstack([forbidden, direction/norm])
        weight = np.vstack([weight, np.zeros_like(direction)])
        mask = np.vstack([mask, np.zeros_like(direction, dtype=bool)])
        preferred = np.vstack([preferred, extra_start])
    # A sigmoid moves at most one quarter of the logit step. Aim for a
    # conservative move towards the better endpoint, even in saturation.
    cap = SPEC["max_logit_change"]
    desired = np.clip(4.*(preferred-start), -cap, cap)
    desired[np.abs(preferred-start) <= SPEC["tolerance"]] = 0.
    update = _step(features, desired, weight)
    if guard is not None:
        update = guard.restrict(update)

    def loss(pred):
        return float(np.sum(weight * (pred-preferred)**2))

    info["loss_before"] = info["loss_after"] = loss(start)

    def score(step):
        if guard is not None:
            step = guard.restrict(step)
        if veto:
            step = step * np.any(weight > 0., axis=0)
        trial = params[:-2] + [params[-2]+step[:-1], params[-1]+step[-1]]
        diff = np.vstack([trial[-2]-params[-2], trial[-1]-params[-1]])
        if not np.any(diff):
            return None
        logits = pc.forward(trial, x)[0]
        check(np.isfinite(logits).all(), "nonfinite trial output")
        candidate = _retain(logits, low, high)
        shift = candidate-start
        bound = float(np.abs(diff).sum(axis=0).max())
        bad_projection = float((forbidden*shift).sum(axis=1).max(initial=0.))
        if (np.max(np.abs(shift)*mask) > SPEC["tolerance"] and
                loss(candidate) < info["loss_before"] and
                bad_projection <= SPEC["tolerance"] and
                bound <= cap + SPEC["tolerance"]):
            extra = {}
            if guard is not None:
                proof = guard.measure(diff, trial)
                if proof is None:
                    return None
                extra["verified_retention"] = proof
            return trial, dict(**extra, loss_after=loss(candidate), parameter_l2=float(np.linalg.norm(diff)),
                               logit_bound=bound, max_retained_shift=float(np.abs(shift).max()),
                               mean_retained_shift=float(np.abs(shift).mean()),
                               max_bad_projection=bad_projection)
        return None

    geometry = (features, z, start, low, high, forbidden)
    if adaptive:
        best = _solve(update, geometry, weight, preferred, score, info)
    else:
        best = None
        for k in range(SPEC["backtracks"]+1):
            step, info["blocked_axes"] = _protect(update*2.**-k, *geometry)
            best = score(step)
            if best:
                info["step_fraction"] = 2.**-k
                break
            if not SPEC.get("retry_zero_projection") and all(
                    np.array_equal(p, p+d) for p, d in zip(params[-2:], (step[:-1], step[-1]))):
                break
            if not np.any(update):
                break
    if best is None:
        return before, info
    trial, stats = best
    if guard is not None:
        info["retention"].update(stats.pop("verified_retention"))
    out = [p.tolist() for p in trial]
    info.update(changed=True, after_sha256=c.digest(out), **stats)
    return out, info
