"""Read-only consistency checks for the v4r-widepair-1 compact trace.

The archive contains held plans, requests and post-attempt states. It does
not retain a discrete controller action or the action used at commit.
The caller binds the case, policy and identity and checks the outcome score.
"""
from bisect import bisect_right
import math


# Zero-based position in identity.physical.candidate_geometry_ids. The
# config alone names the starting geometry without specifying its position.
START, GEOMETRIES, LOCK = 1262, 2091, 'F8D_01351'
ACTORS = {'fixed': 'dagger_fixed_s17', 'morph': 'mbrl_policy'}
# Frozen policy_control.DELTA. The initial head predicts an absolute plan.
DELTA = (.08, .08, .30, .10, .25, .30)
EPS = 1e-12


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _count(value):
    return type(value) is int and value >= 0


def _plans(plans, cycles, attempts, fixed, bounds):
    _require(isinstance(plans, list) and _count(cycles)
             and len(plans) == cycles == (attempts + 15) // 16, 'plan count')
    lo, hi = bounds
    previous = None
    for i, entry in enumerate(plans):
        _require(isinstance(entry, list) and len(entry) == 2, f'plan {i} layout')
        t, u = entry
        _require(_finite(t) and t == 48*i and isinstance(u, list)
                 and len(u) == 6 and all(map(_finite, u)), f'plan {i} time or values')
        _require(all(lo <= x <= hi for x in u[:3])
                 and all(0 <= x <= (0 if fixed else 1) for x in u[3:]), f'plan {i} bounds')
        if previous is not None:
            _require(all(abs(x-y) <= d+EPS for x, y, d in zip(u, previous, DELTA)),
                     f'plan {i} exceeds correction bounds')
        previous = u


def _timeline(row, attempts):
    stats = row['evidence_stats']
    committed = stats['committed_steps']
    _require(_count(stats['attempted_steps']) and stats['attempted_steps'] == attempts
             and _count(committed) and attempts-committed in (0, 1)
             and _finite(row['t_end']) and row['t_end'] == 3*committed, 'attempt timeline')
    for channels in (row['channels'], stats['channels']):
        _require(isinstance(channels, dict) and all(map(_count, channels.values()))
                 and sum(channels.values()) == committed, 'committed channel counts')
    _require(row['channels'] == stats['channels'], 'channel disagreement')

    reason = row['reason']
    _require(isinstance(reason, str) and type(row['hit']) is bool, 'terminal fields')
    complete = reason == 'END'
    _require(row['feasible'] is complete and row['failed'] is (not complete)
             and (complete or not row['hit']), 'completion flags')
    if complete:
        category = 'COMPLETED_HIT' if row['hit'] else 'COMPLETED_MISS'
        _require(committed == 400, 'incomplete END')
    elif reason == 'TRUTH_VIOLATION':
        category = 'PHYSICAL_CONSTRAINT_VIOLATION'
        _require(committed == attempts, 'violation without commit')
    elif reason == 'OUT_OF_DOMAIN:DomainExit':
        # chain._chain_step can exit before commit or in the subsequent update.
        category = 'AERODYNAMIC_MODEL_DOMAIN_EXIT'
    elif reason == 'NOT_CERTIFIED' or reason.startswith('EXECUTION_REFUSED:'):
        category = 'CERTIFICATION_REJECTED' if reason == 'NOT_CERTIFIED' else 'EXECUTION_REJECTED'
        _require(committed + 1 == attempts, 'refusal without final uncommitted attempt')
    else:
        raise ValueError('unknown terminal reason')
    _require(row['failure_category'] == category, 'terminal category')
    return committed


def _validate(flight, method, cfg):
    actor = ACTORS[method]
    fixed = method == 'fixed'
    row, steps, plans = flight['row'], flight['steps'], flight['plans']
    controller = row['controller']
    mission, execution = cfg['mission'], cfg['execution']
    pc, actions = cfg['predictor_corrector'], cfg['actions']
    _require((mission['duration_s'], pc['cycle_s'], mission['decision_s'],
              execution['update_s'], execution['morph']['transition_s']) == (1200, 48, 12, 3, 8),
             'wrong archive clocks')
    aero = cfg['aero']
    _require(aero['active'] == 'F8D2000B' and aero['libraries'][aero['active']]['fixed_geometry'] == LOCK
             and _count(flight['start_index']) and flight['start_index'] == START, 'starting geometry')
    _require(row['method'] == controller['kind'] == actor and flight['labels'] == [], 'actor or labels')
    if fixed:
        _require(controller['geometry'] == LOCK and controller['morph'] is False, 'fixed deployment')
    else:
        _require(controller.get('geometry') is None and controller.get('morph', True) is True,
                 'morph deployment')
    _require(isinstance(steps, list) and 0 < len(steps) <= 400, 'attempt count')
    committed = _timeline(row, len(steps))
    _plans(plans, controller['cycles'], len(steps), fixed, pc['r_bounds'])

    lo, hi = actions['cl_clip']
    phases, levels = pc['strong_phases_s'], actions['morph_levels']
    source = target = START
    settle, switches, zero_level_switches = 0, 0, 0
    positive_request_s = 0.
    minimum = 1e9
    previous = None
    for i, step in enumerate(steps):
        _require(isinstance(step, list) and len(step) == 13
                 and all(map(_finite, step[:12])), f'step {i} layout or values')
        t, end, _, _, _, _, cl, w, src, dst, count, margin, reason = step
        advanced = i < committed
        _require(t == 3*i and end == t + (3 if advanced else 0)
                 and reason == (row['reason'] if i+1 == len(steps) else None), f'step {i} clock or reason')
        _require(lo <= cl <= hi and w in levels, f'step {i} request bounds')
        if i % 4:
            _require(step[6:8] == previous[6:8], f'step {i} changed held request')
        else:
            # Phase and quantization are evaluated at the 12 s decision,
            # even when a phase boundary falls inside the held block.
            phase = bisect_right(phases, t+1e-9)
            desired = plans[i//16][1][3+phase]
            distance = min(abs(x-desired) for x in levels)
            nearest = next(x for x in levels if abs(x-desired) <= distance+EPS)
            _require(w == nearest, f'step {i} level inconsistent with plan')
            # Initial CL is not present in the archive. Subsequent requests
            # must be reachable by a single increment followed by clipping.
            if previous is not None:
                _require(any(abs(cl-min(hi, max(lo, previous[6]+d))) <= EPS
                             for d in actions['cl_levels']), f'step {i} invalid CL increment')
        _require(_count(src) and src < GEOMETRIES and _count(dst) and dst < GEOMETRIES
                 and _count(count), f'step {i} index or switch count')
        if fixed:
            _require(src == dst == START and w == count == 0, f'step {i} fixed lock')
        if not advanced:
            _require(margin == minimum and (previous is None or step[2:6] == previous[2:6]),
                     f'step {i} changed state without commit')
        if dst != target:
            _require(advanced and t >= settle, f'step {i} invalid switch')
            source, target, settle = target, dst, t+8
            switches += 1
            zero_level_switches += int(w == 0)
        if end >= settle:
            source = target
        _require(src == source and count == switches, f'step {i} transition or switch count')
        _require(margin <= minimum, f'step {i} cumulative minimum increased')
        _require((margin < -1e-7) == (reason == 'TRUTH_VIOLATION'),
                 f'step {i} minimum inconsistent with stopping reason')
        minimum = margin
        if w > 0:
            positive_request_s += end-t
        previous = step

    last = steps[-1]
    _require(all(_finite(row[k]) for k in ('h_end', 'V_end', 'range_km', 'min_margin'))
             and _count(row['n_switches']) and row['n_switches'] == switches
             and row['h_end'] == last[2] and row['V_end'] == last[3] and row['min_margin'] == minimum
             and abs((last[5]-mission['initial_state'][3])/1000-row['range_km']) <= 1e-7,
             'trace terminal disagreement')
    return dict(positive_request_s=positive_request_s, zero_level_switches=zero_level_switches,
                attempted_steps=len(steps), committed_steps=committed)


def validate_trace(flight, method, cfg):
    """Check a decoded fixed or morph flight without mutating it.

    positive_request_s sums committed time with w_request > 0.
    zero_level_switches counts switch starts with w_request == 0.
    """
    try:
        return _validate(flight, method, cfg)
    except (KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError(f'malformed wide-pair trace or configuration: {exc}') from exc
