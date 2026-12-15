"""Observational evidence and exact restart states for the plan feasibility study.

The plant, controller, certifier, budgets and refusal handling are unchanged.
Hooks retain values already computed by the original certified chain; they never
run an extra simulation or supply a cached trajectory to execution.  One flight
must run at a time in each worker process (the underlying chain core is also
process-local).  JSONL gzip records contain all truth RK samples, the independent
nominal execution audits, attempted certificates, and true-OCP audit artifacts.

The truth plant's sample CL includes its density multiplier (as in its equations
of motion).  We retain that exact quantity as ``CL_force_nominal_density`` rather
than silently relabelling it as a density-independent aerodynamic coefficient.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import dataclasses
import gzip
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np

from . import config, flight as F
from .chain import ChainFlight, core


SCHEMA = 'plan-flight-evidence/1'
SNAPSHOT_SCHEMA = 'plan-flight-state/1'
SAMPLE_NAMES = ('h_m', 'V_mps', 'gamma_rad', 'range_m', 'q_pa', 'heat_wm2',
                'load_g', 'Mach', 'CL_force_nominal_density', 'CD_force_nominal_density',
                'drag_N', 'lift_N')
_SHARED = {'w', 'field', 'est', 'sc', 'target', 'chain_state', 'trace', 'record'}


def json_value(value):
    """Strict JSON, retaining non-finite evidence as explicit strings, never 0."""
    if dataclasses.is_dataclass(value):
        return json_value(dataclasses.asdict(value))
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else '+Infinity' if value > 0 else '-Infinity'
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f'Unsupported evidence type: {type(value).__name__}')


class EvidenceWriter:
    """Exclusive-create compressed log; a previous attempt is never overwritten."""
    def __init__(self, path, header):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = gzip.open(self.path, 'xt', encoding='utf-8', compresslevel=3)
        self.closed = False
        self.write(dict(kind='header', schema=SCHEMA, sample_names=SAMPLE_NAMES,
                        sample_layout='12 rows; per 0.5 s: RK k1,k2,k3,k4,end columns', **header))

    def write(self, row):
        self._file.write(json.dumps(json_value(row), separators=(',', ':'), allow_nan=False)+'\n')
        self._file.flush()

    def close(self, outcome):
        if not self.closed:
            self.write(dict(kind='outcome', **outcome))
            self._file.close()
            self.closed = True


def empty_stats():
    return dict(committed_steps=0, attempted_steps=0, attempted_certificates=0,
                certificate_passes=0, actual_truth_violation_steps=0,
                nominal_audit_rejections=0, oracle_attempts=0, oracle_accepted=0,
                oracle_solver_calls={'pre': 0, 'post': 0}, physics_attempts=0,
                minimum_margins={}, quantity_extrema={}, channels={},
                certification_reasons={}, wall_s=0., recording_wall_s=0.)


def _count(d, key, increment=1):
    d[str(key)] = d.get(str(key), 0)+increment


def accumulate(stats, record):
    """Only actually executed truth samples count as physical violations."""
    from certified_flight.diagnostics import MARGIN_NAMES
    stats['attempted_steps'] += 1
    stats['wall_s'] += record['wall_s']
    proofs = record['certificates']
    stats['attempted_certificates'] += len(proofs)
    stats['certificate_passes'] += sum(p['status'] == 'VERIFIED_PASS' for p in proofs)
    for p in proofs:
        if p.get('failure'):
            _count(stats['certification_reasons'], p['failure'].get('reason'))
        if p['status'] == 'VERIFIED_REJECT':
            stats['nominal_audit_rejections'] += 1
    # A certificate cache hit can have no new OCP event.  Counts below are calls
    # actually made in this step, not events copied out of a cached proof.
    for e in record['oracle_events']:
        stats['oracle_attempts'] += 1
        stats['oracle_accepted'] += int(bool(e.get('accepted')))
        for head in ('pre', 'post'):
            stats['oracle_solver_calls'][head] += int(e.get('solver_calls', {}).get(head, 0))
    stats['physics_attempts'] += len(record['physics_events'])
    executed = record.get('execution')
    if not executed:
        return
    stats['committed_steps'] += 1
    _count(stats['channels'], executed['info'].get('channel'))
    rollout = executed['truth_rollout']
    mm = np.asarray(rollout['margins'], float)
    if np.isfinite(mm).all():
        stats['actual_truth_violation_steps'] += int(bool(np.any(mm < -1e-7)))
        for name, val in zip(MARGIN_NAMES, mm):
            stats['minimum_margins'][name] = min(stats['minimum_margins'].get(name, math.inf), float(val))
    else:
        stats['nonfinite_executed_samples'] = True
    s = np.asarray(rollout['samples'], float)
    for row, name in enumerate(SAMPLE_NAMES):
        if not np.isfinite(s[row]).all():
            stats['nonfinite_executed_samples'] = True
            continue
        lo, hi = float(s[row].min()), float(s[row].max())
        old = stats['quantity_extrema'].get(name, [lo, hi])
        stats['quantity_extrema'][name] = [min(old[0], lo), max(old[1], hi)]


def classify_failure(summary, stats=None, exception=None):
    """Exclusive outcome class plus separate physical-violation and failure flags.

    A nominal audit refusal is not an actually flown constraint violation.
    A true-plant Mach violation remains a physical limit violation and also sets
    the domain flag; a refusal before execution is only an aero-domain exit.
    """
    stats = stats or {}
    reason = str(summary.get('reason') or '')
    mm = stats.get('minimum_margins', {})
    violated = sorted(k for k, v in mm.items() if isinstance(v, (int, float)) and v < -1e-7)
    physical = bool(reason.startswith('TRUTH_VIOLATION') or stats.get('actual_truth_violation_steps', 0))
    domain = bool(reason.startswith('OUT_OF_DOMAIN') or any(k.startswith('mach_') for k in violated))
    numerical = bool(reason == 'OUT_OF_DOMAIN:FloatingPointError' or stats.get('nonfinite_executed_samples') or
                     (exception and exception.get('type') in ('FloatingPointError', 'OverflowError', 'ZeroDivisionError')))
    if numerical:
        category = 'NUMERICAL_FAILURE'
    elif physical:
        category = 'PHYSICAL_CONSTRAINT_VIOLATION'
    elif reason == 'OUT_OF_DOMAIN:ValueError':
        # The legacy chain catches ValueError together with DomainExit.  That
        # catch alone does not establish a physical table-support violation.
        category = 'ENGINEERING_EXCEPTION'
        domain = False
    elif domain:
        category = 'AERODYNAMIC_MODEL_DOMAIN_EXIT'
    elif reason == 'NOT_CERTIFIED':
        category = 'CERTIFICATION_REJECTED'
    elif reason.startswith('EXECUTION_REFUSED'):
        category = 'EXECUTION_REJECTED'
    elif exception:
        category = 'ENGINEERING_EXCEPTION'
    elif summary.get('reason') == 'END' and summary.get('hit'):
        category = 'COMPLETED_HIT'
    elif summary.get('reason') == 'END' and not summary.get('failed', not summary.get('feasible', True)):
        category = 'COMPLETED_MISS'
    elif summary.get('failed') or summary.get('feasible') is False:
        category = 'OTHER_FAILURE'
    else:
        category = 'INCOMPLETE'
    failed = bool(category not in ('COMPLETED_HIT', 'COMPLETED_MISS', 'INCOMPLETE'))
    return dict(failure_category=category, total_failure=failed, physical_violation=physical,
                aerodynamic_domain_exit=domain, numerical_failure=numerical,
                violated_constraints=violated)


@contextmanager
def _observe_certification(c):
    """Retain already-computed evidence; restore all process-local hooks."""
    from certified_flight import certification as C
    cert, env = c['certifier'], c['env']
    certify, execute, audit = cert.certify, cert._execute, C.audit_controls
    old_event, old_artifact = env.event_sink, env.artifact_sink
    buf = dict(certificates=[], oracle_events=[], oracle_artifacts=[], execution=None, probe_exceptions=[],
               execution_nominal_audit=None)

    def on_certify(action):
        try:
            result = certify(action)
        except Exception as exc:
            buf['probe_exceptions'].append(dict(action=int(action), type=type(exc).__name__,
                                                 message=str(exc), traceback=traceback.format_exc()))
            raise
        buf['certificates'].append(result)
        return result

    def on_execute(pool, action):
        result = execute(pool, action)
        reward, done, info, rollout = result
        buf['execution'] = dict(reward=reward, done=done, info=info, truth_rollout=rollout,
                                chosen_action=int(action), pool_key=pool['key'])
        return result

    def on_audit(*args, **kwargs):
        result = audit(*args, **kwargs)
        buf['execution_nominal_audit'] = result
        return result

    def on_event(event):
        buf['oracle_events'].append(event)
        if old_event:
            old_event(event)

    def on_artifact(event, head, plan, arrays):
        buf['oracle_artifacts'].append(dict(attempt=event['attempt'], head=head, plan=plan, audits=arrays))
        if old_artifact:
            old_artifact(event, head, plan, arrays)

    cert.certify, cert._execute, C.audit_controls = on_certify, on_execute, on_audit
    env.event_sink, env.artifact_sink = on_event, on_artifact
    try:
        yield buf
    finally:
        cert.certify, cert._execute, C.audit_controls = certify, execute, audit
        env.event_sink, env.artifact_sink = old_event, old_artifact


class RecordedChainFlight(ChainFlight):
    """The original 3 s execution with evidence emitted after its transaction."""
    def __init__(self, *args, evidence_path=None, metadata=None, **kwargs):
        self._evidence = None
        self._evidence_stats = empty_stats()
        self._evidence_exception = None
        super().__init__(*args, **kwargs)
        self._truth_identity = truth_identity(self)
        attach_evidence(self, evidence_path, metadata)

    def _chain_step(self, level):
        c = core(self.phys)
        # The original exact-state key covers the nominal/controller state.
        # The certified endpoint here is a truth-plant endpoint as well, so
        # different disturbance fields must never share its cached certificate.
        c['certifier'].tag['plan_truth_identity'] = self._truth_identity
        before = dict(t=self.t, x=list(self.x), chain_state=deepcopy(self.chain_state),
                      CL_target=self.cl_t, requested_w=self.w_cur,
                      estimator=deepcopy(vars(self.est)), features=self.features(extra=True))
        tick = time.perf_counter()
        with _observe_certification(c) as buf:
            try:
                return super()._chain_step(level)
            except Exception as exc:
                self._evidence_exception = dict(type=type(exc).__name__, message=str(exc),
                                                traceback=traceback.format_exc())
                raise
            finally:
                wall = time.perf_counter()-tick
                start_record = time.perf_counter()
                record = dict(kind='decision', before=before, t_end=self.t, x_end=list(self.x),
                              status_reason=self.reason, wall_s=wall,
                              certificates=[dataclasses.asdict(p) for p in buf['certificates']],
                              pools=deepcopy(c['certifier'].pool_records),
                              retry_events=deepcopy(c['certifier'].retry_records),
                              physics_events=deepcopy(c['env'].physics_events),
                              **{k: v for k, v in buf.items() if k != 'certificates'})
                if self._evidence_exception:
                    record['exception'] = self._evidence_exception
                accumulate(self._evidence_stats, record)
                # Optional, compact log. A request, a certified action and a
                # measured aerodynamic coefficient are three different things.
                sink = getattr(self, 'execution_log', None)
                if sink is not None:
                    e = record['execution']
                    a = int(e['chosen_action']) if e is not None else None
                    tr = self.chain_state['transition']
                    sink.append(dict(t=before['t'], end=self.t, cl_target=float(before['CL_target']),
                                     requested_w=float(before['requested_w']), committed=e is not None,
                                     certified_index=a, certified_cl=None if a is None else float(c['env'].cl_actions[a]),
                                     channel=None if e is None else e['info'].get('channel'),
                                     source=int(tr.source), target=int(tr.target),
                                     switches=int(self.n_switches), reason=self.reason))
                if self._evidence:
                    self._evidence.write(record)
                self._evidence_stats['recording_wall_s'] += time.perf_counter()-start_record
                c['certifier'].oracle_events.clear()
                c['certifier'].retry_records.clear()

    def fork(self):
        branch = super().fork()
        branch.info = deepcopy(self.info)
        branch._evidence = None
        if getattr(self, 'execution_log', None) is not None:
            branch.execution_log = deepcopy(self.execution_log)
        branch._evidence_stats = deepcopy(self._evidence_stats)
        branch._evidence_exception = deepcopy(self._evidence_exception)
        return branch


def create_flight(case_json, evidence_path=None, metadata=None):
    """Construct the unchanged certified, perturbed plant, with true OCP on."""
    from .train import case_from_json
    if config.load().get('guidance', {}).get('kind') != 'chain':
        raise ValueError('Plan study must execute the certified chain')
    if not config.load().get('chain', {}).get('true_ocp_fallback', False):
        raise ValueError('Plan study requires true_ocp_fallback=true')
    sc, tg = case_from_json(case_json) if isinstance(case_json, dict) else case_json
    return RecordedChainFlight(sc, tg, morph=True, evidence_path=evidence_path, metadata=metadata)


def attach_evidence(env, path=None, metadata=None):
    if getattr(env, '_evidence', None) is not None:
        raise ValueError('An evidence log is already attached; close it before attaching another')
    if path is not None:
        env._evidence = EvidenceWriter(path, dict(metadata=metadata or {},
                                                  initial_state=snapshot_flight(env)))
    return env


def fork_flight(env, evidence_path=None, metadata=None):
    branch = env.fork()
    return attach_evidence(branch, evidence_path, metadata)


def snapshot_flight(env, include_evidence=True):
    """Complete numerical restart, including state hidden from the selector.

    This is NOT a feature vector: future density-field values and true mismatch
    parameters belong only to the plant checkpoint, never to policy inputs.
    Compiled functions and caches are regenerated from the bound run identity.
    There is no random draw after constructing Field in this execution chain.
    """
    attr = {k: deepcopy(v) for k, v in vars(env).items()
            if k not in _SHARED and not k.startswith('_evidence')}
    result = dict(schema=SNAPSHOT_SCHEMA, attributes=attr, scenario=env.sc, target=env.target,
                  field=deepcopy(vars(env.field)), estimator=deepcopy(vars(env.est)),
                  chain_state=deepcopy(env.chain_state))
    if include_evidence:
        result['evidence_stats'] = deepcopy(getattr(env, '_evidence_stats', empty_stats()))
        result['exception'] = deepcopy(getattr(env, '_evidence_exception', None))
    return json_value(result)


def truth_identity(env):
    """Identity of the hidden truth plant, used solely to isolate proof caches."""
    payload = json_value(dict(scenario=env.sc, field=vars(env.field), plant=env.plant_cfg))
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def restore_flight(state, evidence_path=None, metadata=None):
    """Restore without replaying the prefix or recomputing a predictor."""
    from .scenario import Field, Scenario, Target
    from certified_flight.transition import Transition
    if state.get('schema') != SNAPSHOT_SCHEMA:
        raise ValueError('Unknown flight-state schema')
    cfg = config.load()
    if cfg.get('guidance', {}).get('kind') != 'chain' or not cfg.get('chain', {}).get('true_ocp_fallback'):
        raise ValueError('Restoration requires the certified chain and true OCP fallback')
    env = RecordedChainFlight.__new__(RecordedChainFlight)
    env.__dict__.update(deepcopy(state['attributes']))
    env.sc, env.target = Scenario(**state['scenario']), Target(**state['target'])
    env.w = F.world(env.morph)
    env.field = Field.__new__(Field)
    env.field.__dict__.update(deepcopy(state['field']))
    env.field.s = np.asarray(env.field.s, float)
    env.est = F.LoadEstimator.__new__(F.LoadEstimator)
    env.est.__dict__.update(deepcopy(state['estimator']))
    env.pred = np.asarray(env.pred, float)
    env.chain_state = deepcopy(state['chain_state'])
    env.chain_state['x'] = np.asarray(env.chain_state['x'], float)
    env.chain_state['transition'] = Transition(**env.chain_state['transition'])
    env.trace = env.record = env._evidence = None
    env._evidence_stats = deepcopy(state.get('evidence_stats', empty_stats()))
    env._evidence_exception = deepcopy(state.get('exception'))
    core(env.phys)
    return attach_evidence(env, evidence_path, metadata)


def fly_plan(env, plan_index, until=None):
    from .offline_plan import plan_chain
    from .train import fly
    return fly(env, plan_chain(plan_index), until=until)


def record_plan_choice(env, plan_index, selector_name=None, diagnostics=None):
    """Save the deployed high-level choice, without changing the controller."""
    from .offline_plan import PLANS
    row = dict(kind='plan_choice', t=env.t, plan=int(plan_index), parameters=PLANS[int(plan_index)],
               selector=selector_name, features=env.features(extra=True), diagnostics=diagnostics or {})
    if env._evidence:
        env._evidence.write(row)


def flight_result(env, wall_s=None):
    from .train import end_info
    result = dict(env.summary(), **end_info(env))
    result.update(classify_failure(result, env._evidence_stats, env._evidence_exception))
    result['evidence_stats'] = deepcopy(env._evidence_stats)
    result['exception'] = deepcopy(env._evidence_exception)
    if wall_s is not None:
        result['wall_s'] = float(wall_s)
    if env._evidence:
        result['evidence_path'] = str(env._evidence.path)
    return json_value(result)


def close_evidence(env):
    if getattr(env, '_evidence', None) is not None:
        env._evidence.close(flight_result(env))
        env._evidence = None
