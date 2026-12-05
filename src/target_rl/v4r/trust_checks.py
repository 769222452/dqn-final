"""Certified-chain behavioral check; synthetic selectors test semantics, not gains."""
from copy import deepcopy
import time
import numpy as np

from target_rl.plan_identity import content_hash, _write_once, file_sha256, IdentityMismatch
from .learning import SCHEMA, staged_parent
from .observation import names_units, NAMES_UNITS
from .rollout import legacy_parent, run_from_snapshot
from .flights import prefix_snapshots
from .store import V4RStore


def continuation_times(cfg):
    """Use two frozen deployment clocks; preserve the old profile's check pair."""
    clocks = np.asarray(cfg['v4r']['trust']['decision_times_s'], dtype=float)
    macro = float(cfg['macro']['duration_s'])
    duration = float(cfg['mission']['duration_s'])
    if (clocks.ndim != 1 or len(clocks) < 2 or not np.isfinite(clocks).all() or
            len(np.unique(clocks)) != len(clocks) or macro <= 0 or
            np.any(clocks < 0) or np.any(clocks + macro > duration) or
            np.any(np.abs(clocks / macro - np.round(clocks / macro)) > 1e-9)):
        raise ValueError('Continuation check requires two valid frozen macro boundaries')
    parent_time, changed_time = sorted(clocks.tolist(), reverse=True)[:2]
    if changed_time + macro > parent_time + 1e-9:
        raise ValueError('Continuation check macros overlap')
    return parent_time, changed_time


def _constant_stage(cfg, parent, active_time, action):
    features=len(names_units(cfg)); actions=len(parent.manifest['action_manifest'])
    bias=np.zeros(actions); bias[action]=1.
    member=dict(normalizer=dict(mean=[0.]*features,scale=[1.]*features),
                layers=[dict(weight=np.zeros((features,actions)).tolist(),bias=bias.tolist())])
    if cfg['v4r'].get('hitguard'):
        from .hitguard_learning import MEMBER_SCHEMA
        member.update(schema=MEMBER_SCHEMA, n_actions=actions,
                      layers=[dict(weight=np.zeros((features,2*actions)).tolist(),
                                   bias=np.concatenate((bias,np.zeros(actions))).tolist())])
    if cfg['v4r'].get('terminal_guard'):
        from .action_learning import engineering_member
        member=engineering_member(features,action)
    stage=dict(schema=SCHEMA,parent_policy_hash=parent.identity,
               experiment_id=parent.manifest['experiment_id'],
               action_manifest_hash=content_hash(parent.manifest['action_manifest']),
               observation_names_units=[list(r) for r in names_units(cfg)],macro=deepcopy(cfg['macro']),
               start_rule=deepcopy(cfg['start_rule']),reward=deepcopy(cfg['reward']),
               label_continuation=cfg['v4r']['label_continuation'],label_hash='engineering-synthetic',
               fit_seed=17,margin=.01,beta=1.,members=[deepcopy(member) for _ in range(5)],
               trust_guard=dict(schema='v4r-time-support/1',active_time_s=float(active_time),
                                remaining_time_s=1200.-active_time,lower=[-1e10]*features,
                                upper=[1e10]*features,fitting_groups=['engineering-only']),
               validation=dict(passed=True,groups=['engineering-outer'],candidates=[]))
    if cfg['v4r'].get('hitguard'):
        stage['hitguard']=deepcopy(cfg['v4r']['hitguard'])
    if cfg['v4r'].get('terminal_guard'):
        stage['terminal_guard']=deepcopy(cfg['v4r']['terminal_guard'])
    if cfg['v4r'].get('decision_learning'):
        stage['decision_learning']=deepcopy(cfg['v4r']['decision_learning'])
        stage['abstain']=False
        for m in stage['members']:
            m['decision_training']=deepcopy(cfg['v4r']['decision_learning'])
        # An explicit broad engineering-only support fixture exercises the same
        # deployment path without consulting or fitting any scientific labels.
        stage['trust_guard']=dict(schema='v4r-group-nearest-support/1',
            active_time_s=float(active_time),remaining_time_s=1200.-active_time,
            mean=[0.]*features,scale=[1.]*features,variable=[True]*features,
            references=[[0.]*features],reference_groups=['engineering-only'],
            radius=1e10,quantile=cfg['v4r']['decision_learning']['support_quantile'],
            fit_group_excluded_nearest=[],fitting_groups=['engineering-only'])
    stage['sha256']=content_hash(stage)
    return stage


def check_continuation(out, manifest, cfg, case):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'check.json').is_file():
        import json
        saved=json.loads((out/'check.json').read_text(encoding='utf-8'))
        verify_continuation(out,saved)
        if saved.get('experiment_id') != manifest['id']:
            raise IdentityMismatch('Continuation check belongs to another experiment')
        return saved
    started=time.perf_counter()
    parent_time, changed_time = continuation_times(cfg)
    base=legacy_parent(cfg,True,manifest['id'])
    parent=staged_parent(base,_constant_stage(cfg,base,parent_time,24),cfg)
    candidate=staged_parent(parent,_constant_stage(cfg,parent,changed_time,12),cfg)
    store=V4RStore(out,manifest,cfg,True)
    prefix=prefix_snapshots(case,parent,cfg,[0.,changed_time],store)
    if prefix['reached_times'] != [0.,changed_time]:
        raise RuntimeError('Continuation smoke could not reach its predeclared development state')
    suffix=run_from_snapshot(store.read_snapshot(case,changed_time,parent),parent,cfg,override_action_id=12)
    full=run_from_snapshot(store.read_snapshot(case,0.,parent),candidate,cfg)
    keys=('G','t_end','range_km','V_end','dD_km','dV_mps','reason','hit',
          'physical_violation','total_failure','n_switches')
    differences={k:[suffix['result'][k],full['result'][k]] for k in keys
                 if suffix['result'][k]!=full['result'][k]}
    # The predictor sees the candidate policy at the replacement instant. Its
    # parent_action_id metadata differs by design; observations/actions must not.
    def trace(rows):
        return [{k:r[k] for k in ('t','action_id','observation')} for r in rows if r['t']>=changed_time]
    if differences or trace(full['choices'])!=trace(suffix['choices']):
        raise RuntimeError('Certified label/deployment continuation mismatch: '+str(differences))
    files={}
    for name,payload in [('full.json',full),('suffix.json',suffix),('candidate.json',candidate.manifest)]:
        _write_once(out/name,payload);files[name]=file_sha256(out/name)
    row=dict(status='PASS',schema='v4r-trust-certified-continuation/1',experiment_id=manifest['id'],
              exact_fields=list(keys),result={k:full['result'][k] for k in keys},
              exact_choice_trace_sha256=content_hash(trace(full['choices'])),
              changed_new_stage_time_s=changed_time,frozen_parent_stage_time_s=parent_time,
              files=files,wall_s=time.perf_counter()-started,
              note='Synthetic engineering selector, not a trained policy or performance evidence')
    _write_once(out/'check.json',row)
    return row


def verify_continuation(out, row):
    if row['status']!='PASS' or len(row['files'])!=3:
        raise IdentityMismatch('Incomplete continuation engineering check')
    for name,digest in row['files'].items():
        if file_sha256(out/name)!=digest:
            raise IdentityMismatch('Continuation evidence changed: '+name)
