"""Actual certified-chain checks of PC identity and learned-branch continuation."""
import json
import time
from target_rl.plan_identity import _write_once, content_hash, file_sha256, IdentityMismatch
from .flights import pc_flight, prefix_snapshots
from .rollout import initial_parent, run_from_snapshot, parent_from_manifest
from .learning import staged_parent
from .store import V4RStore
from .trust_checks import _constant_stage, continuation_times

FIELDS = ('G','t_end','range_km','V_end','dD_km','dV_mps','reason','hit',
          'physical_violation','total_failure','n_switches')


def _assert_same(left, right, time0=0.):
    differences = {k:[left['result'][k],right['result'][k]] for k in FIELDS
                   if left['result'][k] != right['result'][k]}
    keys = ('t','low_action','t_end','requested_w','reason')
    def trace(rows):
        return [{k:r[k] for k in keys} for r in rows if r['t'] >= time0]
    if differences or trace(left['decisions']) != trace(right['decisions']):
        raise RuntimeError('Certified PC-initializer/continuation mismatch: '+str(differences))


def verify_pc_continuation(out, row):
    if row['status'] != 'PASS' or len(row['files']) != 8:
        raise IdentityMismatch('Incomplete PC-initializer engineering evidence')
    for name,digest in row['files'].items():
        if file_sha256(out/name) != digest:
            raise IdentityMismatch('PC-initializer evidence changed: '+name)


def check_pc_continuation(out, manifest, cfg, case):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'check.json').exists():
        saved = json.loads((out/'check.json').read_text(encoding='utf-8'))
        if saved['experiment_id'] != manifest['id']:
            raise IdentityMismatch('PC initializer check experiment mismatch')
        verify_pc_continuation(out,saved)
        return saved
    started = time.perf_counter()
    parent_time, changed_time = continuation_times(cfg)
    base = initial_parent(cfg,True,manifest['id'])
    assert base.manifest['initializer']['controller']['kind'] == 'legacy_pc'
    base = parent_from_manifest(cfg,json.loads(json.dumps(base.manifest)))
    store = V4RStore(out,manifest,cfg,True)
    times = sorted({0.,576.,changed_time})
    prefix = prefix_snapshots(case,base,cfg,times,store)
    if prefix['reached_times'] != times:
        raise RuntimeError('PC continuation development case did not reach fixed check times')
    snapshots = {t:json.loads(json.dumps(store.read_snapshot(case,t,base))) for t in times}
    if '_v4r_pc_state' not in snapshots[576.]['attributes']:
        raise RuntimeError('Serialized flight lost PC warm-start state')
    reference = pc_flight(case,True,cfg)
    full = run_from_snapshot(snapshots[0.],base,cfg)
    restored = run_from_snapshot(snapshots[576.],base,cfg)
    _assert_same(reference,full)
    _assert_same(full,restored,576.)
    parent = staged_parent(base,_constant_stage(cfg,base,parent_time,24),cfg)
    candidate = staged_parent(parent,_constant_stage(cfg,parent,changed_time,12),cfg)
    candidate = parent_from_manifest(cfg,json.loads(json.dumps(candidate.manifest)))
    changed_full = run_from_snapshot(snapshots[0.],candidate,cfg)
    changed_suffix = run_from_snapshot(snapshots[changed_time],parent,cfg,override_action_id=12)
    _assert_same(changed_full,changed_suffix,changed_time)
    files = {}
    payloads = [('reference_pc.json',reference),('full_pc.json',full),
                ('restored_pc.json',restored),('snapshot_576.json',snapshots[576.]),
                ('parent.json',parent.manifest),('candidate.json',candidate.manifest),
                ('changed_full.json',changed_full),('changed_suffix.json',changed_suffix)]
    for name,payload in payloads:
        _write_once(out/name,payload)
        files[name]=file_sha256(out/name)
    row = dict(schema='v4r-pcinit-certified-check/1',status='PASS',experiment_id=manifest['id'],
               unchanged_strong_pc_equal=True, json_snapshot_continuation_equal=True,
               overridden_macro_then_nonempty_parent_equal=True, exact_fields=list(FIELDS),
               changed_new_stage_time_s=changed_time,frozen_parent_stage_time_s=parent_time,
               comparison='Exact terminal values and every common low-level decision field',
               result={k:full['result'][k] for k in FIELDS},files=files,
               wall_s=time.perf_counter()-started,
               note='Synthetic engineering checks; no trained selector or claimed improvement')
    _write_once(out/'check.json',row)
    return row
