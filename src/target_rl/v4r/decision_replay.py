"""Verified reuse of frozen certified labels, without any new physical flight.

The old experiment remains the label source. The revised fitting experiment has
its own source/config/runtime identity. Former outer folds are development data.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import time

import numpy as np

from target_rl import config
from target_rl.plan_identity import (content_hash, file_sha256, source_identity,
    runtime_versions, verify_identity, _write_once, snapshot_hash)
from .decision_profile import expected_config
from .decision_learning import fit_stage_data, selection_metrics
from .observation import names_units
from .rollout import initial_parent, parent_from_manifest
from .learning import staged_parent
from .trust_learning import guarded_choose

SOURCE_ID = 'ca0f732f523be908d47671d9d5189fb1f88a2010efd702d1199eea2815996431'
EXPORT_SHA = '5a088b2a4942d317ec0d6e22a5ebed571e01fdc9ca7c2e068d38a0b05e9e09fb'
REVISED_OLD_FILES = {
    'src/target_rl/v4r/learning.py', 'src/target_rl/v4r/profiles.py',
    'src/target_rl/v4r/trust_learning.py', 'src/target_rl/v4r/trust_checks.py',
}


def _verify_reuse_contract(old, cfg):
    verify_identity(old)
    if old['id'] != SOURCE_ID:
        raise ValueError('Unregistered label source identity')
    before = old['resolved_config']
    for key in before:
        if key not in ('v4r','experiment') and before[key] != cfg[key]:
            raise ValueError('Physical/control label reuse mismatch: '+key)
    for key in ('label_continuation','pcinit','splits'):
        if before['v4r'][key] != cfg['v4r'][key]:
            raise ValueError('Label continuation/task reuse mismatch: '+key)
    # Every previously tracked physical/controller source file must remain exact.
    verified=[]
    for name, record in old['source']['files'].items():
        if not name.startswith('src/') or name in REVISED_OLD_FILES:
            continue
        path=config.ROOT/name
        if not path.is_file() or file_sha256(path) != record['sha256']:
            raise ValueError('Frozen physical/controller source differs: '+name)
        verified.append(name)
    if not any(n.startswith('src/certified_flight/') for n in verified):
        raise ValueError('No original certified source identity verified')
    return verified


def prepare(export, out):
    cfg=expected_config();export=Path(export);out=Path(out)
    if file_sha256(export) != EXPORT_SHA:
        raise ValueError('Frozen label export SHA-256 mismatch')
    source=source_identity(config.ROOT)
    if not source['source_clean']:
        raise ValueError('Commit revised source before the first replay fit')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use an empty independent replay directory')
    blocks=defaultdict(list);rounds={};seen=set();old=None;footer=None;verified=[]
    with gzip.open(export,'rt',encoding='utf8') as stream:
        for line in stream:
            item=json.loads(line)
            if item['kind']=='identity':
                old=item['manifest'];verified=_verify_reuse_contract(old,cfg)
            elif item['kind']=='round':
                r,c=item['record'],item['consumption']
                for obj in (r,c):
                    if content_hash({k:v for k,v in obj.items() if k!='sha256'})!=obj['sha256']:
                        raise ValueError('Frozen round/consumption digest changed')
                if r['experiment_id']!=SOURCE_ID or r['consumption_sha256']!=c['sha256']:
                    raise ValueError('Round belongs to a different experiment')
                if r['index'] in rounds:raise ValueError('Duplicate round')
                original_parent=initial_parent(old['resolved_config'],True,SOURCE_ID)
                if r['parent_policy_hash']!=original_parent.identity:
                    raise ValueError('Reuse permits only the original unchanged strong PC parent')
                rounds[r['index']]=(r,c)
            elif item['kind']=='table':
                i=item['round'];t=item['table'];r,c=rounds[i]
                key=(i,t['scenario_id'],t['target_id'],t['case_id'],t['snapshot_hash'])
                if key in seen:raise ValueError('Duplicate exported state')
                seen.add(key)
                if t not in c['tables'] or snapshot_hash(item['checkpoint'])!=t['snapshot_hash']:
                    raise ValueError('Table/snapshot differs from consumed evidence')
                if item['parent']!=r['parent_policy_hash']:
                    raise ValueError('Exported parent changed')
                actions=item['actions']
                if [a['action'] for a in actions]!=list(range(32)):
                    raise ValueError('Incomplete or reordered action table')
                baseline=item['baseline'];base_id=item['baseline_action_id']
                if base_id!=31:raise ValueError('Expected unchanged strong PC baseline')
                for a in actions:
                    if abs(a['advantage']-(a['candidate']['G']-baseline['G']))>1e-12:
                        raise ValueError('Stored advantage differs from original certified returns')
                    terminal=('G','hit','reason','t_end','range_km','V_end','failure_category','dD_km','dV_mps')
                    compact=dict(schema='v4r-advantage-label/1',experiment_id=SOURCE_ID,
                        scenario_id=t['scenario_id'],target_id=t['target_id'],case_id=t['case_id'],
                        snapshot_hash=t['snapshot_hash'],parent_policy_hash=r['parent_policy_hash'],
                        action_manifest_hash=content_hash(original_parent.manifest['action_manifest']),
                        action_id=a['action'],baseline_action_id=base_id,observation=item['observation'],
                        advantage=a['advantage'],t=float(t['t']),
                        baseline={k:baseline[k] for k in terminal},
                        candidate={k:a['candidate'][k] for k in terminal})
                    if content_hash(compact)!=t['action_scientific_sha256'][a['action']]:
                        raise ValueError('Certified scientific label digest mismatch')
                obs=[item['observation'][n] for n,_ in names_units(cfg)]
                advantage=[a['advantage'] for a in actions]
                hits=[int(a['candidate']['hit'])-int(baseline['hit']) for a in actions]
                end=[[a['candidate']['dD_km']/5,a['candidate']['dV_mps']/25] for a in actions]
                blocks[i].append((key,obs,advantage,hits,end,baseline['hit'],base_id))
            elif item['kind']=='footer':footer=item['stats']
            else:raise ValueError('Unknown exported record')
    if footer is None or footer['verified_states']!=1280 or len(seen)!=1280 or set(rounds)!=set(range(5)):
        raise ValueError('Incomplete five-round source export')
    arrays={};provenance=[]
    for i in range(5):
        b=sorted(blocks[i]);r,c=rounds[i]
        if len(b)!=256:raise ValueError('Missing source states')
        x=np.array([v[1] for v in b]);adv=np.array([v[2] for v in b]);h=np.array([v[3] for v in b])
        end=np.array([v[4] for v in b]).transpose(0,2,1)
        target=np.concatenate((adv[:,None],h[:,None],np.arcsinh(end)),axis=1)
        for name,value in dict(X=x,Y=target,A=adv,H=h,a0=np.array([v[6] for v in b]),
            groups=np.array([v[0][1] for v in b]),cases=np.array([v[0][3] for v in b]),
            baseline_hit=np.array([v[5] for v in b],bool),end=end).items():
            arrays[f'r{i}_{name}']=value
        provenance.append(dict(index=i,time=r['candidate_stage']['trust_guard']['active_time_s'],
            consumed_label_hash=r['consumed_label_hash'],round_sha256=r['sha256'],
            old_validation=r['candidate_stage']['validation'],
            parent_policy_hash=r['parent_policy_hash']))
    payload=dict(schema='v4r-decision-replay/1',source=source,resolved_config=cfg,
        source_experiment=SOURCE_ID,source_export_sha256=EXPORT_SHA,
        physical_dependency_sha256=old['dependencies']['sha256'],
        verified_original_source=verified,rounds=provenance,runtime=runtime_versions(),
        protocol_sha256=file_sha256(config.ROOT/'experiments/v4r/PROTOCOL_DECISION.md'),
        interpretation='Former outer folds reused for development; no independent deployment claim')
    payload['id']=content_hash(payload)
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'verified_dataset.npz',**arrays)
    payload['dataset_sha256']=file_sha256(out/'verified_dataset.npz')
    payload['sha256']=content_hash(payload)
    _write_once(out/'replay_identity.json',payload)
    print(json.dumps(dict(status='READY',id=payload['id'],states=1280,labels=40960),ensure_ascii=False),flush=True)


def _identity(out):
    meta=json.loads((out/'replay_identity.json').read_text('utf8'))
    if meta['sha256']!=content_hash({k:v for k,v in meta.items() if k!='sha256'}):
        raise ValueError('Replay identity digest changed')
    body={k:v for k,v in meta.items() if k not in ('id','sha256','dataset_sha256')}
    if content_hash(body)!=meta['id'] or file_sha256(out/'verified_dataset.npz')!=meta['dataset_sha256']:
        raise ValueError('Replay input identity changed')
    current=source_identity(config.ROOT)
    if not current['source_clean'] or current!=meta['source']:
        raise ValueError('Frozen fitting source changed; use a new replay identity')
    if file_sha256(config.ROOT/'experiments/v4r/PROTOCOL_DECISION.md')!=meta['protocol_sha256']:
        raise ValueError('Frozen replay protocol changed')
    if expected_config()!=meta['resolved_config'] or runtime_versions()!=meta['runtime']:
        raise ValueError('Frozen configuration or fitting runtime changed')
    return meta


@contextmanager
def _round_lock(path):
    """OS-released lock: concurrent copies refuse; an interrupted fit can resume."""
    with Path(path).open('a+b') as handle:
        handle.seek(0,2)
        if not handle.tell():handle.write(b'0');handle.flush()
        handle.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            handle.seek(0)
            if os.name=='nt':msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(handle,fcntl.LOCK_UN)


def fit_round(out,index):
    with _round_lock(Path(out)/f'round_{index:02d}.lock'):
        return _fit_round_locked(out,index)


def _fit_round_locked(out,index):
    out=Path(out);meta=_identity(out)
    if index not in range(5):raise ValueError('Only the five complete source rounds are reusable')
    destination=out/f'round_{index:02d}.json'
    if destination.exists():
        saved=json.loads(destination.read_text('utf8'))
        if saved['experiment_id']!=meta['id'] or content_hash({k:v for k,v in saved.items() if k!='sha256'})!=saved['sha256']:
            raise ValueError('Existing replay round identity mismatch')
        print('Verified completed replay round '+str(index+1));return
    marker=out/f'round_{index:02d}.started'
    if not marker.exists():
        _write_once(marker,dict(experiment_id=meta['id'],pid=os.getpid(),started=time.time()))
    elif json.loads(marker.read_text('utf8'))['experiment_id']!=meta['id']:
        raise ValueError('Interrupted replay belongs to another identity')
    started=time.perf_counter();cfg=meta['resolved_config'];info=meta['rounds'][index]
    with np.load(out/'verified_dataset.npz') as z:
        d={k:z[f'r{index}_{k}'] for k in ('X','Y','A','H','a0','groups','baseline_hit')}
    d['label_hash']=info['consumed_label_hash']
    d['reuse_provenance']=dict(source_experiment=SOURCE_ID,source_export_sha256=EXPORT_SHA,
        source_round_sha256=info['round_sha256'],source_parent_hash=info['parent_policy_hash'],
        original_label_hash=info['consumed_label_hash'],mode='explicit_verified_training_only_reuse')
    parent=initial_parent(cfg,True,meta['id'])
    stage=fit_stage_data(d,parent,cfg,1700+index,info['time'],steps=cfg['v4r']['decision_learning']['fit_steps'])
    for key in ('groups','fitting_groups','tuning_groups'):
        if stage['validation'][key]!=info['old_validation'][key]:
            raise ValueError('Replayed comparison must retain original scenario partitions')
    reload_choice=guarded_choose(json.loads(json.dumps(stage)),d['X'],d['a0'])
    choice=guarded_choose(stage,d['X'],d['a0'])
    if not np.array_equal(reload_choice,choice):raise ValueError('Serialized actor changed choices')
    if stage['validation']['passed']:
        policy=staged_parent(parent,stage,cfg)
        restored=parent_from_manifest(cfg,json.loads(json.dumps(policy.manifest)))
        if policy.identity!=restored.identity:raise ValueError('Frozen parent-chain reload changed identity')
        _write_once(out/f'candidate_{index:02d}.json',dict(experiment_id=meta['id'],
            stage_sha256=stage['sha256'],policy_hash=policy.identity,manifest=policy.manifest,
            scope='Development candidate; not accepted by certified full-flight gates'))
    splits={name:np.isin(d['groups'],stage['validation'][key]) for name,key in
            [('fitting','fitting_groups'),('tuning','tuning_groups'),('outer','groups')]}
    scores={name:selection_metrics(d['Y'][mask],choice[mask],d['a0'][mask],d['groups'][mask]) for name,mask in splits.items()}
    row=dict(schema='v4r-decision-replay-round/1',experiment_id=meta['id'],index=index,
        original_round_sha256=info['round_sha256'],stage=stage,metrics=scores,
        original_outer_metrics=info['old_validation']['outer_metrics'],
        checkpoint_steps=[m['checkpoint_step'] for m in stage['members']],
        wall_seconds=time.perf_counter()-started,physical_flights=0,
        status='DEVELOPMENT_PASS' if stage['validation']['passed'] else 'DEVELOPMENT_REJECTED')
    row['sha256']=content_hash(row);_write_once(destination,row)
    print(json.dumps({k:row[k] for k in ('index','status','metrics','checkpoint_steps','wall_seconds')},ensure_ascii=False),flush=True)


def summarize(out):
    out=Path(out);meta=_identity(out);rows=[]
    for i in range(5):
        p=out/f'round_{i:02d}.json'
        if not p.is_file():raise ValueError('Cannot summarize an incomplete five-round replay')
        r=json.loads(p.read_text('utf8'))
        if r['experiment_id']!=meta['id'] or content_hash({k:v for k,v in r.items() if k!='sha256'})!=r['sha256']:
            raise ValueError('Replay result identity changed')
        rows.append({k:r[k] for k in ('index','status','metrics','original_outer_metrics','checkpoint_steps','wall_seconds')})
    report=dict(experiment_id=meta['id'],rounds=rows,
        development_passed=sum(r['status']=='DEVELOPMENT_PASS' for r in rows),
        new_physical_flights=0,independent_test_opened=False,
        warning='Do not sum per-clock gains or label development selection an independent success')
    _write_once(out/'summary.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--export',required=True);a.add_argument('--out',required=True)
    a=sub.add_parser('fit');a.add_argument('--out',required=True);a.add_argument('--round',type=int,required=True)
    a=sub.add_parser('summarize');a.add_argument('--out',required=True)
    args=p.parse_args()
    if args.command=='prepare':prepare(args.export,args.out)
    elif args.command=='fit':fit_round(args.out,args.round)
    else:summarize(args.out)


if __name__=='__main__':main()
