"""Continue the frozen center17 v1 pair with aggregate, on-policy DAgger visits."""
import argparse
import json
import traceback
from pathlib import Path
import center17 as c
from center17 import (ARMS, SEED, CFG, LOCK, pc, np, read, check, digest,
                      file_sha256, emit, progress, Projection)

PARENT = '6fa47ad9d4fcbeafda1a6c77b0fae6ed6e74609182403e1c18d856032416363f'
SEAL = '15fdefdcd3aa6d32d1444877865ffdc555272c6cfcc5bf1bd2fd868673eec95b'
FINAL = 5

def parent_snapshot(old, smoke, parts):
    rec = read(old/'done.json')
    meta = read(old/'identity.json')
    if not smoke:
        check(file_sha256(old/'done.json') == SEAL and meta['id'] == PARENT, 'unrecognized v1')
    check(rec['identity'] == meta['id'] and meta['smoke'] is smoke and
          not rec['test_access'] and not meta['test_access'] and
          rec['flights'] == 2*sum(map(len,parts.values())), 'wrong first run')
    check(all(file_sha256(old/f) == h for f,h in rec['files'].items()), 'damaged v1')
    check(read(old/'cohorts.json') == parts and (old/'targets.csv').read_bytes() == c.table(parts)
          and meta['panels'] == digest(parts) and meta['design'] == c.DESIGN, 'changed panel')
    report = read(old/'summary.json')
    models = {}
    for a in ARMS:
        policy = pc.verify_policy(read(old/a/'policy_v01.json'), cfg=CFG)
        check(policy['sha256'] == report['policies'][a] and policy['seed'] == SEED and
              policy['fit_identity']['arm'] == a and policy['fit_identity']['experiment'] == meta['id']
              and policy['drag_model'] == c.teacher_model(), 'wrong first model')
        models[a] = policy
    return meta, models, report

def contract(old, meta, parts, smoke):
    before, models, report = parent_snapshot(old, smoke, parts)
    for k in ['config','teacher','lock','seed','actor_source','training','hidden','source','physics',
              'runtime','python','workers','panels']:
        check(meta[k] == before[k], 'runtime drift '+k)
    info = dict(meta)
    info.pop('id')
    info['code'] = dict(info['code'], **{'center17_gen5.py':file_sha256(Path(__file__))})
    info['schema'] = 'v4r-center-paired-no-solver/2'
    info['design'] = dict(c.DESIGN, new_generation_count=FINAL-1, final_version=FINAL,
                          collection='student_rollout_teacher_labels', collector='previous_generation',
                          sampling='same_fit_and_hold_fields', fit='aggregate_from_r0_refit',
                          stages=[s for k in range(2, FINAL+1) for s in
                                  [f'round_{k-1:02}', f'development_v{k:02}']])
    info['parent'] = dict(id=before['id'],receipt=file_sha256(old/'done.json'),policies=report['policies'])
    return dict(info,id=digest(info)), before, models, report

class Visits:
    def __init__(self, cases, arm):
        self.cases = cases
        self.arm = arm
        self.held = {x['case_id'][:-2] for x in cases if x['split']=='hold'}
        check(self.held and {x['split'] for x in cases} == {'fit','hold'} and
              len({x['scenario_id'] for x in cases}) == len(cases), 'collection split')
        self.samples, self.keys, self.groups, self.statuses, self.targets = [], [], [], [], []
        self.sources, self.skipped = [], []

    def collect(self, root, meta, i, actor):
        check(i==len(self.sources) and (actor is None)==(i==0), 'order or missing collector')
        phase = f'round_{i:02}'
        folder = root/self.arm/phase
        b = read(folder/'binding.json')
        check(b==c.binding(meta['id'],self.arm,phase,self.cases,actor) and b['mode']==c.LABEL,
              'wrong collector')
        idx = read(folder/'index.json')
        check(len(idx['hashes'])==idx['n']==len(self.cases), 'incomplete collection')
        self.sources.append(dict(binding=b['sha'],index_sha256=file_sha256(folder/'index.json')))
        for case,h in zip(self.cases,idx['hashes'],strict=True):
            key = case['case_id']
            data,row = c.load_record(folder/'records'/(key+'.json.gz'),case,b)
            check(row['record_sha256']==h, 'visit hash mismatch')
            name = f'r{i}_{key}'
            labels = data['labels']
            if len(labels)<2:
                self.skipped.append(name)
                continue
            obs,raw,tgt,st,_ = zip(*labels,strict=True)
            self.samples.append((name,np.asarray(obs,float),np.asarray(raw,float)))
            self.targets.append(np.asarray(tgt,float))
            self.statuses.append(np.asarray(st,str))
            self.keys.append(key)
            self.groups.append(key[:-2])

    def project(self):
        val = self.held.intersection(self.groups)
        check(val and val<set(self.groups), 'no fitting data')
        view = Projection(self.samples,self.keys,self.groups,self.statuses,self.targets,val,len(self.sources))
        return view, val

    def fit(self, root, meta, version, verify):
        check(version==len(self.sources) and 2<=version<=meta['design']['final_version'], 'incomplete history')
        view,val = self.project()
        check(view.ledger['new_fit_labels']>0,'no novel training labels')
        rec=dict(experiment=meta['id'],fit_seed=SEED,variant='center17_dagger',repeated_scenarios=True,
                 label_contract=dict(schema=pc.LABEL_CONTRACT,fit_mode='use_validated_executable_training_targets'),
                 plan_data=list(self.sources),teacher=meta['teacher'],holdout_sha256=digest(sorted(self.held)),
                 initial_data_sha256=view.signature,weighting=view.ledger,short_visits=list(self.skipped),
                 arm=self.arm,version=version)
        if self.arm=='fixed':
            rec['geometry_lock']=LOCK
        folder=root/self.arm/f'round_{version-1:02}'
        path=root/self.arm/f'policy_v{version:02}.json'
        return c.fit_projected(path,folder,view,rec,val,list(self.skipped),verify)

def stages(old, root, meta, orig, models, report, parts, verify, *, resume=None):
    visits=parts['fit']+parts['hold']
    history={a:Visits(visits,a) for a in ARMS}
    if not verify:
        progress(root,'checking_v1',identity=meta['id'],workers=meta['workers'])
    for a in ARMS:
        history[a].collect(old,orig,0,None)
    previous=c.build_stage(old,orig,'development_v01',parts['dev'],models,True)
    check(c.compare(previous)==report['dev'],'v1 dev drift')
    records=[dict(version=1,policies=report['policies'],dev=report['dev'])]
    if resume is not None:
        # Replay the frozen collection records without flying or refitting the first five versions.
        prior, prior_meta, prior_summary = resume
        for version in range(2, FINAL+1):
            item=prior_summary['generations'][version-1]
            check(item['version']==version and item['collector']=={a:p['sha256'] for a,p in models.items()},
                  'collector chain broken')
            for a in ARMS:
                history[a].collect(prior,prior_meta,version-1,models[a])
                models[a]=history[a].fit(prior,prior_meta,version,True)
                check(models[a]['sha256']==item['policies'][a],'checkpoint chain broken')
            records.append(item)
        previous=c.build_stage(prior,prior_meta,'development_v05',parts['dev'],models,True)
        check(c.compare(previous)==records[-1]['dev'],'v5 development evidence changed')
        check(records==prior_summary['generations'],'version history drift')
    tracked=[]
    for v in range(len(records)+1,meta['design']['final_version']+1):
        check(not (root/'STOP').exists(),'stopped')
        phase=f'round_{v-1:02}'
        stage=f'development_v{v:02}'
        collectors={a:p['sha256'] for a,p in models.items()}
        visits_out=c.build_stage(root,meta,phase,visits,models,verify)
        if not verify:
            progress(root,'fit',version=v,collection_hits={a:c.summary(visits_out[a])['hit'] for a in ARMS})
        candidate={}
        train={}
        for a in ARMS:
            history[a].collect(root,meta,v-1,models[a])
            candidate[a]=history[a].fit(root,meta,v,verify)
            policy=candidate[a]
            train[a]=dict(new_fit_labels=policy['fit_identity']['weighting']['new_fit_labels'],
                          counts=policy['fit_counts'],labels=policy['label_training'])
            if not verify:progress(root,'fitted',version=v,arm=a,labels=train[a]['new_fit_labels'])
            tracked.extend([f'{a}/policy_v{v:02}.json',f'{a}/{phase}/weights.json',
                            f'{a}/{phase}/index.json',f'{a}/{stage}/index.json'])
        current=c.build_stage(root,meta,stage,parts['dev'],candidate,verify)
        comparison=c.compare(current)
        adjacent={a:c.compare(dict(fixed=previous[a],morph=current[a]))['pair'] for a in ARMS}
        # Give within-arm changes unambiguous names.
        for stats in adjacent.values():
            stats['new_hits']=stats.pop('only_morph')
            stats['lost_hits']=stats.pop('only_fixed')
        item=dict(version=v,collector=collectors,policies={a:p['sha256'] for a,p in candidate.items()},
                  train=train,collection=c.compare(visits_out),dev=comparison,change_vs_previous=adjacent)
        recname=f'generation_{v:02}.json'
        emit(root/recname,item,verify)
        tracked.append(recname)
        records.append(item)
        if not verify:
            progress(root,'generation_complete',version=v,hits={a:comparison[a]['hit'] for a in ARMS},
                     difference_pp=comparison['pair']['delta_hit_pp'])
        previous,models=current,candidate
    return records,tracked

def run(mode,old,root,workers,smoke):
    check(1<=workers<=8 if smoke else workers==96, 'worker count')
    for path in [old,c.BASE,c.ROOT]:
        check(not(root==path or root in path.parents or path in root.parents),'unsafe output directory')
    check(mode=='verify' or not (root/'done.json').exists(), 'already finished')
    parts=c.cohort(smoke)
    base=c.identity(parts,workers,smoke)
    meta,orig,models,report=contract(old,base,parts,smoke)
    verify=mode=='verify'
    emit(root/'identity.json',meta,verify)
    emit(root/'cohorts.json',parts,verify)
    c.emit_bytes(root/'targets.csv',c.table(parts),verify)
    if mode=='prepare':
        print('GEN5_PREPARED',meta['id'],meta['panels'],file_sha256(root/'targets.csv'),flush=True)
        return
    records,tracked=stages(old,root,meta,orig,models,report,parts,verify)
    check(len(records)==FINAL and file_sha256(old/'done.json')==meta['parent']['receipt'],'parent drift')
    n=2*sum(map(len,parts.values()))
    result=dict(identity=meta['id'],parent=meta['parent'],generations=records,flights=FINAL*n,
                new_flights=(FINAL-1)*n,seed=SEED,test_access=False)
    emit(root/'summary.json',result,verify)
    tracked+=['summary.json','identity.json','cohorts.json','targets.csv']
    emit(root/'done.json',dict(identity=meta['id'],flights=FINAL*n,new_flights=(FINAL-1)*n,
         parent=meta['parent'],files={p:file_sha256(root/p) for p in tracked},test_access=False),verify)
    if verify:
        print('VERIFIED_GEN5',meta['id'],result['new_flights'],flush=True)
    else:
        progress(root,'complete',versions=FINAL,flights=FINAL*n,new_flights=(FINAL-1)*n)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['prepare','train','verify'])
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=96)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    run(a.mode,a.parent.resolve(),a.out.resolve(),a.workers,a.smoke)
