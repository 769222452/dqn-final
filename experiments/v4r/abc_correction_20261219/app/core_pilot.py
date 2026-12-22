"""Frozen core experiment. An expansion proposal never constitutes adoption."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib, json, time
import numpy as np
from target_rl.scenario import density_field
from target_rl.v4r import policy_control as pc
from . import (area_run as run, area_design as d, area_queue, balanced, batches as b,
               cohorts, fitting, paired_evidence as audit)
from .contract import (check, CFG, Q, LABEL, NET, file_sha256, content_hash,
                       read, identity, teacher_model)
from .head_panel import MODELS, EXPERIMENTS

NAME = "L2-core-readiness-v1"
BASE = cohorts.BASE
OLD = "05f189a619b3dc2d454d8a17a8de8fd42cd22258d7c73217690f55fabef034f3"
PARENT = content_hash([OLD,"grow"])
V1 = "03a964e9187b5442afcef9375bce0d597fe19c357eebd80ba8d427a06b6d5d34"
V8 = MODELS["legacy8"]
HISTORY = "4617bc7f9b74427733eca843593b86d64ea20ffff8fbd702f80e9c3ab7df56c2"
PRIOR = {
    "done.json":"321748466182e65c06c6cc3409e4a419681093c7f79a337c4fb8129f0161d2b0",
    "identity.json":"a9aa6191a8aec923b18c75e3b5a8db8621d483544df1eccd7827c0f175cf56ff",
    "grow/morph/round_00/index.json":"0f91d1e8d2cfb2ad973f624cbb52d3d0a4391578b540c7534e4d3e1ec682892f",
    "grow/morph/task_draw_00.json":"9641129167f146973566d7b945b581a36f44d09fd79c749e3d0dc24faeb0a185",
    "grow/morph/policy_v01.json":"12ad85205c9cfa4a01e595a89d3f3347f9f3b55efcbee027c4e20316ec6c9a46",
}
STARTS = dict(witness=45221000, visit=45221100, confirm=45221200)
RULE = dict(batches=2, min_hits_per_batch=54, tasks_per_batch=60, min_per_target=10,
            attempts_per_target=12, allowed_failures=["COMPLETED_HIT","COMPLETED_MISS"],
            purpose="empirical expansion eligibility only; no adoption or test")
# All new panels are disjoint from the original R0 and each other. Evaluation rows
# collected by the teacher are never fed to either fit.
PANELS = {
    "witness":{"round_00":"teacher","frozen_v1":"v1","frozen_v8":"v8"},
    "visit":{"round_01":"v1"},
    "confirm":{"round_00":"teacher","frozen_v1":"v1","frozen_v8":"v8",
               "refit_cold":"cold","refit_warm":"warm"},
}

def coordinates():
    path=cohorts.I/"area_targets.json"
    check(file_sha256(path)==run.INPUT and file_sha256(cohorts.I/'core_history.json')==HISTORY,
          "changed pool or training witnesses")
    pool=read(path)
    d.validate_pool(pool)
    h=read(cohorts.I/'core_history.json')
    base=d.initial(pool['train'])
    keys={x['key'] for x in base}
    check(keys==set(h['hits']) and sorted(k for k,n in h['hits'].items() if n>=7)==h['chosen']
          and len(h['chosen'])==5,"unregistered high-support subset")
    chosen=[x for x in base if x['key'] in h['chosen']]
    return pool,base,chosen

def make_cases(targets,stage):
    tags=STARTS[stage]
    n=30 if stage=='witness' else 5
    check(len(targets)==n, "wrong target count")
    rows=[]
    for rep in range(30//n):
        rows.extend(d.make_panel(targets,"core"+stage+str(rep),first_seed=tags+len(rows)//2))
    audit.validate_manifest(rows,[NET,LABEL])
    check(len(rows)==120 and set(Counter((r['target']['range_km'],r['target']['speed_mps'])
        for r in rows).values())=={120//n},"unbalanced training panel")
    return rows

def seedset(model):
    return {int(k.rsplit('_',2)[1]) for k in model['fit_cases']} | {
        int(k.rsplit('_',1)[1]) for k in model.get('holdout_scenarios',[])}

def frozen(old):
    for name,digest in PRIOR.items():
        check(file_sha256(old/name)==digest,'parent file '+name)
    src=old/'grow/morph'
    check(read(old/'done.json')['experiment']==OLD and read(old/'done.json')['test_access'] is False,
          'wrong parent')
    a=read(src/'policy_v01.json')
    h=read(BASE/'evidence/legacy/morph/policy_v08.json')
    for model,expected,origin in ((a,V1,PARENT),(h,V8,EXPERIMENTS['legacy'])):
        pc.verify_policy(model,cfg=CFG)
        check(model['sha256']==expected and model['seed']==17 and model['certifier_q_margin']==Q
              and model['fit_identity']['experiment']==origin and not model['fit_identity'].get('geometry_lock')
              and model['drag_model']['sha256']==teacher_model()['sha256'],"wrong frozen policy")
    return {'teacher':None,'v1':a,'v8':h}

def spec(old,workers):
    models=frozen(old)
    pool,base,chosen=coordinates()
    plan=read(old/'grow/morph/task_draw_00.json')
    r0=plan['cases']
    check(plan['targets']==base and r0==d.make_panel(base,'fit0')+d.make_panel(pool['hold'],'hold'),
          'R0 draw changed')
    held=sorted({q['case_id'][:-2] for q in r0[120:]})
    check(held==models['v1']['holdout_scenarios'] and len(held)==20,'changed internal validation')
    panels={stage:make_cases(base if stage=='witness' else chosen,stage) for stage in STARTS}
    audit_seeds={s+i for s in d.S.values() for i in range(60)}
    for policy in [models['v1'],models['v8'],teacher_model()]:
        audit_seeds.update(seedset(policy))
    proof=pool['protocol']
    check(proof['scenario_range_inclusive']==[45220000,45229999] and proof['scenario_collisions']==0,
          "missing seed exclusion proof")
    digest=hashlib.sha256()
    for k,rows in panels.items():
        new={x['scenario']['seed'] for x in rows}
        check(new==set(range(STARTS[k],STARTS[k]+60)) and not new & audit_seeds and
              min(new)>=45221000 and max(new)<=45229999,"scenario overlap")
        audit_seeds.update(new)
        for case in rows[::2]:
            v=density_field(d.scenario('L2',case['scenario']['seed'],CFG),CFG)[1]
            check(np.isfinite(v).all() and (v>0).all(),"invalid density")
            digest.update(np.asarray(v,dtype='<f8').tobytes())
    co=dict(targets=base,core=chosen,held=held,panels=panels,roles=PANELS,rule=RULE)
    code={k:file_sha256(BASE/k) for k in ('train_core.py','ops/core.sbatch','ops/inside_core.sh',
           'ops/build_core_evidence.py','CORE_ZH.md','evidence/legacy/morph/policy_v08.json')}
    if (BASE/'DRIVER_COMMIT').exists():
        code.update(driver=(BASE/'DRIVER_COMMIT').read_text().strip(),launch=file_sha256(BASE/'launch.sha256'))
    manifest=dict(name=NAME,variant='balanced',fit_seed=17,rounds=2,test_access=False,
        binding=cohorts.input_identity(),holdout_sha256=content_hash(held),
        train=[cohorts.entry("fit",rows) for rows in (r0,panels['visit'])],
        plan=dict(source=balanced.SOURCE,profile="core_readiness",held_scenes=20,roles=["grow"],
                  inputs=content_hash(co),code=code,protocol=RULE,prior=PRIOR,prior_id=OLD,
                  v1=V1,v8=V8,new_flights=1080,density_sha256=digest.hexdigest()))
    meta=identity(17,'balanced',workers,manifest,'uniform')
    check(meta['source']['source_clean'] and not meta['test_access'],"unclean or unauthorized test")
    prior=read(old/'identity.json')
    for key in ['config','teacher','seed']:
        check(meta[key]==prior[key],"different physics or teacher")
    check(meta['physics']['sha256']==prior['physics']['sha256'],"physical configuration")
    return meta,co,models

def batch(meta,stage,name,rows,model):
    role=PANELS[stage][name]
    method=LABEL if name.startswith("round_") else NET
    desc=dict(name=name,mode=method,stage=stage,role=role,actor=model['sha256'] if model else None,
              n=len(rows),cases_sha256=content_hash(rows))
    return (dict(meta,core_batch=desc),method,rows,model)

def validate_actor(meta,name,rows,model):
    e=meta['core_batch']
    role=PANELS[e['stage']][name]
    check(meta['design']['name']==NAME and e['role']==role and e['name']==name
          and e['mode']==(LABEL if name.startswith('round_') else NET)
          and e['actor']==(model['sha256'] if model else None)
          and (model is None)==(role=='teacher') and meta['test_access'] is False,
          "bad core actor binding")
    if model is None:return
    pc.verify_policy(model,cfg=CFG)
    fit=model['fit_identity']
    check(model['seed']==17 and model['certifier_q_margin']==Q and not fit.get("geometry_lock")
          and model['drag_model']['sha256']==meta['teacher'] and
          not seedset(model).intersection(q['scenario']['seed'] for q in rows),"actor leak")
    if role in ('v1','v8'):
        check((model['sha256'],fit['experiment'])==((V1,PARENT) if role=='v1' else
              (V8,EXPERIMENTS['legacy'])),"unexpected source")
    else:
        check(fit['experiment']==meta['id'] and role in ('cold','warm') and
              fit.get('warm_parent_sha256')==(V1 if role=='warm' else None)
              and len(fit['plan_data'])==2 and fit['plan_data'][1]['actor']==V1,
              "wrong refit branch")

def gate(rows,targets):
    xy={d.key_xy(t):t['key'] for t in targets}
    check(len(xy)==5 and len(rows)==len(set(r['case_id'] for r in rows))==120,"gate denominator")
    windows=[]
    for j in [0,60]:
        q=rows[j:j+60]
        check(set(Counter(map(run.xy,q)).values())=={12} and set(map(run.xy,q))==set(xy),
              "missing target")
        check(len({r["seed"] for r in q})==30 and set(Counter(r['seed'] for r in q).values())=={2},
              "missing scenario")
        check(all(type(r['hit'])==bool and r['hit']==(r['failure_category']=='COMPLETED_HIT') and
                  (not r['hit'] or (not r['physical_violation'] and r['t_end']==1200
                   and abs(r['dD_km'])<=5 and abs(r['dV_mps'])<=25)) for r in q),"hit mismatch")
        hits={k:sum(r['hit'] for r in q if run.xy(r)==x) for x,k in xy.items()}
        reasons=[]
        if sum(hits.values())<RULE['min_hits_per_batch']:reasons.append('TOTAL')
        if min(hits.values())<RULE['min_per_target']:reasons.append('WEAK_TARGET')
        if any(r['failure_category'] not in RULE['allowed_failures'] or r['physical_violation']
               for r in q):reasons.append('SAFETY_OR_INCOMPLETE')
        windows.append(dict(total=sum(hits.values()),by_target=hits,reasons=reasons))
    check(len(set(r['seed'] for r in rows))==60,'probe windows overlap')
    return dict(windows=windows,passed=all(not w['reasons'] for w in windows))

def import_r0(old,root,meta,models,held,verify):
    # Copy historical raw bytes to an isolated folder before any derived writes.
    src=old/'grow/morph'
    cases=read(src/'task_draw_00.json')['cases']
    ref=models['v1']['fit_identity']['plan_data'][0]
    src_dir=src/'round_00'
    imported=root/'imported/morph'
    dst=imported/'round_00'
    idx=read(src_dir/'index.json')
    check(idx['binding']==ref['binding'] and ref['index_sha256']==file_sha256(src_dir/'index.json')
          and idx['flights_sha256']==file_sha256(src_dir/'flights.jsonl')
          and len(idx['records'])==len(cases)==160,"original index")
    check(set((src_dir/'records').glob('*.json.gz'))==
          {src_dir/'records'/(c['case_id']+'.json.gz') for c in cases},'original R0 incomplete')
    def copy(f):
        if verify:check((dst/f).is_file(),'missing historical copy')
        b.atom(dst/f,(src_dir/f).read_bytes())
    for f in ('binding.json','index.json','flights.jsonl'):copy(f)
    for case,receipt in zip(cases,idx['records'],strict=True):
        name='records/'+case['case_id']+'.json.gz'
        check(case['case_id']==receipt['case_id'] and file_sha256(src_dir/name)==receipt['record_sha256'],
              "prior record mismatch")
        copy(name)
    prev=run.route_meta(read(old/'identity.json'),'grow')
    prev['design']['train'][0]=cohorts.entry('fit',cases)
    agg=fitting.Aggregate(True,prev,held)
    rows=b.read_rows(imported,'round_00',LABEL,cases,prev,None)
    agg.add(imported,0,rows,cases,None)
    check(agg.history==models['v1']['fit_identity']['plan_data'] and
          prev['design']['train'][0]==meta['design']['train'][0],"R0 lineage")
    # Preserve the original batch identifier in history. Further records get only the new ID.
    agg.meta=dict(meta,area_pilot='grow')
    return agg

def summarize(result):
    by_model={}
    for role,rows in result.items():
        by_model[role]=dict(**run.stat(rows),terminal=audit.terminal_errors(rows))
    return dict(scores=by_model,vs_v1={k:run.paired(result['v1'],v) for k,v in result.items() if k!='v1'})

def compute(old,root,meta,co,models,verify):
    log={}
    def seal(path,obj):
        if verify:check((root/path).is_file(),"missing "+str(path))
        b.save(root/path,obj)
    def execute(stage):
        rows=co['panels'][stage]
        panels={('grow',name):batch(meta,stage,name,rows,models[role])
                for name,role in PANELS[stage].items()}
        # Separate directories distinguish the two independent evaluation panels.
        loc=root/stage
        loc.mkdir(exist_ok=True)
        b.check_stop(root)
        if not verify:b.progress(root,'stage',stage=stage)
        result=area_queue.run(loc,stage,panels,verify)
        data={}
        for (r,name),records in result.items():
            key=PANELS[stage][name]
            check(len(records)==120 and key not in data,"batch count")
            data[key]=records
            f=loc/r/'morph'/name/'index.json'
            log[f.relative_to(root).as_posix()]=file_sha256(f)
        check(len(data)==len(panels),'missing policy')
        return data
    agg=import_r0(old,root,meta,models,co['held'],verify)
    full=execute('witness')
    first=summarize(full)
    seal('witness_summary.json',first)
    fit=execute('visit')
    agg.add(root/'visit/grow/morph',1,fit['v1'],co['panels']['visit'],models['v1'])
    diagnostics={}
    for mode in ('cold','warm'):
        if not verify:b.progress(root,'fit',mode=mode)
        folder=root/mode
        timing=folder/'wall.json'
        if verify:check((folder/'policy_v02.json').is_file() and timing.is_file(),'missing candidate')
        before=time.monotonic()
        exists=(folder/'policy_v02.json').exists()
        m,counts=agg.fit(folder,2,warm_parent=models['v1'] if mode=='warm' else None)
        if not timing.exists():
            b.save(timing,dict(seconds=None if exists else time.monotonic()-before,policy=m['sha256']))
        check(read(timing)['policy']==m['sha256'],'timing identity')
        models[mode]=m
        diagnostics[mode]=dict(policy=m['sha256'],validation=fitting.reference_loss(agg,m),
            counts=counts,labels=agg.weighting,timing=read(timing))
    for key in ('fit_cases','holdout_scenarios','obs_mean','obs_std','training','seed'):
        check(models['cold'][key]==models['warm'][key],'training mismatch '+key)
    check(diagnostics['cold']['labels']==diagnostics['warm']['labels'] and
          models['cold']['fit_identity']['plan_data']==models['warm']['fit_identity']['plan_data'],
          'unpaired training data')
    seal('training.json',diagnostics)
    final=execute('confirm')
    checks={k:gate(v,co['core']) for k,v in final.items()}
    eligible=[role for role in ('cold','warm') if checks[role]['passed']]
    decision=dict(eligible=eligible,scope='PROPOSE_EXPANSION' if eligible else 'KEEP_CORE',
                  # No formal adoption or use of the final test can occur in this experiment.
                  adopted=False,next_training_targets=None if eligible else [x['key'] for x in co['core']])
    result=dict(experiment=meta['id'],witness=first,visit=run.stat(fit['v1']),fit=diagnostics,
                confirm=summarize(final),warm_minus_cold=run.paired(final['cold'],final['warm']),
                gates=checks,decision=decision,new_flights=sum(len(v) for q in (full,fit,final) for v in q.values()),
                imported=160,test_access=False)
    check(len(log)==9 and result['new_flights']==1080,'missing attempts')
    seal('receipts.json',log)
    seal('summary.json',result)
    return result
