"""Single-allocation run. The only model selection happens on the 120 fit cases."""
import sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from .search import *
def code():
    return {n:file_sha256(SRC/n)for n in ('__init__.py','policy.py','learning.py','search.py','run.py','checks.py','inside.sh','job.sbatch')}
def prepare():
    q=cloud.prepare()
    models=cloud.models()
    p=models['final']
    check(p['sha256']==PARENT and p['seed']==17 and p['phases']==[400.,800.] and c.CFG['hit']==dict(range_km=5.,speed_mps=25.),'parent')
    check(len(CASES)==400 and [len(ids(g))for g in ['fit','hold','dev']]==[120,40,120],'panels')
    check(LEVELS==[0.,.2,.4,.6,.8,1.],'tiers')
    return dict(schema='early17/1',parent=PARENT,fit=ids('fit'),cohorts=digest(PANELS),search=SPEC,
        workers=96,plan='all fit baselines, all schedules x120; frozen fit120 +3 reload; (hold40 dev120 repeat120) x3',
        run_source=(SRC/'revision.txt').read_text().strip(),files=code(),physics=q['identity']['physics']['sha256'],
        history=q,prior_note='history describes parent checkpoint preparation, not this training schedule',
        design=digest(SPEC),n=TOTAL)
def flight_path(role,k):return ROOT/'flights'/role/f'{k}.json.gz'
def check_prefix(d,b,t):
    for attr,dt in [('steps',3),('execution',3),('requests',12),('trace',48),('plans',48)]:
        n=t//dt+int(attr in ('trace','plans'))
        check(d[attr][:n]==b[attr][:n],'counterfactual prefix drift '+attr)
MEM={}
def init(key):
    MEM.update(key=key,p=cloud.models()['final'],models={})
    ca.runtime()
def work(task):
    name,model,k,training=task
    check(not (ROOT/'STOP').exists()and (k in ids('fit') if training else (ROOT/'frozen.json').exists()),'out of split')
    if name not in MEM['models']:
        rec=load(ROOT/'policies'/f'{name}.json')
        check(rec['role']==name and rec['key']==MEM['key']and rec['parent']==PARENT and digest(rec)==model,'version drift')
        if name in ('final','reload'):
            saved=restore(ROOT/'frozen.json',MEM['key'])
            check(rec['rule']==saved['rule'],'checkpoint mismatch')
        MEM['models'][name]=model,dict(rec['rule'])
    h,a=MEM['models'][name];check(h==model,'policy changed')
    p=MEM['p']
    path=flight_path(name,k)
    if path.exists():
        z=load(path);d=z['data']
        check(z['case']==CASES[k]and z['model']==h and z['key']==MEM['key']and z['role']==name and z['digest']==digest(d),'stale file')
        validate(d,p,a,k)
    else:
        d=run_flight(p,a,k)
        validate(d,p,a,k)
        z=dict(role=name,key=MEM['key'],case=CASES[k],model=h,backbone=PARENT,data=d,digest=digest(d))
        save(path,z)
        check(load(path)==z,'receipt differs')
    if training and name in ACTIONS:
        check_prefix(d,load(flight_path('base',k))['data'],ACTIONS[name][0])
    if name=='reload':equivalent(d,load(flight_path('final',k))['data'])
    return name,k,summary(k,d,file_sha256(path)),os.getpid()
def execute():
    check(int(os.environ['SLURM_CPUS_PER_TASK'])==96 and len(os.sched_getaffinity(0))>=96,'allocation')
    spec=prepare()
    check(load(c.BASE/'preflight_early.json')==spec,'environment changed')
    key=digest(spec)
    if ROOT.exists():
        check(load(ROOT/'protocol.json')==spec and not (ROOT/'complete.json').exists(),'completed or wrong run')
    save(ROOT/'protocol.json',spec);save(ROOT/'cohorts.json',PANELS)
    job=os.environ['SLURM_JOB_ID']
    save(ROOT/f'allocation_{job}.json',dict(job=job,affinity=sorted(os.sched_getaffinity(0)),protocol=key))
    start=time.perf_counter()
    tally=set();workers=set()
    def batch(tag,pop,ks,training):
        check(not training or (set(ks)<=set(ids('fit')) and not (ROOT/'STOP').exists()),'training only')
        if not training:check((ROOT/'frozen.json').is_file(),'freeze first')
        tasks=[];records={m:{}for m in pop}
        for name,a in pop.items():
            rec=dict(role=name,parent=PARENT,key=key,rule=dict(a))
            save(ROOT/'policies'/f'{name}.json',rec)
            tasks.extend((name,digest(rec),k,training)for k in ks)
        check(not any((m,k)in tally for m,_,k,_ in tasks),'duplicates')
        print('START',tag,len(tasks),flush=True)
        fs=[pool.submit(work,item)for item in tasks]
        try:
            for j,f in enumerate(as_completed(fs),1):
                name,k,row,pid=f.result()
                check(not (ROOT/'STOP').exists()and k not in records[name],'stopped or repeated')
                workers.add(pid);tally.add((name,k));records[name][k]=row
                print('FLIGHT',tag,j,len(tasks),len(tally),name,k,int(row['hit']),row['category'],pid,round(row['seconds'],2),round(time.perf_counter()-start,2),flush=True)
        except BaseException:
            for f in fs:f.cancel()
            raise
        check(all(set(t)==set(ks)for t in records.values()),'incomplete')
        save(ROOT/'receipts'/f'{tag}.json',dict(tag=tag,protocol=key,records={m:[a[k]for k in ks]for m,a in records.items()}))
        for m,a in records.items():
            s=score(a,ks)
            print('END',tag,m,s['hits'],len(ks),round(s['G'],5),len(s['fail']),len(s['violations']),flush=True)
        return records
    with ProcessPoolExecutor(max_workers=96,mp_context=get_context('spawn'),initializer=init,initargs=(key,))as pool:
        b=dict(mode='base')
        base=batch('baseline',{'base':b},ids('fit'),True)['base']
        probes=batch('actions',options(),ids('fit'),True)
        traces={k:load(flight_path('base',k))['data']['trace']for k in ids('fit')}
        current,selection=fit(dict(base=base,**probes),traces)
        save(ROOT/'selection.json',selection)
        parent=cloud.models()['final']
        save(ROOT/'frozen.json',deployment(parent,current,key))
        model=restore(ROOT/'frozen.json',key)
        ref=selection['constant']
        print('FROZEN',model['sha256'],'cv',selection['cv'][selection['chosen']]['hits'],'ref',ref,flush=True)
        final=batch('fit',{'final':current},ids('fit'),False)['final']
        sources={}
        for i,k in enumerate(ids('fit')):
            active=final[k]['active']
            source='base' if active is None else next(m for m,(t,n)in ACTIONS.items() if t==active[0] and n==active[2][1])
            check(source==selection['train']['picked'][i],'policy clock diverged from dry-run')
            equivalent(load(flight_path('final',k))['data'],load(flight_path(source,k))['data'])
            sources[str(k)]=source
        save(ROOT/'replay.json',sources)
        selected=[k for k in ids('fit')if sources[str(k)]!='base']
        batch('reload',{'reload':current},(selected+[k for k in ids('fit')if k not in selected])[:3],False)
        for s in ('hold','dev','repeat'):
            pop=dict(base=b,constant=(b if ref=='base' else options()[ref]),final=current)
            both=batch(s,pop,ids(s),False)
            for k in ids(s):
                d=load(flight_path('base',k))['data']
                for name in ('constant','final'):
                    y=load(flight_path(name,k))['data']
                    a=both[name][k]['active']
                    if a is None:equivalent(y,d)
                    else:check_prefix(y,d,int(a[0]))
    check(len(tally)==TOTAL==len(list((ROOT/'flights').glob('*/*.json.gz'))),'flight count')
    save(ROOT/'complete.json',dict(job=job,trained=key,model=model['sha256'],workers=len(workers),
          flights=len(tally),elapsed=time.perf_counter()-start,accessed_test=False,fit_replay=120,reload=3,
          schedules=len(ACTIONS),constant=ref))
    print('COMPLETE',len(tally),len(workers),round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='preflight':
        spec=prepare();save(c.BASE/'preflight_early.json',spec);print('READY',digest(spec),spec['n'])
    elif sys.argv[1]=='run':execute()
    else:raise ValueError('unknown command')
