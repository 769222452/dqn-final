"""Isolated Linux batch. Full records, independently checked frozen proposals and actual stored plans."""
import json, gzip, os, time, sys, shutil
from pathlib import Path
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor,as_completed
from study import canonical,digest,guard,np
import policy as pol
from adaptive17 import flights as f, curriculum, contract as t, return_rollout as rr, evidence
from adaptive17.contract import ROOT,c,file_sha256
B=Path(__file__).resolve().parent
D=c.read(B/'design.json')
H=D['actor']
QUERY={'Q0':0,'Q1':1,'Q12':12}

def case_of(x):
    name=x['task'];s=int(x['seed'])
    target=dict(name=name,range_km=float(x['target_range_km']),speed_mps=float(x['target_speed_mps']))
    return dict(case_id=name,target_id=name,scenario_id=f'L2_{s}',scenario=c.asdict(c.scenario('L2',s,c.CFG)),
                slot=0,split='fit',stream=17,target=target)

def choose(tag,heads,first,q,label):
    i=q['index'];base=q['base'];box=rr.bounds(q['prev'])
    action=pol.act(D,heads,'I' if tag in QUERY else tag,first,i,q['obs'],base,box)
    if QUERY.get(tag)==i:
        guard(label[0]==q['obs'],'wrong teacher query')
        if label[3] in rr.pc.TRAINABLE_LABEL_STATUSES:
            action=label[2]
            guard(np.all(np.array(action)>=box[0])and np.all(np.array(action)<=box[1]),'out of box teacher')
    return action

def simulate(case,tag,heads):
    if tag=='T':return dict(data=f.simulate(case,None,c.LABEL),decisions=[],labels=[])
    rr._inputs(case,H,None)
    log=[];labels=[];until=QUERY.get(tag,-1)
    class Student(rr._student_factory(log,None)):
        def __init__(self,env,model):
            super().__init__(env,model)
            if until>=0:self.reference=rr.ca.Teacher(env,rr.ca.teacher_model())
        def plan(self,env):
            i=len(log);label=None
            if i<=until:
                guard(self.reference.next_cycle==env.t,'teacher clock')
                label=rr.ca._visit(env,self.reference,self,initial=(i==0))
                labels.append(label)
            u=super().plan(env);q=log[-1]
            act=choose(tag,heads,log[0]['obs'],q,label)
            if act==q['base']:return u
            z=rr._selected(dict(index=i,action=act),i,q['prev'],u)
            q['action']=z.tolist()
            return z
    old=rr.ca.fly;visit=rr.ca._visit;ctor=rr.ca.Teacher.__init__
    def forbid(*a,**kw):raise RuntimeError('teacher called during autonomous rollout')
    def fly(*a,**kw):return old(*a,student=Student,**kw)
    try:
        rr.ca.fly=fly
        if until<0:rr.ca._visit=forbid;rr.ca.Teacher.__init__=forbid
        d=f.simulate(case,H,c.NET)
    finally:
        rr.ca.fly=old;rr.ca._visit=visit;rr.ca.Teacher.__init__=ctor
    return dict(data=d,decisions=log,labels=labels)

def verify(obj,x,tag,heads):
    data=obj['data'];seq=obj['decisions'];labs=obj['labels'];case=case_of(x)
    if tag=='T':
        guard(not seq and not labs,'teacher identity')
        return f.check_flight(data,case,None,c.LABEL)
    p=rr._inputs(case,H,None)
    row=f.check_flight(data,case,H,c.NET)
    rr.refine_actor._transitions(data)
    guard(not data['labels'] and not {'teacher_sha256','teacher_s','teacher_cycles'}.intersection(row['controller']),'bad student role')
    guard(len(labs)==min(QUERY.get(tag,-1)+1,len(seq)),'teacher ledger')
    for j,(o,raw,target,st,detail)in enumerate(labs):
        guard(o==seq[j]['obs'],'teacher observation')
        rr.pc.validate_label_record(np.array(o),np.array(raw),np.array(target),st,detail,initial=(j==0))
    # Extend the verifier's single-action dispatch to multiple times in this worker.
    # The original checker still reconstructs every R03 proposal and checks plant state and memory.
    checked=[];original=rr._selected
    def dispatch(none,i,prev,base):
        guard(none is None and i==len(checked),'dispatch sequence')
        q=seq[i]
        act=choose(tag,heads,seq[0]['obs'],q,labs[i] if i<len(labs)else None)
        checked.append(i)
        a=dict(index=i,action=act)if act!=q['base']else None
        return original(a,i,prev,base)
    try:
        rr._selected=dispatch
        rr._check_decisions(data,seq,case,p,None)
    finally:rr._selected=original
    guard(len(checked)==len(seq)>0,'incomplete plan validation')
    return row

def paired(x,ref,alt,i):
    u=ref['decisions'];v=alt['decisions'];a=ref['data'];b=alt['data']
    r=a['row'];z=b['row']
    guard(u[:i]==v[:i],'decision prefix')
    reached=i<len(u)
    guard(reached==(i<len(v)),'exposure')
    for k,n in [('plans',i),('requests',4*i),('execution',16*i),('steps',16*i)]:
        guard(a[k][:n]==b[k][:n],'branch prefix '+k)
    if reached:
        guard(all(u[i][k]==v[i][k]for k in ['obs','prev','base','state_sha256']),'paired state')
        lab=alt['labels'][i];qualified=lab[3] in rr.pc.TRAINABLE_LABEL_STATUSES
        status='INELIGIBLE' if not qualified else 'NO_CHANGE' if u[i]['action']==lab[2] else 'MEASURED'
    else:lab=None;status='NOT_REACHED'
    measured=status=='MEASURED'
    if not measured:guard(u==v and all(a[k]==b[k]for k in ['plans','requests','execution','steps'])and r['G']==z['G'],'noop divergence')
    else:guard(v[i]['action']==lab[2],'label differs from retained action')
    req=rr._first(a['requests'],b['requests'],('action',))
    exe=rr._first(a['execution'],b['execution'],('committed','certified_index','source','target'))
    tr=rr._first(a['steps'],b['steps'],(2,3,4,5))
    return dict(seed=x['seed'],tile=x['tile'],clock=i,status=status,observed=measured,
        obs=u[i]['obs']if reached else None,base=u[i]['action']if reached else None,
        target=lab[2] if reached else None,raw=lab[1] if reached else None,qualification=lab[3] if reached else None,
        G0=r['G'],G1=z['G'],adv=z['G']-r['G'] if measured else None,
        hit0=r['hit'],hit1=z['hit'],lost=bool(r['hit']and not z['hit']),new_violation=bool(z['physical_violation'] and not r['physical_violation']),
        request_s=None if req is None else req*12,execution_s=None if exe is None else exe*3,trajectory_step=tr)

def boot():
    curriculum.init_worker()
    guard(f.ca.Flight._open_joint_initial and f.model(H)['sha256']==H and c.teacher_model()['sha256']==D['teacher'],'driver')
def identity():
    guard(f.MORPH and f.PAIRED and curriculum.OPEN and t.WORKERS==48 and t.space.CENTER_ONLY,'profile')
    guard(ROOT==B/'result' and not(B/'STOP').exists()and not(ROOT/'STOP').exists(),'root')
    guard(D['engine']==c.PIN and D['cfg']==f.digest(c.CFG) and D['opening_sha']==digest(D['opening'])and D['opening']['actor']==H,'engine or I')
    old=Path(os.environ['PAIRED_OPEN_ROOT']);parent=c.read(old/'complete.json')['files']
    guard(file_sha256(old/'history.json')==D['parent']==parent['history.json'] and c.read(old/'history.json')[2]['candidate']==H,'parent')
    path='models/'+H+'.json'
    guard(file_sha256(old/path)==parent[path],'source model')
    if not (ROOT/path).exists():
        (ROOT/'models').mkdir(exist_ok=True,parents=True)
        shutil.copyfile(old/path,ROOT/path)
    guard(file_sha256(ROOT/path)==parent[path]and f.model(H)['sha256']==H,'student')
    tasks=D['train']+D['eval']
    guard(len(D['train'])==len(D['eval'])==48 and len({x['seed']for x in tasks})==96,'splits')
    for x in tasks:
        guard(x['split']=='fit'and x['direction']=='long_slow'and case_of(x)['scenario']['dv']<0,'domain')
    evidence.audit.validate_paired_config(c.CFG)
    binding=dict(package=file_sha256(B/'bundle.sha256'),design=digest(D),actor=H,teacher=D['teacher'],opening=D['opening_sha'],
                 cfg=D['cfg'],physics=D['engine'],driver=D['driver'],python=sys.version,numpy=np.__version__)
    return dict(binding=binding,id=digest(binding))

def run_one(x,tag,uid,version):
    guard(not (ROOT/'STOP').exists() and not(B/'STOP').exists(),'stop')
    heads=None
    if version:
        heads=c.read(ROOT/'heads.json')
        guard(digest(heads)==version,'stale model')
    key=x['seed']+'/'+tag;dst=ROOT/'records'/(key+'.gz')
    start=time.monotonic();cached=dst.exists()
    stamp=dict(uid=uid,key=key,heads=version,case=case_of(x))
    if cached:
        obj=json.loads(gzip.decompress(dst.read_bytes()))
        guard(obj['stamp']==stamp,'cache identity')
    else:obj=dict(stamp=stamp,**simulate(stamp['case'],tag,heads))
    row=verify(obj,x,tag,heads)
    guard(row['case_id']==x['task']and np.isfinite(row['G'])and
       row['hit']==(row['reason']=='END'and row['t_end']==1200 and abs(row['dD_km'])<=5 and abs(row['dV_mps'])<=25),'outcome')
    if not cached:
        dst.parent.mkdir(parents=True,exist_ok=True)
        c.atom(dst,gzip.compress(canonical(obj),compresslevel=4,mtime=0))
    return dict(key=key,sha=file_sha256(dst),pid=os.getpid(),elapsed=time.monotonic()-start,cache=cached,
                hit=row['hit'],G=row['G'],physical=row['physical_violation'],reason=row['failure_category'])

def main():
    job=os.environ['SLURM_JOB_ID']
    guard(job.isdecimal() and int(os.environ['SLURM_CPUS_PER_TASK'])==48 and len(os.sched_getaffinity(0))>=48,'allocation')
    lock=identity();uid=lock['id'];start=time.monotonic()
    def save(name,out):
        dst=ROOT/name
        if dst.exists():guard(c.read(dst)==out,'cache drift '+name)
        else:t.save(dst,out)
    save('identity.json',lock)
    save('jobs/'+job+'.json',dict(job=job,id=uid,affinity=sorted(os.sched_getaffinity(0))))
    print('START',job,uid,flush=True)
    acc={};labels=[];ps=set()
    def fetch(x,tag):
        k=x['seed']+'/'+tag;path=ROOT/'records'/(k+'.gz')
        guard(file_sha256(path)==acc[k]['sha'],'receipt mismatch')
        return json.loads(gzip.decompress(path.read_bytes()))
    with ProcessPoolExecutor(max_workers=48,mp_context=get_context('spawn'),initializer=boot)as pool:
        def batch(xs,tags,version):
            fut=[pool.submit(run_one,x,tag,uid,version)for x in xs for tag in tags]
            try:
                for q in as_completed(fut):
                    r=q.result();k=r['key']
                    guard(k not in acc,'duplicate')
                    acc[k]=r;ps.add(r['pid'])
                    with (ROOT/'progress.jsonl').open('a')as out:
                        out.write(json.dumps(dict(job=job,n=len(acc),stamp=time.time(),**r))+'\n')
                    if len(acc)%16==0 or len(acc)==1:print('FLIGHT',len(acc),len(ps),round(time.monotonic()-start,2),flush=True)
            except BaseException:
                for q in fut:q.cancel()
                for p in list(pool._processes.values()):
                    if p.is_alive():p.terminate()
                raise
        batch(D['train'],D['train_arms'],None)
        guard(len(acc)==192,'training incomplete')
        for x in D['train']:
            ref=fetch(x,'I')
            for tag,i in QUERY.items():labels.append(paired(x,ref,fetch(x,tag),i))
        save('labels.json',labels)
        heads=pol.fit(D,labels)
        save('heads.json',heads)
        freeze=dict(id=uid,heads=digest(heads),labels=digest(labels),train=digest(D['train']),receipts={k:v['sha']for k,v in acc.items()})
        save('frozen.json',freeze)
        print('FROZEN',freeze['heads'],{k:v['n_teacher']for k,v in heads.items()},flush=True)
        batch(D['eval'],D['eval_arms'],freeze['heads'])
    guard(len(acc)==528 and identity()==lock and digest(c.read(ROOT/'heads.json'))==freeze['heads'],'incomplete')
    save('outcomes.json',acc)
    out=dict(job=job,id=uid,flights=len(acc),workers=len(ps),time_s=time.monotonic()-start,
             hits={tag:sum(int(acc[x['seed']+'/'+tag]['hit'])for x in D['eval']) for tag in D['eval_arms']})
    save('summary.json',out)
    files={p.relative_to(ROOT).as_posix():file_sha256(p) for p in sorted(ROOT.rglob('*'))if p.is_file()and p.name!='complete.json'}
    save('complete.json',dict(job=job,id=uid,files=files))
    print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
