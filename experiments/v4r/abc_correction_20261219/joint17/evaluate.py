"""Frozen online policy, paired checks and promotion. No fitting at evaluation time."""
from .learner import reload_model,features,decide,HP
from .protocol import *
from .rollouts import run_list
from adjacent17.admission import compare
from adjacent17.common import archive,RUN
from collections import Counter
from math import comb
PREV_SUMS="8f1d2e50d8e664f34546743dedceb12c92c4484294ca04cb7643b960cab2d0fe"
def baseline(split):
    file=PREV/'SHA256SUMS.txt'
    check(file_sha256(file)==PREV_SUMS,'prior manifests changed')
    book={line.split('  ',1)[1]:line[:64] for line in file.read_text(encoding="utf-8").splitlines()}
    ids=keys(split)
    if split=='hold':
        refs={}
        for k in ids:
            name=f'hold_v15/{k}.json.gz'
            check(file_sha256(PREV/name)==book[name],'hold reference hash')
            refs[k]=unpack(PREV/name)
    elif split=='dev':
        check(file_sha256(RUN/'morph/development_v15/flights.jsonl')==book['history/dev_v15.jsonl'],'development hash')
        refs=dict(archive(15,True))
    else:raise ValueError('forbidden panel')
    check(set(refs)==set(ids),'parent cohort')
    for k,d in refs.items():
        original.validate(d,CASES[k])
        check(d['row']['controller']['policy_sha256']==PARENT_SHA and
              not d['row']['evidence_stats']['oracle_attempts'],'wrong baseline')
    return refs
def release():
    h,_,rule,qualified=reload_model()
    a=read(ROOT/'hold_report.json');b=read(ROOT/'dev_report.json')
    check(a['frozen']==b['frozen']==h and a['n']==40 and b['n']==120,'incomplete evidence')
    return dict(sha256=h,policy=PARENT_SHA,run=identity(),rule=rule,calibrated=qualified,
            hold=digest(a),dev=digest(b),promotion=bool(qualified and a['admit'] and b['admit']),
            hold_pass=a['admit'],dev_pass=b['admit'],test_access=False)
class JointStudent(ca.Student):
    """Retain v15. Only diagnostic=True explicitly runs an unapproved model."""
    def __init__(self,env,diagnostic=False):
        super().__init__(env,model(15))
        self.sha,self.selector,self.rule,self.qualified=reload_model()
        check(self.morph and env.t==0,'must start a full morph-enabled flight')
        self.enabled=diagnostic
        if not diagnostic:
            v=read(ROOT/'release.json')
            check(v==release(),'inconsistent acceptance decision')
            self.enabled=v['promotion']
        self.proposals=[];self.chosen=None;self.plans=[]
    def action(self,env):
        base=int(super().action(env))
        t=int(env.t)
        if t%48==0:self.plans.append([t,self.u.tolist()])
        if self.enabled and t in TIMES and self.chosen is None:
            e=state(env,self,self.plans)
            scores={a['tag']:self.selector.scores(t,a['tag'],features(e['obs'],a))for a in e['actions']}
            tag=decide(scores,'nets',self.rule)
            self.proposals.append(dict(t=t,state=e,scores=scores,tag=tag))
            if tag:
                self.chosen=next(a for a in e['actions'] if a['tag']==tag)
        if self.chosen and t<self.chosen['end']:return apply(env,self,self.chosen)
        return base

def fly(k,diagnostic=True):
    c.clear();tic=time.perf_counter()
    env=ca.Flight(CASES[k],True);cl0=env.cl_t
    actor=JointStudent(env,diagnostic)
    while not env.done:env.step(actor.action(env))
    d=close(env,actor,actor.plans,k,'candidate' if actor.enabled else 'retained_parent',tic,cl0)
    return dict(k=k,split=CASES[k]['split'],flight=d,enabled=actor.enabled,chosen=actor.chosen,
                events=actor.proposals,run=identity(),frozen=actor.sha,driver=file_sha256(Path(__file__)))
def verify(k,z):
    h,selector,rule,_=reload_model()
    check(z['run']==identity() and z['frozen']==h and z['driver']==file_sha256(Path(__file__))
          and z['enabled'] and z['k']==k and z['split']==CASES[k]['split'],'wrong policy')
    d=z['flight'];verify_roll(d,k)
    pick=z['chosen']
    steps=[t for t in TIMES if t<=d['requests'][-1]['t'] and (not pick or t<=pick['start'])]
    check([evt['t'] for evt in z['events']]==steps,'early choice or missing state')
    chosen=[]
    for rec in z['events']:
        e=rec['state'];t=rec['t']
        s={a['tag']:selector.scores(t,a['tag'],features(e['obs'],a)) for a in e['actions']}
        check(s==rec['scores'] and rec['tag']==decide(s,'nets',rule),'irreproducible prediction')
        if rec['tag']:
            chosen.extend(a for a in e['actions']if a['tag']==rec['tag'])
    check(chosen==([pick]if pick else []),'wrong action')
    for q in d['requests']:
        active=bool(pick and pick['start']<=q['t']<pick['end'])
        check(('intervention'in q)==active,'action duration mismatch')
        if active:
            check(q['action']%6-q['base_action']%6==pick['dw'] and q['intervention']==pick['tag']
                  and q['executed_capped_r']<=pick['r']+1e-12,'intervention bypassed')
def job(k):
    split=CASES[k]['split']
    check(split in ('hold','dev'),'train not evaluated here')
    path=ROOT/split/f'{k}.json.gz'
    if not path.exists():
        z=fly(k);verify(k,z);save(path,z)
    z=unpack(path)
    verify(k,z)
    return k,z['flight']['row']['hit'],z['chosen']['tag']if z['chosen'] else None

def paired(k,a,z):
    verify(k,z)
    b=z['flight'];pick=z['chosen'];p=a['row'];q=b['row']
    if not pick:original.equivalence(a,b)
    else:
        j=int(pick['start']/12)
        check(a['requests'][j]['action']==b['requests'][j]['base_action'] and
              b['requests'][j]['action']==pick['initial_action'],'action diverged')
        for col in ['action','delta_cl','requested_w']:
            check([r[col]for r in a['requests'][:j]]==[r[col]for r in b['requests'][:j]],'pre-action divergence')
        for col in ['target','source','certified_index','channel']:
            check([r[col]for r in a['execution'][:4*j]]==[r[col]for r in b['execution'][:4*j]],'pre-execution divergence')
        check(np.max(np.abs(np.asarray([r[2:8]for r in a['steps'][:4*j]])-np.asarray([r[2:8]for r in b['steps'][:4*j]])))<1e-5,
              'pre-action flight state differs')
    def diff(key):return sum(x[key]!=y[key] for x,y in zip(a['execution'],b['execution']))
    sc=z['events'][-1]['scores'][pick['tag']]['nets'] if pick else {}
    return dict(k=k,tag=pick['tag'] if pick else 'keep',t=pick['start'] if pick else None,
        length=pick['end']-pick['start'] if pick else None,score=sc.get('score'),risk=sc.get('risk'),
        mu=sc.get('mu'),sd=sc.get('sd'),base=p['hit'],new=q['hit'],delta_hit=int(q['hit'])-int(p['hit']),
        G0=p['G'],G1=q['G'],delta_G=q['G']-p['G'],category0=p['failure_category'],category1=q['failure_category'],
        dD0=p['dD_km'],dD1=q['dD_km'],dV0=p['dV_mps'],dV1=q['dV_mps'],margin0=p['min_margin'],margin1=q['min_margin'],
        switches0=p['n_switches'],switches1=q['n_switches'],changed_cert_steps=diff('certified_index'),
        changed_geometry_steps=diff('target'),seconds=q['wall_s'])
def report(split):
    codes=keys(split)
    check(set((ROOT/split).glob('*.json.gz'))=={ROOT/split/f'{k}.json.gz' for k in codes},'incorrect evaluation denominator')
    ref=baseline(split);b0={};b1={};rows=[];files={}
    for k in codes:
        path=ROOT/split/f'{k}.json.gz'
        z=unpack(path);files[str(k)]=file_sha256(path)
        rows.append(paired(k,ref[k],z))
        b0[k]=ref[k]['row'];b1[k]=z['flight']['row']
    write_table(split+'_pairs.csv',rows)
    s=compare(b0,b1,codes)
    d=np.asarray([[r['delta_hit'],r['delta_G']]for r in rows])
    rng=np.random.default_rng(RULE['bootstrap'])
    ci=np.quantile(d[rng.integers(0,len(rows),(20000,len(rows)))].mean(axis=1),[.025,.975],axis=0).T
    n=s['gains']+s['losses'];m=min(s['gains'],s['losses'])
    p=min(1.,sum(comb(n,j)for j in range(m+1))*2.0/(2**n))
    s.update(frozen=reload_model()[0],base=c.summary(list(b0.values())),candidate=c.summary(list(b1.values())),
             interventions=sum(r['tag']!='keep'for r in rows),types=dict(Counter(r['tag']for r in rows)),
             positive=sum(r['delta_G']>1e-8 for r in rows),negative=sum(r['delta_G']<-1e-8 for r in rows),
             recovered=[r['k'] for r in rows if r['delta_hit']>0],lost=[r['k'] for r in rows if r['delta_hit']<0],
             ci95=ci.tolist(),mcnemar_exact=p,files=files)
    save(ROOT/(split+'_report.json'),s)
    print(split,{k:v for k,v in s.items()if k not in ('files','base','candidate')},flush=True)
    return s
def replay():
    r=release()
    check(read(ROOT/'release.json')==r,'invalid decision')
    ids=keys('hold')
    refs=baseline('hold')
    first=next((k for k in ids if unpack(ROOT/'hold'/f'{k}.json.gz')['chosen']),ids[0])
    for diagnostic in (True,False):
        path=ROOT/'replays'/f'{first}_{int(diagnostic)}.json.gz'
        if not path.exists():save(path,fly(first,diagnostic))
        d=unpack(path)
        check(d['enabled']==(diagnostic or r['promotion']) and d['frozen']==r['sha256'],'invalid adapter')
        if d['enabled']:verify(first,d)
        else:verify_roll(d['flight'],first)
        base=unpack(ROOT/'hold'/f'{first}.json.gz')['flight'] if d['enabled'] else refs[first]
        original.equivalence(base,d['flight'])
        check(base['steps']==d['flight']['steps'],'closed-loop reload mismatch')
        print(first,diagnostic,d['enabled'],d['chosen'])
if __name__=='__main__':
    split=sys.argv[1]
    if split=='replay':replay()
    elif split in ('hold','dev'):
        if split=='dev':
            check(read(ROOT/'hold_report.json')['frozen']==reload_model()[0],'hold first')
        reload_model()
        run_list(keys(split),job)
        report(split)
        if split=='dev':save(ROOT/'release.json',release())
    else:raise ValueError(split)
