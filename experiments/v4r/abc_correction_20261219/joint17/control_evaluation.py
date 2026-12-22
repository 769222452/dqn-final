"""Frozen direct advantage comparator. Runs as a diagnostic and cannot replace v15."""
from .evaluate import baseline, compare, Counter, comb
from .learner import reload_model,features,decide
from .protocol import *
from .rollouts import run_list

def design():
    h=reload_model()[0]
    rule=read(ROOT/'calibration.json')['control']['selected']['rule']
    check(rule==[.02,0.0],'training rule mismatch')
    return dict(frozen=h,parent=PARENT_SHA,rule=rule,run=identity(),
            code=file_sha256(Path(__file__)),paired_reference_code=file_sha256(HERE/'evaluate.py'),
            cohort={p:keys(p) for p in ['hold','dev']},selection='training OOF only',
            diagnostic_only=True,test_access=False)

@lru_cache(None)
def sealed():
    d=design()
    check(digest(d)==digest(read(ROOT/'control_design.json')),'wrong comparator')
    return d

class DirectStudent(ca.Student):
    def __init__(self,env):
        super().__init__(env,model(15))
        self.sha,self.selector,_,_=reload_model()
        self.rule=sealed()['rule']
        check(self.morph and env.t==0,'must start a full morph-enabled flight')
        self.enabled=True
        self.proposals=[];self.chosen=None;self.plans=[]
    def action(self,env):
        base=int(super().action(env))
        t=int(env.t)
        if t%48==0:self.plans.append([t,self.u.tolist()])
        if self.enabled and t in TIMES and self.chosen is None:
            e=state(env,self,self.plans)
            scores={a['tag']:self.selector.scores(t,a['tag'],features(e['obs'],a))for a in e['actions']}
            tag=decide(scores,'control',self.rule)
            self.proposals.append(dict(t=t,state=e,scores=scores,tag=tag))
            if tag:
                self.chosen=next(a for a in e['actions'] if a['tag']==tag)
        if self.chosen and t<self.chosen['end']:return apply(env,self,self.chosen)
        return base

def fly(k):
    c.clear();tic=time.perf_counter()
    env=ca.Flight(CASES[k],True);cl0=env.cl_t
    actor=DirectStudent(env)
    while not env.done:env.step(actor.action(env))
    d=close(env,actor,actor.plans,k,'candidate' if actor.enabled else 'retained_parent',tic,cl0)
    return dict(k=k,split=CASES[k]['split'],flight=d,enabled=actor.enabled,chosen=actor.chosen,
                events=actor.proposals,run=identity(),frozen=actor.sha,driver=file_sha256(Path(__file__)))
def verify(k,z):
    h,selector,_,_=reload_model()
    rule=sealed()["rule"]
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
        check(s==rec['scores'] and rec['tag']==decide(s,'control',rule),'irreproducible prediction')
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
    path=ROOT/('control_'+split)/f'{k}.json.gz'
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
    sc=z['events'][-1]['scores'][pick['tag']]['control'] if pick else {}
    return dict(k=k,tag=pick['tag'] if pick else 'keep',t=pick['start'] if pick else None,
        length=pick['end']-pick['start'] if pick else None,score=sc.get('score'),risk=None,
        mu=sc.get('mu'),sd=sc.get('sd'),base=p['hit'],new=q['hit'],delta_hit=int(q['hit'])-int(p['hit']),
        G0=p['G'],G1=q['G'],delta_G=q['G']-p['G'],category0=p['failure_category'],category1=q['failure_category'],
        dD0=p['dD_km'],dD1=q['dD_km'],dV0=p['dV_mps'],dV1=q['dV_mps'],margin0=p['min_margin'],margin1=q['min_margin'],
        switches0=p['n_switches'],switches1=q['n_switches'],changed_cert_steps=diff('certified_index'),
        changed_geometry_steps=diff('target'),seconds=q['wall_s'])
def report(split):
    codes=keys(split)
    check(set((ROOT/('control_'+split)).glob('*.json.gz'))=={ROOT/('control_'+split)/f'{k}.json.gz' for k in codes},'incorrect evaluation denominator')
    ref=baseline(split);b0={};b1={};rows=[];files={}
    for k in codes:
        path=ROOT/('control_'+split)/f'{k}.json.gz'
        z=unpack(path);files[str(k)]=file_sha256(path)
        rows.append(paired(k,ref[k],z))
        b0[k]=ref[k]['row'];b1[k]=z['flight']['row']
    write_table('control_'+split+'_pairs.csv',rows)
    s=compare(b0,b1,codes)
    d=np.asarray([[r['delta_hit'],r['delta_G']]for r in rows])
    rng=np.random.default_rng(RULE['bootstrap'])
    ci=np.quantile(d[rng.integers(0,len(rows),(20000,len(rows)))].mean(axis=1),[.025,.975],axis=0).T
    n=s['gains']+s['losses'];m=min(s['gains'],s['losses'])
    p=min(1.,sum(comb(n,j)for j in range(m+1))*2.0/(2**n))
    s.update(diagnostic_only=True,design=digest(sealed()),frozen=reload_model()[0],base=c.summary(list(b0.values())),candidate=c.summary(list(b1.values())),
             interventions=sum(r['tag']!='keep'for r in rows),types=dict(Counter(r['tag']for r in rows)),
             positive=sum(r['delta_G']>1e-8 for r in rows),negative=sum(r['delta_G']<-1e-8 for r in rows),
             recovered=[r['k'] for r in rows if r['delta_hit']>0],lost=[r['k'] for r in rows if r['delta_hit']<0],
             ci95=ci.tolist(),mcnemar_exact=p,files=files)
    save(ROOT/('control_'+split+'_report.json'),s)
    print(split,{k:v for k,v in s.items()if k not in ('files','base','candidate')},flush=True)
    return s

if __name__=='__main__':
    if sys.argv[1:]==['seal']:
        save(ROOT/'control_design.json',design())
        print('sealed',digest(sealed()))
    elif len(sys.argv)==1:
        sealed()
        for cohort in ('hold','dev'):
            run_list(keys(cohort),job)
            report(cohort)
    else:raise ValueError(sys.argv)
