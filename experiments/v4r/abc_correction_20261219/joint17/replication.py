"""One new diagnostic panel for the direct policy. No changing original splits, labels or approval."""
from .protocol import *
from .control_evaluation import DirectStudent, sealed as direct
from .learner import features,decide,reload_model
from .rollouts import run_list
from .verify_trials import verify_prefix,verify_outcome
from .audit_pairs import Field, Scenario, DYNAMICS, primitive, nearest
from .evaluate import compare
from dataclasses import asdict
from collections import Counter
from math import comb
STREAM=(2026122201,3,0)
SEEDS=tuple(range(45315000,45315120))
@lru_cache(None)
def panel():
    rng=np.random.Generator(np.random.PCG64(STREAM))
    result={}
    for k in SEEDS:
        label=f'center17_replication_{k}_0'
        result[k]=dict(case_id=label,target_id=label,scenario_id=f'L2_{k}',scenario=asdict(c.scenario('L2',k,c.CFG)),
                  slot=0,split='replication',stream=c.SEED,
                  target=dict(name=label,range_km=float(rng.uniform(2225,2275)),speed_mps=float(rng.uniform(1400,1500))))
    def coords(case):
        t=case['target'];return (t['range_km'],t['speed_mps'])
    check(set(result).isdisjoint(CASES) and len({coords(v)for v in list(result.values())+list(CASES.values())})==400,
          'overlap with center17 fit or evaluation')
    return result
def design():
    return dict(policy=PARENT_SHA,frozen=reload_model()[0],direct=direct(),script=file_sha256(Path(__file__)),
                cohort={str(k):v for k,v in panel().items()},draw=STREAM,run=identity(),sampling='independent continuous uniform, 4th PCG64 stream',
                audit={p:file_sha256(HERE/p) for p in ('verify_trials.py','audit_pairs.py')},
                reason='post-development confirmation of the single frozen direct advantage controller vs v15',
                scope='same domain, new targets and L2 fields, full pairs; no model selection; not formal test',
                n=len(SEEDS),primary='paired difference of success rates',secondary='paired change in mean G and failures',
                estimation='20000 paired scene draws and exact two-sided McNemar',rng=RULE['bootstrap'],
                refit=False,promote=False,final_test=False)
@lru_cache(None)
def binding():
    book=read(ROOT/'replication_design.json')
    # JSON keys are strings in the serialized manifest.
    check(digest(book)==digest(design()),'invalid replication identity')
    return digest(book)
def flight(k,use):
    case=panel()[k]
    c.clear();tic=time.perf_counter()
    env=ca.Flight(case,True);cl0=env.cl_t
    a=DirectStudent(env) if use else ca.Student(env,model(15))
    plans=[]
    while not env.done:
        action=a.action(env) if use else original.step(a,env,plans)
        env.step(action)
    if use:plans=a.plans
    f=original.finish(env,a,plans,case,'candidate' if use else 'reference',tic)
    f.update(cl0=cl0,policy=PARENT_SHA)
    return dict(k=k,binding=binding(),flight=f,control=use,events=a.proposals if use else [],chosen=a.chosen if use else None)
def verify(k,z,use):
    check(k in SEEDS and z['binding']==binding() and z['control'] is use and z['k']==k,'sample or policy')
    d=z['flight'];original.validate(d,panel()[k]);verify_outcome(d)
    check(d['policy']==PARENT_SHA and d['row']['method']==('candidate' if use else 'reference'),'role')
    pick=z['chosen'];r=d['requests']
    ticks=[t for t in TIMES if use and t<=r[-1]['t'] and (pick is None or t<=pick['start'])]
    check([p['t'] for p in z['events']]==ticks,'missing checkpoints')
    selector=reload_model()[1];first=[]
    for p in z['events']:
        t=p['t'];e=p['state']
        sc={a['tag']:selector.scores(t,a['tag'],features(e['obs'],a))for a in e['actions']}
        tag=decide(sc,'control',direct()['rule'])
        check(sc==p['scores'] and p['tag']==tag,'frozen decisions')
        if tag:first.extend(a for a in e['actions']if a['tag']==tag)
    check(first==([pick]if pick else []),'incorrect intervention count')
    field=Field(Scenario(**panel()[k]['scenario']),c.CFG)
    for j,q in enumerate(r):
        t=12*j
        if j==0:
            x=list(c.core(False)['x0']);cl=d['cl0']
            x[0]+=panel()[k]['scenario']['dh'];x[1]+=panel()[k]['scenario']['dv']
        else:
            rec=d['steps'][j*4-1];x=rec[2:6];cl=rec[6]
        rho=field(x[3])
        pressure=.5*DYNAMICS.atm.density(x[0])*rho*x[1]**2
        u=d['plans'][j//4][1];ph=phase(t)
        check(u==q['retained'],'plan memory')
        active=bool(pick and pick['start']<=t<pick['end'])
        check(active==('intervention' in q),'intervention duration')
        cap=min(pick['r'] if active else u[ph],(1-ca.Q)*rho)
        w=nearest(u[ph+3],W)+(pick['dw'] if active else 0)
        cont,req=primitive(x,cl,pressure,cap,w)
        check(0<=w<len(W) and req==q['action'] and q['requested_w']==W[w] and
              abs(cont-q.get('executed_cont_cl',q['continuous_cl']))<1e-11,'action mismatch')
        target=float(np.clip(cl+CL[req//6],*c.CFG['actions']['cl_clip']))
        for ex in d['execution'][4*j:4*j+4]:
            check(abs(ex['cl_target']-target)<1e-10 and ex['requested_w']==W[w],'certified chain mismatch')
    return d
def check_pair(k,record):
    a=verify(k,record['baseline'],False);b=verify(k,record['direct'],True)
    pick=record['direct']['chosen']
    verify_prefix(a,b,pick)
    if not pick:original.equivalence(a,b)
    check(a['case']==b['case']==panel()[k],'different worlds')
    return a['row'],b['row'],pick
def path(k):return ROOT/'replication'/f'{k}.json.gz'
def job(k):
    binding()
    if not path(k).exists():
        d=dict(baseline=flight(k,False),direct=flight(k,True))
        check_pair(k,d);save(path(k),d)
    a,b,p=check_pair(k,unpack(path(k)))
    return k,a['hit'],b['hit'],p['tag'] if p else 'keep'
def report():
    check(set((ROOT/'replication').glob('*.json.gz'))=={path(k)for k in SEEDS},'replication denominator')
    base={};new={};rows=[];hashes={}
    for k in SEEDS:
        p,q,a=check_pair(k,unpack(path(k)))
        hashes[str(k)]=file_sha256(path(k));base[k]=p;new[k]=q
        rows.append(dict(k=k,base=p['hit'],new=q['hit'],delta_hit=int(q['hit'])-int(p['hit']),
                         G0=p['G'],G1=q['G'],delta_G=q['G']-p['G'],category0=p['failure_category'],category1=q['failure_category'],
                         target_km=p['target_range_km'],target_mps=p['target_speed_mps'],
                         dD0=p['dD_km'],dD1=q['dD_km'],dV0=p['dV_mps'],dV1=q['dV_mps'],
                         margin0=p['min_margin'],margin1=q['min_margin'],switches0=p['n_switches'],switches1=q['n_switches'],
                         tag=a['tag'] if a else 'keep',t=a['start'] if a else None,seconds0=p['wall_s'],seconds1=q['wall_s']))
    s=compare(base,new,SEEDS)
    deltas=np.array([[r['delta_hit'],r['delta_G']]for r in rows])
    idx=np.random.default_rng(RULE['bootstrap']).integers(0,len(SEEDS),(20000,len(SEEDS)))
    ci=np.quantile(deltas[idx].mean(axis=1),[.025,.975],axis=0).T.tolist()
    n=s['gains']+s['losses']
    s.update(binding=binding(),base=c.summary(list(base.values())),candidate=c.summary(list(new.values())),
        interventions=sum(r['tag']!='keep'for r in rows),files=hashes,ci95=ci,
        recovered=[r['k']for r in rows if r['delta_hit']>0],lost=[r['k']for r in rows if r['delta_hit']<0],
        mcnemar_exact=min(1.,sum(comb(n,j) for j in range(min(s['gains'],s['losses'])+1))*2./(2**n)),
        types=dict(Counter(z['tag'] for z in rows)),diagnostic_only=True,final_test=False)
    write_table('replication_pairs.csv',rows);save(ROOT/'replication_report.json',s)
    print({k:v for k,v in s.items()if k not in ('files','base','candidate')},flush=True)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='seal':
        save(ROOT/'replication_design.json',design());print(binding())
    elif mode in ('run','verify'):
        if mode=='run':run_list(list(SEEDS),job)
        report()
    else:raise ValueError(mode)
