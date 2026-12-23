"""Predeclare probes, online rules and evaluation cohorts."""
from gates17.confirm import CO
from gates17.policy import *
from gates17 import policy as g
from target_rl.joint_plan import nearest_index
from itertools import product
ROOT=Path(os.environ['TEST17_ROOT'])
SRC=Path(__file__).resolve().parent
CORE=[45596057,45596098,45596189,45312029]
PAIRS=[45596056,45596099,45596188]
EXPOSED=[45596036,45596040,45596072,45596233,45312006,45312012,45312058,45314003,45314019,45427017,45427037]
N=96
def panel():
    g0=np.random.default_rng(2026122343)
    out={}
    for j in range(120):
        s,v=float(g0.uniform(2225,2275)),float(g0.uniform(1400,1500))
        for i in range(2):
            k=45738000+2*j+i
            name=f'center17_test17_{k}_0'
            out[k]=dict(case_id=name,target_id=name,scenario_id=f'L2_{k}',scenario=c.asdict(c.scenario('L2',k,c.CFG)),
                slot=0,split='replication',stream=17,target=dict(name=name,range_km=s,speed_mps=v))
    prior={**CO,**CASES,**old.CASES}
    xy=lambda a:{(v['target']['range_km'],v['target']['speed_mps']) for v in a.values()}
    check(len(out)==240 and len(xy(out))==120 and not(xy(prior)&xy(out)or set(prior)&set(out)),'overlap')
    return out
NEW=panel()
C={**CASES,**CO,**NEW}
FOCUS=CORE+PAIRS+EXPOSED
def option(kind='static',start=48,until=768,q=None,lam=.25,brake=None,w=0.,lift=0.):
    return dict(kind=kind,start=start,until=until,q=q,lam=lam,brake=brake,w=w,lift=lift)
# Probes are forced on selected diagnostic cases only. Only online-triggered rules
# can enter the transfer check, which uses matched successful controls.
def grid():
    out={'zero':option()}
    def add(o):
        if o not in out.values():out[f'p{len(out):03}']=o
    for a in [-.02,-.015,-.01,-.005,-.0025,.0025,.005,.01,.015,.02]:
        add(option(lift=a))
    for i in [0,48,192]:
        for u in [.05,.15,.30,.35,.40,.45,.5]:
            add(option(start=i,until=1200,lam=u))
    for i,end in [(0,144),(48,192),(144,432),(48,768),(384,768),(768,1200)]:
        for r in [.55,.65,.75,.82,.95]:
            add(option(start=i,until=end,q=r))
    for t,w in product([768,816,912,960,1008,1056,1104,1152],[.2,.4,.6,.8]):
        add(option(brake=t,w=w))
    for (i,r,u),t in product([(48,.75,.25),(48,.82,.4),(48,None,.4),(48,.95,.4),(144,.7,.25),(192,None,.35)], [912,1008,1104,1152]):
        for w in [.4,.6]:
            add(option(start=i,until=768,q=r,lam=u,brake=t,w=w))
    for a,w in product([.005,.01,-.005,-.01],[.4,.6]):
        add(option(lift=a,brake=1104,w=w))
    return out
PROBES=grid()
ARMS={m:option(kind=m) for m in ('w2','keep','gate')}
SPEC=dict(seed=17,replicate_seed=2026122343,core=CORE,controls=PAIRS+EXPOSED,old_cases=list(CO),new_cases=list(NEW),
      fixed_policy=PARENT,probes=PROBES,arms=ARMS,primary='new 240 paired vs zero; all prior cases and probes are development only',
      search='top six unique eligible zero-tier schedules on four cases; screen with 14 matched or exposed controls; do not admit any with a new loss or physical failure',
      eligibility='48 s initial V<2360, target range >=2250 km, online lift estimate <=.91; first action no earlier than 48 s; no online seed or truth labels',
      gate='0.2 sorting only after 192 s. use calibrated risk, .8 enter, two consecutive <=.45 to release after at least 144 s, missing stays put',
      keep='when 0.2 is repeated, retain feasible current geometry within .05 normalized score gap. on entry keep original .02',
      test_access=False,net_training=False)
def eligible(o0,x):
    return bool(2400+800*o0[1]<2360 and x[11]>=2.25 and 1+.05*x[8]<=.91)
def control(o,t,x,raw,prev,p,memory):
    kind=o['kind'];t=int(t)
    if t==0:memory['init']=list(x)
    if t==48:memory['weak']=eligible(memory['init'],x)
    if kind=='gate'and t>=192 and x[17]==0 and x[18]==1:
        dd,dv=forecast(model()['risk']['a04'][str(t)],t,x,raw)
        risk=max(abs(dd)/5,abs(dv)/25)
        if not memory['enabled'] and risk>=.8:memory.update(enabled=True,since=t,safe=0)
        elif memory['enabled']:
            memory['safe']=memory['safe']+1 if risk<=.45 else 0
            if memory['safe']>=2 and t-memory['since']>=144:memory.update(enabled=False,safe=0)
        memory['checks'].append([t,dd,dv,memory['enabled']])
    action=raw.copy()
    apply=kind=='static' or (kind=='energy' and memory['weak'])
    if apply:
        if o['q']is not None and o['start']<=t<o['until']:
            # Only phases in use before the next plan update, including a boundary crossing.
            for j in set(sum(int(s>=v)for v in p['phases'])for s in range(t,t+48,12)):
                action[j]=o['q']
        if o['brake']is not None and t>=o['brake']:action[5]=o['w']
        if t:
            delta=np.asarray(p['delta'])
            action=np.clip(action,prev-delta,prev+delta)
        action=np.clip(action,*p['bounds'])
    return action
def memory(o):return dict(init=[],weak=False,enabled=o['kind']in ('w2','keep'),safe=0,since=-1,checks=[])
def weight(o,t,mem,level):
    if level==0.:
        if (o['kind']=='static' or o['kind']=='energy' and mem['weak']) and o['start']<=t<o['until']:return o['lam']
        return .25
    return .25 if level==.2 and mem['enabled'] else 0.
def adjust(db,normal,w,keep,mach,cl,current):
    if not w:return normal(mach,cl,current=current)
    if not db.level:return old.generate(db,1262,mach,cl,current,w,normal)
    if not keep:return g.generate(db,1262,mach,cl,current,w,normal)
    check(db.level==.2 and db.LEVEL_KEEP==.02,'unintended tolerance')
    class Query:
        LEVEL_KEEP=.05
        def __getattr__(self,name):return getattr(db,name)
    return g.generate(Query(),1262,mach,cl,current,w,normal)
