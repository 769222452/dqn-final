"""Gate calibration and event-driven development probes. No final panel access.

Only new training labels define the coast envelope and safety exclusions. Historical
cases stress the controls, never enter fitting. Reuse outside the change mask is
limited to identical actions throughout a certified trajectory of the frozen parent.
"""
from results76 import *
from design76 import register,plan
import pulse76,cohort77,population,moments79 as mo,deploy78,deploy79,terminal77,replay77
from collections import defaultdict
AREA=ROOT/'moment'
OLD=('confirm','archive','focus_confirm')
BASE={'version':78,'config':deploy78.config()}
def late_loss(tr):
    if tr['time']!=1200. or tr['violation'] or tr['final_signal']!='END':return None
    a=tr['obs']
    check(len(a)==25,'incomplete plan history')
    # The phase-3 start at 800 s straddles a 48-s decision. Measure eight
    # complete intervals beginning at 816 s to avoid segment-2 mixing.
    if not all(terminal77.tier(h[1][5])==0 and h[1][2]>=.85 for h in a[17:]):return None
    o=a[17][0]
    check(abs(o[3]*1200.-816.)<1.e-7,'wrong clock')
    return (2400.+800.*o[1]-1000.*o[12]-tr['v'])/384.

def calibrate(data):
    slopes=[v for r in data.values()if (v:=late_loss(r['J']))is not None]
    check(len(slopes)>=50 and all(math.isfinite(v)for v in slopes),'weak coast support')
    lo,mid,hi=np.quantile(slopes,[.10,.50,.75]).tolist()
    blocked=sorted({a for r in data.values()for a in r if a!='J' and
                    any(compare(r['J'],r[a])[k] for k in ('new_violation','new_reject','new_early'))})
    model=mo.setup(lo,hi,blocked=blocked)
    return dict(config=model,median=mid,n=len(slopes))

def past(g):
    check(g in OLD,'disallowed split')
    uid,records=verified('eval_confirm_'+g)
    for x in population.cases(g):
        k=x['seed']+'_J';r=records[k]
        u=unpack(uid,k,r['sha'])
        check(row(u)['hit']==r['hit'] and u.get('restart_s',0)==0,'historical receipt')
        yield normalized(x),r,deploy78.data(u)
def learn_iter(spec,data):
    for x in spec['tasks']:
        r=data[x['seed']]['J']
        yield x,r,r['obs']
def activation(obs,c):
    h=[]
    for i,(o,a,b) in enumerate(obs[:8]):
        check(i==0 or (o[24:]==obs[i-1][1] and a==b),'prefix action mismatch')
        p=replay77.make_point(i,o,b,a if not i else b)
        arm=mo.propose(h,p,c)
        if arm is not None:
            z=mo.indicator(p,h[i-2][0])
            return arm,dict(**z._asdict(),tier=terminal77.tier(p.student[3]),q= pulse76.qrat(p))
        h.append((p,tuple(a),None))
    return None,dict.fromkeys((*mo.Indicator._fields,'tier','q'),None)

def full_replay(x,r,obs,base,ref,c,group):
    s=x['seed']
    f=deploy78.replay(obs,base,ref)
    a,z=activation(obs,c)
    return dict(group=group,seed=s,tile=x['tile'],J_hit=r['hit'],J_G=r['G'],J_d=r['d'],J_v=r['v'],
        J_time=r['time'],J_violation=r['violation'],J_sha=r['sha'],late_step=f['step'],
        first=a,**z)

def build():
    import timed39
    spec,learn,data=load76('learn',True)
    check(spec['tasks']==cohort77.split('learn'),'forbid non-training data')
    c=calibrate(data)
    m=pulse76.verify_parent(read(D/'freeze/confirm.json'))
    j=timed39.actor(m)
    g=deploy78.actor(j,m,BASE['config'])
    aux={**c,'model_source':learn['records'],'engine':sha((D/'moments79.py').read_bytes()),
        'role':'Training calibration only. The 10th and 75th percentiles were chosen during exploration.'}
    save(AREA/'frozen.json',aux)
    print('calibrated',c,flush=True)
    cases=[];mask=[]
    scout=read(ROOT/'scout.json')['tasks']
    extra={x['seed'] for x in scout}
    for group in ('learn',*OLD):
        gen=learn_iter(spec,data) if group=='learn' else past(group)
        subset=[]
        for x,r,obs in gen:
            rec=full_replay(x,r,obs,g,j,c['config'],group)
            subset.append(rec)
            rec['sent']=int(rec['first'] is not None or rec['late_step'] is not None or x['seed']in extra)
            if rec['sent']:cases.append(x)
        mask.extend(subset)
        print(group,len(subset),sum(u['sent']for u in subset),Counter(u['first']for u in subset),flush=True)
    for x in scout:
        if x['seed'] not in {z['seed'] for z in cases}:
            cases.append(x)
    check(len(mask)==3203 and len({r['seed']for r in mask})==3203,'mask')
    table(AREA/'mask.csv',mask)
    recipes={'G':BASE,'A':dict(version=79,config=deploy79.config(c['config']))}
    register(plan('probe',cases,['J','G','A'],'Targeted reflight after exact action replay. Historical diagnostics and training only.',
        recipes=recipes,trace=['A'],model=digest(aux),mask=sha((AREA/'mask.csv').read_bytes())))
if __name__=='__main__':build()
