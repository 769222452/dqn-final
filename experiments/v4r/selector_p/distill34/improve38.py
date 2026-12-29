"""Investigate how a bounded, continuous previous plan restricts later six-tier requests.

All actions are sent to the original execution chain. Holding a non-central
continuous request never changes the six discrete levels or the 8 s transition.
"""
from bench import *
import energy35, population
from response34 import variables,LEVELS
from response35 import vec
from learn34 import at

SOURCES=('energy35','learn34','options34','response34','response35','student34')
START=15
ARMS=('centered','prepared','rising','ample','nominal','urgent')
def clock(name):
    check(name in ARMS,'program')
    return START

def eligible(p):
    check(p.tick==START,'eligibility time')
    k,a,_=variables(p.obs)
    return bool(k< -5. and a>.80)

def tier(value):
    # Match target_rl.joint_plan.nearest_index, including its 1e-12 lower-level tie rule.
    errors=[abs(w-float(value))for w in LEVELS]
    lim=min(errors)+1.e-12
    return next(j for j,z in enumerate(errors)if z<=lim)

def interior(p,value,prepare):
    l=tier(value)
    # A fixed interior margin 0.02 away from the next decision threshold.
    w=energy35.band(p,5,LEVELS[l]+(.08 if prepare and l<5 else 0.))
    return w if tier(w)==l else value

def material():
    b=read(D/'fit35/response.json')
    check(b['version']==sha((D/'response35.py').read_bytes()) and
          b['sources']=={k:verified(k)[0] for k in ('pilot','probe35')},'response source')
    return b

def command_early(p,prepare):
    y=list(p.student)
    y[1]=energy35.band(p,1,.95)
    y[2]=energy35.band(p,2,.95)
    y[4]=energy35.band(p,4,0.)
    y[5]=interior(p,p.lower[5],prepare)
    return y

def pressure(p,j,mode,a):
    # Close to the end, the energy associated with altitude also matters.
    nominal=.95
    if p.tick>=22 and j>=3 and a>1.32:
        nominal=.43 if mode!='rising' else .95
    if p.tick==24 and a<1.35:nominal=.95
    return energy35.band(p,2,nominal)

def options(p):
    choices={}
    for w in (p.lower[5],p.upper[5],*LEVELS):
        v=energy35.band(p,5,w)
        j=tier(v)
        choices[j]=interior(p,v,True)
    return sorted(choices.items())

def reserve(p,beta,mode):
    k,a,t=variables(p.obs)
    # A provisional braking estimate with explicit future slew constraints.
    # This estimate only changes proposal ordering. Labels come from full flight.
    n=25-p.tick
    check(round(t/48.)==n and n>0,'time')
    margin={'urgent':-.08,'nominal':0.,'ample':.08}[mode]
    speed_bias=float(15.*np.tanh(max(0.,-k)/4.)) if n>1 else 0.
    demand=a-speed_bias/t
    target=demand+5.3*1000.*(k+speed_bias*t/2000.)/(t*(t+28.)) if n>1 else a
    y=[]
    for j,w in options(p):
        r=pressure(p,j,mode,a)
        now=float(vec(p.obs,r,LEVELS[j])@beta[:,0])
        # Reachable braking tiers after repeated legal increments to the *stored* command.
        high=0.;low=0.
        for s in range(1,n):
            upper=tier(min(1.,w+.30*s))
            lower=tier(max(0.,w-.30*s))
            high+=(.54,.80,1.08,1.32,1.46,1.75)[upper]+margin
            low+=(.46,.72,.96,1.20,1.35,1.58)[lower]
        gap=max(0.,n*demand-now-high)
        over=max(0.,now+low-n*demand)
        penalty=abs(now-target)+3.2*gap+1.9*over+.013*abs(j-tier(p.student[5]))
        y.append((penalty,r,w))
    _,r,w=min(y,key=lambda x:x[0])
    return r,w

def program(key,aux):
    start=clock(key)
    beta=np.array(aux['beta'])
    def act(hist,p):
        if p.tick<start:return p.student,None
        if p.tick==start:check(eligible(p),'inadmissible control')
        if p.tick<17:return command_early(p,key!='centered'),key
        z=list(p.student)
        if key in ('centered','prepared','rising'):
            v=energy35.command(hist,p,'earlier',beta)[5]
            z[5]=interior(p,v,key!='centered')
            _,a,_=variables(p.obs)
            z[2]=pressure(p,tier(z[5]),key,a)
        else:z[2],z[5]=reserve(p,beta,key)
        return z,key
    return act

def coverage(group,write=False):
    check(group in population.LEARN,'only learning records')
    tasks=population.cases(group)
    uid,rr=verified(group,True)
    keep=[];allrows=[]
    for x in tasks:
        key=x['seed']+'_I'
        seq=unpack(uid,key,rr[key]['sha'])['decisions']
        if len(seq)<=START:
            status='NOT_REACHED';a=k=None
        else:
            p=at(seq[START])
            k,a,_=variables(p.obs)
            status='ELIGIBLE' if eligible(p) else 'OUTSIDE'
        if status=='ELIGIBLE':keep.append(x)
        allrows.append(dict(seed=x['seed'],tile=x['tile'],status=status,tick=START,a=a,k=k))
    if write:table(D/'reports'/('memory_'+group)/'coverage.csv',allrows)
    return keep

def run(group,n=5):
    import sweep35
    tasks=coverage(group,True)
    check(tasks,'empty exposure')
    print('long-range exposure',len(tasks),'of',len(population.cases(group)))
    sweep35.run('memory_'+group,group,tasks,'improve38',{r['seed']:list(ARMS) for r in tasks},material(),n)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('group',choices=population.LEARN)
    parser.add_argument('--workers',type=int,default=5)
    p=parser.parse_args()
    run(p.group,p.workers)
