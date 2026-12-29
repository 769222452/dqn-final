"""Separate, measurable response to high terminal-speed demand on an intact student.

The trigger is computed on the pre-action measurement at 624 s. There is no
information about whether the original or the teacher will succeed. The suite is
evaluated on every eligible reference, including successes and borderline cases.
"""
from bench import *
from response34 import variables, level, LEVELS
from energy35 import band
from response35 import vec
from learn34 import at
import population

SOURCES=('energy35','response34','response35','student34','options34','learn34')
START=13
A_MAX=.62
ARMS=('coast','wait1','light','reserve','speed','steady')

def eligible(p):
    check(p.tick==START,'eligibility clock')
    k,a,t=variables(p.obs)
    return bool(a<=A_MAX)

def clock(k):
    check(k in ARMS,'early program')
    return START

def material():
    b=read(D/'fit35/response.json')
    check(b['version']==sha((D/'response35.py').read_bytes()),'response model')
    check(b['sources']=={k:verified(k)[0] for k in ('pilot','probe35')},'response sources')
    return dict(estimator=b)

def segment_choice(p,mode,beta):
    k,a,t=variables(p.obs)
    if mode in ('coast','wait1','light'):
        return .95,0.
    # A small bias within the original tolerance lets the feedback retain speed
    # in episodes where the minimum achieved deceleration is relatively high.
    ref=.95
    center=1.7 if mode!='speed' else 2.7
    desired=a+4.7*1000.*(k-center)/(t*(t+55.))
    if t<49.:desired=a+.0007*k
    elif t<=145.:desired=.56*a+.44*desired
    # Favor speed feasibility if continued coasting already predicts a shortfall.
    if mode=='speed':
        desired=min(desired,a+(a-.465)*(t-48.)/48.+8./48.)
    elif mode=='steady':desired=.32*a+.68*desired
    feasible={}
    targets=(.95,.81,.67) if mode!='steady' else (.95,.85)
    for r in targets:
        q=band(p,2,r)
        for cmd in (0.,.2,.4,p.lower[5],p.upper[5],p.student[5]):
            z=band(p,5,float(cmd))
            j=level(z)
            if (q,j) in feasible:continue
            pred,_=vec(p.obs,q,LEVELS[j])@beta
            loss=abs(desired-float(pred))+.08*abs(q-ref)+(.01*j)
            feasible[(q,j)]=(loss,q,z)
    _,r,w=min(feasible.values())
    return r,w

def program(key,aux):
    start=clock(key)
    beta=np.asarray(aux['estimator']['beta'])
    def run(hist,p):
        if p.tick<start:return p.student,None
        if p.tick==start:check(eligible(p),'ineligible early control')
        if key=='wait1' and p.tick==start:return p.student,key
        z=list(p.student)
        if p.tick<=16:
            k,a,t=variables(p.obs)
            r=.95
            if key=='light':r=z[1]
            elif key in ('reserve','speed','steady'):
                # The floor is only a prioritization feature, not a hard bound.
                margin=k+(a-.465)*t*t/2000.
                slack=(a-.465)*t
                if key=='steady':r=.82
                elif key=='speed':r=.95 if slack<5. else .82
                elif margin>8. and slack>3.:r=.72
                elif margin>6. and slack> -12.:r=.81
            z[1]=band(p,1,r)
            z[4]=band(p,4,0.)
            if p.tick==16:
                z[2]=band(p,2,.95)
                z[5]=band(p,5,0.)
        else:
            r,w=segment_choice(p,key,beta)
            z[2]=band(p,2,r)
            z[5]=band(p,5,w)
        return z,key
    return run

def coverage(group,write=False):
    check(group in population.LEARN,'training group required')
    rows=population.cases(group)
    uid,rr=verified(group,True)
    exposure=[];selected=[]
    for r in rows:
        key=r['seed']+'_I'
        u=unpack(uid,key,rr[key]['sha'])
        if len(u['decisions'])<=START:
            status='NOT_REACHED';k=a=None
        else:
            p=at(u['decisions'][START])
            k,a,_=variables(p.obs)
            status='ELIGIBLE' if eligible(p) else 'OUTSIDE'
        exposure.append(dict(seed=r['seed'],status=status,tile=r['tile'],index=START,k=k,a=a))
        if status=='ELIGIBLE':selected.append(r)
    if write:table(D/'reports'/('early_'+group)/'coverage.csv',exposure)
    return selected

def run(group,n=5):
    import sweep35
    rows=coverage(group,True)
    check(rows,'no eligible tasks')
    print('early exposure',len(rows),'of',len(population.cases(group)))
    sweep35.run('early_'+group,group,rows,'improve36',{r['seed']:list(ARMS) for r in rows},material(),n)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('group',choices=population.LEARN)
    parser.add_argument('--workers',type=int,default=5)
    a=parser.parse_args()
    run(a.group,a.workers)
