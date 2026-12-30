"""Pressure ramp and learned coasting forecasts for low slowing demand."""
from bench import *
from response34 import variables,level
from energy35 import band
from learn34 import at
import coast37, population
from response35 import vec

SOURCES=('coast37','improve36','energy35','response34','response35','student34','options34','learn34')
START=12
LIMIT=.56
ARMS=('ramp','prior_w','prior_r','gentle','catch','bound')

def eligible(p):
    check(p.tick==START,'trigger before looking at outcomes')
    return bool(variables(p.obs)[1]<=LIMIT)
def clock(k):
    check(k in ARMS,'candidate identity')
    return START

def material():
    s=read(D/'fit37/coast.json')
    b=read(D/'fit35/response.json')
    check(s['study']==verified('early_historical')[0] and s['code']==sha((D/'coast37.py').read_bytes()),'forecast')
    check(b['sources']=={k:verified(k)[0]for k in ('pilot','probe35')},'responses')
    return dict(coast=s,one=b)

def first_moment(p,co,resp,mode):
    o=p.obs
    _,_,t=variables(o)
    d,v,_,_=coast37.demands(o,co)
    # Range and speed temporarily point at different parts of the same allowed
    # tolerance box. Neither the reward nor the terminal test is changed.
    aim_d,aim_v=(3.,-19.) if mode=='catch' else (1.5,-13.)
    if t<=49.:
        extra=max(0.,v+min(4.,max(-4.,.25*d)))
    else:
        drag_budget=max(0.,v-aim_v)
        desired=max(0.,1000.*(d-aim_d)/(t-24.))
        extra=min(desired,drag_budget)
        if t<=192.:extra=max(extra,(v-5.)*48./t)
    j=1 if p.tick<=16 else 2
    if p.tick<17:
        # This interval was not in the one-step fit. Never evaluate the late regressor before its support.
        r=.95;w=0.
        if extra>18.:r=.71;w=.4
        elif extra>9.:r=.78;w=.2
        elif extra>5.:r=.64
        elif extra>2.5:r=.74
        return r,w
    r0=band(p,j,.95)
    w0=band(p,j+3,0.)
    q0=level(w0)/5.
    base=float(vec(o,r0,q0)@resp[:,0])
    if extra<=1.:return r0,w0
    desired=base+extra/48.
    z=[]
    for v0 in (.95,.875,.78,.65,.5):
        r=band(p,j,v0)
        for m in (0.,.2,.4,.6):
            w=band(p,j+3,m)
            lev=level(w)
            pred=float(vec(o,r,lev/5.)@resp[:,0])
            z.append((abs(desired-pred)+.009*lev+.036*(.95-r),r,w))
    _,r,w=min(z,key=lambda x:x[0])
    return r,w

def program(key,aux):
    first=clock(key)
    co=np.asarray(aux['coast']['coef'])
    b=np.asarray(aux['one']['beta'])
    def act(hist,p):
        if p.tick<first:return p.student,None
        if p.tick==first:check(eligible(p),'not eligible')
        ans=list(p.student)
        j=1 if p.tick<=16 else 2
        r=.95;w=0.
        if key in ('bound','catch'):r,w=first_moment(p,co,b,key)
        elif p.tick==first:
            if key=='prior_w':w=p.student[4]
            if key=='prior_r':r=p.student[1]
            if key=='gentle':r=p.student[1]-.08
        ans[j]=band(p,j,r)
        ans[j+3]=band(p,j+3,w)
        if p.tick==16:
            ans[2]=band(p,2,.95)
            ans[5]=band(p,5,0.)
        return ans,key
    return act

def coverage(group,write=False):
    check(group in population.LEARN,'fit only')
    tasks=population.cases(group)
    uid,rr=verified(group,True)
    exposure=[];keep=[]
    for x in tasks:
        key=x['seed']+'_I'
        u=unpack(uid,key,rr[key]['sha'])
        if len(u['decisions'])<=START:
            status='NOT_REACHED';a=None
        else:
            p=at(u['decisions'][START]);a=variables(p.obs)[1]
            status='ELIGIBLE' if eligible(p) else 'OUTSIDE'
        if status=='ELIGIBLE':keep.append(x)
        exposure.append(dict(seed=x['seed'],tile=x['tile'],status=status,index=START,a=a))
    if write:table(D/'reports'/('ramp_'+group)/'coverage.csv',exposure)
    return keep

def run(group,n=5):
    import sweep35
    tasks=coverage(group,True)
    check(tasks,'empty exposure')
    print('ramp exposure',len(tasks),'of',len(population.cases(group)))
    sweep35.run('ramp_'+group,group,tasks,'improve37',{r['seed']:list(ARMS) for r in tasks},material(),n)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('group',choices=population.LEARN)
    parser.add_argument('--workers',type=int,default=5)
    a=parser.parse_args()
    run(a.group,a.workers)
