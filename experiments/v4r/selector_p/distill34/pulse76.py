"""Research only. Small bounded deviations with a defined return to the frozen J policy.
Only the usual 48 s observations, deployed proposal, bounds and policy history enter control.
"""
from bench import check, digest, math
from energy35 import band
import timed39, improve37
import numpy as np

FROZEN='755ee8c30ffdabd757aa6ff222dd722a26fc27cea0f420be66f057226e07afb1'
TIMES=(2,3,4,5,6,7,9,10)
KINDS=('ease','load','up','down')
# Fixed, symmetric perturbation menu. Paired q-only arms separate q and w.
WINDOW=2
HISTORY_PREFIX='p76/'
GUARDS=('limit','active','rate','near','earlycap','release','veto')

def verify_parent(artifact):
    check(digest(artifact)==FROZEN and artifact['entry']=='timed39'
          and not artifact['policy']['early'],'wrong parent')
    return artifact['policy']

def section(i):
    check(isinstance(i,int) and 0<=i<25,'outside mission')
    return int(i>=9)+int(i>=17)

def clean(history):
    # Keep the actual state and selected action. Only remove our own annotations
    # before querying J so its internal program lookup remains unambiguous.
    return tuple((q,a,None if tag and tag.startswith(HISTORY_PREFIX) else tag)
                 for q,a,tag in history)

def pulse(p,kind,base=None):
    check(kind in KINDS,'unknown direction')
    i=section(p.tick)
    a=list(p.student if base is None else base)
    sign=1 if kind in ('ease','up') else -1
    a[i]=band(p,i,a[i]+.06*sign)
    if kind in ('ease','load'):
        a[i+3]=band(p,i+3,a[i+3]-.20*sign)
    return tuple(a)

def wrap(j,when,kind,span=WINDOW):
    check(1<=when and when+span<=12 and span>=1 and kind in KINDS,'pulse timing')
    name=HISTORY_PREFIX+str(when)+'/'+kind
    def policy(h,p):
        if when<=p.tick<when+span:
            return pulse(p,kind),name
        return j(clean(h),p)
    return policy

def qrat(p):
    return .9+.1*p.obs[7]

def cap(p,a,maximum):
    ans=list(a)
    # A cycle starting at 384 or 768 s straddles the 400/800 s phase boundary.
    # Clipping respects the existing plan slew limits, including at transitions.
    for i in {section(p.tick),section(p.tick+1 if p.tick in (8,16) else p.tick)}:
        ans[i]=band(p,i,min(ans[i],maximum))
    return tuple(ans)

def guarded(j,mode):
    check(mode in GUARDS,'unknown guard')
    if mode=='veto':return lambda h,p:(p.student,None)
    def policy(h,p):
        a,name=j(clean(h),p)
        if p.tick==0:return a,name
        if mode=='earlycap':
            z=cap(p,a,.90)
        elif name is None:return a,name
        elif mode=='release':
            if any(aa for _,_,aa in h) and qrat(p)>=.87:
                z=p.student
            else:return a,name
        else:
            q=qrat(p)
            rise=q-qrat(h[-1][0])
            limit={'limit':.90,'active':.90 if q>=.85 else .95,
                   'rate':.89 if q>=.84 or q+max(0.,rise)>=.90 else .95,
                   'near':.86 if q>=.89 else .95}[mode]
            z=cap(p,a,limit)
        return z,name or (HISTORY_PREFIX+mode if z!=tuple(a) else None)
    return policy

def long_early(j,m,when,tail):
    # A duration control with the same endpoint program as the previous phase39 study.
    check(when in TIMES and when<=7,'timing')
    aux=m['controller']['spec']['ramp']
    co=np.asarray(aux['coast']['coef']); beta=np.asarray(aux['one']['beta'])
    def policy(h,p):
        i=p.tick
        if i<when:return p.student,None
        a=list(p.student)
        if i<=8:
            a[0]=band(p,0,.90)
            if i>=6:a[3]=band(p,3,0.)
        elif tail and i>=12:
            r,w=improve37.first_moment(p,co,beta,'catch')
            k=section(i)
            a[k]=band(p,k,r);a[k+3]=band(p,k+3,w)
            if i==16:a[2]=band(p,2,.95);a[5]=band(p,5,0.)
        elif not tail:return j(clean(h),p)
        return tuple(a),HISTORY_PREFIX+'long'
    return policy

def menu():
    return ['J']+['p%d_%s'%(i,k) for i in TIMES for k in KINDS]+[
       'long%d_%d'%(i,int(t)) for i in (2,3,5,7) for t in (False,True)]+list(GUARDS)

def option(j,m,arm):
    if arm=='J':return j
    if arm in GUARDS:return guarded(j,arm)
    if arm.startswith('long'):
        n,b=arm[4:].split('_')
        check(b in ('0','1'),'bad tail')
        return long_early(j,m,int(n),b=='1')
    check(arm.startswith('p'),'unknown program')
    n,k=arm[1:].split('_')
    return wrap(j,int(n),k)
