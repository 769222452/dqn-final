"""Late correction of a selected program using the existing measured 48 s response head.

An optimistic interval conditional on a local first-order forecast is NOT a
physical reachable set. No future disturbance, teacher query or ground-truth label.
"""
from bench import check
import numpy as np
from math import isfinite
from response35 import vec
from energy35 import band

LEVELS=(0.,.2,.4,.6,.8,1.)
DW=.30
MARGIN=(5.,25.)
def tier(w):
    # Same tie convention as joint_plan.nearest_index; ties select the lower tier.
    check(isfinite(w) and 0.<=w<=1.,'brake request')
    d=[abs(w-q) for q in LEVELS]
    return next(i for i,u in enumerate(d) if u<=min(d)+1.e-12)

def reach(w,i):
    # w is retained continuously; only the command is quantized. Do not use
    # last cycle's dispatched tier center in place of the stored request.
    check(0<=i<=3 and isinstance(i,int),'forecast interval')
    return range(tier(max(0.,w-DW*i)),tier(min(1.,w+DW*i))+1)

def prediction(p,action,beta):
    # Forecast current drops at each allowed grade, in m/s per decision interval.
    # Future command extrema use the same response surface held at this state.
    check(21<=p.tick<=24,'terminal observation')
    drops=tuple(float(48.*(vec(p.obs,action[2],w)@beta)[0])for w in LEVELS)
    check(all(isfinite(d)for d in drops),'bad forecast')
    return drops

def residual(p,w,drops):
    # Return intervals of (range residual km, speed residual m/s).
    n=25-p.tick
    check(1<=n<=4 and len(drops)==6,'horizon')
    v=2400.+800.*p.obs[1]
    h=40000.+10000.*p.obs[0]
    f=1./(1.+h/6371000.)
    d=48.*n*v*f/1000.-1000.*p.obs[4]
    s=v-1000.*p.obs[12]
    lo=[d,s];hi=[d,s]
    for i in range(n):
        opts=[drops[k]for k in reach(w,i)]
        m=(48.*(n-i)-24.)*f/1000.
        for j,scale in enumerate((m,1.)):
            lo[j]-=max(opts)*scale
            hi[j]-=min(opts)*scale
    return tuple(lo),tuple(hi)

def error(box):
    lo,hi=box
    return tuple(max(0.,a,-b) for a,b in zip(lo,hi))

def repair(p,action,drops,margin=MARGIN):
    # Intervene only when even an optimistic forecast of the original
    # command runs out of room. Require one adjacent grade to restore a
    # plausible solution on BOTH axes. Keep r and all other phases intact.
    current=action[5];g=tier(current)
    box=residual(p,current,drops)
    if all(x<=m for x,m in zip(error(box),margin)):return tuple(action)
    proposed=[]
    for l in (g-1,g+1):
        if not 0<=l<=5:continue
        z=band(p,5,LEVELS[l])
        if tier(z)!=l:continue
        err=error(residual(p,z,drops))
        if any(x>m for x,m in zip(err,margin)):continue
        proposed.append((sum((x/m)**2 for x,m in zip(err,margin)),abs(z-current),z))
    if not proposed:return tuple(action)
    a=list(action);a[5]=min(proposed)[2]
    return tuple(a)

def apply(p,a,beta,mode):
    if mode=='off' or p.tick<21:return tuple(a)
    check(mode in ('box','buffer','two'),'late mode')
    if mode=='two' and p.tick<23:return tuple(a)
    drops=prediction(p,a,beta)
    return repair(p,a,drops,(4.5,20.)if mode=='buffer'else MARGIN)
