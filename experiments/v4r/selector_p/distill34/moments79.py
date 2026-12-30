"""A causal gate for a two-tick correction. Only observation history enters.

There are two different failure modes. K monitors depletion of range headroom;
b is the remaining time-weighted mean speed loss compatible with the endpoint.
These are reduced kinematic indicators, never safety certificates or labels.
"""
from math import isfinite
from typing import NamedTuple
from bench import check
from response34 import variables
from terminal77 import tier
from pulse76 import pulse,HISTORY_PREFIX,WINDOW,qrat

class Indicator(NamedTuple):
    K:float
    future:float
    late:float
    room:float
    spread:float
    rate:float
    required:float

def indicator(p,prev2):
    # At constant curvature f and observed slowing rate l, K(s+dt)-K(s)
    # = dt*tau*(a-l)/(2*f*1000). The true dynamics run independently.
    i=p.tick
    check(2<=i<=7 and prev2.tick==i-2,'wrong history spacing')
    o=p.obs
    k,a,t=variables(o)
    check(abs(t-(1200-48*i))<1.e-7 and abs(prev2.obs[3]*1200-48*(i-2))<1.e-7,'clock')
    f=1.+(40000.+10000.*o[0])/6371000.
    rate=800.*(prev2.obs[1]-o[1])/96.
    future=k+96.*t*(a-rate)/(2000.*f)
    # Equivalently late = 2 * (remaining_length * f / t - Vf) / t.
    b=a-2000.*k*f/(t*t)
    room=5.+25.*t/(2000.*f)
    spread=2.*(5000.*f/t+25.)/t
    u=Indicator(k,future,b,room,spread,rate,a)
    check(all(isfinite(x) for x in u),'invalid indicator')
    return u

# The confidence band of late speed loss is descriptive, computed only on fit
# trajectories. It is not a theoretical minimum drag or a physical feasibility bound.
def regime(old,z,g,lo,hi):
    if z.K<=z.room or old.K<=5.:return None
    if (z.future<=5. and old.future<=old.room and z.late>=hi+z.spread and g<=1):
        return 'release'
    if (lo<=z.late<=hi and old.late<=hi+old.spread and z.future>=z.room and g>=1):
        return 'burden'
    return None

def propose(h,p,c):
    i=p.tick
    if i not in c['when']:return None
    check(len(h)==i and h[-1][0].tick==i-1,'history length')
    old=indicator(h[-1][0],h[-3][0]);z=indicator(p,h[-2][0])
    g=tier(p.student[3])
    state=regime(old,z,g,c['lo'],c['hi'])
    # Avoid overriding the active authority close to the pressure ceiling.
    # This instantaneous screen is not an independent guarantee.
    if state not in c['directions'] or qrat(p)>=.85:return None
    kind=('ease' if g else 'up') if state=='release' else 'down'
    arm='p%d_%s'%(i,kind)
    if arm in c['blocked'] or pulse(p,kind)==p.student:return None
    return arm

def setup(lo,hi,when=tuple(range(3,8)),directions=('release','burden'),blocked=('p2_ease','p5_ease')):
    check(isfinite(lo) and isfinite(hi) and 0<lo<hi<2.,'coast envelope')
    check(len(when)>0 and list(when)==sorted(set(when)) and
          all(type(i)is int and 3<=i<=7 for i in when),'early window')
    check(len(directions)>0 and set(directions)<={'release','burden'} and
          len(directions)==len(set(directions)),'regime')
    check({'p2_ease','p5_ease'}<=set(blocked) and all(type(t)is str for t in blocked),'quarantined')
    return dict(lo=float(lo),hi=float(hi),when=list(when),directions=list(directions),blocked=sorted(set(blocked)))

def router(c):
    check(c==setup(**c),'malformed config')
    def decide(h,p):
        tag=next((m for _,_,m in h if m and m.startswith(HISTORY_PREFIX)),None)
        if tag is not None:
            arm=tag[len(HISTORY_PREFIX):]
            t,kind=arm[1:].split('_')
            check(int(t)in c['when'] and int(t)<p.tick and arm not in c['blocked'],'wrong action memory')
            if p.tick>=int(t)+WINDOW:return None
        else:
            arm=propose(h,p,c)
            if arm is None:return None
            kind=arm.split('_')[1]
            tag=HISTORY_PREFIX+arm
        return pulse(p,kind),tag
    return decide
