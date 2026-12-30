"""Optional, separable execution filters on the original J controller.
No indices, target lookup, future environment or teacher. The 48 s decision clock,
the actual lower-level 12/3 s chain and the opening are unchanged.
"""
from bench import check
import numpy as np
import coast37,terminal77, pulse76
from pulse76 import HISTORY_PREFIX as PULSE
ABSTAIN='retain/student'
MARK='terminal/adjust'
SHIELD='risk/project'

def at_risk(program,p,co):
    # Fixed maximal-pressure coasting, including a delayed commitment.
    # Do not pre-commit when the legacy coasting forecast already satisfies
    # the actual tolerances. This check is not applied to feedback options.
    if program not in ('coast','wait1'):return False
    check(p.tick==13,'wrong coast clock')
    d,v,*_=coast37.demands(p.obs,co)
    return abs(d)<=5 and abs(v)<=25

def original(history):
    return tuple((p,y,None if a in (ABSTAIN,MARK,SHIELD) or
              (a and a.startswith(PULSE))else a)for p,y,a in history)

def actor(j,m,late='off',retain=False,early=None,shield=None):
    check(late in ('off','box','two','buffer'),'unknown late adjustment')
    beta=np.asarray(m['controller']['spec']['ramp']['one']['beta'])
    co=np.asarray(m['controller']['spec']['coast']['coef'])
    def decide(h,p):
        if p.tick==0:return j(h,p)
        # At most one bounded early deviation. The learned router must be
        # causal: it only sees this point and previously recorded decisions.
        if early is not None and p.tick<12:
            changed=early(h,p)
            if changed is not None:return changed
        if any(e==ABSTAIN for _,_,e in h):
            a,name=p.student,None
        else:
            ctx=original(h)
            a,name=j(ctx,p)
            if retain and not any(e for _,_,e in ctx) and at_risk(name,p,co):
                a,name=p.student,ABSTAIN
        if shield is not None:
            q=shield(h,p,tuple(a))
            if tuple(a)!=tuple(q):a,name=q,name or SHIELD
        y=terminal77.apply(p,a,beta,late)
        if y!=tuple(a):name=name or MARK
        return y,name
    return decide
