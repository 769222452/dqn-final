"""Scoped research variants. The certificate sandbox reads but never advances selector memory."""
import math
from contextlib import contextmanager
import numpy as np
from scipy.interpolate import PchipInterpolator
from arms32 import ARMS,enabled
from spec31 import check_map,check
import zero31

def acceptable(db,ref,mach,cl,current,weight,eps):
    """Evaluate the current target at an estimated completion Mach, with the same CL."""
    if mach is None or not db.M[0]<=mach<=db.M[-1]:return False
    a,cd,ok=db.equal_lift(mach,cl)
    if not ok[current]:return False
    curve=PchipInterpolator(db.A,db.curves(mach,[ref])[0,:,1],extrapolate=False)
    feasible=cd[ok]
    score=(1-weight)*feasible+weight*curve(a[ok])
    if not np.isfinite(score).all():return False
    now=(1-weight)*cd[current]+weight*float(curve(a[current]))
    return bool(now-float(np.min(score))<=max(1e-12,eps*float(np.ptp(feasible))))

def predict(m,last,t):
    if last is None or t+8>1200:return None
    check(all(map(math.isfinite,[m,last,t])),'Mach history')
    return m+(m-last)*(8./3.)

@contextmanager
def interface(v,tag):
    ca=v.rr.ca
    cert=v.c.core(False)['certifier']
    cert.cache.clear()
    check('selector32' not in cert.tag,'previous selector leaked')
    if tag=='A':
        yield
        return
    original=ca.Flight
    prev=v.f.prior.generate
    mode,eps=ARMS[tag]
    ctx=[None]
    class Trial(original):
        last_event=None
        last_m=None
        def _chain_step(self,level):
            core=v.c.core(False)
            env=core['env']
            t=float(self.t)
            z=self.chain_state['transition']
            before=int(z.target)
            last_cl=float(self.chain_state['previous_cl_cmd']) if self.chain_state['history_valid'] else None
            m=float(self.x[1]/env.ocp.plant.atmosphere.speed_of_sound(self.x[0]))
            projection=predict(m,self.last_m,t) if tag=='F' else None
            ctx[0]=(tag,t,last_cl,self.last_event,projection,z.active(t))
            cert.tag['selector32']=ctx[0]
            try:
                value=super()._chain_step(level)
                if self.t>t:
                    after=int(self.chain_state['transition'].target)
                    if before!=after:self.last_event=(t,before,float(level or 0.))
                    self.last_m=m
                return value
            finally:
                ctx[0]=None
                cert.tag.pop('selector32',None)
    def gate(db,ref,mach,cl,current,weight,normal):
        check(ctx[0] is not None,'query outside certificate context')
        _,t,previous,last,projected,locked=ctx[0]
        args=(db,ref,mach,cl,current,weight,normal)
        if tag=='B010':return zero31.generate(*args,eps)
        if locked or t<48. or current is None or db.level not in (None,0.):return prev(*args)
        if tag=='T' and not enabled(tag,t,previous,cl,last,None):return prev(*args)
        if tag=='R':
            best=prev(*args)
            if not enabled(tag,t,previous,cl,last,best['geometry_index']):return best
        result=zero31.generate(*args,eps)
        if tag=='F' and result['geometry_index']==current:
            if not acceptable(db,ref,projected,cl,current,weight,eps):return prev(*args)
        return result
    try:
        ca.Flight=Trial
        v.f.prior.generate=gate
        yield
    finally:
        ca.Flight=original
        v.f.prior.generate=prev
        cert.tag.pop('selector32',None)
        cert.cache.clear()

def run(case,tag):
    import base30 as v
    with interface(v,tag):return v.simulate(case,'I',None)

def verify(u,x,tag):
    import base30 as v
    r=v.verify(u,x,'I',None)
    check_map(u['data'],'six',v.c.CFG['actions'])
    check(v.pol.applies(v.D,u['decisions'][0]['obs'])==(x['panel'] in ('hard56','debug4')),'opening scope')
    check(tag in ARMS,'unknown arm')
    return r
