"""One-shot, causal early release and an independent plan-memory correction.

Recognition depends on measured kinematics, history, and the proposed action.
No precomputed cohort, instance identifier, teacher, or terminal result is queried.
"""
from math import isfinite
import numpy as np
from bench import check
import moments79 as mo, terminal77, coast37, feedback77
from pulse76 import HISTORY_PREFIX, WINDOW, qrat

TIMINGS=('off','first','any')
def config(early,upper,mode='any',unlock='reserve',gate='coast',late='box'):
    check(early==mo.setup(**early) and tuple(early['when'])==tuple(range(3,8)),'wrong trigger protocol')
    check(isfinite(upper) and early['hi']<=upper<2.,'bad empirical upper quantile')
    check(mode in TIMINGS and unlock in ('off','reserve','all') and gate in ('none','coast')
          and late in ('off','two','box','buffer'),'wrong policy')
    return dict(early=early,upper=float(upper),mode=mode,unlock=unlock,gate=gate,late=late)

def eligible(kind,z,q,upper):
    # Avoid moving toward a pressure limit on a two-decision pulse. 0.06
    # is the plan increment, NOT a guaranteed bound on the response of q.
    # Keep the full requested two-increment reserve under the exploratory
    # pressure screen and reject kinematic overshoot in either direction.
    return (kind in ('up','ease') and abs(z.future)<=5.
            and z.late-z.spread>=upper and q+.06*WINDOW<=.85)

def trigger(cfg):
    early=cfg['early']
    apply=mo.router(early)
    def act(h,p):
        if cfg['mode']=='off':return None
        # A veto is final for this flight. A pulse may run to its original
        # end, including when the window starts at its last eligible tick.
        if any(tag and tag.startswith(HISTORY_PREFIX)for _,_,tag in h):
            return apply(h,p)
        if p.tick not in early['when'] or (cfg['mode']=='first' and p.tick!=early['when'][0]):return None
        for i in early['when']:
            if i>=p.tick:break
            if mo.propose(h[:i],h[i][0],early) is not None:return None
        key=mo.propose(h,p,early)
        if key is None:return None
        z=mo.indicator(p,h[p.tick-2][0])
        if not eligible(key.split('_')[1],z,qrat(p),cfg['upper']):return None
        return apply(h,p)
    return act

# In phase 2 the plan can move 0.25 per tick. A command in (0.30,0.50]
# maps to tier 2. At 0.35 it can still return to <=0.10 (tier 0) on the next
# decision. This changes retained plan memory, not the current tier or slew.
def command(p,action,name,mode,co):
    if (mode=='off' or name not in ('catch','catch_later') or
        not 12<=p.tick<=15 or (name=='catch_later'and p.tick==12)):return action
    w=action[4]
    if not (terminal77.tier(w)==2 and w>.35 and p.lower[4]<=.35<=p.upper[4]):return action
    if mode=='reserve':
        _,v,*_=coast37.demands(p.obs,co)
        # The catch program aims for -19 m/s under a 25 m/s tolerance.
        if v>25.-19.:return action
    u=list(action);u[4]=.35
    check(terminal77.tier(u[4])==terminal77.tier(w),'phase 2 gear drift')
    return tuple(u)

def actor(j,m,cfg):
    check(cfg==config(**cfg),'malformed config')
    co=np.asarray(m['controller']['spec']['coast']['coef'])
    inner=feedback77.actor(j,m,late=cfg['late'],retain=cfg['gate']=='coast',early=trigger(cfg))
    def decide(h,p):
        y,tag=inner(h,p)
        return command(p,y,tag,cfg['unlock'],co),tag
    return decide
