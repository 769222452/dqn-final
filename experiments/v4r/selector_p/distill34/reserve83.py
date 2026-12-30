"""Symmetric uncertainty guard around an empirical late slowing benchmark.

One first eligible event per flight. No oracle or use of future disturbances.
"""
import select81 as core
import moments79 as mo
import numpy as np
from bench import check
import feedback77
from pulse76 import HISTORY_PREFIX,WINDOW,qrat

def burden(z,q,upper):
    # Only reconsider the opposite direction if the entire target tolerance
    # band lies below the training bound, the kinematic residual has not
    # depleted more than half its headroom over the projected 96 s, and the
    # same observed pressure screen permits a change. This is a heuristic.
    return (z.K>0 and z.future>=.5*z.K and z.late+z.spread<=upper and q+.06*WINDOW<=.85)

def config(**kw):
    z=core.config(**kw)
    check(z['unlock']=='reserve' and z['mode'] in ('any','first')and z['gate']=='coast'and z['late']=='box','inconsistent control')
    return z

def trigger(cfg):
    apply=mo.router(cfg['early'])
    original=core.trigger(cfg)
    def act(h,p):
        flag=original(h,p)
        if flag is not None:return flag
        if (p.tick not in cfg['early']['when'] or
            (cfg['mode']=='first' and p.tick!=cfg['early']['when'][0])or
            any(tag and tag.startswith(HISTORY_PREFIX)for _,_,tag in h)):return None
        key=mo.propose(h,p,cfg['early'])
        if key is None or not key.endswith('_down'):return None
        for i in cfg['early']['when']:
            if i>=p.tick:break
            if mo.propose(h[:i],h[i][0],cfg['early']) is not None:return None
        if not burden(mo.indicator(p,h[p.tick-2][0]),qrat(p),cfg['upper']):return None
        return apply(h,p)
    return act
def actor(j,m,cfg):
    check(cfg==config(**cfg),'policy config')
    co=np.asarray(m['controller']['spec']['coast']['coef'])
    prog=feedback77.actor(j,m,late=cfg['late'],retain=cfg['gate']=='coast',early=trigger(cfg))
    def decide(h,p):
        a,tag=prog(h,p)
        return core.command(p,a,tag,cfg['unlock'],co),tag
    return decide
