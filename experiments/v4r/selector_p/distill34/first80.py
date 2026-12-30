"""First event restriction, where decline means no early intervention this episode.

Unlike a second search, a restriction can be evaluated exactly given the two
complete programs with and without all early interventions. No subsequent
teacher action, target identifier, cached outcome, or force flag is read.
"""
from bench import check
import moments79 as mo
import feedback77
from pulse76 import HISTORY_PREFIX,WINDOW

def active_arms(early):
    return ['p%d_%s'%(i,k)for i in early['when'] for k in ('ease','up','down')
            if 'p%d_%s'%(i,k)not in early['blocked']]

def config(early,allow=None,gate='coast',late='box'):
    check(early==mo.setup(**early),'unverified trigger')
    slots=active_arms(early)
    if allow is None:allow=slots
    check(len(allow)==len(set(allow))and set(allow)<=set(slots),'unknown pulse subset')
    check(gate in ('none','coast')and late in ('box','two','buffer','off'),'unsupported late option')
    return dict(early=early,allow=sorted(allow),gate=gate,late=late)

def decide_allowed(h,p,cfg):
    # A selected intervention retains the same action rule for both ticks;
    # no recalculation of the trigger from the post-treatment state.
    if any(tag and tag.startswith(HISTORY_PREFIX)for _,_,tag in h):
        return mo.router(cfg['early'])(h,p)
    if p.tick not in cfg['early']['when']:return None
    # If an earlier event was vetoed, its state is in the original observation
    # history. A later intervention would not have a matching measured label.
    for i in cfg['early']['when']:
        if i>=p.tick:break
        if mo.propose(h[:i],h[i][0],cfg['early']) is not None:return None
    v=mo.propose(h,p,cfg['early'])
    if v is None or v not in cfg['allow']:return None
    return mo.router(cfg['early'])(h,p)

def actor(j,m,cfg):
    check(cfg==config(**cfg),'malformed gate')
    return feedback77.actor(j,m,late=cfg['late'],retain=cfg['gate']=='coast',
                  early=lambda h,p:decide_allowed(h,p,cfg))
