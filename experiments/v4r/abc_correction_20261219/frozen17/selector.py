"""Single-decision intervention on a frozen G11 trajectory; no outcome in query."""
from . import learner
from adaptive17 import return_batch
from adaptive17.contract import check, digest, pc
import math

METHODS=tuple(learner.SPEC['methods'])
GATE=dict(schema='frozen17/decision/1', min_distinct=2, max_uses=1,
          score='mean - ensemble_std - P(hit to miss)', risk_cap=.25,
          cutoffs=[0., .05, .10, .25, .50, 1.0, None],
          tie='fixed order: axial then joint, earlier slot wins',
          calibration='held scene out inside fit, require no losses and at least two positive gains, '
                      'maximize summed actual advantage then fewer interventions then higher threshold, '
                      'no nonpositive aggregate, fallback abstain',
          times='support at the exact clock from at least 2 independent training scenes',
          action='paired clipped plans, identical q,w levels; no change if unsupported')


def delta(base,action):
    return [a-b for a,b in zip(action,base,strict=True)]


def menu(i,prev,base):
    """Evaluate only legal, distinct retained plans, with deterministic tie handling."""
    plans=[]
    for joint in (False,True):
        for p in return_batch.proposals(i,prev,base,joint):
            a=p['action']
            if p['skipped'] is None and not any(max(map(abs,delta(b,a)))<=1e-12 for b in plans):
                plans.append(a)
    return plans


def train(rows):
    scenes={}
    for r in rows:
        clock=round(1200.*r['obs'][3]/pc.CYCLE)
        check(abs(1200.*r['obs'][3]-clock*pc.CYCLE)<1.e-9 and 0<=clock<25,'fit clock')
        scenes.setdefault(clock,set()).add(r['scene'])
    return dict(weights=learner.fit(rows,seed=17),
                clocks=sorted(k for k,v in scenes.items() if len(v)>=GATE['min_distinct']))


def rank(model,method,i,obs,base,options):
    """Return the strongest supported option without seeing any return or other clock."""
    check(len(obs)==30 and abs(obs[3]*1200.-i*pc.CYCLE)<1.e-8 and method in METHODS,
          'query clock or method')
    if i not in model['clocks']:
        return None
    best=None
    for j,action in enumerate(options):
        est=learner.score(model['weights'],method,obs,delta(base,action))
        if est['support']<GATE['min_distinct'] or est['risk']>GATE['risk_cap']:
            continue
        value=est['mean']-est['std']-est['risk']
        check(math.isfinite(value),'invalid score')
        if best is None or value>best['value']:
            best=dict(slot=j,action=action,value=value,**est)
    return best


def admit(top,threshold):
    return threshold is not None and top is not None and top['value']>threshold


def choose_cutoff(probes):
    history=[]
    for threshold in GATE['cutoffs']:
        active=[p for p in probes if admit(p['top'],threshold)]
        gains=sum(p['adv'] for p in active)
        history.append(dict(threshold=threshold,actions=len(active),gains=gains,
                            positive=sum(p['adv']>0 for p in active),
                            losses=sum(p['loss'] for p in active)))
    allowed=[h for h in history if not h['losses'] and h['positive']>=2 and h['gains']>0]
    if not allowed:
        return None,history
    return max(allowed,key=lambda h:(h['gains'],-h['actions'],h['threshold']))['threshold'],history


class Once:
    """Sequential API. Handles one online observation per call. No ID, group or future state."""
    def __init__(self,frozen,method):
        check(frozen['gate']==GATE and method in METHODS,'policy version')
        self.model=frozen['model']
        self.threshold=frozen['thresholds'][method]
        self.method=method
        self.next=0
        self.intervention=None
        self.log=[]

    def act(self,index,obs,prev,base):
        check(index==self.next and (prev is None)==(index==0),'out-of-order policy')
        self.next+=1
        if self.intervention is not None:
            return base
        options=menu(index,prev,base)
        top=rank(self.model,self.method,index,obs,base,options)
        change=admit(top,self.threshold)
        self.log.append(dict(index=index,inputs=digest([index,obs,prev,base]),best=top,trigger=change))
        if change:
            self.intervention=dict(index=index,action=top['action'])
            return top['action']
        return base


def first(frozen,method,decisions):
    """All inputs before and including the first deviation equal the frozen parent's inputs."""
    system=Once(frozen,method)
    for q in decisions:
        system.act(q['index'],q['obs'],q['prev'],q['base'])
        if system.intervention is not None:
            break
    return system.intervention,system.log
