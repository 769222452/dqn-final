"""Five incremental actions over the original 19 certified absolute CL levels."""
from copy import deepcopy
import numpy as np
from certified_flight import CL_ACTIONS
from rollout_improvement.policy import preference
from .ensemble import lower_confidence_bound

INCREMENTS = (-2, -1, 0, 1, 2)
HOLD = 2
DECISION_S = 12.
INITIAL_INDEX = CL_ACTIONS.index(.025)
FEATURE_DEFINITION = {
    'names': ['h', 'V', 'gamma', 'alpha', 't', 'command_CL'],
    'normalization': ['(h-40000)/10000', '(V-2400)/800', 'gamma/0.1', 'alpha/0.1',
                      't/1200', '(previous_requested_CL-0.04)/0.04'],
    'absolute_CL_levels': list(CL_ACTIONS), 'increment_indices': list(INCREMENTS),
    'initial_CL': .025, 'decision_seconds': DECISION_S,
    'accumulator': 'previous requested absolute CL index; saturate at [0,18]; not actual CL',
    'selection': 'five-network mean-minus-std; all five incremental actions have labels',
    'ensemble_members': 5, 'hidden': [16,16], 'label_scale': 1e4,
    'continuation': 'after one intervention, frozen parent redecides from changed state and accumulator'}

def target_index(previous, action):
    if not 0 <= int(previous) < len(CL_ACTIONS) or not 0 <= int(action) < len(INCREMENTS):
        raise ValueError('Invalid absolute or incremental action index')
    return int(np.clip(int(previous) + INCREMENTS[int(action)], 0, len(CL_ACTIONS)-1))

def features(env, previous):
    x=env.x
    return np.array([(x[0]-40000)/10000, (x[1]-2400)/800, x[2]/.1,
                     env.alpha/.1, env.t/1200, (CL_ACTIONS[int(previous)]-.04)/.04],float)

def select_increment(chain, f):
    action=HOLD
    t=float(f[4])*1200
    for stage in chain:
        if stage['kind']!='model':raise ValueError('Only incremental model stages supported')
        if not any(abs(t-u)<=stage['window']+1e-9 for u in stage['times']):continue
        lcb,_,_=lower_confidence_bound(stage['members'], f)
        best=max(range(5),key=lambda j:(lcb[j], j==action, -abs(INCREMENTS[j]), -j))
        if best!=action and lcb[best]>stage['margin'] and lcb[best]>lcb[action]:action=best
    return action

class IncrementalPolicy:
    def __init__(self, chain, env, memory=None, override=None):
        self.chain,self.env,self.override=chain,env,override
        self.command_index=INITIAL_INDEX
        self.decision_t=None
        self.absolute_action=INITIAL_INDEX
        self.increment_action=HOLD
        self.decisions=[]
        self.last_decision=None
        if memory is not None:
            for k in ('command_index','decision_t','absolute_action','increment_action','decisions','last_decision'):
                setattr(self,k,deepcopy(memory[k]))

    def memory(self):
        return deepcopy({k:getattr(self,k) for k in ('command_index','decision_t','absolute_action',
                         'increment_action','decisions','last_decision')})

    def decide(self):
        t=float(self.env.t)
        if self.decision_t is None or t>=self.decision_t+DECISION_S-1e-9:
            before=self.command_index
            f=features(self.env,before)
            delta=select_increment(self.chain,f)
            if self.override is not None and abs(t-self.override[0])<1e-9:delta=int(self.override[1])
            self.command_index=target_index(before,delta)
            self.absolute_action=self.command_index
            self.increment_action=delta
            self.decision_t=DECISION_S*np.floor((t+1e-9)/DECISION_S)
            self.last_decision=dict(t_s=float(self.decision_t),increment_action=delta,
                requested_index_increment=INCREMENTS[delta],previous_index=before,target_index=self.command_index,
                previous_CL=CL_ACTIONS[before],target_CL=CL_ACTIONS[self.command_index],
                realized_CL_increment=CL_ACTIONS[self.command_index]-CL_ACTIONS[before],features=f.tolist())
            self.decisions.append(deepcopy(self.last_decision))
        return self.absolute_action

    def preference(self):
        return preference(CL_ACTIONS[self.decide()])
