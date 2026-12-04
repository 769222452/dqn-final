"""Paired return/hit learning with continuous terminal-error auxiliary heads.

Auxiliary errors are measured on certified trajectories. They neither replace
the return nor alter the rectangular success tolerances. Ensemble intervals are
heuristics, not calibrated confidence or safety guarantees.
"""
import numpy as np
from . import learning as L
from . import hitguard_learning as H

from .action_learning import MEMBER_SCHEMA


def dataset(labels, parent, cfg):
    d = H.dataset(labels, parent, cfg)
    index = {key: i for i, key in enumerate(d['keys'])}
    terminal = np.full((len(d['X']), 2, d['A'].shape[1]), np.nan)
    baseline_hit=np.zeros(len(d['X']),bool)
    for row in labels:
        key = (row['scenario_id'], row['target_id'], row['case_id'], row['snapshot_hash'])
        i, a = index[key], int(row['action_id'])
        baseline_hit[i]=bool(row['baseline']['hit'])
        result = row['candidate']
        terminal[i, :, a] = np.arcsinh([
            float(result['dD_km']) / cfg['hit']['range_km'],
            float(result['dV_mps']) / cfg['hit']['speed_mps'],
        ])
    if not np.isfinite(terminal).all():
        raise ValueError('Missing or nonfinite certified terminal-error labels')
    d['Y'] = np.concatenate((d['A'][:, None, :], d['H'][:, None, :], terminal), axis=1)
    d['baseline_hit']=baseline_hit
    return d


from .action_learning import predict as _predict, fit_member, fit_ensemble


def moments(members, x, a0):
    values=np.stack([_predict(m,x,a0) for m in members])
    return values.mean(axis=0),values.std(axis=0)


def scores(members,x,a0,beta=1.):
    mean,spread=moments(members,x,a0)
    score=mean[:,0]-beta*spread[:,0]
    score[np.arange(len(score)),np.asarray(a0,int)]=0.
    return score,mean[:,0],spread[:,0],mean[:,1],spread[:,1]


def choose_terminal(stage,x,a0):
    a0=np.asarray(a0,int);rows=np.arange(len(a0));spec=stage['terminal_guard']
    predictions=np.stack([_predict(m,x,a0) for m in stage['members']])
    mean,spread=predictions.mean(axis=0),predictions.std(axis=0)
    score=mean[:,0]-stage['beta']*spread[:,0]
    hit_bound=mean[:,1]-spec['hit_spread_beta']*spread[:,1]
    endpoint_upper=np.max(np.abs(mean[:,2:4])+spec['endpoint_spread_beta']*spread[:,2:4],axis=1)
    allowed=hit_bound>=0.
    if spec['require_endpoint_risk_improvement']:
        if spec['endpoint_rule'] != 'paired_linf_asinh_risk_improvement':
            raise ValueError('Unrecognized paired terminal-risk rule')
        # Paired differences preserve correlation of candidate and parent errors;
        # do not penalize only the candidate while treating the parent as exact.
        risks=np.max(np.abs(predictions[:,:,2:4]),axis=2)
        improvements=risks[:,rows,a0][:,:,None]-risks
        allowed &= improvements.mean(axis=0)-spec['endpoint_spread_beta']*improvements.std(axis=0)>1e-12
    if spec['protect_predicted_parent_hit']:
        allowed &= (endpoint_upper[rows,a0] > np.arcsinh(1.))[:,None]
    eligible=np.where(allowed,score,-np.inf);eligible[rows,a0]=0.
    return L.choose(eligible,a0,stage['margin'])
