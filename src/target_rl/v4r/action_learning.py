"""Action-conditioned paired learning: all 32 measured actions share one model.

The action descriptor contains only the frozen commanded r/w and option type.
No interpolation substitutes for a certified label; all actions remain required.
"""
from copy import deepcopy
import numpy as np
from . import learning as L

MEMBER_SCHEMA = 'v4r-action-return-hit-terminal-member/1'
HEADS = ['G', 'H', 'asinh_dD', 'asinh_dV']
LOSS_WEIGHTS = np.array([1., 1., .1, .1])


def descriptors():
    result = []
    for r in (.30, .45, .60, .80, .95):
        for w in (0., .2, .4, .6, .8, 1.):
            rr, ww = (r-.625)/.325, 2*w-1
            result.append([rr, ww, rr*rr, ww*ww, 1., 0., 0.])
    result.extend([[0.,0.,0.,0.,0.,1.,0.], [0.,0.,0.,0.,0.,0.,1.]])
    return np.asarray(result)


def engineering_member(features, action):
    """Explicit synthetic peaked selector for continuation checks, never fitting."""
    if int(action) not in range(30):raise ValueError('Fixture needs a numeric macro')
    af=descriptors();r,w=af[int(action),:2]
    # g = 1 - .1*((r-r*)^2+(w-w*)^2) for numeric options;
    # the legacy and PC flags score -1. All weights remain serializable.
    coef=np.array([.2*r,.2*w,-.1,-.1,1-.1*(r*r+w*w),-1.,-1.])
    weight=np.zeros((features+len(coef),4));bias=np.array([0.,0.,2.,2.])
    weight[-len(coef):,:]=coef[:,None]*np.array([1.,1.,-2.,-2.])
    return dict(schema=MEMBER_SCHEMA,heads=HEADS,n_actions=32,engineering_only=True,
        action_features=af.tolist(),loss_weights=LOSS_WEIGHTS.tolist(),
        normalizer=dict(mean=[0.]*features,scale=[1.]*features),
        layers=[dict(weight=weight.tolist(),bias=bias.tolist())])


def inputs(x, action_features):
    x, action_features = np.asarray(x, float), np.asarray(action_features, float)
    n, actions = len(x), len(action_features)
    return np.concatenate((np.repeat(x[:,None,:], actions, axis=1),
                           np.broadcast_to(action_features, (n,*action_features.shape))), axis=2).reshape(n*actions,-1)


def loss_grad(params, x, target, a0, action_features, l2=0., sample_weight=None):
    activations = [inputs(x, action_features)]
    for j,(weight,bias) in enumerate(params):
        z=activations[-1]@weight+bias
        activations.append(np.tanh(z) if j<len(params)-1 else z)
    n,heads,actions=target.shape
    if heads!=4 or actions!=len(action_features): raise ValueError('Action/head shape mismatch')
    output=activations[-1].reshape(n,actions,heads).transpose(0,2,1).copy()
    rows=np.arange(n)
    output[:,:2]-=output[rows,:2,a0][:,:,None]
    error=output-target
    sw=np.ones(n) if sample_weight is None else np.asarray(sample_weight,float)
    if sw.shape!=(n,) or np.any(sw<=0) or not np.isfinite(sw).all():raise ValueError('Invalid sample weights')
    sw=sw/sw.sum()
    grad=error*LOSS_WEIGHTS[None,:,None]*sw[:,None,None]/actions
    grad[rows,:2,a0]-=grad[:,:2].sum(axis=2)
    grad=grad.transpose(0,2,1).reshape(n*actions,heads)
    grads=[None]*len(params)
    for j in range(len(params)-1,-1,-1):
        weight,_=params[j]
        grads[j]=(activations[j].T@grad+l2*weight,grad.sum(axis=0))
        if j: grad=(grad@weight.T)*(1-activations[j]**2)
    loss=.5*float(np.sum(np.mean(np.sum(error*error*LOSS_WEIGHTS[None,:,None],axis=1),axis=1)*sw))
    return loss+.5*l2*sum(float(np.sum(w*w)) for w,_ in params),grads


def predict(member,x,a0):
    if member.get('schema')!=MEMBER_SCHEMA or member.get('heads')!=HEADS:
        raise ValueError('Invalid action-conditioned member')
    af=np.asarray(member['action_features'],float)
    if not np.array_equal(af,descriptors()) or member.get('loss_weights')!=LOSS_WEIGHTS.tolist():
        raise ValueError('Action representation/loss identity mismatch')
    x=np.asarray(x,float);a0=np.asarray(a0,int)
    z=inputs((x-member['normalizer']['mean'])/member['normalizer']['scale'],af)
    for j,layer in enumerate(member['layers']):
        z=z@np.asarray(layer['weight'])+np.asarray(layer['bias'])
        if j<len(member['layers'])-1:z=np.tanh(z)
    y=z.reshape(len(x),len(af),4).transpose(0,2,1).copy()
    y[:,:2]-=y[np.arange(len(x)),:2,a0][:,:,None]
    if not np.isfinite(y).all():raise ValueError('Nonfinite action-conditioned predictions')
    return y


def fit_member(x,target,a0,groups,seed,hidden=(16,16),steps=3000,
               learning_rate=.003,l2=.001,checkpoint_every=100,parent_hit=None):
    x,target=np.asarray(x,float),np.asarray(target,float)
    a0,groups=np.asarray(a0,int),np.asarray(groups,str)
    if target.shape!=(len(x),4,32) or len(a0)!=len(x) or len(groups)!=len(x) or steps<1:
        raise ValueError('Invalid action-conditioned training arrays')
    if not np.isfinite(x).all() or not np.isfinite(target).all():raise ValueError('Nonfinite labels')
    unique=np.unique(groups)
    if len(unique)<3:raise ValueError('At least three independent scenarios required')
    rng=np.random.default_rng(seed)
    for _ in range(100):
        boot=rng.choice(unique,len(unique),replace=True);oob=~np.isin(groups,boot)
        if oob.any():break
    else:raise RuntimeError('No scenario-disjoint OOB draw')
    indices=np.concatenate([np.flatnonzero(groups==g) for g in boot])
    sample_weight=np.ones(len(x));balance=None
    if parent_hit is not None:
        parent_hit=np.asarray(parent_hit,bool)
        if parent_hit.shape!=(len(x),):raise ValueError('Invalid baseline hit states')
        counts=np.bincount(parent_hit[indices].astype(int),minlength=2)
        if np.all(counts>0):
            balance=(len(indices)/(2*counts)).tolist()
            sample_weight=np.asarray(balance)[parent_hit.astype(int)]
    mean,scale=L._normalizer(x[indices]);train=(x[indices]-mean)/scale;valid=(x[oob]-mean)/scale
    af=descriptors();dims=(x.shape[1]+af.shape[1],)+tuple(hidden)+(4,)
    params=[(rng.normal(0,1/np.sqrt(a),(a,b)),np.zeros(b)) for a,b in zip(dims[:-1],dims[1:])]
    m=[(np.zeros_like(w),np.zeros_like(b)) for w,b in params];v=deepcopy(m)
    best=(float('inf'),0,None)
    for step in range(1,int(steps)+1):
        _,grads=loss_grad(params,train,target[indices],a0[indices],af,l2,sample_weight[indices])
        updated=[]
        for j,((w,b),(gw,gb)) in enumerate(zip(params,grads)):
            mw,mb=m[j];vw,vb=v[j]
            mw,mb=.9*mw+.1*gw,.9*mb+.1*gb
            vw,vb=.999*vw+.001*gw*gw,.999*vb+.001*gb*gb
            m[j]=(mw,mb);v[j]=(vw,vb)
            updated.append((w-learning_rate*(mw/(1-.9**step))/(np.sqrt(vw/(1-.999**step))+1e-8),
                            b-learning_rate*(mb/(1-.9**step))/(np.sqrt(vb/(1-.999**step))+1e-8)))
        params=updated
        if step%checkpoint_every==0 or step==steps:
            error,_=loss_grad(params,valid,target[oob],a0[oob],af,sample_weight=sample_weight[oob])
            if error<best[0]:best=(error,step,deepcopy(params))
    if best[2] is None:raise RuntimeError('No finite action-conditioned checkpoint')
    return dict(schema=MEMBER_SCHEMA,heads=HEADS,seed=int(seed),n_actions=32,
        loss_weights=LOSS_WEIGHTS.tolist(),action_features=af.tolist(),
        normalizer=dict(mean=mean.tolist(),scale=scale.tolist()),
        layers=[dict(weight=w.tolist(),bias=b.tolist()) for w,b in best[2]],
        bootstrap_groups=boot.tolist(),oob_groups=unique[~np.isin(unique,boot)].tolist(),
        baseline_hit_loss_balance=balance,
        checkpoint_step=int(best[1]),oob_joint_mse=float(2*best[0]))


def fit_ensemble(d,train_rows,seed,cfg,*,steps=3000):
    spec=cfg['v4r']['terminal_guard']
    if (spec['endpoint_loss_weight']!=LOSS_WEIGHTS[2] or
            spec['architecture']!='shared_action_conditioned_16x16' or
            spec['action_features']!='r_w_r2_w2_numeric_legacy_pc'):
        raise ValueError('Frozen architecture/loss specification mismatch')
    rows=np.asarray(train_rows,bool)
    if len(rows)!=len(d['X']) or not rows.any():raise ValueError('Invalid fitting mask')
    return [fit_member(d['X'][rows],d['Y'][rows],d['a0'][rows],d['groups'][rows],seed*1000+i,
                       hidden=cfg['v4r']['hidden'],steps=steps,
                       parent_hit=d['baseline_hit'][rows] if cfg['v4r']['terminal_guard'].get('balance_parent_outcomes') else None)
            for i in range(cfg['v4r']['ensemble_members'])]
