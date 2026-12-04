import copy
import json
import numpy as np
import pytest
from target_rl.v4r import action_learning as A


def test_conditioned_shared_gradient_baseline_and_auxiliary():
    rng=np.random.default_rng(19);af=A.descriptors()
    x=rng.normal(size=(3,2));y=rng.normal(size=(3,4,32));a0=np.array([31,30,4])
    params=[(rng.normal(size=(9,4))*.1,np.zeros(4)),(rng.normal(size=(4,4))*.1,np.zeros(4))]
    _,grads=A.loss_grad(params,x,y,a0,af,.001)
    for layer,j,k in [(0,0,1),(0,8,3),(1,1,0),(1,2,2)]:
        left,right=copy.deepcopy(params),copy.deepcopy(params);eps=1e-6
        left[layer][0][j,k]+=eps;right[layer][0][j,k]-=eps
        numeric=(A.loss_grad(left,x,y,a0,af,.001)[0]-A.loss_grad(right,x,y,a0,af,.001)[0])/(2*eps)
        assert numeric==pytest.approx(grads[layer][0][j,k],abs=1e-8)


def test_conditioned_member_serialization_and_semantic_validation():
    rng=np.random.default_rng(4);x=rng.normal(size=(12,3));y=rng.normal(size=(12,4,32))
    a0=np.full(12,31);y[:,:2,31]=0.;groups=np.repeat(np.arange(6),2)
    member=A.fit_member(x,y,a0,groups,17,steps=4,checkpoint_every=2,hidden=(4,4))
    before=A.predict(member,x,a0);loaded=json.loads(json.dumps(member))
    assert np.array_equal(A.predict(loaded,x,a0),before)
    assert np.all(before[:,:2,31]==0)
    assert set(member['oob_groups']).isdisjoint(member['bootstrap_groups'])
    loaded['action_features'][0][0]+=.01
    with pytest.raises(ValueError,match='representation/loss'):A.predict(loaded,x,a0)
