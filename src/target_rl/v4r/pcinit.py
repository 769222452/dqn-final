"""Versioned strong initializer and JSON-safe complete controller continuation.

The original PC equations and solver are untouched. RL still learns all macro
alternatives using actual certified counterfactual returns, never PC imitation.
The unchanged PC is evaluated separately; retaining it is not learning success.
"""
from copy import deepcopy
import numpy as np

from target_rl.joint_plan import JointController
from target_rl.plan_identity import content_hash

SPEC = dict(id='v4r_pc', kind='legacy_pc', phases=[400., 800.])
STATE_SCHEMA = 'v4r-pc-controller-state/1'
JOINT_FIELDS = ('spec', 'next_cycle', 'n_predictions', 'prediction_wall_s',
                'optimization_wall_s', 'cycles', 'phases', 'kind', 'u',
                'optimization_stop', 'candidate_log')
LEGACY_FIELDS = ('kind', 'pc', 'w0', 'strong', 'oracle', 'morph',
                 'n_predictions', 'phases', 'u')


def expected_config():
    from .trust_learning import expected_config as previous
    cfg = previous()
    cfg['experiment']['tag'] = 'v4r_pcinit_no_lookahead_24h'
    cfg['v4r']['profile'] = 'v4r_pcinit_no_lookahead_24h'
    cfg['v4r']['splits']['acceptance'] = [29000, 29127]
    cfg['v4r']['splits']['test'] = [30000, 30063]
    cfg['v4r']['pcinit'] = dict(schema='v4r-pc-init/1', controller=deepcopy(SPEC),
        probe_scenario_count=16, probe_seed=20261204, probe_times_s=[576, 960, 1152],
        keep_original_rule=True, training_after_probe='review_complete_training_only_probe')
    return cfg


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k:_plain(v) for k,v in value.items()}
    return deepcopy(value)


def dump_controller(controller):
    # A future upstream field cannot silently disappear from a snapshot.
    if set(vars(controller)) != set(JOINT_FIELDS)|{'emit','legacy'}:
        raise ValueError('Unrecognized JointController state; review snapshot schema')
    if set(vars(controller.legacy)) != set(LEGACY_FIELDS)|{'_predict'}:
        raise ValueError('Unrecognized PredictorCorrector state; review snapshot schema')
    if controller.spec != SPEC:
        raise ValueError('PC initializer specification changed')
    row = dict(schema=STATE_SCHEMA,
               joint={k:_plain(getattr(controller,k)) for k in JOINT_FIELDS},
               legacy={k:_plain(getattr(controller.legacy,k)) for k in LEGACY_FIELDS})
    row['sha256'] = content_hash(row)
    return row


def restore_controller(env, state=None):
    controller = JointController(deepcopy(SPEC), env)
    if state is None:
        return controller
    raw = {k:v for k,v in state.items() if k != 'sha256'}
    if (state.get('schema') != STATE_SCHEMA or state.get('sha256') != content_hash(raw) or
            set(state.get('joint',{})) != set(JOINT_FIELDS) or
            set(state.get('legacy',{})) != set(LEGACY_FIELDS)):
        raise ValueError('PC controller snapshot identity or completeness mismatch')
    # Configuration and controller permissions cannot be overwritten by a snapshot.
    for key in ('spec','kind','phases'):
        if state['joint'][key] != _plain(getattr(controller,key)):
            raise ValueError('PC controller definition mismatch: '+key)
    for key in ('kind','pc','w0','strong','oracle','morph','phases'):
        if state['legacy'][key] != _plain(getattr(controller.legacy,key)):
            raise ValueError('PC controller configuration mismatch: '+key)
    for target, fields, payload in ((controller,JOINT_FIELDS,state['joint']),
                                    (controller.legacy,LEGACY_FIELDS,state['legacy'])):
        for key in fields:
            value = deepcopy(payload[key])
            if key == 'u':
                value = np.asarray(value,float)
                if value.shape != (6,) or not np.isfinite(value).all():
                    raise ValueError('Invalid PC plan in snapshot')
            elif key == 'phases' and target is controller:
                value = tuple(value)
            setattr(target,key,value)
    # __init__ bound the legacy predictor to THIS reconstructed controller.
    return controller


def pc_action(env):
    controller = restore_controller(env, getattr(env,'_v4r_pc_state',None))
    action = int(controller.action(env))
    env._v4r_pc_state = dump_controller(controller)
    return action
