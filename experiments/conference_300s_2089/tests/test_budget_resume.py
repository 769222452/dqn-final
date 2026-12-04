from copy import deepcopy
from pathlib import Path
import pytest
from experiments.conference_300s_2089 import policy_stage as P, resume_budget as B


def rows(n, accepted=()):
    return [dict(iteration=i, accepted=i in accepted, positive_pairs=0, invalid=0) for i in range(n)]


def test_stop_only_after_twelve_consecutive_rejections_and_reset_on_acceptance():
    for n in range(12):
        assert P.no_accept_stop(rows(n), 4) is None
    assert P.no_accept_stop(rows(12), 4) == 'no candidate accepted in 12 iterations'
    assert P.no_accept_stop(rows(20, accepted=(8,)), 4) is None
    assert P.no_accept_stop(rows(21, accepted=(8,)), 4)
    # Positive pairs / invalid branches don't reset the no-acceptance counter.
    h = rows(12)
    h[-1].update(positive_pairs=5, invalid=4)
    assert P.no_accept_stop(h, 4)


def test_budget_amendment_rejects_any_unrelated_change():
    after = P.load(P.ROOT / 'experiments/conference_300s_2089/protocol.json')
    before = deepcopy(after)
    before['training']['iterations'] = 80
    del before['training']['early_stop_no_accept'], before['training']['clean_sweep_stop']
    B.validate_protocol(before, after)
    for key, value in (('mission_s', 1200), ('start_geometry', 'F8D_00081')):
        bad = deepcopy(after); bad[key] = value
        with pytest.raises(ValueError, match='Only the authorized'):
            B.validate_protocol(before, bad)
    bad = deepcopy(after); bad['training']['label_decay'] = .1
    with pytest.raises(ValueError, match='Only the authorized'):
        B.validate_protocol(before, bad)


def parent_checkpoint(path, n, accepted=(), converged=None):
    bound = {'seed': 17, 'mode': 'morph', 'source': 'parent'}
    state = {'iteration': n, 'seed': 17, 'mission_s': 300, 'history': rows(n, accepted),
             'G': .4, 'chain': [{'weights': [1., 2.]}], 'label_archive': [{'advantage': .01}]}
    if converged:
        state['converged'] = {'reason': converged}
    P.T.save_json(path / 'identity.json', bound)
    P.T.save_json(path / 'state.json', state)
    P.T.save_json(path / 'checkpoints' / ('state_%06d.json' % n),
                  {'identity_sha256': P.object_sha(bound), 'state': state})
    return state


def test_resume_preserves_all_weights_labels_history_and_parent_bytes(tmp_path):
    original = parent_checkpoint(tmp_path, 8, converged='2 clean sweeps')
    digest = P.sha(tmp_path / 'state.json')
    resumed, bound, cp = B.validated_state(tmp_path)
    assert 'converged' not in resumed
    expected = deepcopy(original); expected.pop('converged')
    assert resumed == expected
    assert P.sha(tmp_path / 'state.json') == digest
    resumed['chain'][0]['weights'][0] = 100
    assert P.load(tmp_path / 'state.json') == original


def test_resume_does_not_clear_already_reached_twelve_round_stop(tmp_path):
    parent_checkpoint(tmp_path, 12, converged='old clean stop')
    resumed, _, _ = B.validated_state(tmp_path)
    assert resumed['iteration'] == 12
    assert resumed['converged']['reason'] == 'no candidate accepted in 12 iterations'


def test_resume_rejects_corrupted_checkpoint(tmp_path):
    state = parent_checkpoint(tmp_path, 9)
    state['G'] += .1
    P.T.save_json(tmp_path / 'state.json', state)
    with pytest.raises(ValueError, match='checkpoint identity/content'):
        B.validated_state(tmp_path)


def test_resume_rejects_missing_history(tmp_path):
    state = parent_checkpoint(tmp_path, 9)
    state['history'].pop()
    bound = P.load(tmp_path / 'identity.json')
    P.T.save_json(tmp_path / 'state.json', state)
    P.T.save_json(tmp_path / 'checkpoints/state_000009.json',
                  {'identity_sha256': P.object_sha(bound), 'state': state})
    with pytest.raises(ValueError, match='history or mission'):
        B.validated_state(tmp_path)
