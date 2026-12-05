"""Versioned workloads and the explicitly authorized no-lookahead experiment."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json

import numpy as np

DAY = 'v4r_24h_full_physics'
MORPH_NOLA = 'v4r_morph_no_lookahead_24h'
TRUST = 'v4r_trust_no_lookahead_24h'
PCINIT = 'v4r_pcinit_no_lookahead_24h'
EARLY = 'v4r_pcinit_early_no_lookahead_24h'
HITGUARD = 'v4r_pcinit_hitguard_no_lookahead_24h'
TERMINAL = 'v4r_terminal_no_lookahead_24h'
DECISION = 'v4r_decision_no_lookahead_20261205'
RESTART = 'v4r_decision_restart_s23_20261205'

def is_decision(cfg):
    return cfg['v4r'].get('profile') in (DECISION, RESTART)

def is_terminal(cfg):
    return cfg['v4r'].get('profile') in (TERMINAL, DECISION, RESTART)


def is_hitguard(cfg):
    return cfg['v4r'].get('profile') in (HITGUARD, TERMINAL, DECISION, RESTART)


def is_early(cfg):
    return cfg['v4r'].get('profile') == EARLY


def is_pcinit(cfg):
    return cfg['v4r'].get('profile') in (PCINIT, EARLY, HITGUARD, TERMINAL, DECISION, RESTART)


def is_trust(cfg):
    return cfg['v4r'].get('profile') in (TRUST, PCINIT, EARLY, HITGUARD, TERMINAL, DECISION, RESTART)


def morph_only(cfg):
    return cfg['v4r'].get('profile') in (MORPH_NOLA, TRUST, PCINIT, EARLY, HITGUARD, TERMINAL, DECISION, RESTART)


def training_modes(cfg):
    return (True,) if morph_only(cfg) else (True, False)


def method_specs(cfg):
    """(name, morph permission, kind, seed); never label an untrained fixed rule RL."""
    result = []
    for morph in (False, True):
        mode = 'morph' if morph else 'fixed'
        result += [(f'legacy_{mode}', morph, 'legacy', None),
                   (f'strong_pc_{mode}', morph, 'strong_pc', None)]
        if morph in training_modes(cfg):
            result += [(f'rl_{mode}_s{s}', morph, 'rl', s) for s in cfg['v4r']['training_seeds']]
    return result


def profile_files(cfg):
    if cfg['v4r'].get('profile') == RESTART:
        return ('experiments/v4r/PROTOCOL_RESTART_S23.md', 'configs/v4r_decision_restart_s23.yaml')
    if is_decision(cfg):
        return ('experiments/v4r/PROTOCOL_DECISION.md', 'configs/v4r_decision_no_lookahead.yaml')
    if is_terminal(cfg):
        return ('experiments/v4r/PROTOCOL_TERMINAL.md', 'configs/v4r_terminal_no_lookahead.yaml')
    if is_hitguard(cfg):
        return ('experiments/v4r/PROTOCOL_HITGUARD.md', 'configs/v4r_pcinit_hitguard_no_lookahead.yaml')
    if is_early(cfg):
        return ('experiments/v4r/PROTOCOL_EARLY.md', 'configs/v4r_pcinit_early_no_lookahead.yaml')
    if is_pcinit(cfg):
        return ('experiments/v4r/PROTOCOL_PCINIT.md', 'configs/v4r_pcinit_no_lookahead.yaml')
    if is_trust(cfg):
        return ('experiments/v4r/PROTOCOL_TRUST.md', 'configs/v4r_trust_no_lookahead.yaml')
    if morph_only(cfg):
        return ('experiments/v4r/PROTOCOL_MORPH_NOLA.md', 'configs/v4r_morph_no_lookahead.yaml')
    return ('experiments/v4r/PROTOCOL_24H.md', 'configs/v4r_24h_full_physics.yaml')


def is_day(cfg):
    name = cfg['v4r'].get('profile', 'full')
    if name not in ('full', DAY, MORPH_NOLA, TRUST, PCINIT, EARLY, HITGUARD, TERMINAL, DECISION, RESTART):
        raise ValueError('Unknown V4R workload profile: '+str(name))
    return name in (DAY, MORPH_NOLA, TRUST, PCINIT, EARLY, HITGUARD, TERMINAL, DECISION, RESTART)


def test_count(cfg):
    return 128 if is_day(cfg) else 1024


def validate_day(cfg):
    from target_rl import config
    if cfg['v4r'].get('profile') == RESTART:
        from .restart_profile import expected_config
        if cfg != expected_config():
            raise ValueError('Restart profile differs from its frozen protocol')
        validate_day(config.load(config.ROOT/'configs/v4r_decision_no_lookahead.yaml'))
        return
    if is_decision(cfg):
        from .decision_profile import expected_config
        if cfg != expected_config():
            raise ValueError('Decision profile differs from its frozen protocol')
        validate_day(config.load(config.ROOT/'configs/v4r_terminal_no_lookahead.yaml'))
        return
    if is_terminal(cfg):
        from .terminal_guard import expected_config
        if cfg != expected_config():
            raise ValueError('Terminal-guard profile differs from frozen protocol')
        validate_day(config.load(config.ROOT/'configs/v4r_pcinit_hitguard_no_lookahead.yaml'))
        return
    if is_hitguard(cfg):
        from .hitguard import expected_config
        if cfg != expected_config():
            raise ValueError('Hitguard profile differs from its frozen independent protocol')
        validate_day(config.load(config.ROOT/'configs/v4r_pcinit_early_no_lookahead.yaml'))
        return
    if is_early(cfg):
        from .pcinit_early import expected_config
        if cfg != expected_config():
            raise ValueError('Early-window profile differs from its frozen independent protocol')
        validate_day(config.load(config.ROOT/'configs/v4r_pcinit_no_lookahead.yaml'))
        return
    if is_pcinit(cfg):
        from .pcinit import expected_config
        if cfg != expected_config():
            raise ValueError('PC-init profile differs from its frozen independent protocol')
        validate_day(config.load(config.ROOT/'configs/v4r_trust_no_lookahead.yaml'))
        return
    if is_trust(cfg):
        from .trust_learning import expected_config
        if cfg != expected_config():
            raise ValueError('Trust profile changed its frozen protocol; version a new experiment')
        reference = config.load(config.ROOT/'configs/v4r_morph_no_lookahead.yaml')
        validate_day(reference)
        return
    baseline = deepcopy(config.load(config.ROOT/'configs/v4r_full.yaml'))
    actual = deepcopy(cfg)
    if morph_only(cfg):
        expected_path = 'configs/runtime_v4r_morph_no_lookahead.json'
        if actual['chain']['runtime'] != expected_path:
            raise ValueError('No-lookahead profile requires its own runtime identity')
        reference = json.loads((config.ROOT/baseline['chain']['runtime']).read_text(encoding='utf-8'))
        reference['safety_options']['lookahead_enabled'] = False
        runtime = json.loads((config.ROOT/expected_path).read_text(encoding='utf-8'))
        if runtime != reference:
            raise ValueError('Only lookahead_enabled may differ in the no-lookahead runtime')
        actual['chain']['runtime'] = baseline['chain']['runtime']
    a, b = actual.pop('v4r'), baseline.pop('v4r')
    actual['experiment']['tag'] = baseline['experiment']['tag']
    if actual != baseline:
        raise ValueError('Day profile changed inherited physical/control/task configuration')
    allowed = {'profile', 'training_seeds', 'max_api_rounds', 'pilot_rounds',
               'scenarios_per_batch', 'splits', 'day'}
    if {k: v for k, v in a.items() if k not in allowed} != {k: v for k, v in b.items() if k not in allowed}:
        raise ValueError('Day profile changed learning/action/reward rules')
    if (a['training_seeds'] != [17] or a['max_api_rounds'] != 3 or
            a['pilot_rounds'] != 0 or a['scenarios_per_batch'] != 64):
        raise ValueError('Day workload must be seed 17, three rounds, 64 states')
    expected = dict(b['splits'], test=[25000, 25063])
    if a['splits'] != expected:
        raise ValueError('Day splits differ from the preregistered fresh test manifest')
    if a['day'] != dict(schema='v4r-day-profile/1', schedule_seed=20261203,
                       total_wall_hours=24.0, training_soft_hours=18.0,
                       test_reserve_hours=6.0, drain_reserve_minutes=30.0,
                       report_reserve_minutes=5.0, cost_safety_factor=1.25,
                       benchmark_repeats=2, early_reject='integer_bounds_only'):
        raise ValueError('Day scheduling/budget contract changed; version a new protocol')


def assignments(cases, index, cfg):
    """64 distinct clusters; one target/time per case, never cases x 25 times.

    A fixed shuffle of 128 clusters is visited in halves. Repeat visits swap
    target and time (one macro step with wrap). The first visit uses mirror
    pairs covering all 25 boundaries, with mean remaining duration 624 s.
    """
    groups = {}
    for case in cases:
        groups.setdefault(case['scenario_id'], {})[case['stratum']] = case
    names = sorted(groups)
    if len(names) != 128 or any(len(g) != 2 for g in groups.values()):
        raise ValueError('Day schedule needs 128 paired training scenarios')
    seed = cfg['v4r']['day']['schedule_seed']
    names = np.random.default_rng(seed).permutation(names).tolist()
    if is_trust(cfg):
        t = float(cfg['v4r']['trust']['decision_times_s'][index])
        half = int(index) % 2
        selected = names if is_terminal(cfg) else names[half*64:(half+1)*64]
        return [dict(case_id=case['case_id'], scenario_id=name,
                     target_id=case['target_id'], times=[t])
                for name in selected
                for _, case in sorted(groups[name].items())]
    visit, half = divmod(int(index), 2)
    # All 25 times twice,
    # plus seven mirror pairs, giving 2..4 samples/time and total 64.
    base = list(range(25))*2 + [j for x in range(7) for j in (x, 24-x)]
    base = np.random.default_rng([seed, half, 1]).permutation(base)
    strata = np.random.default_rng([seed, half, 2]).permutation([0]*32+[1]*32)
    result = []
    for j, name in enumerate(names[half*64:(half+1)*64]):
        stratum = ('sampled_fixed_hull_inside', 'sampled_fixed_hull_outside')[(int(strata[j])+visit)%2]
        t = float(((int(base[j])+visit) % 25)*48)
        case = groups[name][stratum]
        result.append(dict(case_id=case['case_id'], scenario_id=name,
                           target_id=case['target_id'], times=[t]))
    return result


def coverage(rows):
    return dict(states=sum(len(r['times']) for r in rows),
                independent_scenarios=len({r['scenario_id'] for r in rows}),
                times=dict(sorted(Counter(str(t) for r in rows for t in r['times']).items())),
                strata=dict(Counter(r['case_id'].rsplit('_', 1)[-1] for r in rows)),
                mean_remaining_s=float(np.mean([1200-t for r in rows for t in r['times']])))


def workload(cfg):
    if is_trust(cfg):
        rounds = len(cfg['v4r']['trust']['decision_times_s'])
        count = 32 if is_pcinit(cfg) else 31
        states = 256 if is_terminal(cfg) else 128
        return dict(profile=cfg['v4r']['profile'], macro_boundaries=25, actions_morph=count, actions_fixed=6,
                    states_per_batch_max=states, alternative_suffixes_per_batch_morph=states*(count-1),
                    alternative_suffixes_per_batch_fixed=0, maximum_alternative_suffixes=states*(count-1)*rounds,
                    parent_action_checks=states*rounds, baseline_suffixes=states*rounds,
                    prefix_flights=states*rounds, gate_full_flights_reference=1024*rounds,
                    final_test_flights=640, test_cases_per_method=128, methods=5,
                    independent_training_seeds=1, ensemble_members=5, rounds_per_mode_max=rounds,
                    training_modes=['morph'], fixed_rl_training='DEFERRED', lookahead_enabled=False,
                    note='One new decision time per stage; both targets per scenario; final test stays unopened when no policy is accepted.')
    if morph_only(cfg):
        return dict(profile=MORPH_NOLA, macro_boundaries=25, actions_morph=31, actions_fixed=6,
                    states_per_batch_max=64, alternative_suffixes_per_batch_morph=1920,
                    alternative_suffixes_per_batch_fixed=0, maximum_alternative_suffixes=5760,
                    parent_action_checks=192, baseline_suffixes=192, prefix_flights=192,
                    gate_full_flights_reference=2048, final_test_flights=640,
                    test_cases_per_method=128, methods=5, independent_training_seeds=1,
                    ensemble_members=5, rounds_per_mode_max=3, training_modes=['morph'],
                    fixed_rl_training='DEFERRED', lookahead_enabled=False,
                    note='User-authorized independent no-lookahead protocol; fixed classical controls retained; not a lookahead ablation or full-safety equivalence claim.')
    return dict(profile=DAY, macro_boundaries=25, actions_morph=31, actions_fixed=6,
                states_per_batch_max=64, alternative_suffixes_per_batch_morph=1920,
                alternative_suffixes_per_batch_fixed=320, maximum_alternative_suffixes=6720,
                parent_action_checks=384, baseline_suffixes=384, prefix_flights=384,
                gate_full_flights_reference=4096, final_test_flights=768,
                test_cases_per_method=128, methods=6, independent_training_seeds=1,
                ensemble_members=5, rounds_per_mode_max=3,
                note='Separate workload; complete physics/actions/gates. Gate reference assumes verified parent reuse; early rejection not discounted.')
