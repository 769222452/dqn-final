import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1]/'scripts/v4r_learned_drag.py'
SPEC = importlib.util.spec_from_file_location('v4r_learned_drag_overlap', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
_check_collect_overlap = MODULE._check_collect_overlap


def cases(*seeds):
    return [dict(scenario=dict(seed=seed)) for seed in seeds]


def actors():
    teacher = dict(fit_cases=['ld_7_F'])
    student = dict(fit_cases=['r0_ld_10_F', 'r0_ld_10_M',
                              'r0_ld_11_F', 'r0_ld_11_M'], drag_model=teacher)
    return dict(drag_model=teacher, policy=student)


def test_repeat_training_cohort_is_explicit_and_exact():
    _check_collect_overlap(cases(10, 11), actors(), True)
    with pytest.raises(SystemExit, match='overlap'):
        _check_collect_overlap(cases(10, 11), actors(), False)
    with pytest.raises(ValueError, match='exactly'):
        _check_collect_overlap(cases(10), actors(), True)
    with pytest.raises(ValueError, match='exactly'):
        _check_collect_overlap(cases(10, 11, 12), actors(), True)


def test_teacher_fit_cohort_is_never_reused():
    with pytest.raises(SystemExit, match='drag_model'):
        _check_collect_overlap(cases(7), actors(), True)


def test_two_short_cases_remain_in_training_cohort_and_out_of_evaluation():
    from target_rl.plan_identity import content_hash
    models = actors()
    policy = models['policy']
    history = [dict(seeds=[10, 12])]
    policy['fit_identity'] = dict(plan_data=history, repeated_scenarios=True, id=content_hash(history))
    _check_collect_overlap(cases(10, 11, 12), models, True)
    with pytest.raises(ValueError, match='exactly'):
        _check_collect_overlap(cases(10, 11), models, True)
    with pytest.raises(SystemExit, match='overlap'):
        MODULE._refuse_fit_overlap(cases(12), models)
    MODULE._refuse_fit_overlap(cases(13), models)
    policy['fit_cases'].append('r0_ld_13_M')
    with pytest.raises(ValueError, match='outside'):
        _check_collect_overlap(cases(10, 11, 12), models, True)
    history[0]['seeds'][1] = 13
    with pytest.raises(ValueError, match='unbound'):
        _check_collect_overlap(cases(10, 11, 12, 13), models, True)
