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
