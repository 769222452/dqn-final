from copy import deepcopy
import pytest

from experiments.v4r.teacher_pairs32_20261216.protocol import (
    task_names, correction_index, compare_baseline, QUALIFIED,
)


def label(status):
    return [None, None, None, status]


def test_missing_is_not_hold_or_zero():
    row = [label(QUALIFIED[0]),label("FAILED_HOLD"),label("CLIPPED_TARGET_REJECTED")]
    assert correction_index(row) is None
    assert task_names(None) == ("initial_student", "initial_teacher")


def test_select_by_eligibility_and_time_not_outcome():
    seq = [label(QUALIFIED[0]),label(QUALIFIED[1]),label("FAILED_HOLD"),
           label(QUALIFIED[0]),label(QUALIFIED[0])]
    assert correction_index(seq) == 3
    assert len(task_names(3)) == 5
    with pytest.raises(ValueError):
        correction_index([label("FAILED_HOLD")])


def test_baseline_requires_execution_and_plans():
    r = {k:0 for k in "hit reason failure_category G t_end range_km V_end min_margin n_switches dD_km dV_mps h_end".split()}
    d = dict(row=r,requests=list(range(8)),execution=list(range(32)),plans=[10,20])
    result = dict(row=deepcopy(r),requests=d["requests"][4:],execution=d["execution"][16:],plans=[20])
    assert compare_baseline(result,d,1)==[]
    result["execution"][0]=99
    result["row"]["hit"]=1
    assert compare_baseline(result,d,1)==["hit","execution"]
