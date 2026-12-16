from types import SimpleNamespace

import pytest

from experiments.v4r.paired_outcome_study.score_check import score_summary
from experiments.v4r.paired_outcome_study.followup import compare_followup


def test_historical_scores_never_impute_interrupted_rows():
    a = SimpleNamespace(m=[{}, {"a":["a", "COMPLETED_MISS", -1., 11., 0.],
                               "b":["b", "CERTIFICATION_REJECTED", -4., 0., 0.]},
                              {"a":["a", "COMPLETED_MISS", -2., 0., 80.],
                               "b":["b", "CERTIFICATION_REJECTED", -4., 0., 0.]},
                              {"a":["a", "COMPLETED_MISS", -2., 0., 80.],
                               "b":["b", "CERTIFICATION_REJECTED", -4., 0., 0.]}])
    report = score_summary(a, ["a", "b"])
    assert report["total"] == 3 and report["nontied"] == report["reversals"] == 2
    assert report["no_completed"] == 1 and report["best_differs"] == 1
    assert report["details"][-1]["best_differs"] is None
    with pytest.raises(ValueError, match="duplicate"):
        score_summary(a, ["a", "a"])


def test_fail_closed_on_missing_receipt(tmp_path, monkeypatch):
    from experiments.v4r.paired_outcome_study import followup
    monkeypatch.setattr(followup, "load_archive", lambda _: SimpleNamespace(meta={}))
    monkeypatch.setattr(followup, "model_v9", lambda *args: {})
    with pytest.raises(FileNotFoundError):
        compare_followup(tmp_path, tmp_path)
