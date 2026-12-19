"""Regressions for candidate collection, split fidelity, bootstrap and guarded adoption."""

import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import launch  # noqa: F401
from app import balanced as m, balanced_report as report, batches, contract as c, runner
from app import admission


def student(n):
    return {"sha256": str(n), "fit_identity": {"plan_data": [{}] * n}}


def test_rejected_student_collects_but_cannot_become_incumbent():
    old, candidate = student(1), student(2)
    action = runner.transition(2, "balanced", 1, dict(accepted=False))
    assert action == (1, "RETAIN_PARENT")
    parent = {"morph": old}
    assert m.collection(3, {"morph": candidate}, parent, "balanced")["morph"] is candidate
    assert parent["morph"] is old
    assert runner.transition(3, "balanced", 1, dict(accepted=True)) == (3, "ACCEPT")


def test_old_runs_do_not_follow_an_unaccepted_student():
    incumbent = {"morph": student(1)}
    for k in ("anchored", "fresh"):
        assert m.collection(3, {"morph": student(2)}, incumbent, k) == incumbent


def test_bootstrap_and_generation_mismatch():
    models = {"morph": None}
    assert m.collection(1, models, models, "balanced") == models
    for k in (None, student(1), student(3)):
        with pytest.raises(ValueError, match="stale"):
            m.collection(3, {"morph": k}, {"morph": student(1)}, "balanced")
    with pytest.raises(ValueError):
        m.collection(1, {"morph": student(8)}, models, "balanced")


@pytest.fixture(scope="module")
def demo():
    return m.validate(m.assemble(True))


def test_demo_denominators_and_no_synthetic_success(demo):
    assert len(demo["train"][0]) == 8
    assert len(demo["dev"]) == 4 and len(demo["gate"]) == 2
    assert all(len(g) == 4 for g in demo["gate"])
    assert demo["manifest"]["test_access"] is False
    assert demo["manifest"]["plan"]["initialization"] == "random"
    assert demo["manifest"]["plan"]["profile"] == "smoke"
    assert demo["manifest"]["plan"]["roles"] == ["morph"]


@pytest.mark.parametrize("kind", ["seed", "band", "overlap", "goal", "tag", "holds"])
def test_corrupted_panel_cannot_be_reused(demo, kind):
    bad = deepcopy(demo)
    if kind == "seed":
        bad["train"][0][0]["scenario"]["seed"] += 1
    if kind == "band":
        bad["gate"][1][0]["support_band"] = "B"
    if kind == "overlap":
        bad["gate"][0] = bad["dev"]
    if kind == "goal":
        bad["dev"][0]["target"]["speed_mps"] += 0.001
    if kind == "tag":
        bad["manifest"]["plan"]["initialization"] = "v8"
    if kind == "holds":
        bad["holdout"] = []
    with pytest.raises(ValueError):
        m.validate(bad)


def test_predeclared_population_and_reference():
    d = m.validate(m.assemble())
    cases = d["train"][0]
    assert len(cases) == 800 and len(d["holdout"]) == 100
    assert Counter(x["support_band"] for x in cases[:600]) == {"M": 300, "A": 150, "B": 90, "C": 60}
    assert len(d["gate"]) == 29
    assert all(len(a) == 800 for a in d["gate"])
    assert len({x["scenario_id"] for v in (cases, d["dev"], *d["gate"]) for x in v}) == 12400
    refs = report.history(d["dev"])
    assert m.scores(refs, d["dev"])["hits"] == 647
    assert report.paired(refs, refs, d["dev"])["delta_hit"] == 0
    assert report.paired(refs, refs, d["dev"])["losses"] == 0
    with pytest.raises(ValueError):
        report.history(d["dev"][2:])


def test_identity_disjoint_and_new_data_only(demo):
    meta = dict(variant="balanced", design=demo["manifest"])
    assert batches.expected_digest(meta, "round_02", c.LABEL) == c.content_hash(demo["train"][0])
    assert batches.expected_digest(meta, "candidate_v03", c.NET) == c.content_hash(demo["gate"][1])
    assert batches.expected_digest(meta, "parent_v03", c.NET) != batches.expected_digest(
        meta, "development_v03", c.NET
    )
    with pytest.raises(ValueError):
        batches.expected_digest(meta, "round_03", c.LABEL)
    with pytest.raises(ValueError):
        batches.expected_digest(meta, "development_v01", c.LABEL)


def test_veto_when_safety_worsens_even_with_higher_hits(demo):
    g = demo["gate"][0]

    def row(x, cat, G):
        return dict(
            case_id=x["case_id"],
            scenario_id=x["scenario_id"],
            stratum=str(x["slot"]),
            hit=cat == "COMPLETED_HIT",
            failure_category=cat,
            G=G,
        )

    old = [row(x, "COMPLETED_MISS", -0.2) for x in g]
    new = [row(x, "COMPLETED_HIT", 1.0) for x in g]
    new[-1] = row(g[-1], "PHYSICAL_CONSTRAINT_VIOLATION", -1.0)
    decision = admission.compare(old, new, g, rule=runner.adjusted_rule())
    assert decision["net_hits"] > 0 and not decision["accepted"]
    assert "PHYSICAL_CONSTRAINT_VIOLATION_INCREASED" in decision["reasons"]


def test_smoke_stop_never_counts_as_stable(demo, monkeypatch):
    monkeypatch.setattr(
        runner,
        "decision",
        lambda hist: dict(status="INSUFFICIENT_EVIDENCE", mathematical_convergence=False),
    )
    s = runner.stopping([{}, {}, {}], None, [], demo)
    assert s["status"] == "SMOKE_COMPLETE" and not s["mathematical_convergence"]
    assert s["convergence_status"] == "INSUFFICIENT_EVIDENCE"


def test_missing_results_block_summary(demo):
    with pytest.raises(ValueError):
        m.scores([], demo["dev"])
