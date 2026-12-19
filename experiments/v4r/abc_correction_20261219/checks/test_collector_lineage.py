"""Drive the actual dispatcher state machine through rejection, acceptance and resume.
These rows are synthetic control-flow fixtures and are never used as experimental observations.
"""

from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import launch  # noqa: F401
from app import balanced, runner, contract as c


def fake_row(case, yes):
    return dict(
        case_id=case["case_id"],
        scenario_id=case["scenario_id"],
        stratum=str(case["slot"]),
        hit=yes,
        G=1.0 if yes else 0.0,
        failure_category="COMPLETED_HIT" if yes else "COMPLETED_MISS",
    )


@pytest.mark.parametrize("adopt_second", [True, False])
def test_actual_generation_flow(monkeypatch, tmp_path, adopt_second):
    design = balanced.validate(balanced.assemble(True))
    meta = dict(variant="balanced", id="control-flow-only", design=design["manifest"])
    observed = []
    actors = []

    def collect(root, identity, name, method, train, models):
        actor = models["morph"]
        actors.append(actor["sha256"] if actor else None)
        runner.save(root / "morph" / name / "index.json", dict(name=name))
        return {"morph": [fake_row(z, False) for z in train]}

    class FakeAggregate:
        def __init__(self, *args):
            self.history = []
            self.weighting = dict(new_fit_labels=1)

        def add(self, d, i, seq, train, collector):
            self.history.append(collector["sha256"] if collector else None)

        def fit(self, d, n):
            model = dict(sha256="v" + str(n), fit_identity=dict(plan_data=self.history.copy()))
            runner.save(runner.model_path(d, n), model)
            return model, {}

    def evaluate(root, ident, n, dev, gate, parents, current):
        obs = (parents["morph"] or {}).get("sha256")
        observed.append(obs)
        # v2 is always highest on dev, independent gate changes across the two trials.
        devrows = {"morph": [fake_row(z, n == 2) for z in dev]}
        runner.save(root / "morph" / runner.dname(n) / "index.json", dict(n=n))
        if n == 1:
            return devrows, None
        ok = (n == 2) == adopt_second
        for role in ("parent", "candidate"):
            runner.save(
                root / "morph" / f"{role}_v{n:02d}" / "index.json",
                dict(timing=dict(worker_seconds=0)),
            )
        return devrows, (
            {"morph": [fake_row(z, not ok) for z in gate]},
            {"morph": [fake_row(z, ok) for z in gate]},
        )

    def metrics(d, agg, i, collector, previous, model, counts, col, dev):
        assert agg.history[-1] == (collector["sha256"] if collector else None)
        assert previous is collector
        return dict(
            generation=i + 1,
            development_hits=sum(x["hit"] for x in dev),
            development_mean_G=float(i == 1),
            development_hit_rate=float(i == 1),
            normalized_policy_difference=1.0,
            internal_validation_error=0.1,
            model_sha256=model["sha256"],
            file_sha256=c.file_sha256(runner.model_path(d, i + 1)),
        )

    monkeypatch.setattr(runner, "Aggregate", FakeAggregate)
    monkeypatch.setattr(runner, "run_batch", collect)
    monkeypatch.setattr(runner.dynamic, "evaluate", evaluate)
    monkeypatch.setattr(runner, "metrics", metrics)
    monkeypatch.setattr(runner, "would_repeat", lambda *args: False)
    monkeypatch.setattr(runner.dual, "verify", lambda x: x)
    # Reconstruct an interrupted attempt using the exact same immutable records.
    first = runner.run(tmp_path, meta, design)
    assert runner.run(tmp_path, meta, design) == first
    assert actors == [None, "v1", "v2"] * 2
    assert observed == [None, "v1", "v2" if adopt_second else "v1"] * 2
    result = first["morph"]
    assert result["current"]["generation"] == (2 if adopt_second else 3)
    assert result["best_development"]["generation"] == 2
    assert result["latest"]["generation"] == 3
    assert result["stop"] == "SMOKE_COMPLETE"
    policy = c.read(tmp_path / "morph" / "admission_02.json")
    policy["next_generation"] = 11
    (tmp_path / "morph" / "admission_02.json").write_bytes(c.encode(policy))
    with pytest.raises(ValueError, match="existing record differs"):
        runner.run(tmp_path, meta, design)
