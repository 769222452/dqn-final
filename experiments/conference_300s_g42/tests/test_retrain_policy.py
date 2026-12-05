"""Evidence/resume/freeze tests without expensive physical flight generation."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.conference_300s_g42 import policy_stage as P
REQUIRE_SMOKE = P.require_smoke


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    protocol = tmp_path / "protocol.json"
    P.T.save_json(protocol, P.load(P.ROOT / "experiments/conference_300s_g42/protocol.json"))
    scenarios = tmp_path / "scenarios.json"
    P.T.save_json(scenarios, {"nominal": {"scenario_id": "nominal", "offset_h_m": 0., "offset_V_mps": 0.},
        "test": [{"scenario_id": "test_%02d" % i, "offset_h_m": i + 1., "offset_V_mps": -i - 2.}
                 for i in range(40)]})
    model = tmp_path / "proxy.npz"
    model.write_bytes(b"fresh proxy")
    monkeypatch.setattr(P, "common_context", lambda p, s, m, mode:
                        ({"mode": mode}, {"model": P.sha(m), "mode": mode}))
    monkeypatch.setattr(P, "require_smoke", lambda *args: None)
    return protocol, scenarios, model, tmp_path / "result"


class Certifier:
    def __init__(self, folder, refusal=None):
        self.folder = folder / "proofs"
        self.env = SimpleNamespace(t=0., x=np.zeros(4), last_outcome="INCOMPLETE")
        self.calls = []
        self.refusal = refusal

    def pool(self, preference):
        self.calls.append(("pool", preference.tolist()))
        return {"mask": np.array([False, self.refusal != "mask", self.refusal != "mask"])}

    def commit(self, pool, action):
        if self.refusal == "execution":
            raise P.OracleRequired("FAKE_REFUSAL", {}, "post")
        self.calls.append(("commit", action))
        self.env.t += 3.
        self.env.x += action + 1.
        done = self.env.t == 9.
        self.env.last_outcome = "SUCCESS" if done else "INCOMPLETE"
        return float(action + 1), done, {"array": np.array([1., 2.]), "source_geometry": "ladder_00000", "target_geometry": "ladder_00000"}


@pytest.mark.parametrize("until,refusal", [(None, None), (6., None), (None, "mask"), (None, "execution")])
def test_logged_fly_matches_original_decisions_and_return(tmp_path, until, refusal):
    original, logged = Certifier(tmp_path / "original", refusal), Certifier(tmp_path / "logged", refusal)
    policy = SimpleNamespace(preference=lambda: np.array([100., 1., 1.]))
    expected = P.R.certified_fly(original, policy, until)
    actual = P.logged_fly(logged, policy, until)
    assert actual == expected
    assert logged.calls == original.calls
    np.testing.assert_array_equal(logged.env.x, original.env.x)
    assert (tmp_path / "logged/steps.jsonl").exists()


def test_identity_and_partial_attempt_preservation(tmp_path):
    path = tmp_path / "identity.json"
    P.bind(path, {"source": "a"})
    P.bind(path, {"source": "a"})
    with pytest.raises(ValueError, match="Identity mismatch"):
        P.bind(path, {"source": "b"})
    partial = tmp_path / "iter_003"
    partial.mkdir()
    (partial / "labels.json").write_text("raw failed branch")
    archived = P.preserve_partial_iteration(tmp_path, 3)
    assert not partial.exists()
    assert (archived / "labels.json").read_text() == "raw failed branch"


def test_train_starts_constant_and_preserves_absolute_budget(inputs, monkeypatch):
    protocol, scenarios, model, out = inputs
    calls = []
    def fake_train(run, **kw):
        calls.append(kw)
        path = run / "state.json"
        state = P.load(path) if path.exists() else {
            "iteration": 0, "seed": kw["seed"], "history": [], "chain": [P.constant_stage(.025)]}
        state["iteration"] += 1
        state["history"].append({"accepted": state["iteration"] % 3 == 0})
        P.T.save_json(path, state)
        return state
    monkeypatch.setattr(P.T, "train", fake_train)
    receipt = P.train_one(protocol, scenarios, model, out, 17, "morph", 24)
    assert receipt["iteration"] == 300 and len(calls) == 300
    assert receipt["accepted_iterations"] == 100
    assert all(x["iterations"] == 1 and x["keep_evidence"] and x["initial_cl"] == .025 for x in calls)
    state = P.load(out / "train/morph_s17/state.json")
    assert state["chain"] == [P.constant_stage(.025)]
    assert len(list((out / "train/morph_s17/checkpoints").glob("*.json"))) == 300
    P.train_one(protocol, scenarios, model, out, 17, "morph", 24)
    assert len(calls) == 300
    state["iteration"] = 299
    P.T.save_json(out / "train/morph_s17/state.json", state)
    with pytest.raises(ValueError, match="receipt differs"):
        P.train_one(protocol, scenarios, model, out, 17, "morph", 24)


def test_resume_validated_checkpoint_and_failure_evidence(inputs, monkeypatch):
    protocol, scenarios, model, out = inputs
    calls = []
    def crash_after_first(run, **kw):
        calls.append(1)
        if len(calls) == 1:
            st = {"seed": 17, "iteration": 1, "history": [{"accepted": False}], "chain": [P.constant_stage(.025)]}
            P.T.save_json(run / "state.json", st)
            return st
        (run / "iter_001").mkdir()
        (run / "iter_001/failed.txt").write_text("original error")
        raise RuntimeError("intentional failure")
    monkeypatch.setattr(P.T, "train", crash_after_first)
    with pytest.raises(RuntimeError, match="intentional failure"):
        P.train_one(protocol, scenarios, model, out, 17, "fixed", 1)
    run = out / "train/fixed_s17"
    assert len(list(run.glob("error_*.json"))) == 1
    def resume(run, **kw):
        st = P.load(run / "state.json")
        assert st["iteration"] == 1
        st["iteration"] = 2
        st["converged"] = {"reason": "historical stop"}
        P.T.save_json(run / "state.json", st)
        return st
    monkeypatch.setattr(P.T, "train", resume)
    receipt = P.train_one(protocol, scenarios, model, out, 17, "fixed", 1)
    assert receipt["reason"] == "historical stop"
    assert len(list((run / "attempts").rglob("failed.txt"))) == 1


def make_finished(inputs):
    protocol, scenarios, model, out = inputs
    for mode in P.MODES:
        _, identity = P.common_context(protocol, scenarios, model, mode)
        for seed in P.SEEDS:
            run = out / "train" / (mode + "_s%d" % seed)
            bound = {"experiment": identity, "seed": seed, "mode": mode}
            state = {"iteration": 300, "chain": [P.constant_stage(.025)]}
            P.T.save_json(run / "identity.json", bound)
            P.T.save_json(run / "state.json", state)
            P.T.save_json(run / "TRAIN_COMPLETE.json", {"state_sha256": P.sha(run / "state.json"),
                "identity_sha256": P.object_sha(bound), "accepted_iterations": 0, "reason": "iteration_cap"})


def test_freeze_all_seeds_before_test_and_reject_weight_tamper(inputs):
    protocol, scenarios, model, out = inputs
    with pytest.raises(FileNotFoundError):
        P.freeze(protocol, scenarios, model, out)
    make_finished(inputs)
    manifest = P.freeze(protocol, scenarios, model, out)
    assert len(manifest["policies"]) == 14
    jobs = P.evaluation_jobs(protocol, scenarios, model, out)
    assert len(jobs) == 656
    assert sum(x[4]["scenario_id"] == "nominal" for x in jobs) == 16
    assert sum(x[5] == "constant" for x in jobs) == 82
    path = out / manifest["policies"][0]["path"]
    bundle = P.load(path)
    bundle["chain"] = [P.constant_stage(.04)]
    P.T.save_json(path, bundle)
    with pytest.raises(ValueError, match="Frozen weights changed"):
        P.evaluation_jobs(protocol, scenarios, model, out)


def test_test_split_duplicate_and_changed_identity_rejected(inputs):
    protocol, scenarios, model, out = inputs
    make_finished(inputs)
    P.freeze(protocol, scenarios, model, out)
    data = P.load(scenarios)
    data["test"][0].update(offset_h_m=0., offset_V_mps=0.)
    P.T.save_json(scenarios, data)
    with pytest.raises(ValueError, match="overlap"):
        P.validate_scenarios(scenarios)
    with pytest.raises(ValueError, match="Frozen evaluation identity"):
        P.evaluation_jobs(protocol, scenarios, model, out)


def test_evaluation_cache_requires_steps_integrity(tmp_path):
    identity = {"frozen": "hash"}
    folder = tmp_path / "case"
    P.bind(folder / "identity.json", identity)
    P.T.save_json(folder / "summary.json", {"completed": True})
    (folder / "run").mkdir()
    (folder / "run/steps.jsonl").write_text("original raw steps")
    P.T.save_json(folder / "COMPLETE.json", {"identity_sha256": P.object_sha(identity),
        "summary_sha256": P.sha(folder / "summary.json"), "steps_sha256": P.sha(folder / "run/steps.jsonl")})
    job = (folder, {}, identity, [], {}, "learned", 17, "morph")
    assert P._evaluate_worker(job) == {"completed": True}
    (folder / "run/steps.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="cache identity/hash"):
        P._evaluate_worker(job)


def test_scientific_settings_cannot_silently_differ(inputs):
    protocol = P.load(inputs[0])
    for key, value in (("hidden", [64, 64]), ("label_decay", 0.), ("overrides", True), ("blocks", [2])):
        changed = deepcopy(protocol)
        changed["training"][key] = value
        with pytest.raises(ValueError, match=key):
            P.settings(changed)


def test_injected_branch_preserves_original_labels_and_state(tmp_path, monkeypatch):
    class FlightCertifier:
        def __init__(self, folder):
            self.folder = folder / "proofs"
            self.env = SimpleNamespace(t=0., x=np.array([40000., 2400., 0., 0.]), alpha=.05,
                last_outcome="INCOMPLETE", history_valid=False, previous_cl_raw=None)

        def pool(self, preference):
            return {"mask": np.ones(19, dtype=bool)}

        def commit(self, pool, action):
            self.env.t += 3.
            self.env.x[3] += 10. + action
            self.env.previous_cl_raw = P.CL_ACTIONS[action]
            self.env.history_valid = True
            done = self.env.t == 300.
            self.env.last_outcome = "SUCCESS" if done else "INCOMPLETE"
            return (10. + action) / 1e6, done, {"action": action,
                "source_geometry": "ladder_00000", "target_geometry": "ladder_00000"}

        def fork(self, folder):
            result = deepcopy(self)
            result.folder = folder / "proofs"
            return result

    def build(folder, label, initial_offset=None, config=None):
        cert = FlightCertifier(Path(folder))
        return cert.env, cert
    monkeypatch.setattr(P, "build_flight", build)
    monkeypatch.setattr(P.R, "build_flight", build)
    args = ([P.constant_stage(.025)], [0., 48.], 0, [[float(t), 5] for t in range(0, 300, 12)])
    original = P.R.branch_job((str(tmp_path / "original"), *args))
    logged = P._dispatch_worker((("branch", (str(tmp_path / "logged"), *args)), {}, {"source": "test"}))
    def science(value):
        if isinstance(value, dict):
            return {key: science(item) for key, item in value.items() if key != "wall_s"}
        return [science(x) for x in value] if isinstance(value, list) else value
    assert science(original) == science(logged)
    assert len(logged["rows"]) == 4 and all(row["valid"] for row in logged["rows"])
    assert len(list((tmp_path / "logged").rglob("steps.jsonl"))) == 5


def test_smoke_gate_requires_both_complete_modes(inputs, monkeypatch):
    protocol, scenarios, model, out = inputs
    class Pool:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def map(self, function, jobs, chunksize): return [function(x) for x in jobs]
    monkeypatch.setattr(P.mp, "get_context", lambda *_: SimpleNamespace(Pool=lambda *_: Pool()))
    complete = {"fixed": True, "morph": False}
    def flight(job):
        folder, _, ident, _, _, _, _, mode = job
        folder = Path(folder)
        P.bind(folder / "identity.json", ident)
        result = {"mode": mode, "completed": complete[mode], "physical_violation_records": 0}
        P.T.save_json(folder / "summary.json", result)
        (folder / "run").mkdir(exist_ok=True)
        (folder / "run/steps.jsonl").write_text("[]\n")
        P.T.save_json(folder / "COMPLETE.json", {"identity_sha256": P.object_sha(ident),
            "summary_sha256": P.sha(folder / "summary.json"), "steps_sha256": P.sha(folder / "run/steps.jsonl")})
        return result
    monkeypatch.setattr(P, "_evaluate_worker", flight)
    with pytest.raises(RuntimeError, match="smoke failed"):
        P.smoke(protocol, scenarios, model, out, 48)
    assert not (out / "SMOKE.json").exists()
    assert (out / "SMOKE_FAILED.json").exists()
    complete["morph"] = True
    manifest = P.smoke(protocol, scenarios, model, out, 48)
    assert set(manifest["modes"]) == {"fixed", "morph"}
    _, identity = P.common_context(protocol, scenarios, model, "morph")
    REQUIRE_SMOKE(out, identity, "morph")
    with pytest.raises(ValueError, match="Smoke identity"):
        REQUIRE_SMOKE(out, {"model": "different"}, "morph")
