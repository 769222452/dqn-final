"""Training-only export checks, with no simulator or remote dependencies."""

from collections import Counter
from dataclasses import replace
import gzip
import json
import math

import pytest

from experiments.v4r.paired_outcome_study import cohorts as c


def _result(case, status, dx=0.0):
    g = {c._HIT: 1.0, c._MISS: -min(0.5 * math.log2(max(abs(dx) / 5, 1)), 3)}.get(status, -4.0)
    return [case, status, g, dx, 0.0, 1.5, 0, 1200, 0.1]


def _label(case, missing=False):
    status = "FAILED_HOLD" if missing else c._CHANGE
    reasons = {"INCOMPLETE_BASE": 1} if missing else {}
    return [case, 2, int(not missing), c._CHANGE, int(missing), 0, 0,
            True, True, True, {status: 1}, reasons]


def _example():
    # F/M share one scenario. The first two pools deliberately overlap on
    # eight scenarios. The other eight near scenarios can fill the quota.
    key, fold = {}, {}
    m, f, lab = (tuple({} for _ in range(10)) for _ in range(3))
    for idx in range(48):
        for level in "FM":
            case = f"ld_{idx}_{level}"
            key[case] = f"L2_{idx}"
            fold[case] = "fit" if idx < 40 else "holdout"
            for i in range(10):
                status = c._HIT if idx >= 24 else c._MISS
                if i == 0 and idx == 0:
                    status = c._REJECTED
                if i == 4 and idx == 1:
                    status = c._HIT
                dx = 0 if status == c._HIT else (10.0 if idx < 16 else 10.01)
                m[i][case] = _result(case, status, dx)
                f[i][case] = _result(case, c._HIT if idx == 2 else c._MISS, 0 if idx == 2 else 14)
                lab[i][case] = _label(case, (i == 0 and idx == 0) or (i == 1 and idx < 8 and level == "M"))
    return c.Archive(dict(commit=c._COMMIT, experiment=c._EXPERIMENT), key, fold, lab, m, f)


def test_outcomes_and_labels_are_separate():
    a = _example()
    report = c.diagnose(a)
    rows = {r["case"]: r for r in report["rows"]}
    assert len(rows) == 96
    assert rows["ld_0_F"]["group117"] and rows["ld_0_F"]["group128"]
    assert rows["ld_0_M"]["group117"] and not rows["ld_0_M"]["group128"]
    assert rows["ld_0_M"]["early_group"] == "missing"
    assert rows["ld_1_F"]["early138"] and not rows["ld_1_F"]["group128"]
    assert rows["ld_1_F"]["later_hits"] == 1
    assert rows["ld_2_F"]["segment"] == "other_hit"
    assert rows["ld_2_F"]["history_hits"] == 0
    assert rows["ld_8_F"]["segment"] == "near"
    assert rows["ld_16_M"]["segment"] == "far"
    assert report["summary"]["overlap"] == 1
    assert report["summary"]["early_followup"] == dict(hits=1, visits=240, cases_with_hits=1)


def test_pilot_uses_only_early_fit_rows_and_preserves_scenarios():
    a = _example()
    panel = c.select_pilot(a)
    selected = panel["rows"]
    assert {r["fold"] for r in selected} == {"fit"}
    assert len({r["scenario"] for r in selected}) == len(selected) == 32
    assert Counter(r["group"] for r in selected) == {name: 8 for name in c._PILOT_GROUPS}
    assert all("group128" not in r and "segment" not in r for r in selected)

    def early_only(sequence):
        return (None,) + tuple({k: v for k, v in t.items() if a.fold[k] == "fit"} for t in sequence[1:4])

    # Access to the fixed arm, R0, R4..9 or held rows would fail.
    blind = replace(a, key=dict(reversed(a.key.items())), f=(), lab=early_only(a.lab), m=early_only(a.m))
    assert c.select_pilot(blind) == panel
    a.fold["ld_1_M"] = a.fold["ld_1_F"] = "holdout"
    with pytest.raises(ValueError, match="insufficient distinct fit scenarios"):
        c.select_pilot(a)


def test_incomplete_rows_have_no_endpoint_in_diagnostic():
    a = _example()
    case = "ld_8_F"
    for tab in a.m:
        tab[case] = _result(case, c._REJECTED)
    r = next(x for x in c.diagnose(a)["rows"] if x["case"] == case)
    assert r["segment"] == "incomplete" and r["best_normal_ratio"] is None
    assert r["group128"] and r["early138"] and r["early_group"] == "no_complete"
    assert c.select_pilot(a)["pools"]["no_complete"]["cases"] == 1


def test_duplicate_missing_bad_score_or_label_count_rejected():
    r = _result("a", c._HIT)
    with pytest.raises(ValueError, match="duplicate"):
        c._index([r, r], {"a": 1}, 9, "table")
    with pytest.raises(ValueError, match="missing"):
        c._index([r], {"a": 1, "b": 2}, 9, "table")
    for pos, value in [(3, 5.0001), (2, math.nan), (2, -4.0), (7, 1199), (6, 1)]:
        bad = r.copy()
        bad[pos] = value
        with pytest.raises(ValueError):
            c._validate_result(bad, "fixed")
    for pos, value in [(2, 1), (4, 0), (10, {c._HOLD: True}), (11, {}), (7, False)]:
        bad = _label("a", missing=True)
        bad[pos] = value
        with pytest.raises(ValueError):
            c._validate_label(bad)


def test_scenario_pair_and_folds_are_bound():
    train = [[f"ld_{i}_{s}", f"L2_{i}", 5, 25] for i in range(400) for s in "FM"]
    held = [f"ld_{i}" for i in range(100)]
    meta = dict(commit=c._COMMIT, experiment=c._EXPERIMENT, cohorts={"train": [c._TRAIN, train]},
                models=[[{"holdout_scenarios": held.copy()}] for _ in range(2)])
    key, fold = c._members(meta)
    assert len(key) == 800 and Counter(fold.values()) == {"fit": 600, "holdout": 200}
    meta["models"][1][-1]["holdout_scenarios"][2] = "ld_102"
    with pytest.raises(ValueError, match="holdout drift"):
        c._members(meta)
    train[0][1] = "L2_99"
    with pytest.raises(ValueError, match="scenario mismatch"):
        c._members(meta)


def test_pinned_reader_drops_nontraining_metadata_and_verifies_blobs(tmp_path, monkeypatch):
    meta = dict(cohorts={"train": [1], "dev": [2]}, batches=[{"split": "dev"}], stops={},
                models=[["morph", 1, "test", {"dev_time": 1, "development_hits": 1, "round": "R0"}, {}]])
    data = tmp_path / "data"
    data.mkdir()
    raw = gzip.compress(json.dumps(meta).encode())
    (data / "meta.json.gz").write_bytes(raw)
    manifest = (f"{c._sha(raw)}  data/meta.json.gz\n" + "a" * 64 + "  data/labels_00.json.gz\n"
                + "b" * 64 + "  data/morph_development_v10.json.gz\n").encode()
    (tmp_path / "cohorts.sha256").write_bytes(manifest)
    with pytest.raises(ValueError, match="manifest SHA-256"):
        c._read_files(tmp_path)
    monkeypatch.setattr(c, "_MANIFESTS", {"cohorts": c._sha(manifest)})
    parsed, read = c._read_files(tmp_path)
    assert parsed["cohorts"] == {"train": [1]} and parsed["batches"] == []
    assert "stops" not in parsed and parsed["models"][0][3] == {"round": "R0"}
    with pytest.raises(ValueError, match="training export members only"):
        read("morph_development_v10")
    (data / "labels_00.json.gz").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="wrong SHA-256"):
        read("labels_00")
